"""FlowRisk v2: network flow intrusion-risk scoring, research/triage use.

Two model profiles:
  argus24 : the original 24 UNSW-NB15 (Argus) features, same partitions as v1, so v1 vs v2
            numbers are directly comparable. Adds LightGBM + ensemble + attack-type head.
  zeek    : features any Zeek conn.log already has (duration, bytes, packets, proto, service,
            conn_state). Trained jointly on UNSW-NB15, ToN-IoT and UWF-ZeekData22 (three different
            networks), with leave-one-network-out tests. This is the profile the Rust CLI scores.
Scores are for analyst review. No blocking, no live traffic actions.
"""
import hashlib, json, math, platform, shutil, time, urllib.request
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (average_precision_score, roc_auc_score, confusion_matrix, brier_score_loss,
                             precision_score, f1_score, log_loss, accuracy_score)
from scipy.optimize import minimize_scalar
import lightgbm as lgb

SEED = 20261224
REV = "3eb02c4a0a29866b7abcb5ef77c45cf4fcc8f6b0"
SOURCE = f"https://huggingface.co/datasets/Mireu-Lab/UNSW-NB15/resolve/{REV}"
TON_REV = "b953d9388d2db3bc392ea7150476e4f219a2a1cb"
TON_SOURCE = f"https://huggingface.co/datasets/codymlewis/TON_IoT_network/resolve/{TON_REV}/train_test_network.csv"
ORIGIN = "https://research.unsw.edu.au/projects/unsw-nb15-dataset"
TON_ORIGIN = "https://research.unsw.edu.au/projects/toniot-datasets"
# UWF-ZeekData22: real Zeek conn logs from a university cyber range, MITRE ATT&CK labelled, CC BY 4.0.
UWF_ORIGIN = "https://datasets.uwf.edu"
UWF_BASE = "https://datasets.uwf.edu/data/UWF-ZeekData22/csv/"
UWF_FILES = ["part-00000-0af89d10-df53-44fd-b124-a8a496fd5023-c000.csv", "part-00000-15e3dd03-ea76-429e-a52a-ce96a90517f9-c000.csv",
             "part-00000-318611a1-7cdc-4dd0-9348-c6368917fd0c-c000.csv", "part-00000-5b4f5c3f-e8a9-4020-8fa1-e8985f7c27f3-c000.csv",
             "part-00000-95e0a460-e7c5-4b35-8367-c2e6fbbcf9e1-c000.csv"]
UWF_COLS = ["uid", "ts", "protocol", "service", "duration", "orig_bytes", "resp_bytes", "conn_state", "orig_pkts", "resp_pkts", "mitre_attack_tactics"]
BENIGN_TACTIC = {"", "none", "nan", "benign", "-"}
NUM = "dur spkts dpkts sbytes dbytes rate sload dload sloss dloss sinpkt dinpkt sjit djit swin dwin tcprtt synack ackdat smean dmean".split()
CAT = ["proto", "service", "state"]
FEATURES = NUM + CAT

def save(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")

def download(url, path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        req = urllib.request.Request(url, headers={"User-Agent": "FlowRiskResearch/2.0"})
        with urllib.request.urlopen(req, timeout=180) as r, tmp.open("wb") as f:
            shutil.copyfileobj(r, f)
        tmp.replace(path)
    return path

# ----------------------------------------------------------------------------- v1 pieces (unchanged)
def normal(df, labels=False):
    missing = set(FEATURES) - set(df.columns)
    if missing: raise ValueError("Missing fields: " + ",".join(sorted(missing)))
    x = df[FEATURES].copy()
    for c in NUM:
        x[c] = pd.to_numeric(x[c], errors="raise").astype(float)
        if not np.isfinite(x[c]).all() or (x[c] < 0).any(): raise ValueError("Invalid " + c)
    for c in CAT:
        if x[c].isna().any(): raise ValueError("Missing " + c)
        x[c] = x[c].astype(str).str.strip().str.lower()
        if (x[c].str.len() == 0).any() or (x[c].str.len() > 128).any(): raise ValueError("Invalid " + c)
    if labels:
        x["label"] = pd.to_numeric(df["label"], errors="raise")
        if not set(x.label).issubset({0, 1}): raise ValueError("Invalid binary label")
        x["label"] = x.label.astype(int)
        x["attack_cat"] = df.attack_cat.astype(str).str.strip().str.lower()
        if ((x.attack_cat == "normal") != (x.label == 0)).any(): raise ValueError("Label/category conflict")
    return x

def load_unsw_raw(root):
    root = Path(root); manifest = {}; frames = []
    for name, n in [("train", 82332), ("test", 175341)]:
        p = download(f"{SOURCE}/{name}.csv", root / f"{name}.csv")
        df = pd.read_csv(p)
        if df.shape != (n, 45): raise ValueError(f"Unexpected {name} shape {df.shape}")
        manifest[name] = {"url": f"{SOURCE}/{name}.csv", "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rows": n}
        frames.append(df)
    return frames[0], frames[1], manifest

def sig(df, cols=FEATURES): return pd.util.hash_pandas_object(df[cols], index=False).astype("uint64")

def split(a, b):
    a = a.copy(); b = b.copy(); a["sig"] = sig(a); b["sig"] = sig(b)
    bad = a.groupby("sig").label.nunique(); bad = set(bad[bad > 1].index)
    c = a[~a.sig.isin(bad)].drop_duplicates("sig")
    fit, val = train_test_split(c, test_size=.30, random_state=SEED, stratify=c.label)
    cal, thr = train_test_split(val, test_size=.5, random_state=SEED + 1, stratify=val.label)
    tr, early = train_test_split(fit, test_size=.12, random_state=SEED + 2, stratify=fit.label)
    sets = [set(x.sig) for x in (tr, early, cal, thr)]
    assert not any(sets[i] & sets[j] for i in range(4) for j in range(i + 1, 4))
    novel = b[~b.sig.isin(set(a.sig))]
    bad2 = novel.groupby("sig").label.nunique(); bad2 = set(bad2[bad2 > 1].index)
    unique = novel[~novel.sig.isin(bad2)].drop_duplicates("sig")
    parts = {"calibration": cal, "threshold_val": thr, "official_test_all": b, "official_test_novel": novel,
             "official_test_novel_unique": unique}
    audit = {"raw_train": len(a), "raw_test": len(b), "train_conflicting_signatures": len(bad),
             "test_seen_rows": len(b) - len(novel), "test_novel_rows": len(novel), "test_unique_novel_rows": len(unique)}
    return tr, early, parts, audit

def fitprep(df):
    a = np.log1p(df[NUM].to_numpy(float)); sd = a.std(axis=0); sd[sd < 1e-8] = 1
    return {"mean": a.mean(axis=0).tolist(), "std": sd.tolist(),
            "categories": {c: sorted(str(k) for k, v in df[c].value_counts().items() if v >= 3) for c in CAT}}

def transform(df, p):
    a = np.clip((np.log1p(df[NUM].to_numpy(float)) - np.asarray(p["mean"])) / np.asarray(p["std"]), -12, 12)
    parts = [a]
    for c in CAT:
        v = df[c].to_numpy(str); allowed = p["categories"][c]
        for k in allowed: parts.append((v == k)[:, None])
        parts.append((~np.isin(v, allowed))[:, None])
    return np.concatenate(parts, axis=1).astype(np.float32)

def sigmoid(z): return 1 / (1 + np.exp(-np.clip(z, -40, 40)))

def at_fpr(s, y, alpha):
    neg = np.sort(s[y == 0]); n = len(neg)
    if n == 0: raise ValueError("No benign thresholds")
    t = float(neg[max(0, n - math.floor(alpha * n) - 1)])
    assert (s[y == 0] > t).mean() <= alpha + 1e-12
    return t

def wilson(k, n):
    if n == 0: return [0., 1.]
    z = 1.95996398454; p = k / n; d = 1 + z * z / n; mid = (p + z * z / (2 * n)) / d
    rad = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0., mid - rad), min(1., mid + rad)]

def metric(y, s, t, c=None):
    pred = s > t; tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    fpr = fp / max(1, fp + tn); rec = tp / max(1, tp + fn); bins = np.minimum((s * 10).astype(int), 9)
    out = {"rows": int(len(y)), "threshold": float(t),
           "pr_auc_average_precision": float(average_precision_score(y, s)) if len(set(y)) == 2 else None,
           "roc_auc": float(roc_auc_score(y, s)) if len(set(y)) == 2 else None,
           "brier": float(brier_score_loss(y, s)),
           "ece": float(sum(abs(s[bins == k].mean() - y[bins == k].mean()) * (bins == k).mean() for k in range(10) if (bins == k).any())),
           "confusion": {"tn": tn, "fp": fp, "fn": fn, "tp": tp}, "fpr": fpr, "recall": rec,
           "precision": float(precision_score(y, pred, zero_division=0)), "f1": float(f1_score(y, pred, zero_division=0)),
           "fpr_wilson95": wilson(fp, fp + tn), "recall_wilson95": wilson(tp, tp + fn),
           "false_alerts_per_10000_benign": 10000 * fpr,
           "estimated_precision_at_prevalence": {str(v): (rec * v / (rec * v + fpr * (1 - v)) if (rec or fpr) else None) for v in (.001, .01, .05)}}
    if c is not None:
        out["class_recall"] = {str(k): {"rows": int((c == k).sum()), "recall": float(pred[c == k].mean())} for k in sorted(set(c[y == 1]))}
    return out

# ----------------------------------------------------------------------------- v1 MLP (reference, needs torch)
def train_v1_mlp(x, y, v, w, device, epochs):
    import torch
    from torch import nn
    class Net(nn.Module):
        def __init__(self, n):
            super().__init__(); self.layers = nn.Sequential(nn.Linear(n, 128), nn.ReLU(), nn.Dropout(.15), nn.Linear(128, 64), nn.ReLU(), nn.Dropout(.10), nn.Linear(64, 1))
        def forward(self, x): return self.layers(x).flatten()
    torch.manual_seed(SEED); np.random.seed(SEED)
    if device == "cuda": torch.cuda.manual_seed_all(SEED)
    m = Net(x.shape[1]).to(device); opt = torch.optim.AdamW(m.parameters(), lr=.001, weight_decay=.0005); lossfn = nn.BCEWithLogitsLoss()
    xx = torch.as_tensor(x, device=device); yy = torch.as_tensor(y, dtype=torch.float32, device=device)
    vx = torch.as_tensor(v, device=device); vy = torch.as_tensor(w, dtype=torch.float32, device=device)
    best = math.inf; state = None; stale = 0
    for i in range(epochs):
        m.train()
        for b in torch.randperm(len(xx), device=device).split(1024):
            opt.zero_grad(set_to_none=True); loss = lossfn(m(xx[b]), yy[b]); loss.backward(); opt.step()
        m.eval()
        with torch.no_grad(): e = lossfn(m(vx), vy).item()
        if e < best - 1e-4: best = e; state = {k: t.detach().cpu().clone() for k, t in m.state_dict().items()}; stale = 0
        else:
            stale += 1
            if stale >= 5: break
    m.load_state_dict(state); m.eval()
    def f(z):
        with torch.no_grad(): return m(torch.as_tensor(z, device=device)).cpu().numpy()
    return f

# ----------------------------------------------------------------------------- v2 models
def platt(z, y):
    lr = LogisticRegression(C=1e6, random_state=SEED).fit(np.asarray(z).reshape(-1, 1), y)
    a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
    if a <= 0: raise RuntimeError("Calibration inverted")
    return a, b

def fit_lgb(x, y, v, w, num_class=None, smoke=False, sample_weight=None, grid=None):
    """Small grid with early stopping on the early-stop partition only. Returns booster, params, best score."""
    grid = grid or [dict(num_leaves=nl, min_child_samples=mc, learning_rate=.05, feature_fraction=.8, bagging_fraction=.8,
                 bagging_freq=1, lambda_l2=1.0) for nl in ((15,) if smoke else (31, 63, 127)) for mc in ((20,) if smoke else (20, 60))]
    best = None
    for g in grid:
        params = dict(g, objective="multiclass" if num_class else "binary", verbose=-1, seed=SEED, deterministic=True,
                      num_threads=0, force_col_wise=True)
        if num_class: params["num_class"] = num_class
        dtr = lgb.Dataset(x, y, weight=sample_weight, free_raw_data=False); dv = lgb.Dataset(v, w, reference=dtr)
        bst = lgb.train(params, dtr, num_boost_round=60 if smoke else 3000, valid_sets=[dv],
                        callbacks=[lgb.early_stopping(100, verbose=False)])
        if num_class:
            pr = bst.predict(v, num_iteration=bst.best_iteration); score = -log_loss(w, pr, labels=list(range(num_class)))
        else:
            score = average_precision_score(w, bst.predict(v, raw_score=True, num_iteration=bst.best_iteration))
        print("  grid", g["num_leaves"], g["min_child_samples"], "iters", bst.best_iteration, "score", round(score, 5), flush=True)
        if best is None or score > best[2]: best = (bst, g, score)
    return best

def evaluate_policy(logits_by_part, parts, cal_key, thr_key, alphas, cats=True):
    yc = parts[cal_key].label.to_numpy(int)
    a, b = platt(logits_by_part[cal_key], yc)
    prob = {k: sigmoid(a * z + b) for k, z in logits_by_part.items()}
    pol = {"platt_a": a, "platt_b": b, "thresholds": {}}; res = {}
    for alpha in alphas:
        t = at_fpr(prob[thr_key], parts[thr_key].label.to_numpy(int), alpha)
        pol["thresholds"][str(alpha)] = t
        res[str(alpha)] = {k: metric(d.label.to_numpy(int), prob[k], t, d.attack_cat.to_numpy() if cats and "attack_cat" in d else None)
                           for k, d in parts.items() if k != cal_key}
    return pol, res, prob

def noise_stability(fn, x, num_cols, rng, scale=.10):
    """Real flows are measured noisily. Jitter raw numeric features by +-scale (log space) and report score drift."""
    x2 = x.copy()
    x2[:, :num_cols] += rng.normal(0, scale, size=(len(x), num_cols)).astype(np.float32)
    return x2

# ----------------------------------------------------------------------------- Zeek profile
ZNUM = ["duration", "src_bytes", "dst_bytes", "src_pkts", "dst_pkts"]
ZCAT = ["proto", "service", "conn_state"]
# Coarse connection outcome so Argus (UNSW) and Zeek (ToN-IoT, real deployments) states align.
ARGUS_STATE = {"fin": "closed", "clo": "closed", "con": "established", "acc": "established", "int": "attempt",
               "req": "attempt", "rst": "reset"}
ZEEK_STATE = {"sf": "closed", "s1": "established", "s2": "established", "s3": "established", "s0": "attempt",
              "sh": "attempt", "shr": "attempt", "oth": "other", "rej": "reset", "rsto": "reset", "rstr": "reset",
              "rstos0": "reset", "rstrh": "reset"}
SERVICES = ["-", "dns", "http", "ssl", "ftp", "ftp-data", "smtp", "pop3", "ssh", "dhcp", "snmp", "irc", "radius"]

def zproto(v): v = str(v).strip().lower(); return v if v in ("tcp", "udp", "icmp") else "other"
def zservice(v):
    v = str(v).strip().lower()
    v = v.split(",")[0] if v else "-"
    v = {"": "-", "ssl/tls": "ssl", "tls": "ssl", "dns/udp": "dns"}.get(v, v)
    return v if v in SERVICES else "other"

def zeek_frame(df, kind):
    if kind == "unsw":
        z = pd.DataFrame({"duration": df.dur, "src_bytes": df.sbytes, "dst_bytes": df.dbytes, "src_pkts": df.spkts,
                          "dst_pkts": df.dpkts, "proto": df.proto.map(zproto), "service": df.service.map(zservice),
                          "conn_state": df.state.astype(str).str.lower().map(ARGUS_STATE).fillna("other")})
        z["label"] = df.label.astype(int).to_numpy(); z["attack_cat"] = df.attack_cat.astype(str).str.strip().str.lower().to_numpy()
    elif kind == "uwf":
        num = {"duration": "duration", "src_bytes": "orig_bytes", "dst_bytes": "resp_bytes", "src_pkts": "orig_pkts", "dst_pkts": "resp_pkts"}
        z = pd.DataFrame({k: pd.to_numeric(df[v], errors="coerce").fillna(0) for k, v in num.items()})
        z["proto"] = df.protocol.map(zproto); z["service"] = df.service.fillna("-").map(zservice)
        z["conn_state"] = df.conn_state.astype(str).str.lower().map(ZEEK_STATE).fillna("other")
        tac = df.mitre_attack_tactics.fillna("none").astype(str).str.strip().str.lower()
        z["label"] = (~tac.isin(BENIGN_TACTIC)).astype(int).to_numpy(); z["attack_cat"] = np.where(z.label == 1, tac, "normal")
        z["ts"] = pd.to_numeric(df.ts, errors="coerce").fillna(0).to_numpy()
    else:
        z = pd.DataFrame({c: pd.to_numeric(df[c].replace("-", 0), errors="coerce").fillna(0) for c in ZNUM})
        z["proto"] = df.proto.map(zproto); z["service"] = df.service.map(zservice)
        z["conn_state"] = df.conn_state.astype(str).str.lower().map(ZEEK_STATE).fillna("other")
        z["label"] = df.label.astype(int).to_numpy(); z["attack_cat"] = df["type"].astype(str).str.strip().str.lower().to_numpy()
    for c in ZNUM: z[c] = z[c].astype(float).clip(lower=0)
    z["dataset"] = kind
    return z.reset_index(drop=True)

# Attacks a connection record can actually show (scans, floods, sweeps). Payload attacks (SQL injection, XSS,
# password guessing over an established session, exploits, backdoors) look like normal connections in conn.log,
# so they are kept out of zeek training and reported separately as out of scope.
VISIBLE = {"unsw": {"reconnaissance", "dos", "analysis", "fuzzers", "generic"},
           "ton": {"scanning", "ddos", "dos"}, "uwf": {"reconnaissance", "discovery"}}
def scope(z):
    vis = z.label.eq(0) | z.attack_cat.isin(VISIBLE[z.dataset.iloc[0]])
    return z[vis].reset_index(drop=True), z[~vis].reset_index(drop=True)

ZPREP = {"proto": ["tcp", "udp", "icmp", "other"], "service": SERVICES + ["other"],
         "conn_state": ["closed", "established", "attempt", "reset", "other"]}

def zfeatures(z):
    """Feature vector for the Zeek profile. Mirrored exactly in rust/flowrisk (src/features.rs)."""
    d = z.duration.to_numpy(float); sb = z.src_bytes.to_numpy(float); db = z.dst_bytes.to_numpy(float)
    sp = z.src_pkts.to_numpy(float); dp = z.dst_pkts.to_numpy(float)
    cols = [np.log1p(d), np.log1p(sb), np.log1p(db), np.log1p(sp), np.log1p(dp),
            np.log1p(sb / np.maximum(sp, 1)), np.log1p(db / np.maximum(dp, 1)),
            np.log1p(db) - np.log1p(sb), np.log1p(dp) - np.log1p(sp),
            np.log1p((sp + dp) / np.maximum(d, 1e-3)), np.log1p((sb + db) / np.maximum(d, 1e-3)),
            (dp == 0).astype(float), (d == 0).astype(float)]
    for c, vals in ZPREP.items():
        v = z[c].to_numpy(str)
        for k in vals: cols.append((v == k).astype(float))
    return np.column_stack(cols).astype(np.float32)

ZFEATURE_NAMES = (["log_duration", "log_src_bytes", "log_dst_bytes", "log_src_pkts", "log_dst_pkts", "log_src_bpp",
                   "log_dst_bpp", "log_byte_ratio", "log_pkt_ratio", "log_pkt_rate", "log_byte_rate", "no_reply", "zero_duration"]
                  + [f"{c}={k}" for c, v in ZPREP.items() for k in v])

def zsplit(z, seed, temporal=False, cap=400000):
    """Dedup on the feature signature, drop label conflicts. temporal=True: the last 30% of each class by time
    is the test set (future traffic), so the model is judged on flows recorded after everything it learned from."""
    zs = z.copy(); zs["sig"] = sig(zs, ZNUM + ZCAT)
    bad = zs.groupby("sig").label.nunique(); bad = set(bad[bad > 1].index)
    c = zs[~zs.sig.isin(bad)].drop_duplicates("sig")
    if len(c) > cap:  # keep every attack signature, subsample benign
        att = c[c.label == 1]; ben = c[c.label == 0]
        c = pd.concat([att, ben.sample(n=min(len(ben), max(cap - len(att), cap // 2)), random_state=seed)])
    if temporal:
        cut = c.groupby("label").ts.transform(lambda t: t.quantile(.70))
        test = c[c.ts > cut]; pool = c[c.ts <= cut]
        tr, rest = train_test_split(pool, test_size=.33, random_state=seed, stratify=pool.label)
        early, rest = train_test_split(rest, test_size=.66, random_state=seed + 1, stratify=rest.label)
        cal, thr = train_test_split(rest, test_size=.5, random_state=seed + 2, stratify=rest.label)
    else:
        tr, rest = train_test_split(c, test_size=.40, random_state=seed, stratify=c.label)
        early, rest = train_test_split(rest, test_size=.75, random_state=seed + 1, stratify=rest.label)
        cal, rest = train_test_split(rest, test_size=.75, random_state=seed + 2, stratify=rest.label)
        thr, test = train_test_split(rest, test_size=.60, random_state=seed + 3, stratify=rest.label)
    parts = dict(train=tr, early=early, calibration=cal, threshold_val=thr, test=test)
    for k, d in parts.items():
        if d.label.nunique() != 2: raise ValueError(f"split {k} lacks a class")
    return parts, {"conflicting": len(bad), "unique_after_cap": len(c), "raw": len(z), "temporal_test": temporal,
                   "counts": {k: {"rows": len(d), "attacks": int(d.label.sum())} for k, d in parts.items()}}

def load_uwf(root):
    frames = []; manifest = {}
    for f in UWF_FILES:
        p = download(UWF_BASE + f, Path(root) / "uwf22" / f)
        d = pd.read_csv(p, usecols=UWF_COLS, low_memory=False)
        manifest[f] = {"sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rows": len(d)}
        frames.append(d)
    d = pd.concat(frames, ignore_index=True).drop_duplicates("uid")
    print("UWF tactics:", d.mitre_attack_tactics.fillna("none").value_counts().head(12).to_dict(), flush=True)
    return d, manifest

def export_lgb(bst, path, feature_names):
    m = bst.dump_model(num_iteration=bst.best_iteration)
    keep = {"num_class": m["num_class"], "feature_names": feature_names,
            "trees": [t["tree_structure"] for t in m["tree_info"]], "objective": m["objective"]}
    Path(path).write_text(json.dumps(keep), encoding="utf-8")

def lgb_json_predict(model, x):
    """Pure-numpy evaluator of the exported JSON, same algorithm as the Rust CLI. Used for parity checks."""
    def walk(node, row):
        while "leaf_value" not in node:
            v = row[node["split_feature"]]
            if node["decision_type"] != "<=": raise ValueError("unsupported split")
            node = node["left_child"] if v <= node["threshold"] else node["right_child"]
        return node["leaf_value"]
    return np.array([sum(walk(t, r) for t in model["trees"]) for r in x])

# ----------------------------------------------------------------------------- synthetic smoke data
def synthetic():
    rng = np.random.default_rng(SEED)
    def frame(n):
        y = rng.integers(0, 2, n); d = pd.DataFrame({c: rng.lognormal(1 + .5 * y, 1, n) for c in NUM})
        d["spkts"] = d["spkts"].round() + 1; d["dpkts"] = (d["dpkts"].round() * rng.integers(0, 2, n))
        d["proto"] = rng.choice(["tcp", "udp", "arp"], n); d["service"] = rng.choice(["-", "http", "dns"], n)
        d["state"] = rng.choice(["FIN", "INT", "CON", "REQ"], n)
        d["label"] = y; d["attack_cat"] = np.where(y, rng.choice(["dos", "exploits", "recon"], n), "normal"); return d
    def ton(n):
        y = rng.integers(0, 2, n)
        return pd.DataFrame({"duration": rng.lognormal(0 + y, 1, n), "src_bytes": rng.integers(0, 5000, n) * (1 + y),
                             "dst_bytes": rng.integers(0, 5000, n), "src_pkts": rng.integers(1, 40, n),
                             "dst_pkts": rng.integers(0, 40, n), "proto": rng.choice(["tcp", "udp", "icmp"], n),
                             "service": rng.choice(["-", "dns", "http"], n), "conn_state": rng.choice(["SF", "S0", "REJ", "OTH"], n),
                             "label": y, "type": np.where(y, rng.choice(["ddos", "scanning"], n), "normal")})
    def uwf(n):
        y = (rng.random(n) < .2).astype(int)
        return pd.DataFrame({"uid": [f"C{i}" for i in range(n)], "ts": 1.6e9 + np.arange(n) * 1.0, "protocol": rng.choice(["tcp", "udp"], n),
                             "service": rng.choice(["dns", None, "http"], n), "duration": rng.lognormal(-2 + y, 1, n),
                             "orig_bytes": rng.integers(0, 400, n), "resp_bytes": rng.integers(0, 400, n) * (1 - y),
                             "conn_state": rng.choice(["SF", "S0", "REJ"], n), "orig_pkts": rng.integers(1, 9, n),
                             "resp_pkts": rng.integers(0, 9, n), "mitre_attack_tactics": np.where(y, "Reconnaissance", "none")})
    return frame(3000), frame(1500), ton(3000), uwf(3000)

# ----------------------------------------------------------------------------- main
def run(out, data, smoke=False):
    start = time.time(); out = Path(out); out.mkdir(parents=True, exist_ok=True)
    if any(out.iterdir()): raise ValueError("Output directory must be empty")
    rng = np.random.default_rng(SEED)
    if smoke:
        ra, rb, rton, ruwf = synthetic(); manifest = {"synthetic": True}; device = "cpu"
    else:
        import torch
        device = "cuda" if torch.cuda.is_available() else "cpu"
        ra, rb, manifest = load_unsw_raw(data)
        p = download(TON_SOURCE, Path(data) / "ton_iot_train_test_network.csv")
        rton = pd.read_csv(p, low_memory=False)
        manifest["ton_iot"] = {"url": TON_SOURCE, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "rows": len(rton)}
        ruwf, manifest["uwf22"] = load_uwf(data)
    report = {"smoke_only": smoke, "sources": [ORIGIN, TON_ORIGIN, UWF_ORIGIN], "manifest": manifest, "seed": SEED}

    # ======================= Profile A: argus24 (direct v1 comparison) =======================
    print("== Profile argus24 ==", flush=True)
    a = normal(ra, True); b = normal(rb, True)
    tr, early, parts, audit = split(a, b); prep = fitprep(tr)
    x = transform(tr, prep); y = tr.label.to_numpy(int); v = transform(early, prep); w = early.label.to_numpy(int)
    X = {k: transform(d, prep) for k, d in parts.items()}
    logits = {}
    try:
        mlp = train_v1_mlp(x, y, v, w, device, 2 if smoke else 24)
        logits["v1_mlp"] = {k: mlp(z) for k, z in X.items()}
    except ImportError:
        print("torch missing: v1 MLP reference skipped (smoke only)")
    bst, g, _ = fit_lgb(x, y, v, w, smoke=smoke)
    logits["v2_lgbm"] = {k: bst.predict(z, raw_score=True, num_iteration=bst.best_iteration) for k, z in X.items()}
    if "v1_mlp" in logits:  # rank-safe ensemble: average of per-model standardized logits fit on calibration only
        mu = {m: (logits[m]["calibration"].mean(), logits[m]["calibration"].std() + 1e-9) for m in ("v1_mlp", "v2_lgbm")}
        logits["v2_ensemble"] = {k: sum((logits[m][k] - mu[m][0]) / mu[m][1] for m in mu) / 2 for k in X}
    resA = {}; polA = {}
    for m, ll in logits.items():
        polA[m], resA[m], _ = evaluate_policy(ll, parts, "calibration", "threshold_val", (.005, .01, .05))
    recA = max((m for m in resA if m != "v1_mlp") or resA, key=lambda m: (resA[m]["0.01"]["threshold_val"]["recall"], resA[m]["0.01"]["threshold_val"]["pr_auc_average_precision"]))
    # Attack-type head: which kind of attack (for analyst routing). Trained on attack rows only.
    att_tr = tr[tr.label == 1]; att_early = early[early.label == 1]
    cats = sorted(att_tr.attack_cat.value_counts().loc[lambda s: s >= 20].index)
    cmap = {c: i for i, c in enumerate(cats)}
    keep_tr = att_tr.attack_cat.isin(cmap); keep_e = att_early.attack_cat.isin(cmap)
    cb, _, _ = fit_lgb(transform(att_tr[keep_tr], prep), att_tr[keep_tr].attack_cat.map(cmap).to_numpy(),
                       transform(att_early[keep_e], prep), att_early[keep_e].attack_cat.map(cmap).to_numpy(), num_class=len(cats), smoke=smoke, grid=[g])
    tn = parts["official_test_novel_unique"]; tn = tn[(tn.label == 1) & tn.attack_cat.isin(cmap)]
    pred = cb.predict(transform(tn, prep), num_iteration=cb.best_iteration).argmax(1)
    truth = tn.attack_cat.map(cmap).to_numpy()
    typeres = {"classes": cats, "novel_unique_attack_rows": int(len(tn)), "accuracy": float(accuracy_score(truth, pred)),
               "per_class_accuracy": {c: float((pred[truth == i] == i).mean()) for i, c in enumerate(cats) if (truth == i).any()}}
    # Noise robustness on novel-unique test for the recommended model
    if recA == "v2_lgbm" or "v1_mlp" not in logits:
        xn = noise_stability(None, X["official_test_novel_unique"], len(NUM), rng)
        base = logits["v2_lgbm"]["official_test_novel_unique"]; noisy = bst.predict(xn, raw_score=True, num_iteration=bst.best_iteration)
        pa = polA["v2_lgbm"]; t = pa["thresholds"]["0.01"]
        pb, pn = sigmoid(pa["platt_a"] * base + pa["platt_b"]), sigmoid(pa["platt_a"] * noisy + pa["platt_b"])
        robust = {"jitter_log_sd": .10, "decision_flip_rate": float(((pb > t) != (pn > t)).mean()),
                  "mean_abs_score_change": float(np.abs(pb - pn).mean())}
    else:
        robust = None
    pathA = out / "argus24"; pathA.mkdir()
    save(prep, pathA / "preprocess.json"); save(polA, pathA / "policy.json")
    bst.save_model(str(pathA / "lgbm_binary.txt"), num_iteration=bst.best_iteration)
    cb.save_model(str(pathA / "lgbm_attack_type.txt"), num_iteration=cb.best_iteration)
    save({"classes": cats}, pathA / "attack_types.json")
    report["argus24"] = {"audit": audit, "lgbm_params": g, "recommended": recA, "metrics": resA,
                         "attack_type_head": typeres, "noise_robustness": robust}

    # ======================= Profile B: zeek (cross-network) =======================
    print("== Profile zeek ==", flush=True)
    scoped = {"unsw": scope(zeek_frame(pd.concat([ra, rb], ignore_index=True), "unsw")),
              "ton_iot": scope(zeek_frame(rton, "ton")), "uwf22": scope(zeek_frame(ruwf, "uwf"))}
    nets = {"unsw": zsplit(scoped["unsw"][0], SEED), "ton_iot": zsplit(scoped["ton_iot"][0], SEED + 10),
            "uwf22": zsplit(scoped["uwf22"][0], SEED + 20, temporal=True)}
    out_scope = pd.concat([v[1] for v in scoped.values()], ignore_index=True)
    P = {n: v[0] for n, v in nets.items()}; zaudit = {n: v[1] for n, v in nets.items()}
    joint = {k: pd.concat([P[n][k] for n in P], ignore_index=True) for k in P["unsw"]}
    # Equal total weight per network so no single testbed dominates.
    cnt = joint["train"].dataset.value_counts()
    wts = joint["train"].dataset.map(cnt.max() / cnt).to_numpy(float)
    assert np.isfinite(wts).all() and (wts > 0).all(), "bad sample weights"
    XZ = {k: zfeatures(d) for k, d in joint.items()}
    zb, zg, _ = fit_lgb(XZ["train"], joint["train"].label.to_numpy(int), XZ["early"], joint["early"].label.to_numpy(int),
                        smoke=smoke, sample_weight=wts)
    def lg(frame, model=None): return (model or zb).predict(zfeatures(frame), raw_score=True, num_iteration=(model or zb).best_iteration)
    evalparts = {"calibration": joint["calibration"], "threshold_val": joint["threshold_val"], "test_joint": joint["test"],
                 **{f"test_{n}": P[n]["test"] for n in P}}
    zlog = {k: lg(d) for k, d in evalparts.items()}
    polZ, resZ, probZ = evaluate_policy(zlog, evalparts, "calibration", "threshold_val", (.005, .01, .05))
    # Local calibration: what a deployment does with `flowrisk calibrate` - pick the threshold from ITS OWN benign
    # traffic only (no attack labels needed). Here: benign rows of each network's threshold_val partition.
    def prob(frame, model=None, pol=polZ): return sigmoid(pol["platt_a"] * lg(frame, model) + pol["platt_b"])
    local = {}
    for n in P:
        pv = prob(P[n]["threshold_val"]); pt = prob(P[n]["test"]); local[n] = {}
        for alpha in (.005, .01, .05):
            t = at_fpr(pv, P[n]["threshold_val"].label.to_numpy(int), alpha)
            local[n][str(alpha)] = metric(P[n]["test"].label.to_numpy(int), pt, t, P[n]["test"].attack_cat.to_numpy())
    oos = {}
    if len(out_scope):
        po = prob(out_scope); t1 = polZ["thresholds"]["0.01"]
        oos = {f"{d}:{c}": {"rows": int(m.sum()), "recall_at_shared_1pct": float((po[m] > t1).mean())}
               for (d, c), _ in out_scope.groupby(["dataset", "attack_cat"]) for m in [((out_scope.dataset == d) & (out_scope.attack_cat == c)).to_numpy()]}
    # Leave-one-network-out: train on two networks, test on the third it never saw.
    lono = {}
    for held in P:
        src = {k: pd.concat([P[n][k] for n in P if n != held], ignore_index=True) for k in P[held]}
        bb, _, _ = fit_lgb(zfeatures(src["train"]), src["train"].label.to_numpy(int), zfeatures(src["early"]),
                           src["early"].label.to_numpy(int), smoke=smoke, grid=[zg])
        ls = {"calibration": lg(src["calibration"], bb), "threshold_val": lg(src["threshold_val"], bb), "unseen": lg(P[held]["test"], bb)}
        pb_, r, _ = evaluate_policy(ls, {"calibration": src["calibration"], "threshold_val": src["threshold_val"], "unseen": P[held]["test"]},
                                    "calibration", "threshold_val", (.01,))
        lono[f"unseen_{held}"] = r["0.01"]["unseen"]
        # Same unseen network, but threshold set from that network's own benign traffic (local calibration).
        pv = sigmoid(pb_["platt_a"] * lg(P[held]["threshold_val"], bb) + pb_["platt_b"])
        tl = at_fpr(pv, P[held]["threshold_val"].label.to_numpy(int), .01)
        pu = sigmoid(pb_["platt_a"] * ls["unseen"] + pb_["platt_b"])
        lono[f"unseen_{held}_local_calibration"] = metric(P[held]["test"].label.to_numpy(int), pu, tl, P[held]["test"].attack_cat.to_numpy())
        print("  leave-out", held, "AP", round(r["0.01"]["unseen"]["pr_auc_average_precision"], 4), flush=True)
    # Noise robustness on the joint test.
    xz = XZ["test"]; xn = xz.copy(); xn[:, :11] += rng.normal(0, .10, size=(len(xz), 11)).astype(np.float32)
    pz = sigmoid(polZ["platt_a"] * zb.predict(xz, raw_score=True, num_iteration=zb.best_iteration) + polZ["platt_b"])
    pn = sigmoid(polZ["platt_a"] * zb.predict(xn, raw_score=True, num_iteration=zb.best_iteration) + polZ["platt_b"])
    tz = polZ["thresholds"]["0.01"]
    zrobust = {"jitter_log_sd": .10, "decision_flip_rate": float(((pz > tz) != (pn > tz)).mean()), "mean_abs_score_change": float(np.abs(pz - pn).mean())}
    pathZ = out / "zeek"; pathZ.mkdir()
    export_lgb(zb, pathZ / "model.json", ZFEATURE_NAMES)
    zb.save_model(str(pathZ / "lgbm_binary.txt"), num_iteration=zb.best_iteration)
    save({"platt_a": polZ["platt_a"], "platt_b": polZ["platt_b"], "thresholds": polZ["thresholds"], "default_alpha": "0.01",
          "feature_names": ZFEATURE_NAMES, "categories": ZPREP, "argus_state_map": ARGUS_STATE, "zeek_state_map": ZEEK_STATE,
          "services": SERVICES}, pathZ / "policy.json")
    js = json.loads((pathZ / "model.json").read_text())
    sample = XZ["threshold_val"][:300]
    np.testing.assert_allclose(lgb_json_predict(js, sample), zb.predict(sample, raw_score=True, num_iteration=zb.best_iteration), rtol=1e-6, atol=1e-6)
    gold = joint["threshold_val"].groupby("dataset").head(20)
    gp = sigmoid(polZ["platt_a"] * lg(gold) + polZ["platt_b"])
    save([{**{c: (float(r[c]) if c in ZNUM else str(r[c])) for c in ZNUM + ZCAT}, "risk": float(p)} for (_, r), p in zip(gold.iterrows(), gp)],
         pathZ / "golden.json")
    report["zeek"] = {"audit": zaudit, "params": zg, "visible_attack_types": {k: sorted(v) for k, v in VISIBLE.items()},
                      "metrics_shared_threshold": resZ, "metrics_local_calibration": local, "out_of_scope_attacks": oos,
                      "leave_one_network_out_at_1pct": lono, "noise_robustness": zrobust}
    report["runtime"] = {"python": platform.python_version(), "lightgbm": lgb.__version__, "numpy": np.__version__,
                         "pandas": pd.__version__, "device": device, "seconds": round(time.time() - start, 1)}
    save(report, out / "metrics.json")
    lines = ["# FlowRisk v2 results", f"Mode: {'synthetic smoke (NOT evidence)' if smoke else 'real data'}", "",
             "## argus24 profile (same partitions as v1)", f"Recommended by validation: {recA}", "",
             "| Model | Partition | Val FPR target | AP | FPR | Recall | Alerts/10k benign |", "|---|---|---:|---:|---:|---:|---:|"]
    for m, rr in resA.items():
        for alpha in ("0.01", "0.05"):
            for k, r in rr[alpha].items():
                if k == "threshold_val": continue
                lines.append(f"| {m} | {k} | {float(alpha):.1%} | {r['pr_auc_average_precision']:.4f} | {r['fpr']:.3%} | {r['recall']:.3%} | {r['false_alerts_per_10000_benign']:.1f} |")
    lines += ["", f"Attack-type head accuracy on novel attacks: {typeres['accuracy']:.3f}", f"Noise robustness: {robust}", "",
              "## zeek profile (conn.log features, UNSW-NB15 + ToN-IoT + UWF-ZeekData22)", "| Partition | Val FPR target | AP | FPR | Recall |", "|---|---:|---:|---:|---:|"]
    for alpha in ("0.01", "0.05"):
        for k, r in resZ[alpha].items():
            lines.append(f"| {k} | {float(alpha):.1%} | {r['pr_auc_average_precision']:.4f} | {r['fpr']:.3%} | {r['recall']:.3%} |")
    lines += ["", "Local calibration (threshold from each network's own benign traffic):", "| Network | FPR target | AP | FPR | Recall |", "|---|---:|---:|---:|---:|"]
    for n, rr in local.items():
        for alpha in ("0.005", "0.01", "0.05"):
            r = rr[alpha]; lines.append(f"| {n} | {float(alpha):.1%} | {r['pr_auc_average_precision']:.4f} | {r['fpr']:.3%} | {r['recall']:.3%} |")
    lines += ["", f"Out-of-scope payload attacks (recall at shared 1% threshold): {json.dumps(oos)}"]
    lines += ["", "Leave-one-network-out at 1% val FPR:"]
    for k, r in lono.items(): lines.append(f"- {k}: AP {r['pr_auc_average_precision']:.4f}, FPR {r['fpr']:.3%}, recall {r['recall']:.3%}")
    lines += ["", "Scores are for analyst triage, never automatic blocking. UNSW-NB15 and ToN-IoT: free for academic research, commercial use needs UNSW permission. UWF-ZeekData22: CC BY 4.0 (cite UWF)."]
    (out / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines), flush=True)
    return report
