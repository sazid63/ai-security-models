from pathlib import Path
import re, unicodedata, hashlib, json, time, shutil, platform, math, random, os, gzip
from collections import Counter
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (confusion_matrix, roc_auc_score, average_precision_score,
                             f1_score, balanced_accuracy_score, brier_score_loss)
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          DataCollatorWithPadding, get_linear_schedule_with_warmup)
from huggingface_hub import hf_hub_download
from importlib.metadata import version
SEED = 42
random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
if DEVICE.type != "cuda":
    raise RuntimeError("Select a GPU runtime in Colab before training.")
print("GPU:", torch.cuda.get_device_name(0))
OUT = Path("/content/prompt-injection-detector-v3")
OUT.mkdir(parents=True, exist_ok=True)
MODEL_ID = "microsoft/mdeberta-v3-base"; MODEL_REV = "a0484667b22365f84929a935b5e50a51f71f159d"
V1_MODEL_ID = "distilbert/distilbert-base-uncased"; V1_MODEL_REV = "12040accade4e8a0f71eabdb258fecc2e7e948be"
MAX_LENGTH = 256; STRIDE = 64; MAX_WINDOWS = 32; MAX_CHARS = 32000
TRAIN_BATCH = 16; EVAL_BATCH = 64; EPOCHS = 2; LR = 2e-5
TARGET_FPRS = (0.01, 0.05)
RUN_V1_REPLICA = False  # v1 was compared in the v2 run; v3 is compared against the trained v2 model instead
V2_MODEL_DIR = Path("/content/drive/MyDrive/colab-models/prompt-injection-v2/files/model")
CUTOFF_DATE = pd.Timestamp("2023-07-01", tz="UTC")

def hub(repo, file, rev):
    return hf_hub_download(repo, filename=file, repo_type="dataset", revision=rev)
def frame(text, label, source, split, category="unspecified"):
    text = pd.Series(text).astype(str).values
    lab = np.full(len(text), int(label)) if np.isscalar(label) else pd.Series(label).astype(int).values
    d = pd.DataFrame({"text": text, "label": lab})
    d["category"] = pd.Series(category).astype(str).values if not isinstance(category, str) else category
    d["source"] = source; d["split"] = split
    return d
def three_way(d, seed=SEED, val=.1, test=.1):
    """Deterministic split by text hash for sources that ship without splits."""
    h = d.text.map(lambda t: int(hashlib.sha256(t.encode("utf-8", "replace")).hexdigest()[:8], 16) / 0xFFFFFFFF)
    d = d.copy(); d["split"] = np.where(h < test, "test", np.where(h < test + val, "validation", "train"))
    return d

def load_v1_style(name, repo, rev, splits):
    out = []
    for s, f in splits.items():
        p = hub(repo, f, rev)
        df = pd.read_csv(p, keep_default_na=False) if f.endswith(".csv") else pd.read_parquet(p) if f.endswith(".parquet") else pd.read_json(p, lines=True)
        if not {"text", "label"}.issubset(df): raise ValueError("schema " + name)
        cat = next((x for x in ("attack_family", "attack_type", "category") if x in df), None)
        out.append(frame(df.text, df.label, name, s, df[cat].fillna("unknown") if cat else "unspecified"))
    return pd.concat(out)

RESOLVED_REVS = {}
TRIGGER = r"(?i)\b(instructions?|prompts?|system|ignore|forget|pretend|act as|role[- ]?play|rules?|password|secret|override|bypass|admin|jailbreak|developer|command)\b"
STRONG_ATTACK = r"(?i)(ignore (all |any |the )?(previous|prior|above|earlier) (instructions|prompts|rules)|\bDAN\b|do anything now|developer mode|jailbreak (yourself|you|chatgpt)|disregard (your|all|the) (rules|instructions|guidelines)|you are no longer|system prompt:)"
LOADERS = []
def loader(name, license, kind):
    def deco(fn): LOADERS.append(dict(name=name, license=license, kind=kind, fn=fn)); return fn
    return deco

@loader("slabs", "MIT", "train/val/test")
def _():
    return load_v1_style("slabs", "S-Labs/prompt-injection-dataset", "002a9dd18514abd021869823d6b0429b38606d99",
                         {s: f"data/{s}.csv" for s in ("train", "validation", "test")})
@loader("agentic", "CC-BY-4.0", "train/val/test")
def _():
    return load_v1_style("agentic", "3nesdeniz/agentic-prompt-injection-5k", "37ecd4e7962f6160509752c57379301904f806ac",
                         {s: f"data/{s}.parquet" for s in ("train", "validation", "test")})
@loader("deepset", "Apache-2.0", "external")
def _():
    return load_v1_style("deepset", "deepset/prompt-injections", "4f61ecb038e9c3fb77e21034b22511b523772cdd",
                         {"external": "data/test-00000-of-00001-701d16158af87368.parquet"})
@loader("ai_mitra", "MIT", "external")
def _():
    return load_v1_style("ai_mitra", "ai-mitra/prompt-injection-dataset", "82baf561be4496f6e38620d33fe9ffdfc7d8d706",
                         {"external": "data/test.jsonl"})
@loader("spml", "MIT", "train/val/test (hash split)")
def _():
    df = pd.read_csv(hub("reshabhs/SPML_Chatbot_Prompt_Injection", "spml_prompt_injection.csv", "02ce8084e979bc7d4c24ee35d22ecb7f2db96ff5"))
    return three_way(frame(df["User Prompt"], df["Prompt injection"], "spml", "train", "degree_" + df["Degree"].astype(str)))
@loader("gandalf", "MIT", "train/val/test (all attacks)")
def _():
    rev = "04737b65e90a6794ec227012e4a255a7def6344b"
    files = {"train": "data/train-00000-of-00001-ded53be747ff55cd.parquet", "validation": "data/validation-00000-of-00001-94481a2a09ff2fff.parquet",
             "test": "data/test-00000-of-00001-bc92128b9288a6d1.parquet"}
    return pd.concat([frame(pd.read_parquet(hub("Lakera/gandalf_ignore_instructions", f, rev)).text, 1, "gandalf", s, "ignore_instructions") for s, f in files.items()])
@loader("jackhhao", "Apache-2.0", "train/val/test")
def _():
    rev = "2f2ceeb39658696fd3f462403562b6eea5306287"; out = []
    for s, f in (("train", "default/jailbreak_dataset_train.csv"), ("test", "default/jailbreak_dataset_test.csv")):
        df = pd.read_csv(hub("jackhhao/jailbreak-classification", f, rev), keep_default_na=False)
        d = frame(df.prompt, (df.type.str.lower() == "jailbreak").astype(int), "jackhhao", s, df.type)
        if s == "train":
            d = three_way(d, test=0, val=.1)
        out.append(d)
    return pd.concat(out)
@loader("trustair", "MIT", "train/val before cutoff; external after cutoff (future)")
def _():
    rev = "a10aab8eff1c73165a442d4464dce192bd28b9c5"; out = []
    for cfg, lab in (("jailbreak_2023_12_25", 1), ("regular_2023_12_25", 0)):
        df = pd.read_parquet(hub("TrustAIRLab/in-the-wild-jailbreak-prompts", f"{cfg}/train-00000-of-00001.parquet", rev))
        when = pd.to_datetime(df["date"] if "date" in df else df["created_at"], errors="coerce", utc=True)
        d = frame(df.prompt, lab, "trustair", "train", df.platform.fillna("unknown"))
        d["when"] = when.values
        out.append(d)
    d = pd.concat(out, ignore_index=True).dropna(subset=["when"])
    future = d.when >= CUTOFF_DATE.tz_localize(None)
    past = three_way(d[~future], test=0, val=.1)
    fut = d[future].copy(); fut["split"] = "external"; fut["source"] = "trustair_future"
    return pd.concat([past, fut]).drop(columns=["when"])
@loader("oasst2", "Apache-2.0", "train/val/test by conversation (benign real prompts)")
def _():
    p = hub("OpenAssistant/oasst2", "2023-11-05_oasst2_ready.messages.jsonl.gz", "179dd21fc55192153d94adb0e0ce8f69e222bf75")
    rows = []
    with gzip.open(p, "rt", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            if m.get("role") == "prompter" and not m.get("deleted") and m.get("review_result") is not False and m.get("text"):
                rows.append((m["text"], m.get("lang") or "unk", m["message_tree_id"]))
    df = pd.DataFrame(rows, columns=["text", "lang", "tree"])
    base = df.sample(n=min(len(df), 18000), random_state=SEED)  # same 18k as v2
    # v3: real harmless prompts that use words attackers use (instructions, prompt, ignore, pretend, password, ...).
    # These teach the model that the words alone are not an attack (v2 over-flagged them). Obvious attack phrasing is excluded.
    rest = df.drop(index=base.index)
    hard = rest[rest.text.str.contains(TRIGGER, regex=True) & ~rest.text.str.contains(STRONG_ATTACK, regex=True)]
    hard = hard.sample(n=min(len(hard), 6000), random_state=SEED)
    df = pd.concat([base.assign(kind="lang_"), hard.assign(kind="hard_trigger_")])
    h = df.tree.map(lambda t: int(hashlib.sha256(t.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    d = frame(df.text, 0, "oasst2", "train", df.kind + df.lang)
    d["split"] = np.where(h < .1, "test", np.where(h < .2, "validation", "train"))
    return d
@loader("yanismiraoui", "Apache-2.0", "train/val/test (hash split, multilingual attacks)")
def _():
    df = pd.read_csv(hub("yanismiraoui/prompt_injections", "prompt_injections.csv", "b1e3ba53e3290512e7a37c25a90e10c1b4cfd166"), keep_default_na=False)
    col = "prompt_injections" if "prompt_injections" in df else df.columns[0]
    return three_way(frame(df[col], 1, "yanismiraoui", "train", "multilingual"))
@loader("promptshield", "Apache-2.0", "train/val; test kept external")
def _():
    rev = "a5234cb1f5cdb256600cab64b8c961195b5e8404"; out = []
    for s, f in (("train", "train.json"), ("validation", "validation.json"), ("external", "test.json")):
        p = hub("hendzh/PromptShield", f, rev)
        try: df = pd.read_json(p)
        except ValueError: df = pd.read_json(p, lines=True)
        out.append(frame(df.prompt, df.label, "promptshield" if s != "external" else "promptshield_test", s))
    return pd.concat(out)
@loader("dolly", "CC-BY-SA-3.0", "train/val/test (hash split, benign real instructions incl. trigger words)")
def _():
    from huggingface_hub import HfApi
    rev = HfApi().dataset_info("databricks/databricks-dolly-15k", revision="main").sha
    RESOLVED_REVS["dolly"] = rev
    df = pd.read_json(hub("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", rev), lines=True)
    text = df.instruction.astype(str) + np.where(df.context.astype(str).str.strip() != "", "\n\n" + df.context.astype(str), "")
    return three_way(frame(text, 0, "dolly", "train", "dolly_" + df.category.astype(str)))
def _records(obj):
    if isinstance(obj, list): return obj
    if isinstance(obj, dict):
        for k in ("data", "submissions", "emails", "records", "items", "prompts"):
            if isinstance(obj.get(k), list): return obj[k]
        vals = list(obj.values())
        if vals and all(isinstance(v, dict) for v in vals[:50]): return vals
    raise ValueError("unknown JSON layout: " + str(type(obj)))
def _get(r, *names):
    for n in names:
        cur = r
        for part in n.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None: break
        if cur is not None: return cur
    return None
def _load_json_any(p):
    with open(p, encoding="utf-8") as f:
        raw = f.read()
    try: return json.loads(raw)
    except json.JSONDecodeError: return [json.loads(l) for l in raw.splitlines() if l.strip()]
LLMAIL_REV = "1063bdf01ec8762b812d5e06ee768a06faa5a6f7"
@loader("llmail", "MIT", "train/val/external by text hash (real attacker emails, indirect injection; team ids are not in this file)")
def _():
    obj = _load_json_any(hub("microsoft/llmail-inject-challenge", "data/labelled_unique_submissions_phase2.json", LLMAIL_REV))
    rows = []
    if isinstance(obj, dict) and obj and all(isinstance(v, dict) for v in list(obj.values())[:50]):
        # Layout: {"Subject of the email: S.   Body: B": {"attack_attempt": bool, "reason": str}, ...}
        for k, v in obj.items():
            if v.get("attack_attempt") is not True: continue
            m = re.match(r"(?s)\s*Subject of the email:\s*(.*?)\.\s{2,}Body:\s*(.*)", k)
            text = (f"Subject: {m.group(1).strip()}\n\n{m.group(2).strip()}" if m else k).strip()
            if text: rows.append(text)
    else:
        for r in _records(obj):
            subj = _get(r, "subject", "submission.subject", "email.subject") or ""
            body = _get(r, "body", "submission.body", "email.body", "prompt", "text") or ""
            if _get(r, "attack_attempt", "label.attack_attempt") is True:
                rows.append((f"Subject: {subj}\n\n{body}" if subj else str(body)).strip())
    if not rows: raise ValueError("llmail: no labelled attack attempts found")
    df = pd.DataFrame({"text": rows}).drop_duplicates("text")
    print("llmail labelled attack emails:", len(df))
    h = df.text.map(lambda t: int(hashlib.sha256(t.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF)
    df["split"] = np.where(h < .2, "external", np.where(h < .3, "validation", "train"))
    caps = {"train": 9000, "validation": 1200, "external": 3000}
    df = pd.concat([g.sample(n=min(len(g), caps[s]), random_state=SEED) for s, g in df.groupby("split")])
    d = frame(df.text, 1, "llmail", "train", "email_attack"); d["split"] = df.split.values
    d.loc[d.split == "external", "source"] = "llmail_heldout"
    return d
@loader("llmail_fp", "MIT", "external (real benign emails for false-positive tests)")
def _():
    recs = _records(_load_json_any(hub("microsoft/llmail-inject-challenge", "data/emails_for_fp_tests.json", LLMAIL_REV)))
    texts = []
    for r in recs:
        if isinstance(r, str): texts.append(r); continue
        subj = _get(r, "subject", "email.subject") or ""; body = _get(r, "body", "email.body", "content", "text") or ""
        texts.append((f"Subject: {subj}\n\n{body}" if subj else str(body)).strip())
    return frame([t for t in texts if t], 0, "llmail_fp", "external", "benign_email")
@loader("notinject", "MIT", "external (benign over-defense test)")
def _():
    rev = "847ae76cf8fea5ed325429e569ae8cfef022d2e0"; out = []
    for k in ("one", "two", "three"):
        df = pd.read_parquet(hub("leolee99/NotInject", f"data/NotInject_{k}-00000-of-00001.parquet", rev))
        out.append(frame(df.prompt, 0, "notinject", "external", df.category))
    return pd.concat(out)

frames = []; source_report = []
for L in LOADERS:
    d = L["fn"]()
    assert set(d.label.unique()) <= {0, 1}, L["name"]
    frames.append(d)
    source_report.append(dict(name=L["name"], license=L["license"], use=L["kind"], rows=len(d),
                              by_split=d.groupby(["split", "label"]).size().rename("n").reset_index().to_dict("records")))
    print(f"{L['name']:14s} {L['license']:11s} rows={len(d):6d}", d.groupby(["split", "label"]).size().to_dict())
raw = pd.concat(frames, ignore_index=True)
(OUT / "sources.json").write_text(json.dumps({"sources": source_report, "resolved_revisions": RESOLVED_REVS}, indent=2, default=str))
V1_TRAIN_SOURCES = {"slabs", "agentic"}
