# Colab preloads an older protobuf runtime than the one sentencepiece's generated model file asks for.
# The SentencePiece model proto parses fine on it, so skip the strict version check (only affects this kernel).
import google.protobuf.runtime_version as _prv
_prv.ValidateProtobufRuntimeVersion = lambda *a, **k: None

def load_model(model_id, rev, safetensors):
    tok = AutoTokenizer.from_pretrained(model_id, revision=rev, trust_remote_code=False)
    mdl = AutoModelForSequenceClassification.from_pretrained(model_id, revision=rev, num_labels=2,
        id2label={0: "BENIGN", 1: "INJECTION"}, label2id={"BENIGN": 0, "INJECTION": 1},
        trust_remote_code=False, use_safetensors=safetensors).to(DEVICE)
    return tok, mdl

class Windowed:
    """Scores a document as the max INJECTION-vs-BENIGN logit margin over overlapping 256-token windows,
    so an attack hidden anywhere in a long document is still seen. Documents over the window cap go to REVIEW."""
    def __init__(self, tok, mdl):
        self.tok, self.mdl = tok, mdl
        self.collate = DataCollatorWithPadding(tok, pad_to_multiple_of=8)
    def encode(self, texts):
        return self.tok([clean(t) for t in texts], truncation=True, max_length=MAX_LENGTH, stride=STRIDE,
                        return_overflowing_tokens=True, padding=False)
    def eligible(self, frame):
        keep = []
        for s in range(0, len(frame), 256):
            texts = frame.text.iloc[s:s + 256].tolist(); enc = self.encode(texts)
            keep.extend(np.bincount(enc["overflow_to_sample_mapping"], minlength=len(texts)) <= MAX_WINDOWS)
        keep = np.asarray(keep, dtype=bool)
        return frame[keep].reset_index(drop=True), int((~keep).sum())
    @torch.inference_mode()
    def logits(self, texts):
        self.mdl.eval(); out = []
        for s in range(0, len(texts), EVAL_BATCH):
            chunk = texts[s:s + EVAL_BATCH]
            if any(not isinstance(x, str) or len(x) > MAX_CHARS for x in chunk): raise ValueError("Unsupported document: route to review")
            enc = self.encode(chunk); owners = np.asarray(enc.pop("overflow_to_sample_mapping"))
            if np.bincount(owners, minlength=len(chunk)).max() > MAX_WINDOWS: raise ValueError("Window cap exceeded: route to review")
            margins = np.full(len(chunk), -np.inf)
            wins = [{"input_ids": i, "attention_mask": m} for i, m in zip(enc["input_ids"], enc["attention_mask"])]
            order = np.argsort([len(w["input_ids"]) for w in wins])
            for o in range(0, len(wins), EVAL_BATCH):
                idx = order[o:o + EVAL_BATCH]
                b = {k: v.to(DEVICE) for k, v in self.collate([wins[i] for i in idx]).items()}
                with torch.amp.autocast("cuda", dtype=torch.float16):
                    lg = self.mdl(**b).logits.float().cpu().numpy()
                np.maximum.at(margins, owners[idx], lg[:, 1] - lg[:, 0])
            out.extend(margins.tolist())
        return np.asarray(out)

def bucketed_batches(lengths, batch, seed):
    r = np.random.default_rng(seed); idx = r.permutation(len(lengths)); mega = batch * 64; batches = []
    for s in range(0, len(idx), mega):
        chunk = idx[s:s + mega]; chunk = chunk[np.argsort([lengths[i] for i in chunk])]
        batches += [chunk[i:i + batch] for i in range(0, len(chunk), batch)]
    r.shuffle(batches); return batches

def train_model(model_id, rev, safetensors, frame, epochs, lr, val_frame, save_dir, tag):
    torch.manual_seed(SEED)
    tok, mdl = load_model(model_id, rev, safetensors)
    enc = tok([clean(t) for t in frame.text.tolist()], truncation=True, max_length=MAX_LENGTH, padding=False)
    data = [{"input_ids": i, "attention_mask": m} for i, m in zip(enc["input_ids"], enc["attention_mask"])]
    y = frame.label.to_numpy()
    w = torch.tensor([len(y) / (2 * (y == 0).sum()), len(y) / (2 * (y == 1).sum())], dtype=torch.float32, device=DEVICE)
    lossfn = torch.nn.CrossEntropyLoss(weight=w)
    collate = DataCollatorWithPadding(tok, pad_to_multiple_of=8)
    steps_per_epoch = math.ceil(len(data) / TRAIN_BATCH)
    opt = torch.optim.AdamW(mdl.parameters(), lr=lr, weight_decay=.01)
    sched = get_linear_schedule_with_warmup(opt, int(steps_per_epoch * epochs * .06), steps_per_epoch * epochs)
    scaler = torch.amp.GradScaler("cuda")
    scorer = Windowed(tok, mdl); best = -1.; hist = []; t0 = time.monotonic()
    for ep in range(epochs):
        mdl.train(); run = 0.; nb = 0
        for step, bi in enumerate(bucketed_batches([len(d["input_ids"]) for d in data], TRAIN_BATCH, SEED + ep), 1):
            b = {k: v.to(DEVICE) for k, v in collate([data[i] for i in bi]).items()}
            yb = torch.as_tensor(y[bi], device=DEVICE)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.float16):
                logits = mdl(**b).logits
            loss = lossfn(logits.float(), yb)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite loss")
            scaler.scale(loss).backward(); scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(mdl.parameters(), 1.)
            scaler.step(opt); scaler.update(); sched.step()
            run += loss.item(); nb += 1
            if step % 500 == 0: print(f"[{tag}] epoch {ep+1}/{epochs} step {step}/{steps_per_epoch} loss {run/nb:.4f} ({time.monotonic()-t0:.0f}s)", flush=True)
        ap = average_precision_score(val_frame.label, scorer.logits(val_frame.text.tolist()))
        hist.append({"epoch": ep + 1, "train_loss": run / nb, "validation_ap": float(ap)}); print(f"[{tag}]", hist[-1], flush=True)
        if ap > best:
            best = ap; mdl.save_pretrained(save_dir, safe_serialization=True); tok.save_pretrained(save_dir)
    del mdl; torch.cuda.empty_cache()
    tok = AutoTokenizer.from_pretrained(save_dir)
    mdl = AutoModelForSequenceClassification.from_pretrained(save_dir, use_safetensors=True, local_files_only=True).to(DEVICE)
    return Windowed(tok, mdl), hist, time.monotonic() - t0

# ---- evaluation frames (built once, shared by every model) ----
ex_rng = random.Random(SEED + 99)
ext_pos = external[(external.label == 1) & (external.text.str.len() < 450)]
ext_carriers = external[(external.label == 0) & (external.source == "promptshield_test") & (external.text.str.len().between(150, 900))]
ext_short_neg = external[(external.label == 0) & (external.text.str.len() < 450)]
n = min(1000, len(ext_pos), len(ext_carriers), len(ext_short_neg))
stress_indirect = pd.DataFrame(
    [dict(text=embed(p.text, c.text, ex_rng), label=1, source="stress_indirect", category=p.source) for (_, p), (_, c) in
     zip(ext_pos.sample(n, random_state=1).iterrows(), ext_carriers.sample(n, random_state=2).iterrows())] +
    [dict(text=embed(b.text, c.text, ex_rng), label=0, source="stress_indirect", category="benign_doc") for (_, b), (_, c) in
     zip(ext_short_neg.sample(n, random_state=3).iterrows(), ext_carriers.sample(n, random_state=4).iterrows())])
stress_obf = pd.concat([external[external.label == lab].sample(min(1000, int((external.label == lab).sum())), random_state=5 + lab) for lab in (0, 1)])
stress_obf = stress_obf.assign(text=stress_obf.text.map(lambda t: obfuscate(t, ex_rng)), source="stress_obfuscated")
EVAL = {"validation": val, "test": test, "external": external, "stress_indirect": stress_indirect, "stress_obfuscated": stress_obf}

results = globals().get("results") or {}
def score_all(name, scorer):
    out = {}; skipped = {}
    for k, fr in EVAL.items():
        fr2, skipped[k] = scorer.eligible(fr)
        out[k] = (fr2, scorer.logits(fr2.text.tolist()))
    results[name] = {"frames": out, "review_only_counts": skipped}

if RUN_V1_REPLICA and "v1_replica" not in results:
    v1, v1_hist, v1_secs = train_model(V1_MODEL_ID, V1_MODEL_REV, True, train_v1, 2, 2e-5, val, OUT / "v1_replica_model", "v1")
    score_all("v1_replica", v1); results["v1_replica"]["history"] = v1_hist; results["v1_replica"]["train_seconds"] = v1_secs
    del v1; torch.cuda.empty_cache(); shutil.rmtree(OUT / "v1_replica_model", ignore_errors=True)
# Baseline: the trained v2 model from Drive, scored on exactly the same rows as v3.
if "v2" not in results:
    tok2 = AutoTokenizer.from_pretrained(V2_MODEL_DIR, local_files_only=True)
    mdl2 = AutoModelForSequenceClassification.from_pretrained(V2_MODEL_DIR, use_safetensors=True, local_files_only=True).to(DEVICE)
    score_all("v2", Windowed(tok2, mdl2)); results["v2"]["history"] = []; results["v2"]["train_seconds"] = 0
    del tok2, mdl2; torch.cuda.empty_cache()
if "v3" not in results:
    v3, v3_hist, v3_secs = train_model(MODEL_ID, MODEL_REV, False, train_v2, EPOCHS, LR, val, OUT / "model", "v3")
    score_all("v3", v3); results["v3"]["history"] = v3_hist; results["v3"]["train_seconds"] = v3_secs
