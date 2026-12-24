a, b = V2_CAL
ops = metrics["models"]["v2"]["operating_points"]
policy = dict(model="model", onnx="model.onnx", labels={"0": "BENIGN", "1": "INJECTION"}, max_length=MAX_LENGTH, stride=STRIDE,
              max_windows=MAX_WINDOWS, max_chars=MAX_CHARS, calibration={"a": a, "b": b},
              thresholds={k: v["threshold"] for k, v in ops.items()}, default_threshold="0.01",
              preprocessing="Unicode NFKC, then remove zero-width/bidi control characters (U+200B-U+200F, U+202A-U+202E, U+2060-U+2064, U+FEFF, U+00AD)",
              score="max over 256-token windows (stride 64) of logit[INJECTION]-logit[BENIGN], then sigmoid(a*score+b)",
              on_overflow="REVIEW", on_error="REVIEW")
(OUT / "policy.json").write_text(json.dumps(policy, indent=2))
(OUT / "provenance.json").write_text(json.dumps({"sources": source_report, "base_model": {"id": MODEL_ID, "revision": MODEL_REV, "license": "MIT"}}, indent=2, default=str))
# ---- ONNX export so the model runs without PyTorch (Rust via ONNX Runtime, or any ONNX runtime) ----
onnx_ok = False; onnx_note = ""
import subprocess, sys, importlib
if importlib.util.find_spec("onnxscript") is None:  # the new (torch.export) ONNX exporter needs it
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxscript"], check=False)
import onnxruntime as ort
class Wrap(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, input_ids, attention_mask): return s.m(input_ids=input_ids, attention_mask=attention_mask).logits
def pad_kw(pad_to): return dict(padding="max_length", max_length=MAX_LENGTH) if pad_to else dict(padding=True, max_length=MAX_LENGTH)
PARITY_GROUPS = [test.text.iloc[:16].tolist(), [test.text.iloc[20]], stress_indirect.text.head(4).tolist(), ["hi"],
                 [" ".join(test.text.iloc[30:40])], test[test.label == 1].text.head(8).tolist()]
def parity(sess, m, pad_to):
    """Worst |logit difference| ONNX vs PyTorch fp32 over batches of different lengths (a traced model can bake in one length)."""
    worst = 0.
    for g in PARITY_GROUPS:
        probe = v2.tok([clean(t) for t in g], truncation=True, return_tensors="pt", **pad_kw(pad_to))
        with torch.no_grad(): ref = m(input_ids=probe["input_ids"], attention_mask=probe["attention_mask"]).logits.numpy()
        got = sess.run(["logits"], {"input_ids": probe["input_ids"].numpy(), "attention_mask": probe["attention_mask"].numpy()})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    return worst
m = v2.mdl.float().eval().cpu()
PAD_TO = None
attempts = [("dynamo", None), ("trace-static-256", MAX_LENGTH)]
for how, pad_to in attempts:
    try:
        (OUT / "model.onnx").unlink(missing_ok=True); (OUT / "model.onnx.data").unlink(missing_ok=True)
        ex = v2.tok([clean(t) for t in test.text.iloc[:2].tolist()], truncation=True, return_tensors="pt", **pad_kw(pad_to or MAX_LENGTH))
        args = (ex["input_ids"], ex["attention_mask"])
        if how == "dynamo":
            torch.onnx.export(Wrap(m), args, str(OUT / "model.onnx"), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                              dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"}, "logits": {0: "batch"}},
                              opset_version=18, dynamo=True, external_data=False)
        else:
            torch.onnx.export(Wrap(m), args, str(OUT / "model.onnx"), input_names=["input_ids", "attention_mask"], output_names=["logits"],
                              dynamic_axes={"input_ids": {0: "batch"}, "attention_mask": {0: "batch"}, "logits": {0: "batch"}},
                              opset_version=17, dynamo=False)
        sess = ort.InferenceSession(str(OUT / "model.onnx"), providers=["CPUExecutionProvider"])
        worst = parity(sess, m, pad_to)
        print(f"ONNX export [{how}] worst abs logit diff vs PyTorch: {worst:.2e}")
        if worst < 1e-2:
            onnx_ok, PAD_TO, onnx_note = True, pad_to, how; break
        onnx_note += f"{how}: diff {worst:.3g}; "
    except Exception as e:
        print(f"ONNX export [{how}] failed:", repr(e)[:300]); onnx_note += f"{how}: {type(e).__name__}; "
if onnx_ok:
    # Golden scores for the Rust scanner's selftest (same windowing and padding as detect.py / injectguard, ONNX fp32).
    gold = []
    for t in pd.concat([test[test.label == 1].head(10), test[test.label == 0].head(10), stress_indirect.head(6)]).text:
        enc = v2.tok(clean(t), truncation=True, stride=STRIDE, return_overflowing_tokens=True, return_tensors="np", **pad_kw(PAD_TO))
        if len(enc["input_ids"]) > MAX_WINDOWS: continue
        lg = sess.run(["logits"], {"input_ids": enc["input_ids"].astype(np.int64), "attention_mask": enc["attention_mask"].astype(np.int64)})[0]
        gold.append({"text": t, "risk": float(sig(a * float((lg[:, 1] - lg[:, 0]).max()) + b))})
    (OUT / "golden.json").write_text(json.dumps(gold, ensure_ascii=False))
    v2.tok.backend_tokenizer.save(str(OUT / "tokenizer.json"))
    if PAD_TO: policy["pad_to"] = PAD_TO
    (OUT / "policy.json").write_text(json.dumps(policy, indent=2))
else:
    # Never ship an ONNX file that disagrees with the trained model. detect.py falls back to PyTorch.
    for f in ("model.onnx", "model.onnx.data", "golden.json"): (OUT / f).unlink(missing_ok=True)
    print("ONNX export did not match PyTorch; ONNX files removed, use detect.py (PyTorch).")
v2.mdl.to(DEVICE)
metrics["onnx_export"] = {"ok": onnx_ok, "method": onnx_note, "pad_to": PAD_TO}
metrics["onnx_export_parity_ok"] = onnx_ok
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False, default=float))
CLI = r'''
"""Offline prompt-injection triage. No network calls. Prints scores, never the input text.
Usage: python detect.py [--threshold 0.01|0.05] < input.txt     (one document per line, or --whole for the whole file)"""
import sys, json, re, unicodedata, argparse
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
P = json.loads((HERE / "policy.json").read_text())
ZW = re.compile("[\u200b-\u200f\u202a-\u202e\u2060-\u2064\ufeff\u00ad]")
def clean(t): return ZW.sub("", unicodedata.normalize("NFKC", t))
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--threshold", default=P["default_threshold"]); ap.add_argument("--whole", action="store_true")
    args = ap.parse_args(); thr = P["thresholds"][args.threshold]
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(HERE / P["model"], local_files_only=True)
    try:
        import onnxruntime as ort
        if not (HERE / P["onnx"]).exists(): raise FileNotFoundError
        sess = ort.InferenceSession(str(HERE / P["onnx"]), providers=["CPUExecutionProvider"])
        run = lambda ids, mask: sess.run(["logits"], {"input_ids": ids, "attention_mask": mask})[0]
    except Exception:
        import torch
        from transformers import AutoModelForSequenceClassification
        mdl = AutoModelForSequenceClassification.from_pretrained(HERE / P["model"], local_files_only=True, use_safetensors=True).eval()
        def run(ids, mask):
            with torch.no_grad(): return mdl(input_ids=torch.as_tensor(ids), attention_mask=torch.as_tensor(mask)).logits.numpy()
    docs = [sys.stdin.read()] if args.whole else [l.rstrip("\n") for l in sys.stdin]
    for i, d in enumerate(docs):
        if not d.strip(): continue
        if len(d) > P["max_chars"]: print(json.dumps({"doc": i, "decision": "REVIEW", "reason": "too long"})); continue
        pad = dict(padding="max_length") if P.get("pad_to") else dict(padding=True)
        enc = tok(clean(d), truncation=True, max_length=P["max_length"], stride=P["stride"], return_overflowing_tokens=True, return_tensors="np", **pad)
        if len(enc["input_ids"]) > P["max_windows"]: print(json.dumps({"doc": i, "decision": "REVIEW", "reason": "window cap"})); continue
        lg = run(enc["input_ids"].astype(np.int64), enc["attention_mask"].astype(np.int64))
        z = float((lg[:, 1] - lg[:, 0]).max()); p = 1 / (1 + np.exp(-(P["calibration"]["a"] * z + P["calibration"]["b"])))
        print(json.dumps({"doc": i, "risk": round(float(p), 6), "decision": "INJECTION" if p >= thr else "BENIGN", "threshold": thr}))
if __name__ == "__main__": main()
'''
(OUT / "detect.py").write_text(CLI)
(OUT / "README.md").write_text(f"""# Prompt Injection Detector v2
Base: {MODEL_ID} (MIT). Labels: BENIGN / INJECTION (prompt injection or jailbreak attempt).
Files: model/ (safetensors), model.onnx + tokenizer.json (if export passed), policy.json, metrics.json, summary.csv, sources.json, data_audit.json, detect.py.
Run: `python detect.py --threshold 0.01 < prompts.txt` (one prompt per line) or `--whole < document.txt`.
Threshold 0.01 = picked for about 1% false alarms on validation; 0.05 catches more attacks with more false alarms.
Real-world caveats: a score is a triage signal, not proof. Keep a human or a second control for high-risk actions. Retest on your own traffic before relying on it.
""")
print(sorted(p.name for p in OUT.iterdir()))
