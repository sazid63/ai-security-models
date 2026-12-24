import shutil
zip_path = shutil.make_archive("/content/prompt-injection-detector-v3", "zip", OUT)
dest = Path("/content/drive/MyDrive/colab-models/prompt-injection-v3"); dest.mkdir(parents=True, exist_ok=True)
shutil.copytree(OUT, dest / "files", dirs_exist_ok=True)
for stale in ("model.onnx", "model.onnx.data", "golden.json"):  # never leave an ONNX file on Drive that failed the parity check
    if not (OUT / stale).exists(): (dest / "files" / stale).unlink(missing_ok=True)
print("Saved to Drive:", dest, sorted(p.name for p in (dest / "files").iterdir()))
