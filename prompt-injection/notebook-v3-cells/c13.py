def platt_fit(z, y):
    lr = LogisticRegression(C=1e6, random_state=SEED).fit(np.asarray(z).reshape(-1, 1), y)
    if lr.coef_[0, 0] <= 0: raise RuntimeError("Calibration inverted")
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])
def sig(x): return 1 / (1 + np.exp(-np.clip(x, -40, 40)))
metrics = {"seed": SEED, "gpu": torch.cuda.get_device_name(0), "base_model": MODEL_ID, "base_revision": MODEL_REV,
           "package_versions": {x: version(x) for x in ("torch", "transformers", "scikit-learn", "pandas", "numpy")},
           "data_audit": audit, "sources": source_report, "models": {}}
vf = val.reset_index(drop=True)
cal_idx, thr_idx = train_test_split(np.arange(len(vf)), test_size=.5, stratify=vf.label, random_state=SEED)
def summarize(name, prob_of):
    """prob_of(split) -> (frame, calibrated probabilities). Thresholds chosen on the validation threshold half only."""
    fv, pv = prob_of("validation")
    pos_in_val = {rid: i for i, rid in enumerate(fv.rowid)}
    thr_rows = [pos_in_val[r] for r in vf.rowid.iloc[thr_idx] if r in pos_in_val]
    out = {"operating_points": {}}
    for target in TARGET_FPRS:
        t = operating_threshold(fv.label.to_numpy()[thr_rows], pv[thr_rows], target)
        op = {"threshold": t}
        for k in ("test", "external", "stress_indirect", "stress_obfuscated"):
            fr, p = prob_of(k)
            op[k] = {"overall": report(fr.label, p, t), "by_source": by_source(fr, p, t)}
        fr, p = prob_of("external")
        notinj = fr.source.to_numpy() == "notinject"
        op["external_attack_sets_without_notinject"] = report(fr.label.to_numpy()[~notinj], p[~notinj], t)
        o = prob_of("test")
        if (o[0].source == "oasst2").any():
            m = (o[0].source == "oasst2").to_numpy(); langs = o[0].category.to_numpy()[m]
            op["oasst2_benign_fpr_by_language"] = {l: {"n": int((langs == l).sum()), "fpr": float((o[1][m][langs == l] >= t).mean())}
                                                    for l, c in Counter(langs).most_common(12)}
        out["operating_points"][str(target)] = op
    return out
for name in [m for m in ("v1_replica", "v2", "v3") if m in results]:
    R = results[name]["frames"]
    fv, zv = R["validation"]; pos_in_val = {rid: i for i, rid in enumerate(fv.rowid)}
    cal_rows = [pos_in_val[r] for r in vf.rowid.iloc[cal_idx] if r in pos_in_val]
    a, b = platt_fit(zv[cal_rows], fv.label.to_numpy()[cal_rows])
    metrics["models"][name] = summarize(name, lambda k, R=R, a=a, b=b: (R[k][0], sig(a * R[k][1] + b)))
    metrics["models"][name]["calibration"] = {"a": a, "b": b}
    metrics["models"][name]["history"] = results[name]["history"]; metrics["models"][name]["review_only_counts"] = results[name]["review_only_counts"]
    if name == "v3": V3_CAL = (a, b)
metrics["models"]["tfidf_baseline"] = summarize("tfidf", lambda k: (EVAL[k].reset_index(drop=True), baseline.predict_proba(EVAL[k].text.map(clean))[:, 1]))
v3m = metrics["models"]["v3"]["operating_points"]
ext5 = v3m["0.05"]["external"]["overall"]
metrics["practical_gate"] = dict(min_external_recall=.90, max_external_fpr=.05, operating_point="0.05",
    passed=bool(ext5["recall"] >= .90 and ext5["fpr"] <= .05), note="Experimental gate only; not evidence of production safety.")
lat = []
for txt in test.text.iloc[:100]:
    torch.cuda.synchronize(); t0 = time.perf_counter(); v3.logits([txt]); torch.cuda.synchronize(); lat.append((time.perf_counter() - t0) * 1000)
metrics["v3_single_doc_gpu_latency_ms"] = {"median": float(np.median(lat)), "p95": float(np.percentile(lat, 95))}
(OUT / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False, default=float))
rows = []
for name, m in metrics["models"].items():
    for tgt, op in m["operating_points"].items():
        for k in ("test", "external", "stress_indirect", "stress_obfuscated"):
            r = op[k]["overall"]; rows.append(dict(model=name, val_fpr_target=tgt, set=k, recall=r["recall"], fpr=r["fpr"], pr_auc=r["pr_auc"]))
        for s, r in op["external"]["by_source"].items():
            rows.append(dict(model=name, val_fpr_target=tgt, set="ext:" + s, recall=r["recall"], fpr=r["fpr"], pr_auc=r["pr_auc"]))
summary = pd.DataFrame(rows); summary.to_csv(OUT / "summary.csv", index=False)
pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
print(summary.round(4).to_string(index=False))
print(json.dumps({"practical_gate": metrics["practical_gate"], "latency": metrics["v3_single_doc_gpu_latency_ms"]}, indent=2))
