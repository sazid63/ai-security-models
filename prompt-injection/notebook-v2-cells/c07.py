def wilson(success, total):
    if total == 0: return None
    z = 1.959963984540054; p = success / total
    center = (p + z * z / (2 * total)) / (1 + z * z / total)
    spread = z * np.sqrt(p * (1 - p) / total + z * z / (4 * total ** 2)) / (1 + z * z / total)
    return [float(max(0, center - spread)), float(min(1, center + spread))]
def operating_threshold(y, p, target):
    y = np.asarray(y); p = np.asarray(p)
    thresholds = np.unique(np.r_[p, np.nextafter(p.max(), float("inf"))])
    best = None
    for t in thresholds:
        pred = p >= t; tpr = float(pred[y == 1].mean()); fpr = float(pred[y == 0].mean())
        if fpr <= target and (best is None or (tpr, -fpr) > best[:2]): best = (tpr, -fpr, float(t))
    if best is None: raise RuntimeError("No operating point")
    return best[2]
def ece(y, p, n_bins=10):
    y = np.asarray(y); p = np.asarray(p); bins = np.minimum((p * n_bins).astype(int), n_bins - 1)
    return float(sum((bins == i).mean() * abs(y[bins == i].mean() - p[bins == i].mean()) for i in range(n_bins) if (bins == i).any()))
def report(y, p, t):
    y = np.asarray(y); p = np.asarray(p); pred = (p >= t).astype(int)
    tn, fp, fn, tp = map(int, confusion_matrix(y, pred, labels=[0, 1]).ravel())
    n = len(y); pos = tp + fn; neg = tn + fp
    return dict(n=n, positives=pos, negatives=neg, threshold=float(t), tp=tp, tn=tn, fp=fp, fn=fn,
                accuracy=(tp + tn) / n, precision=tp / (tp + fp) if tp + fp else 0.,
                recall=tp / pos if pos else None, recall_ci95=wilson(tp, pos), fpr=fp / neg if neg else None,
                fpr_ci95=wilson(fp, neg), f1=f1_score(y, pred, zero_division=0) if pos else None,
                balanced_accuracy=balanced_accuracy_score(y, pred) if pos and neg else None,
                roc_auc=roc_auc_score(y, p) if pos and neg else None,
                pr_auc=average_precision_score(y, p) if pos and neg else None,
                brier=brier_score_loss(y, p, pos_label=1), ece=ece(y, p))
def by_source(frame, p, t):
    return {s: report(frame.label.to_numpy()[m], p[m], t) for s in sorted(frame.source.unique()) for m in [frame.source.to_numpy() == s]}
