"""Validation thresholds and multi-label classification metrics."""
import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_recall_curve, roc_auc_score

from src.data.problem_a import labels


def thresholds(y, p):
    cuts = []
    for truth, prob in zip(y.T, p.T):
        if not truth.any():
            cuts.append(float(np.nextafter(1., 2.)))
            continue
        precision, recall, candidates = precision_recall_curve(truth, prob)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        cuts.append(float(candidates[f1.argmax()]))
    return cuts


def metrics(ds, p, cuts):
    y = labels(ds)
    result = {"mAP": float(average_precision_score(y, p))}
    for suffix, t in [("", cuts), ("_0.5", 0.5)]:
        pred = p >= t
        for avg in ("micro", "macro"):
            result[f"{avg}_F1{suffix}"] = float(f1_score(y, pred, average=avg, zero_division=0))
    hp = [ds.ingr_columns.index(c) for c in ds.meta["high_protein_columns"]]
    pred = p >= cuts
    result["high_protein_micro_recall"] = float((y[:, hp] * pred[:, hp]).sum() / y[:, hp].sum())
    rows = []
    for j, name in enumerate(ds.ingr_columns):
        target = y[:, j]
        rows.append({"column": name, "positive_dishes": int(target.sum()),
                     "AP": float(average_precision_score(target, p[:, j])) if target.any() else None,
                     "ROC_AUC": float(roc_auc_score(target, p[:, j])) if target.min() < target.max() else None,
                     "threshold": cuts[j], "FP": int((pred[:, j] & (target == 0)).sum()),
                     "FN": int((~pred[:, j] & (target == 1)).sum())})
    return result, rows
