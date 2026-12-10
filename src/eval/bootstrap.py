"""Plate-group bootstrap for average precision."""
import numpy as np


def bootstrap_map(y, p, weights):
    """Weighted AP at distinct score cutoffs for each clustered bootstrap sample."""
    out = np.zeros(len(weights))
    supported = np.zeros(len(weights), dtype=int)
    for truth, scores in zip(y.T, p.T):
        ix = np.argsort(-scores, kind="stable")
        boundaries = np.r_[scores[ix][1:] != scores[ix][:-1], True]
        w = weights[:, ix]
        tp = np.cumsum(w * truth[ix], axis=1)[:, boundaries]
        total = np.cumsum(w, axis=1)[:, boundaries]
        increments = np.diff(tp, prepend=0, axis=1)
        numerator = (increments * tp / np.maximum(total, 1)).sum(axis=1)
        out += numerator / np.maximum(tp[:, -1], 1)
        supported += tp[:, -1] > 0
    return out / np.maximum(supported, 1)
