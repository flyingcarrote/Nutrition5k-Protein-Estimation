"""A 768-to-30 logistic probe on the released DINOv2 CLS features."""
import numpy as np
from scipy.special import expit
from sklearn.metrics import average_precision_score


def fit(x, y, seed, max_epochs=40, validation=None, patience=8):
    rng = np.random.default_rng(seed)
    weights = rng.normal(0, 1 / np.sqrt(x.shape[1]), (x.shape[1], y.shape[1])).astype(np.float32)
    bias = np.zeros(y.shape[1], np.float32)
    params = [weights, bias]
    first = [np.zeros_like(v) for v in params]
    second = [np.zeros_like(v) for v in params]
    best_score, best_epoch, best, history, step = -1., 0, None, [], 0
    for epoch in range(1, max_epochs + 1):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 64):
            ix = order[start:start + 64]
            error = (expit(x[ix] @ weights + bias) - y[ix]) / (len(ix) * y.shape[1])
            grads = [x[ix].T @ error, error.sum(axis=0)]
            step += 1
            for k, (param, grad) in enumerate(zip(params, grads)):
                first[k] = .9 * first[k] + .1 * grad
                second[k] = .999 * second[k] + .001 * grad ** 2
                if k == 0:
                    param *= 1 - 1e-3 * 1e-4
                param -= 1e-3 * (first[k] / (1 - .9 ** step)) / (np.sqrt(second[k] / (1 - .999 ** step)) + 1e-8)
        if validation is None:
            continue
        xv, yv = validation
        score = float(average_precision_score(yv, xv @ weights + bias))
        history.append(score)
        if score > best_score:
            best_score, best_epoch, best = score, epoch, (weights.copy(), bias.copy())
        if epoch - best_epoch >= patience:
            break
    if best is None:
        return weights, bias, max_epochs, history
    return best[0], best[1], best_epoch, history


def predict(x, w, b):
    return expit(x @ w + b)
