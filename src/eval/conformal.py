"""P4 · split-conformal prediction intervals (proposal §6.7; Angelopoulos & Bates 2021, §1-2).

Calibrate on validation residuals, apply to test:
    absolute   r_i = |y_i - yhat_i|                    interval [yhat - q, yhat + q]          (lower bound clipped at 0)
    relative   r_i = |y_i - yhat_i| / max(yhat_i, 5 g)   interval yhat +- q_rel * max(yhat, 5 g)
    q = the ceil((n+1)(1-alpha))-th smallest residual (finite-sample guarantee: P(y in interval) >= 1 - alpha,
        provided calibration and test dishes are exchangeable).
"""
from __future__ import annotations

import math

import numpy as np

FLOOR = 5.0   # grams; keeps relative intervals from collapsing on near-zero predictions


def conformal_q(scores: np.ndarray, alpha: float = 0.1) -> float:
    n = len(scores)
    k = math.ceil((n + 1) * (1 - alpha))
    if k > n:
        return float("inf")
    return float(np.sort(scores)[k - 1])


def calibrate(y_val, yhat_val, alpha=0.1) -> dict:
    y_val, yhat_val = np.asarray(y_val, float), np.asarray(yhat_val, float)
    return {"alpha": alpha, "n_cal": int(len(y_val)),
            "q_abs": conformal_q(np.abs(y_val - yhat_val), alpha),
            "q_rel": conformal_q(np.abs(y_val - yhat_val) / np.maximum(yhat_val, FLOOR), alpha),
            "floor_g": FLOOR}


def intervals(yhat, cal: dict, kind: str = "abs"):
    yhat = np.asarray(yhat, float)
    half = cal["q_abs"] * np.ones_like(yhat) if kind == "abs" else cal["q_rel"] * np.maximum(yhat, FLOOR)
    return np.clip(yhat - half, 0, None), yhat + half


def evaluate(y, lo, hi) -> dict:
    y = np.asarray(y, float)
    cover = (y >= lo) & (y <= hi)
    return {"coverage": float(cover.mean()), "mean_width": float((hi - lo).mean()),
            "median_width": float(np.median(hi - lo)), "n": int(len(y))}
