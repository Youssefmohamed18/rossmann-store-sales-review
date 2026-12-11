"""Metrics and simple, consistently defined evaluation summaries."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import r2_score


def evaluate_predictions(actual, predicted) -> dict:
    """Return MAE, RMSE, RMSPE and R2 for aligned sales arrays.

    MAE/RMSE/R2 include every supplied row. RMSPE is calculated only where
    actual Sales is strictly positive; its denominator and the excluded count
    are returned so zero-sales handling stays transparent. RMSPE is a percent.
    """
    y = np.asarray(actual, dtype="float64").reshape(-1)
    p = np.asarray(predicted, dtype="float64").reshape(-1)
    if y.shape != p.shape:
        raise ValueError("actual and predicted must have identical lengths")
    if not len(y):
        raise ValueError("actual and predicted must not be empty")
    if not (np.isfinite(y).all() and np.isfinite(p).all()):
        raise ValueError("actual and predicted must contain only finite values")
    if (y < 0).any():
        raise ValueError("Sales actuals must be non-negative")
    positive = y > 0
    rmspe = (
        float(np.sqrt(np.mean(np.square((p[positive] - y[positive]) / y[positive]))) * 100)
        if positive.any() else float("nan")
    )
    return {
        "MAE": float(np.mean(np.abs(p - y))),
        "RMSE": float(np.sqrt(np.mean(np.square(p - y)))),
        "RMSPE": rmspe,
        "R2": float(r2_score(y, p)) if len(y) > 1 else float("nan"),
        "n_records": int(len(y)),
        "n_positive_actual": int(positive.sum()),
        "n_zero_actual_excluded_from_RMSPE": int((~positive).sum()),
    }
