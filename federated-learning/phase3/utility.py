"""PhysioNet/CinC 2019 Challenge utility score.

A vectorised re-implementation of `compute_prediction_utility` and the normalisation in the
official `evaluate_sepsis_score.py` (physionetchallenges/evaluation-2019), with the official
defaults: dt_early = -12, dt_optimal = -6, dt_late = 3, max_u_tp = 1, min_u_fn = -2,
u_fp = -0.05, u_tn = 0. tests/test_phase3.py checks it against a line-by-line port of the
official loop.

Labels and predictions are per ICU row (hour) of one patient, for EVERY row of the record:
rows where the system makes no prediction (e.g. before the first full window) count as 0.
The official t_sepsis is argmax(labels) - dt_optimal = first positive row + 6.
"""
from __future__ import annotations

import numpy as np

DT_EARLY, DT_OPTIMAL, DT_LATE = -12, -6, 3.0
MAX_U_TP, MIN_U_FN, U_FP, U_TN = 1.0, -2.0, -0.05, 0.0
M1 = MAX_U_TP / (DT_OPTIMAL - DT_EARLY); B1 = -M1 * DT_EARLY
M2 = -MAX_U_TP / (DT_LATE - DT_OPTIMAL); B2 = -M2 * DT_LATE
M3 = MIN_U_FN / (DT_LATE - DT_OPTIMAL); B3 = -M3 * DT_OPTIMAL


def patient_utility(labels: np.ndarray, pred: np.ndarray) -> float:
    labels = np.asarray(labels); pred = np.asarray(pred).astype(bool)
    n = len(labels)
    t = np.arange(n, dtype=float)
    if labels.any():
        ts = float(np.argmax(labels) - DT_OPTIMAL)
        rel = t - ts
        live = t <= ts + DT_LATE
        early = rel <= DT_OPTIMAL
        u_tp = np.where(early, np.maximum(M1 * rel + B1, U_FP), M2 * rel + B2)
        u_fn = np.where(early, 0.0, M3 * rel + B3)
        return float(np.sum(np.where(live, np.where(pred, u_tp, u_fn), 0.0)))
    return float(np.sum(np.where(pred, U_FP, U_TN)))


def best_and_inaction(labels: np.ndarray) -> tuple[float, float]:
    n = len(labels)
    best = np.zeros(n, bool)
    if np.any(labels):
        ts = int(np.argmax(labels) - DT_OPTIMAL)
        best[max(0, ts + DT_EARLY): min(int(ts + DT_LATE) + 1, n)] = True
    return patient_utility(labels, best), patient_utility(labels, np.zeros(n, bool))


def normalized_utility(observed: np.ndarray, best: np.ndarray, inaction: np.ndarray) -> float:
    """Sums over patients, normalised as in the official script."""
    o, b, i = float(np.sum(observed)), float(np.sum(best)), float(np.sum(inaction))
    return (o - i) / (b - i)
