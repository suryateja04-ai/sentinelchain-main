"""Shared Phase-III helpers: rebuild the Phase-II patient split and line up saved window scores
with every hour of every patient, so patient-level and PhysioNet utility metrics can be computed.

Nothing here retrains a model. Window scores come from the Phase-II scoring run
(<hospital>_<split>.npz: y, p, pid, hour, raw_<model>, cal_<model>)."""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from fedsepsis.config import LABEL_LEAD_HOURS, WINDOW
from fedsepsis.data import load_hospital, split_patients

from .utility import best_and_inaction, patient_utility

MODELS = ["mb_tcn", "cnn_rnn", "event_lstm", "lstm", "transformer", "xgb_ensemble5", "lstm_deep_gbm", "lightgbm"]
FOLDERS = {"A": "training_setA", "B": "training_setB"}
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def load_split(data_root: str, hospital: str):
    pats = load_hospital(os.path.join(data_root, FOLDERS[hospital]))
    return dict(zip(("train", "val", "test"), split_patients(pats))), len(pats)


def oof_stacking(npz: dict, models=MODELS, folds: int = 5) -> np.ndarray:
    """Patient-grouped out-of-fold stacking probabilities on validation windows: the same
    meta-learner (logistic regression on base-model log-odds) the deployed code uses, but each
    window is scored by a meta-learner that never saw its patient."""
    Z = np.stack([logit(npz[f"raw_{m}"]) for m in models], 1)
    y, g = npz["y"], npz["pid"]
    oof = np.zeros(len(y))
    for tr, te in GroupKFold(n_splits=folds).split(Z, y, g):
        oof[te] = LogisticRegression(max_iter=2000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
    return oof


@dataclass
class PatientScores:
    """One record per patient: labels for every ICU row and the score at every scored row."""
    pid: str
    y: np.ndarray            # (T,) SepsisLabel per row
    score: np.ndarray        # (T,) NaN where the system made no prediction
    septic: bool
    onset: int | None        # PhysioNet t_sepsis = first positive row + 6 (row index)
    best_u: float
    none_u: float


def patient_scores(patients, npz_y, npz_p, npz_pid, npz_hour) -> list[PatientScores]:
    by = {}
    order = np.argsort(npz_pid, kind="stable")
    pid_s, hour_s, p_s = npz_pid[order], npz_hour[order], npz_p[order]
    bounds = np.flatnonzero(np.r_[True, pid_s[1:] != pid_s[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        by[pid_s[a]] = (hour_s[a:b], p_s[a:b])
    out = []
    for pat in patients:
        T = len(pat.y)
        s = np.full(T, np.nan)
        if pat.pid in by:
            h, p = by[pat.pid]
            s[h] = p
        septic = bool(pat.y.max() > 0)
        onset = int(np.argmax(pat.y)) + LABEL_LEAD_HOURS if septic else None
        b, n = best_and_inaction(pat.y)
        out.append(PatientScores(pat.pid, pat.y.astype(int), s, septic, onset, b, n))
    return out


def window_metrics(y, alert):
    y = np.asarray(y).astype(bool); a = np.asarray(alert).astype(bool)
    tp = int((a & y).sum()); fp = int((a & ~y).sum()); fn = int((~a & y).sum()); tn = int((~a & ~y).sum())
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1)
    f = lambda b: (1 + b * b) * prec * sens / max(b * b * prec + sens, 1e-12)
    return {"tp": tp, "fp": fp, "tn": tn, "fn": fn, "sensitivity": sens, "specificity": spec, "precision": prec,
            "npv": tn / max(tn + fn, 1), "accuracy": (tp + tn) / max(tp + fp + tn + fn, 1), "f1": f(1), "f2": f(2),
            "alerts_per_100_windows": 100 * (tp + fp) / max(tp + fp + tn + fn, 1)}


def patient_metrics(ps: list[PatientScores], thr: float, alert_fn=None) -> dict:
    """Patient-level early warning, false-alert burden and PhysioNet utility at one threshold.
    alert_fn(score_row_array, thr) -> boolean alert per row (default: score >= thr)."""
    alert_fn = alert_fn or (lambda s, t: np.nan_to_num(s, nan=-1) >= t)
    n_sep = flag = flag6 = in_window = unreachable = 0
    leads, obs, best, none = [], [], [], []
    non = fa = 0; fp_hours = non_hours = 0; fa_events = 0
    for p in ps:
        a = alert_fn(p.score, thr)
        obs.append(patient_utility(p.y, a)); best.append(p.best_u); none.append(p.none_u)
        if p.septic:
            n_sep += 1
            pre = np.flatnonzero(a[:p.onset]) if p.onset > 0 else np.array([], int)
            if p.onset <= WINDOW - 1:
                unreachable += 1
            if len(pre):
                flag += 1
                lead = p.onset - pre.min()
                leads.append(lead)
                flag6 += int(np.any(a[:max(p.onset - 5, 0)]))
                in_window += int(np.any(a[max(p.onset - 12, 0):p.onset]))
        else:
            non += 1
            scored = ~np.isnan(p.score)
            non_hours += int(scored.sum()); fp_hours += int(a.sum())
            fa += int(a.any())
            fa_events += int(np.sum(a[1:] & ~a[:-1]) + (a[0] if len(a) else 0))
    leads = np.array(leads, float)
    from .utility import normalized_utility
    return {"threshold": thr, "sepsis_patients": n_sep, "flagged_before_onset": flag, "flagged_rate": flag / max(n_sep, 1),
            "flagged_6h": flag6, "flagged_6h_rate": flag6 / max(n_sep, 1),
            "alert_in_12h_before_onset": in_window, "alert_in_12h_rate": in_window / max(n_sep, 1),
            "onset_before_first_window": unreachable,
            "median_lead_h": float(np.median(leads)) if len(leads) else None,
            "lead_q1_h": float(np.percentile(leads, 25)) if len(leads) else None,
            "lead_q3_h": float(np.percentile(leads, 75)) if len(leads) else None,
            "leads_over_48h": int((leads > 48).sum()),
            "non_sepsis_patients": non, "false_alert_patients": fa, "false_alert_rate": fa / max(non, 1),
            "false_alert_hours_per_100_patient_hours": 100 * fp_hours / max(non_hours, 1),
            "false_alert_hours_per_patient_day": 24 * fp_hours / max(non_hours, 1),
            "false_alert_episodes_per_patient_day": 24 * fa_events / max(non_hours, 1),
            "utility": normalized_utility(np.array(obs), np.array(best), np.array(none)),
            "_per_patient": {"obs": obs, "best": best, "none": none}}
