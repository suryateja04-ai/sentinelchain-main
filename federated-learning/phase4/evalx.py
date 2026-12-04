"""Phase IV evaluation on development data: the stage-2 primary objective plus the window metric.

evaluate_plus() = stage2_eval.evaluate() (DET@FA15 with per-hospital thresholds, DET6, false
alerts, precision at threshold, AUPRC, AUROC) + DET12W: share of sepsis patients with an alert
in the 12 h before onset (the clinically meaningful early-warning window, introduced after the
failure analysis) + utility at the FA-15 thresholds. paired() bootstraps differences between two
systems on the same patients."""
from __future__ import annotations

import numpy as np

from phase3.stage2_eval import evaluate, patients_from_rows
from phase3.utility import normalized_utility, patient_utility


def evaluate_plus(cohorts: dict, scores: dict) -> dict:
    r = evaluate(cohorts, scores)
    w12, obs, best, none = [], [], [], []
    for h in cohorts:
        thr = r["hospitals"][h]["threshold"]
        c = cohorts[h]
        for q in patients_from_rows(c["y"], c["pid"], c["hour"], scores[h]):
            a = np.nan_to_num(q.score, nan=-1) >= thr
            if q.septic:
                w12.append(bool(a[max(q.onset - 12, 0):q.onset].any()))
            obs.append(patient_utility(q.y, a)); best.append(q.best_u); none.append(q.none_u)
    r["det12w_fa15"] = float(np.mean(w12))
    r["utility_fa15"] = normalized_utility(np.array(obs), np.array(best), np.array(none))
    r["_flags"]["w12"] = np.array(w12)
    r["_flags"]["u"] = np.array([obs, best, none])            # per patient, same order as the other flags
    return r


def paired(base: dict, new: dict, n=2000, seed=3) -> dict:
    rng = np.random.default_rng(seed)
    fb, fn = base["_flags"], new["_flags"]
    sep = fb["sep"]; idx_s = np.flatnonzero(sep); idx_n = np.flatnonzero(~sep)
    keys = {"det_fa15": ("flag", idx_s), "det6_fa15": ("flag6", idx_s), "fa_rate": ("fa", idx_n)}
    d = {k: [] for k in list(keys) + ["det12w_fa15"]}
    ws = np.arange(len(fb["w12"]))
    for _ in range(n):
        s = rng.choice(idx_s, len(idx_s)); q = rng.choice(idx_n, len(idx_n)); w = rng.choice(ws, len(ws))
        for k, (f, ix) in keys.items():
            j = s if ix is idx_s else q
            d[k].append(fn[f][j].mean() - fb[f][j].mean())
        d["det12w_fa15"].append(fn["w12"][w].mean() - fb["w12"][w].mean())
    if "u" in fb and "u" in fn:                                # normalised utility, whole patients resampled
        rng = np.random.default_rng(seed + 1); allp = np.arange(fb["u"].shape[1]); d["utility_fa15"] = []
        nu = lambda u, j: (u[0, j].sum() - u[2, j].sum()) / (u[1, j].sum() - u[2, j].sum())
        for _ in range(n):
            j = rng.choice(allp, len(allp)); d["utility_fa15"].append(nu(fn["u"], j) - nu(fb["u"], j))
    return {k: {"mean": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in d.items()}


def strip(r):
    return {k: v for k, v in r.items() if not k.startswith("_")}
