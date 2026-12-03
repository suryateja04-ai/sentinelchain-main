"""Stage-2 validation metrics: the primary objective and its paired bootstrap.

Primary objective (pre-declared): share of sepsis patients flagged before onset at the threshold
where at most 15% of non-sepsis patients receive a false alert (DET@FA15), per hospital
threshold, pooled over both hospitals. Reported with: flagged >= 6 h before onset at the same
threshold, hourly precision at that threshold (not AUPRC), AUPRC and AUROC (threshold-free),
and the normalised PhysioNet utility at that threshold."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .common import PatientScores, RowTable
from .utility import best_and_inaction

FA_BUDGET = 0.15


def patients_from_rows(y, pid, hour, p) -> list[PatientScores]:
    """Rows of the stage-2 cache cover every ICU hour of every patient (hour-1 predictions)."""
    from fedsepsis.config import LABEL_LEAD_HOURS
    out = []
    bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        yy = y[a:b].astype(int); s = np.full(b - a, np.nan); s[hour[a:b]] = p[a:b]
        septic = bool(yy.max() > 0)
        onset = int(np.argmax(yy)) + LABEL_LEAD_HOURS if septic else None
        be, no = best_and_inaction(yy)
        out.append(PatientScores(str(pid[a]), yy, s, septic, onset, be, no))
    return out


def at_fa_budget(table: RowTable, scores: np.ndarray, budget=FA_BUDGET):
    g = np.unique(np.quantile(scores, np.linspace(0.5, 0.99995, 800)))
    sw = table.sweep(g)
    ok = np.flatnonzero(sw["false_alert_rate"] <= budget)
    i = ok.min()                                       # lowest threshold within the budget
    return float(g[i]), {k: float(v[i]) for k, v in sw.items() if k != "threshold"}


def per_patient_flags(ps, thr):
    flag, flag6, fa, sep = [], [], [], []
    for p in ps:
        a = np.nan_to_num(p.score, nan=-1) >= thr
        if p.septic:
            flag.append(bool(a[:p.onset].any())); flag6.append(bool(a[:max(p.onset - 5, 0)].any())); sep.append(True); fa.append(False)
        else:
            flag.append(False); flag6.append(False); fa.append(bool(a.any())); sep.append(False)
    return np.array(flag), np.array(flag6), np.array(fa), np.array(sep)


def evaluate(cohorts: dict, scores: dict) -> dict:
    """cohorts[h] = dict(y, pid, hour) for validation rows; scores[h] = probability per row."""
    out, tabs = {"hospitals": {}}, {}
    tp = fp = 0; flags = {}
    for h in cohorts:
        c, p = cohorts[h], scores[h]
        ps = patients_from_rows(c["y"], c["pid"], c["hour"], p)
        tab = RowTable(ps)
        thr, m = at_fa_budget(tab, p)
        a = p >= thr; y = c["y"].astype(bool)
        tp_h, fp_h = int((a & y).sum()), int((a & ~y).sum())
        tp += tp_h; fp += fp_h
        out["hospitals"][h] = {"threshold": thr, "auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p),
                               "precision_at_threshold": tp_h / max(tp_h + fp_h, 1), **m}
        flags[h] = per_patient_flags(ps, thr)
        tabs[h] = (ps, thr)
    f, f6, fa, sep = (np.concatenate([flags[h][i] for h in cohorts]) for i in range(4))
    y = np.concatenate([cohorts[h]["y"] for h in cohorts]); p = np.concatenate([scores[h] for h in cohorts])
    out.update({"det_fa15": float(f[sep].mean()), "det6_fa15": float(f6[sep].mean()), "fa_rate": float(fa[~sep].mean()),
                "precision_at_threshold": tp / max(tp + fp, 1), "auprc": average_precision_score(y, p), "auroc": roc_auc_score(y, p),
                "sepsis_patients": int(sep.sum()), "non_sepsis_patients": int((~sep).sum())})
    out["_flags"] = {"flag": f, "flag6": f6, "fa": fa, "sep": sep}
    return out


def paired_bootstrap(base: dict, new: dict, n=2000, seed=3) -> dict:
    """95% interval of (new - base) for DET@FA15, DET6@FA15 and the false-alert rate, resampling
    patients (same patients in both). Thresholds stay as chosen."""
    rng = np.random.default_rng(seed)
    fb, fn = base["_flags"], new["_flags"]
    sep = fb["sep"]; idx_s = np.flatnonzero(sep); idx_n = np.flatnonzero(~sep)
    d = {"det_fa15": [], "det6_fa15": [], "fa_rate": []}
    for _ in range(n):
        s = rng.choice(idx_s, len(idx_s)); q = rng.choice(idx_n, len(idx_n))
        d["det_fa15"].append(fn["flag"][s].mean() - fb["flag"][s].mean())
        d["det6_fa15"].append(fn["flag6"][s].mean() - fb["flag6"][s].mean())
        d["fa_rate"].append(fn["fa"][q].mean() - fb["fa"][q].mean())
    return {k: {"mean": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in d.items()}


def strip(r: dict) -> dict:
    return {k: v for k, v in r.items() if not k.startswith("_")}
