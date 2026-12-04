"""Phase IV Step 10: complete evaluation at fixed per-hospital thresholds (no choices made here).

full_metrics(cohorts, scores, thr) -> per hospital and pooled:
  hourly (all hours and hours >= 16): confusion matrix, accuracy, sensitivity, specificity,
    precision, F1, NPV, AUROC, AUPRC, expected calibration error
  patient level (every patient): detected / missed sepsis patients, detection before onset and
    >= 3 / 6 / 9 / 12 h before, median warning time, alert in the 12 h before onset, false-alert
    rate, false notifications per 100 patient-days (no cooldown and 12 h cooldown), utility
  95% CIs: patient bootstrap within hospital (1,000 resamples; 200 for AUROC / AUPRC)
curves(cohorts, scores) -> ROC, PR, calibration and detection-vs-false-alert curves for figures."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from phase3.stage2_eval import patients_from_rows
from phase3.utility import patient_utility

LEADS = (3, 6, 9, 12)
FIRST16 = 15


def _hourly_counts(y, a):
    y = y.astype(bool)
    return np.array([(a & y).sum(), (a & ~y).sum(), (~a & ~y).sum(), (~a & y).sum()], float)   # tp fp tn fn


def _rates(c):
    tp, fp, tn, fn = c
    sens = tp / max(tp + fn, 1); spec = tn / max(tn + fp, 1); prec = tp / max(tp + fp, 1); npv = tn / max(tn + fn, 1)
    return {"accuracy": (tp + tn) / max(c.sum(), 1), "sensitivity": sens, "specificity": spec, "precision": prec,
            "f1": 2 * prec * sens / max(prec + sens, 1e-12), "npv": npv}


def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[0], q[-1] = -np.inf, np.inf
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    return float(sum((b == k).mean() * abs(p[b == k].mean() - y[b == k].mean()) for k in range(bins) if (b == k).any()))


def _notifications(a, cooldown):
    k, last = 0, -10 ** 9
    for t in np.flatnonzero(a & ~np.r_[False, a[:-1]]):
        if t - last >= max(cooldown, 1):
            k += 1; last = t
    return k


def per_patient(c, p, thr):
    """Rows of per-patient quantities used by the point estimates and the bootstrap."""
    out = []
    bounds = np.flatnonzero(np.r_[True, c["pid"][1:] != c["pid"][:-1], True])
    for q, (lo, hi) in zip(patients_from_rows(c["y"], c["pid"], c["hour"], p), zip(bounds[:-1], bounds[1:])):
        s = np.nan_to_num(q.score, nan=-1); a = s >= thr
        y = q.y.astype(bool); hr = np.arange(len(y))
        r = {"sep": q.septic, "rows": (lo, hi), "hours": len(y),
             "c_all": _hourly_counts(y, a), "c_16": _hourly_counts(y[hr >= FIRST16], a[hr >= FIRST16]),
             "u": (patient_utility(q.y, a), q.best_u, q.none_u)}
        if q.septic:
            pre = a[:q.onset]
            r["det"] = bool(pre.any())
            lead = q.onset - int(np.argmax(pre)) if pre.any() else 0
            r["lead"] = lead if pre.any() else np.nan
            for L in LEADS:
                r[f"det{L}"] = bool(pre.any() and lead >= L)
            r["w12"] = bool(a[max(q.onset - 12, 0):q.onset].any())
        else:
            r["fa"] = bool(a.any()); r["n0"] = _notifications(a, 0); r["n12"] = _notifications(a, 12)
        out.append(r)
    return out


def _arr(rows):
    """Per-patient quantities as arrays (sepsis-only fields are NaN / False for non-sepsis rows)."""
    g = lambda k, d=np.nan: np.array([r.get(k, d) for r in rows], float)
    return {"sep": np.array([r["sep"] for r in rows]), "det": g("det", 0), **{f"det{L}": g(f"det{L}", 0) for L in LEADS},
            "w12": g("w12", 0), "lead": g("lead"), "fa": g("fa", 0), "n0": g("n0", 0), "n12": g("n12", 0),
            "hours": g("hours"), "c_all": np.array([r["c_all"] for r in rows]), "c_16": np.array([r["c_16"] for r in rows]),
            "u": np.array([r["u"] for r in rows])}


def _summ_arr(A, ix=None):
    ix = np.arange(len(A["sep"])) if ix is None else ix
    sep = A["sep"][ix]; non = ~sep
    ca = A["c_all"][ix].sum(0); c16 = A["c_16"][ix].sum(0); u = A["u"][ix]
    det = A["det"][ix][sep]; leads = A["lead"][ix][sep][det > 0]
    hours_non = A["hours"][ix][non].sum()
    return {"patients": int(len(ix)), "sepsis_patients": int(sep.sum()), "non_sepsis_patients": int(non.sum()),
            "detected": int(det.sum()), "missed": int((det == 0).sum()),
            "det_before_onset": float(det.mean()) if sep.any() else np.nan,
            **{f"det_ge_{L}h": float(A[f"det{L}"][ix][sep].mean()) if sep.any() else np.nan for L in LEADS},
            "alert_in_12h_before_onset": float(A["w12"][ix][sep].mean()) if sep.any() else np.nan,
            "median_warning_h": float(np.median(leads)) if len(leads) else np.nan,
            "warning_iqr_h": [float(np.percentile(leads, 25)), float(np.percentile(leads, 75))] if len(leads) else [np.nan, np.nan],
            "false_alert_rate": float(A["fa"][ix][non].mean()) if non.any() else np.nan,
            "false_notifications_per_100_patient_days": float(100 * A["n0"][ix][non].sum() / max(hours_non / 24, 1e-9)),
            "false_notifications_per_100_patient_days_cooldown12": float(100 * A["n12"][ix][non].sum() / max(hours_non / 24, 1e-9)),
            "utility": float((u[:, 0].sum() - u[:, 2].sum()) / (u[:, 1].sum() - u[:, 2].sum())),
            "hourly_all": {"confusion": dict(zip(("tp", "fp", "tn", "fn"), map(int, ca))), **_rates(ca)},
            "hourly_16plus": {"confusion": dict(zip(("tp", "fp", "tn", "fn"), map(int, c16))), **_rates(c16)}}


def _summ(rows):
    return _summ_arr(_arr(rows))


CI_KEYS = ["det_before_onset", "det_ge_3h", "det_ge_6h", "det_ge_9h", "det_ge_12h", "alert_in_12h_before_onset", "median_warning_h",
           "false_alert_rate", "false_notifications_per_100_patient_days", "false_notifications_per_100_patient_days_cooldown12", "utility"]
H_KEYS = ["accuracy", "sensitivity", "specificity", "precision", "f1", "npv"]


def _boot(groups, n=1000, n_auc=200, seed=11, ys=None, ps=None):
    """Patient bootstrap within each group (hospital); AUROC / AUPRC on the resampled patients' rows."""
    rng = np.random.default_rng(seed)
    arrs = [_arr(g) for g in groups]; offs = np.cumsum([0] + [len(g) for g in groups])[:-1]
    A = {k: np.concatenate([a[k] for a in arrs]) for k in arrs[0]}
    bounds = [np.array([r["rows"] for r in g]) for g in groups]
    draws = {k: [] for k in CI_KEYS + [f"hourly_all.{k}" for k in H_KEYS] + ["auroc", "auprc"]}
    for b in range(n):
        parts = [rng.integers(0, len(g), len(g)) for g in groups]
        ix = np.concatenate([p + o for p, o in zip(parts, offs)])
        m = _summ_arr(A, ix)
        for k in CI_KEYS:
            draws[k].append(m[k])
        for k in H_KEYS:
            draws[f"hourly_all.{k}"].append(m["hourly_all"][k])
        if b < n_auc:
            yy = np.concatenate([np.concatenate([y[lo:hi] for lo, hi in bd[p]]) for y, bd, p in zip(ys, bounds, parts)])
            pp = np.concatenate([np.concatenate([q[lo:hi] for lo, hi in bd[p]]) for q, bd, p in zip(ps, bounds, parts)])
            draws["auroc"].append(roc_auc_score(yy, pp)); draws["auprc"].append(average_precision_score(yy, pp))
    return {k: [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))] for k, v in draws.items() if len(v)}


def full_metrics(cohorts, scores, thr, n_boot=1000):
    out = {"hospitals": {}}
    groups = {h: per_patient(cohorts[h], scores[h], thr[h]) for h in cohorts}
    for h in cohorts:
        y, p = cohorts[h]["y"].astype(int), scores[h]
        m = _summ(groups[h]); m["threshold"] = float(thr[h])
        m["hourly_all"].update({"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)), "ece": ece(y, p)})
        late = cohorts[h]["hour"] >= FIRST16
        m["hourly_16plus"].update({"auroc": float(roc_auc_score(y[late], p[late])), "auprc": float(average_precision_score(y[late], p[late])), "ece": ece(y[late], p[late])})
        m["ci95"] = _boot([groups[h]], n_boot, ys=[y], ps=[p])
        out["hospitals"][h] = m
    allrows = sum((groups[h] for h in cohorts), [])
    m = _summ(allrows)
    y = np.concatenate([cohorts[h]["y"] for h in cohorts]).astype(int); p = np.concatenate([scores[h] for h in cohorts])
    late = np.concatenate([cohorts[h]["hour"] >= FIRST16 for h in cohorts])
    m["hourly_all"].update({"auroc": float(roc_auc_score(y, p)), "auprc": float(average_precision_score(y, p)), "ece": ece(y, p)})
    m["hourly_16plus"].update({"auroc": float(roc_auc_score(y[late], p[late])), "auprc": float(average_precision_score(y[late], p[late])), "ece": ece(y[late], p[late])})
    m["ci95"] = _boot([groups[h] for h in cohorts], n_boot, ys=[cohorts[h]["y"].astype(int) for h in cohorts], ps=[scores[h] for h in cohorts])
    out["pooled"] = m
    return out


def curves(cohorts, scores, thr):
    """ROC / PR (pooled and per hospital), calibration (10 quantile bins) and the patient-level
    detection vs false-alert curve (per-hospital thresholds moved together by quantile)."""
    out = {}
    for key, hs in (("A", ["A"]), ("B", ["B"]), ("pooled", list(cohorts))):
        y = np.concatenate([cohorts[h]["y"] for h in hs]).astype(int); p = np.concatenate([scores[h] for h in hs])
        fpr, tpr, _ = roc_curve(y, p); pr, rc, _ = precision_recall_curve(y, p)
        k = np.linspace(0, len(fpr) - 1, min(400, len(fpr))).astype(int); j = np.linspace(0, len(pr) - 1, min(400, len(pr))).astype(int)
        q = np.quantile(p, np.linspace(0, 1, 11)); q[0], q[-1] = -np.inf, np.inf
        b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, 9)
        out[key] = {"roc": [fpr[k].tolist(), tpr[k].tolist()], "pr": [rc[j].tolist(), pr[j].tolist()],
                    "calibration": [[float(p[b == i].mean()), float(y[b == i].mean())] for i in range(10) if (b == i).any()]}
    # detection vs false alerts: for each hospital, patient max statistics; sweep a common FA target
    stats = {}
    for h in cohorts:
        mx = []
        for q_ in patients_from_rows(cohorts[h]["y"], cohorts[h]["pid"], cohorts[h]["hour"], scores[h]):
            s = np.nan_to_num(q_.score, nan=-1)
            mx.append((q_.septic, s[:q_.onset].max() if q_.septic and q_.onset > 0 else (-1 if q_.septic else s.max()),
                       s[:max(q_.onset - 5, 0)].max() if q_.septic and q_.onset > 5 else -1))
        stats[h] = mx
    det_curve = []
    for fa in np.linspace(0.01, 0.6, 60):
        d = d6 = n = 0; fa_n = fa_k = 0
        for h, mx in stats.items():
            non = np.array([m for s, m, _ in mx if not s]); T = np.quantile(non, 1 - fa)
            sep = [(m, m6) for s, m, m6 in mx if s]
            d += sum(m >= T for m, _ in sep); d6 += sum(m6 >= T for _, m6 in sep); n += len(sep)
            fa_k += (non >= T).sum(); fa_n += len(non)
        det_curve.append([fa_k / fa_n, d / n, d6 / n])
    out["detection_vs_false_alert"] = det_curve
    return out
