"""Phase IV Step 7: alert rules on hourly risk, under the patient-level false-alert budget.

Every rule is a causal transform of a patient's hourly risk s(t) into a statistic z(t) (uses hours
<= t only); an alert fires when z(t) >= T. Because a non-sepsis patient is false-alerted iff
max_t z(t) >= T, the lowest T with <= 15% false-alerted patients is the 85th percentile of the
non-sepsis patients' max z – per hospital, on the patients used for fitting.

Rule parameters and T are chosen with nested patient-grouped cross-validation on validation
patients (choose on 4/5, apply to the held-out 1/5), so the reported effect is not fitted on the
patients it is measured on. Notifications (alert episodes, optionally with a cooldown) are counted
separately from the number of patients who receive any false alert.

Rules:  raw · ema(alpha) · mean(k) · consec(k) (all of the last k hours above T) ·
        hourband(f_early, f_mid) (T scaled by f in ICU hours 1-6 and 7-24) ·
        trend(beta) (risk plus beta x its rise over 3 h) · combinations of hourband with ema."""
from __future__ import annotations

import itertools

import numpy as np
from sklearn.model_selection import GroupKFold

FA = 0.15


def _ema(s, a):
    z = np.empty_like(s); acc = s[0]
    for i, v in enumerate(s):
        acc = v if i == 0 else a * v + (1 - a) * acc; z[i] = acc
    return z


def _roll(s, k, f):
    return np.array([f(s[max(0, i - k + 1):i + 1]) for i in range(len(s))])


def transform(s, rule, p):
    s = np.asarray(s, float)
    if rule == "raw":
        return s
    if rule == "ema":
        return _ema(s, p["alpha"])
    if rule == "mean":
        return _roll(s, p["k"], np.mean)
    if rule == "consec":
        return _roll(s, p["k"], np.min)
    if rule == "trend":
        prev = np.r_[np.full(3, np.nan), s[:-3]] if len(s) > 3 else np.full(len(s), np.nan)
        return s + p["beta"] * np.maximum(0, s - np.nan_to_num(prev, nan=s[0]))
    if rule in ("hourband", "hourband_ema"):
        base = _ema(s, p["alpha"]) if rule == "hourband_ema" else s
        h = np.arange(len(s))
        f = np.where(h < 6, p["f_early"], np.where(h < 24, p["f_mid"], 1.0))
        return base / f
    raise ValueError(rule)


GRID = {"raw": [{}],
        "ema": [{"alpha": a} for a in (0.3, 0.5, 0.7)],
        "mean": [{"k": k} for k in (2, 3, 4)],
        "consec": [{"k": k} for k in (2, 3)],
        "trend": [{"beta": b} for b in (0.5, 1.0, 2.0)],
        "hourband": [{"f_early": e, "f_mid": m} for e, m in itertools.product((0.6, 0.8, 1.0, 1.25, 1.6, 2.0), (0.6, 0.8, 1.0, 1.25))],
        "hourband_ema": [{"f_early": e, "f_mid": m, "alpha": a} for e, m, a in itertools.product((0.8, 1.0, 1.25, 1.6), (0.8, 1.0, 1.25), (0.5, 0.7))]}


def patient_stats(pats, rule, p):
    """Per patient: max z over the analysed period (sepsis: before onset; non-sepsis: whole stay),
    max z in the 6 h+ window, max z in the 12 h before onset."""
    out = []
    for q in pats:
        z = transform(np.nan_to_num(q["score"], nan=0.0), rule, p)
        if q["septic"]:
            o = q["onset"]
            pre = z[:o]
            out.append((True, pre.max() if len(pre) else -np.inf, z[:max(o - 5, 0)].max() if o > 5 else -np.inf,
                        z[max(o - 12, 0):o].max() if o > 0 else -np.inf))
        else:
            out.append((False, z.max(), -np.inf, -np.inf))
    return out


def fit_T(stats):
    mx = np.array([m for sep, m, _, _ in stats if not sep])
    return float(np.quantile(mx, 1 - FA)) + 1e-12


def flags(stats, T):
    return [(sep, m >= T, m6 >= T, m12 >= T) for sep, m, m6, m12 in stats]


def summarise(fl):
    sep = [f for f in fl if f[0]]; non = [f for f in fl if not f[0]]
    return {"det": float(np.mean([f[1] for f in sep])), "det6": float(np.mean([f[2] for f in sep])),
            "det12w": float(np.mean([f[3] for f in sep])), "fa": float(np.mean([f[1] for f in non])),
            "sepsis": len(sep), "non_sepsis": len(non)}


def nested(pats_by_h, rule, folds=5, seed=0):
    """pats_by_h: {hospital: list of patient dicts}. Returns held-out flags per hospital and the
    chosen parameters per fold."""
    out, chosen = {}, []
    for h, pats in pats_by_h.items():
        pid = np.array([q["pid"] for q in pats]); y = np.array([q["septic"] for q in pats])
        cache = {i: patient_stats(pats, rule, p) for i, p in enumerate(GRID[rule])}
        fl = [None] * len(pats)
        for tr, te in GroupKFold(n_splits=folds).split(y, y, pid):
            best = None
            for i, p in enumerate(GRID[rule]):
                st = [cache[i][j] for j in tr]
                T = fit_T(st)
                d = summarise(flags(st, T))["det"]
                if best is None or d > best[0] + 1e-12:
                    best = (d, i, T)
            _, i, T = best
            chosen.append({"hospital": h, "params": GRID[rule][i]})
            for j, f in zip(te, flags([cache[i][j] for j in te], T)):
                fl[j] = f
        out[h] = fl
    return out, chosen


def notifications(pats, rule, p, T, cooldown=0):
    """Alert episodes (rising edges) per 100 patient-days; with a cooldown, an episode within
    `cooldown` hours of the previous notification is not notified again."""
    n_false = n_all = 0; hours_non = hours_all = 0
    for q in pats:
        z = transform(np.nan_to_num(q["score"], nan=0.0), rule, p)
        a = z >= T
        last = -10 ** 9; k = 0
        for t in np.flatnonzero(a & ~np.r_[False, a[:-1]]):
            if t - last >= max(cooldown, 1):
                k += 1; last = t
        n_all += k; hours_all += len(z)
        if not q["septic"]:
            n_false += k; hours_non += len(z)
    return {"false_per_100_patient_days": 100 * n_false / (hours_non / 24), "all_per_100_patient_days": 100 * n_all / (hours_all / 24)}
