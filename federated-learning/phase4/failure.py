"""Phase IV Step 1: failure analysis of the locked Phase-III ensemble at the FA-15 thresholds.

    python -m phase4.failure --data <PhysioNet> --cache <stage-2 cache> --trees <step-5> \
        --neural <step-6> --final <stage-2 final> --out <folder>

Conclusions are drawn on validation patients (cross-fitted scores, development data). Lockbox and
test tables are descriptive replications only. Output: failure.json (aggregates) + figures."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
import pandas as pd

from fedsepsis.config import FEATURES
from fedsepsis.data import load_hospital
from phase3.stage2_data import FOLDERS
from phase3.stage2_eval import patients_from_rows

from .common import MEMBERS, baseline_scores, stage3_split, thresholds, val_raw

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS = FEATURES[8:34]
FI = {f: i for i, f in enumerate(FEATURES)}
SEV = {"max_shock_index": None, "min_MAP": ("MAP", np.nanmin), "max_Resp": ("Resp", np.nanmax), "max_Temp": ("Temp", np.nanmax),
       "max_HR": ("HR", np.nanmax), "min_O2Sat": ("O2Sat", np.nanmin), "max_Lactate": ("Lactate", np.nanmax),
       "max_Creatinine": ("Creatinine", np.nanmax), "min_Platelets": ("Platelets", np.nanmin),
       "max_Bilirubin_total": ("Bilirubin_total", np.nanmax), "max_WBC": ("WBC", np.nanmax)}
ONSET_BANDS = [("left-censored (positive at first hour)", -1, -1), ("onset ≤ 6 h", 0, 6), ("7–12 h", 7, 12), ("13–24 h", 13, 24),
               ("25–48 h", 25, 48), ("> 48 h", 49, 10 ** 6)]


def wilson(k, n, z=1.96):
    if n == 0:
        return [None, None]
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); r = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return [float((c - r) / d), float((c + r) / d)]


def nanstat(f, v):
    v = v[~np.isnan(v)]
    return float(f(v)) if len(v) else np.nan


def patient_table(raw, ps, thr, members=None, member_thr=None):
    """One row per patient: outcome at the threshold + descriptors over the analysed period
    (sepsis: hours before onset; non-sepsis: the whole stay)."""
    rows = []
    for k, q in enumerate(ps):
        pat = raw[q.pid]; x = pat.x; T = len(q.y)
        s = np.nan_to_num(q.score, nan=-1)
        a = s >= thr
        if q.septic:
            end = min(q.onset, T)                       # hours strictly before onset
            first = int(np.argmax(q.y))
            r = {"septic": 1, "left_censored": int(first == 0), "onset_hour": q.onset, "history_h": end,
                 "detected": int(a[:end].any()), "detected_6h": int(a[:max(q.onset - 5, 0)].any()),
                 "lead_h": float(q.onset - np.argmax(a[:end])) if a[:end].any() else np.nan,
                 "max_risk_rel": float(s[:end].max() / thr) if end > 0 else np.nan}
        else:
            end = T
            alerts = a.astype(int)
            r = {"septic": 0, "false_alert": int(a.any()), "first_alert_hour": int(np.argmax(a)) + 1 if a.any() else np.nan,
                 "alert_episodes": int(((np.diff(np.r_[0, alerts])) == 1).sum()), "alert_hours": int(a.sum()),
                 "max_risk_rel": float(s.max() / thr)}
        seg = x[:max(end, 1)]
        r.update({"pid": q.pid, "stay_h": T, "first_iculos": float(pat.iculos[0]),
                  "age": float(np.nanmax(x[:, FI["Age"]])) if not np.all(np.isnan(x[:, FI["Age"]])) else np.nan,
                  "male": float(np.nanmax(x[:, FI["Gender"]])) if not np.all(np.isnan(x[:, FI["Gender"]])) else np.nan,
                  "unit": "MICU" if np.nanmax(np.nan_to_num(x[:, FI["Unit1"]], nan=0)) == 1 else ("SICU" if np.nanmax(np.nan_to_num(x[:, FI["Unit2"]], nan=0)) == 1 else "unknown"),
                  "hosp_adm_h": float(-np.nanmin(x[:, FI["HospAdmTime"]])) if not np.all(np.isnan(x[:, FI["HospAdmTime"]])) else np.nan,
                  "vital_obs_rate": float((~np.isnan(seg[:, [FI[v] for v in VITALS]])).mean()),
                  "lab_values": int((~np.isnan(seg[:, [FI[v] for v in LABS]])).sum()),
                  "labs_per_day": float((~np.isnan(seg[:, [FI[v] for v in LABS]])).sum() / max(end, 1) * 24),
                  "distinct_labs": int((~np.isnan(seg[:, [FI[v] for v in LABS]])).any(0).sum()),
                  "lactate_measured": int((~np.isnan(seg[:, FI["Lactate"]])).any())})
        w = x[max(end - 12, 0):max(end, 1)]               # last 12 h of the analysed period
        for n, spec in SEV.items():
            if spec is None:
                with np.errstate(divide="ignore", invalid="ignore"):
                    si = w[:, FI["HR"]] / w[:, FI["SBP"]]
                r[n] = nanstat(np.nanmax, si)
            else:
                r[n] = nanstat(spec[1], w[:, FI[spec[0]]])
        if members is not None:
            for m in members:
                ms = np.nan_to_num(members[m][k], nan=-1)
                r[f"det_{m}"] = int((ms[:end] >= member_thr[m]).any()) if q.septic else int((ms >= member_thr[m]).any())
        rows.append(r)
    return pd.DataFrame(rows)


def member_thresholds(ps_list, member_scores):
    """Each member alone at its own threshold giving <= 15% false alerts among non-sepsis patients."""
    out = {}
    for m, sc in member_scores.items():
        mx = np.array([np.nanmax(s) for q, s in zip(ps_list, sc) if not q.septic])
        out[m] = float(np.quantile(mx, 0.85)) + 1e-12
    return out


def group_rates(df, col, bins=None, labels=None, outcome="detected"):
    d = df.copy()
    if bins is not None:
        d["_g"] = pd.cut(d[col], bins=bins, labels=labels, include_lowest=True)
    else:
        d["_g"] = d[col]
    out = []
    for g, x in d.groupby("_g", observed=True):
        k, n = int(x[outcome].sum()), len(x)
        out.append({"group": str(g), "n": n, "events": k, "rate": k / n if n else None, "ci95": wilson(k, n)})
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--trees", "--neural", "--final", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    raw = {}
    for h, f in FOLDERS.items():
        for p in load_hospital(os.path.join(a.data, f)):
            raw[p.pid] = p
    sc = baseline_scores(a.cache, a.trees, a.neural, a.final)
    thr = thresholds(os.path.join(a.final, "final_results.json"))
    vr = val_raw(a.trees, a.neural)
    res, tables = {"cohorts": {}}, {}
    for s in ("val", "lock", "test"):
        frames = []
        for h in "AB":
            c = sc[s][h]
            ps = patients_from_rows(c["y"], c["pid"], c["hour"], c["p"])
            members = mthr = None
            if s == "val":                                   # member disagreement on development data only
                members = {}
                for m in MEMBERS:
                    pm = patients_from_rows(c["y"], c["pid"], c["hour"], vr[h][f"raw_{m}"])
                    members[m] = [q.score for q in pm]
                mthr = member_thresholds(ps, members)
            df = patient_table(raw, ps, thr[h]["fa_15"], members, mthr)
            df["hospital"] = h
            frames.append(df)
        tables[s] = pd.concat(frames, ignore_index=True)
    # ---------------------------------------------------------------- analyses
    for s, df in tables.items():
        sep, non = df[df.septic == 1].copy(), df[df.septic == 0].copy()
        sep["onset_band"] = "x"
        for name, lo, hi in ONSET_BANDS:
            m = (sep.left_censored == 1) if lo == -1 else ((sep.left_censored == 0) & (sep.onset_hour >= lo) & (sep.onset_hour <= hi))
            sep.loc[m, "onset_band"] = name
        missed = sep[sep.detected == 0]
        r = {"sepsis_patients": len(sep), "detected": int(sep.detected.sum()), "missed": len(missed),
             "by_hospital": group_rates(sep, "hospital"),
             "by_onset": [dict(g, order=i) for i, g in enumerate(group_rates(sep, "onset_band"))],
             "by_history_h": group_rates(sep, "history_h", [-1, 6, 12, 24, 48, 10 ** 6], ["≤ 6 h", "7–12 h", "13–24 h", "25–48 h", "> 48 h"]),
             "by_vital_obs_rate": group_rates(sep, "vital_obs_rate", [-0.01, 0.5, 0.7, 0.85, 1.0], ["< 50%", "50–70%", "70–85%", "> 85%"]),
             "by_labs_per_day": group_rates(sep, "labs_per_day", [-0.01, 10, 25, 50, 10 ** 6], ["< 10", "10–25", "25–50", "> 50"]),
             "by_lactate_measured": group_rates(sep, "lactate_measured"),
             "by_age": group_rates(sep, "age", [0, 45, 65, 80, 200], ["< 45", "45–64", "65–79", "≥ 80"]),
             "by_sex": group_rates(sep, "male"), "by_unit": group_rates(sep, "unit"),
             "by_first_iculos": group_rates(sep, "first_iculos", [0, 1, 3, 10 ** 6], ["1", "2–3", "> 3"]),
             "near_miss": {"missed_with_max_risk_50_to_100pct_of_threshold": int(((missed.max_risk_rel >= 0.5) & (missed.max_risk_rel < 1)).sum()),
                           "missed_with_max_risk_below_50pct": int((missed.max_risk_rel < 0.5).sum()),
                           "missed_with_no_hour_before_onset": int(missed.max_risk_rel.isna().sum())},
             "lead_h": {"median": float(sep.lead_h.median()), "q1": float(sep.lead_h.quantile(.25)), "q3": float(sep.lead_h.quantile(.75))},
             "false_alerts": {"non_sepsis": len(non), "with_alert": int(non.false_alert.sum()),
                              "by_stay_h": group_rates(non, "stay_h", [0, 24, 48, 96, 10 ** 6], ["≤ 24 h", "25–48 h", "49–96 h", "> 96 h"], "false_alert"),
                              "by_hospital": group_rates(non, "hospital", outcome="false_alert"),
                              "by_age": group_rates(non, "age", [0, 45, 65, 80, 200], ["< 45", "45–64", "65–79", "≥ 80"], "false_alert"),
                              "first_alert_hour": {"≤ 6": int((non.first_alert_hour <= 6).sum()), "7–24": int(((non.first_alert_hour > 6) & (non.first_alert_hour <= 24)).sum()),
                                                   "> 24": int((non.first_alert_hour > 24).sum())},
                              "alert_episodes_median_among_alerted": float(non[non.false_alert == 1].alert_episodes.median())}}
        # severity and data: detected vs missed medians (sepsis), alerted vs quiet (non-sepsis)
        cols = ["history_h", "stay_h", "vital_obs_rate", "labs_per_day", "distinct_labs", "age"] + list(SEV)
        r["detected_vs_missed_median"] = {c: [float(sep[sep.detected == 1][c].median()), float(missed[c].median())] for c in cols}
        r["alerted_vs_quiet_median"] = {c: [float(non[non.false_alert == 1][c].median()), float(non[non.false_alert == 0][c].median())] for c in cols if c != "history_h"}
        if s == "val":
            det = {m: int(sep[f"det_{m}"].sum()) for m in MEMBERS}
            rescued = {m: int(missed[f"det_{m}"].sum()) for m in MEMBERS}
            any_member = int((missed[[f"det_{m}" for m in MEMBERS]].sum(1) > 0).sum())
            r["members"] = {"detected_alone_at_own_fa15": det, "missed_by_ensemble_but_caught_by_member": rescued,
                            "missed_but_caught_by_any_member": any_member,
                            "fa_alone": {m: float(non[f"det_{m}"].mean()) for m in MEMBERS}}
            # adjusted model of "missed" (descriptive)
            import statsmodels.api as sm
            X = pd.DataFrame({"left_censored": sep.left_censored, "onset_le_12h": ((sep.left_censored == 0) & (sep.onset_hour <= 12)).astype(int),
                              "hospital_B": (sep.hospital == "B").astype(int), "vital_obs_rate_10pct": sep.vital_obs_rate * 10,
                              "log_labs_per_day": np.log1p(sep.labs_per_day), "age_10y": sep.age / 10, "male": sep.male.fillna(0),
                              "SICU": (sep.unit == "SICU").astype(int)}).astype(float)
            m = sm.Logit(1 - sep.detected.astype(float), sm.add_constant(X)).fit(disp=0)
            ci = m.conf_int()
            r["missed_logit_odds_ratios"] = {k: {"or": float(np.exp(m.params[k])), "ci95": [float(np.exp(ci.loc[k, 0])), float(np.exp(ci.loc[k, 1]))],
                                                 "p": float(m.pvalues[k])} for k in X.columns}
        res["cohorts"][s] = r
    # ---------------------------------------------------------------- risk trajectories (validation)
    traj = {"detected": {}, "missed": {}}
    for h in "AB":
        c = sc["val"][h]
        for q in patients_from_rows(c["y"], c["pid"], c["hour"], c["p"]):
            if not q.septic:
                continue
            s = q.score / thr[h]["fa_15"]
            det = bool((np.nan_to_num(q.score, nan=-1)[:q.onset] >= thr[h]["fa_15"]).any())
            for k in range(-24, 1):
                t = q.onset + k
                if 0 <= t < len(s) and not np.isnan(s[t]):
                    traj["detected" if det else "missed"].setdefault(k, []).append(float(s[t]))
    res["trajectory_rel_threshold"] = {g: {k: {"n": len(v), "median": float(np.median(v)), "q1": float(np.percentile(v, 25)), "q3": float(np.percentile(v, 75))}
                                           for k, v in sorted(d.items())} for g, d in traj.items()}
    # ---------------------------------------------------------------- early hours (validation): hourly AUROC and detections by hour band
    from sklearn.metrics import roc_auc_score, average_precision_score
    early = {}
    for lo, hi in ((0, 0), (1, 2), (3, 5), (6, 11), (12, 23), (24, 10 ** 6)):
        ys, pp = [], []
        for h in "AB":
            c = sc["val"][h]; m = (c["hour"] >= lo) & (c["hour"] <= hi)
            ys.append(c["y"][m]); pp.append(c["p"][m] / thr[h]["fa_15"])
        y, p = np.concatenate(ys), np.concatenate(pp)
        early[f"hours {lo + 1}–{hi + 1 if hi < 10 ** 6 else '∞'}"] = {"rows": int(len(y)), "positives": int(y.sum()),
                                                                      "auroc": float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else None,
                                                                      "auprc": float(average_precision_score(y, p)) if y.sum() else None,
                                                                      "alert_rate": float((p >= 1).mean()), "sensitivity": float((p[y == 1] >= 1).mean()) if y.sum() else None}
    res["by_icu_hour_val"] = early
    json.dump(res, open(os.path.join(a.out, "failure.json"), "w"), indent=1, default=float)
    for s, df in tables.items():                              # patient tables stay outside the repository
        df.to_csv(os.path.join(a.out, f"patients_{s}.csv"), index=False)
    print(json.dumps({k: res["cohorts"]["val"][k] for k in ("by_onset", "near_miss", "members", "missed_logit_odds_ratios")}, indent=1, default=float))


if __name__ == "__main__":
    main()
