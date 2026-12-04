"""Build tools/portal_data/phase4.json for the portal's Optimisation (Phase IV) page from the
committed Phase-IV aggregate results (no patient-level data).

    python tools/phase4_portal_data.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "federated-learning", "phase4", "results")
ld = lambda f: json.load(open(os.path.join(R, f), encoding="utf-8"))
r6 = lambda v: None if v is None else round(float(v), 6)
fail, obj, ens, alr, sw = ld("failure.json"), ld("objectives.json"), ld("ensemble_study.json"), ld("alert_rules.json"), ld("ensemble_swap_patient_bal.json")
cf, fm, lat = ld("confirm_results.json"), ld("final_metrics.json"), ld("latency.json")

# ------------------------------------------------------------------ failure analysis (validation)
v = fail["cohorts"]["val"]
order = [("left-censored (positive at first hour)", "At first hour"), ("7–12 h", "7–12 h"), ("13–24 h", "13–24 h"),
         ("25–48 h", "25–48 h"), ("> 48 h", "> 48 h")]
onset = [{"band": lab, "n": g["n"], "rate": r6(g["rate"]), "ci": [r6(x) for x in g["ci95"]]} for k, lab in order for g in v["by_onset"] if g["group"] == k]
hours = [{"band": k.replace("hours ", ""), "positives": x["positives"], "auroc": r6(x["auroc"]), "sensitivity": r6(x["sensitivity"])}
         for k, x in fail["by_icu_hour_val"].items()]
orr = v["missed_logit_odds_ratios"]
causes = [
    {"rank": 1, "cause": "Short history before onset", "evidence": f"Onset in the first 24 h: 30–38% detected vs 90% after 48 h; ≈ 113 of {v['missed']} misses; odds of a miss ×{orr['onset_le_12h']['or']:.1f} when onset ≤ 12 h"},
    {"rank": 2, "cause": "One threshold for every ICU hour", "evidence": "Sepsis-hour sensitivity 0% in hour 1 and 14–26% in hours 2–24 vs 64% later; half of false-alerted patients alert in hours 1–6"},
    {"rank": 3, "cause": "Near misses vs silent patients", "evidence": f"{v['near_miss']['missed_with_max_risk_50_to_100pct_of_threshold']} missed patients reached 50–100% of the threshold; {v['near_miss']['missed_with_max_risk_below_50pct']} never rose above half of it"},
    {"rank": 4, "cause": "Hospital heterogeneity", "evidence": f"Detection 53.8% (A) vs 69.6% (B); adjusted odds of a miss at B ×{orr['hospital_B']['or']:.2f}"},
    {"rank": 5, "cause": "Sparse laboratory data", "evidence": "< 10 lab values per day: 21% detected; lactate never measured: 36% vs 77%"}]

# ------------------------------------------------------------------ experiments (validation)
def row(name, d, det, extra=None):
    return {"name": name, "det": r6(det), "delta": r6(d["mean"]), "lo": r6(d["ci95"][0]), "hi": r6(d["ci95"][1]), **(extra or {})}


exps = {"objectives": [], "ensemble": [], "alerts": []}
for k, n in (("pre_onset_s0", "Pre-onset hours only (6 h horizon)"), ("utility_s0", "PhysioNet-utility weighted"), ("patient_bal_s0", "Patient-balanced weights"),
             ("time_w_s0", "Time-weighted labels"), ("h3_s0", "Horizon 3 h"), ("h9_s0", "Horizon 9 h"), ("h12_s0", "Horizon 12 h"), ("h24_s0", "Horizon 24 h"),
             ("h12c_s0", "Horizon 12 h, censored end of stay"), ("cox_s0", "Time-to-event (Cox)")):
    exps["objectives"].append(row(n, obj[k]["vs_base_same_seed"]["det_fa15"], obj[k]["det_fa15"], {"utility": r6(obj[k]["utility_fa15"])}))
for k, n in (("det", "Weights for detection"), ("det6", "Weights for ≥ 6 h detection"), ("utility", "Weights for utility"), ("auprc", "Weights for AUPRC"),
             ("constrained", "Constrained multi-objective"), ("dynamic", "Dynamic by ICU hour"), ("trees_only", "Trees only"), ("lightgbm_only", "LightGBM only"),
             ("xgb5_only", "XGBoost ×5 only"), ("networks_only", "Networks only")):
    exps["ensemble"].append(row(n, ens[k]["vs_logloss"]["det_fa15"], ens[k]["det_fa15"], {"utility": r6(ens[k]["utility_fa15"])}))
for k, n in (("consec", "Consecutive high-risk hours"), ("hourband", "Hour-dependent threshold"), ("hourband_ema", "Hour-dependent + smoothing"),
             ("ema", "Exponential smoothing"), ("mean", "Rolling mean"), ("trend", "Risk + 3 h rise")):
    exps["alerts"].append(row(n, alr[k]["vs_raw"]["det"], alr[k]["pooled"]["det"]))
seeds = [{"seed": s, "d_det": r6(sw[f"seed_{s}"]["variant_minus_reference"]["det_fa15"]["mean"]),
          "d_util": r6(sw[f"seed_{s}"]["variant_minus_reference"]["utility_fa15"]["mean"]),
          "d_util_ci": [r6(x) for x in sw[f"seed_{s}"]["variant_minus_reference"]["utility_fa15"]["ci95"]]} for s in "012"]
nr = alr["notifications_raw"]
cooldown = [{"hours": c, "A": r6(nr["A"][f"cooldown_{c}h"]["false_per_100_patient_days"]), "B": r6(nr["B"][f"cooldown_{c}h"]["false_per_100_patient_days"])} for c in (0, 3, 6, 12)]

# ------------------------------------------------------------------ confirmation + final metrics
d = cf["proposed_minus_reference_dev_confirm"]


def pm(m):
    c = m["ci95"]; h = m["hourly_all"]
    return {"sepsis": m["sepsis_patients"], "non_sepsis": m["non_sepsis_patients"], "detected": m["detected"], "missed": m["missed"],
            "det": r6(m["det_before_onset"]), "det_ci": [r6(x) for x in c["det_before_onset"]], "det3": r6(m["det_ge_3h"]), "det6": r6(m["det_ge_6h"]),
            "det9": r6(m["det_ge_9h"]), "det12": r6(m["det_ge_12h"]), "w12": r6(m["alert_in_12h_before_onset"]), "median_h": r6(m["median_warning_h"]),
            "fa": r6(m["false_alert_rate"]), "fa_ci": [r6(x) for x in c["false_alert_rate"]], "notif": r6(m["false_notifications_per_100_patient_days"]),
            "notif12": r6(m["false_notifications_per_100_patient_days_cooldown12"]), "utility": r6(m["utility"]), "utility_ci": [r6(x) for x in c["utility"]],
            "acc": r6(h["accuracy"]), "sens": r6(h["sensitivity"]), "spec": r6(h["specificity"]), "prec": r6(h["precision"]), "f1": r6(h["f1"]),
            "npv": r6(h["npv"]), "auroc": r6(h["auroc"]), "auprc": r6(h["auprc"]), "ece": r6(h["ece"]), "confusion": h["confusion"]}


final = {}
for s, c, lab in (("phase4_proposed", "dev_confirm", "Phase IV proposed · dev_confirm"), ("phase4_reference", "dev_confirm", "Phase IV reference · dev_confirm"),
                  ("phase3_locked", "lock", "Phase III locked · lockbox"), ("phase3_locked", "test", "Phase III locked · test")):
    final[f"{s}:{c}"] = {"label": lab, "A": pm(fm[s][c]["hospitals"]["A"]), "B": pm(fm[s][c]["hospitals"]["B"]), "both": pm(fm[s][c]["pooled"])}
P = final["phase4_proposed:dev_confirm"]["both"]
targets = [("Patients flagged before onset", "≥ 80%", P["det"]), ("Flagged ≥ 6 h before onset", "65–70%", P["det6"]), ("False-alert rate", "≤ 15%", P["fa"]),
           ("Hourly sensitivity", "≥ 70%", P["sens"]), ("Hourly specificity", "≥ 95%", P["spec"]), ("Hourly precision", "≥ 20%", P["prec"]),
           ("Hourly accuracy", "≥ 93%", P["acc"]), ("AUROC", "≥ 0.90", P["auroc"]), ("Utility", "≥ 0.45", P["utility"])]
out = {"version": "phase4-20261204",
       "failure": {"onset": onset, "hours": hours, "causes": causes, "missed": v["missed"], "sepsis": v["sepsis_patients"]},
       "experiments": exps, "seeds": seeds, "cooldown": cooldown,
       "confirm": {"criteria": cf["decision"]["criteria"], "accepted": cf["decision"]["proposed_accepted"],
                   "delta": {k: {"mean": r6(x["mean"]), "ci": [r6(y) for y in x["ci95"]]} for k, x in d.items()},
                   "thresholds": cf["systems"]["proposed"]["thresholds"], "weights": cf["systems"]["proposed"]["weights"]},
       "final": final, "targets": [{"name": a, "target": b, "value": r6(c), "pct": a not in ("AUROC", "Utility")} for a, b, c in targets],
       "latency": {k: r6(lat[k]["median_ms"]) for k in ("features", "trees", "networks", "combine", "total")} | {"bundle_mb": lat["bundle_mb"]},
       "data_needed": ["Vital signs, early-warning scores and labs from before ICU admission (emergency department, wards)",
                       "Time of suspected infection: blood-culture and antibiotic order times",
                       "Treatments: vasopressors and fluids; lactate measured routinely",
                       "Higher-frequency vital signs and clinical notes",
                       "More hospitals: a third federated unit and an external test"]}
json.dump(out, open(os.path.join(ROOT, "tools", "portal_data", "phase4.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("written phase4.json", len(json.dumps(out)), "bytes")
