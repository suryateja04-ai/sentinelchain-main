"""Build tools/portal_data/phase3.json for the portal's Early Detection page from the committed
Phase-III aggregate results (no patient-level data).

    python tools/phase3_portal_data.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "federated-learning", "phase3", "results")
S2 = os.path.join(R, "stage2")
ld = lambda *p: json.load(open(os.path.join(*p), encoding="utf-8"))
r3 = lambda v: None if v is None else round(float(v), 6)

final = ld(S2, "final_results.json")["configs"]["final"]
meta = ld(S2, "stage2_meta.json")["hospitals"]
audit = ld(R, "audit.json")["hospitals"]

MODES = [("fa_15", "FA-15 · ≤ 15% false alerts (primary)"), ("balanced", "Balanced · max. utility"),
         ("sens_70", "Sensitivity 70%"), ("high_sensitivity", "High sensitivity 80%"), ("low_false_alert", "Low false alert ≤ 5%")]
COHORTS = [("val", "Validation (cross-fitted)"), ("lock", "Lockbox · independent"), ("test", "Test")]


def prow(cohort, hosp, p, ci):
    return {"cohort": cohort, "hospital": hosp, "sepsis": p["sepsis_patients"], "non_sepsis": p["non_sepsis_patients"],
            "flagged": r3(p["flagged_before_onset"]), "flagged_ci": [r3(x) for x in ci["flagged_rate"]],
            "flagged6": r3(p["flagged_6h_before_onset"]), "flagged6_ci": [r3(x) for x in ci["flagged_6h_rate"]],
            "fa": r3(p["false_alert_rate_non_sepsis"]), "fa_ci": [r3(x) for x in ci["false_alert_rate"]],
            "utility": r3(p["utility"]), "utility_ci": [r3(x) for x in ci["utility"]]}


patient = {}
for m, _ in MODES:
    rows = []
    for c, _ in COHORTS:
        for h in "AB":
            e = final["hospitals"][h][c][m]; rows.append(prow(c, h, e["patient"], e["patient_ci95"]))
        e = final["pooled"][c][m]; rows.append(prow(c, "both", e["patient"], e["patient_ci95"]))
    patient[m] = rows

hourly = []
for c, _ in COHORTS:
    for h in "AB":
        for k in ("all_hours", "hours_16_plus"):
            x = final["hospitals"][h][c]["fa_15"]["hourly"][k]
            hourly.append({"cohort": c, "hospital": h, "hours": k, "windows": x["windows"], "sepsis_windows": x["sepsis_windows"],
                           "sens": r3(x["sensitivity"]), "spec": r3(x["specificity"]), "prec": r3(x["precision_at_threshold"]),
                           "auprc": r3(x["auprc_threshold_free"]), "auroc": r3(x["auroc"])})

NAMES = {"xgb_ensemble5": "XGBoost ×5", "lightgbm": "LightGBM", "lstm_base": "Event-LSTM (hour 1)", "trf_base": "Transformer (hour 1)"}
locked = {"members": [NAMES[m] for m in final["members"]],
          "weights": {h: {NAMES[m]: r3(w) for m, w in final["hospitals"][h]["weights"].items()} for h in "AB"},
          "thresholds": {h: {m: r3(v) for m, v in final["hospitals"][h]["thresholds_from_validation"].items()} for h in "AB"}}

cohorts = []
for k, name, use in (("train_core", "Training (train_core)", "trains every model"), ("val", "Validation", "every choice: features, settings, weights, thresholds"),
                     ("lock", "Lockbox", "untouched until the single final evaluation"), ("test", "Test", "scored once at the end (seen in earlier Phase-III steps)")):
    cohorts.append({"id": k, "name": name, "use": use, **{h: meta[h][k] for h in "AB"},
                    "both": {"patients": sum(meta[h][k]["patients"] for h in "AB"), "sepsis_patients": sum(meta[h][k]["sepsis_patients"] for h in "AB")}})


# ------------------------------------------------------------------ optimisation steps (validation)
def cand(name, ev, single=None):
    d = ev["ensemble_vs_baseline"]["det_fa15"] if "ensemble_vs_baseline" in ev else ev["vs_base"]["det_fa15"]
    out = {"name": name, "det": r3(ev["ensemble"]["det_fa15"] if "ensemble" in ev else ev["det_fa15"]),
           "delta": r3(d["mean"]), "lo": r3(d["ci95"][0]), "hi": r3(d["ci95"][1]),
           "auprc": r3(ev["ensemble"]["auprc"] if "ensemble" in ev else ev["auprc"])}
    if single is not None:
        out["single_auprc"] = r3(single)
    return out


abl = ld(S2, "feature_ablation.json")
GN = {"slope": "slopes", "baseline": "change from own baseline", "clinical": "shock index / qSOFA / SIRS parts",
      "labtraj": "24-h lab trajectory", "frequency": "measurement frequency"}
s5 = [cand(("+ all five groups" if k == "base+all" else "+ " + GN[k[5:]]) if k.startswith("base+") else "all − " + GN[k[4:]], v)
      for k, v in abl.items() if k != "base"]
imb = ld(S2, "step4_imbalance.json")
IMB = {"lstm_neg10": "10% of non-sepsis windows", "lstm_neg50": "50% of non-sepsis windows", "lstm_neg100": "all non-sepsis windows",
       "lstm_pw0.5": "class weight × 0.5", "lstm_pw2": "class weight × 2", "lstm_focal_a75": "focal loss α 0.75",
       "lstm_focal_a90": "focal loss α 0.90", "lstm_patient": "patient-balanced sampling", "lstm_hard": "hard-negative sampling",
       "trf_patient": "Transformer · patient-balanced", "trf_neg50": "Transformer · 50% non-sepsis",
       "lstm_patient+trf_patient": "both networks patient-balanced", "lstm_neg50+trf_neg50": "both networks 50% non-sepsis",
       "lstm_patient+trf_neg50": "LSTM patient-balanced + Transformer 50%"}
s4 = [cand(n, imb[k], imb[k].get("single", {}).get("auprc")) for k, n in IMB.items()]
for sd in ("s1", "s2"):
    z = ld(S2, f"step4_seed_{sd}.json")
    s4.append(cand(f"patient-balanced, seed {sd[1]} repeat", z[f"lstm_patient_{sd}"], z[f"lstm_patient_{sd}"]["single"]["auprc"]))
st6 = {k: ld(S2, f"step6_stage_{k}.json") for k in "bcdefg"}
S6 = [("2 local epochs", "b", "lstm_e2"), ("3 local epochs", "b", "lstm_e3"), ("FedProx μ 0.001", "c", "lstm_mu0.001"),
      ("FedProx μ 0.1", "c", "lstm_mu0.1"), ("lr 3e-4 · 10 rounds", "d", "lstm_lr3e-4_r10"), ("lr 1e-4 · 20 rounds", "d", "lstm_lr1e-4_r20"),
      ("lr decay 0.7 / round · 10 rounds", "d", "lstm_decay0.7_r10"), ("gradient clipping ≤ 1", "d", "lstm_clip1"),
      ("lr 3e-4 · 10 rounds, seed 1 repeat", "f", "lstm_lr3e-4_r10_s1"), ("Transformer · lr 3e-4 · 10 rounds", "g", "trf_lr3e-4_r10")]
s6 = [cand(n, st6[f][k], st6[f][k]["single"]["auprc"]) for n, f, k in S6]
runs6 = ld(S2, "step6_runs.json")
base_ens = imb["baseline"]
steps = [
    {"id": "step5", "label": "Step 5 · features", "metric_note": "LightGBM on validation; Δ vs the Phase-II features",
     "baseline": {"det": r3(abl["base"]["det_fa15"]), "auprc": r3(abl["base"]["auprc"])}, "rows": s5,
     "decision": "No feature group gives a measurable gain; the 258 Phase-II history features are kept."},
    {"id": "step4", "label": "Step 4 · class imbalance", "metric_note": "each network option inside the 4-model ensemble; Δ vs the baseline ensemble",
     "baseline": {"det": r3(base_ens["det_fa15"]), "auprc": r3(base_ens["auprc"])}, "rows": s4,
     "decision": "Gains are no larger than seed-to-seed variation (about ±1 point) and did not repeat; the original training is kept."},
    {"id": "step6", "label": "Step 6 · federated tuning", "metric_note": "Event-LSTM unless stated, inside the ensemble; Δ vs the baseline ensemble",
     "baseline": {"det": r3(base_ens["det_fa15"]), "auprc": r3(base_ens["auprc"])}, "rows": s6,
     "decision": "Both networks peak at about round 5 and then over-fit; the Phase-II settings (5 rounds, 1 epoch, μ 0.01, lr 1e-3) are kept."}]
rounds = [{"round": i + 1, "event_lstm": r3(runs6["lstm_r20"]["round_auroc"][i]), "transformer": r3(runs6["trf_r20"]["round_auroc"][i])}
          for i in range(20)]

# ------------------------------------------------------------------ corrections
t = {h: audit[h]["reproduce"]["test_patient"] for h in "AB"}
p2 = {"flagged": sum(t[h]["flagged_before_onset"] for h in "AB"), "sepsis": sum(t[h]["sepsis_patients"] for h in "AB"),
      "flagged6": sum(t[h]["flagged_6h"] for h in "AB"), "fa": sum(t[h]["false_alert_patients"] for h in "AB"),
      "non_sepsis": sum(t[h]["non_sepsis_patients"] for h in "AB")}
opt = ld(S2, "optimiser_check.json")
corrections = [
    {"title": "Early detection counts every patient",
     "text": f"Phase II reported 51.1% of sepsis patients flagged before onset, counting only the 427 who stayed at least 16 hours. Over all "
             f"{p2['sepsis']} test sepsis patients it flagged {p2['flagged']} ({100 * p2['flagged'] / p2['sepsis']:.1f}%), with false alerts for "
             f"{100 * p2['fa'] / p2['non_sepsis']:.1f}% of all {p2['non_sepsis']:,} non-sepsis patients. Phase III predicts from ICU hour 1, so every patient is scored."},
    {"title": "Hourly sensitivity on the same hours",
     "text": "Hourly sensitivity must name its hours. The 16-hour systems' 70.1% / 71.5% are on hours ≥ 16; the hour-1 system's 61.3% was on all hours. "
             "On the same hours ≥ 16 the hour-1 system reaches 69.7%."},
    {"title": "Precision is not AUPRC",
     "text": "Precision is the share of alerting hours that are sepsis hours at one threshold; AUPRC summarises all thresholds. An earlier "
             "target table listed \"precision 13.8%\" – that value was the AUPRC (0.138)."},
    {"title": "Phase-II optimiser convergence",
     "text": f"The Phase-II weight optimiser stopped early (largest weight difference {opt['B']['max_weight_difference']:.2f} at Hospital B) but the "
             f"log-loss changed by less than 0.0001, and the deployed Phase-II system used stacking, so no prediction changed."}]

out = {"version": "phase3-locked-20261203", "objective": "Flag more sepsis patients before onset while at most 15% of non-sepsis patients receive a false alert",
       "modes": [{"id": m, "name": n} for m, n in MODES], "cohort_names": dict(COHORTS), "cohorts": cohorts,
       "patient": patient, "hourly": hourly, "locked": locked, "steps": steps, "rounds": rounds, "corrections": corrections,
       "phase2_all": {k: v for k, v in p2.items()},
       "adoption_rule": "A change is kept only if its 95% interval for detection at FA-15 lies above zero and the gain repeats with a second seed."}
json.dump(out, open(os.path.join(ROOT, "tools", "portal_data", "phase3.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("written phase3.json", len(json.dumps(out)), "bytes")
