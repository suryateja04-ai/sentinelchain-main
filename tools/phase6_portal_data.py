"""Phase-VI portal data: aggregates from federated-learning/phase6/results (no patient data, no keys).

    python tools/phase6_portal_data.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TESTS = int(os.environ.get("TESTS_PASSED", "59"))
R = os.path.join(ROOT, "federated-learning", "phase6", "results")
sec = json.load(open(os.path.join(R, "security_demo.json")))
fed = json.load(open(os.path.join(R, "fed_trees.json"))) if os.path.exists(os.path.join(R, "fed_trees.json")) else None

V = sec["vault"]
vault = [{"hospital": h, "files": V[h]["files"], "identical": V[h]["round_trip_identical"], "plain_MB": V[h]["plain_MB"],
          "enc_MB": V[h]["encrypted_MB"], "seconds": V[h]["encrypt_seconds"], "wards": V[h]["wards"],
          "readable": V[h]["plaintext_visible_in_encrypted_file"]} for h in "AB"]
vault_attacks = [{"attack": k, "A": V["A"]["attacks"][k].startswith("refused"), "B": V["B"]["attacks"][k].startswith("refused")}
                 for k in V["A"]["attacks"]]

A = sec["access"]
cols = list(next(iter(A["matrix"].values())).keys())
matrix = {"cols": cols, "rows": [{"user": k.split(" (")[0], "role": k.split("(")[1].rstrip(")").replace("_", " "),
                                  "cells": [v[c] == "allowed" for c in cols]} for k, v in A["matrix"].items()]}
scen = [{"label": k, "allowed": v.startswith("allowed"), "result": v} for k, v in A["scenarios"].items()]

F = sec["federated"]
names = {"mitm_modify": "update changed in transit", "replay": "old update replayed", "forged": "update forged in hospital's name",
         "global_tamper": "global model changed in transit", "scale": "abnormal (scaled) update"}
rounds = []
for r in F["rounds"]:
    rej = [f"{d['client']}: {d['reasons'][0].split(':')[0]}" for d in r["decisions"] if d["status"] == "rejected"]
    rej += [f"{c['client']}: {c['event']} ({c['reason'].split(':')[0]})" for c in r["client_events"]]
    rounds.append({"round": r["round"], "attacks": [f"{names[k]} → {h}" for k, h in r["attacks"].items()], "accepted": r["accepted"],
                   "rejected": rej, "auroc": r["weighted_val_auroc"], "seconds": r["round_seconds"]})
B = sec["bundles"]
d = {
    "vault": vault, "vault_attacks": vault_attacks,
    "matrix": matrix, "scenarios": scen, "audit": A["audit"],
    "rounds": rounds, "fl_audit": F["audit"], "cost": F["cost"], "patients_per_hospital": F["patients_per_hospital"],
    "insider": [{"case": "an update stored at the server is edited after aggregation", "detected": F["insider_edits_stored_update"]["detected"]},
                {"case": "a hash in the round ledger is edited", "detected": F["insider_edits_ledger_hash"]["detected"]},
                {"case": "the server operator swaps the global model and re-signs the whole ledger",
                 "detected": F["server_operator_swaps_model_and_resigns_ledger"]["detected"]}],
    "bundles": [{"bundle": k, "version": v["version"], "files": v["files"], "ok": v["ok"]} for k, v in B["signed"].items()],
    "bundle_cases": [{"case": k, "refused": not v["accepted"], "reason": "; ".join(v["reasons"])} for k, v in B["tamper_cases"].items()],
    "agents": {"own_ward": B["agents"]["clinician own ward"],
               "denied": [{"who": k, "result": v} for k, v in B["agents"].items() if isinstance(v, str)],
               "tampered": {k: v for k, v in B["agents"]["tampered primary bundle"].items() if k != "registry_errors"}},
    "tests": TESTS,
}
if fed:
    seeds = sorted(k for k in fed if k.startswith("seed_"))
    d["accuracy"] = {"seeds": [{"seed": int(s.split("_")[1]),
                                "local": fed[s]["local"]["ensemble"]["det_fa15"], "federated": fed[s]["federated"]["ensemble"]["det_fa15"],
                                "local_util": fed[s]["local"]["ensemble"]["utility_fa15"], "federated_util": fed[s]["federated"]["ensemble"]["utility_fa15"],
                                "d": fed[s]["federated_vs_local"]["det_fa15"]["mean"], "lo": fed[s]["federated_vs_local"]["det_fa15"]["ci95"][0],
                                "hi": fed[s]["federated_vs_local"]["det_fa15"]["ci95"][1],
                                "du": fed[s]["federated_vs_local"]["utility_fa15"]["mean"], "ulo": fed[s]["federated_vs_local"]["utility_fa15"]["ci95"][0],
                                "uhi": fed[s]["federated_vs_local"]["utility_fa15"]["ci95"][1]} for s in seeds],
                     "adopted": fed.get("decision", {}).get("adopted"), "rule": fed.get("decision", {}).get("rule"),
                     "numbers_per_hospital": fed["protocol"]["numbers_sent_per_hospital"], "bins": fed["protocol"]["max_bins"]}
sa_f = os.path.join(R, "secure_aggregation.json")
if os.path.exists(sa_f):
    SA = json.load(open(sa_f)); N, T = SA["networks"], SA["trees"]
    names = {"mitm_modify": "update changed in transit", "forged": "forged extra update", "replay": "old update replayed",
             "key_swap": "server swaps a hospital's mask key", "dropout": "a hospital drops out", "scale": "update scaled ×10 (poisoning)"}
    d["secagg"] = {
        "protocol": SA["protocol"]["name"], "rounds": N["rounds"], "patients": N["patients_per_hospital"],
        "auroc_plain": N["same_model"]["val_auroc_plain"], "auroc_secure": N["same_model"]["val_auroc_secure"],
        "max_auroc_diff": N["same_model"]["max_auroc_difference"], "max_param_diff": N["same_model"]["max_parameter_difference"],
        "corr": N["privacy"]["correlation_true_vs_seen_secure"], "within": N["privacy"]["share_of_seen_values_within_true_range"],
        "attacks": [{"attempt": a["attempt"], "attack": "; ".join(f"{names.get(k, k)} ({v})" for k, v in a["attacks"].items()) or "none",
                     "outcome": a["round_decision"]} for a in N["attacks"]],
        "audit": N["audit"]["ok"], "insider": N["audit"]["insider_edits_stored_masked_update_detected"],
        "kb": [round(N["cost"]["plain_update_bytes"] / 1024), round(N["cost"]["masked_update_bytes"] / 1024)], "mask_ms": N["cost"]["mask_ms_per_update"],
        "trees": {"edges_equal": T["bin_edges"]["secure_equals_plain"] and T["bin_edges"]["secure_equals_signed_bundle"],
                  "splits_equal": T["tree_growing"]["secure_splits_equal_plain"] and T["tree_growing"]["secure_splits_equal_pooled"],
                  "trees": T["tree_growing"]["trees"], "rows": T["tree_growing"]["rows"], "features": T["bin_edges"]["features"],
                  "max_diff": T["tree_growing"]["max_score_difference_secure_vs_pooled"]}}
pf = os.path.join(R, "fed_trees_plus.json")
if os.path.exists(pf) and "accuracy" in d:
    pl = json.load(open(pf)); st1 = pl["stage_1"]; vr = pl["validation_reference"]
    d["accuracy"]["plus"] = {
        "val": [{"name": "Phase IV (reference)", "det": vr["det_fa15"], "fa": vr["fa_rate"], "util": vr["utility_fa15"]}]
               + [{"name": n, "det": st1[k]["validation"]["det_fa15"], "fa": st1[k]["validation"]["fa_rate"], "util": st1[k]["validation"]["utility_fa15"],
                   "d": st1[k]["change_vs_phase4"]["det_fa15"]["mean"], "lo": st1[k]["change_vs_phase4"]["det_fa15"]["ci95"][0],
                   "hi": st1[k]["change_vs_phase4"]["det_fa15"]["ci95"][1], "passes": st1[k]["passes"]}
                  for k, n in (("F3", "F3 · federated trees, 3 seeds"), ("W3", "W3 · F3 + signature features"))],
        "chosen": pl["chosen"], "adopted": pl.get("decision", {}).get("adopted"), "n_signature": len(pl["signature_features"])}
    if "stage_2" in pl:
        r_, c_, ch = pl["stage_2"]["reference"], pl["stage_2"]["candidate"], pl["stage_2"]["change"]
        d["accuracy"]["plus"]["confirm"] = [
            {"m": "Sepsis patients warned before onset", "a": r_["det_fa15"], "b": c_["det_fa15"], "d": ch["det_fa15"]["mean"], "lo": ch["det_fa15"]["ci95"][0], "hi": ch["det_fa15"]["ci95"][1], "pct": True},
            {"m": "Warned ≥ 6 h before onset", "a": r_["det6_fa15"], "b": c_["det6_fa15"], "d": ch["det6_fa15"]["mean"], "lo": ch["det6_fa15"]["ci95"][0], "hi": ch["det6_fa15"]["ci95"][1], "pct": True},
            {"m": "Non-sepsis patients with a false alert", "a": r_["fa_rate"], "b": c_["fa_rate"], "d": ch["fa_rate"]["mean"], "lo": ch["fa_rate"]["ci95"][0], "hi": ch["fa_rate"]["ci95"][1], "pct": True},
            {"m": "Utility (official challenge score)", "a": r_["utility_fa15"], "b": c_["utility_fa15"], "d": ch["utility_fa15"]["mean"], "lo": ch["utility_fa15"]["ci95"][0], "hi": ch["utility_fa15"]["ci95"][1], "pct": False},
            {"m": "AUROC (hourly)", "a": r_["auroc"], "b": c_["auroc"], "pct": False}]
        d["accuracy"]["plus"]["patients"] = [r_["sepsis_patients"], r_["non_sepsis_patients"]]
os.makedirs(os.path.join(ROOT, "tools", "portal_data"), exist_ok=True)
json.dump(d, open(os.path.join(ROOT, "tools", "portal_data", "phase6.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("written tools/portal_data/phase6.json")
