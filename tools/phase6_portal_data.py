"""Phase-VI portal data: aggregates from federated-learning/phase6/results (no patient data, no keys).

    python tools/phase6_portal_data.py
"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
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
    "tests": 54,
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
os.makedirs(os.path.join(ROOT, "tools", "portal_data"), exist_ok=True)
json.dump(d, open(os.path.join(ROOT, "tools", "portal_data", "phase6.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
print("written tools/portal_data/phase6.json")
