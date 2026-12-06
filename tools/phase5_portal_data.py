"""Build tools/portal_data/phase5.json for the portal's Reliable Alerts (Phase V) page from the
committed Phase-V aggregate results (no patient identifiers).

    python tools/phase5_portal_data.py"""
import json
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "federated-learning", "phase5", "results")
ld = lambda f: json.load(open(os.path.join(R, f), encoding="utf-8"))
r6 = lambda v: None if v is None else round(float(v), 6)
rel, demo, ver, eo = ld("reliability.json"), ld("demo.json"), ld("verify.json"), ld("early_onset.json")

ops = [{"budget": int(k), "fa": r6(v["fa_rate"]), "det": r6(v["det_fa15"]), "det6": r6(v["det6_fa15"]), "w12": r6(v["det12w_fa15"]),
        "early": r6(v["early_onset"]["detected"]), "late": r6(v["late_onset"]["detected"]), "utility": r6(v["utility_fa15"]),
        "thr": {h: r6(x) for h, x in v["thresholds"].items()}} for k, v in sorted(rel["operating_points"].items(), key=lambda kv: int(kv[0]))]
unc = [{"level": k, **{kk: r6(vv) if isinstance(vv, float) else vv for kk, vv in v.items()}} for k, v in rel["uncertainty"].items()]
suf = [{"group": k.replace("_", " "), **{kk: r6(vv) if isinstance(vv, float) else vv for kk, vv in v.items()}} for k, v in rel["sufficiency"].items()]
LAB = {"detected": "Sepsis patient · warned", "missed": "Sepsis patient · missed", "non_sepsis": "Patient without sepsis"}
pats = []
for k, p in demo["patients"].items():
    pats.append({"id": k, "label": LAB[k], "hours": p["hours"], "onset": p["onset_hour"], "assessed": p["assessed_hour"],
                 "risk": [r6(x) for x in p["risk_history"]], "risk_percent": p["risk_percent"], "alert": p["alert"],
                 "uncertainty": p["uncertainty"], "notifications": [n + 1 for n in p["notifications"]],
                 "members": p["members"], "factors": p["factors"][:6], "observations": p["observations"][:5],
                 "missing": p["missing_information"], "guidance": p["guidance"]})
NV = {"early_expert": "Early/late experts routed by ICU hour", "early_weight": "ICU hours 1–24 weighted ×2", "hard_pos": "Hard-positive mining (training patients)"}
exps = []
for v, n in NV.items():
    rows = [eo[s][v] for s in sorted(k for k in eo if k.startswith("seed_"))]
    exps.append({"name": n, "seeds": [{"d": r6(r["ensemble_vs_baseline"]["det_fa15"]["mean"]), "lo": r6(r["ensemble_vs_baseline"]["det_fa15"]["ci95"][0]),
                                       "hi": r6(r["ensemble_vs_baseline"]["det_fa15"]["ci95"][1]), "de": r6(r["early_onset_vs_baseline"]["mean"])} for r in rows]})
v3, v4 = ver["phase3"], ver["phase4"]
verify = [{"item": "PhysioNet files (MD5)", "value": f"{ver['data']['files_listed']:,} files · {ver['data']['checksum_mismatch']} mismatches", "ok": ver["data"]["checksum_mismatch"] == 0 and ver["data"]["missing"] == 0},
          {"item": "Patient cohorts", "value": "identical to the saved lists", "ok": all(all(x.values()) for h, x in ver["splits"].items() if h in "AB")}]
verify += [{"item": f"Phase III · {n}", "value": f"{100 * v3[k]['det']:.1f}% warned (saved {100 * v3[k]['det_saved']:.1f}%)", "ok": v3[k]["match"]} for k, n in (("val", "validation"), ("lock", "lockbox"), ("test", "test"))]
verify += [{"item": f"Phase IV · {k}", "value": f"{100 * v4[k]['det']:.1f}% warned, utility {v4[k]['utility']:.3f} (saved {v4[k]['utility_saved']:.3f})",
            "ok": abs(v4[k]["det"] - v4[k]["det_saved"]) < 1e-9 and abs(v4[k]["utility"] - v4[k]["utility_saved"]) < 1e-9} for k in ("reference", "proposed")]
out = {"version": "phase5-20261206", "threshold": r6(demo["threshold"]), "model_version": demo["model_version"], "operating_points": ops,
       "uncertainty": unc, "sufficiency": suf, "patients": pats, "experiments": exps, "verify": verify,
       "latency": {k: r6(v) for k, v in demo["latency_ms"].items() if k != "note"}, "early_hour_example": demo["early_hour_example"],
       "decision": "No early-onset change cleared the pre-declared rule (95% interval above zero in every seed); the Phase-IV system is retained."}
json.dump(out, open(os.path.join(ROOT, "tools", "portal_data", "phase5.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print("written phase5.json", len(json.dumps(out)), "bytes")
