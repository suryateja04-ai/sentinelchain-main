"""Build, verify and sign the Phase-VI model bundle (the system adopted by phase6/results/fed_trees_plus.json).

    python -m phase6.build_bundle --cache <stage-2 cache> --ids <phase5/verify> --models <kept W3 trees> \
        --runs <fed_trees_plus output> --keys <approvers' private keys> --out phase6/bundles/phase6_fedtrees_sig

Members: federated XGBoost (3 seeds x 5) and federated patient-balanced LightGBM (3 seeds), both trained on
the 259 history features + 84 vital-sign signature features cut at the hospitals' shared bin edges, plus the
Phase-IV federated Event-LSTM and Transformer (unchanged). Calibrators, weights and FA-15 thresholds are
fitted on validation exactly as in the adoption test. Before writing, the builder checks that
  1. the kept trees reproduce the scores of the adoption runs,
  2. the bundle reproduces the adoption result on dev_confirm (same thresholds, same numbers).
Nothing is chosen here; dev_confirm is only re-scored to prove the bundle is the system that was tested.
The bundle is then signed by the two approvers (ML engineer + clinical safety officer)."""
from __future__ import annotations

import argparse
import json
import os
import shutil

import joblib
import numpy as np
from cryptography.hazmat.primitives import serialization

from phase3.common import RowTable
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_data import load_cache
from phase3.stage2_eval import at_fa_budget, patients_from_rows
from phase4.evalx import evaluate_fixed
from phase4.final_eval import full_metrics

from .bundle_sign import manifest, sign_bundle, verify_bundle
from .crypto import Identity
from .fed_trees import apply_bins
from .signature import signature_names

HERE = os.path.dirname(os.path.abspath(__file__))
P4 = os.path.join(os.path.dirname(HERE), "phase5", "bundles", "phase4_proposed")
SEEDS = (0, 1, 2)
MEMBERS = ["xgb5", "lgbm_pbal", "lstm", "trf"]
VERSION = "phase6-fedtrees-signature-20261214"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cache", "--ids", "--models", "--runs", "--keys", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    log = lambda s: print(s, flush=True)
    kept = [joblib.load(os.path.join(a.models, f"trees_W3_s{s}.joblib")) for s in SEEDS]
    edges = kept[0]["edges"]
    assert all(len(k["edges"]) == len(edges) and all(np.array_equal(x, y) for x, y in zip(k["edges"], edges)) for k in kept), "bin edges differ between seeds"
    trees = {"xgb5": {"models": [tuple(m for k in kept for m in k["xgb"])], "train_rows": [1], "hospitals": ["A", "B"],
                      "federated": True, "signature": True, "edges": edges},
             "lgbm_pbal": {"models": [tuple(k["lgbm"] for k in kept)], "train_rows": [1], "hospitals": ["A", "B"],
                           "federated": True, "signature": True, "edges": edges}}
    # ---------------------------------------------------------------- data (validation + dev_confirm), member scores
    ids = {h: json.load(open(os.path.join(a.ids, f"{h}_dev_ids.json"))) for h in "AB"}
    mv = dict(np.load(os.path.join(a.ids, "phase4_members_val.npz"))); mc = dict(np.load(os.path.join(a.ids, "phase4_members_dev_confirm.npz")))
    sig = np.load(os.path.join(a.runs, "signature_rows.npz"))
    data = {"val": {}, "conf": {}}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core"); m = np.isin(c["pid"], np.array(ids[h]["dev_confirm"]))
        data["conf"][h] = {k: c[k][m] for k in ("base", "y", "pid", "hour")}
        v = load_cache(a.cache, h, "val"); data["val"][h] = {k: v[k] for k in ("base", "y", "pid", "hour")}
        for s, z in (("val", mv), ("conf", mc)):
            assert np.array_equal(data[s][h]["pid"], z[f"{h}_pid"]) and np.array_equal(data[s][h]["hour"], z[f"{h}_hour"])
    runs = [np.load(os.path.join(a.runs, f"scores_W3_s{s}.npz")) for s in SEEDS]
    raw = {s: {h: {"lstm": z[f"{h}_lstm"], "trf": z[f"{h}_trf"]} for h in "AB"} for s, z in (("val", mv), ("conf", mc))}
    diff = 0.0
    for s in ("val", "conf"):
        for h in "AB":
            Xb = apply_bins(np.concatenate([data[s][h]["base"], sig[f"{s}_{h}"]], 1), edges)
            for k, rk in (("xgb5", "xgb5"), ("lgbm_pbal", "lgbm")):
                raw[s][h][k] = np.mean([m.predict_proba(Xb)[:, 1] for m in trees[k]["models"][0]], 0)
                diff = max(diff, float(np.abs(raw[s][h][k] - np.mean([r[f"{s}_{h}_{rk}"] for r in runs], 0)).max()))
    log(f"1. kept trees vs adoption runs: max abs score difference {diff:.2e}")
    assert diff < 1e-5, "kept trees do not reproduce the adoption runs"
    # ---------------------------------------------------------------- ensemble, thresholds (validation), check on dev_confirm
    thr, fin, conf_scores = {}, {}, {}
    for h in "AB":
        d = {k: data["val"][h][k] for k in ("y", "pid", "hour")} | {f"raw_{m}": raw["val"][h][m] for m in MEMBERS}
        oof = cross_fit(lambda: Weighted(MEMBERS), d)
        thr[h] = at_fa_budget(RowTable(patients_from_rows(d["y"], d["pid"], d["hour"], oof)), oof)[0]
        fin[h] = Weighted(MEMBERS).fit(d, np.arange(len(d["y"])))
        conf_scores[h] = fin[h].predict({f"raw_{m}": raw["conf"][h][m] for m in MEMBERS})
    r = evaluate_fixed({h: {k: data["conf"][h][k] for k in ("y", "pid", "hour")} for h in "AB"}, conf_scores, thr)
    adopted = json.load(open(os.path.join(HERE, "results", "fed_trees_plus.json")))
    want = adopted["stage_2"]["candidate"]
    check = {k: {"bundle": r[k], "adoption_test": want[k]} for k in ("det_fa15", "det6_fa15", "fa_rate", "utility_fa15", "auroc")}
    # patient-level results must be identical; hourly AUROC may move by float rounding (15 trees averaged in one pass instead of per seed)
    ok = adopted["decision"]["adopted"] and all(abs(v["bundle"] - v["adoption_test"]) < (1e-4 if k == "auroc" else 1e-12) for k, v in check.items())
    log(f"2. bundle on dev_confirm vs adoption test: {'identical' if ok else 'DIFFERENT'} " + json.dumps({k: [v["bundle"], v["adoption_test"]] for k, v in check.items()}))
    assert ok, "bundle does not reproduce the adopted result"
    fm = full_metrics({h: {k: data["conf"][h][k] for k in ("y", "pid", "hour")} for h in "AB"}, conf_scores, thr)
    json.dump({"phase6_adopted": {"dev_confirm": fm}, "note": "same procedure as phase4/results/final_metrics.json (aggregates only)"},
              open(os.path.join(HERE, "results", "final_metrics_phase6.json"), "w"), indent=1, default=float)
    log(f"   hourly accuracy {fm['pooled']['hourly_all']['accuracy']:.3f}, median warning {fm['pooled']['median_warning_h']:.0f} h")
    # ---------------------------------------------------------------- write the bundle
    shutil.rmtree(a.out, ignore_errors=True); os.makedirs(a.out)
    joblib.dump(trees["xgb5"], os.path.join(a.out, "trees_xgb_federated_signature.joblib"), compress=3)
    joblib.dump(trees["lgbm_pbal"], os.path.join(a.out, "trees_lightgbm_federated_signature.joblib"), compress=3)
    for f in ("lstm.pt", "trf.pt", "preprocessor.json"):
        shutil.copy(os.path.join(P4, f), os.path.join(a.out, f))
    for h in "AB":
        joblib.dump({"members": MEMBERS, "calibrators": fin[h].cal, "weights": fin[h].w}, os.path.join(a.out, f"ensemble_{h}.joblib"))
    base_names = json.load(open(os.path.join(P4, "config.json"))).get("tree_features")
    json.dump({"version": VERSION, "members": MEMBERS, "member_models": {"lstm": "event_lstm_w16", "trf": "transformer_w16"},
               "tree_files": {"xgb5": "trees_xgb_federated_signature.joblib", "lgbm_pbal": "trees_lightgbm_federated_signature.joblib"},
               "tree_features": (base_names + signature_names()) if base_names else None,
               "thresholds": {h: {"fa_15": float(thr[h])} for h in "AB"},
               "trained_on": "train_dev (train_core minus dev_confirm); trees trained federated on both hospitals",
               "adopted_by": "phase6/results/fed_trees_plus.json (pre-registered rule phase6/results/accuracy_rule.json)",
               "notification_cooldown_hours": 12}, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    files = {f: {"sha256": h, "bytes": os.path.getsize(os.path.join(a.out, f))} for f, h in manifest(a.out).items()}
    json.dump({"verification": {"kept_trees_vs_adoption_runs_max_abs_diff": diff, "dev_confirm": check, "thresholds": thr, "match": ok},
               "files": files}, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1, default=float)
    # ---------------------------------------------------------------- two-person signature
    def load(role, name):
        pem = serialization.load_pem_private_key(open(os.path.join(a.keys, f"{role}.pem"), "rb").read(), None)
        return Identity(name, sign_key=pem)
    sign_bundle(a.out, load("ml_engineer", "ml-engineer (demo key)"), "ml_engineer", VERSION)
    sign_bundle(a.out, load("clinical_safety_officer", "clinical-safety-officer (demo key)"), "clinical_safety_officer", VERSION)
    trust = json.load(open(os.path.join(HERE, "trust.json")))["trust"]
    v = verify_bundle(a.out, trust)
    log(f"3. signed by both approvers: {v}")
    assert v["ok"]


if __name__ == "__main__":
    main()
