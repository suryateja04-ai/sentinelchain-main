"""Back up the locked Phase-III model as a self-contained, verified bundle.

    python -m phase4.backup --data <PhysioNet> --cache <stage-2 cache> --trees <step-5 folder> \
        --neural <step-6 folder> --final <stage-2 final folder> --out <bundle folder>

The stage-2 final run trained the tree models in memory only. This script retrains them with the
same seeds on the same train_core patients, checks that their validation predictions equal the
saved ones, and writes everything needed to score a new patient-hour:

    trees_<kind>.joblib       per-hospital tree models + training-row weights (the shared copies)
    lstm_base.pt, trf_base.pt federated hour-1 networks (best round)
    preprocessor.json         federated median imputer + scaler (train_core only)
    ensemble_<A|B>.joblib     isotonic calibrators + weights fitted on all validation patients
    config.json               members, thresholds per hospital and mode, feature names, versions
    MANIFEST.json             sha256 of every file, source commit, verification results
No lockbox or test data is read."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess

import joblib
import numpy as np

from fedsepsis.data import load_hospital
from fedsepsis.fedstats import federated_preprocessor
from fedsepsis.shared import _lgbm, _xgb
from phase3.ensemble import Weighted
from phase3.stage2_data import FOLDERS, load_cache, stage2_split
from phase3.stage2_neural import Stage2Unit
from phase3.stage2_trees import columns, matrix

from .common import MEMBERS, val_raw


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--trees", "--neural", "--final", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.cache, "stage2_meta.json")))
    nb = len(meta["base_names"]); cols = columns(meta, [])
    train = {h: load_cache(a.cache, h, "train_core") for h in "AB"}
    val = {h: load_cache(a.cache, h, "val") for h in "AB"}
    verify = {}
    for kind, f in (("lightgbm", "lgbm"), ("xgb_ensemble5", "xgb5")):
        models, n = [], []
        for h in "AB":
            X = matrix(train[h], cols, nb); y = train[h]["y"]
            models.append((_lgbm(0).fit(X, y),) if kind == "lightgbm" else tuple(_xgb(k).fit(X, y) for k in range(5)))
            n.append(len(y))
        joblib.dump({"models": models, "train_rows": n, "hospitals": ["A", "B"]}, os.path.join(a.out, f"trees_{kind}.joblib"), compress=3)
        saved = np.load(os.path.join(a.trees, f"{f}_val_base.npz"))
        diffs = {}
        for h in "AB":
            X = matrix(val[h], cols, nb)
            p = sum(np.mean([m.predict_proba(X)[:, 1] for m in ms], 0) * w for ms, w in zip(models, n)) / sum(n)
            diffs[h] = float(np.abs(p - saved[h]).max())
        verify[kind] = {"max_abs_diff_vs_saved_validation_scores": diffs}
        print(kind, diffs, flush=True)
    for r in ("lstm_base", "trf_base"):
        shutil.copy(os.path.join(a.neural, f"{r}.pt"), os.path.join(a.out, f"{r}.pt"))
    splits = {h: stage2_split(load_hospital(os.path.join(a.data, f))) for h, f in FOLDERS.items()}
    units = [Stage2Unit(h, splits[h]) for h in "AB"]
    prep, _ = federated_preprocessor([u.train for u in units])
    prep.save(os.path.join(a.out, "preprocessor.json"))
    d = val_raw(a.trees, a.neural)
    final = json.load(open(os.path.join(a.final, "final_results.json")))["configs"]["final"]["hospitals"]
    for h in "AB":
        m = Weighted(MEMBERS).fit(d[h], np.arange(len(d[h]["y"])))
        w_saved = np.array([final[h]["weights"][k] for k in MEMBERS])
        verify[f"ensemble_{h}"] = {"max_abs_weight_diff_vs_locked": float(np.abs(m.w - w_saved).max())}
        joblib.dump({"members": MEMBERS, "calibrators": m.cal, "weights": m.w}, os.path.join(a.out, f"ensemble_{h}.joblib"))
    cfg = {"version": "phase3-locked-20261203", "members": MEMBERS,
           "member_models": {"lstm_base": "event_lstm_w16", "trf_base": "transformer_w16"},
           "tree_features": meta["base_names"], "window_hours": 16, "network_channels": 80,
           "thresholds": {h: final[h]["thresholds_from_validation"] for h in "AB"},
           "combine": "weighted average of isotonic-calibrated member probabilities, per hospital",
           "tree_scoring": "average of the two hospitals' tree copies, weighted by training rows"}
    json.dump(cfg, open(os.path.join(a.out, "config.json"), "w"), indent=1)
    for f in ("final_spec.json", "final_results.json"):
        shutil.copy(os.path.join(a.final, f), os.path.join(a.out, f))
    commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=os.path.dirname(__file__)).stdout.strip()
    files = {f: {"sha256": sha(os.path.join(a.out, f)), "bytes": os.path.getsize(os.path.join(a.out, f))}
             for f in sorted(os.listdir(a.out)) if f != "MANIFEST.json"}
    json.dump({"source_commit": commit, "verification": verify, "files": files}, open(os.path.join(a.out, "MANIFEST.json"), "w"), indent=1)
    print(json.dumps(verify, indent=1))


if __name__ == "__main__":
    main()
