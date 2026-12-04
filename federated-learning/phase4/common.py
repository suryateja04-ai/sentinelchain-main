"""Phase IV shared pieces: the dev_confirm cohort and the locked Phase-III baseline's scores.

dev_confirm: 15% of each hospital's train_core patients (seed 7), set aside before any Phase-IV
model is trained, sealed like the lockbox (PHASE3_CONFIRM=1 to load). It is the only cohort in
PhysioNet 2019 that no evaluation has touched.

baseline_scores(): the locked ensemble's hourly risk for every cohort, rebuilt exactly as in
stage2_final.py – validation scores out-of-fold (patient-grouped 5-fold cross-fitting), lockbox
and test from the saved one-shot run. Lockbox and test are read for *evaluation of locked
models only*; no Phase-IV choice may depend on them."""
from __future__ import annotations

import json
import os

import numpy as np

from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_data import load_cache, stage2_split

CONFIRM_SHARE, CONFIRM_SEED = 0.15, 7
MEMBERS = ["xgb_ensemble5", "lightgbm", "lstm_base", "trf_base"]


def stage3_split(patients):
    sp = stage2_split(patients)
    core = sp["train_core"]
    rng = np.random.default_rng(CONFIRM_SEED)
    idx = rng.permutation(len(core))
    n = int(round(len(core) * CONFIRM_SHARE))
    sp["dev_confirm"] = [core[i] for i in sorted(idx[:n])]
    sp["train_dev"] = [core[i] for i in sorted(idx[n:])]
    return sp


def guard_confirm():
    if os.environ.get("PHASE3_CONFIRM") != "1":
        raise PermissionError("dev_confirm is sealed until a change is confirmed once (set PHASE3_CONFIRM=1)")


def val_raw(trees, neural):
    """Raw member scores on validation rows, aligned with the stage-2 cache."""
    idx = {h: dict(np.load(os.path.join(neural, f"{h}_val_index.npz"))) for h in "AB"}
    d = {h: {"y": idx[h]["y"], "pid": idx[h]["pid"], "hour": idx[h]["hour"]} for h in "AB"}
    for kind, f in (("lightgbm", "lgbm"), ("xgb_ensemble5", "xgb5")):
        z = np.load(os.path.join(trees, f"{f}_val_base.npz"))
        for h in "AB":
            d[h][f"raw_{kind}"] = z[h]
    for r in ("lstm_base", "trf_base"):
        z = np.load(os.path.join(neural, f"val_{r}.npz"))
        for h in "AB":
            d[h][f"raw_{r}"] = z[h]
    return d


def baseline_scores(cache, trees, neural, final, cohorts=("val", "lock", "test")):
    """{cohort: {hospital: dict(y, pid, hour, p)}} for the locked Phase-III ensemble."""
    out = {}
    d = val_raw(trees, neural)
    if "val" in cohorts:
        out["val"] = {}
        for h in "AB":
            c = load_cache(cache, h, "val")
            assert np.array_equal(c["pid"], d[h]["pid"]) and np.array_equal(c["hour"], d[h]["hour"])
            out["val"][h] = {"y": c["y"], "pid": c["pid"], "hour": c["hour"], "p": cross_fit(lambda: Weighted(MEMBERS), d[h])}
    for s in ("lock", "test"):
        if s not in cohorts:
            continue
        os.environ["PHASE3_FINAL"] = "1"            # evaluation of the locked model only
        out[s] = {}
        for h in "AB":
            c = load_cache(cache, h, s)
            p = np.load(os.path.join(final, f"final_{h}_{s}_scores.npy"))
            assert len(p) == len(c["y"])
            out[s][h] = {"y": c["y"], "pid": c["pid"], "hour": c["hour"], "p": p.astype(np.float64)}
        os.environ.pop("PHASE3_FINAL", None)
    return out


def refit_val(trees, neural):
    """In-sample validation scores of the ensemble refitted on all validation patients (as deployed)."""
    d = val_raw(trees, neural)
    out = {}
    for h in "AB":
        m = Weighted(MEMBERS).fit(d[h], np.arange(len(d[h]["y"])))
        out[h] = {"p": m.predict(d[h]), "weights": dict(zip(MEMBERS, map(float, m.w)))}
    return out


def fold_weights(trees, neural, folds=5):
    from sklearn.model_selection import GroupKFold
    d = val_raw(trees, neural)
    out = {}
    for h in "AB":
        out[h] = [dict(zip(MEMBERS, map(float, Weighted(MEMBERS).fit(d[h], tr).w)))
                  for tr, _ in GroupKFold(n_splits=folds).split(d[h]["y"], d[h]["y"], d[h]["pid"])]
    return out


def thresholds(final_results):
    r = json.load(open(final_results))["configs"]["final"]["hospitals"]
    return {h: r[h]["thresholds_from_validation"] for h in "AB"}
