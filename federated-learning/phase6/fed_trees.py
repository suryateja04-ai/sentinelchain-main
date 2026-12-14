"""Phase VI accuracy experiment: federated histogram gradient boosting for the tree members.

    python -m phase6.fed_trees --cache <stage-2 cache> --ids <phase-5 verify folder> --out <folder> [--seeds 0,1,2]

Until Phase V each hospital trained its own XGBoost x5 and LightGBM on its own patients and the two
hospitals' predictions were averaged, so a tree never learned from the other hospital's patients.
Federated gradient-boosted trees (horizontal / histogram-based, e.g. FedTree, SecureBoost-style
histogram aggregation) let hospitals grow one shared model while sharing only aggregate statistics:

  1. bin edges   every hospital sends the minimum and maximum of each feature, then a 4,096-bin count
                 histogram on the common range; the server merges the histograms and returns at most
                 255 quantile edges per feature (no feature value or patient row leaves a hospital)
  2. growing     for every node, each hospital sends the sum of gradients and hessians per (feature,
                 bin); the server adds them and picks the best split. Histograms add exactly, so the
                 trees are the same as those grown on the union of the hospitals' binned data.

Step 2 is therefore reproduced exactly by training on the union of the hospitals' *binned* rows with
the shared edges (`federated_bin_edges` + `apply_bins`), which is what this experiment does. The
federated members are swapped into the Phase-IV ensemble (both tree members, networks fixed) and
compared with the Phase-IV hospital-local trees on identical validation patients, 3 seeds, paired
patient bootstrap. Adoption rule (same as Phase V): 95% interval of the change in patients warned at
FA-15 above zero in every seed. Validation data only; lockbox, test and dev_confirm are not used."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from fedsepsis.shared import _lgbm, _xgb
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_data import load_cache
from phase4.evalx import evaluate_plus, paired, strip
from phase4.objectives import row_info, variant

FINE_BINS, MAX_BINS = 4096, 255


# ------------------------------------------------------------------ federated protocol (aggregates only)
def local_range(X):
    """Sent by a hospital: per-feature min and max of its training rows (NaN = never measured)."""
    with np.errstate(all="ignore"):
        return np.nanmin(X, 0), np.nanmax(X, 0)


def local_histogram(X, lo, hi):
    """Sent by a hospital: per-feature counts on FINE_BINS equal-width bins of the common range."""
    out = np.zeros((X.shape[1], FINE_BINS), np.int64)
    span = np.where(hi > lo, hi - lo, 1.0)
    for j in range(X.shape[1]):
        x = X[:, j]; x = x[~np.isnan(x)]
        if len(x):
            b = np.clip(((x - lo[j]) / span[j] * FINE_BINS).astype(np.int64), 0, FINE_BINS - 1)
            out[j] = np.bincount(b, minlength=FINE_BINS)
    return out


def federated_bin_edges(hospital_X: list[np.ndarray]):
    """Server side: merge ranges, then histograms -> <= MAX_BINS quantile edges per feature."""
    ranges = [local_range(X) for X in hospital_X]
    with np.errstate(all="ignore"):
        lo = np.nanmin(np.stack([r[0] for r in ranges]), 0); hi = np.nanmax(np.stack([r[1] for r in ranges]), 0)
    lo = np.nan_to_num(lo); hi = np.nan_to_num(hi)
    hist = sum(local_histogram(X, lo, hi) for X in hospital_X)
    edges = []
    for j in range(hist.shape[0]):
        c = np.cumsum(hist[j])
        if c[-1] == 0 or hi[j] <= lo[j]:
            edges.append(np.array([], np.float64)); continue
        qs = np.searchsorted(c, np.linspace(0, c[-1], MAX_BINS + 1)[1:-1])
        e = np.unique(lo[j] + (qs + 1) / FINE_BINS * (hi[j] - lo[j]))
        edges.append(e)
    return edges, {"numbers_sent_per_hospital": int(2 * len(lo) + hist.size)}


def apply_bins(X, edges):
    """Hospital side: replace every value by its shared bin index (NaN stays NaN)."""
    out = np.full(X.shape, np.nan, np.float32)
    for j, e in enumerate(edges):
        x = X[:, j]; m = ~np.isnan(x)
        out[m, j] = np.searchsorted(e, x[m], side="right") if len(e) else 0
    return out


def gradient_histogram(Xb, g, h, j, n_bins):
    """What one hospital sends for one node and feature: sums of gradients and hessians per bin."""
    m = ~np.isnan(Xb[:, j]); b = Xb[m, j].astype(np.int64)
    return np.bincount(b, g[m], n_bins), np.bincount(b, h[m], n_bins)


# ------------------------------------------------------------------ experiment
def two_hosp(models_n, X):
    ms, ns = zip(*models_n)
    return sum(np.mean([m.predict_proba(X)[:, 1] for m in mm], 0) * n for mm, n in zip(ms, ns)) / sum(ns)


def joint(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], 0)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cache", "--ids", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    mem = dict(np.load(os.path.join(a.ids, "phase4_members_val.npz")))
    split = {h: json.load(open(os.path.join(a.ids, f"{h}_dev_ids.json"))) for h in "AB"}
    train, val = {}, {}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core"); m = np.isin(c["pid"], np.array(split[h]["train_dev"]))
        train[h] = {k: c[k][m] for k in ("base", "y", "pid", "hour")}
        v = load_cache(a.cache, h, "val"); val[h] = {k: v[k] for k in ("base", "y", "pid", "hour")}
        assert np.array_equal(v["pid"], mem[f"{h}_pid"])
    info = {h: row_info(train[h]) for h in "AB"}
    pb = {h: variant("patient_bal", train[h], info[h]) for h in "AB"}
    edges, comm = federated_bin_edges([train[h]["base"] for h in "AB"])
    trb = {h: apply_bins(train[h]["base"], edges) for h in "AB"}
    vab = {h: apply_bins(val[h]["base"], edges) for h in "AB"}
    Xj = np.concatenate([trb[h] for h in "AB"]); yj = np.concatenate([train[h]["y"] for h in "AB"])
    wj = np.concatenate([pb[h][2] for h in "AB"]); kj = np.concatenate([pb[h][0] for h in "AB"])
    log(f"federated bin edges ready ({comm['numbers_sent_per_hospital']:,} numbers per hospital); rows A {len(train['A']['y']):,} B {len(train['B']['y']):,}")
    cohorts = {h: {k: val[h][k] for k in ("y", "pid", "hour")} for h in "AB"}
    res_f = os.path.join(a.out, "fed_trees.json")
    res = json.load(open(res_f)) if os.path.exists(res_f) else {}
    res["protocol"] = {"fine_bins": FINE_BINS, "max_bins": MAX_BINS, **comm, "features": len(edges),
                       "rows_train": {h: int(len(train[h]["y"])) for h in "AB"}}
    for seed in map(int, a.seeds.split(",")):
        if f"seed_{seed}" in res:
            log(f"seed {seed} already done"); continue
        sc = {}
        # Phase-IV hospital-local trees (seed 0 = the Phase-IV bundle's seeds)
        xl = [(tuple(_xgb(100 * seed + k).fit(train[h]["base"], train[h]["y"]) for k in range(5)), len(train[h]["y"])) for h in "AB"]
        ll = []
        for h in "AB":
            keep, y, w = pb[h]
            ll.append(((_lgbm(seed).fit(train[h]["base"][keep], y[keep], sample_weight=w[keep]),), int(keep.sum())))
        sc["local"] = {h: {"xgb5": two_hosp(xl, val[h]["base"]), "lgbm": two_hosp(ll, val[h]["base"])} for h in "AB"}
        log(f"seed {seed} hospital-local trees trained")
        xf = [_xgb(100 * seed + k).fit(Xj, yj) for k in range(5)]
        lf = [_lgbm(seed).fit(Xj[kj], yj[kj], sample_weight=wj[kj])]
        sc["federated"] = {h: {"xgb5": joint(xf, vab[h]), "lgbm": joint(lf, vab[h])} for h in "AB"}
        log(f"seed {seed} federated trees trained")
        np.savez_compressed(os.path.join(a.out, f"val_trees_s{seed}.npz"), **{f"{k}_{h}_{m}": s[h][m] for k, s in sc.items() for h in "AB" for m in ("xgb5", "lgbm")})
        ev = {}
        for k, s in sc.items():
            d = {h: {kk: val[h][kk] for kk in ("y", "pid", "hour")} | {f"raw_{m}": mem[f"{h}_{m}"] for m in ("lstm", "trf")}
                 | {"raw_xgb5": s[h]["xgb5"], "raw_lgbm": s[h]["lgbm"]} for h in "AB"}
            oe = {h: cross_fit(lambda: Weighted(["xgb5", "lgbm", "lstm", "trf"]), d[h]) for h in "AB"}
            ev[k] = {"ensemble": evaluate_plus(cohorts, oe),
                     "xgb5_alone": evaluate_plus(cohorts, {h: s[h]["xgb5"] for h in "AB"}),
                     "lgbm_alone": evaluate_plus(cohorts, {h: s[h]["lgbm"] for h in "AB"})}
        row = {k: {kk: strip(vv) for kk, vv in v.items()} for k, v in ev.items()}
        row["federated_vs_local"] = paired(ev["local"]["ensemble"], ev["federated"]["ensemble"])
        res[f"seed_{seed}"] = row
        for k in ("local", "federated"):
            e = row[k]["ensemble"]
            log(f"seed {seed} {k:9s} ensemble DET {e['det_fa15']:.3f} 12hW {e['det12w_fa15']:.3f} FA {e['fa_rate']:.3f} util {e['utility_fa15']:.3f}"
                f" | xgb5 AUROC {row[k]['xgb5_alone']['hourly']['auroc'] if 'hourly' in row[k]['xgb5_alone'] else float('nan')}")
        d = row["federated_vs_local"]
        log(f"seed {seed} Δdet {d['det_fa15']['mean']:+.3f} [{d['det_fa15']['ci95'][0]:+.3f},{d['det_fa15']['ci95'][1]:+.3f}] "
            f"Δutil {d['utility_fa15']['mean']:+.3f} [{d['utility_fa15']['ci95'][0]:+.3f},{d['utility_fa15']['ci95'][1]:+.3f}]")
        json.dump(res, open(res_f, "w"), indent=1, default=float)
    seeds = sorted(k for k in res if k.startswith("seed_"))
    res["decision"] = {"rule": "95% CI of the change in patients warned at FA-15 above zero in every seed",
                       "adopted": bool(seeds) and all(res[s]["federated_vs_local"]["det_fa15"]["ci95"][0] > 0 for s in seeds)}
    json.dump(res, open(res_f, "w"), indent=1, default=float)
    log(f"decision {res['decision']}")


if __name__ == "__main__":
    main()
