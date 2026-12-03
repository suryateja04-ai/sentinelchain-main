"""Phase-III Step 5: feature-group ablation with LightGBM (validation only).

    python -m phase3.stage2_trees --cache <stage-2 cache> --out <folder>

Each feature set trains one LightGBM per hospital on its train_core patients (Phase-II settings);
the two copies are averaged weighted by training rows, as the federation shares tree models.
Only validation rows are scored."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from fedsepsis.shared import _lgbm, _xgb

from .stage2_data import load_cache
from .stage2_eval import evaluate, paired_bootstrap, strip
from .features_v3 import GROUPS


def columns(meta, groups):
    nb = len(meta["base_names"])
    extra = [nb + i for i, g in enumerate(meta["extra_groups"]) if g in groups]
    return list(range(nb)) + extra


def matrix(d, cols, nb):
    X = np.concatenate([d["base"], d["extra"]], 1)
    return X[:, cols]


def train_score(kind, cols, train, val, nb, seed=0):
    models, n = [], []
    for h in "AB":
        X = matrix(train[h], cols, nb); y = train[h]["y"]
        m = (_lgbm(seed).fit(X, y),) if kind == "lightgbm" else tuple(_xgb(seed + k).fit(X, y) for k in range(5))
        models.append(m); n.append(len(y))
    out = {}
    for h in "AB":
        X = matrix(val[h], cols, nb)
        out[h] = sum(np.mean([mm.predict_proba(X)[:, 1] for mm in m], 0) * w for m, w in zip(models, n)) / sum(n)
    return out, models


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--cache", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--configs", default="ablation")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = json.load(open(os.path.join(a.cache, "stage2_meta.json")))
    nb = len(meta["base_names"])
    train = {h: load_cache(a.cache, h, "train_core") for h in "AB"}
    val = {h: load_cache(a.cache, h, "val") for h in "AB"}
    cohorts = {h: {k: val[h][k] for k in ("y", "pid", "hour")} for h in "AB"}
    if a.configs.startswith("xgb:"):                     # train XGBoost x5 on a chosen feature set
        groups = [g for g in a.configs[4:].split("+") if g and g != "base"]
        name = "base" + "".join(f"+{g}" for g in groups)
        s, models = train_score("xgb_ensemble5", columns(meta, groups), train, val, nb)
        np.savez_compressed(os.path.join(a.out, f"xgb5_val_{name}.npz"), **{h: s[h] for h in "AB"})
        r = evaluate(cohorts, s)
        print(f"xgb5 {name}: DET@FA15 {r['det_fa15']:.3f} 6h {r['det6_fa15']:.3f} FA {r['fa_rate']:.3f} "
              f"prec {r['precision_at_threshold']:.3f} AUPRC {r['auprc']:.4f} AUROC {r['auroc']:.4f}", flush=True)
        json.dump(strip(r), open(os.path.join(a.out, f"xgb5_{name}.json"), "w"), indent=1, default=float)
        return
    configs = {"base": []}
    for g in GROUPS:
        configs[f"base+{g}"] = [g]
    configs["base+all"] = list(GROUPS)
    for g in GROUPS:
        configs[f"all-{g}"] = [x for x in GROUPS if x != g]
    res, t0, base_eval = {}, time.time(), None
    for name, groups in configs.items():
        cols = columns(meta, groups)
        s, _ = train_score("lightgbm", cols, train, val, nb)
        r = evaluate(cohorts, s)
        if name == "base":
            base_eval = r
        r["vs_base"] = paired_bootstrap(base_eval, r) if name != "base" else None
        res[name] = {**strip(r), "n_features": len(cols)}
        np.savez_compressed(os.path.join(a.out, f"lgbm_val_{name}.npz"), **{h: s[h] for h in "AB"})
        vb = r["vs_base"]
        print(f"[{time.time() - t0:5.0f}s] {name:18s} n={len(cols):3d} DET@FA15 {r['det_fa15']:.3f} 6h {r['det6_fa15']:.3f} "
              f"FA {r['fa_rate']:.3f} prec {r['precision_at_threshold']:.3f} AUPRC {r['auprc']:.4f} AUROC {r['auroc']:.4f}"
              + (f" | Δdet {vb['det_fa15']['mean']:+.3f} [{vb['det_fa15']['ci95'][0]:+.3f},{vb['det_fa15']['ci95'][1]:+.3f}]" if vb else ""), flush=True)
        json.dump(res, open(os.path.join(a.out, "feature_ablation.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
