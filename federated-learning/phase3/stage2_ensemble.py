"""Evaluate neural candidates alone and inside the 4-model ensemble (validation only).

    python -m phase3.stage2_ensemble --trees <step-5 folder> --tree-set <feature set> \
        --neural <step-4/6 folder> --base-lstm <run> --base-trf <run> --runs r1,r2 --out <json>

The ensemble is the Phase-III baseline: weighted average of XGBoost x5, LightGBM, Event-LSTM and
Transformer, cross-fitted on validation patients (patient-grouped 5-fold isotonic calibration and
SLSQP weights). A candidate network replaces the matching baseline network; everything else is fixed."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .ensemble import Weighted
from .early_eval import cross_fit
from .stage2_eval import evaluate, paired_bootstrap, strip


def load(trees, tree_set, neural, runs):
    idx = {h: dict(np.load(os.path.join(neural, f"{h}_val_index.npz"), allow_pickle=False)) for h in "AB"}
    d = {h: {"y": idx[h]["y"], "pid": idx[h]["pid"], "hour": idx[h]["hour"]} for h in "AB"}
    for kind in ("lightgbm", "xgb_ensemble5"):
        f = os.path.join(trees, f"{'lgbm' if kind == 'lightgbm' else 'xgb5'}_val_{tree_set}.npz")
        if os.path.exists(f):
            z = np.load(f)
            for h in "AB":
                d[h][f"raw_{kind}"] = z[h]
    for r in runs:
        z = np.load(os.path.join(neural, f"val_{r}.npz"))
        for h in "AB":
            d[h][f"raw_{r}"] = z[h]
    return d


def ensemble_eval(d, members):
    oof = {h: cross_fit(lambda: Weighted(members), d[h]) for h in "AB"}
    return evaluate({h: {k: d[h][k] for k in ("y", "pid", "hour")} for h in "AB"}, oof)


def main():
    ap = argparse.ArgumentParser()
    for k in ("--trees", "--tree-set", "--neural", "--base-lstm", "--base-trf", "--runs", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--combos", default="", help="comma-separated lstm_run+trf_run pairs replacing both networks")
    a = ap.parse_args()
    runs = [r for r in a.runs.split(",") if r]
    combos = [c.split("+") for c in a.combos.split(",") if c]
    runs += [r for c in combos for r in c if r not in runs]
    d = load(a.trees, a.tree_set, a.neural, sorted(set(runs) | {a.base_lstm, a.base_trf}))
    trees = [k[4:] for k in d["A"] if k.startswith("raw_") and k[4:] in ("xgb_ensemble5", "lightgbm")]
    meta = json.load(open(os.path.join(a.neural, "runs.json")))
    base_members = trees + [a.base_lstm, a.base_trf]
    base = ensemble_eval(d, base_members)
    cohorts = {h: {k: d[h][k] for k in ("y", "pid", "hour")} for h in "AB"}
    res = {"baseline": {"members": base_members, **strip(base),
                        "single": {r: strip(evaluate(cohorts, {h: d[h][f"raw_{r}"] for h in "AB"})) for r in (a.base_lstm, a.base_trf)}}}
    for r, v in res["baseline"]["single"].items():
        print(f"{r:26s} single: AUPRC {v['auprc']:.4f} DET {v['det_fa15']:.3f} prec {v['precision_at_threshold']:.3f}", flush=True)
    print(f"{'baseline':26s} DET@FA15 {base['det_fa15']:.3f} 6h {base['det6_fa15']:.3f} FA {base['fa_rate']:.3f} "
          f"prec {base['precision_at_threshold']:.3f} AUPRC {base['auprc']:.4f}", flush=True)
    for r in runs:
        if r in (a.base_lstm, a.base_trf):
            continue
        single = evaluate({h: {k: d[h][k] for k in ("y", "pid", "hour")} for h in "AB"}, {h: d[h][f"raw_{r}"] for h in "AB"})
        is_trf = meta[r]["options"]["model"].startswith("transformer")
        members = trees + ([a.base_lstm, r] if is_trf else [r, a.base_trf])
        ens = ensemble_eval(d, members)
        pb = paired_bootstrap(base, ens)
        res[r] = {"members": members, "single": strip(single), "ensemble": strip(ens), "ensemble_vs_baseline": pb,
                  "options": meta[r]["options"]}
        print(f"{r:26s} single: AUPRC {single['auprc']:.4f} DET {single['det_fa15']:.3f} prec {single['precision_at_threshold']:.3f} | "
              f"ensemble: DET@FA15 {ens['det_fa15']:.3f} 6h {ens['det6_fa15']:.3f} FA {ens['fa_rate']:.3f} prec {ens['precision_at_threshold']:.3f} "
              f"AUPRC {ens['auprc']:.4f} | Δdet {pb['det_fa15']['mean']:+.3f} [{pb['det_fa15']['ci95'][0]:+.3f},{pb['det_fa15']['ci95'][1]:+.3f}]", flush=True)
    for lr, tr in combos:
        members = trees + [lr, tr]
        ens = ensemble_eval(d, members); pb = paired_bootstrap(base, ens)
        res[f"{lr}+{tr}"] = {"members": members, "ensemble": strip(ens), "ensemble_vs_baseline": pb}
        print(f"{lr + '+' + tr:26s} ensemble: DET@FA15 {ens['det_fa15']:.3f} 6h {ens['det6_fa15']:.3f} FA {ens['fa_rate']:.3f} "
              f"prec {ens['precision_at_threshold']:.3f} AUPRC {ens['auprc']:.4f} | Δdet {pb['det_fa15']['mean']:+.3f} "
              f"[{pb['det_fa15']['ci95'][0]:+.3f},{pb['det_fa15']['ci95'][1]:+.3f}] Δ6h {pb['det6_fa15']['mean']:+.3f} "
              f"[{pb['det6_fa15']['ci95'][0]:+.3f},{pb['det6_fa15']['ci95'][1]:+.3f}]", flush=True)
    json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
