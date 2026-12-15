"""Phase VI ablation study: what each part of the adopted system contributes.

    python -m phase6.ablation --ids <phase5/verify> --fedplus <fed_trees_plus folder> --out phase6/results

Every row removes or replaces one part of the adopted system (W3: federated histogram trees with
signature features averaged over 3 seeds, Event-LSTM and Transformer, isotonic calibration and
learned weights, per-hospital alert threshold at a 15% false-alert budget) and is scored on the
validation patients with exactly the Phase III-VI procedure: ensemble scores cross-fitted over
5 patient folds, the FA-15 threshold chosen on those cross-fitted scores. Each row is compared with
the full system on the same patients (paired patient bootstrap, 2,000 resamples).

Only saved validation scores are used. Nothing here is fitted on dev_confirm, test or lockbox
patients, and nothing here changes the adopted model: the ablation explains it, it does not
select it. For "one training seed" the three single-seed systems are scored separately and their
per-patient flags averaged, so the row describes a typical single-seed system."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from phase3.common import RowTable
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_eval import at_fa_budget, patients_from_rows
from phase4.evalx import evaluate_fixed, evaluate_plus, paired, strip

MEMBERS = ["xgb5", "lgbm", "lstm", "trf"]
NAMES = {"xgb5": "XGBoost ×5", "lgbm": "LightGBM", "lstm": "Event-LSTM", "trf": "Transformer"}
SEEDS = (0, 1, 2)


class EqualWeights(Weighted):
    """Isotonic calibration per model, equal weights (no learned weighting)."""

    def fit(self, d, idx):
        super().fit(d, idx)
        self.w = np.full(len(self.models), 1 / len(self.models)); return self


class RawMean:
    """Plain average of the raw model scores: no calibration, no learned weights."""

    def __init__(self, models):
        self.models = models

    def fit(self, d, idx):
        return self

    def predict(self, d, idx=None):
        idx = slice(None) if idx is None else idx
        return np.mean([d[f"raw_{m}"][idx] for m in self.models], 0)


def draw_average(results):
    fl = [r["_flags"] for r in results]
    return {"_flags": {k: (fl[0][k] if k == "sep" else np.mean([f[k] for f in fl], 0)) for k in fl[0]}}


def summary(results):
    keys = ("det_fa15", "det6_fa15", "fa_rate", "det12w_fa15", "utility_fa15", "auroc", "auprc")
    return {k: float(np.mean([r[k] for r in results])) for k in keys}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--ids", "--fedplus", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    mv = dict(np.load(os.path.join(a.ids, "phase4_members_val.npz")))
    coh = {h: {"y": mv[f"{h}_y"], "pid": mv[f"{h}_pid"], "hour": mv[f"{h}_hour"]} for h in "AB"}
    nets = {h: {"lstm": mv[f"{h}_lstm"], "trf": mv[f"{h}_trf"]} for h in "AB"}
    runs = {arm: [np.load(os.path.join(a.fedplus, f"scores_{arm}_s{s}.npz")) for s in SEEDS] for arm in ("F3", "W3")}

    def trees(arm, seeds=SEEDS):
        return {h: {m: np.mean([runs[arm][s][f"val_{h}_{m}"] for s in seeds], 0) for m in ("xgb5", "lgbm")} for h in "AB"}

    raw_w3 = {h: trees("W3")[h] | nets[h] for h in "AB"}
    raw_f3 = {h: trees("F3")[h] | nets[h] for h in "AB"}
    raw_p4 = {h: {"xgb5": mv[f"{h}_xgb5"], "lgbm": mv[f"{h}_lgbm_pbal"], **nets[h]} for h in "AB"}
    raw_p4_std = {h: dict(raw_p4[h], lgbm=mv[f"{h}_lgbm_base"]) for h in "AB"}

    def system(raw, members=MEMBERS, make=Weighted):
        sc = {h: cross_fit(lambda: make(members), coh[h] | {f"raw_{m}": raw[h][m] for m in members}) for h in "AB"}
        return evaluate_plus(coh, sc), sc

    full, full_sc = system(raw_w3)
    log(f"full system: DET {full['det_fa15']:.3f} FA {full['fa_rate']:.3f} U {full['utility_fa15']:.3f} AUROC {full['auroc']:.3f}")
    rows = []

    def add(group, name, what, results, base=None):
        res = results if isinstance(results, list) else [results]
        cmp = draw_average(res) if len(res) > 1 else res[0]
        r = {"group": group, "name": name, "what": what, **summary(res), "change_vs_full": paired(base or full, cmp)}
        if len(res) > 1:
            r["runs_averaged"] = len(res)
        f = cmp["_flags"]; nA = len(np.unique(coh["A"]["pid"]))          # patients are ordered hospital A, then B
        r["hospitals"] = {h: {"det_fa15": float(f["flag"][sl][f["sep"][sl]].mean()), "fa_rate": float(f["fa"][sl][~f["sep"][sl]].mean())}
                          for h, sl in (("A", slice(0, nA)), ("B", slice(nA, None)))}
        rows.append(r)
        d = r["change_vs_full"]["det_fa15"]
        log(f"{name:48s} DET {r['det_fa15']:.3f} FA {r['fa_rate']:.3f} U {r['utility_fa15']:.3f} AUROC {r['auroc']:.3f} "
            f"Δdet {d['mean']:+.3f} [{d['ci95'][0]:+.3f},{d['ci95'][1]:+.3f}]")

    add("full", "Full system (adopted)", "federated trees + signature features, 3 seeds, 4-model weighted ensemble, per-hospital threshold", full)
    # --- federation and features
    add("features", "− signature features", "federated trees on the 259 Phase-IV features only (F3)", system(raw_f3)[0])
    add("features", "− federated trees (per-hospital trees)", "each hospital's trees trained only on its own patients, no signature features (Phase IV)", system(raw_p4)[0])
    add("features", "− seed averaging (one training seed)", "W3 trees from a single seed; the 3 single-seed systems averaged",
        [system({h: trees("W3", (s,))[h] | nets[h] for h in "AB"})[0] for s in SEEDS])
    # --- ensemble members
    for m in MEMBERS:
        add("ensemble", f"− {NAMES[m]}", f"ensemble re-fitted without {NAMES[m]}", system(raw_w3, [x for x in MEMBERS if x != m])[0])
    add("ensemble", "trees only (XGBoost + LightGBM)", "no neural networks", system(raw_w3, ["xgb5", "lgbm"])[0])
    add("ensemble", "networks only (Event-LSTM + Transformer)", "no tree models", system(raw_w3, ["lstm", "trf"])[0])
    for m in MEMBERS:
        add("single", f"{NAMES[m]} alone", "single calibrated model", system(raw_w3, [m])[0])
    # --- combination
    add("combination", "− learned weights (equal weights)", "isotonic calibration kept, all four models weighted 1/4", system(raw_w3, make=EqualWeights)[0])
    add("combination", "− calibration and weights (raw average)", "plain average of the four raw scores", system(raw_w3, make=RawMean)[0])
    # --- alerting
    pool = [q for h in "AB" for q in patients_from_rows(coh[h]["y"], coh[h]["pid"], coh[h]["hour"], full_sc[h])]
    thr = at_fa_budget(RowTable(pool), np.concatenate([full_sc[h] for h in "AB"]))[0]
    add("alerting", "− per-hospital threshold (one shared threshold)", "one threshold for both hospitals at the same 15% false-alert budget",
        evaluate_fixed(coh, full_sc, {h: thr for h in "AB"}))
    # --- Phase-IV component, measured on the Phase-IV system
    p4 = system(raw_p4)[0]
    add("phase4", "Phase-IV system: − patient-balanced LightGBM", "standard LightGBM instead (change vs the Phase-IV system)", system(raw_p4_std)[0], base=p4)
    rows[-1]["reference"] = "Phase-IV system"

    res = {"design": __doc__.split("\n\n")[1] + "\n\n" + __doc__.split("\n\n")[2], "full": strip(full),
           "patients": {"sepsis": int(full["_flags"]["sep"].sum()), "non_sepsis": int((~full["_flags"]["sep"]).sum())}, "rows": rows}
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "ablation.json"), "w"), indent=1, default=float)
    log("written ablation.json")


if __name__ == "__main__":
    main()
