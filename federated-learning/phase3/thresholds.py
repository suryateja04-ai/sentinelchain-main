"""Phase-III Step 2: patient-level threshold optimisation on validation patients only.

    python -m phase3.thresholds --data <PhysioNet folder> --scores <npz folder> --audit phase3/results --out phase3/results

Validation scores are the patient-grouped out-of-fold stacking probabilities written by
phase3.audit (the deployed meta-learner saw every validation patient, so its in-sample scores
would flatter any threshold). Thresholds are chosen per hospital on validation only, locked,
then evaluated once on test patients with patient-clustered bootstrap confidence intervals.
Rows before the first 16-hour window carry no prediction (no alert), as in the deployed system."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, roc_auc_score, roc_curve

from .common import load_split, patient_metrics, patient_scores, window_metrics
from .utility import normalized_utility, patient_utility

SENS_TARGETS = (0.6, 0.7, 0.8, 0.9)
FA_BUDGETS = (0.05, 0.10, 0.15, 0.20, 0.25)
PHASE2 = {"A": 0.06214195065825716, "B": 0.05587379862386894}
SEED = 7


def sweep(ps, y, p, grid):
    rows = []
    for t in grid:
        w = window_metrics(y, p >= t)
        pm = patient_metrics(ps, t); pm.pop("_per_patient")
        rows.append({**{k: w[k] for k in ("sensitivity", "specificity", "precision", "f1", "f2", "accuracy", "alerts_per_100_windows")}, **pm})
    return rows


def pick(rows, sens=None, fa=None, utility=False):
    if sens is not None:
        ok = [r for r in rows if r["sensitivity"] >= sens]
        return max(ok, key=lambda r: r["threshold"]) if ok else None
    if fa is not None:
        ok = [r for r in rows if r["false_alert_rate"] <= fa]
        return min(ok, key=lambda r: r["threshold"]) if ok else None
    return max(rows, key=lambda r: r["utility"])


def per_patient(ps, thr):
    """Per-patient counts for clustered bootstrap."""
    out = []
    for p in ps:
        a = np.nan_to_num(p.score, nan=-1) >= thr
        sc = ~np.isnan(p.score)
        yy = p.y.astype(bool)
        d = {"tp": int((a & yy & sc).sum()), "fp": int((a & ~yy & sc).sum()), "fn": int((~a & yy & sc).sum()),
             "tn": int((~a & ~yy & sc).sum()), "septic": p.septic, "obs": patient_utility(p.y, a), "best": p.best_u, "none": p.none_u}
        if p.septic:
            d["flag"] = bool(a[:p.onset].any()); d["flag6"] = bool(a[:max(p.onset - 5, 0)].any())
        else:
            d["fa"] = bool(a.any())
        out.append(d)
    return out


def summarise(pp):
    s = lambda k: sum(d[k] for d in pp)
    sep = [d for d in pp if d["septic"]]; non = [d for d in pp if not d["septic"]]
    tp, fp, fn, tn = s("tp"), s("fp"), s("fn"), s("tn")
    return {"sensitivity": tp / max(tp + fn, 1), "specificity": tn / max(tn + fp, 1), "precision": tp / max(tp + fp, 1),
            "accuracy": (tp + tn) / max(tp + fp + fn + tn, 1),
            "flagged_rate": sum(d["flag"] for d in sep) / max(len(sep), 1),
            "flagged_6h_rate": sum(d["flag6"] for d in sep) / max(len(sep), 1),
            "false_alert_rate": sum(d["fa"] for d in non) / max(len(non), 1),
            "utility": normalized_utility([d["obs"] for d in pp], [d["best"] for d in pp], [d["none"] for d in pp])}


def bootstrap(groups, n=1000):
    """groups: list of per-patient lists (one per hospital); resample patients within each."""
    rng = np.random.default_rng(SEED)
    keys = list(summarise(sum(groups, [])).keys())
    draws = {k: [] for k in keys}
    for _ in range(n):
        sample = []
        for g in groups:
            idx = rng.integers(0, len(g), len(g))
            sample += [g[i] for i in idx]
        r = summarise(sample)
        for k in keys:
            draws[k].append(r[k])
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--scores", "--audit", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--boot", type=int, default=1000)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {"hospitals": {}, "note": "thresholds chosen on validation (out-of-fold stacking) only; test evaluated once after locking"}
    test_pp, curves = {}, {}
    for h in "AB":
        splits, _ = load_split(a.data, h)
        val = dict(np.load(os.path.join(a.scores, f"{h}_val.npz"))); test = dict(np.load(os.path.join(a.scores, f"{h}_test.npz")))
        oof = np.load(os.path.join(a.audit, f"{h}_val_oof.npy"))
        vps = patient_scores(splits["val"], val["y"], oof, val["pid"], val["hour"])
        tps = patient_scores(splits["test"], test["y"], test["p"], test["pid"], test["hour"])
        grid = np.unique(np.round(np.quantile(oof, np.linspace(0.20, 0.9995, 160)), 6))
        rows = sweep(vps, val["y"], oof, grid)
        ops = {"phase2": next(r for r in sweep(vps, val["y"], oof, [PHASE2[h]]))}
        for s in SENS_TARGETS:
            ops[f"sens_{int(s * 100)}"] = pick(rows, sens=s)
        for f in FA_BUDGETS:
            ops[f"fa_{int(f * 100)}"] = pick(rows, fa=f)
        ops["max_utility"] = pick(rows, utility=True)
        modes = {"phase2": PHASE2[h], "high_sensitivity": ops["sens_80"]["threshold"],
                 "balanced": ops["max_utility"]["threshold"], "low_false_alert": ops["fa_5"]["threshold"]}
        test_eval = {}
        for name, t in {**{k: v["threshold"] for k, v in ops.items() if v}, **modes}.items():
            w = window_metrics(test["y"], test["p"] >= t); pm = patient_metrics(tps, t); pm.pop("_per_patient")
            test_eval[name] = {**w, **pm}
        test_pp[h] = {m: per_patient(tps, t) for m, t in modes.items()}
        curves[h] = {"val_rows": rows,
                     "roc_val": [x.tolist() for x in roc_curve(val["y"], oof)[:2]],
                     "roc_test": [x.tolist() for x in roc_curve(test["y"], test["p"])[:2]],
                     "pr_val": [x.tolist() for x in precision_recall_curve(val["y"], oof)[:2]],
                     "pr_test": [x.tolist() for x in precision_recall_curve(test["y"], test["p"])[:2]]}
        res["hospitals"][h] = {"val_auroc_oof": roc_auc_score(val["y"], oof), "val_auprc_oof": average_precision_score(val["y"], oof),
                               "test_auroc": roc_auc_score(test["y"], test["p"]), "test_auprc": average_precision_score(test["y"], test["p"]),
                               "validation_operating_points": ops, "modes": modes, "test": test_eval}
        print(h, {m: round(t, 4) for m, t in modes.items()}, flush=True)
        for m in modes:
            r = test_eval[m]
            print(f"  {m:17s} val→test  sens {r['sensitivity']:.3f} spec {r['specificity']:.3f} prec {r['precision']:.3f} "
                  f"flag {r['flagged_rate']:.3f} 6h {r['flagged_6h_rate']:.3f} FA {r['false_alert_rate']:.3f} U {r['utility']:.3f}", flush=True)
    comb = {}
    for m in ("phase2", "high_sensitivity", "balanced", "low_false_alert"):
        comb[m] = {"point": summarise(test_pp["A"][m] + test_pp["B"][m]),
                   "ci95": bootstrap([test_pp["A"][m], test_pp["B"][m]], a.boot),
                   "A_ci95": bootstrap([test_pp["A"][m]], a.boot), "B_ci95": bootstrap([test_pp["B"][m]], a.boot)}
        print("combined", m, {k: round(v, 3) for k, v in comb[m]["point"].items()}, flush=True)
    res["combined_test"] = comb
    json.dump(res, open(os.path.join(a.out, "thresholds.json"), "w"), indent=1, default=float)
    json.dump(curves, open(os.path.join(a.out, "threshold_curves.json"), "w"), default=float)


if __name__ == "__main__":
    main()
