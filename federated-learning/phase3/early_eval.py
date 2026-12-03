"""Phase-III Step 3 evaluation: hour-1 models vs the 16-hour system, on the same patients.

    python -m phase3.early_eval --data <PhysioNet folder> --early <early run folder> \
        --scores16 <Phase-II npz folder> --results phase3/results

1. History length: validation AUROC/AUPRC of each hour-1 network for W = 4…48, overall and by
   ICU-hour band; the best W per architecture is picked on validation AUROC.
2. Ensemble: weighted XGB5 + LightGBM + Event-LSTM + Transformer (the Step-7 choice), cross-fitted
   on validation, thresholds per hospital on validation (max utility / 80% sensitivity / 5% false
   alerts), then refitted on all validation patients and evaluated once on test.
3. Comparison with the locked 16-hour ensemble from Step 7 on exactly the same test patients,
   including the patients that the 16-hour rule never scored, with patient-clustered bootstrap CIs."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from fedsepsis.metrics import ece

from .alerts import mode_thresholds
from .common import RowTable, combine_tables, load_split, patient_scores, window_metrics
from .ensemble import Weighted

BANDS = {"hours 1–6": (0, 5), "hours 7–12": (6, 11), "hours 13–16": (12, 15), "after hour 16": (16, 10 ** 9)}
WINDOWS = (4, 8, 12, 16, 24, 48)
SEED = 11


def by_band(y, p, hour, thr=None):
    out = {}
    for b, (lo, hi) in BANDS.items():
        m = (hour >= lo) & (hour <= hi)
        r = {"windows": int(m.sum()), "positives": int(y[m].sum())}
        if len(np.unique(y[m])) == 2:
            r.update({"auroc": roc_auc_score(y[m], p[m]), "auprc": average_precision_score(y[m], p[m])})
        if thr is not None:
            r.update({k: v for k, v in window_metrics(y[m], p[m] >= thr).items() if k in ("sensitivity", "specificity", "precision")})
        out[b] = r
    return out


def cross_fit(make, d, folds=5):
    out = np.zeros(len(d["y"]))
    for tr, te in GroupKFold(n_splits=folds).split(d["y"], d["y"], d["pid"]):
        out[te] = make().fit(d, tr).predict(d, te)
    return out


def per_patient_counts(ps, thr):
    rows = []
    for p in ps:
        a = np.nan_to_num(p.score, nan=-1) >= thr; sc = ~np.isnan(p.score); yy = p.y.astype(bool)
        from .utility import patient_utility
        d = {"tp": int((a & yy & sc).sum()), "fn": int((~a & yy & sc).sum()), "fp": int((a & ~yy & sc).sum()),
             "tn": int((~a & ~yy & sc).sum()), "septic": p.septic, "obs": patient_utility(p.y, a), "best": p.best_u, "none": p.none_u}
        if p.septic:
            d["flag"] = bool(a[:p.onset].any()); d["flag6"] = bool(a[:max(p.onset - 5, 0)].any())
        else:
            d["fa"] = bool(a.any())
        rows.append(d)
    return rows


def boot(groups, n=1000):
    """Patient-clustered bootstrap of (flagged, flagged 6h, false alert, utility, sensitivity)."""
    rng = np.random.default_rng(SEED)
    arr = []
    for g in groups:
        arr.append({k: np.array([d.get(k, 0) for d in g], float) for k in ("tp", "fn", "fp", "tn", "septic", "obs", "best", "none", "flag", "flag6", "fa")})
    keys = ("sensitivity", "specificity", "flagged_rate", "flagged_6h_rate", "false_alert_rate", "utility")
    draws = {k: [] for k in keys}
    for _ in range(n):
        s = {k: 0.0 for k in arr[0]}
        n_sep = n_non = 0.0
        for a in arr:
            idx = rng.integers(0, len(a["tp"]), len(a["tp"]))
            for k in a:
                s[k] += a[k][idx].sum()
            n_sep += a["septic"][idx].sum(); n_non += (1 - a["septic"][idx]).sum()
        draws["sensitivity"].append(s["tp"] / (s["tp"] + s["fn"])); draws["specificity"].append(s["tn"] / (s["tn"] + s["fp"]))
        draws["flagged_rate"].append(s["flag"] / n_sep); draws["flagged_6h_rate"].append(s["flag6"] / n_sep)
        draws["false_alert_rate"].append(s["fa"] / n_non); draws["utility"].append((s["obs"] - s["none"]) / (s["best"] - s["none"]))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in draws.items()}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--early", "--scores16", "--results"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    E = {(h, s): dict(np.load(os.path.join(a.early, f"{h}_{s}.npz"))) for h in "AB" for s in ("val", "test")}
    res = {"history_length": {}, "single_models": {}}

    # 1. history length, single networks (validation)
    nets = sorted({k[4:] for k in E[("A", "val")] if k.startswith("raw_") and "_w" in k})
    for name in nets:
        y = np.concatenate([E[(h, "val")]["y"] for h in "AB"]); p = np.concatenate([E[(h, "val")][f"raw_{name}"] for h in "AB"])
        hr = np.concatenate([E[(h, "val")]["hour"] for h in "AB"])
        res["history_length"][name] = {"val_auroc": roc_auc_score(y, p), "val_auprc": average_precision_score(y, p), "bands": by_band(y, p, hr)}
        print(f"{name:20s} val AUROC {res['history_length'][name]['val_auroc']:.4f} AUPRC {res['history_length'][name]['val_auprc']:.4f} "
              + " ".join(f"{b}: {v.get('auroc', float('nan')):.3f}" for b, v in res["history_length"][name]["bands"].items()), flush=True)
    for tree in ("xgb_ensemble5", "lightgbm"):
        y = np.concatenate([E[(h, "val")]["y"] for h in "AB"]); p = np.concatenate([E[(h, "val")][f"raw_{tree}"] for h in "AB"])
        hr = np.concatenate([E[(h, "val")]["hour"] for h in "AB"])
        res["single_models"][tree] = {"val_auroc": roc_auc_score(y, p), "val_auprc": average_precision_score(y, p), "bands": by_band(y, p, hr)}
        print(f"{tree:20s} val AUROC {res['single_models'][tree]['val_auroc']:.4f} AUPRC {res['single_models'][tree]['val_auprc']:.4f}", flush=True)
    best = {arch: max((n for n in nets if n.startswith(arch + "_w")), key=lambda n: res["history_length"][n]["val_auroc"])
            for arch in ("event_lstm", "transformer") if any(n.startswith(arch + "_w") for n in nets)}
    members = ["xgb_ensemble5", "lightgbm"] + [best[k] for k in ("event_lstm", "transformer") if k in best]
    res["chosen_members"] = members
    print("members (chosen on validation):", members, flush=True)

    # 2. ensemble + thresholds on validation, test once
    tables_t, tables_16, modes, pps, pps16 = {}, {}, {}, {}, {}
    res["hospitals"] = {}
    for h in "AB":
        splits, _ = load_split(a.data, h)
        val, test = E[(h, "val")], E[(h, "test")]
        oof = cross_fit(lambda: Weighted(members), val)
        tv = RowTable(patient_scores(splits["val"], val["y"], oof, val["pid"], val["hour"]))
        modes[h] = mode_thresholds(tv, oof)
        comb = Weighted(members).fit(val, np.arange(len(val["y"])))
        pt = comb.predict(test)
        tps = patient_scores(splits["test"], test["y"], pt, test["pid"], test["hour"])
        tables_t[h] = RowTable(tps)
        old = dict(np.load(os.path.join(a.scores16, f"{h}_test.npz")))
        p16 = np.load(os.path.join(a.results, f"{h}_test_phase3_ensemble.npy"))
        ps16 = patient_scores(splits["test"], old["y"], p16, old["pid"], old["hour"])
        tables_16[h] = RowTable(ps16)
        m16 = json.load(open(os.path.join(a.results, "ensemble_alerts.json")))["hospitals"][h]["thresholds"]
        pps[h] = per_patient_counts(tps, modes[h]["balanced"]); pps16[h] = per_patient_counts(ps16, m16["balanced"])
        res["hospitals"][h] = {"weights": dict(zip(members, comb.w.round(4).tolist())), "thresholds": modes[h], "thresholds_16h": m16,
                               "val_auroc_oof": roc_auc_score(val["y"], oof), "test_auroc": roc_auc_score(test["y"], pt),
                               "test_auprc": average_precision_score(test["y"], pt),
                               "test_auroc_rows_after_16": roc_auc_score(test["y"][test["hour"] >= 15], pt[test["hour"] >= 15]),
                               "test_bands_balanced": by_band(test["y"], pt, test["hour"], modes[h]["balanced"]),
                               "patients_scored": {"hour1": int(len(np.unique(test["pid"]))), "16h": int(len(np.unique(old["pid"])))}}
        np.save(os.path.join(a.results, f"{h}_test_hour1_ensemble.npy"), pt)
        print(h, res["hospitals"][h]["weights"], {k: round(v, 4) for k, v in modes[h].items()},
              "test AUROC", round(res["hospitals"][h]["test_auroc"], 4), flush=True)
    y = np.concatenate([E[(h, "test")]["y"] for h in "AB"]); p = np.concatenate([np.load(os.path.join(a.results, f"{h}_test_hour1_ensemble.npy")) for h in "AB"])
    res["pooled_test"] = {"auroc": roc_auc_score(y, p), "auprc": average_precision_score(y, p), "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p),
                          "windows": int(len(y)), "positive_windows": int(y.sum())}
    res["comparison_test"] = {}
    m16all = {h: res["hospitals"][h]["thresholds_16h"] for h in "AB"}
    for m in ("balanced", "high_sensitivity", "low_false_alert", "sens_70", "fa_15"):
        r1 = combine_tables([tables_t["A"], tables_t["B"]], [modes["A"][m], modes["B"][m]])
        r16 = combine_tables([tables_16["A"], tables_16["B"]], [m16all["A"][m], m16all["B"][m]])
        cm = [window_metrics(E[(h, "test")]["y"], np.load(os.path.join(a.results, f"{h}_test_hour1_ensemble.npy")) >= modes[h][m]) for h in "AB"]
        r1.update({k: cm[0][k] + cm[1][k] for k in ("tp", "fp", "tn", "fn")})
        res["comparison_test"][m] = {"hour1": r1, "16h": r16}
        print(f"test {m:16s} HOUR-1 sens {r1['sensitivity']:.3f} spec {r1['specificity']:.3f} prec {r1['precision']:.3f} flag {r1['flagged_rate']:.3f} "
              f"6h {r1['flagged_6h_rate']:.3f} 12h {r1['alert_in_12h_rate']:.3f} FA {r1['false_alert_rate']:.3f} U {r1['utility']:.3f} | "
              f"16h flag {r16['flagged_rate']:.3f} 6h {r16['flagged_6h_rate']:.3f} FA {r16['false_alert_rate']:.3f} U {r16['utility']:.3f}", flush=True)
    res["bootstrap_balanced"] = {"hour1": boot([pps["A"], pps["B"]]), "16h": boot([pps16["A"], pps16["B"]])}
    print("bootstrap", json.dumps(res["bootstrap_balanced"]), flush=True)
    json.dump(res, open(os.path.join(a.results, "early_results.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
