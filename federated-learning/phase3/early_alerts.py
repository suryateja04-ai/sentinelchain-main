"""Step 3 + Step 8: alert policies on the hour-1 ensemble (tuned on cross-fitted validation, test once).

    python -m phase3.early_alerts --data <PhysioNet folder> --early <early run folder> --results phase3/results"""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np

from .alerts import policy_metrics, pooled
from .common import RowTable, load_split, patient_scores
from .early_eval import cross_fit
from .ensemble import Weighted


def grid(T):
    pols = [{"name": "threshold", "kind": "threshold", "T": T}]
    for k, f in itertools.product((2, 3, 4), (0.8, 1.0, 1.25, 1.5)):
        pols.append({"name": f"persist k={k} at {f:g}×T", "kind": "persist", "k": k, "T": T * f})
    for f in (1.5, 2.0, 2.5, 3.0):
        pols.append({"name": f"threshold {f:g}×T", "kind": "threshold", "T": T * f})
    return pols


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--early", "--results"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    er = json.load(open(os.path.join(a.results, "early_results.json")))
    members = er["chosen_members"]
    vps, tps, T = {}, {}, {}
    for h in "AB":
        splits, _ = load_split(a.data, h)
        val = dict(np.load(os.path.join(a.early, f"{h}_val.npz"))); test = dict(np.load(os.path.join(a.early, f"{h}_test.npz")))
        oof = cross_fit(lambda: Weighted(members), val)
        pt = np.load(os.path.join(a.results, f"{h}_test_hour1_ensemble.npy"))
        vps[h] = patient_scores(splits["val"], val["y"], oof, val["pid"], val["hour"])
        tps[h] = patient_scores(splits["test"], test["y"], pt, test["pid"], test["hour"])
        T[h] = er["hospitals"][h]["thresholds"]["balanced"]
    out = {}
    for pa, pb in zip(grid(T["A"]), grid(T["B"])):
        v = pooled(policy_metrics(vps["A"], pa), policy_metrics(vps["B"], pb))
        out[pa["name"]] = {"validation": v}
    # choose on validation: most patients flagged >= 6 h early with false-alert patients <= 15%, and <= 25%
    pick = {}
    for budget in (0.15, 0.25):
        ok = {n: r for n, r in out.items() if r["validation"]["false_alert_rate"] <= budget}
        pick[budget] = max(ok, key=lambda n: (ok[n]["validation"]["flagged_6h_rate"], ok[n]["validation"]["utility"])) if ok else None
    pick["max_utility"] = max(out, key=lambda n: out[n]["validation"]["utility"])
    names = {p["name"]: (p, q) for p, q in zip(grid(T["A"]), grid(T["B"]))}
    for n in set(pick.values()) | {"threshold"}:
        if n is None:
            continue
        pa, pb = names[n]
        out[n]["test"] = pooled(policy_metrics(tps["A"], pa), policy_metrics(tps["B"], pb))
    for n, r in out.items():
        v = r["validation"]; t = r.get("test")
        print(f"{n:28s} VAL flag {v['flagged_rate']:.3f} 6h {v['flagged_6h_rate']:.3f} FA {v['false_alert_rate']:.3f} "
              f"notif/pd {v['notifications_per_non_sepsis_patient_day']:.2f} U {v['utility']:.3f}"
              + (f" | TEST flag {t['flagged_rate']:.3f} 6h {t['flagged_6h_rate']:.3f} 12h {t['alert_in_12h_rate']:.3f} FA {t['false_alert_rate']:.3f} "
                 f"notif/pd {t['notifications_per_non_sepsis_patient_day']:.2f} U {t['utility']:.3f}" if t else ""), flush=True)
    print("chosen on validation:", {str(k): v for k, v in pick.items()})
    json.dump({"policies": out, "chosen": {str(k): v for k, v in pick.items()}}, open(os.path.join(a.results, "early_alerts.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
