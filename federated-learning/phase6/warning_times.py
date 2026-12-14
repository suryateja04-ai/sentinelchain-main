"""Warning time per sepsis patient on dev_confirm: Phase IV vs the adopted Phase-VI model (no choices made here).

    python -m phase6.warning_times --ids <phase5/verify> --runs <fed_trees_plus output> --out phase6/results/warning_times.json

Both systems use thresholds, calibrators and weights fitted on validation (FA-15). Lead = onset hour - first alert hour,
onset = first positive label + 6 h, alerts counted only before onset."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .fed_trees_plus import SEEDS, ensemble_eval


def leads(conf, scores, thr):
    out = {}
    for h in "AB":
        c = conf[h]
        for p in np.unique(c["pid"]):
            m = c["pid"] == p; y = c["y"][m]
            if y.any():
                on = int(np.argmax(y)) + 6; a = np.flatnonzero(scores[h][m][:on] >= thr[h])
                out[f"{h}:{p}"] = int(on - a[0]) if len(a) else None
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--ids", "--runs", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    mv = dict(np.load(os.path.join(a.ids, "phase4_members_val.npz"))); mc = dict(np.load(os.path.join(a.ids, "phase4_members_dev_confirm.npz")))
    runs = [np.load(os.path.join(a.runs, f"scores_W3_s{s}.npz")) for s in SEEDS]
    val = {h: {k: mv[f"{h}_{k}"] for k in ("y", "pid", "hour")} for h in "AB"}
    conf = {h: {k: mc[f"{h}_{k}"] for k in ("y", "pid", "hour")} for h in "AB"}
    L = {}
    for arm in ("phase4", "phase6"):
        raw = {}
        for s, z in (("val", mv), ("conf", mc)):
            raw[s] = {}
            for h in "AB":
                d = {"lstm": z[f"{h}_lstm"], "trf": z[f"{h}_trf"]}
                if arm == "phase4":
                    d |= {"xgb5": z[f"{h}_xgb5"], "lgbm": z[f"{h}_lgbm_pbal"]}
                else:
                    d |= {m: np.mean([r[f"{s}_{h}_{m}"] for r in runs], 0) for m in ("xgb5", "lgbm")}
                raw[s][h] = d
        thr, _, cs = ensemble_eval(val, True, raw["val"], raw["conf"])
        L[arm] = leads(conf, cs, thr)
    both = [k for k in L["phase4"] if L["phase4"][k] is not None and L["phase6"][k] is not None]
    only6 = sorted(L["phase6"][k] for k in L["phase4"] if L["phase4"][k] is None and L["phase6"][k] is not None)
    only4 = sorted(L["phase4"][k] for k in L["phase4"] if L["phase4"][k] is not None and L["phase6"][k] is None)
    d = np.array([L["phase6"][k] - L["phase4"][k] for k in both])
    res = {"sepsis_patients": len(L["phase4"]),
           "median_lead_h": {arm: float(np.median([v for v in L[arm].values() if v is not None])) for arm in L},
           "warned_by_both": len(both), "among_both": {"earlier": int((d > 0).sum()), "same_hour": int((d == 0).sum()), "later": int((d < 0).sum()),
                                                        "median_change_h": float(np.median(d))},
           "warned_only_by_phase6": {"n": len(only6), "lead_h": only6, "less_than_6h": int(sum(v < 6 for v in only6))},
           "warned_only_by_phase4": {"n": len(only4), "lead_h": only4}}
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res))


if __name__ == "__main__":
    main()
