"""Phase V Step 3: alert reliability of a locked system (no choices are made on dev_confirm).

    python -m phase5.reliability --verify <verify folder> --members xgb5,lgbm_pbal,lstm,trf --out <json>

* Operating points: per-hospital thresholds for 10/15/20/25/30% non-sepsis false alerts read off the
  cross-fitted VALIDATION scores, then applied unchanged to dev_confirm.
* Early- vs late-onset detection (onset <= 24 h after the first recorded hour vs later).
* Uncertainty (weighted SD of calibrated members) and data sufficiency: how alert precision and
  sepsis rates differ by level – checks that 'uncertain' and 'insufficient data' mean something.
* Notification burden with the preserved 12 h cooldown."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from phase3.common import RowTable
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_eval import patients_from_rows
from phase4.evalx import evaluate_fixed, strip

from .predictor import MIN_HISTORY_H

FAS = (0.10, 0.15, 0.20, 0.25, 0.30)


def thr_at(oof, d, fa):
    ps = patients_from_rows(d["y"], d["pid"], d["hour"], oof)
    non = np.array([np.nanmax(q.score) for q in ps if not q.septic])
    return float(np.quantile(non, 1 - fa)) + 1e-12


def early_late(c, p, thr):
    e, l = [], []
    for h in c:
        for q in patients_from_rows(c[h]["y"], c[h]["pid"], c[h]["hour"], p[h]):
            if q.septic:
                (e if q.onset <= 24 else l).append(bool((np.nan_to_num(q.score[:q.onset], nan=-1) >= thr[h]).any()))
    return {"early_onset": {"n": len(e), "detected": float(np.mean(e))}, "late_onset": {"n": len(l), "detected": float(np.mean(l))}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", required=True); ap.add_argument("--members", default="xgb5,lgbm_pbal,lstm,trf"); ap.add_argument("--out", required=True)
    a = ap.parse_args(); members = a.members.split(",")
    V = dict(np.load(os.path.join(a.verify, "phase4_members_val.npz"))); C = dict(np.load(os.path.join(a.verify, "phase4_members_dev_confirm.npz")))
    d = {h: {"y": V[f"{h}_y"], "pid": V[f"{h}_pid"], "hour": V[f"{h}_hour"], **{f"raw_{m}": V[f"{h}_{m}"] for m in members}} for h in "AB"}
    c = {h: {"y": C[f"{h}_y"], "pid": C[f"{h}_pid"], "hour": C[f"{h}_hour"]} for h in "AB"}
    oof, conf, sd = {}, {}, {}
    for h in "AB":
        oof[h] = cross_fit(lambda: Weighted(members), d[h])
        fin = Weighted(members).fit(d[h], np.arange(len(d[h]["y"])))
        cal = np.stack([fin.cal[m].predict(C[f"{h}_{m}"]) for m in members], 1)
        conf[h] = cal @ fin.w; sd[h] = np.sqrt(((cal - conf[h][:, None]) ** 2) @ fin.w)
    res = {"operating_points": {}}
    for fa in FAS:
        thr = {h: thr_at(oof[h], d[h], fa) for h in "AB"}
        r = evaluate_fixed(c, conf, thr)
        res["operating_points"][f"{int(fa * 100)}"] = {"thresholds": thr, **strip(r), **early_late(c, conf, thr)}
        print(f"FA target {fa:.2f}: dev_confirm FA {r['fa_rate']:.3f} DET {r['det_fa15']:.3f} 6h {r['det6_fa15']:.3f} 12hW {r['det12w_fa15']:.3f} "
              f"util {r['utility_fa15']:.3f}", flush=True)
    thr = {h: thr_at(oof[h], d[h], 0.15) for h in "AB"}
    # uncertainty and data sufficiency vs outcomes (patient-hours of dev_confirm)
    rows = {"uncertainty": {}, "sufficiency": {}}
    for h in "AB":
        y = c[h]["y"].astype(bool); a_ = conf[h] >= thr[h]; t = thr[h]
        lvl = np.where((sd[h] >= t) | ((conf[h] - 2 * sd[h] < t) & (t <= conf[h] + 2 * sd[h]) & (sd[h] >= 0.25 * t)), "high", np.where(sd[h] >= 0.4 * t, "medium", "low"))
        short = c[h]["hour"] < MIN_HISTORY_H
        for k, m in (("low", lvl == "low"), ("medium", lvl == "medium"), ("high", lvl == "high")):
            r = rows["uncertainty"].setdefault(k, [0, 0, 0, 0]); r[0] += int(m.sum()); r[1] += int((a_ & m).sum()); r[2] += int((a_ & m & y).sum()); r[3] += int((m & y).sum())
        for k, m in (("first_6_hours", short), ("later_hours", ~short)):
            r = rows["sufficiency"].setdefault(k, [0, 0, 0, 0]); r[0] += int(m.sum()); r[1] += int((a_ & m).sum()); r[2] += int((a_ & m & y).sum()); r[3] += int((m & y).sum())
    for g, dd in rows.items():
        res[g] = {k: {"patient_hours": v[0], "alerted": v[1], "alert_precision": v[2] / max(v[1], 1), "sepsis_hour_rate": v[3] / max(v[0], 1),
                      "sensitivity_in_group": v[2] / max(v[3], 1)} for k, v in dd.items()}
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({k: res[k] for k in ("uncertainty", "sufficiency")}, indent=1, default=float))


if __name__ == "__main__":
    main()
