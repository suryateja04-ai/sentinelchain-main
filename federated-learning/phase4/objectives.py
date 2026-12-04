"""Phase IV Step 2: prediction objectives, tested on LightGBM (fast) with train_dev patients.

    python -m phase4.objectives --data <PhysioNet> --cache <stage-2 cache> --out <folder> \
        [--variants base,pre_onset,utility,patient_bal,time_w] [--seeds 0,1,2] [--cox]

Same 259 features, hyper-parameters and two-hospital averaging as the Phase-III LightGBM; only
the training labels, row weights and rows change:

  base         current labels (SepsisLabel), every row weight 1
  pre_onset    rows of sepsis patients at or after onset dropped (the model learns warning, not
               established sepsis)
  utility      cost-sensitive PhysioNet utility: each row's label is the better decision under the
               official utility and its weight is the utility gained by taking it, |U(alert) - U(no
               alert)|; this rewards alerts 6-12 h before onset and ignores rows after onset + 3 h
  patient_bal  every patient carries equal total weight within its class (long stays no longer
               dominate the negatives that drive patient-level false alerts)
  time_w       hours 6-1 before onset weighted 2, post-onset hours 0.5, others 1
  h3 … h24     Step 3: label = onset within the next h hours (rows after onset excluded);
               h<N>c also drops each non-sepsis record's last N hours (censored outcome)
  cox          (with --cox) XGBoost discrete time-to-event model, survival:cox on (time to onset |
               censoring at the end of the record) from every pre-onset row

Scores validation rows only; dev_confirm, lockbox and test are not loaded."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from fedsepsis.data import load_hospital
from fedsepsis.shared import _lgbm, _xgb
from phase3.stage2_data import FOLDERS, load_cache
from phase3.utility import B1, B2, B3, DT_EARLY, DT_LATE, DT_OPTIMAL, M1, M2, M3, U_FP

from .common import stage3_split
from .evalx import evaluate_plus, paired, strip


def dev_ids(data, out):
    f = os.path.join(out, "dev_ids.json")
    if not os.path.exists(f):
        ids = {}
        for h, fo in FOLDERS.items():
            sp = stage3_split(load_hospital(os.path.join(data, fo)))
            ids[h] = {"train_dev": [p.pid for p in sp["train_dev"]], "dev_confirm": [p.pid for p in sp["dev_confirm"]]}
        json.dump(ids, open(f, "w"))
    return json.load(open(f))


def row_info(d):
    """Per row: septic patient?, onset row, hour, rows in the record, utility-based label/weight."""
    pid, y, t = d["pid"], d["y"].astype(int), d["hour"]
    bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    sep = np.zeros(len(y), bool); onset = np.full(len(y), 10 ** 6); T = np.zeros(len(y), int); first = np.zeros(len(y), bool)
    for a, b in zip(bounds[:-1], bounds[1:]):
        T[a:b] = b - a
        if y[a:b].any():
            sep[a:b] = True; onset[a:b] = int(np.argmax(y[a:b])) + 6
            first[a:b] = y[a] == 1
    rel = t - onset                                                   # hours relative to t_sepsis
    early = rel <= DT_OPTIMAL
    u_tp = np.where(early, np.maximum(M1 * rel + B1, U_FP), M2 * rel + B2)
    u_fn = np.where(early, 0.0, M3 * rel + B3)
    gain = np.where(sep, np.where(rel <= DT_LATE, u_tp - u_fn, 0.0), U_FP)   # U(alert) - U(no alert)
    return {"sep": sep, "onset": onset, "t": t, "T": T, "rel": rel, "gain": gain, "bounds": bounds}


def variant(name, d, info):
    y = d["y"].astype(np.float32); n = len(y)
    keep, w = np.ones(n, bool), np.ones(n, np.float32)
    if name == "pre_onset":
        keep = ~(info["sep"] & (info["rel"] >= 0))
    elif name == "utility":
        g = info["gain"]; keep = g != 0
        y = (g > 0).astype(np.float32); w = np.abs(g).astype(np.float32)
    elif name == "patient_bal":
        b = info["bounds"]
        for a, c in zip(b[:-1], b[1:]):
            for cls in (0, 1):
                m = d["y"][a:c] == cls
                if m.any():
                    w[a:c][m] = 1.0 / m.sum()
        for cls in (0, 1):                                     # keep each class's total weight
            m = d["y"] == cls
            w[m] *= m.sum() / w[m].sum()
    elif name == "time_w":
        pre = info["sep"] & (info["rel"] >= -6) & (info["rel"] < 0)
        post = info["sep"] & (info["rel"] >= 0)
        w[pre] = 2.0; w[post] = 0.5
    elif name.startswith("h"):                                  # Step 3: onset within the next h hours
        hz = int(name[1:].rstrip("c")); censor = name.endswith("c")
        keep = ~(info["sep"] & (info["rel"] >= 0))                # already septic: not a prediction target
        y = (info["sep"] & (info["rel"] >= -hz) & (info["rel"] < 0)).astype(np.float32)
        if censor:                                                # non-sepsis: outcome after the record is unknown
            keep &= ~(~info["sep"] & (info["T"] - 1 - info["t"] < hz))
    elif name != "base":
        raise ValueError(name)
    return keep, y, w


def fit_score(kind, train, val, info, seed, name):
    models, nrows = [], []
    for h in "AB":
        X = train[h]["base"]
        if kind == "cox":
            m = info[h]["sep"] & (info[h]["rel"] < 0) | ~info[h]["sep"]
            tt = np.where(info[h]["sep"], -info[h]["rel"], info[h]["T"] - info[h]["t"]).astype(np.float32)
            lab = np.where(info[h]["sep"], tt, -tt)[m]                    # negative = censored
            import xgboost as xgb
            mdl = xgb.XGBRegressor(objective="survival:cox", n_estimators=500, learning_rate=0.03, max_depth=6,
                                   min_child_weight=20, subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0,
                                   tree_method="hist", random_state=seed, n_jobs=-1).fit(X[m], lab)
            models.append(mdl); nrows.append(int(m.sum()))
        else:
            keep, y, w = variant(name, train[h], info[h])
            models.append(_lgbm(seed).fit(X[keep], y[keep], sample_weight=w[keep])); nrows.append(int(keep.sum()))
    out = {}
    for h in "AB":
        X = val[h]["base"]
        preds = [m.predict(X, output_margin=True) if kind == "cox" else m.predict_proba(X)[:, 1] for m in models]
        if kind == "cox":
            from scipy.stats import rankdata                          # put the two hospitals' margins on one scale
            preds = [rankdata(p) / len(p) for p in preds]
        out[h] = sum(p * w for p, w in zip(preds, nrows)) / sum(nrows)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--variants", default="base,pre_onset,utility,patient_bal,time_w")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--cox", action="store_true")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    ids = dev_ids(a.data, a.out)
    train, val = {}, {}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core")
        m = np.isin(c["pid"], np.array(ids[h]["train_dev"]))
        train[h] = {k: c[k][m] for k in ("base", "y", "pid", "hour")}
        v = load_cache(a.cache, h, "val")
        val[h] = {k: v[k] for k in ("base", "y", "pid", "hour")}
    info = {h: row_info(train[h]) for h in "AB"}
    cohorts = {h: {k: val[h][k] for k in ("y", "pid", "hour")} for h in "AB"}
    res_f = os.path.join(a.out, "objectives.json")
    res = json.load(open(res_f)) if os.path.exists(res_f) else {}
    t0 = time.time()
    runs = [(v, int(s)) for s in a.seeds.split(",") for v in a.variants.split(",")] + ([("cox", 0)] if a.cox else [])
    base_eval = {}
    for name, seed in runs:
        key = f"{name}_s{seed}"
        f = os.path.join(a.out, f"val_{key}.npz")
        if os.path.exists(f):
            z = np.load(f); sc = {h: z[h] for h in "AB"}
        else:
            sc = fit_score("cox" if name == "cox" else "lgbm", train, val, info, seed, name)
            np.savez_compressed(f, **sc)
        r = evaluate_plus(cohorts, sc)
        if name == "base":
            base_eval[seed] = r
        ref = base_eval.get(seed, base_eval.get(0))
        res[key] = {**strip(r), "vs_base_same_seed": paired(ref, r) if (ref is not None and name != "base") else None}
        json.dump(res, open(res_f, "w"), indent=1, default=float)
        vb = res[key]["vs_base_same_seed"]
        print(f"[{time.time() - t0:5.0f}s] {key:16s} DET {r['det_fa15']:.3f} 6h {r['det6_fa15']:.3f} 12hW {r['det12w_fa15']:.3f} "
              f"FA {r['fa_rate']:.3f} util {r['utility_fa15']:.3f} AUPRC {r['auprc']:.4f} AUROC {r['auroc']:.4f}"
              + (f" | Δdet {vb['det_fa15']['mean']:+.3f} [{vb['det_fa15']['ci95'][0]:+.3f},{vb['det_fa15']['ci95'][1]:+.3f}]"
                 f" Δ12hW {vb['det12w_fa15']['mean']:+.3f} [{vb['det12w_fa15']['ci95'][0]:+.3f},{vb['det12w_fa15']['ci95'][1]:+.3f}]" if vb else ""), flush=True)


if __name__ == "__main__":
    main()
