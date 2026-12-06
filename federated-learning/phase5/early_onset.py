"""Phase V Step 2: targeted early-onset experiments (development data only).

    python -m phase5.early_onset --cache <stage-2 cache> --ids <verify folder> --out <folder> [--seeds 0,1,2]

Baseline = the Phase-IV LightGBM (patient-balanced weights) trained on train_dev; every variant uses
the same features, hyper-parameters, patients and seed. New hypotheses (none repeats Phase III/IV):

  early_expert   a second patient-balanced LightGBM trained only on ICU hours 1-24; at prediction
                 time hours 1-24 are scored by it and later hours by the baseline. Routing uses the
                 elapsed ICU time only (known at prediction time), never onset information.
                 Hypothesis: early hours have different, sparser data; one global model is dominated
                 by later hours (Phase IV failure analysis: sensitivity 0-26% in hours 1-24).
  early_weight   one model, patient-balanced, with hours 1-24 weighted x2. Same hypothesis, cheaper.
  hard_pos       hard-positive mining on training patients only: 5-fold patient-grouped cross-fitting
                 inside train_dev finds sepsis patients the baseline misses at the FA-15 level; their
                 pre-onset hours get weight x3 in the final model. Hypothesis: the 'silent' and
                 near-miss patients are under-represented in the loss.
Each variant is scored alone and inside the Phase-IV ensemble (only the LightGBM member swapped),
with detection overall and for early onset (onset within 24 h, incl. positive at first hour)."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
from sklearn.model_selection import GroupKFold

from fedsepsis.shared import _lgbm
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_data import load_cache
from phase3.stage2_eval import patients_from_rows
from phase4.evalx import evaluate_plus, paired, strip
from phase4.objectives import row_info, variant

EARLY_H = 24


def pb_weights(d, info):
    keep, y, w = variant("patient_bal", d, info)
    return keep, y, w


def fit(d, info, seed, extra_w=None, rows=None):
    keep, y, w = pb_weights(d, info)
    if extra_w is not None:
        w = w * extra_w
    if rows is not None:
        keep = keep & rows
    return _lgbm(seed).fit(d["base"][keep], y[keep], sample_weight=w[keep]), int(keep.sum())


def two_hosp(models_n, X):
    ms, ns = zip(*models_n)
    return sum(m.predict_proba(X)[:, 1] * n for m, n in zip(ms, ns)) / sum(ns)


def hard_weights(d, info, seed, mult=3.0):
    """Cross-fitted baseline on the training patients themselves -> missed sepsis patients' pre-onset rows x mult."""
    oof = np.zeros(len(d["y"]))
    for tr, te in GroupKFold(5).split(d["y"], d["y"], d["pid"]):
        sub = {k: v[tr] for k, v in d.items()}
        m, _ = fit(sub, row_info(sub), seed)
        oof[te] = m.predict_proba(d["base"][te])[:, 1]
    ps = patients_from_rows(d["y"], d["pid"], d["hour"], oof)
    non = np.array([np.nanmax(q.score) for q in ps if not q.septic]); T = np.quantile(non, 0.85)
    missed = {q.pid for q in ps if q.septic and not (np.nan_to_num(q.score[:q.onset], nan=-1) >= T).any()}
    w = np.ones(len(d["y"]))
    m = np.isin(d["pid"], np.array(sorted(missed))) & info["sep"] & (info["rel"] < 0)
    w[m] = mult
    return w, len(missed)


def onset_flags(cohorts, scores, thr):
    """Early-onset (onset <= 24 h incl. positive at first hour) vs later onset detection."""
    e, l = [], []
    for h in cohorts:
        c = cohorts[h]
        for q in patients_from_rows(c["y"], c["pid"], c["hour"], scores[h]):
            if q.septic:
                hit = bool((np.nan_to_num(q.score[:q.onset], nan=-1) >= thr[h]).any())
                (e if q.onset <= EARLY_H else l).append(hit)
    return np.array(e), np.array(l)


def boot_diff(a, b, n=2000, seed=7):
    rng = np.random.default_rng(seed); i = np.arange(len(a))
    d = [b[j].mean() - a[j].mean() for j in (rng.choice(i, len(i)) for _ in range(n))]
    return {"mean": float(np.mean(d)), "ci95": [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cache", "--ids", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seeds", default="0,1,2"); ap.add_argument("--variants", default="early_expert,early_weight,hard_pos")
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
    cohorts = {h: {k: val[h][k] for k in ("y", "pid", "hour")} for h in "AB"}
    res_f = os.path.join(a.out, "early_onset.json")
    res = json.load(open(res_f)) if os.path.exists(res_f) else {}
    for seed in map(int, a.seeds.split(",")):
        sc = {}
        base = [fit(train[h], info[h], seed) for h in "AB"]
        sc["baseline"] = {h: two_hosp(base, val[h]["base"]) for h in "AB"}
        for v in a.variants.split(","):
            if v == "early_expert":
                ex = [fit(train[h], info[h], seed, rows=train[h]["hour"] < EARLY_H) for h in "AB"]
                sc[v] = {h: np.where(val[h]["hour"] < EARLY_H, two_hosp(ex, val[h]["base"]), sc["baseline"][h]) for h in "AB"}
            elif v == "early_weight":
                ms = [fit(train[h], info[h], seed, extra_w=np.where(train[h]["hour"] < EARLY_H, 2.0, 1.0)) for h in "AB"]
                sc[v] = {h: two_hosp(ms, val[h]["base"]) for h in "AB"}
            elif v == "hard_pos":
                hw = {h: hard_weights(train[h], info[h], seed) for h in "AB"}
                ms = [fit(train[h], info[h], seed, extra_w=hw[h][0]) for h in "AB"]
                sc[v] = {h: two_hosp(ms, val[h]["base"]) for h in "AB"}
                res.setdefault("hard_positive_patients", {})[str(seed)] = {h: hw[h][1] for h in "AB"}
            log(f"seed {seed} {v} trained")
        np.savez_compressed(os.path.join(a.out, f"val_lgbm_s{seed}.npz"), **{f"{k}_{h}": s[h] for k, s in sc.items() for h in "AB"})
        # alone and inside the Phase-IV ensemble (other members fixed)
        ev = {}
        for k, s in sc.items():
            alone = evaluate_plus(cohorts, s)
            d = {h: {kk: val[h][kk] for kk in ("y", "pid", "hour")} | {f"raw_{m}": mem[f"{h}_{m}"] for m in ("xgb5", "lstm", "trf")} | {"raw_lgbm": s[h]} for h in "AB"}
            oe = {h: cross_fit(lambda: Weighted(["xgb5", "lgbm", "lstm", "trf"]), d[h]) for h in "AB"}
            ens = evaluate_plus(cohorts, oe)
            thr = {h: ens["hospitals"][h]["threshold"] for h in "AB"}
            early, late = onset_flags(cohorts, oe, thr)
            ev[k] = {"alone": alone, "ensemble": ens, "early": early, "late": late}
        for k in sc:
            r = ev[k]
            row = {"alone": strip(r["alone"]), "ensemble": strip(r["ensemble"]),
                   "early_onset_det": float(r["early"].mean()), "late_onset_det": float(r["late"].mean()), "early_onset_n": int(len(r["early"]))}
            if k != "baseline":
                row["ensemble_vs_baseline"] = paired(ev["baseline"]["ensemble"], r["ensemble"])
                row["early_onset_vs_baseline"] = boot_diff(ev["baseline"]["early"].astype(float), r["early"].astype(float))
            res.setdefault(f"seed_{seed}", {})[k] = row
            e = row["ensemble"]
            log(f"seed {seed} {k:13s} ensemble DET {e['det_fa15']:.3f} 12hW {e['det12w_fa15']:.3f} FA {e['fa_rate']:.3f} util {e['utility_fa15']:.3f} | "
                f"early-onset {row['early_onset_det']:.3f} late {row['late_onset_det']:.3f}"
                + (f" | Δdet {row['ensemble_vs_baseline']['det_fa15']['mean']:+.3f} [{row['ensemble_vs_baseline']['det_fa15']['ci95'][0]:+.3f},{row['ensemble_vs_baseline']['det_fa15']['ci95'][1]:+.3f}]"
                   f" Δearly {row['early_onset_vs_baseline']['mean']:+.3f} [{row['early_onset_vs_baseline']['ci95'][0]:+.3f},{row['early_onset_vs_baseline']['ci95'][1]:+.3f}]"
                   f" Δutil {row['ensemble_vs_baseline']['utility_fa15']['mean']:+.3f}" if k != "baseline" else ""))
        json.dump(res, open(res_f, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
