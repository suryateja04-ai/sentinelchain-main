"""Phase VI: unseen-hospital test (leave one hospital out) and local adaptation at a new hospital.

    python -m phase6.unseen_hospital --data <PhysioNet> --cache <stage-2 cache> --ids <phase5/verify> \
        --sig <fed_trees_plus signature_rows.npz> --out <folder> --train A:trees|A:nets|B:trees|B:nets
    python -m phase6.unseen_hospital ... --out <folder>            (evaluate the four saved runs)

Question: how does the system do at a hospital whose patients it never saw, and how much local data
does that hospital need before the model works as well as at a hospital in the federation? This is
what will happen when the partner hospital's own data arrives.

Train on one hospital S (train_dev patients only) exactly as the adopted Phase VI system is built:
XGBoost x5 + LightGBM (patient-balanced) on the Phase-IV features + 84 signature features with S's
own bin edges, and the hour-1 Event-LSTM and Transformer (BASE options, 5 rounds). Score them on the
other hospital T, which plays the new hospital:

  reference      the adopted federated design (both hospitals trained, seed 0, same networks as the
                 bundle), calibration, weights and FA-15 threshold set at T's own validation patients
                 (cross-fitted) - what a hospital inside the federation gets
  unseen         models, calibration, weights and threshold all from S; nothing from T
  + threshold    unseen models and ensemble, FA-15 threshold re-set on k labelled T patients
  + ensemble     calibration, weights and threshold re-fitted on k labelled T patients
  + trees        the XGBoost members continue boosting 50 rounds on half of the k patients; the other
                 half re-fits calibration, weights and threshold

k labelled local patients are drawn from T's train_dev (never used for scoring); every variant is
scored on T's validation patients (2,000-sample paired patient bootstrap against the reference).
Small k are drawn 5 times and averaged. Lockbox, test and dev_confirm are not used."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from fedsepsis.data import load_hospital
from fedsepsis.fedstats import federated_preprocessor
from fedsepsis.server import federated_training
from fedsepsis.shared import _lgbm, _xgb
from phase3.common import RowTable
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_data import FOLDERS, load_cache
from phase3.stage2_eval import at_fa_budget, patients_from_rows
from phase3.stage2_neural import BASE, Stage2Unit
from phase3.variable import VarWindowSet
from phase4.common import stage3_split
from phase4.evalx import evaluate_fixed, paired, strip
from phase4.objectives import row_info, variant

from .fed_trees import apply_bins, federated_bin_edges

MEMBERS = ["xgb5", "lgbm", "lstm", "trf"]
OTHER = {"A": "B", "B": "A"}
KS = (250, 500, 1000, 2000)
DRAWS = 5
FT_ROUNDS = 50


def load(a):
    ids = {h: json.load(open(os.path.join(a.ids, f"{h}_dev_ids.json"))) for h in "AB"}
    sig = np.load(a.sig)
    data = {"train": {}, "val": {}}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core")
        m = np.isin(c["pid"], np.array(ids[h]["train_dev"]))
        data["train"][h] = {k: c[k][m] for k in ("base", "y", "pid", "hour")}
        v = load_cache(a.cache, h, "val"); data["val"][h] = {k: v[k] for k in ("base", "y", "pid", "hour")}
        for s in data:
            data[s][h]["sig"] = sig[f"{s}_{h}"]
            assert len(data[s][h]["sig"]) == len(data[s][h]["y"])
        del c
    return data


def feat(d):
    return np.concatenate([d["base"], d["sig"]], 1)


def train_trees(a, data, S, log):
    T = OTHER[S]
    edges, _ = federated_bin_edges([feat(data["train"][S])])
    X = apply_bins(feat(data["train"][S]), edges); y = data["train"][S]["y"]
    keep, _, w = variant("patient_bal", data["train"][S], row_info(data["train"][S]))
    xs = [_xgb(k).fit(X, y) for k in range(5)]
    lg = _lgbm(0).fit(X[keep], y[keep], sample_weight=w[keep])
    out = {}
    for tag, d in (("src_val", data["val"][S]), ("tgt_val", data["val"][T]), ("tgt_train", data["train"][T])):
        Xb = apply_bins(feat(d), edges)
        out[f"{tag}_xgb5"] = np.mean([m.predict_proba(Xb)[:, 1] for m in xs], 0)
        out[f"{tag}_lgbm"] = lg.predict_proba(Xb)[:, 1]
    import joblib
    joblib.dump({"edges": edges, "xgb": xs}, os.path.join(a.out, f"trees_{S}.joblib"))
    np.savez(os.path.join(a.out, f"trees_{S}.npz"), **out)
    log(f"trees trained on hospital {S} ({X.shape[1]} features) and scored")


def train_nets(a, data, S, log):
    T = OTHER[S]
    torch.set_num_threads(4)
    sp = {h: stage3_split(load_hospital(os.path.join(a.data, FOLDERS[h]))) for h in "AB"}
    u = Stage2Unit(S, {"train_core": sp[S]["train_dev"], "val": sp[S]["val"]})
    prep, _ = federated_preprocessor([u.train])                       # source hospital only
    u.prepare(prep); u.opts = dict(BASE)
    sets = {"src_val": u.val}
    for tag, key in (("tgt_val", "val"), ("tgt_train", "train_dev")):
        w = VarWindowSet(sp[T][key], 16); w.prepare(prep); sets[tag] = w
    want = {"src_val": data["val"][S]["pid"], "tgt_val": data["val"][T]["pid"], "tgt_train": data["train"][T]["pid"]}
    for tag, w in sets.items():
        assert np.array_equal(np.array([p.pid for p in w.patients])[w.index[:, 0]], want[tag]), tag
    pos = u.train.labels.sum(); neg = len(u.train) - pos
    out = {}
    for key, name in (("lstm", "event_lstm_w16"), ("trf", "transformer_w16")):
        state, hist = federated_training([u], name, BASE["rounds"], BASE["epochs"], float(neg / pos), BASE["mu"], None, log)
        torch.save(state, os.path.join(a.out, f"{key}_{S}.pt"))
        for tag, w in sets.items():
            out[f"{tag}_{key}"] = u.predict_neural(name, state, w)
        log(f"{name} trained on hospital {S} only, best round {hist['best_round']}")
    np.savez(os.path.join(a.out, f"nets_{S}.npz"), **out)


# ------------------------------------------------------------------ evaluation helpers
def threshold(d, scores):
    return at_fa_budget(RowTable(patients_from_rows(d["y"], d["pid"], d["hour"], scores)), scores)[0]


def ens_data(d, raw):
    return {k: d[k] for k in ("y", "pid", "hour")} | {f"raw_{m}": raw[m] for m in MEMBERS}


def fit_ensemble(d, raw):
    """Weights + calibration on all rows of d; FA-15 threshold from cross-fitted scores (Phase-IV procedure)."""
    dd = ens_data(d, raw)
    oof = cross_fit(lambda: Weighted(MEMBERS), dd)
    return Weighted(MEMBERS).fit(dd, np.arange(len(dd["y"]))), threshold(d, oof)


def rows_of(d, pids):
    m = np.isin(d["pid"], pids)
    return m, {k: v[m] for k, v in d.items()}


def draw_average(results):
    """Per-patient flags (and utility terms) averaged over the random draws of k local patients, so the
    paired bootstrap describes the same draw-averaged system as the reported means."""
    if len(results) == 1:
        return results[0]
    fl = [r["_flags"] for r in results]
    avg = {k: (fl[0][k] if k == "sep" else np.mean([f[k] for f in fl], 0)) for k in fl[0]}
    return {"_flags": avg}


def finetune_xgb(models, edges, d_loc):
    """Continue boosting each XGBoost member FT_ROUNDS rounds on the local labelled rows."""
    X = apply_bins(feat(d_loc), edges); out = []
    for m in models:
        p = m.get_params(); p["n_estimators"] = FT_ROUNDS
        out.append(type(m)(**p).fit(X, d_loc["y"], xgb_model=m.get_booster()))
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--ids", "--sig", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--train")
    ap.add_argument("--fedplus", help="folder with scores_W3_s0.npz (reference federated trees)")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    data = load(a)
    log("cache and signature features loaded")
    if a.train:
        S, part = a.train.split(":")
        (train_trees if part == "trees" else train_nets)(a, data, S, log)
        return
    import joblib
    mv = dict(np.load(os.path.join(a.ids, "phase4_members_val.npz")))
    w3 = np.load(os.path.join(a.fedplus, "scores_W3_s0.npz"))
    res = {"design": __doc__.split("\n\n")[2], "k_local_patients": list(KS), "draws": DRAWS, "finetune_rounds": FT_ROUNDS, "targets": {}}
    for S in "AB":
        T = OTHER[S]
        tz, nz = np.load(os.path.join(a.out, f"trees_{S}.npz")), np.load(os.path.join(a.out, f"nets_{S}.npz"))
        raw = {tag: {m: (tz if m in ("xgb5", "lgbm") else nz)[f"{tag}_{m}"] for m in MEMBERS} for tag in ("src_val", "tgt_val", "tgt_train")}
        tv, tt, sv = data["val"][T], data["train"][T], data["val"][S]
        coh = {T: {k: tv[k] for k in ("y", "pid", "hour")}}
        ev = {}
        # reference: federated system, calibrated at T itself (cross-fitted, as reported for the adopted model)
        ref_raw = {"xgb5": w3[f"val_{T}_xgb5"], "lgbm": w3[f"val_{T}_lgbm"], "lstm": mv[f"{T}_lstm"], "trf": mv[f"{T}_trf"]}
        dref = ens_data(tv, ref_raw); oof = cross_fit(lambda: Weighted(MEMBERS), dref)
        ev["reference"] = evaluate_fixed(coh, {T: oof}, {T: threshold(tv, oof)})
        # unseen: everything from S
        ens_s, thr_s = fit_ensemble(sv, raw["src_val"])
        p_unseen = ens_s.predict(ens_data(tv, raw["tgt_val"]))
        ev["unseen"] = evaluate_fixed(coh, {T: p_unseen}, {T: thr_s})
        log(f"{S}->{T} reference DET {ev['reference']['det_fa15']:.3f} FA {ev['reference']['fa_rate']:.3f} | unseen DET {ev['unseen']['det_fa15']:.3f} FA {ev['unseen']['fa_rate']:.3f}")
        # local adaptation with k labelled T patients
        trees = joblib.load(os.path.join(a.out, f"trees_{S}.joblib"))
        pids = np.unique(tt["pid"]); sep = {p for p in np.unique(tt["pid"][tt["y"] > 0])}
        adapt = {}
        p_src_on_loc = ens_s.predict(ens_data(tt, raw["tgt_train"]))
        for k in list(KS) + ["all"]:
            nd = 1 if k == "all" else DRAWS
            acc = {v: [] for v in ("threshold", "ensemble", "trees")}
            for r in range(nd):
                pick = pids if k == "all" else np.random.default_rng(100 + r).choice(pids, k, replace=False)
                m, loc = rows_of(tt, pick)
                if not (loc["y"] > 0).any():
                    continue
                # + threshold
                acc["threshold"].append(evaluate_fixed(coh, {T: p_unseen}, {T: threshold(loc, p_src_on_loc[m])}))
                # + ensemble
                lraw = {mm: raw["tgt_train"][mm][m] for mm in MEMBERS}
                ens_l, thr_l = fit_ensemble(loc, lraw)
                acc["ensemble"].append(evaluate_fixed(coh, {T: ens_l.predict(ens_data(tv, raw["tgt_val"]))}, {T: thr_l}))
                # + trees: half of the k patients continue boosting the XGBoost members, the other half
                # fits calibration, weights and threshold (scores on patients a model was trained on would
                # be over-confident and give a wrong threshold)
                if (k == "all" or k >= 1000) and r == 0:
                    half = np.random.default_rng(7).permutation(pick); fit_p, cal_p = half[: len(half) // 2], half[len(half) // 2:]
                    _, loc_fit = rows_of(tt, fit_p); mc, loc_cal = rows_of(tt, cal_p)
                    ft = finetune_xgb(trees["xgb"], trees["edges"], loc_fit)
                    xg = lambda d: np.mean([f.predict_proba(apply_bins(feat(d), trees["edges"]))[:, 1] for f in ft], 0)
                    craw = dict({mm: raw["tgt_train"][mm][mc] for mm in MEMBERS}, xgb5=xg(loc_cal))
                    ens_f, thr_f = fit_ensemble(loc_cal, craw)
                    acc["trees"].append(evaluate_fixed(coh, {T: ens_f.predict(ens_data(tv, dict(raw["tgt_val"], xgb5=xg(tv))))}, {T: thr_f}))
            row = {"k": k}
            for v, lst in acc.items():
                if not lst:
                    continue
                keys = ("det_fa15", "det6_fa15", "fa_rate", "utility_fa15", "auroc", "auprc", "det12w_fa15")
                row[v] = {kk: float(np.mean([e[kk] for e in lst])) for kk in keys}
                row[v]["change_vs_reference"] = paired(ev["reference"], draw_average(lst))
                row[v]["draws"] = len(lst)
            adapt[str(k)] = row
            msg = " | ".join(f"{v} DET {row[v]['det_fa15']:.3f} FA {row[v]['fa_rate']:.3f} U {row[v]['utility_fa15']:.3f}" for v in acc if v in row)
            log(f"{S}->{T} k={k}: {msg}")
        res["targets"][T] = {"trained_on": S, "target_validation_patients": {"sepsis": ev["reference"]["sepsis_patients"], "non_sepsis": ev["reference"]["non_sepsis_patients"]},
                             "local_pool_patients": int(len(pids)), "local_pool_sepsis": int(len(sep)),
                             "reference": strip(ev["reference"]), "unseen": strip(ev["unseen"]),
                             "unseen_change_vs_reference": paired(ev["reference"], ev["unseen"]), "adaptation": adapt}
        json.dump(res, open(os.path.join(a.out, "unseen_hospital.json"), "w"), indent=1, default=float)
    log("written unseen_hospital.json")


if __name__ == "__main__":
    main()
