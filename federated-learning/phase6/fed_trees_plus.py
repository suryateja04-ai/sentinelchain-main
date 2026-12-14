"""Phase VI accuracy step 2: federated-tree seed ensemble (F3) and signature features (W3).

    PHASE3_CONFIRM=1 python -m phase6.fed_trees_plus --data <PhysioNet> --cache <stage-2 cache> \
        --ids <phase5/verify> --rule phase6/results/accuracy_rule.json --out <folder>

F3  federated histogram trees (as fed_trees.py), seeds 0, 1, 2 averaged into one tree member each
    (XGBoost: 15 models, LightGBM: 3 models) - a seed ensemble removes most run-to-run variation.
W3  F3 trained on the 259 Phase-IV features plus signature features of the vital signs, the core idea
    of the PhysioNet 2019 winning entry (Morrill et al.): over the last 6 and 12 hours, for HR, O2Sat,
    Temp, SBP, MAP, DBP and Resp, the level-1 and level-2 signature terms of the path (time, value):
    increment, area above the window start and the time-value Levy area, plus the Levy area of every
    pair of vital signs (how two signals move together, e.g. heart rate rising while blood pressure
    falls). Built only from hours up to the current one (causal); a missing value adds no movement.
    The winner's measurement-pattern features (hours since measured, count, rate) are already among
    the Phase-IV features.

Stage 1 compares F3 and W3 with the Phase-IV system on validation (cross-fitted, paired patient
bootstrap). Stage 2 scores the chosen candidate once on dev_confirm with thresholds fixed on
validation, exactly as phase4.confirm did. The rule (accuracy_rule.json) was registered before."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from fedsepsis.data import load_hospital
from fedsepsis.shared import _lgbm, _xgb
from phase3.common import RowTable
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_data import FOLDERS, load_cache
from phase3.stage2_eval import at_fa_budget, patients_from_rows
from phase4.common import guard_confirm
from phase4.evalx import evaluate_fixed, evaluate_plus, paired, strip
from phase4.objectives import row_info, variant

from .fed_trees import apply_bins, federated_bin_edges
from .signature import rows_for, signature_names

MEMBERS = ["xgb5", "lgbm", "lstm", "trf"]
SEEDS = (0, 1, 2)


# ------------------------------------------------------------------ models
def fed_members(X, y, w, keep, seed):
    return [_xgb(100 * seed + k).fit(X, y) for k in range(5)], _lgbm(seed).fit(X[keep], y[keep], sample_weight=w[keep])


def score(models, X):
    return np.mean([m.predict_proba(X)[:, 1] for m in models], 0)


def ensemble_eval(val, conf, raw_val, raw_conf):
    """Phase-IV procedure: cross-fitted validation scores -> FA-15 threshold; final fit on validation -> dev_confirm."""
    thr, vs, cs = {}, {}, {}
    for h in "AB":
        d = {k: val[h][k] for k in ("y", "pid", "hour")} | {f"raw_{m}": raw_val[h][m] for m in MEMBERS}
        oof = cross_fit(lambda: Weighted(MEMBERS), d)
        thr[h] = at_fa_budget(RowTable(patients_from_rows(d["y"], d["pid"], d["hour"], oof)), oof)[0]
        vs[h] = oof
        if conf is not None:
            cs[h] = Weighted(MEMBERS).fit(d, np.arange(len(d["y"]))).predict({f"raw_{m}": raw_conf[h][m] for m in MEMBERS})
    return thr, vs, cs


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--ids", "--rule", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--keep-models", help="with --train: also save the trained trees and bin edges into this folder (for the deployable bundle)")
    ap.add_argument("--train", help="train one run ARM:SEED (e.g. W3:1) and save its scores; without it, evaluate the saved runs")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res_f = os.path.join(a.out, "fed_trees_plus.json")
    if not a.train and os.path.exists(res_f) and json.load(open(res_f)).get("stage_2"):
        raise SystemExit("dev_confirm already scored for this rule")
    rule = json.load(open(a.rule))
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    ids = {h: json.load(open(os.path.join(a.ids, f"{h}_dev_ids.json"))) for h in "AB"}
    mv = dict(np.load(os.path.join(a.ids, "phase4_members_val.npz")))
    mc = dict(np.load(os.path.join(a.ids, "phase4_members_dev_confirm.npz")))
    data = {"train": {}, "val": {}, "conf": {}}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core")
        for s, key in (("train", "train_dev"), ("conf", "dev_confirm")):
            m = np.isin(c["pid"], np.array(ids[h][key]))
            data[s][h] = {k: c[k][m] for k in ("base", "y", "pid", "hour")}
        v = load_cache(a.cache, h, "val"); data["val"][h] = {k: v[k] for k in ("base", "y", "pid", "hour")}
        assert np.array_equal(data["val"][h]["pid"], mv[f"{h}_pid"]) and np.array_equal(data["conf"][h]["pid"], mc[f"{h}_pid"])
        assert np.array_equal(data["conf"][h]["hour"], mc[f"{h}_hour"])
        del c
    sig_f = os.path.join(a.out, "signature_rows.npz")
    if os.path.exists(sig_f):
        z = np.load(sig_f)
        for s in data:
            for h in "AB":
                data[s][h]["sig"] = z[f"{s}_{h}"]
        log("cache and saved signature features loaded")
    else:
        log("cache loaded; computing signature features from the PhysioNet records")
        for h in "AB":
            pats = {p.pid: p for p in load_hospital(os.path.join(a.data, FOLDERS[h]))}
            for s in data:
                data[s][h]["sig"] = rows_for(pats, data[s][h]["pid"], data[s][h]["hour"])
            del pats
        np.savez(sig_f, **{f"{s}_{h}": data[s][h]["sig"] for s in data for h in "AB"})
    nsig = len(signature_names())
    log(f"{nsig} signature features per patient-hour")
    info = {h: row_info(data["train"][h]) for h in "AB"}
    pb = {h: variant("patient_bal", data["train"][h], info[h]) for h in "AB"}
    yj = np.concatenate([data["train"][h]["y"] for h in "AB"])
    wj = np.concatenate([pb[h][2] for h in "AB"]); kj = np.concatenate([pb[h][0] for h in "AB"])
    raw = {arm: {s: {h: {} for h in "AB"} for s in ("val", "conf")} for arm in ("R", "F3", "W3")}
    for h in "AB":
        for s, z in (("val", mv), ("conf", mc)):
            raw["R"][s][h] = {"xgb5": z[f"{h}_xgb5"], "lgbm": z[f"{h}_lgbm_pbal"], "lstm": z[f"{h}_lstm"], "trf": z[f"{h}_trf"]}
            for arm in ("F3", "W3"):
                raw[arm][s][h] = {"lstm": z[f"{h}_lstm"], "trf": z[f"{h}_trf"], "xgb5": 0.0, "lgbm": 0.0}
    run_f = lambda arm, seed: os.path.join(a.out, f"scores_{arm}_s{seed}.npz")
    if a.train:
        arm, seed = a.train.split(":"); seed = int(seed); assert arm in ("F3", "W3") and seed in SEEDS
        use_sig = arm == "W3"
        feat = lambda s, h: np.concatenate([data[s][h]["base"], data[s][h]["sig"]], 1) if use_sig else data[s][h]["base"]
        edges, comm = federated_bin_edges([feat("train", h) for h in "AB"])
        Xj = np.concatenate([apply_bins(feat("train", h), edges) for h in "AB"])
        xs, lg = fed_members(Xj, yj, wj, kj, seed)
        sc = {f"{s}_{h}_{m}": score(ms, apply_bins(feat(s, h), edges)) for s in ("val", "conf") for h in "AB"
              for m, ms in (("xgb5", xs), ("lgbm", [lg]))}
        if a.keep_models:
            import joblib
            os.makedirs(a.keep_models, exist_ok=True)
            joblib.dump({"edges": edges, "xgb": xs, "lgbm": lg, "signature": use_sig}, os.path.join(a.keep_models, f"trees_{arm}_s{seed}.joblib"))
            old = np.load(run_f(arm, seed)) if os.path.exists(run_f(arm, seed)) else None
            if old is not None:
                log(f"retrained scores vs saved run: max abs diff {max(float(np.abs(old[k] - v).max()) for k, v in sc.items()):.2e}")
            log(f"{arm} seed {seed} models kept"); return
        np.savez(run_f(arm, seed), comm=json.dumps(comm), n_features=Xj.shape[1], **sc)
        log(f"{arm} seed {seed} trained ({Xj.shape[1]} features) and saved"); return
    comm = {}
    for arm in ("F3", "W3"):
        missing = [sd for sd in SEEDS if not os.path.exists(run_f(arm, sd))]
        if missing:
            raise SystemExit(f"train first: {[f'{arm}:{sd}' for sd in missing]}")
        for seed in SEEDS:
            z = np.load(run_f(arm, seed)); comm[arm] = json.loads(str(z["comm"]))
            for s in ("val", "conf"):
                for h in "AB":
                    for m in ("xgb5", "lgbm"):
                        raw[arm][s][h][m] = raw[arm][s][h][m] + z[f"{s}_{h}_{m}"] / len(SEEDS)
    log("all six runs loaded (F3 and W3, seeds 0-2)")
    # ---------------------------------------------------------------- stage 1: validation
    cohorts = {s: {h: {k: data[s][h][k] for k in ("y", "pid", "hour")} for h in "AB"} for s in ("val", "conf")}
    st1, ev_val = {}, {}
    for arm in ("R", "F3", "W3"):
        oe = {h: cross_fit(lambda: Weighted(MEMBERS), cohorts["val"][h] | {f"raw_{m}": raw[arm]["val"][h][m] for m in MEMBERS}) for h in "AB"}
        ev_val[arm] = evaluate_plus(cohorts["val"], oe)
        e = ev_val[arm]; log(f"validation {arm}: DET {e['det_fa15']:.3f} FA {e['fa_rate']:.3f} util {e['utility_fa15']:.3f}")
    for arm in ("F3", "W3"):
        d = paired(ev_val["R"], ev_val[arm])
        ok = d["det_fa15"]["ci95"][0] > 0 and d["utility_fa15"]["mean"] >= 0
        st1[arm] = {"change_vs_phase4": d, "passes": bool(ok), "validation": strip(ev_val[arm])}
        log(f"{arm} vs Phase IV: Δdet {d['det_fa15']['mean']:+.3f} [{d['det_fa15']['ci95'][0]:+.3f},{d['det_fa15']['ci95'][1]:+.3f}] "
            f"Δutil {d['utility_fa15']['mean']:+.3f} -> {'pass' if ok else 'fail'}")
    passing = [x for x in ("F3", "W3") if st1[x]["passes"]]
    chosen = None
    if passing:
        chosen = "W3" if ("W3" in passing and ("F3" not in passing or st1["W3"]["change_vs_phase4"]["det_fa15"]["mean"] > st1["F3"]["change_vs_phase4"]["det_fa15"]["mean"])) else "F3"
    out = {"rule": rule, "signature_features": signature_names(), "communication": comm, "validation_reference": strip(ev_val["R"]),
           "stage_1": st1, "chosen": chosen}
    json.dump(out, open(res_f, "w"), indent=1, default=float)
    log(f"stage 1 choice: {chosen}")
    if chosen is None:
        out["decision"] = {"adopted": False, "reason": "no candidate passed stage 1; dev_confirm not scored"}
        json.dump(out, open(res_f, "w"), indent=1, default=float); log("Phase IV kept"); return
    # ---------------------------------------------------------------- stage 2: dev_confirm, once
    guard_confirm()
    evc = {}
    for arm in ("R", chosen):
        thr, _, cs = ensemble_eval(data["val"], True, raw[arm]["val"], raw[arm]["conf"])
        evc[arm] = evaluate_fixed(cohorts["conf"], cs, thr)
        e = evc[arm]; log(f"dev_confirm {arm}: DET {e['det_fa15']:.3f} FA {e['fa_rate']:.3f} util {e['utility_fa15']:.3f}")
    d = paired(evc["R"], evc[chosen])
    ok = (d["det_fa15"]["mean"] > 0 and d["det_fa15"]["ci95"][0] > -0.03 and d["utility_fa15"]["mean"] > 0 and d["fa_rate"]["mean"] <= 0.02)
    out["stage_2"] = {"reference": strip(evc["R"]), "candidate": strip(evc[chosen]), "change": d}
    out["decision"] = {"adopted": bool(ok), "candidate": chosen}
    json.dump(out, open(res_f, "w"), indent=1, default=float)
    log(f"dev_confirm change: Δdet {d['det_fa15']['mean']:+.3f} [{d['det_fa15']['ci95'][0]:+.3f},{d['det_fa15']['ci95'][1]:+.3f}] "
        f"Δutil {d['utility_fa15']['mean']:+.3f} ΔFA {d['fa_rate']['mean']:+.3f} -> {'ADOPTED' if ok else 'not adopted'}")


if __name__ == "__main__":
    main()
