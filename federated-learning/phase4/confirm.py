"""Phase IV: one-shot confirmation on dev_confirm (the only unexposed PhysioNet cohort).

    PHASE3_CONFIRM=1 python -m phase4.confirm --data <PhysioNet> --cache <stage-2 cache> \
        --obj <objectives folder> --rule results/confirm_rule.json --out <folder>

Reference and proposed systems are both rebuilt on train_dev patients only (train_core minus
dev_confirm), so neither has seen a dev_confirm patient:
  * XGBoost x5 (seeds 0-4) and the hour-1 Event-LSTM and Transformer from the unchanged federation
    (FedProx, signed updates, orchestrator) – shared by both systems;
  * LightGBM seed 0: current labels (reference) or patient-balanced weights (proposed).
Per hospital: isotonic calibrators and log-loss weights fitted on all validation patients; the
FA-15 threshold read off cross-fitted validation scores. dev_confirm is then scored once at those
fixed thresholds and the pre-registered rule (results/confirm_rule.json) decides."""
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

from .common import guard_confirm, stage3_split
from .evalx import evaluate_fixed, paired, strip
from .objectives import row_info, variant


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--obj", "--rule", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    guard_confirm()
    os.makedirs(a.out, exist_ok=True)
    res_f = os.path.join(a.out, "confirm_results.json")
    if os.path.exists(res_f):
        raise SystemExit(f"{res_f} exists: dev_confirm has already been scored")
    rule = json.load(open(a.rule))
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    torch.set_num_threads(4)
    ids = json.load(open(os.path.join(a.obj, "dev_ids.json")))
    data = {}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core")
        for s in ("train_dev", "dev_confirm"):
            m = np.isin(c["pid"], np.array(ids[h][s]))
            data.setdefault(s, {})[h] = {k: c[k][m] for k in ("base", "y", "pid", "hour")}
        v = load_cache(a.cache, h, "val")
        data.setdefault("val", {})[h] = {k: v[k] for k in ("base", "y", "pid", "hour")}
    # ---------------------------------------------------------------- networks (federated, train_dev)
    splits = {h: stage3_split(load_hospital(os.path.join(a.data, f))) for h, f in FOLDERS.items()}
    units = [Stage2Unit(h, {"train_core": splits[h]["train_dev"], "val": splits[h]["val"]}) for h in "AB"]
    prep, _ = federated_preprocessor([u.train for u in units])
    for u in units:
        u.prepare(prep); u.opts = dict(BASE)
    conf_sets = {}
    for u in units:
        w = VarWindowSet(splits[u.id]["dev_confirm"], 16); w.prepare(prep); conf_sets[u.id] = w
        assert np.array_equal(np.array([p.pid for p in w.patients])[w.index[:, 0]], data["dev_confirm"][u.id]["pid"])
        assert np.array_equal(np.array([p.pid for p in u.val.patients])[u.val.index[:, 0]], data["val"][u.id]["pid"])
        assert np.array_equal(np.array([p.pid for p in u.train.patients])[u.train.index[:, 0]], data["train_dev"][u.id]["pid"])
    neg = sum(len(u.train) - u.train.labels.sum() for u in units); pos = sum(u.train.labels.sum() for u in units)
    raw = {s: {h: {} for h in "AB"} for s in ("val", "dev_confirm")}
    rounds = {}
    for key, name in (("lstm", "event_lstm_w16"), ("trf", "transformer_w16")):
        state, hist = federated_training(units, name, BASE["rounds"], BASE["epochs"], float(neg / pos), BASE["mu"], None, log)
        rounds[key] = {"best_round": hist["best_round"], "round_auroc": [r["weighted_val_auroc"] for r in hist["rounds"]],
                       "accepted": [r["accepted"] for r in hist["rounds"]]}
        torch.save(state, os.path.join(a.out, f"{key}_train_dev.pt"))
        for u in units:
            raw["val"][u.id][key] = u.predict_neural(name, state, u.val)
            raw["dev_confirm"][u.id][key] = u.predict_neural(name, state, conf_sets[u.id])
        log(f"{name} trained on train_dev · best round {hist['best_round']}")
    # ---------------------------------------------------------------- trees (train_dev)
    info = {h: row_info(data["train_dev"][h]) for h in "AB"}
    tree_specs = [("xgb5", None), ("lgbm_base", "base"), ("lgbm_pbal", "patient_bal")]
    for key, var in tree_specs:
        models, n = [], []
        for h in "AB":
            X = data["train_dev"][h]["base"]
            if key == "xgb5":
                models.append(tuple(_xgb(k).fit(X, data["train_dev"][h]["y"]) for k in range(5))); n.append(len(X))
            else:
                keep, y, w = variant(var, data["train_dev"][h], info[h])
                models.append((_lgbm(0).fit(X[keep], y[keep], sample_weight=w[keep]),)); n.append(int(keep.sum()))
        for s in ("val", "dev_confirm"):
            for h in "AB":
                X = data[s][h]["base"]
                raw[s][h][key] = sum(np.mean([m.predict_proba(X)[:, 1] for m in ms], 0) * w for ms, w in zip(models, n)) / sum(n)
        log(f"{key} trained on train_dev")
    check = {}
    for key, f in (("lgbm_base", "val_base_s0.npz"), ("lgbm_pbal", "val_patient_bal_s0.npz")):
        z = np.load(os.path.join(a.obj, f))
        check[key] = {h: float(np.abs(raw["val"][h][key] - z[h]).max()) for h in "AB"}
    log(f"LightGBM validation scores vs the development runs (max abs diff): {check}")
    # ---------------------------------------------------------------- ensembles, thresholds on validation, one-shot dev_confirm
    systems = {"reference": ["xgb5", "lgbm_base", "lstm", "trf"], "proposed": ["xgb5", "lgbm_pbal", "lstm", "trf"]}
    out = {"rule": rule, "network_rounds": rounds, "lightgbm_reproducibility": check, "systems": {}}
    ev = {}
    for name, members in systems.items():
        thr, conf_scores, val_scores, wts = {}, {}, {}, {}
        for h in "AB":
            d = {k: data["val"][h][k] for k in ("y", "pid", "hour")} | {f"raw_{m}": raw["val"][h][m] for m in members}
            oof = cross_fit(lambda: Weighted(members), d)
            thr[h] = at_fa_budget(RowTable(patients_from_rows(d["y"], d["pid"], d["hour"], oof)), oof)[0]
            fin = Weighted(members).fit(d, np.arange(len(d["y"])))
            wts[h] = dict(zip(members, map(float, fin.w)))
            val_scores[h] = oof
            conf_scores[h] = fin.predict({f"raw_{m}": raw["dev_confirm"][h][m] for m in members})
            np.save(os.path.join(a.out, f"{name}_{h}_dev_confirm_scores.npy"), conf_scores[h].astype(np.float32))
        cv = {h: {k: data["val"][h][k] for k in ("y", "pid", "hour")} for h in "AB"}
        cc = {h: {k: data["dev_confirm"][h][k] for k in ("y", "pid", "hour")} for h in "AB"}
        ev[name] = {"val": evaluate_fixed(cv, val_scores, thr), "dev_confirm": evaluate_fixed(cc, conf_scores, thr)}
        out["systems"][name] = {"members": members, "thresholds": thr, "weights": wts,
                                "validation_cross_fitted": strip(ev[name]["val"]), "dev_confirm": strip(ev[name]["dev_confirm"])}
        r = ev[name]["dev_confirm"]
        log(f"{name}: dev_confirm DET {r['det_fa15']:.3f} 6h {r['det6_fa15']:.3f} 12hW {r['det12w_fa15']:.3f} FA {r['fa_rate']:.3f} util {r['utility_fa15']:.3f}")
    pb = paired(ev["reference"]["dev_confirm"], ev["proposed"]["dev_confirm"])
    out["proposed_minus_reference_dev_confirm"] = pb
    passed = {"utility_ci_above_zero": pb["utility_fa15"]["ci95"][0] > 0,
              "det_noninferior": pb["det_fa15"]["ci95"][0] > -rule["det_noninferiority_margin"],
              "false_alert_increase_within_limit": pb["fa_rate"]["mean"] <= rule["max_false_alert_increase"]}
    out["decision"] = {"criteria": passed, "proposed_accepted": all(passed.values())}
    json.dump(out, open(res_f, "w"), indent=1, default=float)
    log(json.dumps({"delta": {k: v for k, v in pb.items()}, "decision": out["decision"]}, default=float))


if __name__ == "__main__":
    main()
