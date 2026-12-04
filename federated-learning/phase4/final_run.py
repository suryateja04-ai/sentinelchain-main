"""Phase IV final evaluation driver (no choices are made here; every threshold is already fixed).

    python -m phase4.final_run --cache <stage-2 cache> --trees <step-5> --neural <step-6> \
        --final <stage-2 final> --confirm <confirm folder> --bundle <backup bundle> --data <PhysioNet> --out <folder>

Systems and cohorts
  phase3_locked      validation (cross-fitted), lockbox, test   thresholds from the locked run
  phase4_reference   validation (cross-fitted), dev_confirm      thresholds from phase4.confirm
  phase4_proposed    validation (cross-fitted), dev_confirm      thresholds from phase4.confirm
Outputs final_metrics.json, curves.json and latency.json (aggregates only)."""
from __future__ import annotations

import argparse
import json
import os
import time

import joblib
import numpy as np
import torch

from fedsepsis import models as M
from fedsepsis.data import load_hospital
from fedsepsis.features import history_features
from fedsepsis.fedstats import Preprocessor
from phase3 import variable  # noqa: F401
from phase3.stage2_data import FOLDERS, load_cache
from phase3.variable import VarWindowSet

from .common import baseline_scores, guard_confirm
from .final_eval import curves, full_metrics


def latency(bundle, data, n=60, seed=0):
    """Wall time to score one new patient-hour on one CPU thread: history features + 2 x (XGBoost x5
    + LightGBM) tree copies + 2 networks + calibration and weights."""
    torch.set_num_threads(1)
    cfg = json.load(open(os.path.join(bundle, "config.json")))
    trees = {k: joblib.load(os.path.join(bundle, f"trees_{k}.joblib")) for k in ("xgb_ensemble5", "lightgbm")}
    for t in trees.values():
        for ms in t["models"]:
            for m in ms:
                m.set_params(n_jobs=1)
    nets = {}
    for k, arch in cfg["member_models"].items():
        net = M.build(arch); net.load_state_dict(torch.load(os.path.join(bundle, f"{k}.pt"))); net.eval(); nets[k] = net
    prep = Preprocessor.from_dict(json.load(open(os.path.join(bundle, "preprocessor.json"))))
    ens = {h: joblib.load(os.path.join(bundle, f"ensemble_{h}.joblib")) for h in "AB"}
    pats = load_hospital(os.path.join(data, FOLDERS["A"]))[:400]
    rng = np.random.default_rng(seed); times = {"features": [], "trees": [], "networks": [], "combine": [], "total": []}
    for _ in range(n):
        p = pats[rng.integers(len(pats))]; t = int(rng.integers(0, len(p.y)))
        t0 = time.perf_counter()
        f, _ = history_features(p.x[:t + 1], p.iculos[:t + 1]); x = np.concatenate([f[-1:], [[t + 1]]], 1).astype(np.float32)
        t1 = time.perf_counter()
        raw = {}
        for k, tr in trees.items():
            raw[k] = sum(np.mean([m.predict_proba(x)[:, 1] for m in ms], 0) * w for ms, w in zip(tr["models"], tr["train_rows"])) / sum(tr["train_rows"])
        t2 = time.perf_counter()
        from fedsepsis.data import Patient
        w = VarWindowSet([Patient(p.pid, p.x[:t + 1], p.y[:t + 1], p.iculos[:t + 1])], 16); w.prepare(prep)
        xb = torch.from_numpy(w.batch(np.array([len(w) - 1])))
        with torch.no_grad():
            for k, net in nets.items():
                raw[k] = torch.sigmoid(net(xb)).numpy()
        t3 = time.perf_counter()
        e = ens["A"]
        risk = float(sum(e["calibrators"][m].predict(np.asarray(raw[m]).ravel())[0] * wt for m, wt in zip(e["members"], e["weights"])))
        t4 = time.perf_counter()
        for k, v in zip(times, (t1 - t0, t2 - t1, t3 - t2, t4 - t3, t4 - t0)):
            times[k].append(1000 * v)
        assert 0 <= risk <= 1
    return {k: {"median_ms": float(np.median(v)), "p95_ms": float(np.percentile(v, 95))} for k, v in times.items()} | \
           {"threads": 1, "samples": n, "bundle_mb": round(sum(os.path.getsize(os.path.join(bundle, f)) for f in os.listdir(bundle)) / 1e6, 1)}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cache", "--trees", "--neural", "--final", "--confirm", "--bundle", "--data", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    metrics, curv = {}, {}
    # ---------------- locked Phase-III model (thresholds from the locked run)
    sc = baseline_scores(a.cache, a.trees, a.neural, a.final)
    fr = json.load(open(os.path.join(a.final, "final_results.json")))["configs"]["final"]["hospitals"]
    thr = {h: fr[h]["thresholds_from_validation"]["fa_15"] for h in "AB"}
    metrics["phase3_locked"], curv["phase3_locked"] = {}, {}
    for s in ("val", "lock", "test"):
        co = {h: {k: sc[s][h][k] for k in ("y", "pid", "hour")} for h in "AB"}; p = {h: sc[s][h]["p"] for h in "AB"}
        metrics["phase3_locked"][s] = full_metrics(co, p, thr); curv["phase3_locked"][s] = curves(co, p, thr)
        log(f"phase3_locked {s}: DET {metrics['phase3_locked'][s]['pooled']['det_before_onset']:.3f}")
    # ---------------- Phase-IV reference vs proposed (thresholds from phase4.confirm)
    guard_confirm()
    cr = json.load(open(os.path.join(a.confirm, "confirm_results.json")))
    ids = json.load(open(os.path.join(os.path.dirname(a.confirm), "obj", "dev_ids.json")))
    conf = {}
    for h in "AB":
        c = load_cache(a.cache, h, "train_core"); m = np.isin(c["pid"], np.array(ids[h]["dev_confirm"]))
        conf[h] = {k: c[k][m] for k in ("y", "pid", "hour")}
    for name in ("reference", "proposed"):
        thr = cr["systems"][name]["thresholds"]
        p = {h: np.load(os.path.join(a.confirm, f"{name}_{h}_dev_confirm_scores.npy")).astype(float) for h in "AB"}
        metrics[f"phase4_{name}"] = {"dev_confirm": full_metrics(conf, p, thr)}
        curv[f"phase4_{name}"] = {"dev_confirm": curves(conf, p, thr)}
        log(f"phase4_{name} dev_confirm: DET {metrics[f'phase4_{name}']['dev_confirm']['pooled']['det_before_onset']:.3f}")
    json.dump(metrics, open(os.path.join(a.out, "final_metrics.json"), "w"), indent=1, default=float)
    json.dump(curv, open(os.path.join(a.out, "curves.json"), "w"), default=float)
    lat = latency(a.bundle, a.data)
    json.dump(lat, open(os.path.join(a.out, "latency.json"), "w"), indent=1)
    log(f"latency {lat['total']}")


if __name__ == "__main__":
    main()
