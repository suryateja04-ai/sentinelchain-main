"""Phase-III Step 9: one locked evaluation on the lockbox (independent) and the Phase-II test set.

    PHASE3_FINAL=1 python -m phase3.stage2_final --data <PhysioNet> --cache <stage-2 cache> \
        --neural <step-4/6 folder> --spec <final_spec.json> --out <folder>

final_spec.json (written before this script is run, from validation results only):
    {"baseline": {"features": [], "lstm": "lstm_base", "trf": "trf_base"},
     "final":    {"features": [...], "lstm": "<run>", "trf": "<run>"}}

For each configuration:
  1. XGBoost x5 and LightGBM are trained on train_core patients (the same federation rule as
     Step 5), the two networks are the saved validation-selected checkpoints.
  2. Ensemble weights and isotonic calibrators are cross-fitted on validation patients; the
     per-hospital thresholds of every alert mode are read off those out-of-fold scores.
  3. The ensemble is refitted on all validation patients and applied once to the lockbox and test.
No choice in this script looks at lockbox or test labels. It refuses to overwrite a finished run."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import time

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

from fedsepsis.data import load_hospital
from fedsepsis.fedstats import federated_preprocessor

from . import variable  # noqa: F401
from .alerts import mode_thresholds
from .common import RowTable, window_metrics
from .early_eval import boot, cross_fit, per_patient_counts
from .ensemble import Weighted
from .stage2_data import FOLDERS, load_cache, stage2_split
from .stage2_eval import at_fa_budget, patients_from_rows
from .stage2_neural import Stage2Unit
from .stage2_trees import columns, matrix
from .variable import VarWindowSet

FIRST_16H_ROW = 15          # rows the Phase-II 16-hour system scores: hour index >= 15 (ICU hour >= 16)
MODES = ("fa_15", "balanced", "high_sensitivity", "sens_70", "low_false_alert")


def train_trees(meta, groups, train, splits, seed=0):
    from fedsepsis.shared import _lgbm, _xgb
    nb = len(meta["base_names"]); cols = columns(meta, groups)
    out = {s: {h: {} for h in "AB"} for s in splits}
    for kind in ("lightgbm", "xgb_ensemble5"):
        models, n = [], []
        for h in "AB":
            X = matrix(train[h], cols, nb); y = train[h]["y"]
            models.append((_lgbm(seed).fit(X, y),) if kind == "lightgbm" else tuple(_xgb(seed + k).fit(X, y) for k in range(5)))
            n.append(len(y))
        for s, data in splits.items():
            for h in "AB":
                X = matrix(data[h], cols, nb)
                out[s][h][kind] = sum(np.mean([m.predict_proba(X)[:, 1] for m in ms], 0) * w for ms, w in zip(models, n)) / sum(n)
    return out


def score_neural(units, extra_sets, run, folder, meta_runs):
    name = meta_runs[run]["options"]["model"]
    state = torch.load(os.path.join(folder, f"{run}.pt"))
    out = {}
    for s, sets in extra_sets.items():
        out[s] = {u.id: u.predict_neural(name, state, sets[u.id]) for u in units}
    return out


def hourly(y, p, hour, thr):
    res = {}
    for name, m in (("all_hours", np.ones(len(y), bool)), ("hours_16_plus", hour >= FIRST_16H_ROW)):
        yy, pp = y[m].astype(bool), p[m]
        w = window_metrics(yy, pp >= thr)
        res[name] = {"windows": int(m.sum()), "sepsis_windows": int(yy.sum()),
                     "sensitivity": w["sensitivity"], "specificity": w["specificity"], "precision_at_threshold": w["precision"],
                     "auroc": roc_auc_score(yy, pp), "auprc_threshold_free": average_precision_score(yy, pp)}
    return res


def patient_summary(rows):
    sep = [r for r in rows if r["septic"]]; non = [r for r in rows if not r["septic"]]
    obs = sum(r["obs"] for r in rows); best = sum(r["best"] for r in rows); none = sum(r["none"] for r in rows)
    return {"patients": len(rows), "sepsis_patients": len(sep), "non_sepsis_patients": len(non),
            "flagged_before_onset": float(np.mean([r["flag"] for r in sep])),
            "flagged_6h_before_onset": float(np.mean([r["flag6"] for r in sep])),
            "false_alert_rate_non_sepsis": float(np.mean([r["fa"] for r in non])),
            "utility": (obs - none) / (best - none)}


def paired(rows_a, rows_b, n=2000, seed=5):
    """Same patients, two systems: 95% interval of (b - a) by patient bootstrap per hospital."""
    rng = np.random.default_rng(seed)
    keys = {"flagged_before_onset": ("flag", True), "flagged_6h_before_onset": ("flag6", True), "false_alert_rate_non_sepsis": ("fa", False)}
    draws = {k: [] for k in keys}
    arrs = []
    for ra, rb in zip(rows_a, rows_b):
        sep = np.array([r["septic"] for r in ra])
        arrs.append({k: (np.array([r.get(f, 0) for r in ra], float), np.array([r.get(f, 0) for r in rb], float)) for k, (f, _) in keys.items()} | {"sep": sep})
    for _ in range(n):
        acc = {k: [0.0, 0.0, 0.0] for k in keys}
        for a in arrs:
            idx = rng.integers(0, len(a["sep"]), len(a["sep"]))
            s = a["sep"][idx]
            for k, (_, on_sep) in keys.items():
                m = s if on_sep else ~s
                acc[k][0] += a[k][0][idx][m].sum(); acc[k][1] += a[k][1][idx][m].sum(); acc[k][2] += m.sum()
        for k in keys:
            draws[k].append((acc[k][1] - acc[k][0]) / acc[k][2])
    return {k: {"mean": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in draws.items()}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--neural", "--spec", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--dry-run", metavar="TREES", help="code check: validation patients stand in for lockbox and test; "
                    "tree scores read from this Step-5 folder; nothing sealed is opened")
    a = ap.parse_args()
    dry = a.dry_run is not None
    if not dry and os.environ.get("PHASE3_FINAL") != "1":
        raise SystemExit("the final evaluation runs once, with PHASE3_FINAL=1")
    res_file = os.path.join(a.out, "final_results.json")
    if os.path.exists(res_file):
        raise SystemExit(f"{res_file} exists: the locked evaluation has already been run")
    os.makedirs(a.out, exist_ok=True)
    spec_text = open(a.spec).read(); spec = json.loads(spec_text)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    meta = json.load(open(os.path.join(a.cache, "stage2_meta.json")))
    meta_runs = json.load(open(os.path.join(a.neural, "runs.json")))
    sealed = ("lock", "test")
    cache = {s: {h: load_cache(a.cache, h, "val" if dry and s in sealed else s) for h in "AB"}
             for s in ("val", "lock", "test") + (() if dry else ("train_core",))}
    for h in "AB":                                          # row order of trees and networks must agree
        idx = np.load(os.path.join(a.neural, f"{h}_val_index.npz"))
        assert np.array_equal(idx["pid"], cache["val"][h]["pid"]) and np.array_equal(idx["hour"], cache["val"][h]["hour"])

    # networks: the federated preprocessor is re-derived from train_core exactly as in training
    splits = {h: stage2_split(load_hospital(os.path.join(a.data, f))) for h, f in FOLDERS.items()}
    units = [Stage2Unit(h, splits[h]) for h in "AB"]
    prep, _ = federated_preprocessor([u.train for u in units])
    for u in units:
        u.prepare(prep)
    sets = {"val": {u.id: u.val for u in units}}
    for s in ("lock", "test"):
        sets[s] = {}
        for u in units:
            if dry:
                sets[s][u.id] = u.val; continue
            w = VarWindowSet(splits[u.id][s], 16); w.prepare(prep); sets[s][u.id] = w
            assert np.array_equal(np.array([p.pid for p in w.patients])[w.index[:, 0]], cache[s][u.id]["pid"])
    log("networks' window sets ready")

    tree_cache, out = {}, {"spec": spec, "spec_sha256": hashlib.sha256(spec_text.encode()).hexdigest(), "configs": {}}
    per_rows = {}
    for cname, cfg in spec.items():
        key = "+".join(sorted(cfg["features"])) or "base"
        if key not in tree_cache and dry:
            z = {k: np.load(os.path.join(a.dry_run, f"{f}_val_{key}.npz")) for k, f in (("lightgbm", "lgbm"), ("xgb_ensemble5", "xgb5"))}
            tree_cache[key] = {s: {h: {k: z[k][h] for k in z} for h in "AB"} for s in ("val", "lock", "test")}
        if key not in tree_cache:
            tree_cache[key] = train_trees(meta, cfg["features"], cache["train_core"], {s: cache[s] for s in ("val", "lock", "test")})
            log(f"trees trained on feature set {key}")
        raw = {s: {h: dict(tree_cache[key][s][h]) for h in "AB"} for s in ("val", "lock", "test")}
        for role in ("lstm", "trf"):
            sc = score_neural(units, sets, cfg[role], a.neural, meta_runs)
            for s in sc:
                for h in "AB":
                    raw[s][h][cfg[role]] = sc[s][h]
        members = ["xgb_ensemble5", "lightgbm", cfg["lstm"], cfg["trf"]]
        conf = {"members": members, "hospitals": {}, "pooled": {}}
        rows = {s: {} for s in ("val", "lock", "test")}
        for h in "AB":
            d = {k: cache["val"][h][k] for k in ("y", "pid", "hour")} | {f"raw_{m}": raw["val"][h][m] for m in members}
            oof = cross_fit(lambda: Weighted(members), d)
            ps = patients_from_rows(d["y"], d["pid"], d["hour"], oof); tab = RowTable(ps)
            thr = {"fa_15": at_fa_budget(tab, oof)[0], **{k: v for k, v in mode_thresholds(tab, oof).items() if k != "fa_15"}}
            final = Weighted(members).fit(d, np.arange(len(d["y"])))
            hc = {"thresholds_from_validation": thr, "weights": dict(zip(members, map(float, final.w)))}
            for s in ("val", "lock", "test"):
                c = cache[s][h]
                p = oof if s == "val" else final.predict({f"raw_{m}": raw[s][h][m] for m in members})
                ps_s = patients_from_rows(c["y"], c["pid"], c["hour"], p)
                hc[s] = {}
                for mode in MODES:
                    r = per_patient_counts(ps_s, thr[mode])
                    rows[s].setdefault(mode, []).append(r)      # CI sensitivity/specificity: all scored hours
                    hc[s][mode] = {"patient": patient_summary(r), "patient_ci95": boot([r]), "hourly": hourly(c["y"], p, c["hour"], thr[mode])}
                if s != "val":
                    np.save(os.path.join(a.out, f"{cname}_{h}_{s}_scores.npy"), p.astype(np.float32))
            conf["hospitals"][h] = hc
        for s in ("val", "lock", "test"):
            conf["pooled"][s] = {}
            for mode in MODES:
                allr = rows[s][mode][0] + rows[s][mode][1]
                conf["pooled"][s][mode] = {"patient": patient_summary(allr), "patient_ci95": boot(rows[s][mode])}
        out["configs"][cname] = conf
        per_rows[cname] = rows
        p = conf["pooled"]["lock"]["fa_15"]["patient"]
        log(f"{cname}: lockbox FA-15 mode flagged {p['flagged_before_onset']:.3f} ≥6h {p['flagged_6h_before_onset']:.3f} "
            f"FA {p['false_alert_rate_non_sepsis']:.3f}")
    if "baseline" in per_rows and "final" in per_rows and spec["baseline"] != spec["final"]:
        out["final_vs_baseline"] = {s: {m: paired(per_rows["baseline"][s][m], per_rows["final"][s][m]) for m in MODES}
                                    for s in ("lock", "test")}
    json.dump(out, open(res_file, "w"), indent=1, default=float)
    log(f"written {res_file}")


if __name__ == "__main__":
    main()
