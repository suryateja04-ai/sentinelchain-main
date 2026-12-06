"""Phase V Step 1: verify the data and that every saved phase reproduces; package Phase IV.

    python -m phase5.verify --data <PhysioNet folder> --cache <stage-2 cache> --out <folder>

1. Data integrity: every .psv against the MD5 published for it by PhysioNet's storage (S3 ETag); patient and sepsis counts.
2. Splits: stage-2 cohorts recomputed and compared with the committed patient-ID lists; dev_confirm
   recomputed and its size compared with the committed confirmation results.
3. Phase III: the backed-up locked bundle (trees, networks, preprocessor, calibrators, weights,
   thresholds) re-scores validation (cross-fitted), lockbox and test; metrics compared with the
   committed final_results.json.
4. Phase IV: tree members retrained on train_dev with the recorded seeds, networks loaded from the
   committed checkpoints; validation thresholds and dev_confirm metrics compared with the committed
   confirm_results.json. The verified Phase-IV system is written as a bundle (same layout as Phase III).
Lockbox, test and dev_confirm are only scored with already-locked models; nothing is chosen here."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time

import joblib
import numpy as np
import torch

from fedsepsis.data import load_hospital
from fedsepsis.fedstats import Preprocessor, federated_preprocessor
from fedsepsis.shared import _lgbm, _xgb
from phase3.common import RowTable
from phase3.early_eval import cross_fit
from phase3.ensemble import Weighted
from phase3.stage2_data import FOLDERS, load_cache, stage2_split
from phase3.stage2_eval import at_fa_budget, patients_from_rows
from phase3.stage2_neural import Stage2Unit
from phase3.variable import VarWindowSet
from phase4.common import MEMBERS, stage3_split
from phase4.evalx import evaluate_fixed, strip
from phase4.objectives import row_info, variant

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B3 = os.path.join(HERE, "phase4", "backup", "phase3_locked")
N4 = os.path.join(HERE, "phase4", "backup", "phase4_proposed_networks")
R2 = os.path.join(HERE, "phase3", "results", "stage2")
R4 = os.path.join(HERE, "phase4", "results")


def sha(p):
    return hashlib.sha256(open(p, "rb").read()).hexdigest()


def tree_scores(bundle_trees, X):
    return sum(np.mean([m.predict_proba(X)[:, 1] for m in ms], 0) * w for ms, w in zip(bundle_trees["models"], bundle_trees["train_rows"])) / sum(bundle_trees["train_rows"])


def net_scores(unit, arch, path, windows):
    return unit.predict_neural(arch, torch.load(path), windows)


def close(a, b, tol=0.0005):
    return abs(float(a) - float(b)) <= tol


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    torch.set_num_threads(4)
    t0 = time.time(); log = lambda s: print(f"[{time.time() - t0:5.0f}s] {s}", flush=True)
    rep = {}
    # ---------------------------------------------------------------- 1. data integrity
    sums = json.load(open(os.path.join(a.data, "ETAG_MD5.json")))      # MD5 per file from PhysioNet's S3 listing
    bad = missing = 0
    for rel, h in sums.items():
        p = os.path.join(a.data, rel)
        if not os.path.exists(p):
            missing += 1
        elif hashlib.md5(open(p, "rb").read()).hexdigest() != h:
            bad += 1
    pats = {h: load_hospital(os.path.join(a.data, f)) for h, f in FOLDERS.items()}
    rep["data"] = {"files_listed": len(sums), "missing": missing, "checksum_mismatch": bad,
                   "patients": {h: len(v) for h, v in pats.items()}, "sepsis_patients": {h: int(sum(p.y.max() > 0 for p in v)) for h, v in pats.items()}}
    log(f"data {rep['data']}")
    # ---------------------------------------------------------------- 2. splits
    sp3, rep["splits"] = {}, {}
    for h in "AB":
        sp3[h] = stage3_split(pats[h])
        saved = json.load(open(os.path.join(R2, f"{h}_split_ids.json")))
        rep["splits"][h] = {k: [p.pid for p in sp3[h][k]] == saved[k] for k in ("train_core", "val", "lock", "test")}
    for h in "AB":
        json.dump({k: [p.pid for p in sp3[h][k]] for k in ("train_dev", "dev_confirm")}, open(os.path.join(a.out, f"{h}_dev_ids.json"), "w"))
    cf = json.load(open(os.path.join(R4, "confirm_results.json")))
    conf_sep = sum(int(sum(p.y.max() > 0 for p in sp3[h]["dev_confirm"])) for h in "AB")
    conf_non = sum(len(sp3[h]["dev_confirm"]) for h in "AB") - conf_sep
    rep["splits"]["dev_confirm_counts_match"] = (conf_sep, conf_non) == (cf["systems"]["proposed"]["dev_confirm"]["sepsis_patients"], cf["systems"]["proposed"]["dev_confirm"]["non_sepsis_patients"])
    log(f"splits {rep['splits']}")
    # ---------------------------------------------------------------- 3. Phase III locked bundle
    os.environ["PHASE3_FINAL"] = "1"; os.environ["PHASE3_CONFIRM"] = "1"
    cache = {s: {h: load_cache(a.cache, h, s) for h in "AB"} for s in ("train_core", "val", "lock", "test")}
    cfg3 = json.load(open(os.path.join(B3, "config.json")))
    trees3 = {k: joblib.load(os.path.join(B3, f"trees_{k}.joblib")) for k in ("xgb_ensemble5", "lightgbm")}
    prep3 = Preprocessor.from_dict(json.load(open(os.path.join(B3, "preprocessor.json"))))
    units3 = [Stage2Unit(h, {"train_core": sp3[h]["train_core"], "val": sp3[h]["val"]}) for h in "AB"]
    prep3_re, _ = federated_preprocessor([u.train for u in units3])
    rep["phase3_preprocessor_recomputed_max_diff"] = float(max(np.abs(np.array(getattr(prep3_re, k)) - np.array(getattr(prep3, k))).max() for k in ("median", "mean", "std")))
    raw3 = {s: {h: {} for h in "AB"} for s in ("val", "lock", "test")}
    for u in units3:
        u.prepare(prep3)
        sets = {"val": u.val}
        for s in ("lock", "test"):
            w = VarWindowSet(sp3[u.id][s], 16); w.prepare(prep3); sets[s] = w
        for s, w in sets.items():
            assert np.array_equal(np.array([p.pid for p in w.patients])[w.index[:, 0]], cache[s][u.id]["pid"])
            for k, arch in cfg3["member_models"].items():
                raw3[s][u.id][k] = net_scores(u, arch, os.path.join(B3, f"{k}.pt"), w)
            for k in ("xgb_ensemble5", "lightgbm"):
                raw3[s][u.id][k] = tree_scores(trees3[k], cache[s][u.id]["base"])
    log("phase III members scored")
    thr3 = {h: cfg3["thresholds"][h]["fa_15"] for h in "AB"}
    fr3 = json.load(open(os.path.join(B3, "final_results.json")))["configs"]["final"]
    rep["phase3"] = {}
    oof3 = {}
    for h in "AB":
        d = {k: cache["val"][h][k] for k in ("y", "pid", "hour")} | {f"raw_{m}": raw3["val"][h][m] for m in MEMBERS}
        oof3[h] = cross_fit(lambda: Weighted(MEMBERS), d)
        t = at_fa_budget(RowTable(patients_from_rows(d["y"], d["pid"], d["hour"], oof3[h])), oof3[h])[0]
        rep["phase3"][f"threshold_{h}"] = {"recomputed": t, "saved": thr3[h], "match": close(t, thr3[h], 1e-9)}
    for s in ("val", "lock", "test"):
        sc = {}
        for h in "AB":
            if s == "val":
                sc[h] = oof3[h]
            else:
                e = joblib.load(os.path.join(B3, f"ensemble_{h}.joblib"))
                sc[h] = np.stack([e["calibrators"][m].predict(raw3[s][h][m]) for m in e["members"]], 1) @ e["weights"]
        r = evaluate_fixed({h: {k: cache[s][h][k] for k in ("y", "pid", "hour")} for h in "AB"}, sc, thr3)
        saved = fr3["pooled"][s]["fa_15"]["patient"]
        rep["phase3"][s] = {"det": r["det_fa15"], "det_saved": saved["flagged_before_onset"], "fa": r["fa_rate"], "fa_saved": saved["false_alert_rate_non_sepsis"],
                            "utility": r["utility_fa15"], "utility_saved": saved["utility"],
                            "match": close(r["det_fa15"], saved["flagged_before_onset"]) and close(r["fa_rate"], saved["false_alert_rate_non_sepsis"]) and close(r["utility_fa15"], saved["utility"])}
        log(f"phase III {s}: {rep['phase3'][s]}")
    # ---------------------------------------------------------------- 4. Phase IV
    data4 = {}
    for h in "AB":
        c = cache["train_core"][h]
        for s in ("train_dev", "dev_confirm"):
            m = np.isin(c["pid"], np.array([p.pid for p in sp3[h][s]]))
            data4.setdefault(s, {})[h] = {k: c[k][m] for k in ("base", "y", "pid", "hour")}
        data4.setdefault("val", {})[h] = {k: cache["val"][h][k] for k in ("base", "y", "pid", "hour")}
    units4 = [Stage2Unit(h, {"train_core": sp3[h]["train_dev"], "val": sp3[h]["val"]}) for h in "AB"]
    prep4, _ = federated_preprocessor([u.train for u in units4])
    raw4 = {s: {h: {} for h in "AB"} for s in ("val", "dev_confirm")}
    for u in units4:
        u.prepare(prep4)
        w = VarWindowSet(sp3[u.id]["dev_confirm"], 16); w.prepare(prep4)
        for s, ws in (("val", u.val), ("dev_confirm", w)):
            assert np.array_equal(np.array([p.pid for p in ws.patients])[ws.index[:, 0]], data4[s][u.id]["pid"])
            raw4[s][u.id]["lstm"] = net_scores(u, "event_lstm_w16", os.path.join(N4, "lstm_train_dev.pt"), ws)
            raw4[s][u.id]["trf"] = net_scores(u, "transformer_w16", os.path.join(N4, "trf_train_dev.pt"), ws)
    log("phase IV networks scored")
    info = {h: row_info(data4["train_dev"][h]) for h in "AB"}
    bundle4 = {}
    for key, var in (("xgb5", None), ("lgbm_base", "base"), ("lgbm_pbal", "patient_bal")):
        models, n = [], []
        for h in "AB":
            X = data4["train_dev"][h]["base"]
            if key == "xgb5":
                models.append(tuple(_xgb(k).fit(X, data4["train_dev"][h]["y"]) for k in range(5))); n.append(len(X))
            else:
                keep, y, wt = variant(var, data4["train_dev"][h], info[h])
                models.append((_lgbm(0).fit(X[keep], y[keep], sample_weight=wt[keep]),)); n.append(int(keep.sum()))
        bundle4[key] = {"models": models, "train_rows": n, "hospitals": ["A", "B"]}
        for s in ("val", "dev_confirm"):
            for h in "AB":
                raw4[s][h][key] = tree_scores(bundle4[key], data4[s][h]["base"])
        log(f"phase IV {key} retrained")
    for s in ("val", "dev_confirm"):                              # member scores for Phase-V experiments and reporting
        np.savez_compressed(os.path.join(a.out, f"phase4_members_{s}.npz"),
                            **{f"{h}_{m}": raw4[s][h][m] for h in "AB" for m in raw4[s][h]},
                            **{f"{h}_{k}": data4[s][h][k] for h in "AB" for k in ("y", "pid", "hour")})
    rep["phase4"] = {}
    ens4 = {}
    for name, members in (("reference", ["xgb5", "lgbm_base", "lstm", "trf"]), ("proposed", ["xgb5", "lgbm_pbal", "lstm", "trf"])):
        thr, sc = {}, {}
        for h in "AB":
            d = {k: data4["val"][h][k] for k in ("y", "pid", "hour")} | {f"raw_{m}": raw4["val"][h][m] for m in members}
            oof = cross_fit(lambda: Weighted(members), d)
            thr[h] = at_fa_budget(RowTable(patients_from_rows(d["y"], d["pid"], d["hour"], oof)), oof)[0]
            fin = Weighted(members).fit(d, np.arange(len(d["y"])))
            ens4[(name, h)] = fin
            sc[h] = fin.predict({f"raw_{m}": raw4["dev_confirm"][h][m] for m in members})
        r = evaluate_fixed({h: {k: data4["dev_confirm"][h][k] for k in ("y", "pid", "hour")} for h in "AB"}, sc, thr)
        saved = cf["systems"][name]
        rep["phase4"][name] = {"thresholds": thr, "thresholds_saved": saved["thresholds"],
                               "det": r["det_fa15"], "det_saved": saved["dev_confirm"]["det_fa15"], "fa": r["fa_rate"], "fa_saved": saved["dev_confirm"]["fa_rate"],
                               "utility": r["utility_fa15"], "utility_saved": saved["dev_confirm"]["utility_fa15"],
                               "match": all(close(thr[h], saved["thresholds"][h], 1e-9) for h in "AB") and close(r["det_fa15"], saved["dev_confirm"]["det_fa15"])
                               and close(r["fa_rate"], saved["dev_confirm"]["fa_rate"]) and close(r["utility_fa15"], saved["dev_confirm"]["utility_fa15"])}
        log(f"phase IV {name}: {rep['phase4'][name]}")
    # ---------------------------------------------------------------- Phase-IV bundle (same layout as the Phase-III one)
    b4 = os.path.join(a.out, "phase4_proposed")
    os.makedirs(b4, exist_ok=True)
    joblib.dump({**bundle4["xgb5"]}, os.path.join(b4, "trees_xgb_ensemble5.joblib"), compress=3)
    joblib.dump({**bundle4["lgbm_pbal"]}, os.path.join(b4, "trees_lightgbm_patient_balanced.joblib"), compress=3)
    shutil.copy(os.path.join(N4, "lstm_train_dev.pt"), os.path.join(b4, "lstm.pt")); shutil.copy(os.path.join(N4, "trf_train_dev.pt"), os.path.join(b4, "trf.pt"))
    prep4.save(os.path.join(b4, "preprocessor.json"))
    for h in "AB":
        e = ens4[("proposed", h)]
        joblib.dump({"members": ["xgb5", "lgbm_pbal", "lstm", "trf"], "calibrators": e.cal, "weights": e.w}, os.path.join(b4, f"ensemble_{h}.joblib"))
    json.dump({"version": "phase4-proposed-20261204", "members": ["xgb5", "lgbm_pbal", "lstm", "trf"],
               "member_models": {"lstm": "event_lstm_w16", "trf": "transformer_w16"},
               "tree_files": {"xgb5": "trees_xgb_ensemble5.joblib", "lgbm_pbal": "trees_lightgbm_patient_balanced.joblib"},
               "thresholds": {h: {"fa_15": rep["phase4"]["proposed"]["thresholds"][h]} for h in "AB"},
               "trained_on": "train_dev (train_core minus dev_confirm)", "notification_cooldown_hours": 12}, open(os.path.join(b4, "config.json"), "w"), indent=1)
    files = {f: {"sha256": sha(os.path.join(b4, f)), "bytes": os.path.getsize(os.path.join(b4, f))} for f in sorted(os.listdir(b4)) if f != "MANIFEST.json"}
    json.dump({"verification": rep["phase4"]["proposed"], "files": files}, open(os.path.join(b4, "MANIFEST.json"), "w"), indent=1, default=float)
    json.dump(rep, open(os.path.join(a.out, "verify.json"), "w"), indent=1, default=float)
    log("written verify.json and the Phase-IV bundle")


if __name__ == "__main__":
    main()
