"""Phase IV: automated audit checks (no training).

    python -m phase4.audit --data <PhysioNet> --cache <stage-2 cache> --trees <step-5 folder> \
        --neural <step-6 folder> --final <stage-2 final folder> --out <json>

Checks: patient separation across every cohort ever used, lockbox lineage, stage-2 cache vs raw
records, onset definition and censoring, ICU-hour indexing, calibration per cohort and hospital,
the cross-fit -> refit threshold shift, and ensemble-weight stability across folds."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from fedsepsis.data import load_hospital, split_patients


from phase3.stage2_data import FOLDERS, load_cache
from phase3.stage2_eval import patients_from_rows
from .common import baseline_scores, fold_weights, refit_val, stage3_split, thresholds


def ece(y, p, bins=10):
    q = np.quantile(p, np.linspace(0, 1, bins + 1)); q[0], q[-1] = -np.inf, np.inf
    b = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    e, curve = 0.0, []
    for k in range(bins):
        m = b == k
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
            curve.append([float(p[m].mean()), float(y[m].mean()), int(m.sum())])
    return float(e), curve


def fa_rate(y, pid, hour, p, thr):
    ps = patients_from_rows(y, pid, hour, p)
    non = [q for q in ps if not q.septic]
    return float(np.mean([(np.nan_to_num(q.score, nan=-1) >= thr).any() for q in non]))


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--cache", "--trees", "--neural", "--final", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    res = {"separation": {}, "lineage": {}, "cache": {}, "onset": {}, "iculos": {}}
    for h, f in FOLDERS.items():
        pats = load_hospital(os.path.join(a.data, f))
        byid = {p.pid: p for p in pats}
        tr2, va2, te2 = split_patients(pats)
        s3 = stage3_split(pats)
        ids = {k: {p.pid for p in v} for k, v in s3.items()}
        p2 = {"phase2_train": {p.pid for p in tr2}, "phase2_val": {p.pid for p in va2}, "phase2_test": {p.pid for p in te2}}
        cohorts = ["train_dev", "dev_confirm", "val", "lock", "test"]
        pairs = {f"{x}&{y}": len(ids[x] & ids[y]) for i, x in enumerate(cohorts) for y in cohorts[i + 1:]}
        res["separation"][h] = {"sizes": {k: len(ids[k]) for k in cohorts}, "overlaps": pairs,
                                "all_overlaps_zero": all(v == 0 for v in pairs.values()),
                                "covers_all_patients": set().union(*[ids[k] for k in cohorts]) == set(byid)}
        res["lineage"][h] = {
            "lockbox_inside_phase2_train": ids["lock"] <= p2["phase2_train"],
            "train_core_plus_lockbox_equals_phase2_train": (ids["train_core"] | ids["lock"]) == p2["phase2_train"],
            "val_equals_phase2_val": ids["val"] == p2["phase2_val"], "test_equals_phase2_test": ids["test"] == p2["phase2_test"],
            "dev_confirm_inside_train_core": ids["dev_confirm"] <= ids["train_core"]}
        # stage-2 cache rows vs raw records (labels and row counts)
        os.environ["PHASE3_FINAL"] = "1"
        cc = {}
        for s in ("train_core", "val", "lock", "test"):
            c = load_cache(a.cache, h, s)
            u, n = np.unique(c["pid"], return_counts=True)
            ok_ids = set(u.tolist()) == ids[s]
            ok_len = all(len(byid[pid].y) == k for pid, k in zip(u, n))
            bounds = np.flatnonzero(np.r_[True, c["pid"][1:] != c["pid"][:-1], True])
            ok_y = all(np.array_equal(c["y"][x:z].astype(int), byid[c["pid"][x]].y.astype(int)) for x, z in zip(bounds[:-1], bounds[1:]))
            ok_hour = all(np.array_equal(c["hour"][x:z], np.arange(z - x)) for x, z in zip(bounds[:-1], bounds[1:]))
            cc[s] = {"patients": len(u), "ids_match_split": ok_ids, "rows_match_records": ok_len, "labels_match": ok_y, "hours_0_to_T": ok_hour}
        os.environ.pop("PHASE3_FINAL", None)
        res["cache"][h] = cc
        # onset definition
        on = {}
        for s in ("train_core", "val", "lock", "test"):
            sp = [byid[i] for i in ids[s]]
            sep = [p for p in sp if p.y.max() > 0]
            first = np.array([int(np.argmax(p.y)) for p in sep])
            T = np.array([len(p.y) for p in sep])
            back0 = sum(int(((np.diff(p.y.astype(int))) < 0).any()) for p in sep)
            on[s] = {"patients": len(sp), "sepsis": len(sep), "non_sepsis": len(sp) - len(sep),
                     "left_censored_label_at_first_row": int((first == 0).sum()),
                     "onset_row_le_6": int((first + 6 <= 6).sum()), "onset_row_le_15": int((first + 6 <= 15).sum()),
                     "onset_row_median": float(np.median(first + 6)),
                     "record_ends_before_onset_row": int((first + 6 > T - 1).sum()),
                     "rows_after_first_label_median": float(np.median(T - first)),
                     "labels_return_to_0": back0,
                     "stay_hours_median_sepsis": float(np.median(T)),
                     "stay_hours_median_non_sepsis": float(np.median([len(p.y) for p in sp if p.y.max() == 0]))}
        res["onset"][h] = on
        st = np.array([p.iculos[0] for p in pats])
        gaps = sum(int((np.diff(p.iculos) != 1).any()) for p in pats)
        res["iculos"][h] = {"patients": len(pats), "first_iculos_not_1": int((st != 1).sum()), "first_iculos_median": float(np.median(st)),
                            "first_iculos_p90": float(np.percentile(st, 90)), "patients_with_gaps": gaps}
        print(h, "separation ok" if res["separation"][h]["all_overlaps_zero"] else "OVERLAP", res["lineage"][h], flush=True)

    # calibration, threshold shift, weight stability (locked ensemble)
    sc = baseline_scores(a.cache, a.trees, a.neural, a.final)
    thr = thresholds(os.path.join(a.final, "final_results.json"))
    res["calibration"] = {s: {h: dict(zip(("ece", "curve"), ece(sc[s][h]["y"], sc[s][h]["p"]))) for h in "AB"} for s in sc}
    for s in sc:
        for h in "AB":
            y, p = sc[s][h]["y"], sc[s][h]["p"]
            res["calibration"][s][h].update({"mean_predicted": float(p.mean()), "observed_rate": float(y.mean())})
    rv = refit_val(a.trees, a.neural)
    res["threshold_shift"] = {}
    for h in "AB":
        v = sc["val"][h]
        res["threshold_shift"][h] = {"threshold_fa15": thr[h]["fa_15"],
                                     "fa_val_cross_fitted": fa_rate(v["y"], v["pid"], v["hour"], v["p"], thr[h]["fa_15"]),
                                     "fa_val_refit_in_sample": fa_rate(v["y"], v["pid"], v["hour"], rv[h]["p"], thr[h]["fa_15"]),
                                     "fa_lockbox": fa_rate(sc["lock"][h]["y"], sc["lock"][h]["pid"], sc["lock"][h]["hour"], sc["lock"][h]["p"], thr[h]["fa_15"]),
                                     "fa_test": fa_rate(sc["test"][h]["y"], sc["test"][h]["pid"], sc["test"][h]["hour"], sc["test"][h]["p"], thr[h]["fa_15"]),
                                     "score_quantile_of_threshold": {s: float((sc[s][h]["p"] < thr[h]["fa_15"]).mean()) for s in sc},
                                     "refit_weights": rv[h]["weights"]}
    fw = fold_weights(a.trees, a.neural)
    res["fold_weights"] = {h: {"folds": fw[h], "range": {m: [min(f[m] for f in fw[h]), max(f[m] for f in fw[h])] for m in fw[h][0]}} for h in "AB"}
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps({"threshold_shift": res["threshold_shift"], "ece": {s: {h: res["calibration"][s][h]["ece"] for h in "AB"} for s in sc}}, indent=1, default=float))


if __name__ == "__main__":
    main()
