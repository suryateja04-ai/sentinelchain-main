"""Phase-III Step 1: data and pipeline audit (no training).

    python -m phase3.audit --data <folder with training_setA, training_setB> --scores <npz folder> --out phase3/results

Checks the patient split, label/onset reconstruction, patients without a prediction window,
ICU-hour alignment and reproduces the Phase-II test metrics from the saved scores."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fedsepsis.config import LABEL_LEAD_HOURS, WINDOW
from fedsepsis.metrics import choose_threshold

from .common import load_split, oof_stacking, patient_metrics, patient_scores, window_metrics

DEPLOYED = {"A": 0.06214195065825716, "B": 0.05587379862386894}   # Phase-II alert thresholds (model cards)


def label_profile(pats):
    sep = [p for p in pats if p.y.max() > 0]
    first = np.array([int(np.argmax(p.y)) for p in sep])
    nonmono = sum(int(np.any(np.diff(p.y[np.argmax(p.y):]) < 0)) for p in sep)
    after = np.array([len(p.y) - int(np.argmax(p.y)) for p in sep])      # rows from first label to end
    iculos_start = np.array([p.iculos[0] if p.iculos is not None else 1 for p in pats])
    gaps = sum(int(p.iculos is not None and np.any(np.diff(p.iculos) != 1)) for p in pats)
    lens = np.array([len(p.y) for p in pats])
    onset = first + LABEL_LEAD_HOURS
    return {
        "patients": len(pats), "sepsis_patients": len(sep),
        "length_hours_median": float(np.median(lens)),
        "no_window_patients (stay < 16 rows)": int((lens < WINDOW).sum()),
        "no_window_sepsis_patients": int(sum(len(p.y) < WINDOW and p.y.max() > 0 for p in pats)),
        "sepsis_label_positive_at_first_row (onset left-censored)": int((first == 0).sum()),
        "sepsis_first_label_row_median": float(np.median(first)) if len(first) else None,
        "sepsis_onset_row <= 15 (no window before onset)": int((onset <= WINDOW - 1).sum()),
        "sepsis_onset_row <= 15 among patients with a window": int(sum(
            (int(np.argmax(p.y)) + LABEL_LEAD_HOURS) <= WINDOW - 1 and len(p.y) >= WINDOW for p in sep)),
        "labels_turning_0_after_1": nonmono,
        "rows_from_first_label_to_end": {"min": int(after.min()), "median": float(np.median(after)), "max": int(after.max()),
                                         "share_ending_within_15h": float(np.mean(after <= 15))} if len(after) else None,
        "iculos_not_starting_at_1": int((iculos_start != 1).sum()),
        "iculos_with_gaps": int(gaps),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    report = {"hospitals": {}}
    for h in "AB":
        splits, total = load_split(a.data, h)
        ids = {k: {p.pid for p in v} for k, v in splits.items()}
        r = {"total_patients": total,
             "split_sizes": {k: len(v) for k, v in splits.items()},
             "split_disjoint": not (ids["train"] & ids["val"] or ids["train"] & ids["test"] or ids["val"] & ids["test"]),
             "split_covers_all": sum(len(v) for v in ids.values()) == total,
             "labels": {k: label_profile(v) for k, v in splits.items()}}
        val, test = (dict(np.load(os.path.join(a.scores, f"{h}_{s}.npz"))) for s in ("val", "test"))
        # deployed meta-learner threshold is reproduced from patient-grouped out-of-fold stacking
        oof = oof_stacking(val)
        thr = choose_threshold(val["y"], oof)
        r["reproduce"] = {"oof_threshold": thr, "deployed_threshold": DEPLOYED[h],
                          "val_oof_auroc": roc_auc_score(val["y"], oof), "val_in_sample_auroc": roc_auc_score(val["y"], val["p"]),
                          "test_auroc": roc_auc_score(test["y"], test["p"]), "test_auprc": average_precision_score(test["y"], test["p"]),
                          "test_window": window_metrics(test["y"], test["p"] >= DEPLOYED[h])}
        ps = patient_scores(splits["test"], test["y"], test["p"], test["pid"], test["hour"])
        pm = patient_metrics(ps, DEPLOYED[h]); pm.pop("_per_patient")
        r["reproduce"]["test_patient"] = pm
        r["test_patients_without_window"] = sorted(p.pid for p in splits["test"] if len(p.y) < WINDOW)[:10]
        report["hospitals"][h] = r
        np.save(os.path.join(a.out, f"{h}_val_oof.npy"), oof)
        print(h, json.dumps({k: r[k] for k in ("split_sizes", "split_disjoint", "split_covers_all")}),
              json.dumps(r["labels"]["test"]), json.dumps({k: v for k, v in r["reproduce"].items() if k != "test_window"})[:900], flush=True)
    json.dump(report, open(os.path.join(a.out, "audit.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
