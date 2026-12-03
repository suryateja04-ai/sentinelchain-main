"""Phase-III stage 2 data: patient split with an untouched LOCKBOX cohort, and a feature cache.

    python -m phase3.stage2_data --data <PhysioNet folder> --out <cache folder>

The Phase-II split (seed 42) is kept for validation and test. From each hospital's Phase-II
training patients, 15% (seed 2026) are moved into a lockbox that no Phase-III stage-2 model is
trained, tuned, calibrated or thresholded on; it is scored once in the final locked evaluation.
Phase-III stage-2 models train on the remaining 85% ("train_core").

Development code may load only train_core and val. Loading test or lock requires
PHASE3_FINAL=1 in the environment (see load_cache), so they cannot be used by accident."""
from __future__ import annotations

import argparse
import json
import os
from multiprocessing import Pool

import numpy as np

from fedsepsis.data import load_hospital, split_patients
from fedsepsis.features import history_features

from .features_v3 import extra_features

FOLDERS = {"A": "training_setA", "B": "training_setB"}
LOCK_SHARE, LOCK_SEED = 0.15, 2026
SPLITS = ("train_core", "val", "lock", "test")
SEALED = ("lock", "test")


def stage2_split(patients):
    train, val, test = split_patients(patients)
    rng = np.random.default_rng(LOCK_SEED)
    idx = rng.permutation(len(train))
    n_lock = int(round(len(train) * LOCK_SHARE))
    lock = [train[i] for i in sorted(idx[:n_lock])]
    core = [train[i] for i in sorted(idx[n_lock:])]
    return {"train_core": core, "val": val, "lock": lock, "test": test}


def _patient_rows(pat):
    base, bnames = history_features(pat.x, pat.iculos)
    T = len(pat.y)
    base = np.concatenate([base, (np.arange(T) + 1)[:, None].astype(np.float32)], 1)
    extra, enames, groups = extra_features(pat.x)
    return base, extra, bnames + ["hours_available"], enames, groups


def build(split_patients_list, workers=4):
    with Pool(workers) as pool:
        parts = pool.map(_patient_rows, split_patients_list, chunksize=64)
    base = np.concatenate([p[0] for p in parts]); extra = np.concatenate([p[1] for p in parts])
    y = np.concatenate([p.y for p in split_patients_list]).astype(np.float32)
    pid = np.concatenate([[p.pid] * len(p.y) for p in split_patients_list])
    hour = np.concatenate([np.arange(len(p.y)) for p in split_patients_list])
    return {"base": base, "extra": extra, "y": y, "pid": pid, "hour": hour}, parts[0][2], parts[0][3], parts[0][4]


def load_cache(folder, hospital, split):
    if split in SEALED and os.environ.get("PHASE3_FINAL") != "1":
        raise PermissionError(f"{split} is sealed until the final locked evaluation (set PHASE3_FINAL=1)")
    return dict(np.load(os.path.join(folder, f"{hospital}_{split}.npz"), allow_pickle=False))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    meta = {"lock_share": LOCK_SHARE, "lock_seed": LOCK_SEED, "hospitals": {}}
    for h, f in FOLDERS.items():
        sp = stage2_split(load_hospital(os.path.join(a.data, f)))
        ids = {k: [p.pid for p in v] for k, v in sp.items()}
        assert not set(ids["lock"]) & (set(ids["train_core"]) | set(ids["val"]) | set(ids["test"]))
        meta["hospitals"][h] = {k: {"patients": len(v), "sepsis_patients": int(sum(p.y.max() > 0 for p in v))} for k, v in sp.items()}
        json.dump(ids, open(os.path.join(a.out, f"{h}_split_ids.json"), "w"))
        for k, v in sp.items():
            arrays, bnames, enames, groups = build(v)
            np.savez(os.path.join(a.out, f"{h}_{k}.npz"), **arrays)
            meta["base_names"], meta["extra_names"], meta["extra_groups"] = bnames, enames, groups
            print(h, k, arrays["base"].shape, arrays["extra"].shape, flush=True)
    json.dump(meta, open(os.path.join(a.out, "stage2_meta.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
