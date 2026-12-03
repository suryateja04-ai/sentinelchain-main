"""Phase-III Step 3 training run: models that predict from ICU hour 1.

    python -m phase3.early --data <PhysioNet folder> --out <folder> --windows 16,8,24 --rounds 5

Same federation as Phase-II (federated preprocessing, HMAC-signed updates, orchestrator
checks, FedProx mu 0.01, 1 local epoch per round, 25% of negative windows per epoch, best round
on validation AUROC). The tree models (XGBoost x5, LightGBM) are trained at each hospital on
the history features of every row and averaged by training rows. Writes raw validation and test
scores per hospital (<hospital>_<split>.npz) and the round history."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from fedsepsis import unit as unit_module
from fedsepsis.data import load_hospital, split_patients
from fedsepsis.fedstats import federated_preprocessor
from fedsepsis.server import federated_training
from fedsepsis.shared import build_shared, predict_shared

from . import variable  # noqa: F401  (registers the hour-1 models)
from .variable import VarUnit

FOLDERS = {"A": "training_setA", "B": "training_setB"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--windows", default="16"); ap.add_argument("--models", default="event_lstm,transformer")
    ap.add_argument("--rounds", type=int, default=5); ap.add_argument("--mu", type=float, default=0.01)
    ap.add_argument("--neg-keep", type=float, default=0.25); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--skip-trees", action="store_true")
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    unit_module.NEG_KEEP = a.neg_keep
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)

    splits = {h: split_patients(load_hospital(os.path.join(a.data, f))) for h, f in FOLDERS.items()}
    log("data loaded")
    base = [VarUnit(h, f"Hospital {h}", None, 16, splits[h]) for h in "AB"]
    prep, _ = federated_preprocessor([u.train for u in base])          # same scaling for every W
    for u in base:
        u.prepare(prep)
    neg = sum(len(u.train) - u.train.labels.sum() for u in base); pos = sum(u.train.labels.sum() for u in base)
    pos_weight = float(neg / max(pos, 1))
    scores = {(u.id, s): {"y": getattr(u, s).labels, "pid": np.array([p.pid for p in getattr(u, s).patients])[getattr(u, s).index[:, 0]],
                          "hour": getattr(u, s).index[:, 1]} for u in base for s in ("val", "test")}
    log(f"windows from hour 1: " + ", ".join(f"{u.id} train {len(u.train):,} val {len(u.val):,} test {len(u.test):,}" for u in base)
        + f"; pos_weight {pos_weight:.1f}")
    meta = {"pos_weight": pos_weight, "config": vars(a), "history": {}}

    if not a.skip_trees:
        sets = []
        for u in base:
            f, y = u.train.features(), u.train.labels
            models = {n: build_shared(n, {}, 0).fit(None, f, y) for n in ("xgb_ensemble5", "lightgbm")}
            sets.append((models, len(y)))
            log(f"trees trained at hospital {u.id} on {len(y):,} rows")
        for u in base:
            for s in ("val", "test"):
                for n, p in predict_shared(sets, None, getattr(u, s).features()).items():
                    scores[(u.id, s)][f"raw_{n}"] = p
        log("trees scored")
        for u in base:
            for s in ("val", "test"):
                np.savez_compressed(os.path.join(a.out, f"{u.id}_{s}.npz"), **scores[(u.id, s)])

    for W in [int(w) for w in a.windows.split(",")]:
        units = base if W == 16 else [VarUnit(h, f"Hospital {h}", None, W, splits[h]) for h in "AB"]
        if W != 16:
            for u in units:
                u.prepare(prep)
        for m in a.models.split(","):
            name = f"{m}_w{W}"
            state, hist = federated_training(units, name, a.rounds, 1, pos_weight, a.mu, None, log)
            meta["history"][name] = hist
            for u in units:
                for s in ("val", "test"):
                    scores[(u.id, s)][f"raw_{name}"] = u.predict_neural(name, state, getattr(u, s))
            torch.save(state, os.path.join(a.out, f"{name}.pt"))
            for u in base:
                for s in ("val", "test"):
                    np.savez_compressed(os.path.join(a.out, f"{u.id}_{s}.npz"), **scores[(u.id, s)])
            log(f"{name} done")
            json.dump(meta, open(os.path.join(a.out, "early_meta.json"), "w"), default=float)
        if W != 16:
            del units
    log("finished")


if __name__ == "__main__":
    main()
