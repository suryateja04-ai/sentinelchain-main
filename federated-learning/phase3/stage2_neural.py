"""Phase-III Steps 4 and 6: neural training options inside the unchanged federation (validation only).

    python -m phase3.stage2_neural --data <PhysioNet> --out <folder> --configs <json file or name list>

Every run uses the Phase-II federated server (federated preprocessing, HMAC-signed updates,
orchestrator checks, FedProx aggregation, best round on validation AUROC) and the hour-1 models
of Step 3, trained on the stage-2 train_core patients. Only validation windows are scored.

Options per config (defaults = the Phase-III Step-3 baseline):
  model        event_lstm_w16 | transformer_w16
  loss         bce (weighted binary cross-entropy) | focal
  gamma, alpha focal-loss parameters (alpha = weight of the sepsis class)
  pw_mult      multiplier on the class weight (bce only)
  neg_keep     share of non-sepsis windows drawn each local epoch (all sepsis windows used)
  sampling     random | patient (each patient's windows drawn with probability 1/n_windows)
               | hard (half of the negative budget = highest-scoring negatives of the current
               global model, half random; training patients only)
  rounds, epochs, mu, lr, lr_decay (per round), clip (gradient-norm clipping, 0 = off)
  seed         0 = the Phase-II initialisation and sampling; other values change the initial
               weights, the sampled windows and dropout (to measure run-to-run variation)"""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch

from fedsepsis import models as M
from fedsepsis.data import load_hospital
from fedsepsis.fedstats import federated_preprocessor
from fedsepsis.server import federated_training

from . import variable  # noqa: F401
from .stage2_data import FOLDERS, stage2_split
from .variable import VarUnit, VarWindowSet

BASE = {"model": "event_lstm_w16", "loss": "bce", "gamma": 2.0, "alpha": 0.75, "pw_mult": 1.0, "neg_keep": 0.25,
        "sampling": "random", "rounds": 5, "epochs": 1, "mu": 0.01, "lr": 1e-3, "lr_decay": 1.0, "clip": 0.0, "seed": 0}
BATCH = 256


class Stage2Unit(VarUnit):
    """Hospital unit on the stage-2 split: train_core / validation; lockbox and test are not loaded."""

    def __init__(self, hid, split, window=16):
        super().__init__(hid, f"Hospital {hid}", None, window, (split["train_core"], split["val"], []))
        self.opts = dict(BASE)

    def prepare(self, prep):
        self.prep = prep
        self.train.prepare(prep); self.val.prepare(prep)

    def fit_local(self, name, state, epochs, pos_weight, mu=0.0, seed=0):
        o = self.opts
        dev = torch.device("cpu")
        model = M.build(name).to(dev); model.load_state_dict(state)
        anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
        lr = o["lr"] * (o["lr_decay"] ** max(seed - 1, 0))                # seed = round number
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        y_all = self.train.labels
        pos_ids, neg_ids = np.flatnonzero(y_all == 1), np.flatnonzero(y_all == 0)
        rng = np.random.default_rng(seed + 1000 * o["seed"])
        if o["seed"]:
            torch.manual_seed(1000 * o["seed"] + seed)
        n_neg = int(len(neg_ids) * o["neg_keep"])
        if o["loss"] == "bce":
            pw = torch.tensor(pos_weight * o["neg_keep"] * o["pw_mult"])
            loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pw)
        else:
            g, al = o["gamma"], o["alpha"]

            def loss_fn(logit, y):
                p = torch.sigmoid(logit)
                ce = torch.nn.functional.binary_cross_entropy_with_logits(logit, y, reduction="none")
                pt = torch.where(y > 0.5, p, 1 - p)
                w = torch.where(y > 0.5, torch.full_like(y, al), torch.full_like(y, 1 - al))
                return (w * (1 - pt) ** g * ce).mean()
        if o["sampling"] == "patient":
            pat = self.train.index[:, 0]
            cnt_pos = np.bincount(pat[pos_ids], minlength=pat.max() + 1); cnt_neg = np.bincount(pat[neg_ids], minlength=pat.max() + 1)
            w_pos = 1.0 / cnt_pos[pat[pos_ids]]; w_neg = 1.0 / cnt_neg[pat[neg_ids]]
            w_pos /= w_pos.sum(); w_neg /= w_neg.sum()
        if o["sampling"] == "hard":
            model.eval()
            with torch.no_grad():
                sc = np.concatenate([model(torch.from_numpy(self.train.batch(neg_ids[s:s + 8192]))).numpy()
                                     for s in range(0, len(neg_ids), 8192)])
            hard = neg_ids[np.argsort(-sc)[: n_neg // 2]]
        model.train()
        for _ in range(epochs):
            if o["sampling"] == "patient":
                pos = rng.choice(pos_ids, len(pos_ids), replace=True, p=w_pos)
                neg = rng.choice(neg_ids, n_neg, replace=False, p=w_neg)
            elif o["sampling"] == "hard":
                rest = np.setdiff1d(neg_ids, hard, assume_unique=True)
                pos, neg = pos_ids, np.concatenate([hard, rng.choice(rest, n_neg - len(hard), replace=False)])
            else:
                pos, neg = pos_ids, rng.choice(neg_ids, n_neg, replace=False)
            order = rng.permutation(np.concatenate([pos, neg]))
            for s in range(0, len(order), BATCH):
                ids = order[s:s + BATCH]
                x = torch.from_numpy(self.train.batch(ids)); y = torch.from_numpy(y_all[ids])
                loss = loss_fn(model(x), y)
                if anchor is not None:
                    loss = loss + mu / 2 * sum(((p - a) ** 2).sum() for p, a in zip(model.parameters(), anchor))
                opt.zero_grad(); loss.backward()
                if o["clip"] > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), o["clip"])
                opt.step()
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}, len(self.train)


_BUILD = M.build


def _seeded_build(seed):
    """Seed 0 keeps the Phase-II initialisation (torch seed 42 for every hospital)."""
    if not seed:
        return _BUILD

    def build(name):
        torch.manual_seed(42 + 7919 * seed)
        return M.NEURAL[name]()
    return build


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--out", required=True); ap.add_argument("--configs", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    configs = json.load(open(a.configs))
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    splits = {h: stage2_split(load_hospital(os.path.join(a.data, f))) for h, f in FOLDERS.items()}
    units = [Stage2Unit(h, splits[h]) for h in "AB"]
    prep, _ = federated_preprocessor([u.train for u in units])
    for u in units:
        u.prepare(prep)
    neg = sum(len(u.train) - u.train.labels.sum() for u in units); pos = sum(u.train.labels.sum() for u in units)
    pos_weight = float(neg / pos)
    log(f"train_core windows {sum(len(u.train) for u in units):,}, validation {sum(len(u.val) for u in units):,}, pos_weight {pos_weight:.1f}")
    for u in units:
        np.savez_compressed(os.path.join(a.out, f"{u.id}_val_index.npz"), y=u.val.labels, hour=u.val.index[:, 1],
                            pid=np.array([p.pid for p in u.val.patients])[u.val.index[:, 0]])
    done = json.load(open(os.path.join(a.out, "runs.json"))) if os.path.exists(os.path.join(a.out, "runs.json")) else {}
    for name, cfg in configs.items():
        if name in done:
            continue
        opts = {**BASE, **cfg}
        for u in units:
            u.opts = opts
        M.build = _seeded_build(opts["seed"])
        state, hist = federated_training(units, opts["model"], opts["rounds"], opts["epochs"], pos_weight, opts["mu"], None, log)
        val = {u.id: u.predict_neural(opts["model"], state, u.val) for u in units}
        np.savez_compressed(os.path.join(a.out, f"val_{name}.npz"), **val)
        torch.save(state, os.path.join(a.out, f"{name}.pt"))
        rounds = hist["rounds"]
        done[name] = {"options": opts, "best_round": hist["best_round"],
                      "round_auroc": [r["weighted_val_auroc"] for r in rounds],
                      "accepted": [r["accepted"] for r in rounds], "seconds": round(time.time() - t0)}
        json.dump(done, open(os.path.join(a.out, "runs.json"), "w"), indent=1, default=float)
        log(f"{name} done · best round {done[name]['best_round']} · val AUROC {max(done[name]['round_auroc']):.4f}")


if __name__ == "__main__":
    main()
