"""A hospital unit: owns its data, trains locally and personalises the shared models.

Nothing in this class sends raw rows anywhere. What it gives to the server is limited to
model weights, trained shared models, sample counts and the aggregate statistics in fedstats.
"""
from __future__ import annotations

import numpy as np
import torch

from . import models as M
from .combine import Personalisation
from .data import WindowSet, load_hospital, missingness, split_patients
from .shared import ALL_SHARED, DEFAULT_SHARED, build_shared, predict_shared

BATCH = 256
LR = 1e-3
TREES = tuple(ALL_SHARED)          # kept for the command line


def device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HospitalUnit:
    def __init__(self, hid: str, name: str, patients):
        self.id, self.name = hid, name
        self.train_p, self.val_p, self.test_p = split_patients(patients)
        self.train, self.val, self.test = (WindowSet(self.train_p), WindowSet(self.val_p),
                                           WindowSet(self.test_p))
        self.missing = missingness(self.train_p)

    @classmethod
    def from_folder(cls, hid, name, folder, limit=None):
        return cls(hid, name, load_hospital(folder, limit))

    @classmethod
    def pooled(cls, units):
        """The centralised reference: one site that holds every hospital's data."""
        u = cls.__new__(cls)
        u.id, u.name = "ALL", "All hospitals pooled"
        u.train_p = [p for x in units for p in x.train_p]
        u.val_p = [p for x in units for p in x.val_p]
        u.test_p = [p for x in units for p in x.test_p]
        u.train, u.val, u.test = WindowSet(u.train_p), WindowSet(u.val_p), WindowSet(u.test_p)
        u.missing = missingness(u.train_p)
        return u

    def summary(self):
        return {"id": self.id, "name": self.name, "train": self.train.summary(),
                "validation": self.val.summary(), "test": self.test.summary(),
                "missing_in_training": self.missing}

    def counts(self):
        pos = float(self.train.labels.sum())
        return len(self.train) - pos, pos

    def prepare(self, prep):
        self.prep = prep
        for w in (self.train, self.val, self.test):
            w.prepare(prep)

    # ---------------------------------------------------------------- neural models
    def fit_local(self, name, state, epochs, pos_weight, mu=0.0, seed=0):
        """Local training from the global weights; mu > 0 adds the FedProx proximal term."""
        dev = device()
        model = M.build(name).to(dev)
        model.load_state_dict(state)
        mask = M.uses_mask(model)
        anchor = [p.detach().clone() for p in model.parameters()] if mu > 0 else None
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight, device=dev))
        rng = np.random.default_rng(seed)
        y_all = self.train.labels
        model.train()
        for _ in range(epochs):
            order = rng.permutation(len(self.train))
            for s in range(0, len(order), BATCH):
                ids = order[s:s + BATCH]
                x = torch.from_numpy(self.train.batch(ids, mask)).to(dev)
                y = torch.from_numpy(y_all[ids]).to(dev)
                loss = loss_fn(model(x), y)
                if anchor is not None:
                    loss = loss + mu / 2 * sum(((p - a) ** 2).sum()
                                               for p, a in zip(model.parameters(), anchor))
                opt.zero_grad()
                loss.backward()
                opt.step()
        return {k: v.detach().cpu() for k, v in model.state_dict().items()}, len(self.train)

    @torch.no_grad()
    def predict_neural(self, name, state, windows):
        dev = device()
        model = M.build(name).to(dev)
        model.load_state_dict(state)
        model.eval()
        mask = M.uses_mask(model)
        out = []
        for s in range(0, len(windows), 4096):
            ids = np.arange(s, min(s + 4096, len(windows)))
            out.append(torch.sigmoid(model(torch.from_numpy(windows.batch(ids, mask)).to(dev))).cpu().numpy())
        return np.concatenate(out) if out else np.zeros(0, np.float32)

    # ---------------------------------------------------------------- shared models
    def fit_shared(self, which=DEFAULT_SHARED, states=None, sample=None, seed=0):
        """Models that cannot be averaged weight by weight: every hospital trains its own copy
        and shares the trained model (never the data)."""
        ids = np.arange(len(self.train))
        if sample and sample < len(ids):
            ids = np.sort(np.random.default_rng(seed).choice(ids, sample, replace=False))
        x, y = self.train.batch(ids), self.train.labels[ids]
        return {name: build_shared(name, states or {}, seed).fit(x, y) for name in which}, len(ids)

    @staticmethod
    def predict_shared(sets, windows):
        return predict_shared(sets, windows.batch(np.arange(len(windows)))) if sets else {}

    # ---------------------------------------------------------------- personalisation
    def personalise(self, val_raw: dict, combiner="stacking") -> Personalisation:
        """Calibrators, ensemble weights, stacking meta-learner and thresholds, all fitted on
        this hospital's own validation patients."""
        return Personalisation(list(val_raw), combiner).fit(val_raw, self.val.labels, self.val.index[:, 0])
