"""Loading a hospital unit's deployed models and scoring windows with them."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import os

import joblib
import numpy as np
import torch

from . import models as M
from .config import N_FEATURES, WINDOW
from .fedstats import Preprocessor
from .shared import predict_shared


def window_sha256(window: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(window, np.float32).tobytes()).hexdigest()


class HospitalPredictor:
    def __init__(self, folder):
        with open(os.path.join(folder, "model_card.json")) as f:
            self.card = json.load(f)
        with open(os.path.join(folder, "preprocessor.json")) as f:
            self.prep = Preprocessor.from_dict(json.load(f))
        self.neural = {}
        for name in self.card["neural_models"]:
            m = M.build(name)
            m.load_state_dict(torch.load(os.path.join(folder, f"{name}.pt"), map_location="cpu"))
            self.neural[name] = m.eval()
        shared = os.path.join(folder, "shared_models.joblib")
        self.shared_sets = joblib.load(shared) if os.path.exists(shared) else []
        self.pers = joblib.load(os.path.join(folder, "personalisation.joblib"))
        self.weights = self.pers.weights
        self.threshold = self.pers.threshold
        self.threshold_high = self.pers.threshold_high
        self.combiner = self.pers.combiner

    @torch.no_grad()
    def score_batch(self, windows: np.ndarray) -> dict:
        """windows: raw (n, 16, 39) with NaN for missing. Returns the final probability, the
        risk category and every model's raw and calibrated score, each of length n."""
        windows = np.asarray(windows, np.float32)
        if windows.ndim != 3 or windows.shape[1:] != (WINDOW, N_FEATURES):
            raise ValueError(f"expected (n, {WINDOW}, {N_FEATURES}), got {windows.shape}")
        x = self.prep.transform(windows)
        xm = np.concatenate([x, (~np.isnan(windows)).astype(np.float32)], 2)
        raw = {n: torch.sigmoid(m(torch.from_numpy(xm if M.uses_mask(m) else x))).numpy()
               for n, m in self.neural.items()}
        raw.update(predict_shared(self.shared_sets, x))
        p = np.asarray(self.pers.predict(raw), float)
        return {"probability": p, "category": [self.pers.category(v) for v in p],
                "raw": raw, "calibrated": self.pers.calibrated(raw)}

    def predict(self, window: np.ndarray) -> dict:
        """One raw (16, 39) window, with the audit fields."""
        s = self.score_batch(np.asarray(window, np.float32)[None])
        p = float(s["probability"][0])
        return {"probability": p, "alert": p >= self.threshold, "risk_category": s["category"][0],
                "raw": {m: float(v[0]) for m, v in s["raw"].items()},
                "calibrated": {m: float(v[0]) for m, v in s["calibrated"].items()},
                "audit": {"hospital_id": self.card["hospital_id"],
                          "model_version": self.card["model_version"],
                          "trained_on": self.card["trained_on"],
                          "input_sha256": window_sha256(window), "combiner": self.combiner,
                          "threshold": self.threshold, "threshold_high": self.threshold_high,
                          "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}}
