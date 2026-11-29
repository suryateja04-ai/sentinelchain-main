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
from .features import forward_fill, history_features, iculos_channel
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

    def inputs(self, record: np.ndarray, end: int | None = None, iculos: np.ndarray | None = None) -> dict:
        """record: the patient's raw hourly (T, 39) values with NaN for missing. Builds the inputs
        for the window ending at row `end` (default: the last row), using only rows up to `end`."""
        record = np.asarray(record, np.float32)
        if record.ndim != 2 or record.shape[1] != N_FEATURES:
            raise ValueError(f"expected (T, {N_FEATURES}), got {record.shape}")
        end = len(record) - 1 if end is None else int(end)
        if end < WINDOW - 1 or end >= len(record):
            raise ValueError(f"need {WINDOW} hours ending at row {end}; record has {len(record)} rows")
        past = record[:end + 1]
        icu = np.arange(1, end + 2, dtype=np.float32) if iculos is None else np.asarray(iculos, np.float32)[:end + 1]
        vals = self.prep.transform(forward_fill(past))[-WINDOW:]
        observed = (~np.isnan(past[-WINDOW:])).astype(np.float32)
        xin = np.concatenate([vals, observed, iculos_channel(icu)[-WINDOW:, None]], 1)
        feats = history_features(past, icu)[0][-1]
        return {"window": past[-WINDOW:], "xin": xin, "feats": feats}

    @torch.no_grad()
    def score(self, xin: np.ndarray, feats: np.ndarray) -> dict:
        """xin: (n, 16, 79), feats: (n, n_features). Returns the final probability, the risk
        category and every model's raw and calibrated score, each of length n."""
        xin = np.asarray(xin, np.float32)
        feats = np.asarray(feats, np.float32)
        raw = {n: torch.sigmoid(m(torch.from_numpy(xin))).numpy() for n, m in self.neural.items()}
        raw.update(predict_shared(self.shared_sets, xin, feats))
        p = np.asarray(self.pers.predict(raw), float)
        return {"probability": p, "category": [self.pers.category(v) for v in p],
                "raw": raw, "calibrated": self.pers.calibrated(raw)}

    def predict(self, record: np.ndarray, end: int | None = None, iculos: np.ndarray | None = None) -> dict:
        """One assessment for the window ending at `end`, with the audit fields."""
        inp = self.inputs(record, end, iculos)
        s = self.score(inp["xin"][None], inp["feats"][None])
        p = float(s["probability"][0])
        return {"probability": p, "alert": p >= self.threshold, "risk_category": s["category"][0],
                "raw": {m: float(v[0]) for m, v in s["raw"].items()},
                "calibrated": {m: float(v[0]) for m, v in s["calibrated"].items()},
                "audit": {"hospital_id": self.card["hospital_id"],
                          "model_version": self.card["model_version"],
                          "trained_on": self.card["trained_on"],
                          "input_sha256": window_sha256(inp["window"]), "combiner": self.combiner,
                          "threshold": self.threshold, "threshold_high": self.threshold_high,
                          "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")}}
