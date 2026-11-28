"""Models that hospitals share as trained models instead of averaging weights.

Gradient-boosted trees cannot be averaged weight by weight, so each hospital trains its own
copy on its own data and sends the trained model; the federation's score for a model type is
the average of the hospitals' copies, weighted by their training windows.

All models here take preprocessed windows of shape (n, 16, 39).

  xgb_ensemble5   five-model XGBoost ensemble: five boosted models with different seeds and
                  row / column subsampling, averaged
  lstm_deep_gbm   LSTM deep feature extraction + boosted ensemble: the hidden state of the
                  federated LSTM plus the latest hour's values feed a LightGBM model
  lightgbm, xgboost   the Phase-I boosted models on the flattened window (still available)
"""
from __future__ import annotations

import numpy as np
import torch

from . import models as M

DEFAULT_SHARED = ["xgb_ensemble5", "lstm_deep_gbm"]
ALL_SHARED = ["xgb_ensemble5", "lstm_deep_gbm", "lightgbm", "xgboost"]


def _lgbm(spw, seed, **kw):
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=31, scale_pos_weight=spw,
                              random_state=seed, verbose=-1, **kw)


def _xgb(spw, seed, **kw):
    import xgboost as xgb
    return xgb.XGBClassifier(n_estimators=300, learning_rate=0.05, max_depth=6, tree_method="hist",
                             scale_pos_weight=spw, random_state=seed, n_jobs=-1, **kw)


def _spw(y):
    return float((y == 0).sum()) / max(float(y.sum()), 1.0)


class FlatModel:
    """A boosted model on the flattened 16 x 39 window (624 values)."""

    def __init__(self, kind, seed=0):
        self.kind, self.seed = kind, seed

    def fit(self, x, y):
        make = _lgbm if self.kind == "lightgbm" else _xgb
        self.model = make(_spw(y), self.seed).fit(x.reshape(len(x), -1), y)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(x.reshape(len(x), -1))[:, 1]


class BaggedXGB:
    """Five XGBoost models, each with its own seed and 80% row and column subsampling."""

    def __init__(self, n_models=5, seed=0):
        self.n_models, self.seed = n_models, seed

    def fit(self, x, y):
        flat = x.reshape(len(x), -1)
        spw = _spw(y)
        self.members = [_xgb(spw, self.seed + k, subsample=0.8, colsample_bytree=0.8).fit(flat, y)
                        for k in range(self.n_models)]
        return self

    def predict_proba(self, x):
        flat = x.reshape(len(x), -1)
        return np.mean([m.predict_proba(flat)[:, 1] for m in self.members], 0)


class LSTMFeatureGBM:
    """LSTM deep features (final hidden state) plus the latest hour's values -> LightGBM."""

    def __init__(self, lstm_state, seed=0):
        self.lstm_state = {k: v.detach().cpu() for k, v in lstm_state.items()}
        self.seed = seed

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop("_net", None)
        return d

    @torch.no_grad()
    def features(self, x):
        if getattr(self, "_net", None) is None:
            net = M.build("lstm")
            net.load_state_dict(self.lstm_state)
            self._net = net.eval()
        out = [self._net.features(torch.from_numpy(np.ascontiguousarray(x[s:s + 4096]))).numpy()
               for s in range(0, len(x), 4096)]
        h = np.concatenate(out) if out else np.zeros((0, 64), np.float32)
        return np.concatenate([h, x[:, -1, :]], 1)

    def fit(self, x, y):
        self.model = _lgbm(_spw(y), self.seed).fit(self.features(x), y)
        return self

    def predict_proba(self, x):
        return self.model.predict_proba(self.features(x))[:, 1]


def build_shared(name, states, seed=0):
    if name == "xgb_ensemble5":
        return BaggedXGB(5, seed)
    if name == "lstm_deep_gbm":
        if "lstm" not in states:
            raise ValueError("lstm_deep_gbm needs the federated LSTM; include 'lstm' in the neural models")
        return LSTMFeatureGBM(states["lstm"], seed)
    if name in ("lightgbm", "xgboost"):
        return FlatModel(name, seed)
    raise ValueError(f"unknown shared model {name}")


def predict_shared(sets, x):
    """sets: list of (models dict, n_train) from the hospitals; returns name -> probabilities."""
    if not sets:
        return {}
    total = sum(n for _, n in sets)
    return {name: sum(m[name].predict_proba(x) * n for m, n in sets) / total for name in sets[0][0]}
