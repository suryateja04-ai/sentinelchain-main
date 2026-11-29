"""Models that hospitals share as trained models instead of averaging weights.

Gradient-boosted trees cannot be averaged weight by weight, so each hospital trains its own
copy on its own data and sends the trained model; the federation's score for a model type is
the average of the hospitals' copies, weighted by their training windows.

Every model here gets two inputs for each window: the neural input (n, 16, 79) and the causal
history features at the window's last hour (n, n_features), see features.py.

  xgb_ensemble5   five-model XGBoost ensemble on the history features: five boosted models
                  with different seeds and row / column subsampling, averaged
  lstm_deep_gbm   LSTM deep feature extraction + boosted ensemble: the hidden state of the
                  federated LSTM plus the history features feed a LightGBM model
  lightgbm        LightGBM on the history features
  xgboost         one XGBoost model on the history features
"""
from __future__ import annotations

import numpy as np
import torch

from . import models as M

DEFAULT_SHARED = ["xgb_ensemble5", "lstm_deep_gbm", "lightgbm"]
ALL_SHARED = ["xgb_ensemble5", "lstm_deep_gbm", "lightgbm", "xgboost"]

# Boosting settings used by this module (fixed in advance; never chosen on test patients).
LGBM = dict(n_estimators=600, learning_rate=0.02, num_leaves=31, min_child_samples=400,
            subsample=0.7, subsample_freq=1, colsample_bytree=0.5, reg_lambda=5.0)
XGB = dict(n_estimators=500, learning_rate=0.03, max_depth=6, min_child_weight=20,
           subsample=0.8, colsample_bytree=0.5, reg_lambda=5.0, tree_method="hist")


def _lgbm(seed, **kw):
    import lightgbm as lgb
    return lgb.LGBMClassifier(**{**LGBM, **kw}, random_state=seed, n_jobs=-1, verbose=-1)


def _xgb(seed, **kw):
    import xgboost as xgb
    return xgb.XGBClassifier(**{**XGB, **kw}, random_state=seed, n_jobs=-1)


class FeatureModel:
    """One boosted model on the history features."""

    def __init__(self, kind, seed=0):
        self.kind, self.seed = kind, seed

    def fit(self, xwin, feats, y):
        self.model = (_lgbm if self.kind == "lightgbm" else _xgb)(self.seed).fit(feats, y)
        return self

    def predict_proba(self, xwin, feats):
        return self.model.predict_proba(feats)[:, 1]


class BaggedXGB:
    """Five XGBoost models, each with its own seed and 80% row / 50% column subsampling."""

    def __init__(self, n_models=5, seed=0):
        self.n_models, self.seed = n_models, seed

    def fit(self, xwin, feats, y):
        self.members = [_xgb(self.seed + k).fit(feats, y) for k in range(self.n_models)]
        return self

    def predict_proba(self, xwin, feats):
        return np.mean([m.predict_proba(feats)[:, 1] for m in self.members], 0)


class LSTMFeatureGBM:
    """LSTM deep features (final hidden state of the federated LSTM) + history features -> LightGBM."""

    def __init__(self, lstm_state, seed=0):
        self.lstm_state = {k: v.detach().cpu() for k, v in lstm_state.items()}
        self.seed = seed

    def __getstate__(self):
        d = dict(self.__dict__)
        d.pop("_net", None)
        return d

    @torch.no_grad()
    def deep(self, xwin):
        if getattr(self, "_net", None) is None:
            net = M.build("lstm")
            net.load_state_dict(self.lstm_state)
            self._net = net.eval()
        out = [self._net.features(torch.from_numpy(np.ascontiguousarray(xwin[s:s + 4096]))).numpy()
               for s in range(0, len(xwin), 4096)]
        return np.concatenate(out) if out else np.zeros((0, 64), np.float32)

    def fit(self, xwin, feats, y):
        self.model = _lgbm(self.seed).fit(np.concatenate([self.deep(xwin), feats], 1), y)
        return self

    def predict_proba(self, xwin, feats):
        return self.model.predict_proba(np.concatenate([self.deep(xwin), feats], 1))[:, 1]


def build_shared(name, states, seed=0):
    if name == "xgb_ensemble5":
        return BaggedXGB(5, seed)
    if name == "lstm_deep_gbm":
        if "lstm" not in states:
            raise ValueError("lstm_deep_gbm needs the federated LSTM; include 'lstm' in the neural models")
        return LSTMFeatureGBM(states["lstm"], seed)
    if name in ("lightgbm", "xgboost"):
        return FeatureModel(name, seed)
    raise ValueError(f"unknown shared model {name}")


def predict_shared(sets, xwin, feats):
    """sets: list of (models dict, n_train) from the hospitals; returns name -> probabilities."""
    if not sets:
        return {}
    total = sum(n for _, n in sets)
    return {name: sum(m[name].predict_proba(xwin, feats) * n for m, n in sets) / total for name in sets[0][0]}
