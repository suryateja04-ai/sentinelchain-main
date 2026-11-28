"""Combining the base models inside one hospital, on that hospital's own validation patients.

stacking (default)  a logistic-regression meta-learner on the base models' log-odds. The base
                    models never trained on the validation patients, so their predictions there
                    are out-of-fold. The meta-learner's own threshold is chosen on out-of-fold
                    meta predictions (patient-grouped 5-fold cross-validation over the
                    validation patients); the final meta-learner is then fitted on all of them.
weighted            the Phase-I combiner: isotonic calibration per model and non-negative
                    weights summing to 1 found with SLSQP on validation log-loss.

Both give a probability. The alert threshold is the best F1 with recall >= 0.50; a stricter
threshold (best F1 with recall >= 0.25) separates the High risk category from Moderate.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

from .metrics import choose_threshold, log_loss, ranking

HIGH_RECALL = 0.25
EPS = 1e-6


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


class Personalisation:
    def __init__(self, names, combiner="stacking"):
        self.names = list(names)
        self.combiner = combiner

    # ------------------------------------------------------------------ fitting
    def fit(self, val_raw: dict, y: np.ndarray, groups: np.ndarray):
        y = np.asarray(y, float)
        self.calibrators = {m: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(val_raw[m], y)
                            for m in self.names}
        # weighted combination of calibrated scores
        P = np.stack([self.calibrators[m].predict(val_raw[m]) for m in self.names], 1)
        res = minimize(lambda w: log_loss(y, P @ w), np.full(len(self.names), 1 / len(self.names)),
                       method="SLSQP", bounds=[(0, 1)] * len(self.names),
                       constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},))
        w = np.clip(res.x, 0, None)
        self.weights = dict(zip(self.names, (w / w.sum()).round(4).tolist()))
        p_weighted = P @ np.array([self.weights[m] for m in self.names])

        # stacking meta-learner on out-of-fold predictions
        Z = self._features(val_raw)
        oof = np.full(len(y), y.mean())
        n_groups = len(np.unique(groups))
        if n_groups >= 2:
            for tr, te in GroupKFold(n_splits=min(5, n_groups)).split(Z, y, groups):
                if len(np.unique(y[tr])) == 2:
                    oof[te] = LogisticRegression(max_iter=2000).fit(Z[tr], y[tr]).predict_proba(Z[te])[:, 1]
                else:
                    oof[te] = y[tr].mean()
        self.meta = LogisticRegression(max_iter=2000).fit(Z, y) if len(np.unique(y)) == 2 else None

        p_sel = oof if self.combiner == "stacking" else p_weighted
        self.threshold = choose_threshold(y, p_sel)
        self.threshold_high = max(choose_threshold(y, p_sel, HIGH_RECALL), self.threshold)
        self.validation = {"stacking_oof": {**ranking(y, oof), "log_loss": log_loss(y, oof)},
                           "weighted": {**ranking(y, p_weighted), "log_loss": log_loss(y, p_weighted)}}
        self.validation_prob = p_sel
        return self

    def _features(self, raw):
        return np.stack([logit(raw[m]) for m in self.names], 1)

    # ------------------------------------------------------------------ use
    def predict(self, raw: dict, combiner: str | None = None) -> np.ndarray:
        combiner = combiner or self.combiner
        if combiner == "stacking":
            if self.meta is None:
                return np.zeros(len(next(iter(raw.values()))))
            return self.meta.predict_proba(self._features(raw))[:, 1]
        return sum(self.calibrators[m].predict(raw[m]) * w for m, w in self.weights.items())

    def calibrated(self, raw: dict) -> dict:
        return {m: self.calibrators[m].predict(raw[m]) for m in self.names}

    def category(self, p: float) -> str:
        if p >= self.threshold_high:
            return "High"
        if p >= self.threshold:
            return "Moderate"
        return "Low"

    def meta_coefficients(self) -> dict:
        if self.meta is None:
            return {}
        return {**dict(zip(self.names, self.meta.coef_[0].round(4).tolist())),
                "intercept": round(float(self.meta.intercept_[0]), 4)}

    def summary(self) -> dict:
        return {"combiner": self.combiner, "threshold": self.threshold, "threshold_high": self.threshold_high,
                "risk_categories": {"Low": f"< {self.threshold:.4f}",
                                    "Moderate": f"{self.threshold:.4f} to < {self.threshold_high:.4f} (alert)",
                                    "High": f">= {self.threshold_high:.4f} (alert)"},
                "ensemble_weights": self.weights, "meta_coefficients": self.meta_coefficients(),
                "validation": self.validation}
