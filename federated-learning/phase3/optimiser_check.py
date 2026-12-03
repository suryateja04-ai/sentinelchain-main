"""Requirement 8: did the Phase-II SLSQP ensemble weights converge?

    python -m phase3.optimiser_check --artifacts <fedprox artifact folder> --scores <Phase-II npz folder> --out <json>

Re-runs exactly the Phase-II call (combine.Personalisation: SLSQP, default tolerance, equal start)
on each hospital's calibrated validation scores, then a tightly converged optimisation
(scaled objective, ftol 1e-12) from 20 random starts, and compares weights and log-loss."""
from __future__ import annotations

import argparse
import json
import os

import joblib
import numpy as np
from scipy.optimize import minimize

from fedsepsis.metrics import log_loss

MODELS = ["mb_tcn", "cnn_rnn", "event_lstm", "lstm", "transformer", "xgb_ensemble5", "lstm_deep_gbm", "lightgbm"]


def main():
    ap = argparse.ArgumentParser()
    for k in ("--artifacts", "--scores", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    out = {}
    cons = ({"type": "eq", "fun": lambda w: w.sum() - 1},)
    for h in "AB":
        pers = joblib.load(os.path.join(a.artifacts, f"hospital_{h}", "personalisation.joblib"))
        d = dict(np.load(os.path.join(a.scores, f"{h}_val.npz")))
        y = d["y"]
        P = np.stack([pers.calibrators[m].predict(d[f"raw_{m}"]) for m in MODELS], 1)
        k = len(MODELS)
        saved = np.array([pers.weights[m] for m in MODELS])
        r0 = minimize(lambda w: log_loss(y, P @ w), np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k, constraints=cons)
        best = None
        rng = np.random.default_rng(0)
        for s in range(20):
            w0 = np.full(k, 1 / k) if s == 0 else rng.dirichlet(np.ones(k))
            r = minimize(lambda w: 1000 * log_loss(y, P @ w), w0, method="SLSQP", bounds=[(0, 1)] * k, constraints=cons,
                         options={"ftol": 1e-12, "maxiter": 1000})
            if best is None or r.fun < best.fun:
                best = r
        wb = np.clip(best.x, 0, None); wb /= wb.sum()
        out[h] = {"phase2_saved_weights": dict(zip(MODELS, saved.round(4).tolist())),
                  "phase2_call_rerun": {"iterations": int(r0.nit), "message": r0.message, "weights": dict(zip(MODELS, r0.x.round(4).tolist()))},
                  "converged_weights": dict(zip(MODELS, wb.round(4).tolist())),
                  "log_loss_saved": log_loss(y, P @ (saved / saved.sum())), "log_loss_converged": log_loss(y, P @ wb),
                  "log_loss_equal_weights": log_loss(y, P.mean(1)),
                  "max_weight_difference": float(np.abs(saved / saved.sum() - wb).max())}
        print(h, json.dumps(out[h], default=float), flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
