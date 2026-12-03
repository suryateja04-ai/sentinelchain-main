"""Phase-III Step 7: ensemble comparison on saved base-model scores (no retraining).

    python -m phase3.ensemble --data <PhysioNet folder> --scores <npz folder> --out phase3/results

Every candidate is cross-fitted on the validation patients of each hospital (patient-grouped
5-fold): calibrators, weights and meta-learners never see the patients they score. Selection uses
validation only; the chosen combiner is then refitted on all validation patients and applied to
test once."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold

from fedsepsis.metrics import ece, log_loss

from .common import MODELS, RowTable, combine_tables, load_split, logit, patient_scores

ABBR = {"mb_tcn": "TCN", "cnn_rnn": "CNNRNN", "event_lstm": "EvLSTM", "lstm": "LSTM", "transformer": "TRF",
        "xgb_ensemble5": "XGB5", "lstm_deep_gbm": "LSTM+GBM", "lightgbm": "LGBM"}
# median single-window CPU latency of each model (ms), measured for the portal; lstm_deep_gbm also needs the LSTM
LAT = {"mb_tcn": 1.0, "cnn_rnn": 0.88, "event_lstm": 0.67, "lstm": 0.29, "transformer": 0.58, "xgb_ensemble5": 5.39,
       "lstm_deep_gbm": 2.52 + 0.29, "lightgbm": 1.82}
PREPROCESS_MS = 17.59


class Stack:
    def __init__(self, models, C=1.0):
        self.models, self.C = models, C

    def fit(self, d, idx):
        Z = np.stack([logit(d[f"raw_{m}"][idx]) for m in self.models], 1)
        self.lr = LogisticRegression(C=self.C, max_iter=3000).fit(Z, d["y"][idx]); return self

    def predict(self, d, idx=None):
        idx = slice(None) if idx is None else idx
        return self.lr.predict_proba(np.stack([logit(d[f"raw_{m}"][idx]) for m in self.models], 1))[:, 1]


class Weighted:
    """Isotonic calibration per model + non-negative weights summing to 1 (SLSQP on log-loss)."""

    def __init__(self, models):
        self.models = models

    def fit(self, d, idx):
        y = d["y"][idx]
        self.cal = {m: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(d[f"raw_{m}"][idx], y) for m in self.models}
        P = np.stack([self.cal[m].predict(d[f"raw_{m}"][idx]) for m in self.models], 1)
        k = len(self.models)
        # log-loss differences between weightings are ~1e-4; SLSQP's default ftol (1e-6) stops at the
        # starting point, so the objective is scaled and the tolerance tightened
        r = minimize(lambda w: 1000 * log_loss(y, P @ w), np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                     constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), options={"ftol": 1e-12, "maxiter": 500})
        self.w = np.clip(r.x, 0, None); self.w /= self.w.sum(); return self

    def predict(self, d, idx=None):
        idx = slice(None) if idx is None else idx
        return np.stack([self.cal[m].predict(d[f"raw_{m}"][idx]) for m in self.models], 1) @ self.w


def candidates():
    c = {"stack8 (Phase-II)": lambda: Stack(MODELS),
         "stack8 regularised C=0.01": lambda: Stack(MODELS, 0.01),
         "weighted8 (cross-fitted)": lambda: Weighted(MODELS)}
    subsets = {"XGB5+LGBM": ["xgb_ensemble5", "lightgbm"],
               "XGB5+LGBM+EvLSTM": ["xgb_ensemble5", "lightgbm", "event_lstm"],
               "XGB5+LGBM+EvLSTM+TRF": ["xgb_ensemble5", "lightgbm", "event_lstm", "transformer"]}
    for n, ms in subsets.items():
        c[f"stack {n}"] = (lambda ms=ms: Stack(ms))
        c[f"weighted {n}"] = (lambda ms=ms: Weighted(ms))
    for m in MODELS:
        rest = [x for x in MODELS if x != m]
        c[f"stack8 without {ABBR[m]}"] = (lambda rest=rest: Stack(rest))
    return c


def members(name):
    probe = candidates()[name]()
    return probe.models


def oof(make, d, folds=5):
    out = np.zeros(len(d["y"]))
    for tr, te in GroupKFold(n_splits=folds).split(d["y"], d["y"], d["pid"]):
        out[te] = make().fit(d, tr).predict(d, te)
    return out


def evaluate(tables, ys, ps, grid=None):
    """Validation metrics of one candidate: ranking, calibration and the utility-maximising
    threshold per hospital (with the patient metrics at that threshold)."""
    out = {"auroc": {}, "auprc": {}}
    thr = {}
    for h in "AB":
        out["auroc"][h] = roc_auc_score(ys[h], ps[h]); out["auprc"][h] = average_precision_score(ys[h], ps[h])
        g = np.unique(np.quantile(ps[h], np.linspace(0.3, 0.9995, 400)))
        sw = tables[h].sweep(g)
        i = int(np.argmax(sw["utility"])); thr[h] = float(g[i])
        out[f"fa15_flagged_{h}"] = float(sw["flagged_rate"][sw["false_alert_rate"] <= 0.15].max())
    y = np.concatenate([ys["A"], ys["B"]]); p = np.concatenate([ps["A"], ps["B"]])
    out.update({"pooled_auroc": roc_auc_score(y, p), "pooled_auprc": average_precision_score(y, p),
                "brier": float(np.mean((p - y) ** 2)), "ece": ece(y, p), "thresholds": thr,
                "at_max_utility": combine_tables([tables["A"], tables["B"]], [thr["A"], thr["B"]])})
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--scores", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    val, test, splits = {}, {}, {}
    for h in "AB":
        splits[h], _ = load_split(a.data, h)
        val[h] = dict(np.load(os.path.join(a.scores, f"{h}_val.npz"))); test[h] = dict(np.load(os.path.join(a.scores, f"{h}_test.npz")))
    results, oofs = {}, {}
    for name, make in candidates().items():
        ps = {h: oof(make, val[h]) for h in "AB"}
        tables = {h: RowTable(patient_scores(splits[h]["val"], val[h]["y"], ps[h], val[h]["pid"], val[h]["hour"])) for h in "AB"}
        r = evaluate(tables, {h: val[h]["y"] for h in "AB"}, ps)
        r["members"] = len(make().models); r["latency_ms"] = round(PREPROCESS_MS + sum(LAT[m] for m in make().models), 2)
        results[name] = r; oofs[name] = ps
        mu = r["at_max_utility"]
        print(f"{name:32s} AUROC {r['pooled_auroc']:.4f} AUPRC {r['pooled_auprc']:.4f} ECE {r['ece']:.4f} | U {mu['utility']:.4f} "
              f"sens {mu['sensitivity']:.3f} flag {mu['flagged_rate']:.3f} 6h {mu['flagged_6h_rate']:.3f} FA {mu['false_alert_rate']:.3f} "
              f"| flag@FA15 A {r['fa15_flagged_A']:.3f} B {r['fa15_flagged_B']:.3f} | {r['latency_ms']} ms", flush=True)
    json.dump({"validation_oof": results}, open(os.path.join(a.out, "ensemble_validation.json"), "w"), indent=1, default=float)
    np.savez_compressed(os.path.join(a.out, "ensemble_val_oof.npz"),
                        **{f"{h}|{n}": v[h] for n, v in oofs.items() for h in "AB"})


if __name__ == "__main__":
    main()
