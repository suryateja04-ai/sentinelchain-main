"""Phase IV Step 5: ensemble optimisation objectives and dynamic weighting (validation, no retraining).

    python -m phase4.ens_study --trees <step-5> --neural <step-6> --out <json> [--extra name=path.npz ...]

Each strategy is cross-fitted exactly like the baseline (patient-grouped 5-fold on validation:
isotonic calibrators and weights fitted on 4/5, applied to 1/5); thresholds are then read off the
out-of-fold scores per hospital and evaluated with phase4.evalx (DET@FA15, DET6, DET12W, utility),
paired against the log-loss baseline.

Strategies
  logloss      the Phase-III objective (SLSQP on log-loss)                     – baseline
  det / det6 / utility / auprc   weights maximising that quantity on the fitting folds (Dirichlet
               random search, 400 candidates + the log-loss solution), false alerts fixed at 15%
  constrained  maximise DET6 among weightings whose DET is within 1 point of the best DET
  dynamic      separate log-loss weights for ICU hours 1-12, 13-24 and > 24 (history available)
  single / subsets: LightGBM, XGBoost x5, trees only, networks only (log-loss weights)"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import average_precision_score, log_loss
from sklearn.model_selection import GroupKFold

from phase3.utility import B1, B2, B3, DT_LATE, DT_OPTIMAL, M1, M2, M3, U_FP

from .common import MEMBERS, val_raw
from .evalx import evaluate_plus, paired, strip

BANDS = ((0, 11), (12, 23), (24, 10 ** 6))


def rows_meta(d):
    pid, y, t = d["pid"], d["y"].astype(int), d["hour"]
    bounds = np.flatnonzero(np.r_[True, pid[1:] != pid[:-1], True])
    sep = np.zeros(len(y), bool); onset = np.full(len(y), 10 ** 6)
    pat = np.zeros(len(y), int)
    for i, (a, b) in enumerate(zip(bounds[:-1], bounds[1:])):
        pat[a:b] = i
        if y[a:b].any():
            sep[a:b] = True; onset[a:b] = int(np.argmax(y[a:b])) + 6
    rel = t - onset
    early = rel <= DT_OPTIMAL
    u_tp = np.where(early, np.maximum(M1 * rel + B1, U_FP), M2 * rel + B2)
    u_fn = np.where(early, 0.0, M3 * rel + B3)
    live = rel <= DT_LATE
    ua = np.where(sep, np.where(live, u_tp, 0.0), U_FP); un = np.where(sep, np.where(live, u_fn, 0.0), 0.0)
    return {"sep": sep, "rel": rel, "pat": pat, "ua": ua, "un": un}


def objective_value(p, m, idx, kind):
    """Patient-level objective on rows idx (whole patients) at the FA-15 threshold."""
    pat = m["pat"][idx]; sep = m["sep"][idx]; rel = m["rel"][idx]; pp = p
    u, first = np.unique(pat, return_index=True)
    mx_all = np.maximum.reduceat(pp, first)
    sep_p = sep[first]
    T = np.quantile(mx_all[~sep_p], 0.85) + 1e-12
    if kind == "auprc":
        return average_precision_score(m["y"][idx], pp)
    if kind in ("det", "det6"):
        lim = 0 if kind == "det" else -5
        pre = np.where(rel < lim, pp, -np.inf)
        mx_pre = np.maximum.reduceat(pre, first)
        return float((mx_pre[sep_p] >= T).mean())
    if kind == "utility":
        a = pp >= T
        obs = np.where(a, m["ua"][idx], m["un"][idx]).sum()
        none = m["un"][idx].sum(); best = m["best"]
        return float((obs - none))                       # monotone in normalised utility for fixed rows
    raise ValueError(kind)


class Ens:
    def __init__(self, members, objective="logloss", dynamic=False, seed=0):
        self.members, self.obj, self.dynamic, self.seed = members, objective, dynamic, seed

    def _cal(self, d, idx):
        y = d["y"][idx]
        self.cal = {k: IsotonicRegression(out_of_bounds="clip", y_min=0, y_max=1).fit(d[f"raw_{k}"][idx], y) for k in self.members}

    def P(self, d, idx):
        return np.stack([self.cal[k].predict(d[f"raw_{k}"][idx]) for k in self.members], 1)

    def _ll(self, P, y):
        k = P.shape[1]
        if k == 1:
            return np.ones(1)
        r = minimize(lambda w: 1000 * log_loss(y, np.clip(P @ w, 1e-7, 1 - 1e-7)), np.full(k, 1 / k), method="SLSQP", bounds=[(0, 1)] * k,
                     constraints=({"type": "eq", "fun": lambda w: w.sum() - 1},), options={"ftol": 1e-12, "maxiter": 500})
        w = np.clip(r.x, 0, None); return w / w.sum()

    def fit(self, d, idx):
        self._cal(d, idx)
        P = self.P(d, idx); y = d["y"][idx]
        if self.dynamic:
            hr = d["hour"][idx]
            self.w = [self._ll(P[(hr >= a) & (hr <= b)], y[(hr >= a) & (hr <= b)]) for a, b in BANDS]
            return self
        w0 = self._ll(P, y)
        if self.obj == "logloss":
            self.w = w0; return self
        rng = np.random.default_rng(self.seed)
        cands = [w0, np.full(len(self.members), 1 / len(self.members))] + list(rng.dirichlet(np.ones(len(self.members)), 400))
        m = d["_meta"]
        if self.obj == "constrained":
            dets = [objective_value(P @ w, m, idx, "det") for w in cands]
            top = max(dets)
            ok = [w for w, v in zip(cands, dets) if v >= top - 0.01]
            self.w = max(ok, key=lambda w: objective_value(P @ w, m, idx, "det6")); return self
        self.w = max(cands, key=lambda w: objective_value(P @ w, m, idx, self.obj))
        return self

    def predict(self, d, idx):
        P = self.P(d, idx)
        if self.dynamic:
            hr = d["hour"][idx]; out = np.zeros(len(idx))
            for (a, b), w in zip(BANDS, self.w):
                s = (hr >= a) & (hr <= b); out[s] = P[s] @ w
            return out
        return P @ self.w


def cross_fit(make, d, folds=5):
    out = np.zeros(len(d["y"]))
    for tr, te in GroupKFold(n_splits=folds).split(d["y"], d["y"], d["pid"]):
        out[te] = make().fit(d, tr).predict(d, te)
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--trees", "--neural", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--extra", nargs="*", default=[], help="name=path.npz with A,B raw validation scores (same rows)")
    a = ap.parse_args()
    d = val_raw(a.trees, a.neural)
    for e in a.extra:
        n, f = e.split("="); z = np.load(f)
        for h in "AB":
            d[h][f"raw_{n}"] = z[h]
    for h in "AB":
        d[h]["_meta"] = rows_meta(d[h]); d[h]["_meta"]["y"] = d[h]["y"]; d[h]["_meta"]["best"] = None
    cohorts = {h: {k: d[h][k] for k in ("y", "pid", "hour")} for h in "AB"}
    S = {"logloss": lambda: Ens(MEMBERS), "det": lambda: Ens(MEMBERS, "det"), "det6": lambda: Ens(MEMBERS, "det6"),
         "utility": lambda: Ens(MEMBERS, "utility"), "auprc": lambda: Ens(MEMBERS, "auprc"),
         "constrained": lambda: Ens(MEMBERS, "constrained"), "dynamic": lambda: Ens(MEMBERS, dynamic=True),
         "lightgbm_only": lambda: Ens(["lightgbm"]), "xgb5_only": lambda: Ens(["xgb_ensemble5"]),
         "trees_only": lambda: Ens(["xgb_ensemble5", "lightgbm"]), "networks_only": lambda: Ens(["lstm_base", "trf_base"])}
    for e in a.extra:
        n = e.split("=")[0]
        S[f"plus_{n}"] = (lambda n=n: Ens(MEMBERS + [n]))
        S[f"swap_lgbm_{n}"] = (lambda n=n: Ens(["xgb_ensemble5", n, "lstm_base", "trf_base"]))
    res, base = {}, None
    if os.path.exists(a.out):
        res = json.load(open(a.out))
    for name, make in S.items():
        sc = {h: cross_fit(make, d[h]) for h in "AB"}
        r = evaluate_plus(cohorts, sc)
        if name == "logloss":
            base = r
        res[name] = {**strip(r), "vs_logloss": paired(base, r) if name != "logloss" else None}
        v = res[name]["vs_logloss"]
        print(f"{name:22s} DET {r['det_fa15']:.3f} 6h {r['det6_fa15']:.3f} 12hW {r['det12w_fa15']:.3f} FA {r['fa_rate']:.3f} "
              f"util {r['utility_fa15']:.3f} AUPRC {r['auprc']:.4f} AUROC {r['auroc']:.4f}"
              + (f" | Δdet {v['det_fa15']['mean']:+.3f} [{v['det_fa15']['ci95'][0]:+.3f},{v['det_fa15']['ci95'][1]:+.3f}]"
                 f" Δ6h {v['det6_fa15']['mean']:+.3f} [{v['det6_fa15']['ci95'][0]:+.3f},{v['det6_fa15']['ci95'][1]:+.3f}]" if v else ""), flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
