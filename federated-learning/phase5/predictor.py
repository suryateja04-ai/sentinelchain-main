"""Phase V prediction engine: scores every ICU hour of a patient with a verified model bundle.

BundlePredictor(bundle) loads a Phase-III, Phase-IV or Phase-VI bundle (trees, federated networks,
preprocessor, per-hospital calibrators, weights, thresholds) and returns, for each hour:
  risk               calibrated ensemble probability
  members            each member's calibrated probability
  uncertainty        spread of the members' calibrated probabilities (weighted SD) and a label
  data_sufficiency   hours of history, vital signs observed in the last 6 h, lab values so far,
                     and warnings. Insufficient data is NEVER reported as evidence of safety.
Only rows up to each hour are used (the record is truncated before features are built)."""
from __future__ import annotations

import json
import os

import joblib
import numpy as np
import torch

from fedsepsis import models as M
from fedsepsis.config import FEATURES
from fedsepsis.data import Patient
from fedsepsis.features import history_features
from fedsepsis.fedstats import Preprocessor
from phase3 import variable  # noqa: F401  (registers the hour-1 networks)
from phase3.variable import VarWindowSet

VITALS = FEATURES[:7]
LABS = FEATURES[8:34]
MIN_HISTORY_H = 6
PHASE3_MAP = {"xgb_ensemble5": "trees_xgb_ensemble5.joblib", "lightgbm": "trees_lightgbm.joblib"}


class BundlePredictor:
    def __init__(self, bundle: str):
        self.dir = bundle
        self.cfg = json.load(open(os.path.join(bundle, "config.json")))
        self.version = self.cfg["version"]
        files = self.cfg.get("tree_files", PHASE3_MAP)
        self.trees = {k: joblib.load(os.path.join(bundle, f)) for k, f in files.items()}
        self.nets = {}
        for k, arch in self.cfg["member_models"].items():
            net = M.build(arch); net.load_state_dict(torch.load(os.path.join(bundle, f"{k}.pt"))); net.eval()
            self.nets[k] = (arch, net)
        self.prep = Preprocessor.from_dict(json.load(open(os.path.join(bundle, "preprocessor.json"))))
        self.ens = {h: joblib.load(os.path.join(bundle, f"ensemble_{h}.joblib")) for h in "AB"}
        self.thr = {h: self.cfg["thresholds"][h]["fa_15"] for h in "AB"}
        self.feature_names = self.cfg.get("tree_features")
        self.uses_signature = any(t.get("signature") for t in self.trees.values())

    # ---------------------------------------------------------------- inputs
    def tree_matrix(self, x, iculos):
        """History features (and, for Phase-VI bundles, the vital-sign signature features) for every hour."""
        f, names = history_features(x, iculos)
        X = np.concatenate([f, (np.arange(len(x)) + 1)[:, None]], 1).astype(np.float32)
        if self.uses_signature:
            from phase6.signature import signature_features, signature_names
            X = np.concatenate([X, signature_features(x)], 1)
            names = names + ["hours_available"] + signature_names()
        else:
            names = names + ["hours_available"]
        if self.feature_names is None:
            self.feature_names = names
        return X

    @staticmethod
    def tree_input(t, X):
        """What a tree member reads: federated trees use the hospitals' shared bin edges."""
        if "edges" in t:
            from phase6.fed_trees import apply_bins
            return apply_bins(X, t["edges"])
        return X

    def windows(self, x, iculos):
        w = VarWindowSet([Patient("p", x, np.zeros(len(x), np.int8), iculos)], 16); w.prepare(self.prep)
        return w

    # ---------------------------------------------------------------- scoring
    def raw_scores(self, x, iculos=None):
        x = np.asarray(x, np.float32)
        iculos = np.arange(1, len(x) + 1, dtype=np.float32) if iculos is None else np.asarray(iculos, np.float32)
        X = self.tree_matrix(x, iculos)
        raw = {}
        for k, t in self.trees.items():
            Xt = self.tree_input(t, X)
            raw[k] = sum(np.mean([m.predict_proba(Xt)[:, 1] for m in ms], 0) * w for ms, w in zip(t["models"], t["train_rows"])) / sum(t["train_rows"])
        w = self.windows(x, iculos)
        xb = torch.from_numpy(w.batch(np.arange(len(w))))
        with torch.no_grad():
            for k, (_, net) in self.nets.items():
                raw[k] = torch.sigmoid(net(xb)).numpy()
        return raw, X, xb

    def predict(self, x, hospital, iculos=None):
        """Hourly risk for every row of the record (row t uses rows 0..t only)."""
        raw, X, xb = self.raw_scores(x, iculos)
        e = self.ens[hospital]
        cal = np.stack([e["calibrators"][m].predict(raw[m]) for m in e["members"]], 1)
        w = np.asarray(e["weights"], float)
        risk = cal @ w
        sd = np.sqrt(((cal - risk[:, None]) ** 2) @ w)
        return {"risk": risk, "members": dict(zip(e["members"], cal.T)), "uncertainty_sd": sd, "threshold": self.thr[hospital],
                "raw": raw, "X": X, "xb": xb}


def data_sufficiency(x, t):
    """Data available at hour t (0-based). Warnings say what is missing; they never imply safety."""
    x = np.asarray(x, np.float32)[:t + 1]
    vit6 = float((~np.isnan(x[-6:, [FEATURES.index(v) for v in VITALS]])).mean())
    labs = int((~np.isnan(x[:, [FEATURES.index(v) for v in LABS]])).sum())
    key = {k: bool((~np.isnan(x[:, FEATURES.index(k)])).any()) for k in ("Lactate", "WBC", "Creatinine", "Platelets")}
    warn = []
    if t + 1 < MIN_HISTORY_H:
        warn.append(f"Only {t + 1} h of ICU data – the risk estimate is less reliable early in the stay.")
    if vit6 < 0.5:
        warn.append("Fewer than half of the vital signs were recorded in the last 6 h.")
    if labs == 0:
        warn.append("No laboratory values yet.")
    missing_key = [k for k, v in key.items() if not v]
    if missing_key:
        warn.append("Not yet measured: " + ", ".join(missing_key) + ".")
    insufficient = (t + 1 < MIN_HISTORY_H) or vit6 < 0.5 or labs == 0
    if insufficient:
        warn.append("Insufficient data: a low risk score is NOT evidence that the patient is safe.")
    return {"hours_available": t + 1, "vitals_observed_last_6h": round(vit6, 3), "lab_values_so_far": labs,
            "key_labs_measured": key, "insufficient": insufficient, "warnings": warn}


def uncertainty_label(sd, risk, thr):
    """'high' when the members disagree across the threshold or their spread is large relative to it."""
    if sd >= thr or (risk - 2 * sd < thr <= risk + 2 * sd and sd >= 0.25 * thr):
        return "high"
    return "medium" if sd >= 0.4 * thr else "low"
