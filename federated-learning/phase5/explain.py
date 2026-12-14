"""Phase V explainability: tree SHAP and temporal attribution for the networks.

tree_shap(predictor, X_row)       exact TreeSHAP (XGBoost pred_contribs, LightGBM pred_contrib) for
                                  every tree copy, averaged like the predictions, in log-odds; the
                                  259 history features are summed per clinical variable
network_ig(predictor, xb_row)     integrated gradients (32 steps) of each network's logit with
                                  respect to its 16-hour input, baseline = the hospital median with
                                  nothing measured; summed per variable and per hour (temporal map)
patient_factors(...)              the variables that raise or lower this patient's risk now,
                                  combining tree and network attributions by ensemble weight
Attributions describe what moved the model's score. They are not evidence of clinical causation."""
from __future__ import annotations

import numpy as np
import torch

from fedsepsis.config import FEATURES

NAMES = {"HR": "Heart rate", "O2Sat": "SpO₂", "Temp": "Temperature", "SBP": "Systolic BP", "MAP": "Mean arterial pressure",
         "DBP": "Diastolic BP", "Resp": "Respiratory rate", "EtCO2": "End-tidal CO₂", "FiO2": "FiO₂", "WBC": "White cell count",
         "Lactate": "Lactate", "Creatinine": "Creatinine", "BUN": "Urea (BUN)", "Platelets": "Platelets", "HospAdmTime": "Hospital-to-ICU time",
         "Bilirubin_total": "Bilirubin", "Glucose": "Glucose", "Hct": "Haematocrit", "Hgb": "Haemoglobin", "pH": "pH", "Age": "Age",
         "time_in_icu": "Time in ICU", "shock_index": "Shock index (HR/SBP)", "qsofa_sirs": "qSOFA / SIRS criteria"}


SPECIAL = {"ICULOS": "time_in_icu", "hours_available": "time_in_icu", "shock_index": "shock_index",
           "qsofa_partial": "qsofa_sirs", "sirs_partial": "qsofa_sirs"}


def variable_of(feature: str) -> str:
    """Map a history-feature name (prefix_VARIABLE, e.g. mean6_HR, since_Lactate) to its variable."""
    if feature in SPECIAL:
        return SPECIAL[feature]
    best = ""
    for v in FEATURES:
        if (feature == v or feature.endswith("_" + v)) and len(v) > len(best):
            best = v
    return best or "other"


def variables_of(feature: str) -> list[str]:
    """Variables a feature describes; a vital-sign pair feature (sig6_levy_HR_SBP) belongs to both."""
    if feature.startswith("sig") and feature.count("_") == 3:
        return feature.split("_")[2:]
    return [variable_of(feature)]


def tree_shap(pred, X_row):
    """Per-variable SHAP (log-odds) for each tree member, averaged over its copies.
    A pair feature's contribution is split equally between its two vital signs (the total is unchanged)."""
    import xgboost as xgb
    names = pred.feature_names
    out = {}
    for k, t in pred.trees.items():
        Xt = pred.tree_input(t, X_row)
        acc = np.zeros(Xt.shape[1] + 1); tot = 0
        for ms, w in zip(t["models"], t["train_rows"]):
            for m in ms:
                if hasattr(m, "get_booster"):
                    c = m.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)[0]
                else:
                    c = m.predict(Xt, pred_contrib=True)[0]
                acc += c * w / len(ms)
            tot += w
        acc /= tot
        per = {}
        for f, v in zip(names, acc[:-1]):
            vs = variables_of(f)
            for var in vs:
                per[var] = per.get(var, 0.0) + float(v) / len(vs)
        out[k] = per
    return out


def network_ig(pred, xb_row, steps=32):
    """Integrated gradients per network: per-variable totals and an hour x variable map."""
    nf = len(FEATURES)
    x = xb_row.clone().float()
    base = x.clone()
    med = torch.from_numpy(((pred.prep.median - pred.prep.mean) / pred.prep.std).astype(np.float32))
    real = base[:, :, 2 * nf + 1] < 0.5                                   # not padding
    base[:, :, :nf] = torch.where(real[..., None], med.expand_as(base[:, :, :nf]), base[:, :, :nf])
    base[:, :, nf:2 * nf] = 0.0                                           # nothing measured
    out = {}
    for k, (_, net) in pred.nets.items():
        alphas = torch.linspace(1 / steps, 1, steps)[:, None, None]
        path = (base + alphas * (x - base)).requires_grad_(True)
        net(path).sum().backward()
        attr = ((x - base) * path.grad.mean(0, keepdim=True))[0].detach().numpy()   # (16, channels)
        per_var = attr[:, :nf] + attr[:, nf:2 * nf]                                   # value + measured flag
        out[k] = {"per_variable": {FEATURES[j]: float(per_var[:, j].sum()) for j in range(nf)},
                  "per_hour": per_var.sum(1).tolist(), "time_in_icu": float(attr[:, 2 * nf].sum())}
    return out


def patient_factors(pred, hospital, X_row, xb_row, top=6):
    """Combine tree SHAP and network IG (each scaled to unit total) by the hospital's ensemble weights."""
    e = pred.ens[hospital]; w = dict(zip(e["members"], np.asarray(e["weights"], float)))
    shap = tree_shap(pred, X_row); ig = network_ig(pred, xb_row)
    comb = {}
    for k, per in list(shap.items()) + [(k, v["per_variable"]) for k, v in ig.items()]:
        tot = sum(abs(x) for x in per.values()) or 1.0
        for var, v in per.items():
            comb[var] = comb.get(var, 0.0) + w.get(k, 0.0) * v / tot
    rows = [{"variable": v, "name": NAMES.get(v, v), "score": round(s, 4), "effect": "raises risk" if s > 0 else "lowers risk"}
            for v, s in comb.items() if v not in ("other",) and abs(s) > 1e-4]
    rows.sort(key=lambda r: -abs(r["score"]))
    temporal = {k: v["per_hour"] for k, v in ig.items()}
    return {"factors": rows[:top], "tree_shap": shap, "network_temporal": temporal,
            "note": "Attributions show what moved the model's score; they are not evidence of clinical cause."}
