"""Causal history features for the shared (boosted) models.

For hour t only values up to hour t are used. Computed inside each hospital unit; the
features themselves never leave the hospital.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import FEATURES

DYN = FEATURES[:34]                       # vitals + labs change over time
VITALS = FEATURES[:7]                     # EtCO2 is almost never measured
KEY_LABS = ["Lactate", "WBC", "Creatinine", "BUN", "Platelets", "Bilirubin_total", "Glucose", "PTT"]
EXTENDED = True                           # history since ICU admission (version 2)


def forward_fill(x: np.ndarray) -> np.ndarray:
    """Last measured value carried forward within one patient (never backwards)."""
    return pd.DataFrame(x).ffill().to_numpy(dtype=np.float32)


def history_features(x: np.ndarray, iculos: np.ndarray | None = None) -> tuple[np.ndarray, list[str]]:
    """x: raw (T, 39) values with NaN where not measured; returns (T, n_features) and names."""
    x = np.asarray(x, np.float32)
    T = len(x)
    df = pd.DataFrame(x, columns=FEATURES)
    obs = df[DYN].notna()
    ff = df.ffill()
    t = np.arange(T, dtype=np.float32)
    out = {f"ff_{c}": ff[c].to_numpy(np.float32) for c in FEATURES}
    out["ICULOS"] = (np.asarray(iculos, np.float32) if iculos is not None else t + 1)
    for c in DYN:
        o = obs[c].to_numpy()
        last = pd.Series(np.where(o, t, np.nan)).ffill().to_numpy()
        out[f"since_{c}"] = np.where(np.isnan(last), 999.0, t - last).astype(np.float32)
        out[f"cnt_{c}"] = np.cumsum(o).astype(np.float32)
    for c in VITALS:
        s = ff[c]
        for w in (6, 16):
            r = s.rolling(w, min_periods=1)
            out[f"mean{w}_{c}"] = r.mean().to_numpy(np.float32)
            out[f"min{w}_{c}"] = r.min().to_numpy(np.float32)
            out[f"max{w}_{c}"] = r.max().to_numpy(np.float32)
            out[f"std{w}_{c}"] = r.std().to_numpy(np.float32)
        out[f"d6_{c}"] = (s - s.shift(6)).to_numpy(np.float32)
    for c in ["Lactate", "WBC", "Creatinine", "BUN", "Platelets", "Bilirubin_total"]:
        out[f"d_{c}"] = (ff[c] - ff[c].where(obs[c]).ffill().shift(1).ffill()).to_numpy(np.float32)
    if EXTENDED:
        for c in VITALS:
            e = ff[c].expanding(min_periods=1)
            out[f"emean_{c}"] = e.mean().to_numpy(np.float32)
            out[f"emin_{c}"] = e.min().to_numpy(np.float32)
            out[f"emax_{c}"] = e.max().to_numpy(np.float32)
            out[f"dev_{c}"] = (ff[c] - e.mean()).to_numpy(np.float32)
        for c in KEY_LABS:
            e = ff[c].expanding(min_periods=1)
            out[f"emax_{c}"] = e.max().to_numpy(np.float32)
            out[f"emin_{c}"] = e.min().to_numpy(np.float32)
        for c in DYN:
            out[f"rate_{c}"] = (out[f"cnt_{c}"] / (t + 1)).astype(np.float32)
    out["shock_index"] = (ff["HR"] / ff["SBP"]).to_numpy(np.float32)
    out["qsofa_partial"] = ((ff["Resp"] >= 22).astype(np.float32) + (ff["SBP"] <= 100).astype(np.float32)).to_numpy()
    out["sirs_partial"] = (((ff["Temp"] > 38) | (ff["Temp"] < 36)).astype(np.float32)
                           + (ff["HR"] > 90).astype(np.float32) + (ff["Resp"] > 20).astype(np.float32)
                           + ((ff["WBC"] > 12) | (ff["WBC"] < 4)).astype(np.float32)).to_numpy()
    names = list(out)
    return np.column_stack([out[n] for n in names]).astype(np.float32), names


def iculos_channel(iculos: np.ndarray) -> np.ndarray:
    """Time in ICU as a bounded input channel for the neural models."""
    return (np.log1p(np.asarray(iculos, np.float32)) / 6.0).astype(np.float32)
