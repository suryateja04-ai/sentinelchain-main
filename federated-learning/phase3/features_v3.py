"""Phase-III Step 5: additional causal features for the tree models (feature groups for ablation).

Every feature at hour t uses rows 0..t only (tests/test_phase3.py checks this by truncation).
A value that was never measured stays NaN (LightGBM / XGBoost route NaN separately); it is never
treated as a normal measurement. Groups:

  slope      6 h and 12 h least-squares slopes of the 7 vital signs (carried-forward values)
  baseline   change of each vital sign from the patient's own early-stay baseline (mean of the
             first 6 ICU hours, or of the hours so far), change of key labs from their first value
  clinical   shock-index max/change, qSOFA/SIRS components with missingness kept, hours in the
             last 12 h meeting each criterion, MAP < 65, SpO2 < 92
  labtraj    24 h max/min of key labs (measured values only) and rate of change per hour between
             the last two measurements
  frequency  vital / lab measurements in the last 6 h and 24 h, distinct labs in the last 24 h,
             hours since any lab"""
from __future__ import annotations

import numpy as np
import pandas as pd

from fedsepsis.config import FEATURES

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
LABS = FEATURES[8:34]
KEY_LABS = ["Lactate", "WBC", "Creatinine", "Platelets", "Bilirubin_total", "BUN"]
GROUPS = ("slope", "baseline", "clinical", "labtraj", "frequency")


def _slope(s: pd.Series, w: int) -> pd.Series:
    t = pd.Series(np.arange(len(s), dtype=float), index=s.index)
    cov = s.rolling(w, min_periods=3).cov(t)
    var = t.where(s.notna()).rolling(w, min_periods=3).var()
    return cov / var


def _hours_true(cond: pd.Series, known: pd.Series, w: int) -> pd.Series:
    """Hours in the last w meeting a criterion; NaN until the signal has been measured once."""
    return cond.astype(float).where(known).rolling(w, min_periods=1).sum()


def extra_features(x: np.ndarray) -> tuple[np.ndarray, list[str], list[str]]:
    """x: raw (T, 39) values. Returns (T, n) features, their names and each one's group."""
    df = pd.DataFrame(np.asarray(x, np.float32), columns=FEATURES)
    ff = df.ffill()
    T = len(df)
    out, grp = {}, {}

    def add(name, values, group):
        out[name] = np.asarray(values, np.float32); grp[name] = group

    for c in VITALS:
        for w in (6, 12):
            add(f"slope{w}_{c}", _slope(ff[c], w), "slope")
    first6 = ff.iloc[:6].expanding(min_periods=1).mean().reindex(range(T)).ffill()
    for c in VITALS:
        add(f"from_baseline_{c}", ff[c] - first6[c], "baseline")
    for c in ["Lactate", "WBC", "Creatinine", "Platelets"]:
        first = df[c].where(df[c].notna()).bfill().iloc[0] if df[c].notna().any() else np.nan
        known = df[c].notna().cummax()
        add(f"from_first_{c}", (ff[c] - first).where(known), "baseline")

    si = ff["HR"] / ff["SBP"]
    add("si_max6", si.rolling(6, min_periods=1).max(), "clinical")
    add("si_change6", si - si.shift(6), "clinical")
    known = {c: df[c].notna().cummax() for c in ("Resp", "SBP", "HR", "Temp", "WBC", "MAP", "O2Sat")}
    crit = {"resp22": (ff["Resp"] >= 22, "Resp"), "sbp100": (ff["SBP"] <= 100, "SBP"), "hr90": (ff["HR"] > 90, "HR"),
            "temp_abn": ((ff["Temp"] > 38) | (ff["Temp"] < 36), "Temp"), "resp20": (ff["Resp"] > 20, "Resp"),
            "wbc_abn": ((ff["WBC"] > 12) | (ff["WBC"] < 4), "WBC"), "map65": (ff["MAP"] < 65, "MAP"),
            "spo2_92": (ff["O2Sat"] < 92, "O2Sat")}
    for k, (cond, c) in crit.items():
        add(f"now_{k}", cond.astype(float).where(known[c]), "clinical")
        add(f"hours12_{k}", _hours_true(cond, known[c], 12), "clinical")
    n_known = sum(known[c].astype(float) for c in ("Resp", "SBP"))
    add("qsofa_known_components", n_known, "clinical")

    for c in KEY_LABS:
        meas = df[c]
        add(f"max24_{c}", meas.rolling(24, min_periods=1).max(), "labtraj")
        add(f"min24_{c}", meas.rolling(24, min_periods=1).min(), "labtraj")
        m = meas.dropna()
        if len(m) >= 2:
            pos = pd.Series(m.index.to_numpy(dtype=float), index=m.index)
            rate = (m - m.shift(1)) / (pos - pos.shift(1))
            add(f"rate_last2_{c}", rate.reindex(range(T)).ffill(), "labtraj")
        else:
            add(f"rate_last2_{c}", np.full(T, np.nan), "labtraj")

    vit_n = df[VITALS].notna().sum(axis=1).astype(float)
    lab_n = df[LABS].notna().sum(axis=1).astype(float)
    add("vital_meas_6h", vit_n.rolling(6, min_periods=1).sum(), "frequency")
    add("lab_meas_6h", lab_n.rolling(6, min_periods=1).sum(), "frequency")
    add("lab_meas_24h", lab_n.rolling(24, min_periods=1).sum(), "frequency")
    add("distinct_labs_24h", df[LABS].notna().astype(float).rolling(24, min_periods=1).max().sum(axis=1), "frequency")
    any_lab = lab_n > 0
    last = pd.Series(np.where(any_lab, np.arange(T), np.nan)).ffill()
    add("hours_since_any_lab", np.arange(T) - last, "frequency")

    names = list(out)
    return np.column_stack([out[n] for n in names]).astype(np.float32), names, [grp[n] for n in names]
