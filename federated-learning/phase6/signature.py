"""Signature features of the vital signs (Phase VI), shared by training and the live predictor.

Over the last 6 and 12 hours, for HR, O2Sat, Temp, SBP, MAP, DBP and Resp: the increment, the area
above the window start and the time-value Levy area of each vital sign, and the Levy area of every
pair of vital signs (how two signals move together). Row t uses rows 0..t only; a missing value adds
no movement (forward fill). Idea from the PhysioNet 2019 winning entry (Morrill et al.)."""
from __future__ import annotations

import itertools

import numpy as np

from fedsepsis.config import FEATURES

VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp"]
WINDOWS = (6, 12)


def _path(x):
    """Forward-filled vital -> cumulative-increment path starting at 0 (missing values add no movement)."""
    ff = x.copy()
    for t in range(1, len(ff)):
        if np.isnan(ff[t]):
            ff[t] = ff[t - 1]
    d = np.diff(ff, prepend=np.nan); d[np.isnan(d)] = 0.0
    return np.cumsum(d)


def signature_features(x: np.ndarray) -> np.ndarray:
    """x: hours x 39 record. Returns hours x F features; row t uses rows 0..t only."""
    T = len(x)
    P = np.stack([_path(x[:, FEATURES.index(v)].astype(np.float64)) for v in VITALS], 1)    # T x 7
    tt = np.arange(T, dtype=np.float64)
    prev = np.vstack([np.zeros((1, P.shape[1])), P[:-1]])                                    # a_{k-1}
    dP = P - prev
    Cpad = np.vstack([np.zeros((1, P.shape[1])), np.cumsum(P, 0)])                           # Cpad[t] = sum_{j<t} a_j
    out = []
    for L in WINDOWS:
        s = np.maximum(np.arange(T) - L + 1, 0)
        inc = P - P[s]                                                                         # level-1
        area = (Cpad[np.arange(T)] - Cpad[s]) - (np.arange(T) - s)[:, None] * P[s]           # sum_{k=s+1..t} (a_{k-1} - a_s)
        # time-value Levy area: 0.5 * sum[(k-1-s) da_k - (a_{k-1}-a_s)]
        c_t = np.cumsum((tt - 1)[:, None] * dP, 0)                                            # sum (k-1) da_k
        st = c_t - c_t[s] - s[:, None] * (P - P[s])
        levy_t = 0.5 * (st - area)
        feats = [inc, area, levy_t]
        # pairwise Levy areas: 0.5 * sum[(a_{k-1}-a_s) db_k - (b_{k-1}-b_s) da_k]
        pa = []
        for i, j in itertools.combinations(range(P.shape[1]), 2):
            cab = np.cumsum(prev[:, i] * dP[:, j]); cba = np.cumsum(prev[:, j] * dP[:, i])
            sab = cab - cab[s] - P[s, i] * (P[:, j] - P[s, j])
            sba = cba - cba[s] - P[s, j] * (P[:, i] - P[s, i])
            pa.append(0.5 * (sab - sba))
        feats.append(np.stack(pa, 1))
        out.append(np.concatenate(feats, 1))
    return np.concatenate(out, 1).astype(np.float32)


def signature_names():
    n = []
    for L in WINDOWS:
        n += [f"sig{L}_inc_{v}" for v in VITALS] + [f"sig{L}_area_{v}" for v in VITALS] + [f"sig{L}_levy_t_{v}" for v in VITALS]
        n += [f"sig{L}_levy_{VITALS[i]}_{VITALS[j]}" for i, j in itertools.combinations(range(len(VITALS)), 2)]
    return n


def rows_for(patients: dict, pid: np.ndarray, hour: np.ndarray) -> np.ndarray:
    """Signature rows aligned with cache rows (pid, hour)."""
    out = np.empty((len(pid), len(signature_names())), np.float32)
    start = 0
    while start < len(pid):
        p = pid[start]; end = start
        while end < len(pid) and pid[end] == p:
            end += 1
        f = signature_features(patients[p].x)
        out[start:end] = f[hour[start:end]]
        start = end
    return out
