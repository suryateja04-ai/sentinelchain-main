"""Phase-III checks: temporal leakage, label alignment and the PhysioNet utility score."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsepsis.config import FEATURES, LABEL_LEAD_HOURS, WINDOW  # noqa: E402
from fedsepsis.data import Patient, WindowSet, split_patients  # noqa: E402
from fedsepsis.features import forward_fill, history_features  # noqa: E402
from fedsepsis.fedstats import Preprocessor  # noqa: E402
from phase3.utility import best_and_inaction, normalized_utility, patient_utility  # noqa: E402


def official_utility(labels, predictions, dt_early=-12, dt_optimal=-6, dt_late=3.0, max_u_tp=1, min_u_fn=-2, u_fp=-0.05, u_tn=0):
    """Line-by-line port of compute_prediction_utility from the official 2019 evaluation script."""
    if np.any(labels):
        is_septic = True
        t_sepsis = np.argmax(labels) - dt_optimal
    else:
        is_septic = False
        t_sepsis = float("inf")
    n = len(labels)
    m_1 = float(max_u_tp) / float(dt_optimal - dt_early); b_1 = -m_1 * dt_early
    m_2 = float(-max_u_tp) / float(dt_late - dt_optimal); b_2 = -m_2 * dt_late
    m_3 = float(min_u_fn) / float(dt_late - dt_optimal); b_3 = -m_3 * dt_optimal
    u = np.zeros(n)
    for t in range(n):
        if t <= t_sepsis + dt_late:
            if is_septic and predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = max(m_1 * (t - t_sepsis) + b_1, u_fp)
                elif t <= t_sepsis + dt_late:
                    u[t] = m_2 * (t - t_sepsis) + b_2
            elif not is_septic and predictions[t]:
                u[t] = u_fp
            elif is_septic and not predictions[t]:
                if t <= t_sepsis + dt_optimal:
                    u[t] = 0
                elif t <= t_sepsis + dt_late:
                    u[t] = m_3 * (t - t_sepsis) + b_3
            elif not is_septic and not predictions[t]:
                u[t] = u_tn
    return np.sum(u)


def random_patient(rng, septic, n=None, first=None):
    n = n or int(rng.integers(8, 120))
    y = np.zeros(n, int)
    if septic:
        f = int(rng.integers(0, n)) if first is None else first
        y[f:] = 1
    return y


def test_utility_matches_official_loop():
    rng = np.random.default_rng(0)
    for k in range(400):
        y = random_patient(rng, septic=k % 2 == 0, first=0 if k % 10 == 0 else None)
        pred = rng.random(len(y)) < rng.random()
        assert patient_utility(y, pred) == pytest.approx(official_utility(y, pred), abs=1e-9)


def test_normalised_utility_bounds():
    rng = np.random.default_rng(1)
    ys = [random_patient(rng, septic=k % 3 == 0) for k in range(60)]
    best, none = zip(*[best_and_inaction(y) for y in ys])
    best_pred = []
    for y in ys:
        b = np.zeros(len(y), bool)
        if y.any():
            ts = int(np.argmax(y) + 6)
            b[max(0, ts - 12):min(ts + 4, len(y))] = True
        best_pred.append(b)
    assert normalized_utility([patient_utility(y, b) for y, b in zip(ys, best_pred)], best, none) == pytest.approx(1.0)
    assert normalized_utility([patient_utility(y, np.zeros(len(y), bool)) for y in ys], best, none) == pytest.approx(0.0)


def _patient(rng, n=60):
    x = rng.normal(80, 10, size=(n, len(FEATURES))).astype(np.float32)
    x[rng.random(x.shape) < 0.6] = np.nan
    return x


def test_history_features_use_no_future_rows():
    rng = np.random.default_rng(2)
    x = _patient(rng)
    full, names = history_features(x)
    for t in (0, 5, 15, 30, 59):
        part, _ = history_features(x[:t + 1])
        np.testing.assert_allclose(full[t], part[t], rtol=1e-5, atol=1e-5, err_msg=f"row {t}")


def test_forward_fill_is_causal():
    rng = np.random.default_rng(3)
    x = _patient(rng)
    ff = forward_fill(x)
    for t in (0, 10, 40):
        np.testing.assert_array_equal(ff[:t + 1], forward_fill(x[:t + 1]))


def test_window_input_ignores_later_hours_and_label_is_last_hour():
    rng = np.random.default_rng(4)
    x = _patient(rng, 40)
    y = np.zeros(40, np.int8); y[30:] = 1
    prep = Preprocessor(np.zeros(len(FEATURES)), np.zeros(len(FEATURES)), np.ones(len(FEATURES)))
    a = WindowSet([Patient("p1", x.copy(), y, np.arange(1, 41, dtype=np.float32))]); a.prepare(prep)
    x2 = x.copy(); x2[25:] = 999.0
    b = WindowSet([Patient("p1", x2, y, np.arange(1, 41, dtype=np.float32))]); b.prepare(prep)
    end = 24
    i = int(np.flatnonzero(a.index[:, 1] == end)[0])
    np.testing.assert_array_equal(a.batch(np.array([i])), b.batch(np.array([i])))
    np.testing.assert_array_equal(a.features(np.array([i])), b.features(np.array([i])))
    assert a.labels[i] == y[end]
    assert a.index[0, 1] == WINDOW - 1                       # first window ends at row 15


def test_split_is_patient_level_and_reproducible():
    pats = [Patient(f"p{i:04d}", np.zeros((20, len(FEATURES)), np.float32), np.zeros(20, np.int8), None) for i in range(500)]
    s1, s2 = split_patients(pats), split_patients(pats)
    ids = [{p.pid for p in part} for part in s1]
    assert not (ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2])
    assert sum(map(len, ids)) == 500
    assert [p.pid for p in s1[2]] == [p.pid for p in s2[2]]


def test_onset_is_first_label_plus_six():
    y = np.array([0] * 10 + [1] * 8)
    assert int(np.argmax(y)) + LABEL_LEAD_HOURS == 16


# ---------------------------------------------------------------- Step 3: predictions from hour 1
def test_hour1_windows_pad_and_stay_causal():
    import torch
    from phase3.variable import VarWindowSet, N_IN_VAR
    rng = np.random.default_rng(5)
    x = _patient(rng, 20)
    y = np.zeros(20, np.int8); y[12:] = 1
    prep = Preprocessor(np.zeros(len(FEATURES)), np.zeros(len(FEATURES)), np.ones(len(FEATURES)))
    w = VarWindowSet([Patient("p1", x.copy(), y, np.arange(1, 21, dtype=np.float32))], window=8); w.prepare(prep)
    assert len(w) == 20 and w.index[0, 1] == 0                       # first prediction at ICU hour 1
    b = w.batch(np.array([0, 3]))
    assert b.shape == (2, 8, N_IN_VAR)
    assert b[0, :7, -1].sum() == 7 and b[0, 7, -1] == 0              # 7 padding hours, then the first real hour
    assert b[1, :4, -1].sum() == 4 and b[1, 4:, -1].sum() == 0
    assert np.all(b[0, :7, :-1] == 0)                                # padding carries no values or measured flags
    x2 = x.copy(); x2[4:] = 555.0
    w2 = VarWindowSet([Patient("p1", x2, y, np.arange(1, 21, dtype=np.float32))], window=8); w2.prepare(prep)
    np.testing.assert_array_equal(w.batch(np.array([3])), w2.batch(np.array([3])))
    np.testing.assert_array_equal(w.features(np.array([3])), w2.features(np.array([3])))
    assert w.labels[12] == 1 and w.labels[11] == 0


@pytest.mark.parametrize("name", ["event_lstm_w8", "transformer_w8"])
def test_hour1_models_ignore_padding_content(name):
    import torch
    from fedsepsis import models as M
    import phase3.variable  # noqa: F401
    torch.manual_seed(0)
    m = M.build(name).eval()
    x = torch.randn(3, 8, 80)
    x[:, :, 39:78] = (torch.rand(3, 8, 39) < 0.3).float()           # measured flags are 0/1
    pad = torch.zeros(3, 8); pad[0, :5] = 1; pad[1, :1] = 1             # 5, 1 and 0 padding hours
    x[:, :, -1] = pad
    x[:, :, :-1] = x[:, :, :-1] * (1 - pad[:, :, None])
    x2 = x.clone()
    x2[:, :, :-1] += 7.0 * pad[:, :, None]                              # change only what sits in padding rows
    with torch.no_grad():
        torch.testing.assert_close(m(x), m(x2))


# ---------------------------------------------------------------- Step 5: new features
def test_extra_features_use_no_future_rows():
    from phase3.features_v3 import extra_features
    rng = np.random.default_rng(6)
    x = _patient(rng, 50)
    x[:, FEATURES.index("Lactate")] = np.nan
    x[[3, 20, 33], FEATURES.index("Lactate")] = [1.1, 2.5, 4.0]
    full, names, groups = extra_features(x)
    assert set(groups) == {"slope", "baseline", "clinical", "labtraj", "frequency"}
    for t in (0, 2, 5, 6, 19, 20, 32, 49):
        part, _, _ = extra_features(x[:t + 1])
        np.testing.assert_allclose(full[t], part[t], rtol=1e-5, atol=1e-5, equal_nan=True, err_msg=f"row {t}")


def test_extra_features_keep_unmeasured_as_missing():
    from phase3.features_v3 import extra_features
    x = np.full((10, len(FEATURES)), np.nan, np.float32)
    x[:, FEATURES.index("HR")] = 120.0
    f, names, _ = extra_features(x)
    col = lambda n: f[:, names.index(n)]
    assert np.all(np.isnan(col("now_resp22")))          # respiratory rate never measured: unknown, not "normal"
    assert np.all(col("now_hr90") == 1)
    assert np.all(np.isnan(col("from_first_Lactate")))


def test_lockbox_is_disjoint_and_sealed(monkeypatch):
    from phase3.stage2_data import stage2_split, load_cache
    pats = [Patient(f"p{i:04d}", np.zeros((20, len(FEATURES)), np.float32), np.zeros(20, np.int8), None) for i in range(400)]
    sp = stage2_split(pats)
    ids = {k: {p.pid for p in v} for k, v in sp.items()}
    for a in ids:
        for b in ids:
            if a < b:
                assert not ids[a] & ids[b]
    assert sum(map(len, ids.values())) == 400
    monkeypatch.delenv("PHASE3_FINAL", raising=False)
    with pytest.raises(PermissionError):
        load_cache("/nonexistent", "A", "lock")
