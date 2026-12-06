"""Phase V tests: causal hourly prediction, data sufficiency, fallback, cooldown, explanations."""
import os

import numpy as np
import pytest

from fedsepsis.config import FEATURES

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
B3 = os.path.join(HERE, "phase4", "backup", "phase3_locked")


def record(T=30, seed=0):
    rng = np.random.default_rng(seed)
    x = np.full((T, len(FEATURES)), np.nan, np.float32)
    base = {"HR": 90, "O2Sat": 96, "Temp": 37.2, "SBP": 120, "MAP": 80, "DBP": 65, "Resp": 20}
    for k, v in base.items():
        x[:, FEATURES.index(k)] = v + rng.normal(0, 3, T)
    for k, v in {"WBC": 11, "Creatinine": 1.1, "Lactate": 2.0, "Platelets": 200}.items():
        x[::8, FEATURES.index(k)] = v
    x[:, FEATURES.index("Age")] = 64; x[:, FEATURES.index("Gender")] = 1; x[:, FEATURES.index("HospAdmTime")] = -5
    return x


@pytest.fixture(scope="module")
def pred():
    from phase5.predictor import BundlePredictor
    return BundlePredictor(B3)


def test_hourly_risk_is_causal(pred):
    x = record()
    full = pred.predict(x, "A")["risk"]
    part = pred.predict(x[:12], "A")["risk"]
    assert np.allclose(full[:12], part, atol=1e-6)          # hours 1-12 never depend on later rows


def test_insufficient_data_never_reads_as_safe():
    from phase5.predictor import data_sufficiency
    s = data_sufficiency(record(), 2)
    assert s["insufficient"] and any("NOT evidence" in w for w in s["warnings"])
    assert not data_sufficiency(record(), 20)["insufficient"]


def test_cooldown():
    from phase5.agents import AlertManager
    a = np.zeros(40, bool); a[[2, 3, 5, 9, 20, 30]] = True
    assert AlertManager(12).run(a) == [2, 20]


def test_fallback_when_primary_missing(tmp_path):
    from phase5.agents import OrchestratorV5
    o = OrchestratorV5(str(tmp_path / "missing_bundle"), B3)
    tr = o.assess(record(), "B", "demo", explain=False)
    assert tr["audit"]["used_fallback"] and tr["audit"]["model_version"].startswith("phase3")


def test_explanations_and_wording(pred):
    from phase5.agents import OrchestratorV5
    tr = OrchestratorV5(B3).assess(record(), "A", "demo")
    ex = next(s for s in tr["stages"] if s["agent"].startswith("Explain"))["output"]
    assert ex["factors"] and "not evidence of clinical cause" in ex["note"]
    assert all(w not in " ".join(ex["guidance"]).lower() for w in ("diagnos", "prescribe", "medication", "dose"))
    assert len(tr["risk_history"]) == 30 and tr["audit"]["research_use_only"]


def test_tree_shap_is_additive(pred):
    import xgboost as xgb
    X = pred.tree_matrix(record(), np.arange(1, 31, dtype=np.float32))[-1:]
    m = pred.trees["xgb_ensemble5"]["models"][0][0]
    c = m.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)[0]
    margin = m.get_booster().predict(xgb.DMatrix(X), output_margin=True)[0]
    assert abs(c.sum() - margin) < 1e-3
