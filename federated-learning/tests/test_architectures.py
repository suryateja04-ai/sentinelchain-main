import os
import pickle
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from fedsepsis import models as M  # noqa: E402
from fedsepsis.combine import Personalisation  # noqa: E402
from fedsepsis.config import N_FEATURES, WINDOW  # noqa: E402
from fedsepsis.shared import BaggedXGB, LSTMFeatureGBM, build_shared  # noqa: E402


@pytest.mark.parametrize("name", list(M.NEURAL))
def test_every_architecture_trains_one_step(name):
    m = M.build(name)
    c = 2 * N_FEATURES if M.uses_mask(m) else N_FEATURES
    x = torch.randn(8, WINDOW, c)
    if M.uses_mask(m):
        x[:, :, N_FEATURES:] = (torch.rand(8, WINDOW, N_FEATURES) > 0.5).float()
    y = torch.tensor([0, 1] * 4, dtype=torch.float32)
    out = m(x)
    assert out.shape == (8,)
    loss = torch.nn.functional.binary_cross_entropy_with_logits(out, y)
    loss.backward()
    assert all(p.grad is not None for p in m.parameters() if p.requires_grad)


def test_same_start_weights_for_every_hospital():
    a, b = M.build("mb_tcn").state_dict(), M.build("mb_tcn").state_dict()
    assert all(torch.equal(a[k], b[k]) for k in a)


def test_event_aggregation_reads_last_measurement():
    m = M.build("event_lstm").eval()
    x = torch.zeros(1, WINDOW, 2 * N_FEATURES)
    lab = 8 + 14                                       # Lactate
    x[0, 5, lab] = 3.0
    x[0, 5, N_FEATURES + lab] = 1.0                    # measured once, at hour 6
    seen = {}
    m.head.register_forward_hook(lambda mod, inp, out: seen.setdefault("z", inp[0]))
    m(x)
    z = seen["z"][0].detach()
    k = lab - 8
    assert z[64 + k] == 3.0                            # last value
    assert abs(float(z[64 + 26 + k]) - (16 - 6) / 16) < 1e-6   # hours since measured / 16
    assert abs(float(z[64 + 52 + k]) - 1 / 16) < 1e-6           # measurements / 16


def test_shared_models_fit_predict_and_pickle():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(300, WINDOW, N_FEATURES)).astype(np.float32)
    y = (x[:, -1, 0] + 0.3 * rng.normal(size=300) > 0.8).astype(float)
    xgb5 = BaggedXGB(5).fit(x, y)
    assert len(xgb5.members) == 5
    lstm_state = M.build("lstm").state_dict()
    deep = LSTMFeatureGBM(lstm_state).fit(x, y)
    for model in (xgb5, deep):
        p = model.predict_proba(x)
        assert p.shape == (300,) and ((p >= 0) & (p <= 1)).all()
        again = pickle.loads(pickle.dumps(model))
        np.testing.assert_allclose(again.predict_proba(x[:20]), p[:20], rtol=1e-6)
    with pytest.raises(ValueError):
        build_shared("lstm_deep_gbm", {})


def test_stacking_meta_learner_uses_out_of_fold_threshold():
    rng = np.random.default_rng(1)
    n, groups = 3000, np.repeat(np.arange(300), 10)
    y = (rng.random(n) < 0.1).astype(float)
    raw = {"a": np.clip(0.3 * y + rng.random(n) * 0.6, 0, 1), "b": np.clip(0.2 * y + rng.random(n) * 0.7, 0, 1),
           "noise": rng.random(n)}
    pers = Personalisation(list(raw), "stacking").fit(raw, y, groups)
    p = pers.predict(raw)
    assert ((p >= 0) & (p <= 1)).all()
    assert pers.validation["stacking_oof"]["auroc"] > 0.7
    coef = pers.meta_coefficients()
    assert coef["a"] > abs(coef["noise"]) and coef["b"] > abs(coef["noise"])
    assert pers.threshold <= pers.threshold_high
    assert pers.category(pers.threshold_high) == "High"
    assert pers.category(pers.threshold) in ("Moderate", "High")
    assert pers.category(pers.threshold / 2) == "Low"
    w = Personalisation(list(raw), "weighted").fit(raw, y, groups)
    assert abs(sum(w.weights.values()) - 1) < 1e-3
