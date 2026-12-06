"""Phase V agent integration: the three agents on top of a verified model bundle.

ModelRegistry       loads the primary bundle (Phase IV) and a fallback (Phase III); if the primary
                    cannot load or fails at run time the fallback answers, and the version that
                    answered is recorded in every result
DataAgentV5         checks and cleans the record up to the assessed hour; data-sufficiency report
PredictionAgentV5   hourly risk for every hour so far (risk history), member scores, uncertainty,
                    alert decision at the hospital's FA-15 threshold
ExplainAgentV5      tree SHAP + network temporal attribution, out-of-range observations, missing
                    clinical information, research-only guidance (blocked clinical wording)
AlertManager        notification cooldown (12 h, preserved from Phase IV): a patient above the
                    threshold is notified at most once per cooldown; the alert state is still shown
ModelMonitor        running per-hospital statistics: share of patient-hours alerted, mean risk,
                    insufficient-data share, uncertainty share, and calibration once outcomes arrive
OrchestratorV5      runs the agents in order, times them, writes the audit record (SHA-256 of the
                    input, model version, threshold, fallback flag)
Research use only: not validated for clinical decisions."""
from __future__ import annotations

import datetime as dt
import hashlib
import time
import uuid

import numpy as np

from fedsepsis.agents import BLOCKED, PLAUSIBLE, REFERENCE
from fedsepsis.config import FEATURES, N_FEATURES

from .explain import patient_factors
from .predictor import BundlePredictor, data_sufficiency, uncertainty_label

COOLDOWN_H = 12


class ModelRegistry:
    def __init__(self, primary: str, fallback: str | None = None):
        self.errors = []
        self.primary = self._load(primary)
        self.fallback = self._load(fallback) if fallback else None
        if self.primary is None and self.fallback is None:
            raise RuntimeError(f"no model bundle could be loaded: {self.errors}")

    def _load(self, path):
        try:
            return BundlePredictor(path)
        except Exception as e:                       # noqa: BLE001 – any load failure triggers the fallback
            self.errors.append(f"{path}: {e}")
            return None

    def predict(self, x, hospital, iculos=None):
        for model, used_fallback in ((self.primary, False), (self.fallback, True)):
            if model is None:
                continue
            try:
                return model, model.predict(x, hospital, iculos), used_fallback
            except Exception as e:                   # noqa: BLE001
                self.errors.append(f"{model.version}: {e}")
        raise RuntimeError(f"all model bundles failed: {self.errors}")


class AlertManager:
    def __init__(self, cooldown_h=COOLDOWN_H):
        self.cooldown = cooldown_h

    def run(self, alerts: np.ndarray):
        """alerts: hourly alert state. Returns notification hours (rising edges outside the cooldown)."""
        out, last = [], -10 ** 9
        for t in np.flatnonzero(alerts & ~np.r_[False, alerts[:-1]]):
            if t - last >= self.cooldown:
                out.append(int(t)); last = t
        return out


class ModelMonitor:
    def __init__(self):
        self.stats = {}

    def update(self, hospital, risk, alert, insufficient, unc_high, outcome=None):
        s = self.stats.setdefault(hospital, {"hours": 0, "alerts": 0, "risk_sum": 0.0, "insufficient": 0, "uncertain": 0, "bins": {}})
        s["hours"] += 1; s["alerts"] += int(alert); s["risk_sum"] += float(risk); s["insufficient"] += int(insufficient); s["uncertain"] += int(unc_high)
        if outcome is not None:
            b = s["bins"].setdefault(min(int(risk * 20), 19), [0, 0, 0.0]); b[0] += 1; b[1] += int(outcome); b[2] += float(risk)

    def summary(self):
        out = {}
        for h, s in self.stats.items():
            n = max(s["hours"], 1)
            cal = [{"mean_predicted": b[2] / b[0], "observed": b[1] / b[0], "n": b[0]} for _, b in sorted(s["bins"].items())]
            out[h] = {"patient_hours": s["hours"], "alerted_share": s["alerts"] / n, "mean_risk": s["risk_sum"] / n,
                      "insufficient_data_share": s["insufficient"] / n, "high_uncertainty_share": s["uncertain"] / n, "calibration": cal}
        return out


class DataAgentV5:
    name = "Data Gathering and Preprocessing Agent"

    def run(self, record, end_hour=None):
        x = np.asarray(record, np.float32)
        if x.ndim != 2 or x.shape[1] != N_FEATURES:
            raise ValueError(f"record must have {N_FEATURES} columns, got {x.shape}")
        t = len(x) - 1 if end_hour is None else int(end_hour)
        if not 0 <= t < len(x):
            raise ValueError(f"hour {t + 1} is outside the record ({len(x)} hours)")
        past = x[:t + 1].copy()
        sha = hashlib.sha256(np.ascontiguousarray(past).tobytes()).hexdigest()
        cleaned = []
        for f, (lo, hi) in PLAUSIBLE.items():
            j = FEATURES.index(f); bad = ~np.isnan(past[:, j]) & ((past[:, j] < lo) | (past[:, j] > hi))
            if bad.any():
                cleaned.append({"signal": f, "hours": int(bad.sum()), "action": "set to missing"}); past[bad, j] = np.nan
        return {"past": past, "hour": t, "sha256": sha, "cleaned": cleaned, "sufficiency": data_sufficiency(past, t)}


class PredictionAgentV5:
    name = "Sepsis Prediction Agent"

    def __init__(self, registry: ModelRegistry, alerts: AlertManager):
        self.reg, self.alerts = registry, alerts

    def run(self, data, hospital, iculos=None):
        model, p, fb = self.reg.predict(data["past"], hospital, iculos)
        risk, sd, thr = p["risk"], p["uncertainty_sd"], p["threshold"]
        alert = risk >= thr
        t = data["hour"]
        return {"model": model, "pred": p, "model_version": model.version, "used_fallback": fb, "threshold": thr,
                "risk": float(risk[t]), "risk_percent": round(100 * float(risk[t]), 2), "alert": bool(alert[t]),
                "risk_history": [round(float(r), 5) for r in risk], "alert_history": [bool(a) for a in alert],
                "notifications": self.alerts.run(alert),
                "members": {m: round(float(v[t]), 5) for m, v in p["members"].items()},
                "uncertainty": {"sd": round(float(sd[t]), 5), "level": uncertainty_label(float(sd[t]), float(risk[t]), thr)}}


class ExplainAgentV5:
    name = "Explainability and Clinical Guidance Agent"

    @staticmethod
    def observations(past):
        out = []
        for f, (lo, hi, unit, label) in REFERENCE.items():
            v = past[:, FEATURES.index(f)]; ok = np.flatnonzero(~np.isnan(v))
            if len(ok) and not lo <= v[ok[-1]] <= hi:
                out.append(f"{label} {v[ok[-1]]:g} {unit} (reference {lo:g}–{hi:g}, {len(v) - 1 - ok[-1]} h ago)")
        return out

    @staticmethod
    def guidance(pred, suff):
        if pred["alert"]:
            g = ["Sepsis risk is above this hospital's alert threshold.", "Clinical review recommended."]
        else:
            g = ["Sepsis risk is below this hospital's alert threshold."]
            g.append("Interpret with caution: data are insufficient." if suff["insufficient"] else "Continue routine monitoring.")
        if pred["uncertainty"]["level"] == "high":
            g.append("The models disagree on this patient; the estimate is uncertain.")
        g.append("Research system only – decisions rest with the treating clinician.")
        bad = [w for w in BLOCKED for line in g if w in line.lower()]
        if bad:
            raise ValueError(f"guidance contains blocked wording: {bad}")
        return g

    def run(self, data, pred, hospital):
        p, t = pred["pred"], data["hour"]
        f = patient_factors(pred["model"], hospital, p["X"][t:t + 1], p["xb"][t:t + 1])
        return {"factors": f["factors"], "network_temporal": f["network_temporal"], "note": f["note"],
                "observations": self.observations(data["past"]), "missing_information": data["sufficiency"]["warnings"],
                "guidance": self.guidance(pred, data["sufficiency"])}


class OrchestratorV5:
    def __init__(self, primary: str, fallback: str | None = None, cooldown_h=COOLDOWN_H):
        self.registry = ModelRegistry(primary, fallback)
        self.monitor = ModelMonitor()
        self.agents = (DataAgentV5(), PredictionAgentV5(self.registry, AlertManager(cooldown_h)), ExplainAgentV5())

    def assess(self, record, hospital, patient_id="", end_hour=None, iculos=None, outcome=None, explain=True):
        trace = {"trace_id": "SC5-" + uuid.uuid4().hex[:6].upper(), "hospital_id": hospital, "patient_id": patient_id, "stages": []}
        t_all = time.perf_counter(); data = pred = expl = None
        for agent in self.agents:
            t0 = time.perf_counter(); st = {"agent": agent.name, "status": "completed"}
            try:
                if agent is self.agents[0]:
                    data = agent.run(record, end_hour); st["output"] = {"hour": data["hour"] + 1, "cleaned": data["cleaned"], "sufficiency": data["sufficiency"]}
                elif agent is self.agents[1]:
                    pred = agent.run(data, hospital, None if iculos is None else np.asarray(iculos)[:data["hour"] + 1])
                    st["output"] = {k: pred[k] for k in ("model_version", "used_fallback", "risk_percent", "alert", "threshold", "members", "uncertainty", "notifications")}
                elif explain:
                    expl = agent.run(data, pred, hospital); st["output"] = expl
                else:
                    st["status"] = "skipped"
            except (ValueError, RuntimeError) as e:
                st["status"] = "failed"; st["error"] = str(e)
            st["ms"] = round(1000 * (time.perf_counter() - t0), 2); trace["stages"].append(st)
            if st["status"] == "failed":
                break
        trace["total_ms"] = round(1000 * (time.perf_counter() - t_all), 2)
        if pred:
            self.monitor.update(hospital, pred["risk"], pred["alert"], data["sufficiency"]["insufficient"], pred["uncertainty"]["level"] == "high", outcome)
            trace["risk_history"] = pred["risk_history"]
        trace["audit"] = {"trace_id": trace["trace_id"], "hospital_id": hospital, "patient_id": patient_id,
                          "input_sha256": data["sha256"] if data else None, "model_version": pred["model_version"] if pred else None,
                          "used_fallback": pred["used_fallback"] if pred else None, "threshold": pred["threshold"] if pred else None,
                          "risk": pred["risk"] if pred else None, "alert": pred["alert"] if pred else None,
                          "insufficient_data": data["sufficiency"]["insufficient"] if data else None,
                          "timestamp": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "research_use_only": True}
        return trace
