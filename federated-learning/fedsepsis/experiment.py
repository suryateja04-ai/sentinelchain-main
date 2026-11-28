"""Runs the three training schemes and writes the results the Federation page reads.

Each scheme trains the federated neural architectures (one FedAvg/FedProx per architecture),
the shared models at every hospital, and then a per-hospital combiner (stacking meta-learner
by default) that gives the final probability and risk category.

local        every hospital trains only on its own data (no collaboration)
fedavg       hospitals train together through the central server (security layer,
fedprox      orchestrator agent, aggregation); only weights, tree models and aggregate
             statistics are exchanged; each hospital then calibrates, weights and
             thresholds on its own data. FedProx adds a proximal term for non-IID data.
centralized  all data pooled in one place: the reference that federated learning tries to
             reach without moving the data
"""
from __future__ import annotations

import datetime as dt
import json
import os

import joblib
import numpy as np
import torch

from .fedstats import federated_preprocessor
from .metrics import at_threshold, evaluate, ranking
from .server import federated_training
from .unit import HospitalUnit


def train_bundle(units, neural, shared, rounds, local_epochs, mu, sample, log, attack_plan=None):
    """Federated preprocessing, then each neural architecture federated on its own, then the
    shared models trained at every hospital (the LSTM deep-feature model uses the federated LSTM)."""
    prep, prep_log = federated_preprocessor([u.train for u in units])
    for u in units:
        u.prepare(prep)
    neg = sum(u.counts()[0] for u in units)
    pos = sum(u.counts()[1] for u in units)
    pos_weight = neg / max(pos, 1)
    states, history = {}, {}
    for name in neural:
        states[name], history[name] = federated_training(units, name, rounds, local_epochs, pos_weight,
                                                         mu, attack_plan, log)
    shared_sets = []
    if shared:
        for u in units:
            log(f"  shared models at hospital {u.id}: {', '.join(shared)}")
            shared_sets.append(u.fit_shared(shared, states, sample))
    return {"prep": prep, "prep_log": prep_log, "pos_weight": pos_weight, "states": states,
            "history": history, "shared_sets": shared_sets, "trained_on": [u.id for u in units]}


def raw_scores(bundle, unit, windows):
    raw = {n: unit.predict_neural(n, s, windows) for n, s in bundle["states"].items()}
    raw.update(HospitalUnit.predict_shared(bundle["shared_sets"], windows))
    return raw


def deploy(bundle, site, eval_units, combiner="stacking"):
    """Personalise the bundle at `site` (calibrators, weights, meta-learner and thresholds on
    its own validation patients) and evaluate it on each eval unit's test patients."""
    site.prepare(bundle["prep"])
    pers = site.personalise(raw_scores(bundle, site, site.val), combiner)
    op = at_threshold(site.val.labels, pers.validation_prob, pers.threshold)
    out = {"trained_on": bundle["trained_on"], "personalised_at": site.id, **pers.summary(),
           "operating_point": {k: op[k] for k in ("sensitivity", "specificity", "precision", "npv", "f1",
                                                 "alerts_per_100")},
           "test": {}, "combiners_test": {}, "models_test": {}}
    for e in eval_units:
        e.prepare(bundle["prep"])
        raw = raw_scores(bundle, e, e.test)
        p = pers.predict(raw)
        res = evaluate(e.test, p, pers.threshold)
        cats = np.where(p >= pers.threshold_high, "High", np.where(p >= pers.threshold, "Moderate", "Low"))
        y = e.test.labels
        res["risk_categories"] = {c: {"windows": int((cats == c).sum()),
                                      "sepsis_rate": float(y[cats == c].mean()) if (cats == c).any() else None}
                                  for c in ("Low", "Moderate", "High")}
        out["test"][e.id] = res
        out["combiners_test"][e.id] = {c: ranking(y, pers.predict(raw, c)) for c in ("stacking", "weighted")}
        cal = pers.calibrated(raw)
        out["models_test"][e.id] = {m: ranking(y, cal[m]) for m in raw}
    return out, pers


def save_unit_artifacts(folder, unit, bundle, pers, version, operating_point=None):
    os.makedirs(folder, exist_ok=True)
    bundle["prep"].save(os.path.join(folder, "preprocessor.json"))
    for name, state in bundle["states"].items():
        torch.save(state, os.path.join(folder, f"{name}.pt"))
    if bundle["shared_sets"]:
        joblib.dump(bundle["shared_sets"], os.path.join(folder, "shared_models.joblib"))
    joblib.dump(pers, os.path.join(folder, "personalisation.joblib"))
    with open(os.path.join(folder, "model_card.json"), "w") as f:
        json.dump({"hospital_id": unit.id, "hospital_name": unit.name, "model_version": version,
                   "trained_on": bundle["trained_on"], "neural_models": list(bundle["states"]),
                   "shared_models": list(bundle["shared_sets"][0][0]) if bundle["shared_sets"] else [],
                   **pers.summary(),
                   "personalised_on": f"validation patients of hospital {unit.id}",
                   "operating_point_on_validation": operating_point or {}}, f, indent=1, default=float)


def run(units, schemes, neural, shared, rounds, local_epochs=1, mu=0.01, sample=None,
        artifacts=None, synthetic=False, attack_plan=None, log=print, combiner="stacking"):
    version = "fed-" + dt.date.today().strftime("%Y%m%d") + f"-r{rounds}"
    res = {"generated_at": dt.datetime.now().isoformat(timespec="seconds"), "synthetic": synthetic,
           "model_version": version,
           "config": {"rounds": rounds, "local_epochs": local_epochs, "fedprox_mu": mu,
                      "neural_models": list(neural), "shared_models": list(shared), "combiner": combiner,
                      "shared_sample": sample, "attack_plan": attack_plan or {},
                      "device": "cuda" if torch.cuda.is_available() else "cpu"},
           "hospitals": {u.id: u.summary() for u in units}, "schemes": {}}

    if "local" in schemes:
        res["schemes"]["local"] = {}
        for u in units:
            log(f"[local] hospital {u.id} trains alone")
            b = train_bundle([u], neural, shared, rounds, local_epochs, 0.0, sample, log)
            out, _ = deploy(b, u, units, combiner)
            out["history"] = b["history"]
            res["schemes"]["local"][u.id] = out

    res["federation"] = {}
    for scheme, scheme_mu in (("fedavg", 0.0), ("fedprox", mu)):
        if scheme not in schemes:
            continue
        log(f"[{scheme}] {len(units)} hospital clients, {rounds} rounds")
        b = train_bundle(units, neural, shared, rounds, local_epochs, scheme_mu, sample, log, attack_plan)
        res["federation"][scheme] = {
            "aggregation": "FedProx" if scheme_mu > 0 else "FedAvg", "mu": scheme_mu,
            "preprocessing": b["prep_log"], "history": b["history"], "pos_weight": b["pos_weight"],
            "shared": ["neural weights after each round, per architecture (signed with HMAC-SHA256)",
                       "trained shared models (five-model XGBoost, LSTM deep-feature booster)",
                       "window counts", "aggregate histograms and sums for preprocessing"],
            "never_shared": ["patient rows", "patient identifiers", "labels of single patients"]}
        res["schemes"][scheme] = {}
        for u in units:
            out, pers = deploy(b, u, units, combiner)
            res["schemes"][scheme][u.id] = out
            if artifacts:
                save_unit_artifacts(os.path.join(artifacts, scheme, f"hospital_{u.id}"), u, b, pers,
                                    f"{version}-{scheme}", out["operating_point"])

    if "centralized" in schemes:
        log("[centralized] all data pooled (reference only)")
        pooled = HospitalUnit.pooled(units)
        b = train_bundle([pooled], neural, shared, rounds, local_epochs, 0.0, sample, log)
        out, _ = deploy(b, pooled, units, combiner)
        out["history"] = b["history"]
        res["schemes"]["centralized"] = {"ALL": out}
    return res


def to_json(obj, path):
    def clean(o):
        if isinstance(o, dict):
            return {str(k): clean(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)):
            return None if not np.isfinite(o) else round(float(o), 6)
        if isinstance(o, np.integer):
            return int(o)
        return o
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w") as f:
        json.dump(clean(obj), f, indent=1)
