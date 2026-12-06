# Phase V – final model improvement and AI-agent integration

Research system for decision support only. Not clinically validated.

## Contents

| File | Purpose |
|---|---|
| `verify.py` | Re-downloaded data checked against PhysioNet's MD5s; cohorts, Phase III and Phase IV re-scored and compared with the committed results; Phase-IV bundle written |
| `bundles/phase4_proposed/` | Verified Phase-IV model bundle (primary): XGBoost ×5, patient-balanced LightGBM, federated hour-1 Event-LSTM and Transformer, federated preprocessor, per-hospital calibrators, weights, FA-15 thresholds, sha256 manifest |
| `../phase4/backup/phase3_locked/` | Verified Phase-III bundle (fallback) |
| `early_onset.py` | Early-onset experiments (early/late experts routed by ICU hour, early-hour weighting, hard-positive mining), 3 seeds, development data only |
| `reliability.py` | Operating points at 10–30% false alerts, early vs later onset, uncertainty and data-sufficiency analysis |
| `predictor.py` | `BundlePredictor`: hourly risk for every hour (causal), member scores, uncertainty, data sufficiency |
| `explain.py` | Tree SHAP (XGBoost/LightGBM), integrated gradients for the networks, patient-specific factors |
| `agents.py` | Phase-V agents, alert manager, monitor, model registry with fallback, orchestrator |
| `demo.py` | Agents on validation patients + latency |
| `figures.py` | Report figures |
| `results/` | Aggregate results only (no patient-level data) |

## Agent integration

```python
from phase5.agents import OrchestratorV5
orch = OrchestratorV5("phase5/bundles/phase4_proposed",          # primary model
                      "phase4/backup/phase3_locked")            # automatic fallback
trace = orch.assess(record, hospital="A", patient_id="ICU-0001", end_hour=None)
```

`record` is the patient's hourly matrix (hours × 39 PhysioNet variables, NaN where not measured); `end_hour`
selects the hour to assess (default: the latest). Only rows up to that hour are used.

`trace` contains:

| Key | Content |
|---|---|
| `stages[0].output` | Agent 1: assessed hour, values set to missing as implausible, `sufficiency` (hours available, vital signs observed in the last 6 h, lab values so far, key labs measured, `insufficient`, `warnings`) |
| `stages[1].output` | Agent 2: `model_version`, `used_fallback`, `risk_percent`, `alert`, `threshold`, `members` (calibrated member scores), `uncertainty` (`sd`, `level` low/medium/high), `notifications` (hours notified under the 12 h cooldown) |
| `stages[2].output` | Agent 3: `factors` (variables that raised or lowered the risk – SHAP + integrated gradients by ensemble weight), `network_temporal` (attribution per hour), `observations` (out-of-range values), `missing_information`, `guidance` (research-only; clinical-instruction wording is blocked), `note` (attribution is not causation) |
| `risk_history` | Calibrated risk for every hour up to the assessed hour |
| `audit` | trace id, hospital, patient id, SHA-256 of the input, model version, fallback flag, threshold, risk, alert, insufficient-data flag, timestamp, `research_use_only` |

`orch.monitor.summary()` returns per-hospital monitoring: patient-hours scored, share alerted, mean risk,
insufficient-data share, high-uncertainty share and – when outcomes are passed to `assess(..., outcome=)` –
a calibration table.

### Rules the agents follow

* Insufficient data (< 6 h, < 50% vital signs in the last 6 h, or no labs) is reported with the warning
  *"a low risk score is NOT evidence that the patient is safe"*.
* The alert state is shown every hour; a notification is sent at most once per 12 hours.
* If the primary bundle cannot load or fails, the Phase-III bundle answers and `used_fallback` is set.
* Explanations describe what moved the model's score, not clinical causation.

## Verify and reproduce

```
python -m phase3.stage2_data --data <PhysioNet> --out <cache>
python -m phase5.verify --data <PhysioNet> --cache <cache> --out <folder>
python -m phase5.early_onset --cache <cache> --ids <verify folder> --out <folder>
python -m phase5.reliability --verify <verify folder> --out results/reliability.json
pytest tests/test_phase5.py
```
