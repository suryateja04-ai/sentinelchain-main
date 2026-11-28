# Federated hospital units

Privacy-preserving federated learning for the sepsis early-warning system. Every hospital has
its own unit that keeps its patient data, trains locally and runs predictions with models
personalised on its own patients. Hospitals improve a shared model through a central server:

    hospital units --signed updates--> Security Layer -> Orchestrator Agent
                                       -> Federated Aggregation (FedAvg / FedProx) -> Global Model
    Global Model --universal update--> every hospital unit, next round

The design is described in `docs/E6_Federated_Unit_Report.pdf`.

## Layout

| File | Role |
|---|---|
| `fedsepsis/config.py` | The 39 PhysioNet variables, window, split and threshold settings |
| `fedsepsis/data.py` | Loading a hospital's `.psv` files, cleaning, patient split, 16-hour windows, ICU-type clients |
| `fedsepsis/fedstats.py` | Federated median imputer and scaler from histograms and sums |
| `fedsepsis/models.py` | Federated architectures: MB-TCN, CNN-RNN, event aggregation + LSTM, LSTM, Transformer (and the Phase-I neural models) |
| `fedsepsis/shared.py` | Shared models: five-model XGBoost ensemble, LSTM deep features + LightGBM (and the Phase-I boosted models) |
| `fedsepsis/combine.py` | Per-hospital stacking meta-learner on out-of-fold predictions, weighted combination, risk categories |
| `fedsepsis/unit.py` | `HospitalUnit`: local training, shared models, personalisation |
| `fedsepsis/security.py` | Security Layer: HMAC-SHA256 signing and verification |
| `fedsepsis/orchestrator.py` | Orchestrator Agent: validates and filters updates |
| `fedsepsis/server.py` | Central server rounds, aggregation, attack simulation |
| `fedsepsis/experiment.py` | Local, FedAvg, FedProx and centralised schemes; artifacts; results JSON |
| `fedsepsis/inference.py` | `HospitalPredictor`: loads a unit's models and scores windows |
| `fedsepsis/agents.py` | The three agents and the orchestrator that runs them and writes the audit record |
| `run_federated.py` | Command line for training |
| `assess.py` | Command line for one assessment through the three agents |
| `tests/` | Synthetic test data generator and tests |

## Models

    PhysioNet windows (16 h x 39 variables) at each hospital
      -> federated per architecture (FedAvg / FedProx):
           MB-TCN | CNN-RNN | event aggregation + LSTM | LSTM | Transformer
      -> shared as trained models:
           five-model XGBoost ensemble | LSTM deep features + LightGBM
      -> stacking meta-learner per hospital (out-of-fold predictions)
      -> sepsis probability and risk category (Low / Moderate / High)

Different architectures cannot share weights, so each is federated on its own. Boosted trees
cannot be averaged, so every hospital trains its own copy and shares the trained model.
The stacking meta-learner is a logistic regression on the models' log-odds, fitted on the
hospital's validation patients (which no base model trained on); its thresholds come from
patient-grouped out-of-fold predictions. Alert: best F1 with recall >= 0.50 (Moderate);
High: best F1 with recall >= 0.25. `--combiner weighted` uses the Phase-I weighted average.

## Three agents per hospital unit

1. **Data Gathering and Preprocessing Agent**: gathers the latest 16-hour window, fingerprints
   it (SHA-256), validates it, sets impossible values to missing, imputes and scales it, and
   measures the trend of key vitals.
2. **Sepsis Prediction Agent**: scores with every federated architecture and shared model,
   combines them with the hospital's stacking meta-learner, decides the alert and the risk
   category, and reports the hospital's precision, sensitivity, specificity and alerts per
   100 windows.
3. **Explainability and Clinical Guidance Agent**: occlusion explanation, reference-range
   flags, fixed decision-support guidance (diagnosis, treatment and medication wording is
   blocked) and the clinician report.

The orchestrator runs them in order, stops if the data is unusable, and writes the audit record.

## Run

Put the PhysioNet 2019 folders `training_setA` and `training_setB` under `data/`, then:

    pip install -r requirements.txt
    python run_federated.py \
      --hospital A "Hospital A (PhysioNet set A)" data/training_setA \
      --hospital B "Hospital B (PhysioNet set B)" data/training_setB \
      --rounds 5 --artifacts artifacts --out results/federated_results.json

Options:

- `--split-by-icu` turns each hospital into one client per ICU type (non-IID clients).
- `--attack B scale` makes client B send a faulty update (`scale`, `signflip`, `noise`, `nan`,
  `tamper`) to show the Security Layer and Orchestrator Agent rejecting it.
- `--schemes fedavg fedprox` runs only the federated schemes; `--neural mb_tcn lstm` and
  `--shared xgb_ensemble5` choose models (`lstm_deep_gbm` needs `lstm`); `--combiner weighted`
  uses the Phase-I combination; `--limit 2000` uses the first 2,000 patients per hospital for
  a quick trial.

A GPU is used automatically when PyTorch finds one.

One assessment inside a hospital unit, printed as a JSON trace:

    python assess.py --unit artifacts/fedprox/hospital_A --patient data/training_setA/p000009.psv

## Tests

    python tests/make_synthetic.py           # optional: writes synthetic hospitals
    python -m pytest -q tests

The synthetic files contain random values with a built-in signal. They only check that the
code works; results on them say nothing about sepsis.
