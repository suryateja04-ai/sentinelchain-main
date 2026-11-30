# PhysioNet 2019 results: federated vs centralised

Data: PhysioNet/CinC 2019, 40,336 ICU patients. Hospital A = training set A (20,336 patients),
Hospital B = training set B (20,000). Each hospital split by patient: 80/20 test, then 80/20
validation (seed 42). The centralised run uses exactly the same patients, pooled.
Evaluation: hourly windows ending at ICU hour >= 16; thresholds chosen on validation only;
test patients were never used for training or tuning.

Models: MB-TCN, CNN-RNN, event aggregation + LSTM, LSTM, Transformer (each federated with
FedProx, 5 rounds, best round by validation AUROC), five-model XGBoost ensemble, LSTM deep
features + LightGBM, LightGBM (shared models), combined per hospital by a stacking meta-learner.

## Both hospitals' test patients together (188,743 windows, 7,540 patients)

| Metric | Federated (FedProx) | Centralised (same patients) | Phase-I (different split) |
|---|---|---|---|
| Accuracy | 91.9% | 92.5% | 87.2% |
| AUROC (window-weighted) | 0.857 | 0.864 | 0.798 |
| Sensitivity | 45.1% | 43.8% | 48.2% |
| Specificity | 92.8% | 93.5% | 88.0% |
| Precision | 11.3% | 12.0% | 7.2% |
| NPV | 98.8% | 98.8% | 98.9% |
| Sepsis patients flagged before onset | 51.1% (218/427) | 50.8% (217/427) | 80.1% |
| Non-sepsis patients with an alert | 6.9% (494/7,113) | 5.5% (392/7,113) | 24.3% |

## Per hospital (test AUROC)

| | Federated | Centralised |
|---|---|---|
| Hospital A | 0.840 | 0.844 |
| Hospital B | 0.875 | 0.885 |

Federated learning reaches within 0.007 AUROC of pooling all data, without any patient record
leaving its hospital. The stacking meta-learner did not beat the simple weighted combination
(differences of 0.001 to 0.004 AUROC). The strongest single models were the boosted trees on
the causal history features; time in ICU (ICULOS) is the most important feature.

Full numbers: `physionet_results_summary.json`, `physionet_fedprox_full.json`,
`physionet_centralized_full.json`.
