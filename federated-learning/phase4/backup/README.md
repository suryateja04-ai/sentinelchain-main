# Backup of the locked Phase-III model (phase3-locked-20261203)

Built by `python -m phase4.backup`. The tree models were retrained with the locked seeds on the same
train_core patients; their validation predictions and the ensemble weights match the locked run
exactly (max difference 0.0, see `MANIFEST.json`, which also lists the sha256 of every file).
Contents: XGBoost x5 and LightGBM per hospital (`trees_*.joblib`), the federated hour-1 Event-LSTM and
Transformer (`*.pt`), the federated preprocessor, per-hospital isotonic calibrators and weights
(`ensemble_*.joblib`), thresholds and configuration (`config.json`), and the locked spec and results.
Trained on public PhysioNet 2019 data only; no patient records are included.
