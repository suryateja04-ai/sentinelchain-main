Hour-1 Event-LSTM and Transformer trained in the federation on train_dev patients (phase4.confirm),
shared by the Phase-IV reference and proposed systems. The tree members (XGBoost x5 seeds 0-4,
LightGBM seed 0 with patient-balanced weights) are deterministic and are rebuilt by phase4.confirm;
packaging them with the calibrators into a full bundle (as phase4.backup does for Phase III) is the
first step before agent integration.
