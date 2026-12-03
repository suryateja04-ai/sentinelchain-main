# Phase III – Step 1 (audit) and Step 2 (threshold optimisation)

Status: **measured** results below come from the saved Phase-II models and scores; nothing was
retrained. Steps 3–8 (retraining experiments) have **not been run yet** – see the plan at the end.

The Phase-II test set has already been looked at, so Phase-III test numbers are not fully
independent. External hospital data is reserved for the independent check.

## Reproduce

```bash
cd federated-learning
D=<folder with training_setA/ and training_setB/>   S=<folder with A_val.npz … B_test.npz>
python -m phase3.audit      --data $D --scores $S --out phase3/results
python -m phase3.thresholds --data $D --scores $S --audit phase3/results --out phase3/results
python -m phase3.plots      --results phase3/results --scores $S
python -m pytest tests/test_phase3.py
```

The score files are produced by scoring the deployed FedProx units on every validation and test
window (raw and calibrated score of each model plus the stacking probability).

## Step 1 – audit findings

Checked and correct:

| Check | Result |
|---|---|
| Patient-level split, per hospital, seed 42 | disjoint train/val/test, covers all 40,336 patients, reproducible (test) |
| Preprocessing statistics | median/mean/std from **training** windows only (`federated_preprocessor([u.train …])`) |
| Forward-fill, history features, windows | causal – automated tests change future rows and confirm earlier inputs and features do not move |
| Window label | label of the window's last hour (test) |
| Stacking threshold | chosen on patient-grouped 5-fold out-of-fold predictions; reproduced exactly (A 0.06214, B 0.05587) |
| Phase-II metrics | reproduced from saved scores (test AUROC A 0.8397, B 0.8753) |
| Utility score | vectorised official PhysioNet 2019 utility matches a line-by-line port of the official loop on 400 random patients |

Problems found:

1. **Patient-level results excluded short stays.** The test split has 8,067 patients but Phase-II
   patient metrics covered 7,540. The 527 missing patients (A 235, B 292) all have ICU records
   shorter than 16 rows, so no 16-hour window exists. **152 of them are sepsis patients** (A 88, B 64).
   Counted over all test sepsis patients, Phase-II flagged **218 / 579 = 37.7%** before onset, not 51.1%
   (218 / 427). Non-sepsis false-alert rate over all 7,488 non-sepsis patients is 6.6%.
2. **32% of test sepsis patients cannot be warned under the 16-hour rule.** Onset (first label + 6)
   falls at or before row 15 for 184 of 579 sepsis patients (A 111, B 73), so no window ends
   before onset. This caps patient-level early detection at about 68–70% for any threshold
   (visible as the plateau in `figures/tradeoff_false_alerts.png`), so the 80–90% target needs Step 3.
3. **Onset is left-censored for 85 test sepsis patients** (label already 1 in the first row, A 41,
   B 44): the true onset may be earlier than row 6. PhysioNet's own scoring uses the same
   reconstruction (t_sepsis = first label + 6), which is kept for comparability.
4. **Sepsis records end 6–10 rows after the first label** (PhysioNet truncation), so there is no
   post-onset data to evaluate late alerts beyond onset + 4 h.
5. **ICU hour ≠ row index for 1,725 test patients** (ICULOS does not start at 1; A 1,465, B 260).
   Windows and onset use rows, as the official scorer does; the network input carries the true ICULOS.
6. **Long lead times are not 6-hour predictions.** Of 218 Phase-II early detections, 85 had their first
   alert more than 48 h before onset. Phase-III also reports alerts inside the 12 h before onset.
7. **Calibration and weighted-combiner fitting reuse the same validation patients.** Isotonic
   calibrators and SLSQP weights are fitted in-sample on validation, so the weighted combiner's
   validation AUROC is optimistic (A 0.855 in-sample vs 0.844 out-of-fold for stacking). Phase-III
   threshold work uses out-of-fold stacking scores only. To fix in Step 7: cross-fit calibration.
8. **Correction to the Phase-II report:** the stacking meta-learner uses the base models' **raw**
   log-odds, not calibrated ones.

## Step 2 – threshold optimisation (validation-chosen, test-evaluated)

Thresholds per hospital were swept on out-of-fold validation scores (160 points), with sensitivity targets
60/70/80/90%, patient false-alert budgets 5–25% and maximum normalised utility. Three modes were
locked on validation, then evaluated once on test. Hours before the first window carry no alert.

| Mode (thresholds A / B) | Hourly sens. | Spec. | Precision | Flagged before onset (of 579) | ≥ 6 h before | Non-sepsis with false alert | Utility |
|---|---|---|---|---|---|---|---|
| Phase-II (0.0621 / 0.0559) | 45.1% [41.1–49.4] | 92.8% | 11.3% | 37.7% (218) | 31.3% (181) | 6.6% | 0.245 [0.215–0.275] |
| Low-false-alert (0.0761 / 0.0617) | 40.7% | 93.9% | 12.0% | 34.0% (197) | 28.3% | 4.7% | 0.223 |
| **Balanced = max validation utility** (0.0248 / 0.0206) | **70.1% [66.6–73.8]** | 81.9% | 7.3% | **54.4% (315)** | 46.3% (268) | 20.6% | **0.315 [0.280–0.350]** |
| High-sensitivity (val sens 80%: 0.0180 / 0.0154) | 78.4% [75.1–81.8] | 76.4% | 6.3% | 59.4% (344) | 49.9% (289) | 26.7% | 0.318 |

95% intervals: patient-clustered bootstrap, 1,000 resamples within each hospital.

Confusion matrices on test windows (both hospitals):

| Mode | TP | FN | FP | TN |
|---|---|---|---|---|
| Phase-II | 1,698 | 2,063 | 13,277 | 171,705 |
| Low-false-alert | 1,531 | 2,230 | 11,232 | 173,750 |
| Balanced | 2,635 | 1,126 | 33,426 | 151,556 |
| High-sensitivity | 2,950 | 811 | 43,629 | 141,353 |

False-alert burden in non-sepsis patients (alert-hours per patient-day): Phase-II 0.54 (A) / 0.92 (B);
Balanced 3.11 / 2.79; High-sensitivity 4.75 / 3.67.

Answer to the 70% question: **yes, by threshold alone** – the Balanced mode reaches 70.1% hourly
sensitivity on test and raises the PhysioNet utility from 0.245 to 0.315, at the cost of
precision (11.3% → 7.3%) and more patients with a false alert (6.6% → 20.6%). Precision ≥ 20% and
false alerts ≤ 15% cannot be reached at 70% sensitivity with the current models; that needs better
models (Steps 4–7) and alert rules (Step 8).

Figures: `results/figures/roc_pr.png`, `tradeoff_false_alerts.png`, `metrics_vs_threshold.png`,
`calibration_test.png`.

## Plan and cost for Steps 3–8 (not started)

Measured cost reference: one full Phase-II federated run (5 networks × 5 rounds + 3 tree models,
2 hospitals) took about 35 minutes on this 4-core CPU.

| Step | What | Files | Estimated CPU time |
|---|---|---|---|
| 3 | Predictions from ICU hour 1: padded windows + padding mask (separate from "not measured"), masked LSTM / Transformer, available-history tree features; history 4–48 h; metrics by hour band 1–6, 7–12, 13–16, >16 | `fedsepsis/data.py` (new `VariableWindowSet`), `models.py` (mask-aware variants), `phase3/early.py` | 3–4 h (tree models first, ~30 min; then Event-LSTM and Transformer) |
| 4 | Imbalance: weighted BCE vs focal loss, negative keep 10/25/50%, patient-balanced sampling, hard negatives; recalibrate | `fedsepsis/unit.py` (loss option), `phase3/imbalance.py` | ~2 h (Event-LSTM and Transformer only, 8 configs × ~8 min) |
| 5 | Extra causal features (slopes, baseline change, shock index trend, missingness) + group ablation | `fedsepsis/features.py` (v3 flag), `phase3/features_ablation.py` | ~1.5 h (LightGBM/XGBoost only) |
| 6 | Federated tuning, staged: rounds 5/10/20 → local epochs 1/2/3 → μ 0.001/0.01/0.1 → lr; early stopping, clipping | `run_federated.py` flags, `phase3/fed_tuning.py` | ~3 h |
| 7 | Ensemble: stacking vs weighted vs regularised vs small subsets, leave-one-out; cross-fitted calibration | `phase3/ensemble.py` (uses saved scores, no retraining) | ~15 min |
| 8 | Alert policy: high-threshold immediate, 2-of-N persistence, rising risk, cooldown | `phase3/alerts.py` (saved scores) | ~15 min |
| 9 | Final locked evaluation + full report | `phase3/report.py` | ~30 min |

Order: 7 and 8 first (cheap, no retraining), then 3 (largest expected gain in patient
detection), then 5, 4 and 6.
