# Phase III – Step 1 (audit) and Step 2 (threshold optimisation)

Status: Steps 1, 2, 7 and 8 use the saved Phase-II models (no retraining); Step 3 retrained the tree
models, Event-LSTM and Transformer. All numbers are measured. Steps 4, 5, 6 have not been run yet.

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

## Step 7 – ensemble comparison (saved scores, no retraining)

17 candidates, each **cross-fitted** on the validation patients of each hospital (patient-grouped 5-fold:
calibrators, weights and meta-learners never score a patient they were fitted on). Pooled validation
results; utility, sensitivity, early detection and false alerts at each candidate's utility-maximising
threshold. Full table: `results/ensemble_validation.json`.

| Candidate (validation, cross-fitted) | AUROC | AUPRC | Utility | Flagged before onset | False-alert patients | CPU ms |
|---|---|---|---|---|---|---|
| stack8 (Phase-II design) | 0.857 | 0.135 | 0.363 | 57.6% | 20.7% | 31.0 |
| stack8, regularised (C = 0.01) | 0.858 | 0.136 | 0.364 | 57.6% | 20.8% | 31.0 |
| weighted8 | 0.863 | 0.140 | 0.372 | 58.0% | 21.6% | 31.0 |
| weighted XGB5 + LightGBM | 0.852 | 0.127 | 0.363 | 58.2% | 22.0% | 24.8 |
| weighted XGB5 + LightGBM + Event-LSTM | 0.862 | 0.138 | 0.369 | 58.9% | 21.0% | 25.5 |
| **weighted XGB5 + LightGBM + Event-LSTM + Transformer (chosen)** | **0.863** | **0.140** | **0.372** | 58.7% | 22.2% | **26.1** |

Leave-one-model-out from stack8: removing the Transformer costs most (utility 0.363 → 0.356); removing
MB-TCN, CNN-RNN or LSTM changes nothing measurable. The four-model weighted average matches the best
eight-model combiner and is 16% faster, so the other four networks are kept only as baselines.

**Bug fixed:** SLSQP's default tolerance (1e-6) is coarser than the log-loss differences between
weightings (~1e-4), so for Hospital B it stopped at the starting point (equal weights). Phase III
scales the objective and tightens the tolerance. Phase-II `combine.py` uses the same default; its
Phase-II weights were not equal, but the setting is fragile.

Locked ensemble on test (thresholds from validation): pooled AUROC **0.861** (Phase-II 0.859),
AUPRC **0.138** (0.132), Brier 0.0183, calibration error 0.0008. At the Balanced threshold: hourly
sensitivity 71.5%, specificity 81.9%, 54.1% of 579 sepsis patients flagged before onset, 20.6% of
non-sepsis patients with a false alert, utility 0.324 (Phase-II thresholds on Phase-II stacking: 0.315).

## Step 8 – alert policies (16-hour ensemble)

Hourly risk is kept separate from alerts. Policies tuned on cross-fitted validation scores, evaluated
once on test (`results/ensemble_alerts.json`):

| Policy (test, both hospitals) | Flagged before onset | ≥ 6 h | False-alert patients | Notifications / non-sepsis patient-day | Utility |
|---|---|---|---|---|---|
| Threshold (Balanced) | 54.1% | 44.9% | 20.6% | 0.39 | 0.324 |
| Threshold + 12 h cooldown | 54.1% | 44.9% | 20.6% | **0.29** | 0.324 |
| 2 consecutive hours ≥ T, or one ≥ high threshold | 50.4% | 42.3% | 17.9% | 0.29 | 0.318 |
| 3 consecutive hours ≥ T, or one ≥ high threshold | 47.7% | 41.3% | 16.0% | 0.25 | 0.311 |
| Rising risk (+0.01 in 3 h) | 57.0% | 47.5% | 24.1% | 0.53 | 0.267 |

Persistence rules lower false alerts only by also delaying or missing cases, about the same trade as
raising the threshold; rising-risk rules add false alerts. The only rule that is free is a **12-hour
cooldown**: it removes a quarter of repeat notifications with no change in detection or utility.

## Step 3 – predictions from ICU hour 1

Windows now end at every ICU row. Hours before admission are explicit padding (padding flag = 1,
values and measured-flags = 0), separate from "not measured". The Event-LSTM reads only real hours
(packed sequence) and masks padding in its lab summary; the Transformer uses an attention padding
mask and a masked mean. Tree models use the causal history features of every row plus the hours
available. Same federation as Phase II (federated preprocessing, signed updates, orchestrator,
FedProx μ 0.01, 5 rounds, 1 local epoch, 25% negatives). Tests: hour-1 windows are causal and padded
correctly, and both networks give identical output whatever is placed in padding rows.

Run: 86 min on CPU (trees 20 min, 12 networks). Coverage: all 8,067 test patients are scored
(16-hour system: 7,540), 308,219 test windows (188,743).

History length (validation AUROC, all hours): 16 h is best for both networks
(Event-LSTM 0.804, Transformer 0.807); 4 h is worst (0.789 / 0.783); 24–48 h adds nothing overall.
Early hours are harder: AUROC 0.72 in hours 1–6 vs 0.83 after hour 16 (`figures/history_length_by_band.png`).
Later hours are not hurt: test AUROC after hour 16 is 0.847 (A) and 0.878 (B) vs 0.841 / 0.878 for the
16-hour ensemble.

Hour-1 ensemble = weighted XGB5 + LightGBM + Event-LSTM (16 h) + Transformer (16 h), cross-fitted on
validation. Test, same 8,067 patients, both hospitals:

| System · threshold (validation-chosen) | Flagged before onset (of 579) | ≥ 6 h before | Alert in 12 h before onset | False-alert patients | Utility |
|---|---|---|---|---|---|
| 16-hour · Balanced | 54.1% [49.8–58.0] | 44.9% [40.7–49.0] | 53.0% | 20.6% | 0.324 [0.287–0.357] |
| **Hour-1 · Balanced (max utility)** | **82.0% [78.7–85.2]** | **68.2% [64.5–72.0]** | 75.3% | 34.8% | **0.380 [0.342–0.415]** |
| Hour-1 · 1.5 × Balanced threshold | 68.2% | 55.4% | 60.1% | 20.7% | 0.338 |
| 16-hour · 15% false-alert budget | 47.0% | 40.1% | 45.6% | 14.7% | 0.299 |
| Hour-1 · 15% false-alert budget | 59.1% | 47.2% | 51.3% | 14.8% | 0.305 |
| Hour-1 · 3 h persistence at 1.5 × T | 58.9% | 48.2% | 50.6% | 14.7% | 0.301 |

95% intervals: patient-clustered bootstrap (1,000). At the **same false-alert rate**, starting at
hour 1 flags about 12–14 more sepsis patients in every 100 (`figures/hour1_vs_16h_tradeoff.png`).
The utility-maximising point accepts many more false alerts, because the PhysioNet utility rewards
early detection strongly and charges only −0.05 per false-alert hour.

Hourly metrics of the hour-1 system include the hard first hours and are not comparable with the
16-hour system's hourly numbers (Balanced: sensitivity 61.3%, specificity 84.9%, precision 6.9%;
TP 3,388, FN 2,142, FP 45,806, TN 256,883; pooled AUROC 0.841 over all hours).

## Targets after Steps 7, 8 and 3 (test, honest status)

| Target | Best measured | Status |
|---|---|---|
| Early patient detection 80–90% | 82.0% (hour-1, Balanced) | reached, but with 34.8% false-alert patients |
| ≥ 6 h before onset ≥ 70% | 68.2% | close |
| Hourly sensitivity 70–80% | 71.5% (16-hour Balanced), 77.4% (hour-1 high-sensitivity) | reached at lower specificity |
| Specificity ≥ 85–90% | 84.9% at hour-1 Balanced | not together with the targets above |
| Precision ≥ 20% | 13.8% at most (low-false-alert mode) | not reached |
| AUROC ≥ 0.87 / AUPRC ≥ 0.20 | 0.861 / 0.138 (hours ≥ 16) | not reached |
| False-alert patients ≤ 15% | 14.8% with 59.1% flagged early | trade-off |
| Higher PhysioNet utility | 0.245 → 0.380 | improved |

## Remaining steps (not started)

| Step | What | Estimated CPU time |
|---|---|---|
| 5 | Extra causal trend features + group ablation (tree models, hour-1) | ~1.5 h |
| 4 | Imbalance: focal loss, negative ratios, patient-balanced sampling (Event-LSTM, Transformer) | ~2 h |
| 6 | Staged federated tuning (rounds, local epochs, μ, learning rate) | ~3 h |
| 9 | Final locked evaluation and full Phase-III report | ~0.5 h |
