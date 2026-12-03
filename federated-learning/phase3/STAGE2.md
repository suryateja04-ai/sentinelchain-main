# Phase III – stage 2 (Steps 5 → 4 → 6 → 9)

Primary objective (pre-declared): **more sepsis patients flagged before onset while at most 15% of
non-sepsis patients receive a false alert** ("DET@FA15"), per-hospital thresholds, pooled.
Selection uses validation patients only. Complexity is added only with a measurable validation gain.

## Protocol

| Rule | How it is enforced |
|---|---|
| Patient-level separation | Phase-II split kept (seed 42); a **lockbox** of 15% of each hospital's training patients (seed 2026) is removed from training: A 1,952 patients (159 sepsis), B 1,920 (106). Stage-2 models train on the remaining **train_core** (A 11,063, B 10,880). Test: disjointness test in `tests/test_phase3.py` |
| No test/lockbox use during development | `load_cache` refuses `test` and `lock` unless `PHASE3_FINAL=1`; development scripts only load `train_core` and `val` |
| Independent final cohort | the lockbox has never been seen by any stage-2 model, threshold, calibrator or choice; it is scored once in Step 9. The Phase-II test set is also reported, but it was inspected earlier (Steps 2–3) |
| Thresholds and calibration | on validation only (patient-grouped 5-fold cross-fitting for calibrators and ensemble weights) |
| Hourly vs patient metrics | always reported separately; hourly metrics on two named window sets (below) |
| Phase-II / Step-3 checkpoints | untouched; stage-2 outputs go to new folders |

## Metric definitions (requirement 9)

* **Hourly sensitivity / specificity / precision** are computed on a named window set:
  *hours ≥ 16* (the only hours the Phase-II system scores) or *all hours* (hour 1 onward). The
  earlier reports mixed them: 70.1% and 71.5% (16-hour systems) are on hours ≥ 16, while 61.3% and
  77.4% (hour-1 system) were on all hours. On the same hours ≥ 16 set the hour-1 system's Balanced
  sensitivity is **69.7%** (all hours 61.3%), High-sensitivity **82.4%** (77.4%).
* **Precision** is the share of alerts that are sepsis windows **at one threshold**. **AUPRC** is
  the area under the precision–recall curve over **all thresholds** (no threshold). They are
  different numbers; the earlier target table put "precision 13.8%" next to "AUPRC 0.138" (same
  digits, different measures). Hour-1 ensemble AUPRC: 0.112 on all hours, 0.135 on hours ≥ 16.
* **Patient-level** metrics count every patient in the cohort, including stays shorter than 16 h.

## Requirement 8 – Phase-II optimiser convergence

`phase3/optimiser_check.py` reruns the exact Phase-II call (SLSQP, default tolerance, equal start)
on each hospital's calibrated validation scores and compares with a tightly converged solution
(scaled objective, ftol 1e-12, 20 random starts):

| Hospital | Phase-II call | Saved weights = rerun? | Largest weight difference vs converged | Log-loss saved → converged |
|---|---|---|---|---|
| A | 13 iterations, "terminated successfully" | yes | 0.065 | 0.08666 → 0.08664 |
| B | 14 iterations, "terminated successfully" | yes | 0.206 (XGB5 0.21 → 0, LightGBM 0.32 → 0.51) | 0.06440 → 0.06431 |

The Phase-II weights stopped early (the default ftol is coarser than the log-loss differences), so
they are not the optimum, but the loss difference is negligible (< 0.0001) and the deployed
Phase-II system used **stacking**, not these weights, so no Phase-II prediction changed. The
converged weights select exactly the four models of the Phase-III ensemble.

## Step 5 – new causal features (validation, LightGBM, train_core)

67 new features in 5 groups (`phase3/features_v3.py`): slopes (14), change from the patient's own
baseline (11), shock index / qSOFA / SIRS components with missingness kept (19), 24-h lab
trajectories (18), measurement frequency (5). Leakage tests truncate the record and check every
feature is unchanged; a never-measured value stays unknown (the existing `qsofa_partial` and
`sirs_partial` count a missing value as normal – kept for comparability, documented here).

| Feature set | Features | DET@FA15 | Δ vs base [95% CI] | ≥ 6 h | Precision at threshold | AUPRC | AUROC |
|---|---|---|---|---|---|---|---|
| base (Phase II) | 259 | 60.9% | – | 49.2% | 10.2% | 0.110 | 0.835 |
| + slope | 273 | 61.4% | +0.4 [−2.0, +2.9] | 49.4% | 10.4% | 0.112 | 0.836 |
| + baseline | 270 | 61.4% | +0.4 [−2.0, +2.7] | 49.2% | 10.3% | 0.109 | 0.837 |
| + clinical | 278 | 60.7% | −0.2 [−2.5, +2.0] | 49.4% | 10.2% | 0.111 | 0.835 |
| + lab trajectory | 277 | 60.9% | −0.0 [−2.3, +2.3] | 49.9% | 10.2% | 0.111 | 0.835 |
| + frequency | 264 | 59.8% | −1.1 [−3.6, +1.4] | 48.1% | 10.2% | 0.112 | 0.835 |
| + all groups | 326 | 60.0% | −0.9 [−3.4, +1.6] | 48.5% | 10.4% | 0.112 | 0.838 |
| all − slope | 312 | 59.8% | −1.2 [−3.4, +0.9] | 48.3% | 10.3% | 0.110 | 0.835 |
| all − baseline | 315 | 60.7% | −0.3 [−2.3, +1.8] | 48.8% | 10.5% | 0.114 | 0.836 |
| all − clinical | 307 | 60.3% | −0.7 [−2.9, +1.6] | 48.3% | 10.5% | 0.111 | 0.837 |
| all − lab trajectory | 308 | 61.9% | +0.9 [−1.4, +3.2] | 49.9% | 10.3% | 0.111 | 0.837 |
| all − frequency | 321 | 59.6% | −1.4 [−3.6, +0.7] | 47.9% | 10.3% | 0.112 | 0.836 |

Validation: 443 sepsis and 6,011 non-sepsis patients; false-alert rate held at 14.7–14.9% in every
row; paired patient bootstrap (2,000). **Decision: no group gives a measurable gain; the 258
Phase-II history features (+ hours available) are kept.** The tree models already contain most of
this information (rolling statistics, deltas, counts); the extra groups only re-express it.

## Step 4 – class imbalance (validation, Event-LSTM / Transformer inside the 4-model ensemble)

All runs use the unchanged federation (5 rounds, 1 local epoch, FedProx μ 0.01, HMAC-signed
updates, orchestrator checks; every update accepted), hour-1 W = 16 models, train_core patients.
Each candidate network replaces the matching network in the 4-model ensemble (XGBoost x5 +
LightGBM on the Phase-II features), which is re-cross-fitted on validation; thresholds per hospital
at ≤ 15% non-sepsis false alerts. Baseline: random 25% of non-sepsis windows per epoch, class
weight = negative/positive ratio, binary cross-entropy.

| Network option | Network alone: AUPRC | Precision at FA-15 threshold | Ensemble DET@FA15 | Δ vs baseline [95% CI] | Ensemble ≥ 6 h | Ensemble AUPRC |
|---|---|---|---|---|---|---|
| Baseline Event-LSTM (25% negatives) | 0.086 | 9.5% | 60.3% | – | 48.5% | 0.111 |
| 10% of negatives | 0.077 | 9.0% | 60.9% | +0.7 [−0.7, +2.0] | 48.3% | 0.111 |
| 50% of negatives | 0.084 | 9.9% | 61.2% | +0.9 [−0.2, +2.3] | 47.9% | 0.111 |
| all negatives | 0.088 | 9.8% | 60.9% | +0.7 [−0.7, +2.3] | 48.5% | 0.113 |
| class weight × 0.5 | 0.085 | 9.6% | 60.3% | +0.0 [−1.1, +1.1] | 48.1% | 0.113 |
| class weight × 2 | 0.086 | 9.6% | 60.5% | +0.2 [−0.7, +1.1] | 48.5% | 0.112 |
| focal loss α 0.75, γ 2 | 0.063 | 8.2% | 60.5% | +0.2 [−1.1, +1.6] | 48.8% | 0.111 |
| focal loss α 0.90, γ 2 | 0.058 | 7.7% | 60.3% | +0.0 [−1.4, +1.4] | 48.5% | 0.111 |
| patient-balanced sampling | 0.0995 | 9.3% | 61.6% | +1.4 [−0.2, +2.9] | 48.5% | 0.112 |
| hard-negative sampling | 0.062 | 7.9% | 60.5% | +0.2 [−1.1, +1.6] | 48.5% | 0.111 |
| Transformer baseline | 0.078 | 9.4% | (in baseline) | – | – | – |
| Transformer, patient-balanced | 0.082 | 9.3% | 60.3% | −0.0 [−1.8, +1.6] | 47.2% | 0.111 |
| Transformer, 50% of negatives | 0.085 | 9.5% | 59.8% | −0.5 [−2.3, +1.1] | 47.0% | 0.112 |
| both patient-balanced | – | – | 61.4% | +1.1 [−0.9, +3.2] | 47.6% | 0.112 |
| both 50% of negatives | – | – | 61.2% | +0.9 [−1.1, +2.9] | 48.3% | 0.111 |
| LSTM patient + Transformer 50% | – | – | 62.1% | +1.8 [+0.0, +3.8] | 47.6% | 0.113 |

False-alert rate 14.8–15.0% in every row (443 sepsis / 6,011 non-sepsis validation patients).

**Run-to-run variation.** The most promising option (patient-balanced sampling) was repeated with
two more seeds, together with the baseline:

| Seed | Baseline LSTM AUPRC | Patient-balanced AUPRC | Baseline ensemble DET@FA15 | Δ ensemble [95% CI] |
|---|---|---|---|---|
| 0 | 0.0860 | 0.0995 | 60.3% | +1.4 [−0.2, +2.9] |
| 1 | 0.0835 | 0.0905 | 61.4% | −0.2 [−1.6, +1.1] |
| 2 | 0.0859 | 0.0857 | 60.3% | +0.5 [−0.7, +1.6] |

Changing only the seed moves the baseline ensemble by about one point, the same size as every
candidate effect; the 3-seed average network gives +0.4 [−0.7, +1.6]. The only interval above zero
(+1.8, LSTM patient + Transformer 50%) is the best of 14 comparisons, its Transformer part was worse
on its own, and the LSTM part did not reproduce across seeds – it is not taken as evidence.
**Decision: no imbalance change is adopted; the baseline training (random 25% negatives, weighted
cross-entropy) is kept.** Focal loss and hard-negative sampling clearly reduce the network's own
AUPRC. Precision at the threshold and AUPRC move together and stay ~10% / ~0.11 for every option:
at this false-alert budget, about 1 alert-hour in 10 falls in a sepsis window.

Adoption rule for Step 6 (declared before its results): a setting is kept only if the ensemble
Δ DET@FA15 interval is above zero **and** the gain repeats with a second seed.

## Step 6 – staged federated tuning (validation)

One setting changes per stage; the winner of a stage (if any) becomes the base for the next.
Order: rounds → local epochs → FedProx μ → learning rate (with decay and clipping); Event-LSTM
first, then the Transformer. The federation, security layer and orchestrator are unchanged; every
update in every round was accepted. The best round is still chosen on window-weighted validation
AUROC.

**Event-LSTM, validation AUROC per federated round**

| Run | Round 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 15 | 20 | Best |
|---|---|---|---|---|---|---|---|---|---|---|---|
| baseline (lr 1e-3, 1 epoch, μ 0.01) | 0.771 | 0.787 | 0.794 | 0.798 | **0.799** | – | – | – | – | – | 5 |
| 20 rounds | 0.771 | 0.787 | 0.794 | 0.798 | **0.799** | 0.795 | 0.789 | 0.784 | 0.769 | 0.754 | 5 |
| 2 local epochs | 0.780 | 0.792 | **0.794** | 0.783 | 0.779 | – | – | – | – | – | 3 |
| 3 local epochs | 0.780 | **0.792** | 0.787 | 0.777 | 0.769 | – | – | – | – | – | 2 |
| lr 3e-4, 10 rounds | 0.756 | 0.776 | 0.783 | 0.787 | 0.790 | 0.792 | **0.794** | 0.792 | – | – | 8 |

At lr 1e-3 the federated model over-fits after round 5 (validation AUROC falls from 0.799 to 0.754
by round 20); more local epochs reach the peak sooner and lower. 10 and 20 rounds therefore select
round 5 and give the baseline model unchanged.

**Event-LSTM candidates inside the 4-model ensemble** (baseline DET@FA15 60.3%, ≥ 6 h 48.5%,
AUPRC 0.111; false-alert rate 14.8–15.0% in every row)

| Stage | Setting | Network AUROC | Network AUPRC | Ensemble DET@FA15 | Δ [95% CI] | Kept? |
|---|---|---|---|---|---|---|
| rounds | 10 or 20 rounds | 0.799 (round 5) | 0.086 | = baseline | 0 | no change |
| epochs | 2 local epochs | 0.794 | 0.083 | 60.5% | +0.2 [−0.7, +1.4] | no |
| epochs | 3 local epochs | 0.792 | 0.079 | 60.5% | +0.2 [−0.7, +1.1] | no |
| μ | 0.001 | 0.792 | 0.077 | 60.3% | +0.0 [−1.1, +1.1] | no |
| μ | 0.1 | 0.786 | 0.068 | 60.9% | +0.7 [−0.7, +2.3] | no |
| learning rate | 3e-4, 10 rounds | 0.794 | 0.083 | 61.2% | +0.9 [+0.0, +2.0] | no (lower bound not above 0) |
| learning rate | 1e-4, 20 rounds | 0.791 | 0.080 | 60.5% | +0.2 [−1.1, +1.6] | no |
| learning rate | 1e-3, decay 0.7 per round, 10 rounds | 0.797 | 0.084 | 61.2% | +0.9 [−0.2, +2.0] | no |
| clipping | gradient norm ≤ 1 | 0.799 | 0.087 | 60.3% | −0.0 [−0.9, +0.9] | no |

**Transformer** (its validation AUROC was still rising at round 5, so rounds and learning rate were tested)

| Setting | Validation AUROC by round (best in bold) | Network AUPRC | Ensemble DET@FA15 | Δ [95% CI] |
|---|---|---|---|---|
| baseline, 5 rounds, lr 1e-3 | 0.758, 0.777, 0.787, 0.789, **0.790** | 0.078 | 60.3% | – |
| 20 rounds | … **0.790** (round 5), 0.787, 0.776 … 0.750 (round 20) | 0.078 | = baseline | 0 |
| lr 3e-4, 10 rounds | 0.756, 0.777, 0.786, **0.791** (round 4), 0.790 … 0.764 (round 10) | 0.081 | 60.3% | +0.0 [−1.6, +1.6] |

**Second-seed check of the closest candidate** (Event-LSTM lr 3e-4, 10 rounds): seed 0 gave
+0.9 [+0.0, +2.0]; with seed 1, against the seed-1 baseline, it gives **−0.7 [−2.0, +0.7]**. The
gain does not repeat.

**Step 6 decision: no setting meets the adoption rule; the Phase-II federation settings are kept**
(5 rounds, 1 local epoch, FedProx μ 0.01, Adam lr 1e-3, no decay, no clipping). Both networks
over-fit once trained past about round 5; lower learning rates reach the same peak later, not a
higher one.

## Locked configuration (fixed before the lockbox and test were opened)

Steps 5, 4 and 6 produced no change that passed the validation rule, so the configuration taken to
the final evaluation is the stage-2 baseline: XGBoost x5 + LightGBM on the 258 Phase-II history
features + hours available, hour-1 Event-LSTM and Transformer (W = 16) from the unchanged federation,
all trained on train_core patients; weighted average with isotonic calibration fitted on validation
patients; per-hospital thresholds read off cross-fitted validation scores. File:
`results/stage2/final_spec.json`.

## Step 9 – locked evaluation (run once, `PHASE3_FINAL=1`)

Thresholds from cross-fitted validation scores; ensemble refitted on all validation patients; lockbox
and test scored once. 95% intervals: patient-clustered bootstrap within each hospital
(`results/stage2/final_results.json`, which also holds every alert mode, per-hospital hourly
metrics on all hours and on hours ≥ 16, and the fitted weights).

**Patient level, FA-15 mode (primary)**

| Cohort | Hospital | Sepsis / non-sepsis | Flagged before onset | ≥ 6 h before | Non-sepsis false alerts | Utility |
|---|---|---|---|---|---|---|
| Validation (cross-fitted) | both | 443 / 6,011 | 60.3% [55.8–64.7] | 48.5% | 14.9% | 0.353 |
| **Lockbox** | A | 159 / 1,793 | 59.1% | 51.6% | 14.7% | 0.370 |
| | B | 106 / 1,814 | 76.4% | 51.9% | 15.7% | 0.447 |
| | **both** | 265 / 3,607 | **66.0% [60.4–71.4]** | 51.7% | 15.2% [14.0–16.3] | 0.400 |
| **Test** | A | 364 / 3,703 | 52.2% | 45.6% | 14.6% | 0.278 |
| | B | 215 / 3,785 | 66.5% | 48.8% | 14.7% | 0.337 |
| | **both** | 579 / 7,488 | **57.5% [53.6–61.7]** | 46.8% | 14.7% [13.8–15.4] | 0.300 |

**Hourly, FA-15 mode** (precision at the threshold; AUPRC over all thresholds)

| Cohort | Hospital | Hours | Sensitivity | Specificity | Precision | AUPRC | AUROC |
|---|---|---|---|---|---|---|---|
| Lockbox | A | all / ≥ 16 | 47.7% / 63.4% | 91.8% / 89.0% | 10.4% / 11.4% | 0.111 / 0.139 | 0.829 / 0.875 |
| Lockbox | B | all / ≥ 16 | 59.5% / 72.6% | 92.3% / 90.2% | 9.7% / 9.9% | 0.156 / 0.193 | 0.881 / 0.912 |
| Test | A | all / ≥ 16 | 36.1% / 45.7% | 93.0% / 90.9% | 10.4% / 11.3% | 0.107 / 0.131 | 0.812 / 0.844 |
| Test | B | all / ≥ 16 | 48.6% / 56.7% | 92.8% / 90.7% | 8.4% / 8.4% | 0.126 / 0.152 | 0.867 / 0.880 |

**Other modes, both hospitals:** Balanced (max. utility) flags 81.5% of lockbox and 78.6% of test sepsis
patients before onset at 32.0% / 31.7% non-sepsis false alerts.

**Reading:** detection at FA-15 is 66.0% on the lockbox and 57.5% on the test set, on either side of
validation (60.3%). The lockbox is the smaller cohort and its interval is wider; the ~9-point gap between
the two is larger than the seed-to-seed variation seen in development, so results are quoted with their
intervals. Validation thresholds transfer to within one point of the 15% false-alert target (15.2% on the
lockbox, 14.7% on test). Hospital B detects more sepsis patients than Hospital A in every cohort.
The full report for review: `review/E6_Phase3_Optimisation_Report.pdf` (sentinelchain-50).
