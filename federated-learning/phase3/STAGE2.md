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
