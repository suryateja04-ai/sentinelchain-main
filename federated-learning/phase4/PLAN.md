# Phase IV – advanced sepsis prediction optimisation: implementation plan

**Primary objective:** sepsis patients flagged before onset at ≤ 15% non-sepsis patient false alerts
(DET@FA15), then ≥ 6 h detection and utility. Hourly accuracy is secondary.
**Baseline (preserved, never overwritten):** the locked Phase-III ensemble – XGBoost ×5 + LightGBM on
258 history features + hours available, hour-1 Event-LSTM and Transformer (FedProx), isotonic
calibration, SLSQP log-loss weights and thresholds per hospital. Lockbox results (all hours, FA-15):
accuracy 91.4%, sensitivity 52.4%, specificity 92.0%, precision 10.1%, DET 66.0%, ≥ 6 h 51.7%,
false alerts 15.2%, utility 0.400.

## 0. Backup, audit status and validation design

* **Backup** (`phase4/backup.py`): the locked ensemble rebuilt as a self-contained bundle – tree
  models (retrained with the same seeds, verified against the saved validation predictions),
  network checkpoints, federated preprocessor, calibrators, weights, thresholds, config and a
  sha256 manifest. Results and specs of stages 1–2 stay in `phase3/results/`.
* **Audit** (`phase4/audit.py`, done): no patient in two cohorts; caches match raw records; onset =
  first positive label + 6 h; calibration error 0.001–0.003; validation thresholds give 14.2–15.7%
  false alerts on unseen cohorts; ensemble weights unstable across folds (trees interchangeable).
  Findings to carry forward: 10–25% of sepsis patients are positive from their first recorded hour
  (left-censored), and 37% of Hospital A records start after ICU hour 1.
* **Cohorts.** Lockbox and test are **exposed**: used only to report locked models, never for a
  choice. New experiments train on **train_dev** (train_core minus 15%) and select on **validation**
  (patient-grouped cross-fitting for anything fitted on validation). **dev_confirm** (15% of
  train_core, 3,291 patients, sealed) is the one unexposed cohort: an adopted system is confirmed
  there once. The Phase-III recipe retrained on train_dev ("baseline-dev") is the comparator for
  every experiment, so baseline and candidates always see the same patients.
* **Adoption rule (declared now):** paired patient-bootstrap 95% CI of ΔDET@FA15 above zero in each
  of 3 seeds, false alerts ≤ 15%, no loss in ≥ 6 h detection, holding in both hospitals' direction;
  then confirmed once on dev_confirm. Otherwise the locked baseline is kept.

## Feasibility of the targets (stated before any experiment)

At the lockbox sepsis-hour rate (1.67%), 70% hourly sensitivity with 95% specificity implies
precision 19% and accuracy 94.6% – the hourly targets are mutually consistent but need the ROC
curve to pass through (FPR 5%, TPR 70%), i.e. roughly AUROC ≥ 0.92; the current all-hours lockbox
AUROC is about 0.85 and published PhysioNet 2019 work typically reports hourly AUROC in the mid-0.8s.
The hourly targets are therefore unlikely on these 39 variables. Patient-level targets (80% DET at
FA-15, 65–70% ≥ 6 h) are more plausible because patient alerts aggregate many hours; they are the
focus. If they are not reached, the report quantifies the gap and the data that would close it.

## Execution order and expected value

| # | Experiment | Data / cost | Why it is expected to help |
|---|---|---|---|
| 1 | **Failure analysis** (Step 1) | saved scores, none | ranks root causes; gates steps 4, 6, 8 |
| 2 | **Prediction objective** (Step 2) on LightGBM (2 min per fit) | train_dev | the current label includes post-onset hours and treats every positive hour equally; early-detection objectives change what the model learns, which no Phase-III experiment did |
| 3 | **Multi-horizon** 3/6/9/12/24 h (Step 3): LightGBM heads, then a multi-head Event-LSTM in the federation | train_dev | early detection needs longer horizons than the 6 h label; censoring handled explicitly |
| 4 | **Ensemble objective** (Step 5): DET@FA15, DET6, utility, AUPRC, constrained; dynamic weights by history length / measurements | validation scores, none | weights are fitted for log-loss and are unstable; the objective that matters is never optimised |
| 5 | **Alert rules** (Step 7): smoothing, consecutive hours, hysteresis, trends, escalation, hour-dependent thresholds, cooldown | validation scores, none | patient alerts depend on single-hour spikes; suppressing spikes can lower the threshold within FA ≤ 15% |
| 6 | **Time-series models** (Step 4): GRU-D / time-aware LSTM / multi-scale TCN – only those the failure analysis justifies | train_dev, ~5 min per federated run | missingness and short histories, if they are main causes |
| 7 | **Representation** (Step 6): only items not already tested in the 67-feature ablation and justified by step 1 (e.g. vital–lab interaction, deterioration patterns for short histories) | train_dev | – |
| 8 | **Federated** (Step 8): every adopted change checked per hospital; personalised FL (local heads / fine-tuning) only if heterogeneity is a ranked root cause | train_dev | – |
| 9 | **Final**: baseline-dev vs proposed, confirmed once on dev_confirm; lockbox and test reported as previously exposed; full metric set (Step 10) and PDF report | – | – |

Promising candidates get 3 seeds; ablations remove each adopted component in turn.

### Step 1 – failure analysis (detail)
On validation (development) with cross-fitted scores; replicated descriptively on lockbox and test:
missed vs detected sepsis patients and false-alert vs quiet non-sepsis patients by onset hour
(left-censored, ≤ 6, 7–12, 13–24, 25–48, > 48 h), hours of history before onset, length of stay, vital
and lab missingness, labs before onset, age, sex, unit, hospital; member-model disagreement; risk
trajectories aligned to onset (median and IQR by hour before onset, detected vs missed); performance
in the first 1, 3, 6, 12 and 24 h; physiological severity before onset (MAP, shock index, respiratory
rate, temperature, lactate, creatinine, platelets, bilirubin, WBC). Multivariable logistic model of
"missed" for adjusted effects; root causes ranked by the number of missed patients they explain.

### Step 2 – objectives (detail)
LightGBM on train_dev, identical features and seeds, each variant scored on validation and swapped
into the baseline-dev ensemble: (a) pre-onset training only (post-onset rows dropped); (b) earliness /
utility-weighted rows (weight from the PhysioNet utility of a true positive at that lead time);
(c) discrete-time survival: hazard of onset in the next hour among at-risk rows, risk = cumulative
hazard over 6 / 12 h; (d) false-alert-aware weighting (non-sepsis rows weighted by stay length so long
stays do not dominate patient false alerts). Neural: (e) patient-level multiple-instance loss for the
Event-LSTM (max over a patient's pre-onset hours), federated, only if (a)–(d) show the objective
matters.

### Step 3 – multi-horizon (detail)
Label h: onset within the next h hours (3/6/9/12/24). Censoring: rows of sepsis patients after onset are
excluded; for non-sepsis patients the last h hours of a record are censored for horizon h (the
outcome after discharge is unknown) – both the "excluded" and "kept as negative" choices are tested.
Every input uses data up to the current hour only (truncation tests extended).

### Step 10 – final metrics
Hospital A, B and both; hourly (all hours and hours ≥ 16): confusion matrix, accuracy, sensitivity,
specificity, precision, F1, NPV, AUROC, AUPRC, calibration error; patient level: detected / missed,
before onset and ≥ 3 / 6 / 9 / 12 h, median warning time, false-alert rate, false notifications per
100 patient-days, utility; inference latency; patient-bootstrap 95% CIs.

## Compute (4 CPU cores)
backup ~15 min · failure analysis ~1 h · baseline-dev retrain ~35 min · objectives ~1.5 h (LightGBM,
3 seeds) · multi-horizon ~1.5 h · ensemble and alerts ~1 h (no training) · neural candidates
~5 min per federated run × seeds · final evaluation and report ~2 h.
