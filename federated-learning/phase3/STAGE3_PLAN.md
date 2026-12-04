# Phase III – stage 3: audit, full evaluation, failure analysis and targeted improvements

**Objective (unchanged):** maximise the share of sepsis patients flagged before onset while at most
15% of non-sepsis patients ever receive a false alert (DET@FA15). The 75–80% target is aspirational.
**Baseline (preserved):** the locked Phase-III ensemble – XGBoost ×5 + LightGBM (258 history features
+ hours available) + hour-1 Event-LSTM + hour-1 Transformer, isotonic calibration, SLSQP weights and
per-hospital thresholds fitted on validation (`results/stage2/final_spec.json`,
`results/stage2/final_results.json`). Nothing in stage 3 overwrites it.

## 0. Cohort status and the validation design for new work

| Cohort | Patients (sepsis) | Status | Allowed use in stage 3 |
|---|---|---|---|
| train_core | 21,943 (1,645) | training | training; part becomes **dev-confirm** (below) |
| validation | 6,454 (443) | development, used for ~50 stage-2 comparisons | development selection, patient-grouped cross-fitting |
| lockbox | 3,872 (265) | **exposed** (scored once, 3 Dec) | evaluation of locked models only; never for choices |
| test | 8,067 (579) | **exposed** | evaluation of locked models only; never for choices |

PhysioNet 2019 has no unused patients left. To keep one genuinely unexposed confirmation cohort for
stage 3, **15% of train_core (seed 7, per hospital) is set aside as `dev_confirm`** before any stage-3
model is trained; the stage-3 baseline is retrained on the remaining train_core so baseline and
candidates see identical data. Selection happens on validation; an adopted change must then be
confirmed once on dev_confirm. Lockbox and test are reported for the final baseline-vs-proposed
comparison and labelled "previously exposed". The partner hospital's data, when it arrives, is the
only truly external cohort. The same `PHASE3_FINAL` lock guards dev_confirm, lockbox and test.

## Step 1 – ML audit (code review + automated checks; no training, ~1 h)

| Item | How it is checked |
|---|---|
| Patient separation | assert disjoint patient IDs across train_core / dev_confirm / val / lock / test; also that every window/row in each cache comes from its own cohort |
| Temporal leakage | existing truncation tests (features, forward-fill, hour-1 windows) extended to every stage-3 feature and to risk aggregation; check no scaler, imputer, calibrator or threshold is fitted on rows it later scores (cross-fitting audit) |
| Preprocessing / imputation / normalisation | trace the federated preprocessor: fitted only on training windows; median imputation; clipping ranges; verify identical transform at validation / lockbox / test |
| Onset definition | recompute onset from SepsisLabel per patient vs the official definition (t_sepsis = first label + 6 h, clipped to the record); count left-censored patients (label = 1 at the first row) and patients whose record ends before onset + 6 h |
| Calibration, weights, thresholds | reliability curves and ECE per hospital on cross-fitted validation, lockbox and test; check the weights fitted on all validation vs fold weights; quantify the cross-fit → refit threshold shift (the likely cause of the 15.2% lockbox false-alert overshoot) |
| Lockbox lineage | document which models ever saw lockbox patients: the Phase-II models and the stage-1 Phase-III models (Steps 3/7/8) were trained on the full Phase-II training set, which contained the lockbox patients; the evaluated stage-2 models were trained on train_core only. Verify from the code paths and the saved split IDs |
| Federated implementation | FedProx proximal term, aggregation weights, HMAC verification, orchestrator rules (incl. the direction check that is only recorded with two hospitals), best-round selection on pooled validation, the tree models shared as averaged copies, and what that means for "federated" claims |

Output: `STAGE3_AUDIT.md` with every finding marked *correct*, *limitation* or *flaw (fixed / to fix)*.

## Step 2 – complete evaluation of the locked baseline (from saved scores; ~1 h)

Cohorts: validation (cross-fitted), lockbox, test; Hospital A, Hospital B, both; alert mode FA-15
(and the other validation-chosen modes in an appendix).

* **Patient level** (every patient): totals; confusion matrix (sepsis patient TP = any alert before
  onset; non-sepsis FP = any alert at any time); accuracy, sensitivity, specificity, precision, F1, NPV;
  detected before onset and ≥ 3 / 6 / 9 / 12 h before; median (IQR) warning time; missed patients;
  false-alert rate; notifications per 100 patient-days (alert episodes, and with a 12 h cooldown);
  PhysioNet normalised utility.
* **Hourly** (named hour sets: all hours, hours ≥ 16): confusion matrix, accuracy, sensitivity,
  specificity, precision, F1, NPV, AUROC, AUPRC.
* 95% CIs: patient-clustered bootstrap within hospital (2,000 resamples).
* Curves: ROC, precision–recall, calibration, and **early detection vs false-alert rate** (patient level).

## Step 3 – failure analysis (~1.5 h)

Conclusions that guide Step 4 are drawn on **validation** (development) patients; the same tables are
then reported descriptively for lockbox and test. Missed vs detected sepsis patients and false-alert vs
quiet non-sepsis patients compared by: onset hour (≤ 6, 7–15, 16–48, > 48 h, left-censored), length of
stay, hours of history before onset, missing vital / lab rates, number of labs before onset, age, sex,
hospital, unit, and physiological severity and progression before onset (shock index, MAP, respiratory
rate, temperature, lactate, creatinine, platelets, bilirubin; peak values and 6 h changes). Per-group
detection rates with CIs plus a multivariable logistic model of "missed" (descriptive, not causal).

## Step 4 – targeted improvements (development data only)

Rule (declared now): adopt only if the paired-bootstrap 95% CI of ΔDET@FA15 on validation is above
zero in each of **3 seeds**, the false-alert rate stays ≤ 15%, and the gain is then confirmed once on
dev_confirm. Otherwise keep the baseline. Phase-III experiments are not repeated (feature groups,
sampling / class weights / focal loss, rounds / epochs / μ / learning rate).

**4a. Post-hoc on cross-fitted validation scores (cheap; nested patient-grouped CV).** New because
stage 2 only changed the models, never how hourly risk becomes a patient alert:
* temporal risk aggregation (rolling max / mean / exponential average over 3–12 h),
  risk trend and change features (Δ risk over 3 / 6 h), cumulative-evidence (CUSUM-style) scores;
* thresholds that depend on hours since admission (false alerts and missed early onsets concentrate in
  different hours – to be confirmed in Step 3);
* ensemble weights optimised directly for DET@FA15 (smoothed surrogate) instead of log-loss;
* hospital-specific calibration choices (isotonic vs Platt vs none, per hospital);
* simpler models: each single model, trees only, LightGBM only, vs the 4-model ensemble.

**4b. Model-level (retraining on train_core minus dev_confirm; ≥ 3 seeds).** New targets or inputs:
* prediction horizons: labels "onset within 3 / 6 / 12 h" (the current label is 6 h) for LightGBM
  and the Event-LSTM, and a multi-horizon ensemble;
* a patient-level early-detection objective: hours before onset weighted by an earliness reward
  (utility-shaped weights) instead of uniform weighted BCE;
* missingness-aware time-series model: GRU-D-style input decay with time-since-last-measurement, run
  inside the unchanged federation.
Only candidates that pass the rule in 4a/4b enter the proposed system.

## Step 5 – alert management (on validation; ~1 h)

Consecutive-k high-risk hours (k = 2, 3), alert persistence / latching, hysteresis (on above T, off below
T_low), adaptive escalation (high threshold immediately, lower threshold only when risk is rising),
cooldowns of 3 / 6 / 12 h. Each rule re-tunes its threshold to keep FA ≤ 15% (rules that suppress
isolated spikes may allow a lower threshold and therefore more detections). Reported per rule:
detection, ≥ 6 h detection, median warning time, missed patients, false-alert rate, notifications per
100 patient-days.

## Step 6 – explainability (~2 h)

* Tree models: exact TreeSHAP from XGBoost / LightGBM (`pred_contribs`), aggregated from the 259
  features to the 39 clinical variables; global importance, dependence plots.
* Networks: integrated gradients (own PyTorch implementation, baseline = the hospital's imputed
  median input) for the Event-LSTM and Transformer, aggregated per variable and hour.
* Patient-specific explanations: ensemble attribution through the calibrated weights (approximation,
  stated as such), risk-over-time plots with the alert threshold, top contributing variables at the
  first alert.
* Case reviews: representative false positives and missed detections from validation.
* Stated limitation: attributions describe the model, not clinical causation.

## Step 7 – scientific validation (applies throughout)

Lockbox and test are never used for a choice; all new experiments use validation with patient-grouped
cross-fitting; ≥ 3 seeds; paired patient bootstrap; dev_confirm once for any adopted change; if nothing
passes, the locked Phase-III model is the recommendation. No claim of clinical readiness.

## Step 8 – deliverables

One report (PDF) with: 1 audit · 2 baseline vs proposed · 3 hospital-wise tables · 4 confusion matrices ·
5 ROC and PR curves · 6 detection vs false-alert curves · 7 calibration curves · 8 failure analysis ·
9 explainability · 10 recommended architecture · 11 limitations · 12 AI-agent integration readiness
(assessment only – integration is not started). Code, aggregate results and figures committed to the
working branch; no merge or website change until reviewed.

## Compute estimate (4 CPU cores)

| Step | Training | Wall time |
|---|---|---|
| 1 audit, 2 evaluation | none (saved scores) | ~2 h |
| 3 failure analysis | none | ~1.5 h |
| dev_confirm baseline retrain | XGB ×5, LightGBM, 2 networks | ~35 min |
| 4a post-hoc | none | ~1.5 h |
| 4b model-level | ~3 candidates × 3 seeds × (LightGBM 2 min + LSTM 3 min) + GRU-D | ~3–4 h |
| 5 alert rules | none | ~1 h |
| 6 explainability | none | ~2 h |
| 8 report | – | ~1.5 h |
