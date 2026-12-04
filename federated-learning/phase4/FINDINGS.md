# Phase IV – findings (updated as each step completes)

## Step 1 – root causes of missed detections and false alerts

Locked Phase-III ensemble, FA-15 thresholds. Development conclusions on validation patients (443
sepsis, 6,011 non-sepsis; cross-fitted scores); lockbox and test replicate the pattern
(`results/failure.json`).

**Ranked root causes of the 176 missed validation sepsis patients**

| Rank | Cause | Evidence (validation) |
|---|---|---|
| 1 | **Short history before onset** – sepsis in the first 24 h, including patients already positive at their first recorded hour | 174 of 443 sepsis patients have onset ≤ 24 h; only 30–38% of them are flagged vs 90% when onset is after 48 h; ≈ 113 of the 176 misses. Adjusted odds of a miss: left-censored ×4.0 [2.1–7.4], onset ≤ 12 h ×4.7 [2.3–9.3] |
| 2 | **One threshold for every ICU hour** | sepsis-hour sensitivity is 0% in hour 1 and 14–26% in hours 2–24 vs 64% after hour 24; meanwhile 469 of 894 false-alert patients get their first alert in hours 1–6 and false alerts rise with stay length (5% ≤ 24 h, 14% 25–48 h, 29% 49–96 h, 100% > 96 h) |
| 3 | **Near misses** | 107 of 176 missed patients reached 50–100% of the threshold before onset (recoverable by aggregation / threshold design); 69 never exceeded 50% |
| 4 | **Hospital heterogeneity** | detection A 53.8% vs B 69.6%; adjusted odds of a miss at B ×0.37 [0.23–0.60] |
| 5 | **Sparse laboratory data** | < 10 lab values per day: 21% detected (29 patients); odds of a miss ×0.69 per log-unit of labs per day; lactate never measured: 36% vs 77% (confounded with stay length) |
| – | Not associated | age, sex, unit (after adjustment SICU ×1.8 [1.0–3.1], borderline), vital-sign missingness |

**Physiologically silent misses.** Missed patients' risk stays at a median 0.2–0.4 × threshold from
24 h before onset to onset (detected patients: 1.2–1.7 ×); their last-12-h vital signs are similar to
detected patients'. For these patients the 39 hourly variables carry little warning signal.

**Model disagreement.** At each model's own FA-15 threshold: LightGBM alone flags 272, XGBoost ×5 263,
Transformer 237, Event-LSTM 232, ensemble 267. 59 of the 176 missed patients are flagged by at least one
member (each member adds its own false alerts, so the union is not free).

**Metric caveat.** "Flagged before onset" counts any alert before onset: median lead 35 h, upper
quartile 79 h. For late-onset patients part of this is the chance of an alert during a long stay, so
"alert within 12 h before onset" is reported alongside it from now on.

**Implications for the experiments:** hour-dependent decision rules and risk aggregation (causes 2–3),
objectives and horizons that weight early hours and pre-onset hours (cause 1), hospital-specific
handling (cause 4); missingness-aware modelling is justified only for the sparse-lab subgroup (cause 5);
demographics need no further work.

## Step 5 – ensemble optimisation (validation, cross-fitted, no retraining)

Every strategy fitted on 4/5 of validation patients and applied to the held-out 1/5; thresholds at
≤ 15% non-sepsis false alerts per hospital; Δ vs the log-loss ensemble with paired patient bootstrap.

| Strategy | DET@FA15 | ≥ 6 h | ≤ 12 h window | False alerts | Utility | AUPRC | Δ DET [95% CI] | Δ ≥ 6 h [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Log-loss weights (baseline) | 60.3% | 48.5% | 54.6% | 14.9% | 0.353 | 0.111 | – | – |
| Weights for DET@FA15 | 58.5% | 47.2% | 52.8% | 15.0% | 0.349 | 0.115 | -1.8 [-4.1, +0.5] | -1.4 [-3.4, +0.7] |
| Weights for ≥ 6 h detection | 59.4% | 45.8% | 53.7% | 14.8% | 0.350 | 0.111 | -0.9 [-3.4, +1.4] | -2.7 [-5.2, +0.0] |
| Weights for utility | 59.1% | 47.6% | 54.0% | 14.9% | 0.353 | 0.113 | -1.1 [-3.2, +0.9] | -0.9 [-2.9, +1.1] |
| Weights for AUPRC | 58.7% | 47.2% | 52.8% | 14.9% | 0.349 | 0.113 | -1.6 [-3.8, +0.5] | -1.4 [-3.6, +0.7] |
| Max ≥ 6 h within 1 pt of best DET | 58.5% | 45.8% | 53.3% | 14.9% | 0.348 | 0.115 | -1.8 [-4.3, +0.5] | -2.7 [-5.0, -0.5] |
| Dynamic: weights per ICU-hour band | 59.4% | 46.7% | 54.2% | 15.0% | 0.349 | 0.112 | -0.9 [-2.9, +0.9] | -1.8 [-3.6, -0.2] |
| LightGBM alone | 58.7% | 46.5% | 52.4% | 13.4% | 0.338 | 0.104 | -1.6 [-4.3, +1.1] | -2.1 [-4.3, +0.2] |
| XGBoost ×5 alone | 57.8% | 46.7% | 52.4% | 14.5% | 0.334 | 0.105 | -2.5 [-5.2, +0.2] | -1.9 [-4.3, +0.7] |
| Trees only (XGB ×5 + LightGBM) | 60.7% | 49.2% | 54.2% | 14.8% | 0.343 | 0.106 | +0.5 [-2.0, +2.9] | +0.6 [-1.6, +3.2] |
| Networks only (Event-LSTM + Transformer) | 54.4% | 42.4% | 47.2% | 14.9% | 0.277 | 0.093 | -5.9 [-9.7, -2.0] | -6.1 [-9.7, -2.5] |

**Decision: the log-loss ensemble is kept.** Weights fitted to a patient-level objective (DET, DET6, utility,
constrained) are chosen on a few hundred patients and do worse on held-out patients; log-loss uses every hour
and generalises. Dynamic weights lower ≥ 6 h detection. Trees only match the ensemble on detection but have
lower AUPRC and utility; networks alone are clearly worse. Calibrated single trees do not beat the ensemble.

## Step 7 – alert rules (validation, nested patient-grouped CV)

| Rule | DET | ≥ 6 h | ≤ 12 h window | False alerts | Δ DET vs plain threshold [95% CI] |
|---|---|---|---|---|---|
| Plain threshold | 60.7% | 49.2% | 54.9% | 15.0% | – |
| Exponential smoothing | 59.4% | 47.9% | 55.8% | 15.2% | -1.4 [-3.4, +0.7] |
| Rolling mean | 59.4% | 47.0% | 55.3% | 15.0% | -1.4 [-3.2, +0.5] |
| Consecutive hours | 61.4% | 49.2% | 56.0% | 15.3% | +0.7 [-1.8, +3.2] |
| Risk + rise over 3 h | 59.8% | 47.9% | 53.0% | 15.1% | -0.9 [-2.9, +1.1] |
| Hour-dependent threshold | 61.2% | 47.2% | 54.0% | 15.5% | +0.5 [-2.0, +2.9] |
| Hour-dependent + smoothing | 60.5% | 48.3% | 54.6% | 15.3% | -0.3 [-2.9, +2.3] |

No rule changes detection beyond noise (nested CV; parameters chosen without the held-out patients).
**Cooldowns reduce repeat notifications without changing which patients are alerted:** false notifications per
100 patient-days fall from 16.7 to 13.0 (A) and from 15.6 to 12.6 (B) with a 12 h cooldown
(6 h: 14.6 / 13.8; 3 h: 16.1 / 14.8). A 12 h cooldown is recommended.

## Steps 2–3 – prediction objectives and horizons (LightGBM on train_dev, validation, seed 0)

Same features, hyper-parameters and two-hospital averaging as the Phase-III LightGBM; only labels, weights or
rows change. Δ vs the reference trained on the same patients with the same seed.

| Variant | DET@FA15 | ≥ 6 h | ≤ 12 h window | Utility | AUPRC | AUROC | Δ DET [95% CI] | Δ ≤ 12 h window [95% CI] |
|---|---|---|---|---|---|---|---|---|
| Reference: current labels | 59.8% | 48.5% | 53.7% | 0.352 | 0.110 | 0.834 | – | – |
| Pre-onset hours only (= 6 h horizon) | 59.8% | 47.9% | 52.1% | 0.314 | 0.099 | 0.827 | +0.0 [-2.9, +3.2] | -1.6 [-4.5, +1.4] |
| Utility-weighted (cost-sensitive) | 58.0% | 48.1% | 50.1% | 0.334 | 0.104 | 0.833 | -1.8 [-5.0, +1.4] | -3.6 [-6.5, -0.7] |
| Patient-balanced weights | 59.4% | 48.3% | 55.1% | 0.380 | 0.111 | 0.839 | -0.4 [-2.9, +2.0] | +1.4 [-0.9, +3.8] |
| Time-weighted (6 h before onset ×2) | 57.6% | 46.7% | 51.5% | 0.319 | 0.103 | 0.829 | -2.3 [-5.2, +0.7] | -2.3 [-4.7, +0.2] |
| Horizon 3 h | 58.7% | 47.2% | 50.8% | 0.315 | 0.108 | 0.809 | -1.2 [-4.5, +2.0] | -3.0 [-5.9, +0.0] |
| Horizon 9 h | 58.2% | 47.4% | 51.0% | 0.323 | 0.096 | 0.823 | -1.5 [-4.7, +1.6] | -2.7 [-5.4, +0.0] |
| Horizon 12 h | 58.5% | 49.4% | 49.9% | 0.315 | 0.094 | 0.819 | -1.3 [-4.5, +1.8] | -3.8 [-6.8, -0.9] |
| Horizon 24 h | 58.7% | 48.5% | 51.9% | 0.333 | 0.086 | 0.817 | -1.1 [-4.5, +2.5] | -1.8 [-5.0, +1.1] |
| Horizon 12 h, censored end of stay | 50.3% | 42.4% | 47.4% | 0.311 | 0.089 | 0.805 | -9.5 [-13.1, -5.9] | -6.3 [-9.7, -2.9] |
| Time-to-event (XGBoost Cox) | 46.3% | 39.7% | 46.3% | 0.310 | 0.077 | 0.768 | -13.5 [-17.4, -9.7] | -7.4 [-11.5, -3.4] |

Seeds 1–2 (reference → patient-balanced, LightGBM alone): seed 1: DET 59.6→59.1%, utility 0.353→0.381; seed 2: DET 58.9→57.6%, utility 0.352→0.372.

No objective or horizon raises patient-level detection. Shorter and longer horizons, utility weighting and
time weighting lower the 12 h window; censoring the end of non-sepsis stays and the Cox model are clearly worse
(the model must see stable patients' late hours to avoid false alerts). **Patient-balanced weights** – every
patient carrying equal total weight, so long stays no longer dominate – keep detection and raise utility.

**Inside the 4-model ensemble** (only the LightGBM member changed; both LightGBMs trained on train_dev):

| Seed | Δ DET [95% CI] | Δ ≥ 6 h | Δ ≤ 12 h window | Δ false alerts | Δ utility [95% CI] |
|---|---|---|---|---|---|
| 0 | +0.3 [-1.6, +2.0] | -0.0 [-1.4, +1.6] | +1.5 [-0.7, +3.8] | +0.1 | +0.028 [+0.016, +0.041] |
| 1 | -0.5 [-2.5, +1.6] | -0.2 [-1.6, +1.4] | +0.9 [-1.4, +3.2] | +0.1 | +0.021 [+0.009, +0.035] |
| 2 | +0.5 [-1.1, +2.3] | +0.7 [-0.9, +2.3] | +1.8 [-0.2, +3.6] | +0.0 | +0.023 [+0.012, +0.035] |

Utility improves in all three seeds with intervals above zero; detection, ≥ 6 h detection and false alerts
are unchanged. This does **not** meet the declared adoption rule (which requires a DET@FA15 gain); it is a
reliable improvement of a secondary endpoint with no loss on the primary one.

## Confirmation on dev_confirm (scored once, rule registered in `results/confirm_rule.json`)

Both systems retrained on train_dev; 234 sepsis and 3,057 non-sepsis patients.

| Measure | Reference | Proposed | Δ [95% CI] |
|---|---|---|---|
| Flagged before onset | 59.4% | 61.1% | +1.7 [-1.3, +4.7] |
| Flagged ≥ 6 h before onset | 48.7% | 48.3% | -0.4 [-3.4, +2.6] |
| Alert in the 12 h before onset | 55.1% | 58.1% | +3.0 [+0.4, +5.6] |
| False-alert rate | 15.2% | 15.4% | +0.2 [-0.5, +0.9] |
| Utility | 0.343 | 0.367 | +0.024 [+0.009, +0.042] |

**Decision: proposed system accepted** (all three pre-registered criteria met). Full Step-10 metrics for every system,
cohort and hospital with 95% CIs: `results/final_metrics.json`; curves: `results/curves.json`;
inference latency 24 ms median per patient-hour on one CPU thread (`results/latency.json`).
Report: `review/E6_Phase4_Report.pdf` (sentinelchain-50).
