# Phase IV – findings (updated as each step completes)

## Step 1 – root causes of missed detections and false alerts

Locked Phase-III ensemble, FA-15 thresholds. Development conclusions on validation patients (443
sepsis, 6,011 non-sepsis; cross-fitted scores); lockbox and test replicate the pattern
(`results/failure.json`).

**Ranked root causes of the 176 missed validation sepsis patients**

| Rank | Cause | Evidence (validation) |
|---|---|---|
| 1 | **Short history before onset** – sepsis in the first 24 h, including patients already positive at their first recorded hour | 174 of 443 sepsis patients have onset ≤ 24 h; only 30–38% of them are flagged vs 90% when onset is after 48 h; ≈ 113 of the 176 misses. Adjusted odds of a miss: left-censored ×4.0 [2.1–7.4], onset ≤ 12 h ×4.7 [2.3–9.3] |
| 2 | **One threshold for every ICU hour** | sepsis-hour sensitivity is 14–26% in hours 1–24 vs 64% after hour 24; meanwhile 469 of 894 false-alert patients get their first alert in hours 1–6 and false alerts rise with stay length (5% ≤ 24 h, 14% 25–48 h, 29% 49–96 h, 100% > 96 h) |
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
