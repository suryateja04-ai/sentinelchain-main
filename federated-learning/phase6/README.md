# Phase VI – Security of hospital data and model parameters, and higher accuracy

The guide asked for three things. This phase adds a security layer for each one, and improves accuracy with two ideas from the literature: federated tree boosting and the vital-sign signature features of the PhysioNet 2019 winning entry.

| Guide's requirement | What is implemented | Module |
|---|---|---|
| 1. Hospital A/B data must not be accessed by outsiders | Every patient file is stored encrypted with AES-256-GCM. The data key is itself encrypted under a key made from the hospital's master secret with scrypt. Every message between a hospital and the server is encrypted (X25519 + HKDF + AES-256-GCM) and signed (Ed25519). | `vault.py`, `crypto.py` |
| 2. Data must not be accessed inside the hospital by unauthorised users | Login needs a password (stored only as a salted scrypt hash) and a 6-digit one-time code (TOTP, RFC 6238). Five failures lock the account; sessions time out. Access depends on the role and the ward (RBAC + ABAC), with separation of duties. Analysts see only pseudonymised records. Break-glass access needs a written reason and is flagged for review. Every request goes into a hash-chained, signed audit log. | `access.py`, `ledger.py` |
| 3. No person can edit the model parameters | Each update is encrypted and signed with the hospital's own key, and is bound to the round, to the global model it was trained from, and to a one-time number. The server signs the global model it sends out. Each round is written to a signed hash-chain ledger, and an auditor recomputes every aggregate from it. A deployed model bundle needs two signatures (ML engineer and clinical safety officer); the agents refuse an unsigned or changed bundle and switch to the verified fallback. | `secure_fl.py`, `bundle_sign.py`, `secure_agents.py` |
| Accuracy from federated papers | Federated gradient-boosted trees: the hospitals agree on shared bin edges and add up gradient histograms, so the trees learn from both hospitals' patients without any patient row leaving its hospital. Combined with seed averaging and 84 causal signature features (how each vital sign and every pair of vital signs moved over the last 6 and 12 h), this was adopted by a pre-registered two-stage rule and is the model the agents now run. | `fed_trees.py`, `signature.py`, `fed_trees_plus.py`, `build_bundle.py` |

## Run

```bash
# tests (60 in total, 14 of them for Phase VI)
python -m pytest -q tests/
# security demonstration on the real PhysioNet files -> results/security_demo.json
python -m phase6.demo_security --data <PhysioNet> --ids <phase5/verify> --work <private scratch> --out phase6/results
# test 1: federated trees vs per-hospital trees (3 seeds, validation only) -> results/fed_trees.json
python -m phase6.fed_trees --cache <stage2 cache> --ids <phase5/verify> --out <folder>
# test 2 (rule: results/accuracy_rule.json, saved before any result): one training run per call, then the evaluation
for r in F3:0 F3:1 F3:2 W3:0 W3:1 W3:2; do python -m phase6.fed_trees_plus --data <PhysioNet> --cache <stage2 cache> --ids <phase5/verify> \
    --rule phase6/results/accuracy_rule.json --out <folder> --train $r; done
PHASE3_CONFIRM=1 python -m phase6.fed_trees_plus ... --out <folder>            # stage 1 on validation, stage 2 once on dev_confirm
# build, verify and sign the adopted bundle (W3 runs repeated with --keep-models <dir>)
python -m phase6.build_bundle --cache <stage2 cache> --ids <phase5/verify> --models <dir> --runs <folder> --keys <approvers' keys> \
    --out phase6/bundles/phase6_fedtrees_sig
# real-time replay: validation patients fed to the agents one hour at a time -> results/realtime_replay.json
python -m phase6.realtime_replay --data <PhysioNet> --primary phase6/bundles/phase6_fedtrees_sig --fallback phase5/bundles/phase4_proposed \
    --out phase6/results --per-hospital 200
# secure aggregation: networks (plain vs masked, attacks, audit) and trees (bin edges + histogram boosting) -> results/secure_aggregation.json
python -m phase6.demo_secagg --data <PhysioNet> --cache <stage2 cache> --ids <phase5/verify> --sig <signature_rows.npz> --work <private scratch> --out <folder> --part all
# unseen-hospital test: train on one hospital only, then score on the other and adapt with k local patients -> results/unseen_hospital.json
for t in A:trees A:nets B:trees B:nets; do python -m phase6.unseen_hospital --data <PhysioNet> --cache <stage2 cache> --ids <phase5/verify> \
    --sig <signature_rows.npz> --out <folder> --train $t; done
python -m phase6.unseen_hospital ... --out <folder> --fedplus <fed_trees_plus folder>
# ablation study on validation (saved scores only) -> results/ablation.json
python -m phase6.ablation --ids <phase5/verify> --fedplus <fed_trees_plus folder> --out phase6/results
```

The vaults, private keys and audit logs stay in the `--work` folder. Only these are committed:
- aggregate results;
- the public trust list (`trust.json`);
- the bundles' `SIGNATURES.json` (public keys and signatures).

The signing keys are demo keys. In a real deployment, each approver keeps their private key on their own device (for example a smart card or a hardware security module), and each hospital's master secret is held in its key-management service.

## Results on the real data (`results/security_demo.json`)

- **Vaults.** All 40,336 files were encrypted, and every one came back identical after decryption. No values are readable on disk. The vault refused a wrong master secret, opening by the other hospital, a changed byte and a swapped file.
- **Access.** A role × ward matrix of 7 accounts × 7 actions was tested. These were all refused:
  - an outsider;
  - no session token, or a forged one;
  - a wrong one-time code;
  - a locked account;
  - an account from the other hospital;
  - an idle session;
  - break-glass without a reason.

  Break-glass with a reason is allowed and flagged. Editing or deleting an audit entry is detected.
- **Secure federated training.** This ran on the Event-LSTM with 2,500 train_dev patients per hospital, which the ML engineer read through the gateway. The injected attacks were:
  - a changed update;
  - a forged hospital;
  - a replayed update;
  - a changed global model;
  - an abnormally scaled update.

  All were refused. The independent audit verified the chain, every signature and every recomputed aggregate. An edited stored update, an edited ledger hash, and a model swap by the server operator who then re-signed the whole ledger were all detected. The protection costs about 2 ms per message.
- **Bundles.** These were all refused:
  - an edited threshold;
  - one changed byte;
  - an extra file;
  - a single-person re-signing;
  - one person signing in both roles;
  - signatures from outsider keys.

  With a changed primary bundle, the agents answered with the verified Phase-III fallback.

## Accuracy results

**Test 1** – federated trees vs per-hospital trees inside the same ensemble (validation, each seed on its own; rule: 95% CI above zero in every seed) – `results/fed_trees.json`:

| Seed | Per-hospital trees | Federated trees | Change, points [95% CI] |
|---|---|---|---|
| 0 | 60.3% | 62.3% | +2.0 [-0.9, +5.0] |
| 1 | 59.4% | 62.8% | +3.4 [+0.7, +6.3] |
| 2 | 60.5% | 63.2% | +2.7 [-0.5, +5.9] |

Better in every seed but not reliably in every seed, so not adopted on its own.

**Test 2** – rule saved before any result (`results/accuracy_rule.json`); F3 = federated trees averaged over 3 seeds, W3 = F3 + 84 signature features – `results/fed_trees_plus.json`.

Stage 1, validation (cross-fitted):

| System | Warned before onset | Utility | Change vs Phase IV, points [95% CI] | Rule |
|---|---|---|---|---|
| Phase IV | 60.3% | 0.380 | – | – |
| F3 | 63.2% | 0.401 | +2.9 [-0.2, +6.3] | fails |
| W3 | 63.9% | 0.402 | +3.6 [+0.5, +6.8] | passes |

Stage 2, sealed dev_confirm (234 sepsis, 3,057 non-sepsis patients), scored once with thresholds, calibration and weights fixed on validation:

| Measure (15% false-alert setting) | Phase IV | Phase VI (W3) | Change [95% CI] |
|---|---|---|---|
| Sepsis patients warned before onset | 61.1% | 62.8% | +1.8 [-2.1, +5.6] |
| Warned ≥ 6 h before onset | 48.3% | 50.0% | +1.7 [-1.7, +5.1] |
| Non-sepsis patients with a false alert | 15.4% | 14.9% | -0.5 [-1.4, +0.3] |
| Utility (official challenge score) | 0.367 | 0.388 | +0.021 [+0.002, +0.041] |
| AUROC / AUPRC (hourly) | 0.830 / 0.118 | 0.835 / 0.143 | – |
| Hourly accuracy | 91.1% | 91.4% | – |
| Median warning time | 31 h | 25 h | – |

All four adoption conditions held, so **W3 is adopted**. The utility gain is reliable; the gain in warned patients is smaller than on validation and its interval includes zero. The median warning time is shorter (31 h → 25 h): of the 134 sepsis patients both models warn, 37 are warned earlier, 56 at the same hour and 41 later (median change 0 h); 13 patients are warned only by the new model (6 of them less than 6 h before onset) and 9 only by Phase IV.

Every alert budget (thresholds from validation, applied unchanged to dev_confirm; `results/reliability_phase6.json`):

| False-alert budget | Phase IV warned | Phase VI warned | Phase IV utility | Phase VI utility |
|---|---|---|---|---|
| 10% | 53.4% | 56.8% | 0.349 | 0.356 |
| 15% | 61.1% | 62.8% | 0.368 | 0.389 |
| 20% | 66.7% | 69.2% | 0.384 | 0.406 |
| 25% | 70.1% | 72.6% | 0.392 | 0.414 |
| 30% | 75.2% | 77.4% | 0.397 | 0.412 |

The adopted model is in `bundles/phase6_fedtrees_sig`. `build_bundle.py` writes it only after checking that the kept trees reproduce the tested scores (max difference 1.8e-7) and that the bundle reproduces the dev_confirm result exactly. Both approvers then sign it. The agents compute the signature features live and load the bundle only with both signatures; the Phase-IV bundle is the fallback. Full metrics: `results/final_metrics_phase6.json`.

## Real-time replay (`results/realtime_replay.json`)

400 validation patients (200 sepsis, 200 non-sepsis; 19,614 patient-hours) were fed to the agents one ICU hour at a time. The agents ran the deployed model `phase6-fedtrees-signature-20261214`, with `phase4-proposed-20261204` as the fallback. At each hour only the rows up to that hour existed.

- Live risk vs. the offline risk for the same hour: largest difference 5.0e-06.
- Alerts identical for 400/400 patients; notifications (12 h cooldown) identical for 400/400 patients.
- Time per new hour: median 68 ms, 95th percentile 114 ms, maximum 416 ms. With the explanation, median 198 ms.
- The fallback was never used.

So the accuracy measured on the sealed cohorts holds for the system running live. The sample is half sepsis by design, so its warning counts are not accuracy estimates. This is a replay of recorded PhysioNet data. The system has not been run on a live hospital feed; the portal's live clinician dashboard is a simulation.

## Secure aggregation (`secure_agg.py`, `secagg_trees.py`, `results/secure_aggregation.json`)

Signatures stop outsiders from changing an update, but the server still saw each hospital's update. With secure aggregation (pairwise masking, Bonawitz et al., ACM CCS 2017) the server sees only the **sum**:

1. Each round, every hospital makes a one-time X25519 key, signs it with its Ed25519 identity key, and the server relays the signed keys. A hospital refuses to continue if a peer's key is not signed by that peer, so the server cannot swap keys.
2. Each pair of hospitals derives the same seed (X25519 → HKDF, bound to protocol, round, global-model hash and the pair) and expands it with ChaCha20 into a mask the size of the update. The lower-numbered hospital adds the mask, the other subtracts it (fixed point 2^32, arithmetic modulo 2^64).
3. Each hospital first checks its own update (finite, norm), then sends `n_i · Δ_i + masks`, still encrypted and signed.
4. The server adds the masked updates. The masks cancel and the exact weighted sum appears; dividing by Σn_i gives FedAvg. A round with a missing or refused hospital is dropped and repeated with new keys (no partial sums). The server discards a round whose aggregate norm is more than 3× the median of earlier rounds.
5. The ledger stores the hashes of the masked updates; the auditor re-adds them and checks the global model.
6. For the trees, the bin-edge count histograms and every gradient/hessian histogram are summed the same way.

Results on the real data:
- **Networks** (Event-LSTM, 2,500 patients per hospital, 4 rounds): plain and secure training give the same model. Validation AUROC per round is identical (largest difference 2.9e-8; largest parameter difference 1.5e-8). What the server sees has correlation −0.001 with the true update, and none of its values lie inside the true value range. Attacks: a changed update, a replayed update and a swapped key each made the round drop; a forged extra update was refused; a dropped-out hospital made the round drop; a 10× scaled update made the aggregate 11.2× larger than usual and the round was discarded. The audit passed and an insider edit of a stored masked update was detected. Cost: the update is 245 KB instead of 122 KB, and masking takes 0.5 ms.
- **Trees** (719,199 rows, 343 features): securely agreed bin edges are identical to the plain ones and to the signed bundle's edges. A histogram-boosting model (10 trees, depth 3) grown from secure sums is identical to the plain and pooled model (largest score difference 4e-11).

Limits: with only two hospitals, each one can work out the other's update by subtracting its own from the sum, so the protection is against the server and outsiders. It grows with the number of hospitals. Per-feature minimum and maximum (used to place the histogram bins) are still sent unmasked. Secure aggregation hides individual updates but not what the final model has learned; for that, differential privacy would be needed. We describe it but do not use it, because with two hospitals the noise needed would cost too much accuracy.

## Unseen-hospital test (`unseen_hospital.py`, `results/unseen_hospital.json`)

Each hospital in turn plays a hospital the system has never seen. Trees (W3 recipe, seed 0, own bin edges), Event-LSTM and Transformer (5 rounds, one unit), preprocessing, calibration, weights and threshold are all fitted on the other hospital only, then scored on the new hospital's validation patients. The new hospital then adapts with k of its own labelled train_dev patients (k = 250, 500, 1,000, 2,000 with 5 random draws, or all): re-set the threshold; re-fit calibration, weights and threshold; or continue boosting the XGBoost members on half of the k patients and fit the ensemble on the other half. The reference is the adopted federated system at the same hospital. Changes are paired patient bootstraps (for k with 5 draws, on per-patient flags averaged over the draws). Nothing here changes the adopted model.

**New hospital B** (models trained on A; 181 sepsis / 3,019 non-sepsis validation patients)

| System | Warned | False alerts | Utility | AUROC | Change in warned vs reference, points [95% CI] |
|---|---|---|---|---|---|
| B inside the federation (reference) | 70.2% | 14.8% | 0.415 | 0.866 | – |
| trained on A only | 42.5% | 5.7% | 0.257 | 0.795 | -27.6 [-34.8, -21.0] |
| + 250 local patients: threshold re-set (5 draws) | 53.3% | 15.5% | 0.283 | 0.795 | -16.9 [-23.3, -10.6] |
| + all 9,248 local patients: calibration + weights + threshold | 51.9% | 15.1% | 0.291 | 0.801 | -18.3 [-24.9, -12.2] |
| + all local patients: XGBoost fine-tuned (50 rounds) | 60.2% | 13.0% | 0.343 | 0.849 | -9.9 [-15.5, -4.4] |

**New hospital A** (models trained on B; 262 sepsis / 2,992 non-sepsis validation patients)

| System | Warned | False alerts | Utility | AUROC | Change in warned vs reference, points [95% CI] |
|---|---|---|---|---|---|
| A inside the federation (reference) | 60.7% | 14.9% | 0.392 | 0.828 | – |
| trained on B only | 69.1% | 36.6% | 0.316 | 0.761 | +8.4 [+2.7, +14.1] |
| + 250 local patients: threshold re-set (5 draws) | 44.6% | 14.4% | 0.238 | 0.761 | -16.1 [-21.3, -10.7] |
| + all 9,404 local patients: calibration + weights + threshold | 47.3% | 14.5% | 0.289 | 0.771 | -13.4 [-18.3, -8.4] |
| + all local patients: XGBoost fine-tuned (50 rounds) | 48.9% | 15.1% | 0.266 | 0.784 | -11.8 [-16.8, -6.5] |

Findings:
1. The threshold does not transfer: trained on A, the system gave B only 5.7% false alerts (and warned 42.5%); trained on B, it gave A 36.6% false alerts. AUROC fell by about 0.07 at both hospitals, the same size of drop as published external validations.
2. Re-setting the threshold on 250 local patients with known outcomes brings the false-alert rate back to the 15% budget. More local patients do not change it.
3. Even all local patients with fine-tuned trees stay 10–12 points below the same hospital inside the federation. Training together is what gives the accuracy.

Recipe for the partner hospital: (1) run silently on at least 250 of its own past stays and re-set the threshold; (2) join the federation through secure aggregation; (3) keep the false-alert monitoring on.

## Ablation study (`ablation.py`, `results/ablation.json`)

Each row removes or replaces one part of the adopted system. It is scored on the 443 sepsis and 6,011 non-sepsis validation patients with the same cross-fitted procedure as every phase. Each row is compared with the full system by a paired patient bootstrap. Only saved validation scores are used, and nothing here changes the adopted model. The last row is measured against the Phase-IV system.

| System | Warned | False alerts | Utility | AUROC | Δ warned, points [95% CI] | Δ utility [95% CI] |
|---|---|---|---|---|---|---|
| Full system (adopted) | 63.9% | 14.9% | 0.402 | 0.849 | – | – |
| − signature features | 63.2% | 14.9% | 0.401 | 0.848 | -0.7 [-2.0, +0.5] | -0.001 [-0.008, +0.005] |
| − federated trees (per-hospital trees) | 60.3% | 14.9% | 0.380 | 0.841 | -3.6 [-6.8, -0.5] | -0.022 [-0.038, -0.007] |
| − seed averaging (one training seed) | 63.4% | 14.9% | 0.400 | 0.849 | -0.4 [-1.7, +0.8] | -0.003 [-0.007, +0.001] |
| − XGBoost ×5 | 63.4% | 14.8% | 0.406 | 0.848 | -0.4 [-2.0, +1.1] | +0.003 [-0.006, +0.014] |
| − LightGBM | 63.7% | 14.9% | 0.380 | 0.848 | -0.2 [-1.8, +1.1] | -0.023 [-0.034, -0.013] |
| − Event-LSTM | 63.9% | 14.9% | 0.401 | 0.849 | +0.0 [-1.1, +1.1] | -0.001 [-0.005, +0.003] |
| − Transformer | 63.4% | 14.9% | 0.404 | 0.849 | -0.4 [-1.1, +0.0] | +0.002 [-0.000, +0.004] |
| trees only (XGBoost + LightGBM) | 63.2% | 14.7% | 0.397 | 0.849 | -0.7 [-2.0, +0.5] | -0.005 [-0.011, +0.000] |
| networks only (Event-LSTM + Transformer) | 53.3% | 14.9% | 0.268 | 0.802 | -10.6 [-14.7, -6.5] | -0.135 [-0.170, -0.101] |
| XGBoost ×5 alone | 63.4% | 14.7% | 0.373 | 0.847 | -0.4 [-2.3, +1.6] | -0.030 [-0.042, -0.018] |
| LightGBM alone | 63.2% | 14.8% | 0.402 | 0.846 | -0.7 [-2.5, +0.9] | -0.001 [-0.011, +0.011] |
| Event-LSTM alone | 53.3% | 14.7% | 0.244 | 0.792 | -10.6 [-14.5, -6.3] | -0.159 [-0.194, -0.125] |
| Transformer alone | 48.1% | 14.8% | 0.216 | 0.786 | -15.8 [-20.3, -11.3] | -0.188 [-0.221, -0.151] |
| − learned weights (equal weights) | 63.2% | 14.9% | 0.392 | 0.844 | -0.7 [-3.4, +1.8] | -0.010 [-0.024, +0.003] |
| − calibration and weights (raw average) | 58.0% | 14.9% | 0.343 | 0.821 | -5.9 [-9.5, -2.5] | -0.060 [-0.085, -0.034] |
| − per-hospital threshold (one shared threshold) | 64.8% | 14.9% | 0.402 | 0.849 | +0.9 [+0.0, +2.0] | -0.001 [-0.004, +0.002] |
| Phase-IV system: − patient-balanced LightGBM | 60.5% | 14.8% | 0.352 | 0.838 | +0.2 [-1.8, +2.5] | -0.028 [-0.042, -0.015] |

- Federated trees are the largest single gain: per-hospital trees warn 3.6 points fewer (CI −6.8 to −0.5).
- The trees carry the accuracy. Calibration is what makes averaging work: a raw average loses 5.9 points.
- Removing any one model costs under one point. Without LightGBM, utility falls by 0.023.
- Signature features and seed averaging give small gains on validation that are not significant on their own.
- One shared threshold would push Hospital A above the 15% false-alert budget.
- A trees-only system is within 0.7 points of the full system (CI −2.0 to +0.5). Whether to simplify should be decided later, on new sealed patients.

## Standards behind the choices

- **AES-256-GCM:** NIST SP 800-38D.
- **Ed25519:** RFC 8032.
- **X25519:** RFC 7748.
- **HKDF:** RFC 5869.
- **scrypt:** RFC 7914.
- **TOTP:** RFC 6238.
- **Role-based access control:** the NIST RBAC model.

Together these cover the technical safeguards that health-data rules ask for: access control, audit controls, integrity, person authentication and transmission security (HIPAA Security Rule §164.312). They also meet the "reasonable security safeguards" duty of India's DPDP Act 2023.

This is a research prototype; it has not been certified.
