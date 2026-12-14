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
# tests (56 in total, 10 of them for Phase VI)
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
