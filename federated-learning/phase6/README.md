# Phase VI – Security of hospital data and model parameters, and federated accuracy

The guide asked for three things. This phase adds a security layer for each one, and also tests one more way to improve accuracy taken from the federated-learning literature.

| Guide's requirement | What is implemented | Module |
|---|---|---|
| 1. Hospital A/B data must not be accessed by outsiders | Every patient file is stored encrypted with AES-256-GCM. The data key is itself encrypted under a key made from the hospital's master secret with scrypt. Every message between a hospital and the server is encrypted (X25519 + HKDF + AES-256-GCM) and signed (Ed25519). | `vault.py`, `crypto.py` |
| 2. Data must not be accessed inside the hospital by unauthorised users | Login needs a password (stored only as a salted scrypt hash) and a 6-digit one-time code (TOTP, RFC 6238). Five failures lock the account; sessions time out. Access depends on the role and the ward (RBAC + ABAC), with separation of duties. Analysts see only pseudonymised records. Break-glass access needs a written reason and is flagged for review. Every request goes into a hash-chained, signed audit log. | `access.py`, `ledger.py` |
| 3. No person can edit the model parameters | Each update is encrypted and signed with the hospital's own key, and is bound to the round, to the global model it was trained from, and to a one-time number. The server signs the global model it sends out. Each round is written to a signed hash-chain ledger, and an auditor recomputes every aggregate from it. A deployed model bundle needs two signatures (ML engineer and clinical safety officer); the agents refuse an unsigned or changed bundle and switch to the verified fallback. | `secure_fl.py`, `bundle_sign.py`, `secure_agents.py` |
| Accuracy from federated papers | Federated gradient-boosted trees: the hospitals agree on shared bin edges and add up gradient histograms, so the trees learn from both hospitals' patients without any patient row leaving its hospital. | `fed_trees.py` |

## Run

```bash
# tests (54 in total, 8 of them for Phase VI)
python -m pytest -q tests/
# security demonstration on the real PhysioNet files -> results/security_demo.json
python -m phase6.demo_security --data <PhysioNet> --ids <phase5/verify> --work <private scratch> --out phase6/results
# federated tree experiment (3 seeds, validation only) -> results/fed_trees.json
python -m phase6.fed_trees --cache <stage2 cache> --ids <phase5/verify> --out <folder>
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
