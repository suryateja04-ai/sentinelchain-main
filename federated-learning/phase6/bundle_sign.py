"""Signed model bundles with a two-person rule – the deployed parameters cannot be edited by anyone.

A bundle (trees, networks, calibrators, weights, thresholds, preprocessor, config) is released only
when two different people with different roles have signed the SHA-256 manifest of every file:
the ML engineer who produced it and the clinical safety officer who approved it. The agents verify,
before loading, that

  * every file's SHA-256 matches the signed manifest and no file was added or removed, and
  * the manifest carries valid Ed25519 signatures of all required roles from the hospital's trust list.

A single person who edits a threshold, a weight or a tree – or even re-signs the bundle alone – is
therefore detected, and the agents refuse the bundle and answer with the (verified) fallback model.
Private keys never sit next to the bundle; only public keys are in the trust list."""
from __future__ import annotations

import json
import os

from .crypto import Identity, canonical, sha256, verify

SIGFILE = "SIGNATURES.json"
REQUIRED_ROLES = ("ml_engineer", "clinical_safety_officer")


def manifest(folder: str) -> dict:
    files = {}
    for root, _, names in os.walk(folder):
        for n in sorted(names):
            if n == SIGFILE:
                continue
            p = os.path.join(root, n)
            files[os.path.relpath(p, folder)] = sha256(open(p, "rb").read())
    return dict(sorted(files.items()))


def sign_bundle(folder: str, signer: Identity, role: str, version: str):
    sig_f = os.path.join(folder, SIGFILE)
    doc = json.load(open(sig_f)) if os.path.exists(sig_f) else {"version": version, "manifest": manifest(folder), "signatures": []}
    if doc["manifest"] != manifest(folder):
        raise ValueError("bundle changed since the first signature – start a new release")
    doc["signatures"] = [s for s in doc["signatures"] if s["role"] != role]
    doc["signatures"].append({"role": role, "signer": signer.name, "public": signer.public,
                              "signature": signer.sign(canonical({"version": doc["version"], "manifest": doc["manifest"]}))})
    json.dump(doc, open(sig_f, "w"), indent=1)
    return doc


def verify_bundle(folder: str, trust: dict, required=REQUIRED_ROLES) -> dict:
    """trust: role -> list of trusted public keys. Returns {ok, reasons, version}."""
    sig_f = os.path.join(folder, SIGFILE)
    if not os.path.exists(sig_f):
        return {"ok": False, "reasons": ["bundle is not signed"], "version": None}
    doc = json.load(open(sig_f)); reasons = []
    now = manifest(folder)
    changed = [f for f in doc["manifest"] if now.get(f) != doc["manifest"][f]]
    extra = [f for f in now if f not in doc["manifest"]]
    if changed:
        reasons.append(f"file(s) changed or missing: {', '.join(changed)}")
    if extra:
        reasons.append(f"unexpected file(s): {', '.join(extra)}")
    msg = canonical({"version": doc["version"], "manifest": doc["manifest"]})
    signed_roles, signers = set(), {}
    for s in doc["signatures"]:
        trusted = any(s["public"]["sign"] == t["sign"] for t in trust.get(s["role"], []))
        if trusted and verify(s["public"], msg, s["signature"]):
            signed_roles.add(s["role"]); signers[s["role"]] = s["signer"]
    missing = [r for r in required if r not in signed_roles]
    if missing:
        reasons.append(f"missing valid signature of: {', '.join(missing)}")
    if len(set(signers.values())) < len(required) and not missing:
        reasons.append("the same person signed in two roles")
    return {"ok": not reasons, "reasons": reasons, "version": doc["version"], "signed_by": signers}
