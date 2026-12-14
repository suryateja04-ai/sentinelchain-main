"""Phase VI security tests: data at rest, access inside the hospital, tamper-proof parameters."""
import json
import os
import time

import numpy as np
import pytest
import torch

from phase6.access import AccessDenied, DataGateway, totp, ward_of
from phase6.bundle_sign import sign_bundle, verify_bundle
from phase6.crypto import Identity, SecurityError, seal, unseal
from phase6.fed_trees import apply_bins, federated_bin_edges, gradient_histogram
from phase6.ledger import HashChainLog
from phase6.secure_fl import SecureFederatedServer, SecureHospitalClient, audit_rounds, state_hash
from phase6.vault import HospitalVault

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

HEADER = "HR|O2Sat|Temp|SBP|MAP|DBP|Resp|EtCO2|BaseExcess|HCO3|FiO2|pH|PaCO2|SaO2|AST|BUN|Alkalinephos|Calcium|Chloride|Creatinine|Bilirubin_direct|Glucose|Lactate|Magnesium|Phosphate|Potassium|Bilirubin_total|TroponinI|Hct|Hgb|PTT|WBC|Fibrinogen|Platelets|Age|Gender|Unit1|Unit2|HospAdmTime|ICULOS|SepsisLabel"


def psv(unit1, rows=3):
    lines = [HEADER]
    for t in range(rows):
        v = ["80", "97", "37", "120", "80", "60", "18"] + ["NaN"] * 27 + ["60", "1", str(unit1), str(1 - unit1), "-1", str(t + 1), "0"]
        lines.append("|".join(v))
    return ("\n".join(lines) + "\n").encode()


# ------------------------------------------------------------------ crypto
def test_envelope_confidential_signed_and_tamper_evident():
    a, srv, out = Identity("A"), Identity("server"), Identity("outsider")
    env = seal(a, srv.public, {"round": 1}, b"secret weights")
    assert b"secret weights" not in json.dumps(env).encode()
    assert unseal(srv, a.public, env)[1] == b"secret weights"
    with pytest.raises(Exception):
        unseal(out, a.public, env)                                   # outsider cannot decrypt
    bad = dict(env); bad["ciphertext"] = ("B" if env["ciphertext"][5] != "B" else "C").join([env["ciphertext"][:5], env["ciphertext"][6:]])
    with pytest.raises(SecurityError):
        unseal(srv, a.public, bad)                                   # modified in transit
    with pytest.raises(SecurityError):
        unseal(srv, Identity("A").public, env)                       # not the registered sender


# ------------------------------------------------------------------ vault (outsiders)
def test_vault_encrypts_and_detects_tampering(tmp_path):
    v = HospitalVault.create(str(tmp_path / "A"), "A", b"master-secret-A")
    v.put("p1.psv", psv(1), {"ward": "MICU"}); v.put("p2.psv", psv(0), {"ward": "SICU"}); v.save()
    raw = open(tmp_path / "A" / "p1.psv.enc", "rb").read()
    assert b"HR|O2Sat" not in raw and b"80|97" not in raw
    assert HospitalVault(str(tmp_path / "A"), "A", b"master-secret-A").get("p1.psv") == psv(1)
    with pytest.raises(SecurityError):
        HospitalVault(str(tmp_path / "A"), "A", b"wrong-secret")
    with pytest.raises(SecurityError):
        HospitalVault(str(tmp_path / "A"), "B", b"master-secret-A")  # another hospital
    blob = bytearray(raw); blob[30] ^= 1
    open(tmp_path / "A" / "p1.psv.enc", "wb").write(bytes(blob))
    with pytest.raises(SecurityError):
        v.get("p1.psv")
    os.replace(tmp_path / "A" / "p2.psv.enc", tmp_path / "A" / "p1.psv.enc")   # swap files
    with pytest.raises(SecurityError):
        v.get("p1.psv")


# ------------------------------------------------------------------ ledger
def test_hash_chain_detects_edit_delete_and_forgery(tmp_path):
    owner = Identity("hospital-A"); p = str(tmp_path / "log.jsonl")
    log = HashChainLog(p, owner)
    for i in range(5):
        log.append({"i": i})
    assert log.verify()["ok"]
    lines = open(p).read().splitlines()
    e = json.loads(lines[2]); e["event"]["i"] = 99
    open(p, "w").write("\n".join(lines[:2] + [json.dumps(e)] + lines[3:]) + "\n")
    r = log.verify(); assert not r["ok"] and r["broken_at"] == 2
    open(p, "w").write("\n".join(lines[:2] + lines[3:]) + "\n")                       # delete an entry
    assert not log.verify()["ok"]
    forger = HashChainLog(str(tmp_path / "f.jsonl"), Identity("hospital-A"))          # recompute chain with another key
    for i in range(5):
        forger.append({"i": i})
    assert not HashChainLog(str(tmp_path / "f.jsonl"), owner_public=owner.public).verify()["ok"]


# ------------------------------------------------------------------ access inside the hospital
@pytest.fixture
def gateway(tmp_path):
    v = HospitalVault.create(str(tmp_path / "vault"), "A", b"m")
    v.put("p1.psv", psv(1), {"ward": ward_of(psv(1))}); v.put("p2.psv", psv(0), {"ward": ward_of(psv(0))}); v.save()
    g = DataGateway("A", v, HashChainLog(str(tmp_path / "audit.jsonl"), Identity("A-audit")))
    otp = {"admin": g.add_user(None, "admin", "Adm!n-pass-1", "administrator")}
    tok = g.login("admin", "Adm!n-pass-1", totp(otp["admin"]))
    for name, role, wards in (("drmicu", "clinician", ["MICU"]), ("nurse", "nurse", ["SICU"]), ("analyst", "data_analyst", []),
                              ("mleng", "ml_engineer", []), ("drB", "clinician", ["MICU"])):
        otp[name] = g.add_user(tok, name, f"{name}-Pass-123", role, wards, hospital="B" if name == "drB" else None)
    return g, otp


def login(g, otp, name):
    return g.login(name, f"{name}-Pass-123", totp(otp[name]))


def test_ward_rules_break_glass_and_roles(gateway):
    g, otp = gateway
    assert ward_of(psv(1)) == "MICU" and ward_of(psv(0)) == "SICU"
    doc = login(g, otp, "drmicu")
    assert g.read_record(doc, "p1.psv").x.shape == (3, 39)                 # own ward
    with pytest.raises(AccessDenied):
        g.read_record(doc, "p2.psv")                                        # other ward
    g.read_record(doc, "p2.psv", break_glass="patient collapsed in corridor, covering SICU")
    assert g.audit.entries[-1]["event"]["review_required"] is True
    nurse = login(g, otp, "nurse")
    with pytest.raises(AccessDenied):
        g.read_record(nurse, "p1.psv")
    with pytest.raises(AccessDenied):
        g.read_record(nurse, "p1.psv", break_glass="nurses cannot use break-glass access")
    an = login(g, otp, "analyst")
    with pytest.raises(AccessDenied):
        g.read_record(an, "p1.psv")
    p = g.read_deidentified(an, "p1.psv")
    assert p.pid.startswith("P-") and "p1" not in p.pid
    admin = g.login("admin", "Adm!n-pass-1", totp(otp["admin"]))
    with pytest.raises(AccessDenied):
        g.read_deidentified(admin, "p1.psv")                                # admins never see patient data
    with pytest.raises(AccessDenied):
        g.training_records(doc)
    assert len(g.training_records(login(g, otp, "mleng"))) == 2


def test_authentication_lockout_other_hospital_and_audit(gateway):
    g, otp = gateway
    with pytest.raises(AccessDenied):
        g.login("drmicu", "drmicu-Pass-123", "000000" if totp(otp["drmicu"]) != "000000" else "111111")   # wrong second factor
    with pytest.raises(AccessDenied):
        login(g, otp, "drB")                                                # account of another hospital
    for _ in range(5):
        with pytest.raises(AccessDenied):
            g.login("nurse", "wrong", totp(otp["nurse"]))
    with pytest.raises(AccessDenied):
        login(g, otp, "nurse")                                              # locked even with the right password
    with pytest.raises(AccessDenied):
        g.read_record("forged-token", "p1.psv")
    tok = login(g, otp, "drmicu")
    g.sessions[next(iter(k for k, s in g.sessions.items() if s["user"] == "drmicu"))]["seen"] -= 3600
    with pytest.raises(AccessDenied):
        g.read_record(tok, "p1.psv")                                        # idle session expired
    denied = [e for e in g.audit.entries if e["event"].get("decision") == "denied"]
    assert len(denied) >= 9 and g.audit.verify()["ok"]
    pats = [e["event"].get("patient") for e in g.audit.entries]
    assert all(p is None or p.startswith("P-") for p in pats) and not any("p1.psv" in json.dumps(e["event"]) for e in g.audit.entries)


# ------------------------------------------------------------------ tamper-proof parameters
def _state(v):
    return {"w": torch.full((4, 3), float(v)), "b": torch.zeros(3)}


def test_secure_round_rejects_replay_mitm_forgery_and_stale(tmp_path):
    srv_id, ids = Identity("server"), {h: Identity(h) for h in "AB"}
    server = SecureFederatedServer(srv_id, {h: ids[h].public for h in "AB"}, {"A": 100, "B": 100}, str(tmp_path / "ledger.jsonl"))
    cl = {h: SecureHospitalClient(None, ids[h], srv_id.public) for h in "AB"}
    g = _state(0.0)
    sent = server.broadcast(g, "r1")
    hdr, gs = cl["A"].receive_global(sent["A"])
    assert state_hash(gs) == state_hash(g)
    envA = cl["A"].make_update(hdr, _state(0.1), 60); envB = cl["B"].make_update(cl["B"].receive_global(sent["B"])[0], _state(0.2), 40)
    new, rep = server.receive([("A", envA), ("B", envB)], g)
    assert all(r["status"] == "accepted" for r in rep)
    assert torch.allclose(new["w"], torch.full((4, 3), 0.14))
    sent2 = server.broadcast(new, "r2"); h2 = cl["A"].receive_global(sent2["A"])[0]
    mitm = dict(cl["B"].make_update(cl["B"].receive_global(sent2["B"])[0], _state(0.2), 40)); mitm["ciphertext"] = "A" + mitm["ciphertext"][1:] if mitm["ciphertext"][0] != "A" else "B" + mitm["ciphertext"][1:]
    forged = SecureHospitalClient(None, Identity("A"), srv_id.public).make_update(h2, _state(9.0), 60)
    stale = cl["A"].make_update(hdr, _state(0.1), 60)                       # trained from round 1's model
    _, rep2 = server.receive([("A", envA), ("B", mitm), ("A", forged), ("A", stale), ("C", envA)], new)
    reasons = " | ".join(r["reasons"][0] for r in rep2)
    assert all(r["status"] == "rejected" for r in rep2)
    for word in ("stale round", "signature invalid", "unknown sender"):
        assert word in reasons
    bad_global = dict(sent2["B"]); bad_global["ciphertext"] = "x" + bad_global["ciphertext"][1:]
    with pytest.raises(SecurityError):
        cl["B"].receive_global(bad_global)                                  # hospital refuses an altered global model
    audit = audit_rounds(server, str(tmp_path / "ledger.jsonl"), srv_id.public)
    assert audit["ok"] and audit["rounds"][0]["aggregate_matches_ledger"]


def test_bundle_two_person_rule(tmp_path):
    b = tmp_path / "bundle"; b.mkdir()
    (b / "config.json").write_text(json.dumps({"thresholds": {"A": 0.047}})); (b / "trees.bin").write_bytes(b"\x01\x02")
    eng, cso, mallory = Identity("eng"), Identity("cso"), Identity("mallory")
    trust = {"ml_engineer": [eng.public], "clinical_safety_officer": [cso.public]}
    sign_bundle(str(b), eng, "ml_engineer", "v1")
    assert not verify_bundle(str(b), trust)["ok"]                           # one signature is not enough
    sign_bundle(str(b), cso, "clinical_safety_officer", "v1")
    assert verify_bundle(str(b), trust)["ok"]
    (b / "config.json").write_text(json.dumps({"thresholds": {"A": 0.5}}))
    r = verify_bundle(str(b), trust)
    assert not r["ok"] and "config.json" in r["reasons"][0]
    (b / "config.json").write_text(json.dumps({"thresholds": {"A": 0.047}}))
    assert verify_bundle(str(b), trust)["ok"]
    sign_bundle(str(b), mallory, "clinical_safety_officer", "v1")           # untrusted key replaces a signature
    assert not verify_bundle(str(b), trust)["ok"]


def test_federated_bins_need_only_aggregates_and_histograms_add():
    rng = np.random.default_rng(0)
    XA, XB = rng.normal(size=(500, 3)), rng.normal(2, 1, size=(300, 3)); XA[::7, 1] = np.nan
    edges, comm = federated_bin_edges([XA, XB])
    assert comm["numbers_sent_per_hospital"] == 2 * 3 + 3 * 4096          # ranges + histograms, no rows
    bA, bB = apply_bins(XA, edges), apply_bins(XB, edges)
    assert np.isnan(bA[::7, 1]).all() and np.nanmax(bA) <= 255
    gA, hA = rng.normal(size=500), rng.random(500); gB, hB = rng.normal(size=300), rng.random(300)
    for j in range(3):
        sa, sb = gradient_histogram(bA, gA, hA, j, 256), gradient_histogram(bB, gB, hB, j, 256)
        pooled = gradient_histogram(np.vstack([bA, bB]), np.r_[gA, gB], np.r_[hA, hB], j, 256)
        assert np.allclose(sa[0] + sb[0], pooled[0]) and np.allclose(sa[1] + sb[1], pooled[1])


# ---------------------------------------------------------------- Phase-VI accuracy: signature features and adopted bundle
def test_signature_features_exact_and_causal():
    import itertools
    from phase6.signature import VITALS, WINDOWS, _path, signature_features, signature_names
    from fedsepsis.config import FEATURES
    rng = np.random.default_rng(1); T = 25
    x = np.full((T, len(FEATURES)), np.nan, np.float32)
    for v in VITALS:
        c = rng.normal(size=T).cumsum(); c[rng.random(T) < 0.4] = np.nan; x[:, FEATURES.index(v)] = c
    F = signature_features(x); names = signature_names()
    assert F.shape == (T, 84) and len(names) == 84
    P = np.stack([_path(x[:, FEATURES.index(v)].astype(float)) for v in VITALS], 1)
    for t in (0, 5, 13, 24):
        for L in WINDOWS:
            W = P[max(0, t - L + 1):t + 1]; W = W - W[0]
            for i, j in itertools.combinations(range(len(VITALS)), 2):        # Levy area of every pair, by definition
                la = 0.5 * sum(W[k - 1, i] * (W[k, j] - W[k - 1, j]) - W[k - 1, j] * (W[k, i] - W[k - 1, i]) for k in range(1, len(W)))
                assert abs(F[t, names.index(f"sig{L}_levy_{VITALS[i]}_{VITALS[j]}")] - la) < 1e-4
    assert np.array_equal(signature_features(x[:11]), F[:11])                # row t never uses later rows


B6 = os.path.join(ROOT, "phase6", "bundles", "phase6_fedtrees_sig")


@pytest.mark.skipif(not os.path.isdir(B6), reason="Phase-VI bundle not built")
def test_phase6_bundle_signed_causal_and_explained():
    from phase5.agents import OrchestratorV5
    from phase5.predictor import BundlePredictor
    from phase6.bundle_sign import verify_bundle
    trust = json.load(open(os.path.join(ROOT, "phase6", "trust.json")))["trust"]
    assert verify_bundle(B6, trust)["ok"]
    p = BundlePredictor(B6)
    rng = np.random.default_rng(0); x = np.full((30, 39), np.nan, np.float32)
    x[:, :7] = np.array([90, 96, 37.2, 120, 80, 65, 20]) + rng.normal(0, 3, (30, 7)); x[::8, 10] = 11
    full = p.predict(x, "A")["risk"]
    assert p.uses_signature and len(p.feature_names) == 259 + 84
    assert np.allclose(full[:12], p.predict(x[:12], "A")["risk"], atol=1e-6)
    tr = OrchestratorV5(B6).assess(x, "B", "demo")
    ex = next(s for s in tr["stages"] if s["agent"].startswith("Explain"))["output"]
    assert ex["factors"] and tr["audit"]["model_version"].startswith("phase6")
