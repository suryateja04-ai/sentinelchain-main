"""Phase VI security demonstration on the real PhysioNet 2019 files (aggregate results only).

    python -m phase6.demo_security --data <PhysioNet folder> --ids <phase5/verify folder> --work <scratch folder> --out <results folder>

1  Outsiders     every patient file of Hospital A and B is encrypted into the hospital's vault; the
                 round trip is checked file by file, and a changed byte, a swapped file, a wrong
                 master secret and the other hospital's ID are all shown to fail
2  Insiders      accounts with roles and wards behind password + one-time code; a matrix of who may
                 do what, lockout, expired session, break-glass, other hospital; the audit log is
                 verified and then tampered with to show the change is found
3  Parameters    real federated training (Event-LSTM, train_dev patients read through the gateway)
                 with every message sealed and signed; attacks in transit and from outside are
                 injected and refused; an auditor recomputes every aggregate from the ledger
4  Deployed model  the Phase-IV / Phase-III bundles are signed by two people; a one-byte edit or a
                 one-person re-signing makes the agents refuse the bundle and use the fallback
Private keys and the vaults stay in --work (never in the repository); only results, public keys and
signatures are written to --out / the bundles."""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

import numpy as np
import torch
from cryptography.hazmat.primitives import serialization

from fedsepsis.fedstats import federated_preprocessor

from .access import PERMISSIONS, AccessDenied, DataGateway, totp, ward_of
from .bundle_sign import sign_bundle, verify_bundle
from .crypto import Identity, SecurityError, canonical, seal, sha256, unseal
from .ledger import HashChainLog
from .secure_fl import audit_rounds, secure_federated_training, state_to_bytes
from .vault import HospitalVault

FOLDERS = {"A": "training_setA", "B": "training_setB"}
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)


def save_private(ident: Identity, path: str):
    pem = ident._sign.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8, serialization.NoEncryption())
    with open(path, "wb") as f:
        f.write(pem)
    os.chmod(path, 0o600)


# ------------------------------------------------------------------ 1 outsiders: encrypted vaults
def part_vault(a, log):
    res, vaults, secrets_ = {}, {}, {}
    for h, folder in FOLDERS.items():
        src = os.path.join(a.data, folder); vdir = os.path.join(a.work, "vaults", h)
        shutil.rmtree(vdir, ignore_errors=True)
        secret = os.urandom(32); secrets_[h] = secret
        t0 = time.perf_counter()
        v = HospitalVault.create(vdir, h, secret)
        n = v.import_folder(src, tagger=lambda b: {"ward": ward_of(b)})
        enc_s = time.perf_counter() - t0
        # round trip, file by file
        t0 = time.perf_counter(); same = 0; plain_bytes = enc_bytes = 0
        for name in v.names():
            orig = open(os.path.join(src, name), "rb").read()
            same += v.get(name) == orig
            plain_bytes += len(orig); enc_bytes += os.path.getsize(os.path.join(vdir, name + ".enc"))
        dec_s = time.perf_counter() - t0
        # what an outsider who copies the folder sees
        probe = v.names()[0]
        blob = open(os.path.join(vdir, probe + ".enc"), "rb").read()
        readable = b"HR|O2Sat" in blob or b"SepsisLabel" in blob
        meta_txt = open(os.path.join(vdir, "vault.json")).read()
        attacks = {}

        def expect_fail(fn):
            try:
                fn(); return "NOT DETECTED"
            except SecurityError as e:
                return f"refused: {e}"
        attacks["wrong master secret"] = expect_fail(lambda: HospitalVault(vdir, h, os.urandom(32)))
        attacks["opened as the other hospital"] = expect_fail(lambda: HospitalVault(vdir, "B" if h == "A" else "A", secret))
        tmp = os.path.join(a.work, "tamper_" + h); shutil.rmtree(tmp, ignore_errors=True); shutil.copytree(vdir, tmp)
        n1, n2 = v.names()[1], v.names()[2]
        b = bytearray(open(os.path.join(tmp, n1 + ".enc"), "rb").read()); b[200] ^= 1
        open(os.path.join(tmp, n1 + ".enc"), "wb").write(bytes(b))
        tv = HospitalVault(tmp, h, secret)
        attacks["one byte of a file changed"] = expect_fail(lambda: tv.get(n1))
        shutil.copy(os.path.join(tmp, n2 + ".enc"), os.path.join(tmp, "swap.enc"))
        shutil.copy(os.path.join(tmp, n2 + ".enc"), os.path.join(tmp, n1 + ".enc"))
        attacks["file replaced by another patient's file"] = expect_fail(lambda: tv.get(n1))
        shutil.rmtree(tmp)
        wards = {}
        for name in v.names():
            w = v.tag(name, "ward"); wards[w] = wards.get(w, 0) + 1
        res[h] = {"files": n, "round_trip_identical": int(same), "plain_MB": round(plain_bytes / 1e6, 1),
                  "encrypted_MB": round(enc_bytes / 1e6, 1), "encrypt_seconds": round(enc_s, 1), "decrypt_check_seconds": round(dec_s, 1),
                  "plaintext_visible_in_encrypted_file": readable, "patient_values_in_index": "HR|" in meta_txt,
                  "wards": wards, "attacks": attacks}
        log(f"vault {h}: {n} files encrypted in {enc_s:.0f}s, {same}/{n} identical after decryption, wards {wards}")
        for k, r in attacks.items():
            log(f"   {k}: {r}")
        vaults[h] = v
    return res, vaults, secrets_


# ------------------------------------------------------------------ 2 insiders: access control
STAFF = [("admin.a", "administrator", ()), ("dr.micu", "clinician", ("MICU",)), ("dr.sicu", "clinician", ("SICU",)),
         ("nurse.micu", "nurse", ("MICU",)), ("analyst", "data_analyst", ()), ("ml.eng", "ml_engineer", ()),
         ("privacy", "privacy_officer", ())]


def part_access(a, vaults, log):
    out = {}
    gws, tokens, otp = {}, {}, {}
    for h in "AB":
        audit = HashChainLog(os.path.join(a.work, f"audit_{h}.jsonl"), Identity(f"gateway-{h}"))
        if os.path.exists(audit.path):
            os.remove(audit.path); audit.entries = []
        gws[h] = DataGateway(h, vaults[h], audit)
    g = gws["A"]
    pw = {u: f"Pw-{u}-2026!" for u, _, _ in STAFF}
    adm = None
    for u, role, wards in STAFF:
        otp[u] = g.add_user(adm, u, pw[u], role, wards)
        if adm is None:
            adm = g.login(u, pw[u], totp(otp[u]))
    gb = gws["B"]
    otp_adm_b = gb.add_user(None, "admin.b", "Pw-admb-2026!", "administrator")
    adm_b = gb.login("admin.b", "Pw-admb-2026!", totp(otp_adm_b))
    otp_b = gb.add_user(adm_b, "dr.b", "Pw-b-2026!", "clinician", ("MICU",))
    otp_mlb = gb.add_user(adm_b, "ml.eng.b", "Pw-mlb-2026!", "ml_engineer")
    tokens["B:ml.eng"] = gb.login("ml.eng.b", "Pw-mlb-2026!", totp(otp_mlb))
    for u, _, _ in STAFF:
        tokens[u] = g.login(u, pw[u], totp(otp[u]))
    names = g.vault.names()
    micu = next(n for n in names if g.vault.tag(n, "ward") == "MICU")
    sicu = next(n for n in names if g.vault.tag(n, "ward") == "SICU")

    actions = {
        "read identified record, own ward": lambda t: g.read_record(t, micu if "micu" in t_user[t] else sicu),
        "read identified record, other ward": lambda t: g.read_record(t, sicu if "micu" in t_user[t] else micu),
        "read de-identified record": lambda t: g.read_deidentified(t, micu),
        "assess sepsis risk (own ward)": lambda t: g.authorise(t, "risk:assess", micu if "micu" in t_user[t] else sicu),
        "run local federated training": lambda t: g.authorise(t, "training:run"),
        "create user account": lambda t: g.authorise(t, "user:manage"),
        "read audit log": lambda t: g.audit_log(t),
    }
    t_user = {tokens[u]: u for u, _, _ in STAFF}
    matrix = {}
    for u, role, _ in STAFF:
        row = {}
        for act, fn in actions.items():
            try:
                fn(tokens[u]); row[act] = "allowed"
            except AccessDenied:
                row[act] = "denied"
        matrix[f"{u} ({role})"] = row
    out["matrix"] = matrix
    log("access matrix:")
    for k, row in matrix.items():
        log(f"   {k:28s} " + " ".join("Y" if v == "allowed" else "-" for v in row.values()))

    sc = {}

    def attempt(label, fn):
        try:
            r = fn(); sc[label] = "allowed" + (f" ({r})" if isinstance(r, str) else "")
        except AccessDenied as e:
            sc[label] = f"denied: {e}"
        log(f"   {label}: {sc[label]}")
    attempt("outsider with no account", lambda: g.login("intruder", "guess", "000000"))
    attempt("no session token", lambda: g.read_record(None, micu))
    attempt("forged session token", lambda: g.read_record("x" * 43, micu))
    attempt("correct password, wrong one-time code", lambda: g.login("nurse.micu", pw["nurse.micu"], "000000"))
    for _ in range(5):
        try:
            g.login("dr.sicu", "wrong-password", totp(otp["dr.sicu"]))
        except AccessDenied:
            pass
    attempt("correct login after 5 wrong passwords (locked 15 min)", lambda: g.login("dr.sicu", pw["dr.sicu"], totp(otp["dr.sicu"])))
    attempt("Hospital B account at Hospital A", lambda: g.login("dr.b", "Pw-b-2026!", totp(otp_b), hospital="B"))
    s = g.sessions[sha256(tokens["nurse.micu"].encode())]
    s["seen"] -= 16 * 60
    attempt("session idle for 16 minutes", lambda: g.read_record(tokens["nurse.micu"], micu))
    tokens["nurse.micu"] = g.login("nurse.micu", pw["nurse.micu"], totp(otp["nurse.micu"]))      # logs in again
    attempt("break-glass without a reason", lambda: g.read_record(tokens["dr.micu"], sicu, break_glass="x"))
    attempt("break-glass with a reason", lambda: (g.read_record(tokens["dr.micu"], sicu, break_glass="Rapid response call - patient transferred from SICU"), "flagged for review")[1])
    out["scenarios"] = sc

    entries, chk = g.audit_log(tokens["privacy"])
    dec = {"allowed": sum(e["event"].get("decision") == "allowed" for e in entries),
           "denied": sum(e["event"].get("decision") == "denied" for e in entries),
           "break_glass_for_review": sum(bool(e["event"].get("review_required")) for e in entries)}
    leaked = any(n in json.dumps(e["event"]) for e in entries for n in (micu, sicu))
    lines = open(g.audit.path).read().splitlines()
    k = len(lines) // 2; e = json.loads(lines[k]); e["event"]["decision"] = "allowed" if e["event"]["decision"] != "allowed" else "denied"
    lines[k] = json.dumps(e, sort_keys=True)
    tampered = os.path.join(a.work, "audit_A_tampered.jsonl"); open(tampered, "w").write("\n".join(lines) + "\n")
    t_chk = HashChainLog(tampered, owner_public=g.audit.public).verify()
    del_lines = open(g.audit.path).read().splitlines(); del del_lines[k]
    deleted = os.path.join(a.work, "audit_A_deleted.jsonl"); open(deleted, "w").write("\n".join(del_lines) + "\n")
    d_chk = HashChainLog(deleted, owner_public=g.audit.public).verify()
    out["audit"] = {"entries": chk["entries"], "chain_ok": chk["ok"], **dec, "raw_patient_ids_in_log": leaked,
                    "one_decision_edited": {"detected": not t_chk["ok"], "at_entry": t_chk.get("broken_at"), "reason": t_chk.get("reason")},
                    "one_entry_deleted": {"detected": not d_chk["ok"], "at_entry": d_chk.get("broken_at"), "reason": d_chk.get("reason")}}
    log(f"audit log: {out['audit']}")
    out["roles"] = {r: sorted(p) for r, p in PERMISSIONS.items()}
    return out, gws, tokens


# ------------------------------------------------------------------ 3 parameters: secure federated training
def part_federated(a, gws, tokens, log):
    from phase3.stage2_neural import Stage2Unit
    ids = {h: json.load(open(os.path.join(a.ids, f"{h}_dev_ids.json")))["train_dev"] for h in "AB"}
    units = []
    for h in "AB":
        g = gws[h]
        tok = tokens["ml.eng"] if h == "A" else tokens["B:ml.eng"]    # each hospital's own ML engineer and gateway
        rng = np.random.default_rng(6)
        pick = sorted(rng.choice(ids[h], a.patients, replace=False))
        t0 = time.perf_counter()
        pats = g.training_records(tok, names=[p + ".psv" for p in pick])
        log(f"hospital {h}: {len(pats)} train_dev records decrypted in memory through the gateway in {time.perf_counter() - t0:.1f}s")
        cut = int(len(pats) * 0.8)
        units.append(Stage2Unit(h, {"train_core": pats[:cut], "val": pats[cut:]}))
    prep, _ = federated_preprocessor([u.train for u in units])
    for u in units:
        u.prepare(prep)
    neg = sum(len(u.train) - u.train.labels.sum() for u in units); pos = sum(u.train.labels.sum() for u in units)
    ids_ = {h: Identity(h) for h in "AB"}; server = Identity("server")
    ledger = os.path.join(a.work, "fl_ledger.jsonl")
    if os.path.exists(ledger):
        os.remove(ledger)
    attacks = {2: [("mitm_modify", "A"), ("forged", "B")], 3: [("replay", "B"), ("global_tamper", "A")], 4: [("scale", "B")]}
    torch.manual_seed(0)
    t0 = time.perf_counter()
    best, hist, srv = secure_federated_training(units, "event_lstm_w16", a.rounds, server, ids_, ledger, 1, float(neg / pos), 0.01, attacks, log)
    train_s = time.perf_counter() - t0
    aud = audit_rounds(srv, ledger, server.public)
    # an insider at the server edits one parameter of a stored update after aggregation
    r = 1; hid, env = srv.store[r][0]
    hdr, payload = unseal(server, ids_[hid].public, env)
    st = torch.load(__import__("io").BytesIO(payload), weights_only=True)
    k0 = sorted(st)[0]; st[k0] = st[k0].clone(); st[k0].view(-1)[0] += 0.01
    forged_env = seal(Identity(hid), server.public, {k: v for k, v in hdr.items() if k not in ("sender", "payload_sha256")}, state_to_bytes(st))
    srv.store[r][0] = (hid, forged_env)
    aud_t = audit_rounds(srv, ledger, server.public)
    srv.store[r][0] = (hid, env)
    lines = open(ledger).read().splitlines(); e = json.loads(lines[0]); e["event"]["global_out_sha256"] = "0" * 64
    lines[0] = json.dumps(e, sort_keys=True); open(ledger + ".t", "w").write("\n".join(lines) + "\n")
    chain_t = HashChainLog(ledger + ".t", owner_public=server.public).verify()
    # the server operator itself swaps the round-1 global model and re-signs a complete, valid ledger
    resigned = ledger + ".r"
    if os.path.exists(resigned):
        os.remove(resigned)
    rl = HashChainLog(resigned, server)
    for i, ln in enumerate(open(ledger).read().splitlines()):
        ev = json.loads(ln)["event"]
        if i == 0:
            ev = {**ev, "global_out_sha256": sha256(b"edited global model")}
        rl.append(ev)
    aud_r = audit_rounds(srv, resigned, server.public)
    # cost of the protection per message
    payload = state_to_bytes(best)
    t0 = time.perf_counter()
    for _ in range(20):
        env = seal(ids_["A"], server.public, {"type": "update"}, payload)
    seal_ms = (time.perf_counter() - t0) / 20 * 1000
    t0 = time.perf_counter()
    for _ in range(20):
        unseal(server, ids_["A"].public, env)
    unseal_ms = (time.perf_counter() - t0) / 20 * 1000
    out = {"model": "event_lstm_w16", "patients_per_hospital": a.patients, "cohort": "train_dev only (80 % train / 20 % check, split inside the demo)",
           "rounds": [{k: h_[k] for k in ("round", "attacks", "client_events", "decisions", "accepted", "weighted_val_auroc", "envelope_bytes", "parameters_bytes", "round_seconds")} for h_ in hist],
           "training_seconds": round(train_s, 1),
           "audit": {"chain_ok": aud["chain"]["ok"], "rounds_checked": len(aud["rounds"]), "all_signatures_ok": all(x["signatures_ok"] for x in aud["rounds"]),
                     "all_aggregates_recomputed_equal": all(x["aggregate_matches_ledger"] for x in aud["rounds"]), "ok": aud["ok"]},
           "insider_edits_stored_update": {"detected": not aud_t["ok"], "detail": [x for x in aud_t["rounds"] if not (x["signatures_ok"] and x["aggregate_matches_ledger"])]},
           "insider_edits_ledger_hash": {"detected": not chain_t["ok"], "reason": chain_t.get("reason")},
           "server_operator_swaps_model_and_resigns_ledger": {"chain_valid": aud_r["chain"]["ok"], "detected": not aud_r["ok"],
                                                              "how": "aggregate recomputed from the hospitals' signed updates differs from the ledger"},
           "cost": {"parameters_bytes": len(payload), "envelope_bytes": len(canonical(env)), "seal_ms": round(seal_ms, 1), "unseal_verify_ms": round(unseal_ms, 1)}}
    log(f"secure FL audit {out['audit']}; insider edit detected {out['insider_edits_stored_update']['detected']}; ledger edit detected {out['insider_edits_ledger_hash']['detected']}; re-signed ledger detected {out['server_operator_swaps_model_and_resigns_ledger']['detected']}")
    log(f"cost per message: {out['cost']}")
    return out


# ------------------------------------------------------------------ 4 deployed model: signed bundles
def part_bundles(a, gws, tokens, log):
    from .secure_agents import SecureOrchestrator
    keys = os.path.join(a.work, "keys"); os.makedirs(keys, exist_ok=True)
    eng, cso = Identity("ml-engineer (demo key)"), Identity("clinical-safety-officer (demo key)")
    save_private(eng, os.path.join(keys, "ml_engineer.pem")); save_private(cso, os.path.join(keys, "clinical_safety_officer.pem"))
    trust = {"ml_engineer": [eng.public], "clinical_safety_officer": [cso.public]}
    json.dump({"note": "public keys only - the matching private keys are held by the two approvers, never in the repository",
               "trust": trust}, open(os.path.join(HERE, "trust.json"), "w"), indent=1)
    bundles = {"primary": os.path.join(ROOT, "phase5", "bundles", "phase4_proposed"), "fallback": os.path.join(ROOT, "phase4", "backup", "phase3_locked")}
    out = {"signed": {}}
    for k, path in bundles.items():
        sf = os.path.join(path, "SIGNATURES.json")
        if os.path.exists(sf):
            os.remove(sf)
        ver = "phase4-proposed-v1" if k == "primary" else "phase3-locked-v1"
        sign_bundle(path, eng, "ml_engineer", ver)
        doc = sign_bundle(path, cso, "clinical_safety_officer", ver)
        chk = verify_bundle(path, trust)
        out["signed"][k] = {"version": ver, "files": len(doc["manifest"]), "ok": chk["ok"]}
    log(f"bundles signed: {out['signed']}")
    # tamper cases on copies
    cases = {}
    work = os.path.join(a.work, "bundle_tests")

    def fresh():
        shutil.rmtree(work, ignore_errors=True); shutil.copytree(bundles["primary"], work); return work
    p = fresh(); cfg = json.load(open(os.path.join(p, "config.json")))
    s = json.dumps(cfg)
    open(os.path.join(p, "config.json"), "w").write(s.replace("0.04", "0.09", 1) if "0.04" in s else s + " ")
    cases["threshold edited in config.json"] = verify_bundle(p, trust)
    p = fresh(); b = bytearray(open(os.path.join(p, "trf.pt"), "rb").read()); b[len(b) // 2] ^= 1; open(os.path.join(p, "trf.pt"), "wb").write(bytes(b))
    cases["one byte of a network's parameters changed"] = verify_bundle(p, trust)
    p = fresh(); open(os.path.join(p, "extra_model.joblib"), "wb").write(b"\0")
    cases["extra file added"] = verify_bundle(p, trust)
    p = fresh(); os.remove(os.path.join(p, "SIGNATURES.json")); json.dump(json.load(open(os.path.join(p, "config.json"))), open(os.path.join(p, "config.json"), "w"))
    sign_bundle(p, eng, "ml_engineer", "phase4-proposed-v2")
    cases["edited and signed by the ML engineer alone"] = verify_bundle(p, trust)
    p = fresh(); os.remove(os.path.join(p, "SIGNATURES.json")); sign_bundle(p, eng, "ml_engineer", "x"); sign_bundle(p, eng, "clinical_safety_officer", "x")
    cases["one person signs in both roles"] = verify_bundle(p, trust)
    p = fresh(); os.remove(os.path.join(p, "SIGNATURES.json")); mal = Identity("attacker")
    sign_bundle(p, mal, "ml_engineer", "x"); sign_bundle(p, Identity("attacker2"), "clinical_safety_officer", "x")
    cases["re-signed with an outsider's keys"] = verify_bundle(p, trust)
    out["tamper_cases"] = {k: {"accepted": v["ok"], "reasons": v["reasons"]} for k, v in cases.items()}
    for k, v in out["tamper_cases"].items():
        log(f"   {k}: {'ACCEPTED' if v['accepted'] else 'refused'} {v['reasons']}")

    # agents behind the gateway
    g, tok = gws["A"], tokens
    names = g.vault.names()
    pick = next(n for n in names if g.vault.tag(n, "ward") == "MICU" and 30 <= g.vault.meta["files"][n]["bytes"] // 160 <= 90)
    other = next(n for n in names if g.vault.tag(n, "ward") == "SICU")
    orch = SecureOrchestrator(bundles["primary"], bundles["fallback"], trust, g)
    tr = orch.assess_secure(tok["dr.micu"], pick, explain=False)
    agent = {"clinician own ward": {"model_version": tr["audit"]["model_version"], "used_fallback": tr["audit"]["used_fallback"],
                                     "patient_in_trace": tr["audit"]["patient_id"], "raw_id_in_trace": pick.split(".")[0] in json.dumps(tr["audit"])}}
    for who, pid, bg in (("nurse.micu", pick, None), ("analyst", pick, None), ("dr.micu", other, None)):
        try:
            orch.assess_secure(tok[who], pid, explain=False); agent[f"{who} -> {g.vault.tag(pid, 'ward')}"] = "allowed"
        except AccessDenied as e:
            agent[f"{who} -> {g.vault.tag(pid, 'ward')}"] = f"denied: {e}"
    p = fresh(); b = bytearray(open(os.path.join(p, "trf.pt"), "rb").read()); b[len(b) // 2] ^= 1; open(os.path.join(p, "trf.pt"), "wb").write(bytes(b))
    orch_t = SecureOrchestrator(p, bundles["fallback"], trust, g)
    tr2 = orch_t.assess_secure(tok["dr.micu"], pick, explain=False)
    agent["tampered primary bundle"] = {"model_version": tr2["audit"]["model_version"], "used_fallback": tr2["audit"]["used_fallback"],
                                        "registry_errors": [e.replace(p, "bundle copy") for e in orch_t.registry.errors]}
    shutil.rmtree(work, ignore_errors=True)
    out["agents"] = agent
    log(f"agents: {agent}")
    return out


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--ids", "--work", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--patients", type=int, default=2500); ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    os.makedirs(a.work, exist_ok=True); os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    log = lambda s: print(f"[{time.time() - t0:6.0f}s] {s}", flush=True)
    res = {}
    res["vault"], vaults, _ = part_vault(a, log)
    res["access"], gws, tokens = part_access(a, vaults, log)
    res["bundles"] = part_bundles(a, gws, tokens, log)
    res["federated"] = part_federated(a, gws, tokens, log)
    res["seconds"] = round(time.time() - t0)
    json.dump(res, open(os.path.join(a.out, "security_demo.json"), "w"), indent=1, default=str)
    log("written " + os.path.join(a.out, "security_demo.json"))


if __name__ == "__main__":
    main()
