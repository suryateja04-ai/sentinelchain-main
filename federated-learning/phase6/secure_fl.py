"""Secure federated protocol – nobody can read or change model parameters on their way, and every round
is recorded in a tamper-evident ledger.

Compared with Phase II (HMAC-signed updates in the clear) every message is now an encrypted, signed
envelope (crypto.seal), and the server's own messages are signed too:

  server -> hospital   global model, sealed for that hospital and signed by the server; header holds the
                       round number and the model's SHA-256. The hospital refuses a model whose signature
                       or hash does not check out (a changed or fake global model is never trained on).
  hospital -> server   local update, sealed for the server and signed with the hospital's own Ed25519 key
                       (the server holds only its public key, so not even the server can forge or alter a
                       hospital's update). The header binds the round, the hash of the global model it was
                       trained from, the sample count and a one-time nonce.
  server checks        1 signature (registered hospital, unchanged in transit) and decryption
                       2 freshness: current round, trained from the current global model, nonce never seen
                         (stops replay of an old update)
                       3 orchestrator agent rules from Phase II (finite, plausible count, size, direction)
                       then FedProx / FedAvg aggregation weighted by sample count
  ledger               every round appended to a signed hash chain: hashes and signatures of all updates,
                       every decision with its reason, the new global model's hash. An auditor can later
                       re-check all signatures and recompute the aggregate from the stored envelopes
                       (`audit_rounds`): any parameter edited after the fact is detected.
"""
from __future__ import annotations

import io
import os
import time

import numpy as np
import torch

from fedsepsis import models as M
from fedsepsis.orchestrator import OrchestratorAgent
from fedsepsis.server import average, n_bytes, val_metrics

from .crypto import Identity, SecurityError, canonical, seal, sha256, unseal, verify
from .ledger import HashChainLog


def state_to_bytes(state) -> bytes:
    buf = io.BytesIO(); torch.save({k: v.detach().cpu() for k, v in state.items()}, buf)
    return buf.getvalue()


def bytes_to_state(b: bytes):
    return torch.load(io.BytesIO(b), weights_only=True)


def state_hash(state) -> str:
    return sha256(b"".join(k.encode() + np.ascontiguousarray(state[k].cpu().numpy()).tobytes() for k in sorted(state)))


# ------------------------------------------------------------------ hospital side
class SecureHospitalClient:
    def __init__(self, unit, identity: Identity, server_public: dict):
        self.unit, self.id, self.server_public = unit, identity, server_public

    def receive_global(self, env: dict):
        header, payload = unseal(self.id, self.server_public, env)          # server signature + decryption
        state = bytes_to_state(payload)
        if state_hash(state) != header["global_sha256"]:
            raise SecurityError("global model hash mismatch")
        return header, state

    def make_update(self, header: dict, local_state, n: int) -> dict:
        h = {"type": "update", "round": header["round"], "base_global_sha256": header["global_sha256"],
             "update_sha256": state_hash(local_state), "n_samples": int(n), "nonce": os.urandom(16).hex(),
             "time": time.time()}
        return seal(self.id, self.server_public, h, state_to_bytes(local_state))


# ------------------------------------------------------------------ server side
class SecureFederatedServer:
    def __init__(self, identity: Identity, hospitals: dict, registered_counts: dict, ledger_path: str):
        """hospitals: hospital id -> public keys (registered once, out of band)."""
        self.id, self.hospitals = identity, hospitals
        self.orchestrator = OrchestratorAgent(registered_counts)
        self.ledger = HashChainLog(ledger_path, identity)
        self.seen_nonces, self.round, self.global_hash = set(), 0, None
        self.store = {}                                    # round -> received envelopes (kept for audit)

    def broadcast(self, state, version: str) -> dict:
        self.round += 1; self.global_hash = state_hash(state)
        payload = state_to_bytes(state)
        header = {"type": "global_model", "round": self.round, "version": version, "global_sha256": self.global_hash}
        return {hid: seal(self.id, pub, header, payload) for hid, pub in self.hospitals.items()}

    def _check(self, hid, env):
        pub = self.hospitals.get(hid)
        if pub is None or env.get("header", {}).get("sender") != hid:
            raise SecurityError("unknown sender (not a registered hospital)")
        header, payload = unseal(self.id, pub, env)
        if header.get("type") != "update" or header["round"] != self.round:
            raise SecurityError(f"stale round {header.get('round')} (current {self.round})")
        if header["base_global_sha256"] != self.global_hash:
            raise SecurityError("update not trained from the current global model")
        if header["nonce"] in self.seen_nonces:
            raise SecurityError("replayed update (nonce already used)")
        state = bytes_to_state(payload)
        if state_hash(state) != header["update_sha256"]:
            raise SecurityError("update hash mismatch")
        self.seen_nonces.add(header["nonce"])
        return header, state

    def receive(self, envelopes: list[tuple[str, dict]], global_state):
        """envelopes: (claimed hospital id, envelope). Returns (new global state, round report)."""
        self.store[self.round] = envelopes
        verified, report = [], []
        for hid, env in envelopes:
            try:
                header, state = self._check(hid, env)
                verified.append({"client": hid, "state": state, "n": header["n_samples"], "header": header})
            except SecurityError as e:
                report.append({"client": hid, "status": "rejected", "stage": "security layer", "reasons": [str(e)]})
        accepted, orch = self.orchestrator.validate(verified, global_state)
        for r in orch:
            report.append({**r, "stage": "orchestrator agent"})
        new = average([a["state"] for a in accepted], [a["n"] for a in accepted]) if accepted else global_state
        self.ledger.append({"round": self.round, "global_in_sha256": self.global_hash, "global_out_sha256": state_hash(new),
                            "updates": [{"client": v["client"], "update_sha256": v["header"]["update_sha256"], "n": v["n"],
                                         "nonce": v["header"]["nonce"]} for v in verified],
                            "envelope_signatures": {hid: sha256(canonical(env))[:32] for hid, env in envelopes},
                            "decisions": [{k: r[k] for k in ("client", "status", "stage", "reasons")} for r in report],
                            "accepted": [a["client"] for a in accepted]})
        return new, report


def audit_rounds(server: SecureFederatedServer, ledger_path: str, server_public: dict) -> dict:
    """Independent audit: chain + signatures, then recompute every aggregate from the stored, signed envelopes."""
    log = HashChainLog(ledger_path, owner_public=server_public)
    chain = log.verify()
    out = {"chain": chain, "rounds": []}
    for e in log.entries:
        ev = e["event"]; r = ev["round"]
        want = {u["update_sha256"]: u["client"] for u in ev["updates"] if u["client"] in ev["accepted"]}
        found = {}
        for hid, env in server.store.get(r, []):
            if hid not in ev["accepted"] or hid not in server.hospitals:
                continue
            body = canonical({k: env[k] for k in ("header", "ephemeral", "ciphertext")})
            if not verify(server.hospitals[hid], body, env.get("signature", "")):
                continue                                   # a rejected (forged / modified) envelope
            hdr, payload = unseal(server.id, server.hospitals[hid], env)
            st = bytes_to_state(payload)
            if hdr["update_sha256"] in want and state_hash(st) == hdr["update_sha256"]:
                found[hdr["update_sha256"]] = (st, hdr["n_samples"])
        sig_ok = set(found) == set(want)
        recomputed = state_hash(average([s for s, _ in found.values()], [n for _, n in found.values()])) if found else None
        out["rounds"].append({"round": r, "accepted": ev["accepted"], "signatures_ok": sig_ok,
                              "aggregate_matches_ledger": (recomputed == ev["global_out_sha256"]) if want else (ev["global_out_sha256"] == ev["global_in_sha256"])})
    out["ok"] = chain["ok"] and all(x["signatures_ok"] and x["aggregate_matches_ledger"] for x in out["rounds"])
    return out


# ------------------------------------------------------------------ full secure training (real units)
def secure_federated_training(units, name, rounds, server_id: Identity, hospital_ids: dict, ledger_path: str,
                              local_epochs=1, pos_weight=1.0, mu=0.01, attacks=None, log=print):
    """Phase-II federated training of one network, with every message sealed, signed and ledgered.
    attacks: {round: [(kind, hospital)]} with kind in
      mitm_modify   a byte of the hospital's encrypted update is changed in transit
      replay        the hospital's update from the previous round is sent again
      forged        an attacker with its own key sends an update in the hospital's name
      global_tamper the global model is altered on its way to the hospital
      scale         the hospital itself sends an abnormally scaled update (orchestrator rule)"""
    attacks = attacks or {}
    server = SecureFederatedServer(server_id, {h: hospital_ids[h].public for h in hospital_ids},
                                   {u.id: len(u.train) for u in units}, ledger_path)
    clients = {u.id: SecureHospitalClient(u, hospital_ids[u.id], server_id.public) for u in units}
    state = {k: v.detach().cpu() for k, v in M.build(name).state_dict().items()}
    history, best, best_score, last_env = [], state, -np.inf, {}
    for r in range(1, rounds + 1):
        acts = dict(attacks.get(r, []))
        t0 = time.perf_counter()
        sent = server.broadcast(state, f"{name}-round{r}")
        envs, client_events = [], []
        for u in units:
            env_g = sent[u.id]
            if acts.get("global_tamper") == u.id:
                env_g = dict(env_g); ct = bytearray(env_g["ciphertext"].encode()); ct[40] = ord("A") if ct[40] != ord("A") else ord("B")
                env_g["ciphertext"] = ct.decode()
            try:
                hdr, g_state = clients[u.id].receive_global(env_g)
            except SecurityError as e:
                client_events.append({"client": u.id, "event": "global model refused", "reason": str(e)})
                continue
            local, n = u.fit_local(name, g_state, local_epochs, pos_weight, mu, seed=r)
            if acts.get("scale") == u.id:
                local = {k: g_state[k] + (local[k] - g_state[k]) * 20 for k in local}
            env = clients[u.id].make_update(hdr, local, n)
            if acts.get("replay") == u.id and u.id in last_env:
                env = last_env[u.id]
            last_env[u.id] = env
            if acts.get("mitm_modify") == u.id:
                env = dict(env); ct = bytearray(env["ciphertext"].encode()); ct[60] = ord("A") if ct[60] != ord("A") else ord("B")
                env["ciphertext"] = ct.decode()
            envs.append((u.id, env))
            if acts.get("forged") == u.id:
                fake = Identity(u.id)                          # same name, attacker's own key
                envs.append((u.id, SecureHospitalClient(u, fake, server_id.public).make_update(hdr, local, n)))
        crypto_s = time.perf_counter() - t0
        state_new, report = server.receive(envs, state)
        state = state_new
        val = {u.id: val_metrics(u, name, state) for u in units}
        ok = [(v["auroc"], len(u.val)) for u, v in zip(units, val.values()) if v["auroc"] is not None]
        score = float(np.average([a for a, _ in ok], weights=[w for _, w in ok])) if ok else float("nan")
        history.append({"round": r, "attacks": acts, "client_events": client_events, "decisions": report,
                        "accepted": sum(1 for x in report if x["status"] == "accepted"), "weighted_val_auroc": score,
                        "envelope_bytes": int(np.mean([len(canonical(e)) for _, e in envs])) if envs else 0,
                        "parameters_bytes": n_bytes(state), "round_seconds": round(time.perf_counter() - t0, 2)})
        rej = [f"{x['client']}: {x['reasons'][0]}" for x in report if x["status"] == "rejected"]
        log(f"  secure {name} round {r}/{rounds} accepted {history[-1]['accepted']}" + (f" | rejected {' | '.join(rej)}" if rej else "")
            + (f" | {client_events}" if client_events else "") + f" | val AUROC {score:.3f}")
        if score > best_score:
            best, best_score = state, score
    return best, history, server
