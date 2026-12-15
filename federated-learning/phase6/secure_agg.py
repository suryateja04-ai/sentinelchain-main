"""Secure aggregation: the server learns only the SUM of the hospitals' updates, never one hospital's.

Pairwise additive masking (Bonawitz et al., "Practical Secure Aggregation for Privacy-Preserving
Machine Learning", ACM CCS 2017), the protocol used in production federated learning:

  1 mask keys    every round, each hospital makes a fresh X25519 key pair and sends the public half,
                 signed with its Ed25519 identity, through the server to the other hospitals. A
                 hospital checks every peer key against the peer's registered public identity, so the
                 server cannot swap in its own keys (which would let it remove the masks).
  2 masking      hospitals i and j derive the same secret s_ij (X25519 + HKDF, bound to the round and
                 the global model's hash) and expand it with ChaCha20 into a mask the size of the
                 update. Hospital i sends  n_i * update_i  +  sum_{j>i} mask_ij  -  sum_{j<i} mask_ji,
                 in 64-bit fixed point (2^-32 resolution) modulo 2^64, inside the usual signed,
                 encrypted envelope (secure_fl). Each masked vector on its own is uniformly random.
  3 sum          the server adds the masked vectors modulo 2^64: every mask appears once with + and
                 once with -, so they cancel and only  sum_i n_i * update_i  remains. The new global
                 model is  global + sum / sum_i n_i  - the same FedProx/FedAvg step as before.

Rules that keep it safe
  * at least MIN_PARTICIPANTS hospitals must take part (with one, the "sum" is that hospital's update)
  * if a hospital that sent mask keys does not send its update, the masks cannot cancel: the round is
    dropped and repeated with fresh keys (no mask secret is ever revealed, so nothing leaks)
  * the server can no longer look at single updates, so the orchestrator's per-hospital rules move:
    each hospital runs the finite / sample-count checks on its own update before masking, and the
    server checks the decoded SUM (finite, and not far larger than the sums of earlier rounds); a
    poisoned round is discarded as a whole, but the hospital that caused it cannot be named
  * the ledger stores the hashes of the masked updates; an auditor re-adds the signed masked
    updates and must obtain exactly the logged aggregate, without ever seeing one hospital's update

What it does not do: with only two hospitals, each one can subtract its own update from the shared
average and so learn the other's; protection between hospitals needs three or more (differential
privacy noise would be the next layer, at some cost in accuracy)."""
from __future__ import annotations

import os
import time

import numpy as np
import torch
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers import Cipher, algorithms
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from fedsepsis import models as M
from fedsepsis.server import n_bytes, val_metrics

from .crypto import RAW, Identity, SecurityError, b64, canonical, seal, sha256, unb64, unseal, verify
from .ledger import HashChainLog
from .secure_fl import SecureHospitalClient, bytes_to_state, state_hash, state_to_bytes

SCALE = 2.0 ** 32               # fixed-point resolution 2^-32
LIMIT = 2.0 ** 62               # |value| * SCALE * hospitals must stay below this
MIN_PARTICIPANTS = 2
NORM_FACTOR = 3.0               # a round's aggregate change > 3 x the median of earlier rounds is refused


# ------------------------------------------------------------------ fixed point and masks
def encode(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float64)
    if not np.isfinite(x).all():
        raise SecurityError("non-finite value in update (hospital self-check)")
    if np.abs(x).max(initial=0) * SCALE * 16 >= LIMIT:
        raise SecurityError("value outside the fixed-point range")
    return np.round(x * SCALE).astype(np.int64).view(np.uint64)


def decode(u: np.ndarray) -> np.ndarray:
    return u.view(np.int64).astype(np.float64) / SCALE


def prg(seed: bytes, n: int) -> np.ndarray:
    """n pseudo-random uint64 values from a 32-byte seed (ChaCha20 key stream)."""
    enc = Cipher(algorithms.ChaCha20(seed, b"\x00" * 16), mode=None).encryptor()
    return np.frombuffer(enc.update(b"\x00" * (8 * n)), np.uint64).copy()


def key_info(round_: int, base: str, a: str, b: str) -> bytes:
    lo, hi = sorted((a, b))
    return canonical({"proto": "e6-secagg-v1", "round": round_, "base": base, "pair": [lo, hi]})


class MaskingSession:
    """One hospital's part in one secure-aggregation round."""

    def __init__(self, identity: Identity, round_: int, base: str):
        self.id, self.round, self.base = identity, round_, base
        self._key = X25519PrivateKey.generate()

    def key_message(self) -> dict:
        body = {"type": "secagg_key", "round": self.round, "base": self.base, "sender": self.id.name,
                "kex": b64(self._key.public_key().public_bytes(**RAW))}
        return {**body, "signature": self.id.sign(canonical(body))}

    def mask(self, values: np.ndarray, peer_keys: dict, peer_identities: dict) -> np.ndarray:
        """values: float vector (already multiplied by the sample count). peer_keys: name -> key message."""
        out = encode(values)
        me = self.id.name
        for name, msg in peer_keys.items():
            if name == me:
                continue
            body = {k: msg[k] for k in ("type", "round", "base", "sender", "kex")}
            pub = peer_identities.get(name)
            if pub is None or msg["sender"] != name or not verify(pub, canonical(body), msg.get("signature", "")):
                raise SecurityError(f"mask key of {name} not signed by that registered hospital")
            if msg["round"] != self.round or msg["base"] != self.base:
                raise SecurityError(f"mask key of {name} is for another round")
            secret = self._key.exchange(X25519PublicKey.from_public_bytes(unb64(msg["kex"])))
            seed = HKDF(hashes.SHA256(), 32, None, key_info(self.round, self.base, me, name)).derive(secret)
            m = prg(seed, len(out))
            out = out + m if me < name else out - m             # uint64 arithmetic wraps modulo 2^64
        return out


def secure_sum(vectors_by_hospital: dict, identities: dict, round_: int = 1, base: str = "x") -> tuple[np.ndarray, dict]:
    """Run the whole protocol in-process for plain arrays (tree histograms). Returns (sum, what the server saw)."""
    flat = {h: np.asarray(v, np.float64).ravel() for h, v in vectors_by_hospital.items()}
    sess = {h: MaskingSession(identities[h], round_, base) for h in flat}
    keys = {h: s.key_message() for h, s in sess.items()}
    pubs = {h: identities[h].public for h in flat}
    masked = {h: sess[h].mask(flat[h], keys, pubs) for h in flat}
    if len(masked) < MIN_PARTICIPANTS:
        raise SecurityError("too few hospitals for secure aggregation")
    total = np.zeros_like(next(iter(masked.values())))
    for v in masked.values():
        total = total + v
    shape = np.asarray(next(iter(vectors_by_hospital.values()))).shape
    return decode(total).reshape(shape), masked


# ------------------------------------------------------------------ federated training with secure aggregation
def flatten(state, keys):
    return np.concatenate([state[k].detach().cpu().numpy().astype(np.float64).ravel() for k in keys])


def unflatten(vec, like, keys):
    out, i = {}, 0
    for k in keys:
        n = like[k].numel()
        out[k] = torch.from_numpy(vec[i:i + n].reshape(tuple(like[k].shape))).to(like[k].dtype); i += n
    return out


class SecAggHospital(SecureHospitalClient):
    def start_round(self, header):
        self.session = MaskingSession(self.id, header["round"], header["global_sha256"])
        return self.session.key_message()

    def make_masked_update(self, header, global_state, local_state, n, peer_keys, peer_identities):
        keys = sorted(global_state)
        for k in keys:                                                    # self-check before masking
            if not torch.isfinite(local_state[k]).all():
                raise SecurityError("own update has non-finite values; not sent")
        delta = (flatten(local_state, keys) - flatten(global_state, keys)) * n
        masked = self.session.mask(delta, peer_keys, peer_identities)
        h = {"type": "masked_update", "round": header["round"], "base_global_sha256": header["global_sha256"],
             "update_sha256": sha256(masked.tobytes()), "n_samples": int(n), "nonce": os.urandom(16).hex(), "time": time.time()}
        return seal(self.id, self.server_public, h, masked.tobytes()), delta


class SecAggServer:
    def __init__(self, identity: Identity, hospitals: dict, registered_counts: dict, ledger_path: str):
        self.id, self.hospitals, self.registered = identity, hospitals, registered_counts
        self.ledger = HashChainLog(ledger_path, identity)
        self.seen_nonces, self.round, self.global_hash = set(), 0, None
        self.store, self.key_msgs, self.norms = {}, {}, []

    def broadcast(self, state, version):
        self.round += 1; self.global_hash = state_hash(state)
        header = {"type": "global_model", "round": self.round, "version": version, "global_sha256": self.global_hash}
        payload = state_to_bytes(state)
        return {hid: seal(self.id, pub, header, payload) for hid, pub in self.hospitals.items()}

    def collect_keys(self, msgs: dict):
        """Relayed unchanged to every hospital (the server cannot forge them: they are signed)."""
        self.key_msgs[self.round] = msgs
        return msgs

    def _check(self, hid, env):
        pub = self.hospitals.get(hid)
        if pub is None or env.get("header", {}).get("sender") != hid:
            raise SecurityError("unknown sender (not a registered hospital)")
        header, payload = unseal(self.id, pub, env)
        if header.get("type") != "masked_update" or header["round"] != self.round:
            raise SecurityError(f"stale round {header.get('round')} (current {self.round})")
        if header["base_global_sha256"] != self.global_hash:
            raise SecurityError("update not trained from the current global model")
        if header["nonce"] in self.seen_nonces:
            raise SecurityError("replayed update (nonce already used)")
        if sha256(payload) != header["update_sha256"]:
            raise SecurityError("update hash mismatch")
        if not 0 < header["n_samples"] <= self.registered.get(hid, 0):
            raise SecurityError("sample count not plausible")
        self.seen_nonces.add(header["nonce"])
        return header, np.frombuffer(payload, np.uint64)

    def receive(self, envelopes, global_state):
        self.store[self.round] = envelopes
        keys = sorted(global_state)
        report, ok = [], {}
        for hid, env in envelopes:
            try:
                header, vec = self._check(hid, env)
                if hid in ok:
                    raise SecurityError("second update from the same hospital")
                ok[hid] = (header, vec)
                report.append({"client": hid, "status": "received (masked)", "stage": "security layer", "reasons": []})
            except SecurityError as e:
                report.append({"client": hid, "status": "rejected", "stage": "security layer", "reasons": [str(e)]})
        expected = set(self.key_msgs.get(self.round, {}))
        decision, new, agg_norm = "", global_state, None
        if len(ok) < MIN_PARTICIPANTS:
            decision = f"round dropped: fewer than {MIN_PARTICIPANTS} valid updates (a single update cannot be hidden)"
        elif set(ok) != expected:
            decision = f"round dropped: masks cannot cancel, missing {sorted(expected - set(ok))}; repeated with fresh keys"
        else:
            total = np.zeros(len(next(iter(ok.values()))[1]), np.uint64)
            for _, vec in ok.values():
                total = total + vec
            n_tot = sum(h["n_samples"] for h, _ in ok.values())
            step = decode(total) / n_tot
            agg_norm = float(np.linalg.norm(step))
            ref = float(np.median(self.norms)) if self.norms else None
            if not np.isfinite(step).all():
                decision = "round discarded: aggregate not finite"
            elif ref and agg_norm > NORM_FACTOR * ref:
                decision = f"round discarded: aggregate change {agg_norm / ref:.1f}x larger than earlier rounds (sender cannot be identified under secure aggregation)"
            else:
                new = unflatten(flatten(global_state, keys) + step, global_state, keys)
                self.norms.append(agg_norm); decision = "aggregated"
        self.ledger.append({"round": self.round, "secure_aggregation": True, "global_in_sha256": self.global_hash,
                            "global_out_sha256": state_hash(new),
                            "masked_updates": [{"client": h, "masked_sha256": hd["update_sha256"], "n": hd["n_samples"], "nonce": hd["nonce"]} for h, (hd, _) in ok.items()],
                            "mask_keys": {h: sha256(canonical(m))[:32] for h, m in self.key_msgs.get(self.round, {}).items()},
                            "decisions": report, "round_decision": decision, "aggregate_norm": agg_norm})
        return new, report, decision


def audit_secagg(server: SecAggServer, ledger_path: str, server_public: dict, global_states: dict) -> dict:
    """Re-add the signed masked updates of every aggregated round; the result must equal the logged model."""
    log = HashChainLog(ledger_path, owner_public=server_public)
    chain = log.verify(); rounds = []
    for e in log.entries:
        ev = e["event"]; r = ev["round"]
        if ev["round_decision"] != "aggregated":
            rounds.append({"round": r, "aggregated": False, "unchanged": ev["global_out_sha256"] == ev["global_in_sha256"]}); continue
        want = {u["masked_sha256"] for u in ev["masked_updates"]}
        vecs, n = [], 0
        for hid, env in server.store.get(r, []):
            body = canonical({k: env[k] for k in ("header", "ephemeral", "ciphertext")})
            if hid not in server.hospitals or not verify(server.hospitals[hid], body, env.get("signature", "")):
                continue
            hdr, payload = unseal(server.id, server.hospitals[hid], env)
            if hdr["update_sha256"] in want and sha256(payload) == hdr["update_sha256"]:
                vecs.append(np.frombuffer(payload, np.uint64)); n += hdr["n_samples"]
        g_in = global_states[r]; keys = sorted(g_in)
        total = np.zeros(len(vecs[0]), np.uint64) if vecs else None
        for v in vecs:
            total = total + v
        ok = len(vecs) == len(want) and total is not None and \
            state_hash(unflatten(flatten(g_in, keys) + decode(total) / n, g_in, keys)) == ev["global_out_sha256"]
        rounds.append({"round": r, "aggregated": True, "signed_masked_updates_found": len(vecs), "aggregate_matches_ledger": bool(ok)})
    return {"chain": chain, "rounds": rounds,
            "ok": chain["ok"] and all(x.get("aggregate_matches_ledger", x.get("unchanged")) for x in rounds)}


def secagg_federated_training(units, name, rounds, server_id: Identity, hospital_ids: dict, ledger_path: str,
                              local_epochs=1, pos_weight=1.0, mu=0.01, attacks=None, log=print, keep_view=False):
    """Same training loop as secure_fl.secure_federated_training, with secure aggregation.
    attacks: {round: [(kind, hospital)]} with kind in
      mitm_modify  a byte of the hospital's encrypted masked update is changed in transit
      replay       the hospital's masked update of the previous round is sent again
      forged       an attacker with its own key sends an update in the hospital's name
      key_swap     the server replaces the hospital's mask key by one of its own
      dropout      the hospital sends its mask key, then never sends its update
      scale        the hospital itself sends an update 20x too large"""
    attacks = attacks or {}
    if os.path.exists(ledger_path):
        os.remove(ledger_path)
    server = SecAggServer(server_id, {h: hospital_ids[h].public for h in hospital_ids}, {u.id: len(u.train) for u in units}, ledger_path)
    clients = {u.id: SecAggHospital(u, hospital_ids[u.id], server_id.public) for u in units}
    pubs = {h: hospital_ids[h].public for h in hospital_ids}
    state = {k: v.detach().cpu() for k, v in M.build(name).state_dict().items()}
    history, best, best_score, last_env, globals_, views = [], state, -np.inf, {}, {}, {}
    r = 0; attempt = 0
    while r < rounds:
        attempt += 1
        acts = dict(attacks.get(attempt, []))
        t0 = time.perf_counter()
        sent = server.broadcast(state, f"{name}-round{server.round + 1}")
        globals_[server.round] = state
        hdrs, g_states, events = {}, {}, []
        for u in units:
            hdrs[u.id], g_states[u.id] = clients[u.id].receive_global(sent[u.id])
        key_msgs = {u.id: clients[u.id].start_round(hdrs[u.id]) for u in units}
        if "key_swap" in acts:
            victim = acts["key_swap"]; fake = MaskingSession(Identity(victim), server.round, server.global_hash)
            key_msgs = dict(key_msgs); key_msgs[victim] = {**fake.key_message(), "signature": key_msgs[victim]["signature"]}
        relayed = server.collect_keys(key_msgs)
        envs = []
        for u in units:
            if acts.get("dropout") == u.id:
                events.append({"client": u.id, "event": "dropped out after sending its mask key"}); continue
            local, n = u.fit_local(name, g_states[u.id], local_epochs, pos_weight, mu, seed=r + 1)
            if acts.get("scale") == u.id:
                local = {k: g_states[u.id][k] + (local[k] - g_states[u.id][k]) * 20 for k in local}
            try:
                env, delta = clients[u.id].make_masked_update(hdrs[u.id], g_states[u.id], local, n, relayed, pubs)
            except SecurityError as e:
                events.append({"client": u.id, "event": "refused to send", "reason": str(e)}); continue
            if keep_view and u.id not in views:
                hdr_, payload = unseal(server_id, hospital_ids[u.id].public, env)
                views[u.id] = {"true": delta.copy(), "seen_by_server": decode(np.frombuffer(payload, np.uint64))}
            if acts.get("replay") == u.id and u.id in last_env:
                env = last_env[u.id]
            last_env[u.id] = env
            if acts.get("mitm_modify") == u.id:
                env = dict(env); ct = bytearray(env["ciphertext"].encode()); ct[60] = ord("A") if ct[60] != ord("A") else ord("B")
                env["ciphertext"] = ct.decode()
            envs.append((u.id, env))
            if acts.get("forged") == u.id:
                fake_c = SecAggHospital(u, Identity(u.id), server_id.public); fake_c.session = clients[u.id].session
                envs.append((u.id, fake_c.make_masked_update(hdrs[u.id], g_states[u.id], local, n, relayed, pubs)[0]))
        new, report, decision = server.receive(envs, state)
        aggregated = decision == "aggregated"
        state = new
        entry = {"attempt": attempt, "server_round": server.round, "attacks": acts, "client_events": events, "decisions": report,
                 "round_decision": decision, "round_seconds": round(time.perf_counter() - t0, 2)}
        if aggregated:
            r += 1
            val = {u.id: val_metrics(u, name, state) for u in units}
            okv = [(v["auroc"], len(u.val)) for u, v in zip(units, val.values()) if v["auroc"] is not None]
            score = float(np.average([x for x, _ in okv], weights=[w for _, w in okv])) if okv else float("nan")
            entry.update({"training_round": r, "weighted_val_auroc": score})
            if score > best_score:
                best, best_score = state, score
        entry["masked_update_bytes"] = int(np.mean([len(canonical(e)) for _, e in envs])) if envs else 0
        entry["parameters_bytes"] = n_bytes(state)
        history.append(entry)
        rej = [f"{x['client']}: {x['reasons'][0]}" for x in report if x["status"] == "rejected"]
        log(f"  secagg {name} attempt {attempt}: {decision}" + (f" | rejected {' | '.join(rej)}" if rej else "")
            + (f" | {events}" if events else "") + (f" | val AUROC {entry['weighted_val_auroc']:.4f}" if aggregated else ""))
        if attempt > rounds + 10:
            break
    return best, history, server, globals_, views
