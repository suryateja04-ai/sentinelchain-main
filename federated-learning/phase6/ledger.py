"""Tamper-evident, append-only log (hash chain + signature on every entry).

Used for two things:
  * the hospital's access audit log – every attempt to reach patient data, allowed or denied;
  * the federated model ledger – every round: global model hash sent, each hospital update's hash and
    signature, the security-layer and orchestrator decisions, and the new global model hash.

Each entry stores the SHA-256 of the previous entry, so changing, deleting or reordering any past entry
breaks every hash after it; each entry is also signed by the log owner's Ed25519 key, so the chain
cannot simply be recomputed by someone who edits the file. `verify()` reports the first broken entry."""
from __future__ import annotations

import datetime as dt
import json
import os

from .crypto import Identity, canonical, sha256, verify

GENESIS = "0" * 64


class HashChainLog:
    def __init__(self, path: str, owner: Identity | None = None, owner_public: dict | None = None):
        self.path, self.owner = path, owner
        self.public = owner.public if owner else owner_public
        self.entries = [json.loads(l) for l in open(path)] if os.path.exists(path) else []

    def append(self, event: dict) -> dict:
        if self.owner is None:
            raise PermissionError("only the log owner can append")
        prev = self.entries[-1]["hash"] if self.entries else GENESIS
        body = {"index": len(self.entries), "time": dt.datetime.now(dt.timezone.utc).isoformat(timespec="milliseconds"), "prev": prev, "event": event}
        h = sha256(canonical(body))
        entry = {**body, "hash": h, "signature": self.owner.sign(h.encode())}
        self.entries.append(entry)
        with open(self.path, "a") as f:
            f.write(json.dumps(entry, sort_keys=True) + "\n")
        return entry

    def verify(self) -> dict:
        entries = [json.loads(l) for l in open(self.path)] if os.path.exists(self.path) else []
        prev = GENESIS
        for i, e in enumerate(entries):
            body = {k: e[k] for k in ("index", "time", "prev", "event")}
            if e["index"] != i or e["prev"] != prev:
                return {"ok": False, "entries": len(entries), "broken_at": i, "reason": "chain broken (entry removed, inserted or reordered)"}
            if sha256(canonical(body)) != e["hash"]:
                return {"ok": False, "entries": len(entries), "broken_at": i, "reason": "entry content changed"}
            if not verify(self.public, e["hash"].encode(), e["signature"]):
                return {"ok": False, "entries": len(entries), "broken_at": i, "reason": "signature invalid"}
            prev = e["hash"]
        return {"ok": True, "entries": len(entries), "head": prev}
