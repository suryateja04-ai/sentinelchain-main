"""Encrypted hospital data vault – protection of stored patient data against outsiders.

Every patient file of a hospital is stored encrypted with AES-256-GCM:

  data key (DEK)   a random 256-bit key per hospital that encrypts the files
  key-encryption   the DEK is itself stored only in wrapped (encrypted) form, under a key derived from
  key (KEK)        the hospital's master secret with scrypt (memory-hard, slows guessing). In a real
                   deployment the master secret lives in the hospital's hardware security module /
                   key-management service, never on the same disk as the data
  per file         a fresh 96-bit nonce; the hospital ID and the file name are bound to the ciphertext
                   as associated data, so a file cannot be swapped with another or moved to another
                   hospital's vault without detection; any changed byte makes decryption fail

Someone who copies the vault folder (stolen disk, backup, intruder on the network) sees only random
bytes. Decryption happens in memory inside the hospital unit, and only through the access-controlled
data gateway (access.py)."""
from __future__ import annotations

import glob
import json
import os

from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from .crypto import SecurityError, aes_decrypt, aes_encrypt, b64, sha256, unb64

SCRYPT = dict(length=32, n=2 ** 15, r=8, p=1)


def _kek(master_secret: bytes, salt: bytes) -> bytes:
    return Scrypt(salt=salt, **SCRYPT).derive(master_secret)


class HospitalVault:
    META = "vault.json"

    def __init__(self, folder: str, hospital_id: str, master_secret: bytes):
        self.folder, self.hid = folder, hospital_id
        meta_f = os.path.join(folder, self.META)
        if not os.path.exists(meta_f):
            raise SecurityError(f"no vault in {folder}")
        self.meta = json.load(open(meta_f))
        if self.meta["hospital_id"] != hospital_id:
            raise SecurityError("vault belongs to another hospital")
        kek = _kek(master_secret, unb64(self.meta["salt"]))
        self._dek = aes_decrypt(kek, unb64(self.meta["wrapped_dek"]), f"dek|{hospital_id}".encode())   # wrong secret -> SecurityError

    # ------------------------------------------------------------------ creation
    @classmethod
    def create(cls, folder: str, hospital_id: str, master_secret: bytes) -> "HospitalVault":
        os.makedirs(folder, exist_ok=True)
        salt, dek = os.urandom(16), os.urandom(32)
        wrapped = aes_encrypt(_kek(master_secret, salt), dek, f"dek|{hospital_id}".encode())
        json.dump({"hospital_id": hospital_id, "cipher": "AES-256-GCM", "kdf": {"name": "scrypt", **{k: v for k, v in SCRYPT.items() if k != "length"}},
                   "salt": b64(salt), "wrapped_dek": b64(wrapped), "files": {}}, open(os.path.join(folder, cls.META), "w"), indent=1)
        return cls(folder, hospital_id, master_secret)

    def _aad(self, name: str) -> bytes:
        return f"{self.hid}|{name}".encode()

    def put(self, name: str, data: bytes, tags: dict | None = None):
        """tags: non-identifying routing information kept in the index (e.g. the ICU ward)."""
        blob = aes_encrypt(self._dek, data, self._aad(name))
        with open(os.path.join(self.folder, name + ".enc"), "wb") as f:
            f.write(blob)
        self.meta["files"][name] = {"plain_sha256": sha256(data), "bytes": len(data), **(tags or {})}

    def save(self):
        json.dump(self.meta, open(os.path.join(self.folder, self.META), "w"), indent=1)

    def import_folder(self, src: str, pattern="*.psv", tagger=None) -> int:
        files = sorted(glob.glob(os.path.join(src, pattern)))
        for p in files:
            data = open(p, "rb").read()
            self.put(os.path.basename(p), data, tagger(data) if tagger else None)
        self.save()
        return len(files)

    # ------------------------------------------------------------------ reading (only via the gateway)
    def names(self) -> list[str]:
        return sorted(self.meta["files"])

    def tag(self, name: str, key: str, default=None):
        return self.meta["files"].get(name, {}).get(key, default)

    def get(self, name: str) -> bytes:
        if name not in self.meta["files"]:
            raise SecurityError(f"{name}: not in this vault")
        p = os.path.join(self.folder, name + ".enc")
        data = aes_decrypt(self._dek, open(p, "rb").read(), self._aad(name))
        if sha256(data) != self.meta["files"][name]["plain_sha256"]:
            raise SecurityError(f"{name}: content hash mismatch")
        return data
