"""Phase VI cryptographic building blocks (standard, well-reviewed primitives only).

Identity      Ed25519 key pair of a party (hospital unit, federated server, approver). The private key
              never leaves its owner; others hold only the public key, so they can check a signature
              but can never create one. (Phase II used HMAC-SHA256 with a key shared with the server –
              the server could in principle have produced a valid tag itself; a signature removes that.)
seal / unseal Authenticated, encrypted message ("envelope") for data in transit:
                X25519 key agreement with a fresh ephemeral key -> HKDF-SHA256 -> AES-256-GCM,
                and the whole envelope signed by the sender's Ed25519 key.
              An outsider who intercepts it can neither read it (confidentiality) nor change it
              without detection (integrity); the receiver knows who sent it (authenticity).
aes_encrypt / aes_decrypt   AES-256-GCM with associated data, used for data at rest.
"""
from __future__ import annotations

import base64
import hashlib
import json
import os

from cryptography.exceptions import InvalidSignature, InvalidTag
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey
from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

RAW = dict(encoding=serialization.Encoding.Raw, format=serialization.PublicFormat.Raw)
b64 = lambda b: base64.b64encode(b).decode()
unb64 = base64.b64decode


class SecurityError(Exception):
    """Raised whenever a check fails; the message says which one."""


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


class Identity:
    """Signing (Ed25519) and key-agreement (X25519) keys of one party."""

    def __init__(self, name: str, sign_key: Ed25519PrivateKey | None = None, kex_key: X25519PrivateKey | None = None):
        self.name = name
        self._sign = sign_key or Ed25519PrivateKey.generate()
        self._kex = kex_key or X25519PrivateKey.generate()

    @property
    def public(self) -> dict:
        return {"name": self.name, "sign": b64(self._sign.public_key().public_bytes(**RAW)),
                "kex": b64(self._kex.public_key().public_bytes(**RAW))}

    def sign(self, data: bytes) -> str:
        return b64(self._sign.sign(data))

    def shared_key(self, peer_kex_pub: bytes, info: bytes) -> bytes:
        return HKDF(hashes.SHA256(), 32, None, info).derive(self._kex.exchange(X25519PublicKey.from_public_bytes(peer_kex_pub)))


def verify(public: dict, data: bytes, signature: str) -> bool:
    try:
        Ed25519PublicKey.from_public_bytes(unb64(public["sign"])).verify(unb64(signature), data)
        return True
    except (InvalidSignature, ValueError):
        return False


def aes_encrypt(key: bytes, plaintext: bytes, aad: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(key).encrypt(nonce, plaintext, aad)


def aes_decrypt(key: bytes, blob: bytes, aad: bytes) -> bytes:
    try:
        return AESGCM(key).decrypt(blob[:12], blob[12:], aad)
    except InvalidTag as e:
        raise SecurityError("decryption failed: wrong key, wrong context or modified data") from e


def seal(sender: Identity, recipient_public: dict, header: dict, payload: bytes) -> dict:
    """Encrypt `payload` for the recipient and sign the whole envelope as the sender."""
    eph = X25519PrivateKey.generate()
    key = HKDF(hashes.SHA256(), 32, None, b"e6-envelope-v1").derive(eph.exchange(X25519PublicKey.from_public_bytes(unb64(recipient_public["kex"]))))
    header = {**header, "sender": sender.name, "payload_sha256": sha256(payload)}
    aad = canonical(header)
    env = {"header": header, "ephemeral": b64(eph.public_key().public_bytes(**RAW)), "ciphertext": b64(aes_encrypt(key, payload, aad))}
    env["signature"] = sender.sign(canonical({k: env[k] for k in ("header", "ephemeral", "ciphertext")}))
    return env


def unseal(recipient: Identity, sender_public: dict, env: dict) -> tuple[dict, bytes]:
    """Check the sender's signature, then decrypt and check the payload hash. Raises SecurityError."""
    body = canonical({k: env[k] for k in ("header", "ephemeral", "ciphertext")})
    if not verify(sender_public, body, env.get("signature", "")):
        raise SecurityError("signature invalid: message not from the registered sender or modified in transit")
    key = recipient.shared_key(unb64(env["ephemeral"]), b"e6-envelope-v1")
    payload = aes_decrypt(key, unb64(env["ciphertext"]), canonical(env["header"]))
    if sha256(payload) != env["header"]["payload_sha256"]:
        raise SecurityError("payload hash mismatch")
    return env["header"], payload
