"""Access control inside the hospital – patient data only for authorised staff, for a valid reason.

Authentication
  * password stored only as a salted scrypt hash (never the password itself)
  * second factor: 6-digit time-based one-time code (TOTP, RFC 6238) from the user's authenticator
  * 5 failed logins in a row lock the account for 15 minutes
  * sessions expire after 15 minutes without activity and 8 hours at most; logout ends them
  * a user belongs to one hospital: an account of Hospital B cannot open Hospital A's gateway

Authorisation (role-based + attribute-based)
  role             may do                                                     may NOT
  clinician        read identified records + assess risk for patients of       patients of other wards (except
                   their own ward(s); acknowledge alerts                        break-glass), user admin
  nurse            read records + view risk for their ward(s)                   run training, user admin
  data_analyst     de-identified (pseudonymised) records only                   identified records
  ml_engineer      start local federated training inside the unit (data is     view any record
                   used in memory, never displayed); model monitoring
  administrator    manage accounts, read the audit log                          any patient data (separation of duties)
  privacy_officer  read and verify the audit log                                any patient data
  Break-glass: a clinician can open a patient outside their ward in an emergency only by giving a reason;
  access is granted, flagged and listed for review.

Every request – allowed or denied – is written to the hospital's tamper-evident audit log (ledger.py)
with user, role, action, pseudonymised patient, decision and reason.
"""
from __future__ import annotations

import hmac
import hashlib
import io
import os
import secrets
import struct
import time

import numpy as np
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

import pandas as pd

from fedsepsis.config import FEATURES, FIO2_MAX, LABEL
from fedsepsis.data import Patient

from .crypto import SecurityError, b64, unb64
from .ledger import HashChainLog
from .vault import HospitalVault

PERMISSIONS = {
    "clinician": {"record:read", "risk:assess", "alert:ack"},
    "nurse": {"record:read", "risk:view", "alert:ack"},
    "data_analyst": {"record:read_deidentified"},
    "ml_engineer": {"training:run", "monitor:read"},
    "administrator": {"user:manage", "audit:read"},
    "privacy_officer": {"audit:read"},
}
WARD_SCOPED = {"record:read", "risk:assess", "risk:view", "alert:ack"}
MAX_FAILS, LOCK_S, IDLE_S, MAX_S = 5, 900, 900, 8 * 3600


# ------------------------------------------------------------------ helpers
def hash_password(password: str, salt: bytes | None = None) -> tuple[str, str]:
    salt = salt or os.urandom(16)
    return b64(salt), b64(Scrypt(salt=salt, length=32, n=2 ** 14, r=8, p=1).derive(password.encode()))


def totp(secret: bytes, t: float | None = None, step=30, digits=6) -> str:
    """RFC 6238 time-based one-time password (HMAC-SHA1, as used by authenticator apps)."""
    counter = int((time.time() if t is None else t) // step)
    h = hmac.new(secret, struct.pack(">Q", counter), hashlib.sha1).digest()
    o = h[-1] & 0x0F
    return f"{(struct.unpack('>I', h[o:o + 4])[0] & 0x7FFFFFFF) % 10 ** digits:0{digits}d}"


def ward_of(psv_bytes: bytes) -> str:
    """ICU ward from the PhysioNet Unit1 (medical ICU) / Unit2 (surgical ICU) flags."""
    head = psv_bytes.split(b"\n", 2)
    cols = head[0].decode().strip().split("|"); vals = head[1].decode().strip().split("|")
    row = dict(zip(cols, vals))
    if row.get("Unit1") == "1":
        return "MICU"
    if row.get("Unit2") == "1":
        return "SICU"
    return "ICU-other"


class AccessDenied(SecurityError):
    pass


def parse_record(data: bytes, pid: str) -> Patient:
    """Same parsing and cleaning as fedsepsis.data.read_patient, but from decrypted bytes in memory."""
    df = pd.read_csv(io.BytesIO(data), sep="|")
    x = df[FEATURES].to_numpy(dtype=np.float32)
    f = FEATURES.index("FiO2"); x[x[:, f] > FIO2_MAX, f] = np.nan
    y = df[LABEL].fillna(0).to_numpy(dtype=np.int8) if LABEL in df.columns else np.zeros(len(df), np.int8)
    return Patient(pid, x, y, df["ICULOS"].to_numpy(dtype=np.float32) if "ICULOS" in df.columns else None)


# ------------------------------------------------------------------ gateway
class DataGateway:
    """The only way to reach a hospital's patient data."""

    def __init__(self, hospital_id: str, vault: HospitalVault, audit: HashChainLog, pseudonym_key: bytes | None = None):
        self.hid, self.vault, self.audit = hospital_id, vault, audit
        self._pkey = pseudonym_key or os.urandom(32)
        self.users, self.sessions = {}, {}

    # ---------------- accounts
    def add_user(self, admin_token: str | None, username: str, password: str, role: str, wards=(), hospital: str | None = None) -> bytes:
        if self.users:                                   # the first account is created at installation
            self._check(admin_token, "user:manage", None, "add_user")
        if role not in PERMISSIONS:
            raise ValueError(role)
        salt, ph = hash_password(password)
        otp_secret = os.urandom(20)
        self.users[username] = {"role": role, "wards": set(wards), "hospital": hospital or self.hid, "salt": salt, "hash": ph,
                                "otp": otp_secret, "fails": 0, "locked_until": 0.0}
        self._log(username, role, "account_created", None, "allowed", "")
        return otp_secret

    def pseudonym(self, pid: str) -> str:
        return "P-" + hmac.new(self._pkey, pid.encode(), hashlib.sha256).hexdigest()[:12]

    def _log(self, user, role, action, pid, decision, reason, **extra):
        self.audit.append({"hospital": self.hid, "user": user, "role": role, "action": action,
                           "patient": self.pseudonym(pid) if pid else None, "decision": decision, "reason": reason, **extra})

    # ---------------- authentication
    def login(self, username: str, password: str, otp: str, hospital: str | None = None) -> str:
        u = self.users.get(username)
        if u is None:
            self._log(username, None, "login", None, "denied", "unknown user"); raise AccessDenied("login failed")
        if (hospital or u["hospital"]) != self.hid or u["hospital"] != self.hid:
            self._log(username, u["role"], "login", None, "denied", "account belongs to another hospital"); raise AccessDenied("login failed")
        now = time.time()
        if u["locked_until"] > now:
            self._log(username, u["role"], "login", None, "denied", "account locked"); raise AccessDenied("account locked")
        ok = hmac.compare_digest(hash_password(password, unb64(u["salt"]))[1], u["hash"])
        ok_otp = any(hmac.compare_digest(totp(u["otp"], now + d), otp) for d in (-30, 0, 30))
        if not (ok and ok_otp):
            u["fails"] += 1
            if u["fails"] >= MAX_FAILS:
                u["locked_until"] = now + LOCK_S
            self._log(username, u["role"], "login", None, "denied", "wrong password" if not ok else "wrong one-time code",
                      failed_attempts=u["fails"]); raise AccessDenied("login failed")
        u["fails"] = 0
        token = secrets.token_urlsafe(32)
        self.sessions[hashlib.sha256(token.encode()).hexdigest()] = {"user": username, "start": now, "seen": now}
        self._log(username, u["role"], "login", None, "allowed", "password + one-time code")
        return token

    def logout(self, token: str):
        self.sessions.pop(hashlib.sha256(token.encode()).hexdigest(), None)

    def _session(self, token):
        s = self.sessions.get(hashlib.sha256((token or "").encode()).hexdigest())
        now = time.time()
        if s is None:
            return None, "no valid session"
        if now - s["seen"] > IDLE_S or now - s["start"] > MAX_S:
            self.sessions.pop(hashlib.sha256(token.encode()).hexdigest(), None)
            return None, "session expired"
        s["seen"] = now
        return s, ""

    # ---------------- authorisation
    def _check(self, token, perm, pid, action, break_glass: str | None = None):
        s, why = self._session(token)
        if s is None:
            self._log(None, None, action, pid, "denied", why); raise AccessDenied(why)
        u = self.users[s["user"]]
        if perm not in PERMISSIONS[u["role"]]:
            self._log(s["user"], u["role"], action, pid, "denied", f"role {u['role']} lacks {perm}"); raise AccessDenied(f"{u['role']} may not {perm}")
        if perm in WARD_SCOPED and pid is not None:
            ward = self.vault.tag(pid, "ward")
            if ward not in u["wards"]:
                if break_glass and u["role"] == "clinician" and len(break_glass.strip()) >= 10:
                    self._log(s["user"], u["role"], action, pid, "allowed", "BREAK-GLASS: " + break_glass.strip(), ward=ward, review_required=True)
                    return s["user"], u
                self._log(s["user"], u["role"], action, pid, "denied", f"patient is in {ward}, user covers {sorted(u['wards'])}"); raise AccessDenied("patient not in your ward")
        self._log(s["user"], u["role"], action, pid, "allowed", "")
        return s["user"], u

    # ---------------- data access
    def read_record(self, token, pid: str, break_glass: str | None = None):
        """Identified record (clinical staff of the patient's ward)."""
        self._check(token, "record:read", pid, "read_record", break_glass)
        return parse_record(self.vault.get(pid), pid.rsplit('.', 1)[0])

    def read_deidentified(self, token, pid: str):
        """Pseudonymised record for analysis: the patient ID is replaced, nothing else identifies the patient."""
        self._check(token, "record:read_deidentified", pid, "read_deidentified")
        return parse_record(self.vault.get(pid), self.pseudonym(pid))

    def training_records(self, token, limit=None, names=None):
        """Records for local federated training, used in memory inside the hospital unit only."""
        self._check(token, "training:run", None, "local_training")
        names = list(names) if names is not None else self.vault.names()
        names = names[:limit] if limit else names
        return [parse_record(self.vault.get(n), self.pseudonym(n)) for n in names]

    def authorise(self, token, perm, pid=None, action=None, break_glass=None):
        return self._check(token, perm, pid, action or perm, break_glass)

    def audit_log(self, token):
        self._check(token, "audit:read", None, "read_audit")
        return self.audit.entries, self.audit.verify()

