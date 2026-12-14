"""Phase VI: the Phase-V agents behind the hospital's security controls.

SecureModelRegistry   loads a bundle only after verify_bundle() succeeds (signed manifest, two-person
                      rule); a bundle that fails is refused and the verified fallback answers
SecureOrchestrator    an assessment needs a valid session with the right permission for that patient's
                      ward (or a recorded break-glass reason); the record is decrypted from the vault in
                      memory only; the result carries the pseudonym, not the patient ID, in its audit
                      record; every request is in the hash-chained access log
"""
from __future__ import annotations

from phase5.agents import ModelRegistry, OrchestratorV5
from phase5.predictor import BundlePredictor

from .access import DataGateway
from .bundle_sign import verify_bundle


class SecureModelRegistry(ModelRegistry):
    def __init__(self, primary: str, fallback: str | None, trust: dict):
        self.trust, self.checks = trust, {}
        super().__init__(primary, fallback)

    def _load(self, path):
        if path is None:
            return None
        chk = verify_bundle(path, self.trust); self.checks[path] = chk
        if not chk["ok"]:
            self.errors.append(f"{path}: refused – {'; '.join(chk['reasons'])}")
            return None
        try:
            return BundlePredictor(path)
        except Exception as e:                            # noqa: BLE001
            self.errors.append(f"{path}: {e}")
            return None


class SecureOrchestrator(OrchestratorV5):
    def __init__(self, primary: str, fallback: str | None, trust: dict, gateway: DataGateway, **kw):
        super().__init__(primary, fallback, **kw)
        self.registry = SecureModelRegistry(primary, fallback, trust)
        self.agents[1].reg = self.registry
        self.gateway = gateway

    def assess_secure(self, token: str, patient_file: str, end_hour=None, break_glass: str | None = None, explain=True):
        self.gateway.authorise(token, "risk:assess", patient_file, "assess_risk", break_glass)
        p = self.gateway.read_record(token, patient_file, break_glass)
        trace = self.assess(p.x, self.gateway.hid, self.gateway.pseudonym(patient_file), end_hour=end_hour, iculos=p.iculos, explain=explain)
        trace["audit"]["model_checks"] = {k: {"ok": v["ok"], "version": v["version"]} for k, v in self.registry.checks.items()}
        self.gateway.audit.append({"hospital": self.gateway.hid, "action": "assessment_result", "trace_id": trace["trace_id"],
                                   "patient": trace["audit"]["patient_id"], "model_version": trace["audit"]["model_version"],
                                   "used_fallback": trace["audit"]["used_fallback"], "alert": trace["audit"]["alert"],
                                   "input_sha256": trace["audit"]["input_sha256"]})
        return trace
