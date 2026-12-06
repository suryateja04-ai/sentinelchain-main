"""Phase V agent demo and latency: the integrated agents on development (validation) patients.

    python -m phase5.demo --data <PhysioNet> --primary <Phase-IV bundle> --fallback <Phase-III bundle> --out <folder>

Picks one detected and one missed validation sepsis patient and one non-sepsis patient, runs the
three Phase-V agents at every hour (risk history, uncertainty, data sufficiency, notifications)
and the explanation at a chosen hour, and times one full assessment. Aggregate / demo output only."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from fedsepsis.data import load_hospital
from phase3.stage2_data import FOLDERS, stage2_split

from .agents import OrchestratorV5


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--primary", "--fallback", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    orch = OrchestratorV5(a.primary, a.fallback)
    val = stage2_split(load_hospital(os.path.join(a.data, FOLDERS["A"])))["val"]
    model = orch.registry.primary; thr = model.thr["A"]
    picks, seen = {}, {"detected": None, "missed": None, "non_sepsis": None}
    for p in val:
        if all(seen.values()):
            break
        T = len(p.y)
        if T < 30 or T > 90:
            continue
        r = model.predict(p.x, "A", p.iculos)["risk"]
        if p.y.max() > 0:
            on = int(np.argmax(p.y)) + 6
            if on < 18:
                continue
            k = "detected" if (r[:on] >= thr).any() else "missed"
        else:
            k = "non_sepsis"
        if seen[k] is None:
            seen[k] = p
    out = {"threshold": thr, "model_version": model.version, "patients": {}}
    for k, p in seen.items():
        on = int(np.argmax(p.y)) + 6 if p.y.max() > 0 else None
        hour = min((on or len(p.y)) - 1, len(p.y) - 1)
        tr = orch.assess(p.x, "A", f"{k}-patient", end_hour=hour, iculos=p.iculos)
        ex = next(s for s in tr["stages"] if s["agent"].startswith("Explain"))["output"]
        pr = next(s for s in tr["stages"] if s["agent"].startswith("Sepsis"))["output"]
        da = next(s for s in tr["stages"] if s["agent"].startswith("Data"))["output"]
        out["patients"][k] = {"hours": len(p.y), "onset_hour": on, "assessed_hour": hour + 1, "risk_history": tr["risk_history"],
                              "risk_percent": pr["risk_percent"], "alert": pr["alert"], "uncertainty": pr["uncertainty"], "notifications": pr["notifications"],
                              "members": pr["members"], "factors": ex["factors"], "network_temporal": ex["network_temporal"],
                              "observations": ex["observations"], "missing_information": ex["missing_information"], "guidance": ex["guidance"],
                              "sufficiency_at_hour": da["sufficiency"], "stage_ms": {s["agent"]: s["ms"] for s in tr["stages"]}}
        print(k, "risk", pr["risk_percent"], "alert", pr["alert"], "factors", [f["name"] for f in ex["factors"][:4]], flush=True)
    # sufficiency early in a stay, and latency of a full assessment (prediction + explanation)
    p = seen["detected"]
    out["early_hour_example"] = orch.assess(p.x, "A", "early", end_hour=2, iculos=p.iculos, explain=False)["stages"][0]["output"]["sufficiency"]
    ts, tp = [], []
    for t in range(10, 30):
        t0 = time.perf_counter(); orch.assess(p.x, "A", "lat", end_hour=t, iculos=p.iculos, explain=False); tp.append(1000 * (time.perf_counter() - t0))
        t0 = time.perf_counter(); orch.assess(p.x, "A", "lat", end_hour=t, iculos=p.iculos); ts.append(1000 * (time.perf_counter() - t0))
    out["latency_ms"] = {"assessment_without_explanation_median": float(np.median(tp)), "assessment_with_explanation_median": float(np.median(ts)),
                         "note": "whole-record hourly scoring up to the assessed hour, 4 CPU threads"}
    out["monitor"] = orch.monitor.summary()
    json.dump(out, open(os.path.join(a.out, "demo.json"), "w"), indent=1, default=float)
    print(json.dumps(out["latency_ms"]), json.dumps(out["early_hour_example"]))


if __name__ == "__main__":
    main()
