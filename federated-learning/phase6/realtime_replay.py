"""Real-time replay test: real PhysioNet patients fed to the agents one ICU hour at a time.

    python -m phase6.realtime_replay --data <PhysioNet> --primary <bundle> --fallback <bundle> --out <folder> [--per-hospital 60]

A hospital monitor does not have a patient's whole stay; it has the hours recorded so far. For each
replayed patient, at every hour t the agents receive ONLY rows 1..t (as a live feed would deliver
them) and produce the risk, alert, notification and uncertainty for hour t. The test checks:

  1 consistency   the live risk at hour t equals the risk the batch evaluation gave for hour t
                  (so every accuracy figure measured offline also holds in real time) and the
                  live alerts / notifications are the same
  2 timing        processing time per new hour (agents 1 + 2; the explanation timed separately)
  3 warnings      for sepsis patients, the hour of the first live alert / notification relative to
                  the sepsis onset; for non-sepsis patients, whether a false alert occurred

Patients come from the validation cohort only (sepsis and non-sepsis, drawn at random with a fixed
seed); no test, lockbox or dev_confirm patient is used. Aggregates only are written."""
from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np

from fedsepsis.data import load_hospital
from phase3.stage2_data import FOLDERS, stage2_split
from phase5.agents import OrchestratorV5


def replay_patient(orch, p, hospital, explain_last=False):
    T = len(p.y)
    batch = orch.assess(p.x, hospital, end_hour=None, iculos=p.iculos, explain=False)
    b_risk = np.array(batch["risk_history"]); b_alert = b_risk >= batch["audit"]["threshold"]
    b_notif = batch["stages"][1]["output"]["notifications"]
    live_risk, live_alert, live_notif, ms, insufficient, unc_high, fb = [], [], [], [], [], [], []
    for t in range(T):
        t0 = time.perf_counter()
        tr = orch.assess(p.x[:t + 1], hospital, end_hour=None, iculos=p.iculos[:t + 1], explain=False)   # only hours 1..t+1 exist
        ms.append(1000 * (time.perf_counter() - t0))
        out = tr["stages"][1]["output"]
        live_risk.append(tr["audit"]["risk"]); live_alert.append(tr["audit"]["alert"])
        if t in out["notifications"]:
            live_notif.append(t)
        insufficient.append(tr["audit"]["insufficient_data"]); unc_high.append(out["uncertainty"]["level"] == "high")
        fb.append(tr["audit"]["used_fallback"])
    expl_ms = None
    if explain_last:
        t0 = time.perf_counter(); orch.assess(p.x, hospital, end_hour=None, iculos=p.iculos, explain=True)
        expl_ms = 1000 * (time.perf_counter() - t0)
    live_risk = np.array(live_risk); live_alert = np.array(live_alert)
    sepsis = bool(p.y.max() > 0)
    onset = int(np.argmax(p.y)) + 6 if sepsis else None
    first_alert = int(np.argmax(live_alert)) if live_alert.any() else None
    first_notif = live_notif[0] if live_notif else None
    return {"hours": T, "sepsis": sepsis, "onset": onset,
            "max_abs_diff": float(np.max(np.abs(live_risk - b_risk))), "alerts_equal": bool((live_alert == b_alert).all()),
            "notifications_equal": live_notif == b_notif, "ms": ms, "expl_ms": expl_ms,
            "first_alert": first_alert, "first_notification": first_notif,
            "warned_before_onset": bool(sepsis and first_alert is not None and first_alert < onset),
            "hours_early": (onset - first_alert) if sepsis and first_alert is not None and first_alert < onset else None,
            "false_alert": (not sepsis) and first_alert is not None,
            "insufficient_hours": int(np.sum(insufficient)), "uncertain_hours": int(np.sum(unc_high)), "fallback_hours": int(np.sum(fb))}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--primary", "--fallback", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--per-hospital", type=int, default=60)
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    import torch
    torch.set_num_threads(a.threads)
    os.makedirs(a.out, exist_ok=True)
    t_start = time.time()
    log = lambda s: print(f"[{time.time() - t_start:6.0f}s] {s}", flush=True)
    orch = OrchestratorV5(a.primary, a.fallback)
    rows = []
    for h in "AB":
        val = stage2_split(load_hospital(os.path.join(a.data, FOLDERS[h])))["val"]
        rng = np.random.default_rng(2026)
        sep = [p for p in val if p.y.max() > 0]; non = [p for p in val if p.y.max() == 0]
        k = a.per_hospital // 2
        pick = [sep[i] for i in rng.choice(len(sep), k, replace=False)] + [non[i] for i in rng.choice(len(non), k, replace=False)]
        log(f"hospital {h}: validation {len(val)} patients ({len(sep)} sepsis); replaying {len(pick)}")
        for i, p in enumerate(pick):
            r = replay_patient(orch, p, h, explain_last=(i % 10 == 0)); r["hospital"] = h; rows.append(r)
            if (i + 1) % 10 == 0:
                log(f"  {h} {i + 1}/{len(pick)} · max |live − batch| so far {max(x['max_abs_diff'] for x in rows):.2e}")
    ms = np.concatenate([r["ms"] for r in rows]); ex = [r["expl_ms"] for r in rows if r["expl_ms"] is not None]
    sep = [r for r in rows if r["sepsis"]]; non = [r for r in rows if not r["sepsis"]]
    early = [r["hours_early"] for r in sep if r["hours_early"] is not None]
    res = {
        "cohort": "validation only (random sepsis and non-sepsis patients per hospital, seed 2026)",
        "primary_model": json.load(open(os.path.join(a.primary, "config.json")))["version"],
        "fallback_model": json.load(open(os.path.join(a.fallback, "config.json")))["version"],
        "patients": len(rows), "sepsis_patients": len(sep), "non_sepsis_patients": len(non),
        "patient_hours_replayed": int(len(ms)),
        "consistency": {"max_abs_risk_difference": float(max(r["max_abs_diff"] for r in rows)),
                        "patients_alerts_identical": int(sum(r["alerts_equal"] for r in rows)),
                        "patients_notifications_identical": int(sum(r["notifications_equal"] for r in rows))},
        "timing_ms_per_new_hour": {"median": float(np.median(ms)), "p95": float(np.percentile(ms, 95)), "max": float(ms.max())},
        "timing_ms_with_explanation": {"median": float(np.median(ex)), "max": float(np.max(ex)), "n": len(ex)} if ex else None,
        "warnings_in_sample": {"sepsis_warned_before_onset": int(sum(r["warned_before_onset"] for r in sep)),
                               "median_hours_early": float(np.median(early)) if early else None,
                               "non_sepsis_with_false_alert": int(sum(r["false_alert"] for r in non)),
                               "note": "small sample chosen half sepsis / half non-sepsis to exercise the alert path; accuracy figures come from the full sealed cohorts"},
        "hours_flagged": {"insufficient_data": int(sum(r["insufficient_hours"] for r in rows)), "high_uncertainty": int(sum(r["uncertain_hours"] for r in rows)),
                          "fallback_used": int(sum(r["fallback_hours"] for r in rows))},
        "per_hospital": {h: {"patients": sum(r["hospital"] == h for r in rows),
                             "median_ms": float(np.median(np.concatenate([r["ms"] for r in rows if r["hospital"] == h])))} for h in "AB"},
        "seconds": round(time.time() - t_start),
    }
    json.dump(res, open(os.path.join(a.out, "realtime_replay.json"), "w"), indent=1)
    log(json.dumps({k: res[k] for k in ("patient_hours_replayed", "consistency", "timing_ms_per_new_hour", "timing_ms_with_explanation", "warnings_in_sample")}))


if __name__ == "__main__":
    main()
