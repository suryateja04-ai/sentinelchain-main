"""Phase IV Step 7 driver: every alert rule on validation patients (nested patient-grouped CV),
compared with the plain threshold under the same nesting; paired patient bootstrap.

    python -m phase4.alert_study --cache <stage-2 cache> --trees <step-5> --neural <step-6> \
        --final <stage-2 final> --out <json> [--scores <npz with A,B validation scores>]

Default input: the locked ensemble's cross-fitted validation scores. --scores evaluates another
system's validation scores (same rows)."""
from __future__ import annotations

import argparse
import json

import numpy as np

from phase3.stage2_eval import patients_from_rows

from . import alerts as AL
from .common import baseline_scores


def to_pats(c, p):
    return [{"pid": q.pid, "score": q.score, "septic": q.septic, "onset": q.onset} for q in patients_from_rows(c["y"], c["pid"], c["hour"], p)]


def arrays(fl):
    allf = fl["A"] + fl["B"]
    sep = np.array([f[0] for f in allf])
    return sep, {k: np.array([f[i] for f in allf]) for i, k in ((1, "det"), (2, "det6"), (3, "det12w"))}


def paired(base, new, n=2000, seed=5):
    rng = np.random.default_rng(seed)
    sep, fb = arrays(base); _, fn = arrays(new)
    s, q = np.flatnonzero(sep), np.flatnonzero(~sep)
    d = {k: [] for k in ("det", "det6", "det12w", "fa")}
    for _ in range(n):
        i = rng.choice(s, len(s)); j = rng.choice(q, len(q))
        for k in ("det", "det6", "det12w"):
            d[k].append(fn[k][i].mean() - fb[k][i].mean())
        d["fa"].append(fn["det"][j].mean() - fb["det"][j].mean())
    return {k: {"mean": float(np.mean(v)), "ci95": [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]} for k, v in d.items()}


def main():
    ap = argparse.ArgumentParser()
    for k in ("--cache", "--trees", "--neural", "--final", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--scores", default=None)
    ap.add_argument("--rules", default="raw,ema,mean,consec,trend,hourband,hourband_ema")
    a = ap.parse_args()
    sc = baseline_scores(a.cache, a.trees, a.neural, a.final, cohorts=("val",))["val"]
    if a.scores:
        z = np.load(a.scores)
        for h in "AB":
            sc[h]["p"] = z[h]
    pats = {h: to_pats(sc[h], sc[h]["p"]) for h in "AB"}
    res = {}
    base_fl = None
    for rule in a.rules.split(","):
        fl, chosen = AL.nested(pats, rule)
        allf = fl["A"] + fl["B"]
        summ = AL.summarise(allf)
        per_h = {h: AL.summarise(fl[h]) for h in "AB"}
        if rule == "raw":
            base_fl = fl
        res[rule] = {"pooled": summ, "hospitals": per_h, "chosen_params": chosen,
                     "vs_raw": paired(base_fl, fl) if rule != "raw" else None}
        v = res[rule]["vs_raw"]
        print(f"{rule:13s} DET {summ['det']:.3f} 6h {summ['det6']:.3f} 12hW {summ['det12w']:.3f} FA {summ['fa']:.3f}"
              + (f" | Δdet {v['det']['mean']:+.3f} [{v['det']['ci95'][0]:+.3f},{v['det']['ci95'][1]:+.3f}] "
                 f"Δ12hW {v['det12w']['mean']:+.3f} [{v['det12w']['ci95'][0]:+.3f},{v['det12w']['ci95'][1]:+.3f}] "
                 f"ΔFA {v['fa']['mean']:+.3f}" if v else ""), flush=True)
    # notification burden of the plain threshold, all validation patients (descriptive)
    notif = {}
    for h in "AB":
        st = AL.patient_stats(pats[h], "raw", {})
        T = AL.fit_T(st)
        notif[h] = {f"cooldown_{c}h": AL.notifications(pats[h], "raw", {}, T, c) for c in (0, 3, 6, 12)}
    res["notifications_raw"] = notif
    json.dump(res, open(a.out, "w"), indent=1, default=float)
    print(json.dumps(notif, indent=1))


if __name__ == "__main__":
    main()
