"""Phase IV: does a LightGBM variant help inside the 4-model ensemble?

    python -m phase4.ens_swap --trees <step-5> --neural <step-6> --obj <objectives folder> \
        --variant patient_bal --seeds 0,1,2 --out <json>

For each seed, two ensembles that differ only in the LightGBM member are cross-fitted on validation
(log-loss weights, isotonic calibration, patient-grouped 5-fold): the reference LightGBM and the
variant, both trained on train_dev with that seed. The other members (XGBoost x5, Event-LSTM,
Transformer) are the locked ones. Paired patient bootstrap of variant - reference."""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

from .common import val_raw
from .ens_study import Ens, cross_fit
from .evalx import evaluate_plus, paired, strip


def main():
    ap = argparse.ArgumentParser()
    for k in ("--trees", "--neural", "--obj", "--variant", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--seeds", default="0,1,2")
    a = ap.parse_args()
    d = val_raw(a.trees, a.neural)
    cohorts = {h: {k: d[h][k] for k in ("y", "pid", "hour")} for h in "AB"}
    res = {}
    for s in a.seeds.split(","):
        for v in ("base", a.variant):
            z = np.load(os.path.join(a.obj, f"val_{v}_s{s}.npz"))
            for h in "AB":
                d[h][f"raw_lgbm_{v}"] = z[h]
        ev = {}
        for v in ("base", a.variant):
            members = ["xgb_ensemble5", f"lgbm_{v}", "lstm_base", "trf_base"]
            sc = {h: cross_fit(lambda: Ens(members), d[h]) for h in "AB"}
            ev[v] = evaluate_plus(cohorts, sc)
        pb = paired(ev["base"], ev[a.variant])
        res[f"seed_{s}"] = {"reference": strip(ev["base"]), "variant": strip(ev[a.variant]), "variant_minus_reference": pb}
        r, b = ev[a.variant], ev["base"]
        print(f"seed {s}: reference DET {b['det_fa15']:.3f} 6h {b['det6_fa15']:.3f} 12hW {b['det12w_fa15']:.3f} util {b['utility_fa15']:.3f} | "
              f"{a.variant} DET {r['det_fa15']:.3f} 6h {r['det6_fa15']:.3f} 12hW {r['det12w_fa15']:.3f} util {r['utility_fa15']:.3f} FA {r['fa_rate']:.3f} | "
              + " ".join(f"Δ{k} {pb[k]['mean']:+.3f} [{pb[k]['ci95'][0]:+.3f},{pb[k]['ci95'][1]:+.3f}]" for k in ("det_fa15", "det6_fa15", "det12w_fa15", "fa_rate", "utility_fa15")), flush=True)
        json.dump(res, open(a.out, "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
