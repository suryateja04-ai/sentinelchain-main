"""Phase-III Steps 7 (lock) and 8 (alert policy), on saved base-model scores.

    python -m phase3.alerts --data <PhysioNet folder> --scores <npz folder> --out phase3/results

1. Locks the ensemble chosen on validation in Step 7 (weighted average of XGB5, LightGBM,
   Event-LSTM and Transformer), refits it on all validation patients of each hospital and scores
   test once.
2. Separates hourly risk from clinical alerts: an alert policy turns the hourly risk into alert
   episodes. Policy parameters are tuned on cross-fitted validation scores only."""
from __future__ import annotations

import argparse
import itertools
import json
import os

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from fedsepsis.metrics import ece

from .common import RowTable, combine_tables, load_split, patient_scores, window_metrics
from .ensemble import Weighted
from .utility import normalized_utility, patient_utility

CHOSEN = "weighted XGB5+LGBM+EvLSTM+TRF"
MEMBERS = ["xgb_ensemble5", "lightgbm", "event_lstm", "transformer"]


def mode_thresholds(table, scores):
    g = np.unique(np.quantile(scores, np.linspace(0.3, 0.9995, 600)))
    sw = table.sweep(g)
    pick_sens = lambda s: float(g[np.flatnonzero(sw["sensitivity"] >= s).max()])
    pick_fa = lambda f: float(g[np.flatnonzero(sw["false_alert_rate"] <= f).min()])
    return {"balanced": float(g[int(np.argmax(sw["utility"]))]), "high_sensitivity": pick_sens(0.80),
            "low_false_alert": pick_fa(0.05), "sens_70": pick_sens(0.70), "fa_15": pick_fa(0.15)}


# ---------------------------------------------------------------------------- alert policies
def run_policy(s, pol):
    """s: hourly risk (NaN = no prediction). Returns (active[h], notify[h]) booleans.
    pol: kind in {threshold, persist, rising}; T main threshold; T_high immediate threshold;
    k consecutive hours; rise = minimum increase over 3 h; cooldown hours between notifications;
    latch = keep the alert active until risk stays below T for `latch` hours (0 = off)."""
    n = len(s); v = np.nan_to_num(s, nan=-1.0)
    T, Th = pol["T"], pol.get("T_high", np.inf)
    hit = v >= T
    if pol["kind"] == "persist":
        run = np.zeros(n, int)
        for i in range(n):
            run[i] = (run[i - 1] + 1 if i else 1) if hit[i] else 0
        cond = (run >= pol["k"]) | (v >= Th)
    elif pol["kind"] == "rising":
        prev = np.r_[np.full(3, np.nan), v[:-3]] if n > 3 else np.full(n, np.nan)
        rise = (v - np.nan_to_num(prev, nan=v)) >= pol["rise"]
        cond = (hit & rise) | (v >= Th)
    else:
        cond = hit
    active = cond.copy()
    if pol.get("latch", 0):
        below = 0; on = False
        for i in range(n):
            if cond[i]:
                on, below = True, 0
            elif on:
                below = below + 1 if v[i] < T else 0
                if below >= pol["latch"]:
                    on = False
            active[i] = on
    notify = np.zeros(n, bool); last = -10 ** 9
    for i in np.flatnonzero(active & ~np.r_[False, active[:-1]]):
        if i - last >= pol.get("cooldown", 0):
            notify[i] = True; last = i
    return active, notify


def policy_metrics(ps, pol):
    n_sep = flag = flag6 = in12 = 0; leads = []; non = fa = 0; hrs = act_h = notes = 0
    obs, best, none = [], [], []
    for p in ps:
        act, note = run_policy(p.score, pol)
        obs.append(patient_utility(p.y, act)); best.append(p.best_u); none.append(p.none_u)
        if p.septic:
            n_sep += 1; o = p.onset
            pre = np.flatnonzero(note[:o] | act[:o]) if o > 0 else np.array([], int)
            if len(pre):
                flag += 1; leads.append(o - pre.min())
                flag6 += int(pre.min() <= o - 6); in12 += int(np.any(act[max(o - 12, 0):o]))
        else:
            non += 1; fa += int(act.any())
            h = int((~np.isnan(p.score)).sum()); hrs += h; act_h += int(act.sum()); notes += int(note.sum())
    return {"flagged_rate": flag / n_sep, "flagged_6h_rate": flag6 / n_sep, "alert_in_12h_rate": in12 / n_sep,
            "median_lead_h": float(np.median(leads)) if leads else None, "false_alert_rate": fa / non,
            "false_alert_hours_per_100_patient_hours": 100 * act_h / max(hrs, 1),
            "notifications_per_non_sepsis_patient_day": 24 * notes / max(hrs, 1),
            "utility": normalized_utility(obs, best, none), "_raw": (sum(obs), sum(best), sum(none), flag, flag6, in12, n_sep, fa, non, act_h, hrs, notes)}


def pooled(mA, mB):
    a, b = mA["_raw"], mB["_raw"]
    s = [x + y for x, y in zip(a, b)]
    o, be, no, flag, flag6, in12, n_sep, fa, non, act_h, hrs, notes = s
    return {"flagged_rate": flag / n_sep, "flagged_6h_rate": flag6 / n_sep, "alert_in_12h_rate": in12 / n_sep,
            "false_alert_rate": fa / non, "false_alert_hours_per_100_patient_hours": 100 * act_h / hrs,
            "notifications_per_non_sepsis_patient_day": 24 * notes / hrs, "utility": (o - no) / (be - no)}


def policy_grid(T, Th):
    pols = [{"name": "threshold", "kind": "threshold", "T": T}]
    for k, f in itertools.product((2, 3), (0.6, 0.8, 1.0)):
        pols.append({"name": f"persist k={k} at {f:g}×T + immediate ≥T_high", "kind": "persist", "k": k, "T": T * f, "T_high": Th})
    for r, f in itertools.product((0.01, 0.02), (0.6, 0.8)):
        pols.append({"name": f"rising +{r:g}/3h at {f:g}×T + immediate ≥T_high", "kind": "rising", "rise": r, "T": T * f, "T_high": Th})
    for c in (6, 12):
        pols.append({"name": f"threshold + cooldown {c} h", "kind": "threshold", "T": T, "cooldown": c})
    for l in (3, 6):
        pols.append({"name": f"threshold + latch until {l} h below T", "kind": "threshold", "T": T, "latch": l})
    return pols


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--scores", "--out"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    oof = np.load(os.path.join(a.out, "ensemble_val_oof.npz"))
    res = {"ensemble": CHOSEN, "members": MEMBERS, "hospitals": {}, "policies": {}}
    vps, tps, modes, tables_v, tables_t = {}, {}, {}, {}, {}
    for h in "AB":
        splits, _ = load_split(a.data, h)
        val = dict(np.load(os.path.join(a.scores, f"{h}_val.npz"))); test = dict(np.load(os.path.join(a.scores, f"{h}_test.npz")))
        pv = oof[f"{h}|{CHOSEN}"]
        comb = Weighted(MEMBERS).fit(val, np.arange(len(val["y"])))          # final: all validation patients
        pt = comb.predict(test)
        vps[h] = patient_scores(splits["val"], val["y"], pv, val["pid"], val["hour"])
        tps[h] = patient_scores(splits["test"], test["y"], pt, test["pid"], test["hour"])
        tables_v[h], tables_t[h] = RowTable(vps[h]), RowTable(tps[h])
        modes[h] = mode_thresholds(tables_v[h], pv)
        modes[h]["high_risk"] = mode_thresholds(tables_v[h], pv)["low_false_alert"]
        res["hospitals"][h] = {"weights": dict(zip(MEMBERS, comb.w.round(4).tolist())), "thresholds": modes[h],
                               "val_auroc": roc_auc_score(val["y"], pv), "test_auroc": roc_auc_score(test["y"], pt),
                               "val_auprc": average_precision_score(val["y"], pv), "test_auprc": average_precision_score(test["y"], pt),
                               "test_brier": float(np.mean((pt - test["y"]) ** 2)), "test_ece": ece(test["y"], pt)}
        res["hospitals"][h]["test_window"] = {m: window_metrics(test["y"], pt >= t) for m, t in modes[h].items()}
        np.save(os.path.join(a.out, f"{h}_test_phase3_ensemble.npy"), pt)
        print(h, res["hospitals"][h]["weights"], {k: round(v, 4) for k, v in modes[h].items()},
              "AUROC val/test", round(res["hospitals"][h]["val_auroc"], 4), round(res["hospitals"][h]["test_auroc"], 4), flush=True)
    yt = np.concatenate([np.load(os.path.join(a.scores, f"{h}_test.npz"))["y"] for h in "AB"])
    pt_all = np.concatenate([np.load(os.path.join(a.out, f"{h}_test_phase3_ensemble.npy")) for h in "AB"])
    res["pooled_test"] = {"auroc": roc_auc_score(yt, pt_all), "auprc": average_precision_score(yt, pt_all),
                          "brier": float(np.mean((pt_all - yt) ** 2)), "ece": ece(yt, pt_all)}
    res["test_modes"] = {}
    for m in ("balanced", "high_sensitivity", "low_false_alert", "sens_70", "fa_15"):
        r = combine_tables([tables_t["A"], tables_t["B"]], [modes["A"][m], modes["B"][m]])
        cm = [window_metrics(np.load(os.path.join(a.scores, f"{h}_test.npz"))["y"], np.load(os.path.join(a.out, f"{h}_test_phase3_ensemble.npy")) >= modes[h][m]) for h in "AB"]
        r.update({k: cm[0][k] + cm[1][k] for k in ("tp", "fp", "tn", "fn")})
        res["test_modes"][m] = r
        print("test", m, {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()}, flush=True)

    # alert policies: tune on validation around the balanced threshold, report test once
    print("\nalert policies (validation → test, pooled A+B)", flush=True)
    for pol_a, pol_b in zip(policy_grid(modes["A"]["balanced"], modes["A"]["high_risk"]),
                            policy_grid(modes["B"]["balanced"], modes["B"]["high_risk"])):
        v = pooled(policy_metrics(vps["A"], pol_a), policy_metrics(vps["B"], pol_b))
        t = pooled(policy_metrics(tps["A"], pol_a), policy_metrics(tps["B"], pol_b))
        res["policies"][pol_a["name"]] = {"validation": v, "test": t}
        print(f"{pol_a['name']:46s} VAL flag {v['flagged_rate']:.3f} 6h {v['flagged_6h_rate']:.3f} FA {v['false_alert_rate']:.3f} "
              f"notif/pd {v['notifications_per_non_sepsis_patient_day']:.2f} U {v['utility']:.3f} | TEST flag {t['flagged_rate']:.3f} "
              f"6h {t['flagged_6h_rate']:.3f} FA {t['false_alert_rate']:.3f} notif/pd {t['notifications_per_non_sepsis_patient_day']:.2f} U {t['utility']:.3f}", flush=True)
    json.dump(res, open(os.path.join(a.out, "ensemble_alerts.json"), "w"), indent=1, default=float)


if __name__ == "__main__":
    main()
