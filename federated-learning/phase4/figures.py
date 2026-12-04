"""Phase IV report figures from the aggregate result files (matplotlib, PNG at 200 dpi).

    python -m phase4.figures --results phase4/results --out <folder>"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "legend.frameon": False,
                     "axes.titlesize": 9.5, "axes.titleweight": "bold", "axes.titlecolor": INK, "lines.linewidth": 2})


def save(fig, out, name):
    fig.tight_layout(); fig.savefig(os.path.join(out, f"{name}.png"), dpi=200); plt.close(fig)


def onset_bars(fail, out):
    rows = fail["cohorts"]["val"]["by_onset"]
    order = ["left-censored (positive at first hour)", "onset ≤ 6 h", "7–12 h", "13–24 h", "25–48 h", "> 48 h"]
    rows = [r for o in order for r in rows if r["group"] == o]
    lab = ["Positive at first hour", "7–12 h", "13–24 h", "25–48 h", "> 48 h"] if len(rows) == 5 else [r["group"] for r in rows]
    fig, ax = plt.subplots(figsize=(6.2, 2.6))
    y = np.arange(len(rows))[::-1]
    v = [r["rate"] for r in rows]; lo = [r["rate"] - r["ci95"][0] for r in rows]; hi = [r["ci95"][1] - r["rate"] for r in rows]
    ax.barh(y, v, height=0.55, color=BLUE, xerr=[lo, hi], error_kw={"ecolor": MUTED, "elinewidth": 1, "capsize": 2})
    for yy, vv, r in zip(y, v, rows):
        ax.text(r["ci95"][1] + 0.02, yy, f"{100 * vv:.0f}%  (n = {r['n']})", va="center", ha="left", color=INK, fontsize=8)
    ax.set_yticks(y); ax.set_yticklabels(lab); ax.set_xlim(0, 1.2); ax.set_xticks([0, .2, .4, .6, .8, 1.0]); ax.set_xlabel("Sepsis patients flagged before onset (95% CI)")
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.grid(axis="y", visible=False)
    ax.set_title("Detection by onset time after ICU admission (validation)", loc="left")
    save(fig, out, "fig_onset")


def trajectory(fail, out):
    fig, ax = plt.subplots(figsize=(6.2, 2.7))
    for g, col, ls, name in (("detected", BLUE, "-", "Detected patients"), ("missed", ORANGE, "--", "Missed patients")):
        t = fail["trajectory_rel_threshold"][g]
        k = sorted(int(x) for x in t); m = [t[str(x)]["median"] for x in k]
        q1 = [t[str(x)]["q1"] for x in k]; q3 = [t[str(x)]["q3"] for x in k]
        ax.fill_between(k, q1, q3, color=col, alpha=0.15, linewidth=0); ax.plot(k, m, color=col, ls=ls, label=name)
    ax.axhline(1, color=INK, lw=1, ls=":"); ax.text(-0.5, 1.08, "alert threshold", color=MUTED, fontsize=8, ha="right")
    ax.set_xlabel("Hours relative to sepsis onset"); ax.set_ylabel("Risk ÷ threshold (median, IQR)")
    ax.set_yscale("log"); ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2); ax.set_title("Risk before onset: detected vs missed (validation)", loc="left")
    save(fig, out, "fig_trajectory")


def forest(res, out):
    o, e, al, sw = res["objectives"], res["ensemble"], res["alerts"], res["swap"]
    items = []
    for k, n in (("pre_onset_s0", "Pre-onset hours only"), ("utility_s0", "Utility-weighted"), ("patient_bal_s0", "Patient-balanced"),
                 ("time_w_s0", "Time-weighted"), ("h3_s0", "Horizon 3 h"), ("h9_s0", "Horizon 9 h"), ("h12_s0", "Horizon 12 h"),
                 ("h24_s0", "Horizon 24 h"), ("h12c_s0", "Horizon 12 h, censored"), ("cox_s0", "Cox time-to-event")):
        items.append(("Objective / horizon (LightGBM)", n, o[k]["vs_base_same_seed"]["det_fa15"]))
    for k, n in (("det", "Weights for DET"), ("det6", "Weights for DET ≥ 6 h"), ("utility", "Weights for utility"), ("auprc", "Weights for AUPRC"),
                 ("constrained", "Constrained"), ("dynamic", "Dynamic by ICU hour"), ("trees_only", "Trees only"), ("lightgbm_only", "LightGBM only"),
                 ("networks_only", "Networks only")):
        items.append(("Ensemble", n, e[k]["vs_logloss"]["det_fa15"]))
    for k, n in (("consec", "Consecutive hours"), ("hourband", "Hour-dependent threshold"), ("ema", "Smoothing"), ("trend", "Risk trend")):
        v = al[k]["vs_raw"]["det"]; items.append(("Alert rule", n, v))
    for s in ("0", "1", "2"):
        items.append(("Patient-balanced LightGBM in ensemble", f"seed {s}", sw[f"seed_{s}"]["variant_minus_reference"]["det_fa15"]))
    fig, ax = plt.subplots(figsize=(6.4, 7.4))
    pos, cur, prev, heads = [], 0.0, None, []
    for g, n, _ in items:
        if g != prev:
            cur += 1.3 if prev is not None else 0.0; heads.append((g, cur)); cur += 0.9; prev = g
        pos.append(cur); cur += 1
    y = -np.array(pos)
    for yy, (g, n, v) in zip(y, items):
        col = AQUA if g.startswith("Patient-balanced") else BLUE
        ax.plot([100 * v["ci95"][0], 100 * v["ci95"][1]], [yy, yy], color=col, lw=1.6)
        ax.plot(100 * v["mean"], yy, "o", color=col, ms=5, mec="white", mew=1)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(y); ax.set_yticklabels([f"{n}" for g, n, _ in items], fontsize=7.6)
    for g, p in heads:
        ax.text(-17.3, -p, g, fontsize=7.8, color=INK, fontweight="bold", va="center")
    ax.set_xlim(-17.5, 8); ax.set_xlabel("Δ sepsis patients flagged before onset at FA-15 (percentage points, 95% CI)")
    ax.grid(axis="y", visible=False); ax.set_title("Every Phase-IV candidate vs its baseline (validation)", loc="left")
    save(fig, out, "fig_forest")


def panel_curves(curv, out):
    sets = [("phase3_locked", "lock", "Lockbox · locked Phase-III"), ("phase3_locked", "test", "Test · locked Phase-III"),
            ("phase4_proposed", "dev_confirm", "dev_confirm · Phase-IV")]
    for kind, xl, yl, name in (("roc", "False-positive rate (hours)", "Sensitivity (hours)", "fig_roc"),
                               ("pr", "Recall (hours)", "Precision (hours)", "fig_pr")):
        fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
        for ax, (sysn, coh, title) in zip(axs, sets):
            for h, col, ls in (("A", BLUE, "-"), ("B", ORANGE, "--"), ("pooled", AQUA, ":")):
                x, y = curv[sysn][coh][h][kind]
                ax.plot(x, y, color=col, ls=ls, lw=1.6, label={"A": "Hospital A", "B": "Hospital B", "pooled": "Both"}[h])
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color=GRID, lw=1)
            else:
                ax.set_ylim(0, 0.6)
            ax.set_title(title, loc="left", fontsize=8.5); ax.set_xlabel(xl, fontsize=8)
        axs[0].set_ylabel(yl, fontsize=8); axs[0].legend(fontsize=7.5)
        save(fig, out, name)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6), sharey=True)
    for ax, (sysn, coh, title) in zip(axs, sets):
        for h, col, ls, mk in (("A", BLUE, "-", "o"), ("B", ORANGE, "--", "s")):
            c = np.array(curv[sysn][coh][h]["calibration"])
            ax.plot(c[:, 0], c[:, 1], color=col, ls=ls, marker=mk, ms=4, lw=1.4, label=f"Hospital {h}")
        m = 0.12; ax.plot([0, m], [0, m], color=MUTED, lw=0.8, ls=":")
        ax.set_xlim(0, m); ax.set_ylim(0, m); ax.set_title(title, loc="left", fontsize=8.5); ax.set_xlabel("Mean predicted risk per decile", fontsize=8)
    axs[0].set_ylabel("Observed sepsis-hour rate", fontsize=8); axs[0].legend(fontsize=7.5)
    save(fig, out, "fig_calibration")
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9), sharey=True)
    for (sysn, coh), col, ls, lab in ((("phase3_locked", "lock"), BLUE, "-", "Lockbox"), (("phase3_locked", "test"), ORANGE, "--", "Test"),
                                       (("phase3_locked", "val"), AQUA, ":", "Validation (cross-fitted)")):
        d = np.array(curv[sysn][coh]["detection_vs_false_alert"]); axs[0].plot(d[:, 0], d[:, 1], color=col, ls=ls, label=lab)
    for (sysn, coh), col, ls, lab in ((("phase4_reference", "dev_confirm"), BLUE, "-", "Reference"), (("phase4_proposed", "dev_confirm"), ORANGE, "--", "Proposed (patient-balanced)")):
        d = np.array(curv[sysn][coh]["detection_vs_false_alert"]); axs[1].plot(d[:, 0], d[:, 1], color=col, ls=ls, label=lab)
        axs[1].plot(d[:, 0], d[:, 2], color=col, ls=ls, lw=1, alpha=0.55)
    for ax, t in zip(axs, ("Locked Phase-III model", "dev_confirm (thin lines: ≥ 6 h before onset)")):
        ax.axvline(0.15, color=INK, lw=0.8, ls=":"); ax.text(0.16, 0.95, "15% target", fontsize=7.5, color=MUTED, va="top")
        ax.set_xlim(0, 0.6); ax.set_ylim(0, 1); ax.set_title(t, loc="left", fontsize=8.5)
        ax.set_xlabel("Non-sepsis patients with a false alert", fontsize=8); ax.legend(fontsize=7.5, loc="lower right")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    axs[0].set_ylabel("Sepsis patients flagged before onset", fontsize=8)
    save(fig, out, "fig_det_fa")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    L = lambda f: json.load(open(os.path.join(a.results, f)))
    fail = L("failure.json")
    onset_bars(fail, a.out); trajectory(fail, a.out)
    forest({"objectives": L("objectives.json"), "ensemble": L("ensemble_study.json"), "alerts": L("alert_rules.json"),
            "swap": L("ensemble_swap_patient_bal.json")}, a.out)
    panel_curves(L("curves.json"), a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
