"""Phase V report figures (matplotlib PNG, 200 dpi) from the committed aggregate result files.

    python -m phase5.figures --results phase5/results --out <folder>"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from phase4.figures import AQUA, BLUE, GRID, INK, MUTED, ORANGE, save  # noqa: E402  (shared style)


def operating_points(rel, out):
    op = rel["operating_points"]; ks = sorted(op, key=int)
    fa = [op[k]["fa_rate"] for k in ks]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for key, col, ls, lab in (("det_fa15", BLUE, "-", "Before onset"), ("det12w_fa15", ORANGE, "--", "In the 12 h before onset"), ("det6_fa15", AQUA, ":", "≥ 6 h before onset")):
        axs[0].plot(fa, [op[k][key] for k in ks], color=col, ls=ls, marker="o", ms=4, label=lab)
    for k, f in zip(ks, fa):
        axs[0].annotate(f"{100 * op[k]['det_fa15']:.0f}%", (f, op[k]["det_fa15"]), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=7.5, color=INK)
    axs[0].set_title("Sepsis patients warned", loc="left", fontsize=8.5)
    for key, col, ls, lab in (("early_onset", ORANGE, "--", "Onset ≤ 24 h"), ("late_onset", BLUE, "-", "Onset > 24 h")):
        axs[1].plot(fa, [op[k][key]["detected"] for k in ks], color=col, ls=ls, marker="o", ms=4, label=lab)
    axs[1].set_title("Before onset, by onset time", loc="left", fontsize=8.5)
    for ax in axs:
        ax.set_xlabel("Non-sepsis patients with a false alert (dev_confirm)", fontsize=8); ax.set_ylim(0, 1); ax.legend(fontsize=7.5, loc="lower right")
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    save(fig, out, "fig_operating_points")


def demo(dm, out):
    fig, ax = plt.subplots(figsize=(7.2, 2.8))
    thr = dm["threshold"]
    for k, col, ls, lab in (("detected", BLUE, "-", "Sepsis patient, warned"), ("missed", ORANGE, "--", "Sepsis patient, missed"), ("non_sepsis", AQUA, ":", "Patient without sepsis")):
        p = dm["patients"][k]; r = np.array(p["risk_history"])
        ax.plot(np.arange(1, len(r) + 1), r, color=col, ls=ls, label=lab)
        if p["onset_hour"]:
            ax.axvline(p["onset_hour"], color=col, lw=0.8, ls=":"); ax.text(p["onset_hour"] + 0.3, ax.get_ylim()[1] * 0.92 if False else 0.0, "", fontsize=7)
    ax.axhline(thr, color=INK, lw=1, ls=":"); ax.text(1, thr * 1.05, "alert threshold (Hospital A)", fontsize=7.5, color=MUTED, va="bottom")
    ax.set_xlabel("Hour in ICU (assessment up to the onset hour)", fontsize=8); ax.set_ylabel("Calibrated risk", fontsize=8)
    ax.set_title("Risk history from the Phase-V agents (validation patients)", loc="left", fontsize=8.5); ax.legend(fontsize=7.5, loc="upper left")
    save(fig, out, "fig_demo_risk")
    p = dm["patients"]["detected"]; f = p["factors"][:8]
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), gridspec_kw={"width_ratios": [1.15, 1]})
    y = np.arange(len(f))[::-1]
    axs[0].barh(y, [x["score"] for x in f], color=[BLUE if x["score"] > 0 else ORANGE for x in f], height=0.6)
    axs[0].set_yticks(y); axs[0].set_yticklabels([x["name"] for x in f], fontsize=7.5); axs[0].axvline(0, color=INK, lw=0.8)
    axs[0].set_title("What moved this patient's risk", loc="left", fontsize=8.2); axs[0].set_xlabel("← lowers risk · raises risk →", fontsize=7.5)
    axs[0].grid(axis="y", visible=False)
    for k, col, ls, lab in (("lstm", BLUE, "-", "Event-LSTM"), ("trf", ORANGE, "--", "Transformer")):
        t = p["network_temporal"].get(k)
        if t:
            axs[1].plot(np.arange(-len(t) + 1, 1), t, color=col, ls=ls, marker="o", ms=3, label=lab)
    axs[1].axhline(0, color=INK, lw=0.8); axs[1].set_xlabel("Hour relative to the assessed hour", fontsize=7.5)
    axs[1].set_title("Which hours mattered (IG)", loc="left", fontsize=8.2); axs[1].legend(fontsize=7.5)
    save(fig, out, "fig_explain")


def early_forest(eo, out):
    items = []
    for s in sorted(k for k in eo if k.startswith("seed_")):
        for v, n in (("early_expert", "Early/late experts"), ("early_weight", "Early hours ×2"), ("hard_pos", "Hard-positive mining")):
            if v in eo[s]:
                items.append((f"{n} · seed {s[-1]}", eo[s][v]["ensemble_vs_baseline"]["det_fa15"], eo[s][v]["early_onset_vs_baseline"]))
    if not items:
        return
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 0.38 * len(items) + 1.2), sharey=True)
    y = np.arange(len(items))[::-1]
    for ax, i, t in ((axs[0], 1, "Δ all sepsis patients (points)"), (axs[1], 2, "Δ early-onset patients (points)")):
        for yy, it in zip(y, items):
            v = it[i]; ax.plot([100 * v["ci95"][0], 100 * v["ci95"][1]], [yy, yy], color=BLUE, lw=1.6); ax.plot(100 * v["mean"], yy, "o", color=BLUE, ms=5, mec="white")
        ax.axvline(0, color=INK, lw=0.8); ax.set_title(t, loc="left", fontsize=8.5); ax.grid(axis="y", visible=False)
    axs[0].set_yticks(y); axs[0].set_yticklabels([it[0] for it in items], fontsize=7.6)
    save(fig, out, "fig_early_onset")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    L = lambda f: json.load(open(os.path.join(a.results, f)))
    operating_points(L("reliability.json"), a.out); demo(L("demo.json"), a.out)
    if os.path.exists(os.path.join(a.results, "early_onset.json")):
        early_forest(L("early_onset.json"), a.out)
    print("figures written to", a.out)


if __name__ == "__main__":
    main()
