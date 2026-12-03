"""Step 3 figures: history length by ICU-hour band (validation) and early-detection vs false-alert
trade-off of the hour-1 and 16-hour ensembles on the same test patients (evaluation only).

    python -m phase3.early_plots --data <PhysioNet folder> --early <early run folder> --scores16 <npz folder> --results phase3/results"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from .common import RowTable, load_split, patient_scores  # noqa: E402

plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e8ec", "axes.edgecolor": "#9aa5af", "lines.linewidth": 2})
BLUE, ORANGE, INK = "#257de0", "#f47230", "#16212b"


def main():
    ap = argparse.ArgumentParser()
    for k in ("--data", "--early", "--scores16", "--results"):
        ap.add_argument(k, required=True)
    a = ap.parse_args()
    er = json.load(open(os.path.join(a.results, "early_results.json")))
    out = os.path.join(a.results, "figures"); os.makedirs(out, exist_ok=True)

    Ws = [4, 8, 12, 16, 24, 48]
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 3.8), sharey=True)
    for i, arch in enumerate(("event_lstm", "transformer")):
        for band, st in (("hours 1–6", ":"), ("hours 7–12", "-."), ("hours 13–16", "--"), ("after hour 16", "-")):
            ax[i].plot(Ws, [er["history_length"][f"{arch}_w{W}"]["bands"][band]["auroc"] for W in Ws], ls=st, color=BLUE, marker="o", ms=3, label=band)
        ax[i].plot(Ws, [er["history_length"][f"{arch}_w{W}"]["val_auroc"] for W in Ws], color=INK, lw=2.4, marker="o", ms=4, label="all hours")
        ax[i].set(xscale="log", xticks=Ws, xticklabels=[str(w) for w in Ws], xlabel="History length (hours)",
                  title=("Event-Aggregation LSTM" if arch == "event_lstm" else "Transformer") + " · validation AUROC", ylim=(0.68, 0.86))
        ax[i].xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "history_length_by_band.png"), dpi=160); plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    for i, h in enumerate("AB"):
        splits, _ = load_split(a.data, h)
        e = dict(np.load(os.path.join(a.early, f"{h}_test.npz"))); p1 = np.load(os.path.join(a.results, f"{h}_test_hour1_ensemble.npy"))
        o = dict(np.load(os.path.join(a.scores16, f"{h}_test.npz"))); p16 = np.load(os.path.join(a.results, f"{h}_test_phase3_ensemble.npy"))
        for p, d, col, lab in ((p1, e, BLUE, "predictions from ICU hour 1"), (p16, o, ORANGE, "16-hour waiting period")):
            t = RowTable(patient_scores(splits["test"], d["y"], p, d["pid"], d["hour"]))
            g = np.unique(np.quantile(p, np.linspace(0.2, 0.9995, 300)))
            sw = t.sweep(g)
            ax[i].plot(100 * sw["false_alert_rate"], 100 * sw["flagged_rate"], color=col, label=f"{lab}: before onset")
            ax[i].plot(100 * sw["false_alert_rate"], 100 * sw["flagged_6h_rate"], color=col, ls="--", lw=1.4, label=f"{lab}: ≥ 6 h before")
        ax[i].set(xlabel="Non-sepsis patients with ≥1 false alert (%)", title=f"Hospital {h} · test patients (all {len(splits['test']):,})",
                  xlim=(0, 60), ylim=(0, 100))
    ax[0].set_ylabel("Sepsis patients flagged (%)"); ax[0].legend(fontsize=7, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "hour1_vs_16h_tradeoff.png"), dpi=160); plt.close(fig)
    print("ok")


if __name__ == "__main__":
    main()
