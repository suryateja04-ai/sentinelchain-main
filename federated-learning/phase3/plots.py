"""Charts for Phase-III Step 2 from thresholds.json and threshold_curves.json.

    python -m phase3.plots --results phase3/results --scores <npz folder>"""
from __future__ import annotations

import argparse
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

C = {"A": "#257de0", "B": "#f47230"}
MODE_MARK = {"phase2": ("Phase-II", "o"), "low_false_alert": ("Low-false-alert", "v"),
             "balanced": ("Balanced", "s"), "high_sensitivity": ("High-sensitivity", "^")}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                     "grid.color": "#e3e8ec", "grid.linewidth": 0.8, "axes.edgecolor": "#9aa5af", "lines.linewidth": 2})


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True); ap.add_argument("--scores", required=True)
    a = ap.parse_args()
    res = json.load(open(os.path.join(a.results, "thresholds.json")))
    cur = json.load(open(os.path.join(a.results, "threshold_curves.json")))
    out = os.path.join(a.results, "figures"); os.makedirs(out, exist_ok=True)

    # 1. ROC and PR, validation (out-of-fold) dashed, test solid
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4))
    for h in "AB":
        r = res["hospitals"][h]
        ax[0].plot(*cur[h]["roc_test"], color=C[h], label=f"Hospital {h} test (AUROC {r['test_auroc']:.3f})")
        ax[0].plot(*cur[h]["roc_val"], color=C[h], ls="--", lw=1.2, label=f"Hospital {h} validation ({r['val_auroc_oof']:.3f})")
        p, rc = cur[h]["pr_test"]; ax[1].plot(rc, p, color=C[h], label=f"Hospital {h} test (AUPRC {r['test_auprc']:.3f})")
        p, rc = cur[h]["pr_val"]; ax[1].plot(rc, p, color=C[h], ls="--", lw=1.2, label=f"Hospital {h} validation ({r['val_auprc_oof']:.3f})")
    ax[0].plot([0, 1], [0, 1], color="#b0b9c2", lw=1, ls=":"); ax[0].set(xlabel="False-positive rate", ylabel="Sensitivity", title="ROC (hourly windows)")
    ax[1].set(xlabel="Sensitivity (recall)", ylabel="Precision", title="Precision–recall (hourly windows)", ylim=(0, 0.6))
    for x in ax: x.legend(fontsize=7.5, frameon=False)
    fig.tight_layout(); fig.savefig(os.path.join(out, "roc_pr.png"), dpi=160); plt.close(fig)

    # 2. trade-off: early detection vs patient false-alert rate (validation sweep), modes marked
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    for i, h in enumerate("AB"):
        rows = sorted(cur[h]["val_rows"], key=lambda r: r["false_alert_rate"])
        fa = [r["false_alert_rate"] * 100 for r in rows]
        ax[i].plot(fa, [r["flagged_rate"] * 100 for r in rows], color=C[h], label="flagged before onset")
        ax[i].plot(fa, [r["flagged_6h_rate"] * 100 for r in rows], color=C[h], ls="--", lw=1.4, label="flagged ≥ 6 h before onset")
        ax[i].plot(fa, [r["sensitivity"] * 100 for r in rows], color="#5c6873", lw=1.2, label="hourly sensitivity")
        ops = res["hospitals"][h]["validation_operating_points"]
        for key, op in (("phase2", ops["phase2"]), ("low_false_alert", ops["fa_5"]), ("balanced", ops["max_utility"]), ("high_sensitivity", ops["sens_80"])):
            ax[i].scatter(op["false_alert_rate"] * 100, op["flagged_rate"] * 100, marker=MODE_MARK[key][1], s=55, color="#16212b", zorder=5)
            off = {"phase2": (6, 6), "low_false_alert": (-4, -14), "balanced": (-30, 8), "high_sensitivity": (6, -12)}[key]
            ax[i].annotate(MODE_MARK[key][0], (op["false_alert_rate"] * 100, op["flagged_rate"] * 100), xytext=off,
                           textcoords="offset points", fontsize=7.5)
        ax[i].set(xlabel="Non-sepsis patients with ≥1 false alert (%)", title=f"Hospital {h} · validation", xlim=(0, 60), ylim=(0, 100))
    ax[0].set_ylabel("%"); ax[0].legend(fontsize=7.5, frameon=False, loc="lower right")
    fig.tight_layout(); fig.savefig(os.path.join(out, "tradeoff_false_alerts.png"), dpi=160); plt.close(fig)

    # 3. metrics vs threshold, incl. normalised PhysioNet utility
    fig, ax = plt.subplots(1, 2, figsize=(9.5, 4), sharey=True)
    for i, h in enumerate("AB"):
        rows = sorted(cur[h]["val_rows"], key=lambda r: r["threshold"])
        t = [r["threshold"] for r in rows]
        for key, lab, st in (("sensitivity", "hourly sensitivity", "-"), ("flagged_rate", "patients flagged before onset", "--"),
                             ("false_alert_rate", "patients with a false alert", ":"), ("utility", "normalised utility", "-")):
            ax[i].plot(t, [r[key] for r in rows], ls=st, color="#0b6e63" if key == "utility" else C[h], lw=2.4 if key == "utility" else 1.5, label=lab)
        for key, thr in res["hospitals"][h]["modes"].items():
            ax[i].axvline(thr, color="#9aa5af", lw=0.8)
            ax[i].text(thr, 0.98, MODE_MARK[key][0], rotation=90, fontsize=6.5, va="top", ha="right",
                       transform=ax[i].get_xaxis_transform(), color="#5c6873")
        ax[i].set(xscale="log", xlabel="Alert threshold (stacking probability)", title=f"Hospital {h} · validation", ylim=(0, 1.0))
    ax[0].legend(fontsize=7.5, frameon=False, loc="lower left", bbox_to_anchor=(0.0, 0.25))
    fig.tight_layout(); fig.savefig(os.path.join(out, "metrics_vs_threshold.png"), dpi=160); plt.close(fig)

    # 4. calibration of the stacking probability (test)
    fig, ax = plt.subplots(figsize=(4.6, 4))
    for h in "AB":
        d = np.load(os.path.join(a.scores, f"{h}_test.npz")); p, y = d["p"], d["y"]
        q = np.quantile(p, np.linspace(0, 1, 11)); b = np.clip(np.searchsorted(q[1:-1], p, side="right"), 0, 9)
        ax.plot([p[b == k].mean() * 100 for k in range(10)], [y[b == k].mean() * 100 for k in range(10)], marker="o", ms=4, color=C[h], label=f"Hospital {h}")
    ax.plot([0, 16], [0, 16], color="#b0b9c2", lw=1, ls=":")
    ax.set(xlabel="Predicted risk (%) · decile mean", ylabel="Observed sepsis-window rate (%)", title="Calibration · test")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "calibration_test.png"), dpi=160); plt.close(fig)
    print("figures in", out)


if __name__ == "__main__":
    main()
