"""
Replot fig06c: Adam piecewise rate parity (1×3 panels).

Segments:
  (a) Early  ep 0–500,    theory from H_ep500
  (b) Mid    ep 4500–5000, theory from H_ep5000
  (c) Late   ep 7500–8000, theory from H_ep8000

Style matches fig05_sgd_parity exactly.

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python scripts/replot_fig06c_adam_piecewise_parity.py
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils.plotting import (
    setup_paper_style, COLORS, save_figure, add_panel_label,
    FIG_TRIPLE,
)

DATA_DIR = ROOT / "results" / "core_exp_b" / "data"
OUT_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"

SEEDS = [42, 123, 456, 789, 1024]
LR = 1e-4

SELECTED_KS = [2, 4, 6, 8]
K_COLORS = {
    2: COLORS["blue"],
    4: COLORS["orange"],
    6: COLORS["green"],
    8: COLORS["pink"],
}
K_MARKERS = {2: "o", 4: "s", 6: "^", 8: "D"}

SEGMENTS = [
    ("Early (ep 0–500)",    0,    500,  "H_ep500_eigs"),
    ("Mid (ep 4500–5000)",  4500, 5000, "H_ep5000_eigs"),
    ("Late (ep 7500–8000)", 7500, 8000, "H_ep8000_eigs"),
]


def load_adam_data():
    runs = {}
    for seed in SEEDS:
        path = DATA_DIR / f"runge_0.2_adam_seed{seed}.npz"
        d = np.load(path, allow_pickle=True)
        runs[seed] = dict(d)
    return runs


def compute_segment_parity(runs, ep_start, ep_end, h_key):
    all_theory, all_measured, all_ks = [], [], []

    for seed in SEEDS:
        d = runs[seed]
        eigs = d[h_key]
        residuals = d["residuals"]
        record_epochs = d["record_epochs"]

        mask = (record_epochs >= ep_start) & (record_epochs <= ep_end)
        if mask.sum() < 4:
            continue

        seg_epochs = record_epochs[mask].astype(float)
        seg_residuals = residuals[mask]

        for k in SELECTED_KS:
            if k >= seg_residuals.shape[1] or k >= len(eigs):
                continue

            r_k = np.abs(seg_residuals[:, k])
            valid = r_k > 1e-15
            if valid.sum() < 4:
                continue

            log_r = np.log(r_k[valid])
            X = seg_epochs[valid]
            x_m, y_m = X.mean(), log_r.mean()
            ss_xy = np.sum((X - x_m) * (log_r - y_m))
            ss_xx = np.sum((X - x_m) ** 2)
            if ss_xx == 0:
                continue

            slope = ss_xy / ss_xx
            theory_rate = LR * eigs[k]

            if slope >= 0 or theory_rate <= 0:
                continue

            all_theory.append(theory_rate)
            all_measured.append(np.abs(slope))
            all_ks.append(k)

    return np.array(all_theory), np.array(all_measured), np.array(all_ks)


def main():
    print("=" * 60)
    print("  Replot fig06c: Adam piecewise rate parity (1×3)")
    print("=" * 60)

    runs = load_adam_data()
    setup_paper_style()

    all_abs = []
    seg_data = []
    for label, ep_s, ep_e, h_key in SEGMENTS:
        theory, measured, ks = compute_segment_parity(runs, ep_s, ep_e, h_key)
        seg_data.append((label, theory, measured, ks))
        if len(theory) > 0:
            all_abs.extend(theory.tolist())
            all_abs.extend(measured.tolist())

    if not all_abs:
        print("  ERROR: no valid data")
        return

    lo = float(np.min(all_abs)) * 0.3
    hi = float(np.max(all_abs)) * 3.0

    fig, axes = plt.subplots(1, 3, figsize=FIG_TRIPLE)

    for ti, (label, theory, measured, ks) in enumerate(seg_data):
        ax = axes[ti]

        if len(theory) < 2:
            print(f"  WARNING: too few points for {label}")
            add_panel_label(ax, f"({chr(97+ti)}) {label}")
            continue

        for i in range(len(theory)):
            k = int(ks[i])
            ax.scatter(theory[i], measured[i],
                       c=K_COLORS.get(k, COLORS["gray"]),
                       marker=K_MARKERS.get(k, "o"), s=60,
                       edgecolors="k", linewidths=0.3, zorder=3)

        diag_range = [lo, hi]
        ax.plot(diag_range, diag_range, "k--", linewidth=1, alpha=0.5,
                label="$y = x$")

        log_t = np.log10(theory)
        log_m = np.log10(measured)
        x_m = log_t.mean()
        y_m = log_m.mean()
        ss_xy = np.sum((log_t - x_m) * (log_m - y_m))
        ss_xx = np.sum((log_t - x_m) ** 2)
        slope_fit = ss_xy / ss_xx if ss_xx > 0 else 0
        y_pred = slope_fit * (log_t - x_m) + y_m
        ss_res = np.sum((log_m - y_pred) ** 2)
        ss_tot = np.sum((log_m - y_m) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        ax.text(0.05, 0.95, f"$R^2$ = {r2:.3f}\nslope = {slope_fit:.2f}",
                transform=ax.transAxes, va="top", ha="left", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7",
                          boxstyle="round,pad=0.3"))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\alpha \lambda_k(H)$ (theory)")
        if ti == 0:
            ax.set_ylabel("Measured decay rate")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")

        if ti == 0:
            for k in SELECTED_KS:
                ax.scatter([], [], c=K_COLORS[k], marker=K_MARKERS[k],
                           s=60, edgecolors="k", linewidths=0.3,
                           label=f"$k = {k}$")
            ax.legend(loc="lower right", fontsize=9)

        add_panel_label(ax, f"({chr(97+ti)}) {label}")

    save_figure(fig, str(OUT_DIR / "fig06c_adam_piecewise_parity"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  fig06c saved")
    print("Done.")


if __name__ == "__main__":
    main()
