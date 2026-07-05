"""
Unified replot for Fig 5 (SGD residual curves) and Fig 6 (rate parity).

Each figure merges Runge-0.2 and Runge-0.5 into a 1×2 panel with descriptive
panel labels below each subplot.

k = [2, 4, 6, 8], Wong discrete colors. Fig4 x-axis truncated to 8000 epochs.

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python scripts/replot_fig04_fig05_unified.py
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
    setup_paper_style, COLORS, save_figure, add_panel_label, place_legend,
    FIG_DOUBLE,
)

DATA_DIR = ROOT / "results" / "core_exp_b" / "data"
OUT_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"

SEEDS = [42, 123, 456, 789, 1024]

SELECTED_KS = [2, 4, 6, 8]
EPOCH_CUTOFF = 8000

K_COLORS = {
    2: COLORS["blue"],
    4: COLORS["orange"],
    6: COLORS["green"],
    8: COLORS["pink"],
}
K_MARKERS = {2: "o", 4: "s", 6: "^", 8: "D"}

TARGETS = [
    ("runge_0.2", "Runge-0.2"),
    ("runge_0.5", "Runge-0.5"),
]


def load_sgd_data(target_name):
    runs = {}
    for seed in SEEDS:
        path = DATA_DIR / f"{target_name}_sgd_seed{seed}.npz"
        d = np.load(path, allow_pickle=True)
        runs[seed] = {
            "residuals": d["residuals"],
            "record_epochs": d["record_epochs"],
            "H_ep0_eigs": d["H_ep0_eigs"],
        }
    return runs


def compute_residual_curves(runs, k):
    seed_curves = []
    for seed in SEEDS:
        res = runs[seed]
        if k >= res["residuals"].shape[1]:
            return None, None, None
        r_k = res["residuals"][:, k]
        r0 = r_k[0] if np.abs(r_k[0]) > 1e-15 else 1.0
        ratio = r_k / r0
        log_ratio = np.log(np.maximum(np.abs(ratio), 1e-16))
        seed_curves.append(log_ratio)
    seed_curves = np.array(seed_curves)
    mean_curve = np.mean(seed_curves, axis=0)
    epochs = runs[SEEDS[0]]["record_epochs"]
    return epochs, seed_curves, mean_curve


# ============================================================
# Fig 5: SGD residual curves (merged 1×2)
# ============================================================

def plot_fig5():
    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    for ti, (target_name, target_label) in enumerate(TARGETS):
        ax = axes[ti]
        runs = load_sgd_data(target_name)

        fig_min, fig_max = 0.0, 0.0
        curves_data = {}
        for k in SELECTED_KS:
            result = compute_residual_curves(runs, k)
            if result[0] is None:
                print(f"  WARNING: k={k} out of range for {target_name}")
                continue
            curves_data[k] = result
            epochs, _, mean_curve = result
            mask = epochs <= EPOCH_CUTOFF
            fig_min = min(fig_min, mean_curve[mask].min())
            fig_max = max(fig_max, mean_curve[mask].max())

        y_margin = (fig_max - fig_min) * 0.06
        ylim = (fig_min - y_margin, fig_max + y_margin)

        # Draw from k=8 to k=2 so low-freq (large magnitude) lines are on top
        for k in reversed(SELECTED_KS):
            if k not in curves_data:
                continue
            epochs, seed_curves, mean_curve = curves_data[k]
            color = K_COLORS[k]
            for sc in seed_curves:
                ax.plot(epochs, sc, "-", color=color, alpha=0.15, linewidth=0.5)
            ax.plot(epochs, mean_curve, "-", color=color, linewidth=1.8,
                    label=f"$k={k}$")

        ax.set_xlabel("Epoch")
        if ti == 0:
            ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
        ax.set_xlim(0, EPOCH_CUTOFF)
        ax.set_ylim(ylim)
        ax.legend(loc="lower left", fontsize=9, frameon=False)
        add_panel_label(ax, f"({chr(97+ti)}) {target_label}")

    save_figure(fig, str(OUT_DIR / "fig04_sgd_residual"), formats=("pdf", "png"))
    plt.close(fig)
    print("  fig04_sgd_residual merged saved")


# ============================================================
# Fig 6: Rate parity (merged 1×2)
# ============================================================

def compute_parity_data(runs, freqs):
    lr = 1e-3
    all_theory, all_measured, all_ks = [], [], []

    for seed in SEEDS:
        d = runs[seed]
        eigs_0 = d["H_ep0_eigs"]
        residuals = d["residuals"]
        record_epochs = d["record_epochs"]

        for k in freqs:
            if k >= residuals.shape[1] or k >= len(eigs_0):
                continue
            r_k = np.abs(residuals[:, k])
            mask = (record_epochs >= 100) & (record_epochs <= 3000) & (r_k > 1e-15)
            if mask.sum() < 5:
                continue
            log_r = np.log(r_k[mask])
            X = record_epochs[mask].astype(float)
            x_m, y_m = X.mean(), log_r.mean()
            ss_xy = np.sum((X - x_m) * (log_r - y_m))
            ss_xx = np.sum((X - x_m) ** 2)
            if ss_xx == 0:
                continue
            slope = ss_xy / ss_xx
            y_pred = slope * (X - x_m) + y_m
            ss_res = np.sum((log_r - y_pred) ** 2)
            ss_tot = np.sum((log_r - y_m) ** 2)
            r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
            theory_rate = -lr * eigs_0[k]
            if r2 < 0.3 or slope >= 0 or theory_rate >= 0:
                continue
            all_theory.append(theory_rate)
            all_measured.append(slope)
            all_ks.append(k)

    return np.array(all_theory), np.array(all_measured), np.array(all_ks)


def plot_fig6():
    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    # Collect absolute values for axis limits
    all_abs = []
    for target_name, _ in TARGETS:
        runs = load_sgd_data(target_name)
        theory, measured, ks = compute_parity_data(runs, SELECTED_KS)
        all_abs.extend(np.abs(theory).tolist())
        all_abs.extend(np.abs(measured).tolist())

    if not all_abs:
        print("  WARNING: no valid parity data at all")
        plt.close(fig)
        return

    lo = float(np.min(all_abs)) * 0.5
    hi = float(np.max(all_abs)) * 2.0

    for ti, (target_name, target_label) in enumerate(TARGETS):
        ax = axes[ti]
        runs = load_sgd_data(target_name)
        theory, measured, ks = compute_parity_data(runs, SELECTED_KS)

        if len(theory) < 3:
            print(f"  WARNING: too few points for {target_name}")
            continue

        # Use absolute values for log-log
        abs_theory = np.abs(theory)
        abs_measured = np.abs(measured)

        for i in range(len(abs_theory)):
            k = int(ks[i])
            ax.scatter(abs_theory[i], abs_measured[i],
                       c=K_COLORS.get(k, COLORS["gray"]),
                       marker=K_MARKERS.get(k, "o"), s=60, edgecolors="k",
                       linewidths=0.3, zorder=3)

        for k in SELECTED_KS:
            ax.scatter([], [], c=K_COLORS[k], marker=K_MARKERS[k],
                       s=60, edgecolors="k", linewidths=0.3, label=f"$k={k}$")

        diag_range = [lo, hi]
        ax.plot(diag_range, diag_range, "k--", linewidth=1, alpha=0.5, label="$y = x$")

        # R² and slope in log-log space
        if len(abs_theory) >= 3:
            log_t = np.log10(abs_theory)
            log_m = np.log10(abs_measured)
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
        ax.set_xlabel(r"$\alpha \lambda_k(H_0)$ (theory)")
        if ti == 0:
            ax.set_ylabel("Measured decay rate")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.legend(loc="lower right", fontsize=9)
        add_panel_label(ax, f"({chr(97+ti)}) {target_label}")

    save_figure(fig, str(OUT_DIR / "fig05_sgd_parity"), formats=("pdf", "png"))
    plt.close(fig)
    print("  fig05_sgd_parity merged saved")


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("  Fig 5/6 Unified Replot (merged 1×2)")
    print(f"  k = {SELECTED_KS}")
    print("=" * 60)

    print("\n--- Fig 5: SGD residual curves ---")
    plot_fig5()

    print("\n--- Fig 6: Rate parity ---")
    plot_fig6()

    print("\nDone.")


if __name__ == "__main__":
    main()
