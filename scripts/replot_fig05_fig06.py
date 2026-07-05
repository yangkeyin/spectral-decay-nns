"""
Replot Fig 6 (fig05a/fig05b rate parity) and Fig 7 (fig06_r2_hdrift).

Fig 6 changes: remove colorbar, annotate k values, larger markers, no title,
               unified axes, keep R²/slope box.
Fig 7 changes: simplified legend (SGD=circle/Adam=triangle, filled/hollow for target),
               bold NTK boundary label with arrow, green/red shaded bands, no title.
"""
import json
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "results" / "core_exp_b" / "data"
OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "thesis" / "小论文撰写" / "figures"

SEEDS = [42, 123, 456, 789, 1024]
DPI = 300
NTK_BOUNDARY = 0.05


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "font.size": 11,
        "mathtext.fontset": "cm",
        "axes.labelsize": 12,
        "axes.titlesize": 11,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "legend.fontsize": 9,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "0.8",
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "text.usetex": False,
    })


def save_fig(fig, path):
    for fmt in ["pdf", "png"]:
        fig.savefig(f"{path}.{fmt}", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
    print(f"  Saved: {path}.{{pdf,png}}")


# ============================================================
# Fig 6: Rate parity plots (fig05a, fig05b)
# ============================================================

K_VALUES = list(range(2, 32, 2))


def compute_parity_data(target_name):
    """Compute (theory_rate, measured_rate, k) pairs for all seeds."""
    lr = 1e-3
    all_theory, all_measured, all_ks = [], [], []

    for seed in SEEDS:
        d = np.load(DATA_DIR / f"{target_name}_sgd_seed{seed}.npz")
        eigs_0 = d["H_ep0_eigs"]
        residuals = d["residuals"]
        record_epochs = d["record_epochs"]

        for k in K_VALUES:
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


def fit_global_regression(theory, measured):
    """Simple linear regression for R² and slope."""
    if len(theory) < 3:
        return 0, 0
    x_m = theory.mean()
    y_m = measured.mean()
    ss_xy = np.sum((theory - x_m) * (measured - y_m))
    ss_xx = np.sum((theory - x_m) ** 2)
    slope = ss_xy / ss_xx if ss_xx > 0 else 0
    y_pred = slope * (theory - x_m) + y_m
    ss_res = np.sum((measured - y_pred) ** 2)
    ss_tot = np.sum((measured - y_m) ** 2)
    r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0
    return r2, slope


ANNOTATE_KS = [2, 6, 14, 30]
ANNOTATE_OFFSETS = {
    2:  (8, -10),
    6:  (8, 8),
    14: (8, -12),
    30: (-12, -14),
}


def plot_parity(target_name, fig_name, unified_xlim, unified_ylim):
    setup_style()
    fig, ax = plt.subplots(figsize=(5, 4))

    theory, measured, ks = compute_parity_data(target_name)
    if len(theory) < 3:
        print(f"  WARNING: too few points for {target_name}")
        plt.close(fig)
        return

    cmap = plt.cm.viridis
    k_min, k_max = 2, 30
    norm = plt.Normalize(k_min, k_max)
    colors = [cmap(norm(k)) for k in ks]

    ax.scatter(theory, measured, c=colors, s=60, edgecolors="k", linewidths=0.4, zorder=3)

    seed0_indices = {}
    for i, k in enumerate(ks):
        if k in ANNOTATE_KS and k not in seed0_indices:
            seed0_indices[k] = i

    for k, i in seed0_indices.items():
        offset = ANNOTATE_OFFSETS.get(k, (6, 6))
        ax.annotate(
            f"$k\\!={k}$",
            (theory[i], measured[i]),
            textcoords="offset points",
            xytext=offset,
            fontsize=8,
            color="0.3",
        )

    diag_range = [min(unified_xlim[0], unified_ylim[0]),
                  max(unified_xlim[1], unified_ylim[1])]
    ax.plot(diag_range, diag_range, "k--", linewidth=1, alpha=0.5, label="$y = x$")

    r2, slope = fit_global_regression(theory, measured)
    ax.text(0.05, 0.95,
            f"$R^2$ = {r2:.3f}\nslope = {slope:.2f}",
            transform=ax.transAxes, va="top", fontsize=9,
            bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7", boxstyle="round,pad=0.3"))

    ax.set_xlabel(r"$-\alpha \lambda_k(H_0)$ (theory)")
    ax.set_ylabel(r"Measured decay rate")
    ax.set_xlim(unified_xlim)
    ax.set_ylim(unified_ylim)
    ax.legend(loc="lower right", fontsize=9)

    save_fig(fig, str(OUT_DIR / fig_name))
    plt.close(fig)


def replot_fig6():
    print("=== Fig 6: Rate parity plots ===")

    all_theory_r02, all_meas_r02, _ = compute_parity_data("runge_0.2")
    all_theory_r05, all_meas_r05, _ = compute_parity_data("runge_0.5")

    all_vals = np.concatenate([all_theory_r02, all_meas_r02, all_theory_r05, all_meas_r05])
    lo = float(np.min(all_vals)) * 1.1
    hi = abs(float(np.min(all_vals))) * 0.05
    unified_xlim = (lo, hi)
    unified_ylim = (lo, hi)

    print(f"  Unified axis range: [{lo:.2e}, {hi:.2e}]")

    plot_parity("runge_0.2", "fig05a_sgd_parity_r02", unified_xlim, unified_ylim)
    plot_parity("runge_0.5", "fig05b_sgd_parity_r05", unified_xlim, unified_ylim)


# ============================================================
# Fig 7: R² vs H-drift (fig06_r2_hdrift)
# ============================================================

def replot_fig7():
    print("\n=== Fig 7: R² vs H-drift ===")
    setup_style()

    with open(DATA_DIR / "summary.json") as f:
        summary = json.load(f)

    fig, ax = plt.subplots(figsize=(6, 4.5))

    sgd_color = "#56B4E9"
    adam_color = "#0072B2"

    for tname in ["runge_0.2", "runge_0.5"]:
        filled = (tname == "runge_0.2")
        fc_sgd = sgd_color if filled else "none"
        fc_adam = adam_color if filled else "none"
        ec_sgd = sgd_color
        ec_adam = adam_color

        for opt_name in ["sgd", "adam"]:
            entries = summary[tname][opt_name]
            drifts = [e["max_H_drift"] for e in entries]

            r2_vals = []
            for e in entries:
                r2_vals.append(e["k4_r2"])
                r2_vals.append(e["k10_r2"])
            drift_vals = []
            for d in drifts:
                drift_vals.append(d)
                drift_vals.append(d)

            if opt_name == "sgd":
                ax.scatter(drift_vals, r2_vals, marker="o", s=50,
                           facecolors=fc_sgd, edgecolors=ec_sgd, linewidths=1.2, zorder=3)
            else:
                ax.scatter(drift_vals, r2_vals, marker="^", s=55,
                           facecolors=fc_adam, edgecolors=ec_adam, linewidths=1.2, zorder=3)

    ax.axvspan(-0.02, NTK_BOUNDARY, color="#c8e6c9", alpha=0.35, zorder=0)
    ax.axvspan(NTK_BOUNDARY, 0.6, color="#ffcdd2", alpha=0.25, zorder=0)

    ax.axvline(NTK_BOUNDARY, color="0.4", linestyle="--", linewidth=1.2, zorder=2)
    ax.annotate(
        "NTK regime\nboundary",
        xy=(NTK_BOUNDARY, 0.55),
        xytext=(NTK_BOUNDARY + 0.10, 0.42),
        fontsize=11, fontweight="bold", color="0.3",
        arrowprops=dict(arrowstyle="-|>", color="0.4", lw=1.5,
                        connectionstyle="arc3,rad=-0.2"),
        va="center", ha="left",
    )

    all_r2_ntk = []
    for tname in ["runge_0.2", "runge_0.5"]:
        for opt_name in ["sgd", "adam"]:
            for e in summary[tname][opt_name]:
                if e["max_H_drift"] < NTK_BOUNDARY:
                    all_r2_ntk.extend([e["k4_r2"], e["k10_r2"]])
    if all_r2_ntk:
        min_r2_ntk = min(all_r2_ntk)
        ax.text(0.02, 0.97,
                f"H drift < {NTK_BOUNDARY}: all $R^2$ > {min_r2_ntk:.2f}",
                transform=ax.transAxes, fontsize=9, va="top",
                bbox=dict(facecolor="#e8f5e9", alpha=0.9, edgecolor="#4caf50",
                          boxstyle="round,pad=0.3"))

    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor=sgd_color,
               markeredgecolor=sgd_color, markersize=8, label="SGD, Runge-0.2"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none",
               markeredgecolor=sgd_color, markeredgewidth=1.2, markersize=8,
               label="SGD, Runge-0.5"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=adam_color,
               markeredgecolor=adam_color, markersize=8, label="Adam, Runge-0.2"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="none",
               markeredgecolor=adam_color, markeredgewidth=1.2, markersize=8,
               label="Adam, Runge-0.5"),
    ]
    ax.legend(handles=legend_elements, fontsize=8.5, loc="lower left",
              framealpha=0.9, edgecolor="0.8")

    ax.set_xlabel(r"Max H-matrix drift $\|H_t - H_0\|_F / \|H_0\|_F$")
    ax.set_ylabel(r"$R^2$ of exponential decay fit")
    ax.set_xlim(-0.01, 0.55)
    ax.set_ylim(0.1, 1.02)

    save_fig(fig, str(OUT_DIR / "fig06_r2_hdrift"))
    plt.close(fig)


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    replot_fig6()
    replot_fig7()
