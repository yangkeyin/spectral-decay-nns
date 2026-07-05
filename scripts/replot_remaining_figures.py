"""Replot fig07, fig10b, fig11, fig12, fig14c to unified publication style.

Maps to LaTeX figure numbers:
  - Figure 10  → fig07_theta_residual   (Core Exp C)
  - Figure 14  → fig10b_rho_parity      (Exp D - PE verification)
  - Figure 15  → fig11_init_loss        (Exp G - init comparison)
  - Figure 16  → fig12_theta_loss_scatter (Exp G - ρ vs loss)
  - Figure 21  → fig14c_psnr_curves     (Exp 2D INR - PSNR)

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python scripts/replot_remaining_figures.py
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression

from utils.plotting import (
    setup_paper_style, COLORS, save_figure, add_panel_label,
    THEORY_STYLE, MEASURED_STYLE, METHOD_STYLE,
    FIG_SINGLE, FIG_WIDE, FIG_DOUBLE, FIG_TRIPLE, FIG_TALL,
)

PAPER_FIG_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"
SEEDS = [42, 123, 456, 789, 1024]

TARGET_RHO_IDEAL = {
    "runge_0.2": 0.2 + np.sqrt(0.04 + 1),
    "runge_0.5": 0.5 + np.sqrt(0.25 + 1),
    "runge_1.0": 1.0 + np.sqrt(1.0 + 1),
}
TARGET_BETA = {"runge_0.2": 0.2, "runge_0.5": 0.5, "runge_1.0": 1.0}

TARGET_2D_RHO = {
    "runge2d_0.3": 0.3 + np.sqrt(0.09 + 1),
    "runge2d_0.5": 0.5 + np.sqrt(0.25 + 1),
}
TARGET_2D_BETA = {"runge2d_0.3": 0.3, "runge2d_0.5": 0.5}


# ============================================================
# Figure 10 (fig07): Frequency-resolved residual — Exp C
# ============================================================

def replot_fig07_theta_residual():
    """Residual decay r_k(t) for 5 init variances, Runge-0.2, k=4 & k=14."""
    data_dir = ROOT / "results" / "core_exp_c" / "data"
    target = "runge_0.2"
    init_stds = [0.1, 0.3, 1.0, 2.0, 3.0]
    display_k = [4, 14]

    std_colors = [
        COLORS["blue"], COLORS["green"], COLORS["yellow"],
        COLORS["pink"], COLORS["orange"],
    ]

    runs = {}
    for std_val in init_stds:
        for seed in SEEDS:
            f = data_dir / f"{target}_std{std_val}_seed{seed}.npz"
            if not f.exists():
                print(f"  WARNING: missing {f.name}")
                continue
            d = np.load(f)
            runs[(std_val, seed)] = {
                "residuals": d["residuals"],
                "record_epochs": d["record_epochs"],
                "theta_init": float(d["theta_init"].flat[0]),
            }

    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    for ai, k in enumerate(display_k):
        ax = axes[ai]
        for si, std_val in enumerate(init_stds):
            curves = []
            for s in SEEDS:
                if (std_val, s) not in runs:
                    continue
                res = runs[(std_val, s)]
                r_k = np.abs(res["residuals"][:, k])
                r0 = r_k[0] if r_k[0] > 1e-15 else 1.0
                curves.append(np.log(np.clip(r_k / r0, 1e-15, None)))

            if not curves:
                continue
            stacked = np.array(curves)
            mean_c = stacked.mean(axis=0)
            std_c = stacked.std(axis=0)
            epochs = runs[(std_val, SEEDS[0])]["record_epochs"]

            rho_init = np.mean([
                runs[(std_val, s)]["theta_init"]
                for s in SEEDS if (std_val, s) in runs
            ])

            ax.plot(epochs, mean_c, "-", color=std_colors[si], linewidth=1.5,
                    label=f"std={std_val} ($\\rho_{{\\min}}$={rho_init:.2f})")
            ax.fill_between(epochs, mean_c - std_c, mean_c + std_c,
                            color=std_colors[si], alpha=0.12)

        ax.axhline(0, color=COLORS["gray"], linewidth=0.5, linestyle=":")
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
        ax.legend(fontsize=7, loc="lower left")
        add_panel_label(ax, f"({chr(97 + ai)})")

    save_figure(fig, str(PAPER_FIG_DIR / "fig07_theta_residual"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  ✓ fig07_theta_residual")


# ============================================================
# Figure 14 (fig10b): ρ parity plot — Exp D
# ============================================================

def replot_fig10b_rho_parity():
    """Parity: ρ_eff (weights, exact) vs ρ (H diagonal slope), Runge-0.2."""
    data_dir = ROOT / "results" / "exp_d" / "data"
    target = "runge_0.2"
    pe_m_values = [0, 1, 2, 4, 8]

    m_markers = {0: "o", 1: "v", 2: "s", 4: "D", 8: "^"}
    m_colors = {
        0: COLORS["blue"], 1: COLORS["cyan"], 2: COLORS["green"],
        4: COLORS["yellow"], 8: COLORS["orange"],
    }

    setup_paper_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)

    all_x, all_y = [], []
    for m_val in pe_m_values:
        for seed in SEEDS:
            f = data_dir / f"{target}_pe_m{m_val}_seed{seed}.npz"
            if not f.exists():
                continue
            d = np.load(f)
            rho_w = float(d.get("ep15000_rho_exact", np.nan))
            rho_m = float(d.get("ep15000_rho_measured", np.nan))
            if np.isnan(rho_w) or np.isnan(rho_m) or rho_m > 100:
                continue
            ax.scatter(rho_w, rho_m, marker=m_markers[m_val],
                       color=m_colors[m_val], s=50, edgecolors="k",
                       linewidths=0.5, zorder=3,
                       label=f"$m={m_val}$" if seed == SEEDS[0] else None)
            all_x.append(rho_w)
            all_y.append(rho_m)

    if all_x:
        lo = min(min(all_x), min(all_y)) * 0.95
        hi = max(max(all_x), max(all_y)) * 1.05
        ax.plot([lo, hi], [lo, hi], "--", color=COLORS["gray"],
                linewidth=1.0, label="$y = x$", zorder=1)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    ax.set_xlabel(r"$\rho_{\min}$ from weights (exact)")
    ax.set_ylabel(r"$\rho_{\min}$ from $H$ diagonal slope")
    ax.set_aspect("equal")
    ax.legend(fontsize=8, loc="upper left")

    save_figure(fig, str(PAPER_FIG_DIR / "fig10b_rho_parity"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  ✓ fig10b_rho_parity")


# ============================================================
# Figure 15 (fig11): Train & test loss bar chart — Exp G
# ============================================================

def _load_fig11_data():
    """Load test loss data for fig11 from exp_g_1std."""
    data_dir = ROOT / "results" / "exp_g_1std" / "data"
    target_names = ["runge_0.2", "runge_0.5", "runge_1.0"]
    method_names = ["rho_aware", "xavier", "he", "small_0.1", "large_5.0"]

    def _style_color(mname):
        key = "small" if mname == "small_0.1" else ("large" if mname == "large_5.0" else mname)
        return METHOD_STYLE.get(key, {"color": COLORS["gray"]})["color"]

    data = {}
    for tname in target_names:
        means, stds, colors = [], [], []
        for mname in method_names:
            te = []
            for seed in SEEDS:
                f = data_dir / f"{tname}_{mname}_seed{seed}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                if "test_losses" in d:
                    te.append(d["test_losses"][-1])
                else:
                    te.append(d["losses"][-1])
            means.append(np.mean(te) if te else 0)
            stds.append(np.std(te) if te else 0)
            colors.append(_style_color(mname))
        data[tname] = {"means": means, "stds": stds, "colors": colors}
    return data, target_names, method_names


def replot_fig11_init_loss():
    """Test loss bar chart for 5 init methods × 3 Runge targets."""
    method_labels = {
        "rho_aware": r"$\rho$-aware", "xavier": "Xavier", "he": "He",
        "small_0.1": "Small(0.1)", "large_5.0": "Large(5.0)",
    }
    data, target_names, method_names = _load_fig11_data()

    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.5))
    bar_width = 0.6

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        d = data[tname]
        x_pos = np.arange(len(method_names))

        ax.bar(x_pos, d["means"], bar_width,
               yerr=d["stds"], color=d["colors"], alpha=0.85, capsize=3,
               edgecolor="black", linewidth=0.5)

        ax.set_yscale("log")
        ax.set_xticks(x_pos)
        ax.set_xticklabels(
            [method_labels.get(n, n) for n in method_names],
            rotation=30, ha="right", fontsize=8,
        )
        ax.set_ylabel("Final test loss (MSE)")
        add_panel_label(ax, f"({chr(97 + ti)})", loc="upper right")

    save_figure(fig, str(PAPER_FIG_DIR / "fig11_init_loss"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  ✓ fig11_init_loss")


def replot_fig11_init_loss_unified():
    """Same as fig11 but with shared y-axis range across all 3 panels."""
    method_labels = {
        "rho_aware": r"$\rho$-aware", "xavier": "Xavier", "he": "He",
        "small_0.1": "Small(0.1)", "large_5.0": "Large(5.0)",
    }
    data, target_names, method_names = _load_fig11_data()

    all_vals = []
    for tname in target_names:
        d = data[tname]
        for m, s in zip(d["means"], d["stds"]):
            if m > 0:
                all_vals.append(m - s if m - s > 0 else m * 0.3)
                all_vals.append(m + s)
    y_lo = min(all_vals) * 0.3
    y_hi = max(all_vals) * 3.0

    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.5))
    bar_width = 0.6

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        d = data[tname]
        x_pos = np.arange(len(method_names))

        ax.bar(x_pos, d["means"], bar_width,
               yerr=d["stds"], color=d["colors"], alpha=0.85, capsize=3,
               edgecolor="black", linewidth=0.5)

        ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(x_pos)
        ax.set_xticklabels(
            [method_labels.get(n, n) for n in method_names],
            rotation=30, ha="right", fontsize=8,
        )
        ax.set_ylabel("Final test loss (MSE)")
        add_panel_label(ax, f"({chr(97 + ti)})", loc="upper right")

    save_figure(fig, str(PAPER_FIG_DIR / "fig11_init_loss_unified"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  ✓ fig11_init_loss_unified")


# ============================================================
# Figure 16 (fig12): ρ_min^init vs final loss scatter — Exp G
# ============================================================

def replot_fig12_theta_loss_scatter():
    """Scatter: ρ_min^init vs final train loss for all 75 runs."""
    data_dir = ROOT / "results" / "exp_g_1std" / "data"
    target_names = ["runge_0.2", "runge_0.5", "runge_1.0"]
    method_names = ["rho_aware", "xavier", "he", "small_0.1", "large_5.0"]
    method_labels = {
        "rho_aware": r"$\rho$-aware", "xavier": "Xavier", "he": "He",
        "small_0.1": "Small(0.1)", "large_5.0": "Large(5.0)",
    }

    def _get_style(mname):
        key = mname
        if mname == "small_0.1":
            key = "small"
        elif mname == "large_5.0":
            key = "large"
        return METHOD_STYLE.get(key, {"color": COLORS["gray"], "marker": "o"})

    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8))

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        all_thetas, all_losses = [], []

        for mname in method_names:
            style = _get_style(mname)
            for si, seed in enumerate(SEEDS):
                f = data_dir / f"{tname}_{mname}_seed{seed}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                theta = float(d["theta_init"].flat[0])
                loss_val = float(d["losses"][-1])
                ax.scatter(theta, loss_val, color=style["color"],
                           marker=style.get("marker", "o"),
                           s=40, edgecolors="black", linewidths=0.4,
                           label=method_labels.get(mname, mname) if si == 0 else None,
                           zorder=3)
                all_thetas.append(theta)
                all_losses.append(loss_val)

        ax.set_yscale("log")
        ax.set_xlabel(r"$\rho_{\min}^{\,\mathrm{init}}$")
        if ti == 0:
            ax.set_ylabel("Final train loss")

        target_label = {"runge_0.2": "Runge-0.2",
                        "runge_0.5": "Runge-0.5",
                        "runge_1.0": "Runge-1.0"}[tname]
        add_panel_label(ax, f"({chr(97 + ti)}) {target_label}")

    axes[0].legend(loc="lower right", fontsize=9, framealpha=0.85,
                   edgecolor="0.8", borderpad=0.4)

    save_figure(fig, str(PAPER_FIG_DIR / "fig12_theta_loss_scatter"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  ✓ fig12_theta_loss_scatter")


# ============================================================
# Figure 21 (fig14c): PSNR convergence — Exp 2D INR
# ============================================================

def replot_fig14c_psnr_curves():
    """PSNR convergence for 2D INR: Runge2D-0.3 and Runge2D-0.5."""
    data_dir = ROOT / "results" / "exp_2d_inr" / "data"
    target_names = ["runge2d_0.3", "runge2d_0.5"]
    method_names = ["rho_aware", "xavier", "small_0.1"]
    method_labels = {
        "rho_aware": r"$\rho$-aware", "xavier": "Xavier",
        "small_0.1": "Small(0.1)",
    }

    def _get_style(mname):
        key = "small" if mname == "small_0.1" else mname
        return METHOD_STYLE.get(key, {"color": COLORS["gray"]})

    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    for ti, tname in enumerate(target_names):
        ax = axes[ti]

        for mname in method_names:
            style = _get_style(mname)
            curves, epochs = [], None
            for seed in SEEDS:
                f = data_dir / f"{tname}_{mname}_seed{seed}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                curves.append(d["record_psnrs"])
                if epochs is None:
                    epochs = d["record_epochs"]
            if not curves or epochs is None:
                continue

            min_len = min(len(c) for c in curves)
            stacked = np.array([c[:min_len] for c in curves])
            mean_c = stacked.mean(axis=0)
            std_c = stacked.std(axis=0)

            ax.plot(epochs[:min_len], mean_c, "-", color=style["color"],
                    linewidth=1.5, label=method_labels.get(mname, mname))
            ax.fill_between(epochs[:min_len], mean_c - std_c, mean_c + std_c,
                            color=style["color"], alpha=0.15)

        beta = TARGET_2D_BETA[tname]
        rho = TARGET_2D_RHO[tname]
        ax.set_xlabel("Epoch")
        ax.set_ylabel("PSNR (dB)")
        ax.legend(fontsize=8, loc="lower right")
        add_panel_label(ax, f"({chr(97 + ti)})")

    save_figure(fig, str(PAPER_FIG_DIR / "fig14c_psnr_curves"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  ✓ fig14c_psnr_curves")


# ============================================================
# Main
# ============================================================

if __name__ == "__main__":
    print("Replotting remaining figures to publication style...")
    print(f"Output: {PAPER_FIG_DIR}\n")

    replot_fig07_theta_residual()
    replot_fig10b_rho_parity()
    replot_fig11_init_loss()
    replot_fig11_init_loss_unified()
    replot_fig12_theta_loss_scatter()
    replot_fig14c_psnr_curves()

    print("\nDone. All figures saved as PDF + PNG.")
