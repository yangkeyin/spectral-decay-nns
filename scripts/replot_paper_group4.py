#!/usr/bin/env python3
"""Replot paper figures: Experiment G (initialization) + 2D INR.

Generates:
  fig11_init_loss_unified  — Test loss bar chart (3 targets × 5 methods)
  fig11b_spectral_decay    — Chebyshev coefficient comparison
  fig12_theta_loss_scatter — ρ_init vs final loss scatter
  fig14c_psnr_curves       — 2D INR PSNR convergence
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from utils.plotting import (
    setup_paper_style, COLORS, save_figure, add_panel_label, place_legend,
    METHOD_STYLE, FIG_SINGLE, FIG_DOUBLE, FIG_TRIPLE,
)

PAPER_FIG_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"
SEEDS = [42, 123, 456, 789, 1024]
TARGET_NAMES = ["runge_0.2", "runge_0.5", "runge_1.0"]
METHOD_NAMES = ["rho_aware", "xavier", "he", "small_0.1", "large_5.0"]
DATA_DIR = ROOT / "results" / "exp_g_1std" / "data"
INR_DATA_DIR = ROOT / "results" / "exp_2d_inr" / "data"


def _method_key(method_name):
    """Map file-level method name to METHOD_STYLE key."""
    if method_name.startswith("small"):
        return "small"
    if method_name.startswith("large"):
        return "large"
    return method_name


def _load_npz(data_dir, target, method, seed):
    """Load a single experiment NPZ, return None on failure."""
    path = data_dir / f"{target}_{method}_seed{seed}.npz"
    if not path.exists():
        return None
    try:
        return np.load(path, allow_pickle=True)
    except Exception:
        return None


# ── Figure 1: fig11_init_loss_unified ────────────────────────────
def plot_fig11_init_loss_unified():
    """Test loss bar chart across 3 targets × 5 methods."""
    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.5))

    panel_labels = [
        "(a) Runge-0.2", "(b) Runge-0.5", "(c) Runge-1.0",
    ]
    xtick_labels = [
        r"$\rho$-aware", "Xavier", "He", "Small(0.1)", "Large(5.0)",
    ]

    all_means, all_lows, all_highs = [], [], []

    for ti, tname in enumerate(TARGET_NAMES):
        means, stds = [], []
        for mname in METHOD_NAMES:
            vals = []
            for s in SEEDS:
                d = _load_npz(DATA_DIR, tname, mname, s)
                if d is None:
                    continue
                if "test_losses" in d:
                    vals.append(float(d["test_losses"][-1]))
                elif "losses" in d:
                    vals.append(float(d["losses"][-1]))
            if vals:
                means.append(np.mean(vals))
                stds.append(np.std(vals))
            else:
                means.append(np.nan)
                stds.append(0.0)
        means, stds = np.array(means), np.array(stds)
        valid = ~np.isnan(means)
        if valid.any():
            all_lows.append(np.nanmin(means[valid] - stds[valid]))
            all_highs.append(np.nanmax(means[valid] + stds[valid]))
        all_means.append((means, stds))

    y_lo = max(min(all_lows) * 0.3, 1e-20) if all_lows else 1e-8
    y_hi = max(all_highs) * 3.0 if all_highs else 1.0

    for ti, tname in enumerate(TARGET_NAMES):
        ax = axes[ti]
        means, stds = all_means[ti]
        x = np.arange(len(METHOD_NAMES))

        for j, mname in enumerate(METHOD_NAMES):
            sty = METHOD_STYLE[_method_key(mname)]
            ax.bar(
                x[j], means[j], yerr=stds[j], width=0.6,
                color=sty["color"], edgecolor="black", linewidth=0.5,
                alpha=0.85, capsize=3,
            )

        ax.set_yscale("log")
        ax.set_ylim(y_lo, y_hi)
        ax.set_xticks(x)
        ax.set_xticklabels(xtick_labels, rotation=30, ha="right", fontsize=8)
        if ti == 0:
            ax.set_ylabel("Final test loss (MSE)")
        add_panel_label(ax, panel_labels[ti])

    out = str(PAPER_FIG_DIR / "fig11_init_loss_unified")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)
    return True


# ── Figure 2: fig11b_spectral_decay ─────────────────────────────
def plot_fig11b_spectral_decay():
    """Chebyshev coefficient comparison across methods."""
    from utils.config import TARGET_FUNCTIONS
    from utils.analysis import get_chebyshev_coeffs

    setup_paper_style()
    K_MAX = 50
    fig, axes = plt.subplots(1, 3, figsize=FIG_TRIPLE)

    panel_labels = [
        "(a) Runge-0.2", "(b) Runge-0.5", "(c) Runge-1.0",
    ]

    for ti, tname in enumerate(TARGET_NAMES):
        ax = axes[ti]

        func = TARGET_FUNCTIONS[tname]["func"]
        x_hp = np.cos(np.pi * np.arange(1000) / 999)
        target_abs = get_chebyshev_coeffs(func(x_hp))[:K_MAX]
        ax.semilogy(
            np.arange(K_MAX), target_abs, "o--",
            color="gray", alpha=0.4, lw=1.5, markersize=2,
            label=r"Target $|\hat{c}_k|$",
        )

        for mname in METHOD_NAMES:
            sty = METHOD_STYLE[_method_key(mname)]
            all_coeffs = []
            for s in SEEDS:
                d = _load_npz(DATA_DIR, tname, mname, s)
                if d is None or "final_coeffs_abs" not in d:
                    continue
                c = np.array(d["final_coeffs_abs"][:K_MAX], dtype=float)
                if len(c) == K_MAX:
                    all_coeffs.append(c)

            if not all_coeffs:
                continue
            mean_c = np.mean(all_coeffs, axis=0)
            ax.semilogy(
                np.arange(K_MAX), mean_c, "o-",
                color=sty["color"], markersize=2, lw=1,
                label=sty["label"],
            )

        ax.set_ylim(bottom=1e-16)
        ax.set_xlabel(r"Frequency index $k$")
        if ti == 0:
            ax.set_ylabel(r"$|c_k|$")
        add_panel_label(ax, panel_labels[ti])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles, labels,
        loc="upper center", bbox_to_anchor=(0.5, 1.07),
        ncol=6, fontsize=8, framealpha=0.95, borderaxespad=0,
    )

    out = str(PAPER_FIG_DIR / "fig11b_spectral_decay")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)
    return True


# ── Figure 3: fig12_theta_loss_scatter ──────────────────────────
def plot_fig12_theta_loss_scatter():
    """ρ_init vs final train loss scatter."""
    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.8))

    panel_labels = [
        "(a) Runge-0.2", "(b) Runge-0.5", "(c) Runge-1.0",
    ]

    for ti, tname in enumerate(TARGET_NAMES):
        ax = axes[ti]

        for mname in METHOD_NAMES:
            sty = METHOD_STYLE[_method_key(mname)]
            for si, s in enumerate(SEEDS):
                d = _load_npz(DATA_DIR, tname, mname, s)
                if d is None:
                    continue
                theta = float(np.array(d["theta_init"]).flat[0])
                loss = float(d["losses"][-1])
                ax.scatter(
                    theta, loss,
                    color=sty["color"], marker=sty["marker"],
                    s=40, edgecolors="black", linewidths=0.4,
                    label=sty["label"] if si == 0 else None,
                    zorder=5,
                )

        ax.set_yscale("log")
        ax.set_xlabel(r"$\rho_{\min}^{\,\mathrm{init}}$")
        if ti == 0:
            ax.set_ylabel("Final train loss")
            ax.legend(loc="lower right", fontsize=9)
        add_panel_label(ax, panel_labels[ti])

    out = str(PAPER_FIG_DIR / "fig12_theta_loss_scatter")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)
    return True


# ── Figure 4: fig14c_psnr_curves ────────────────────────────────
def plot_fig14c_psnr_curves():
    """2D INR PSNR convergence curves."""
    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    inr_targets = ["runge2d_0.3", "runge2d_0.5"]
    inr_methods = ["rho_aware", "xavier", "small_0.1"]
    inr_colors = [COLORS["orange"], COLORS["blue"], COLORS["cyan"]]
    inr_labels = [r"$\rho$-aware", "Xavier", "Small(0.1)"]
    panel_labels = ["(a) Runge2D-0.3", "(b) Runge2D-0.5"]

    for ti, tname in enumerate(inr_targets):
        ax = axes[ti]

        for mi, mname in enumerate(inr_methods):
            all_psnrs, all_epochs = [], None
            for s in SEEDS:
                d = _load_npz(INR_DATA_DIR, tname, mname, s)
                if d is None:
                    continue
                if "record_psnrs" not in d or "record_epochs" not in d:
                    continue
                psnr = np.array(d["record_psnrs"], dtype=float)
                ep = np.array(d["record_epochs"], dtype=float)
                all_psnrs.append(psnr)
                if all_epochs is None:
                    all_epochs = ep

            if not all_psnrs or all_epochs is None:
                continue
            min_len = min(len(p) for p in all_psnrs)
            psnr_arr = np.array([p[:min_len] for p in all_psnrs])
            epochs = all_epochs[:min_len]
            mean_p = np.mean(psnr_arr, axis=0)
            std_p = np.std(psnr_arr, axis=0)

            ax.plot(epochs, mean_p, color=inr_colors[mi], lw=1.5,
                    label=inr_labels[mi])
            ax.fill_between(epochs, mean_p - std_p, mean_p + std_p,
                            color=inr_colors[mi], alpha=0.15)

        ax.set_xlabel("Epoch")
        if ti == 0:
            ax.set_ylabel("PSNR (dB)")
        ax.legend(loc="lower right", fontsize=9)
        add_panel_label(ax, panel_labels[ti])

    out = str(PAPER_FIG_DIR / "fig14c_psnr_curves")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)
    return True


# ── Main ─────────────────────────────────────────────────────────
def main():
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

    figures = [
        ("fig11_init_loss_unified", plot_fig11_init_loss_unified),
        ("fig11b_spectral_decay", plot_fig11b_spectral_decay),
        ("fig12_theta_loss_scatter", plot_fig12_theta_loss_scatter),
        ("fig14c_psnr_curves", plot_fig14c_psnr_curves),
    ]

    for name, fn in figures:
        print(f"[group4] Plotting {name} ...")
        try:
            fn()
            print(f"  ✓ {name} done")
        except Exception as e:
            print(f"  ✗ {name} failed: {e}")

    print("\n[group4] All figures complete.")


if __name__ == "__main__":
    main()
