"""
Replot paper figures — Group 2: Core Experiment B (error dynamics).

Generates:
  - fig04_sgd_residual      (1×2, SGD residual decay curves)
  - fig05_sgd_parity        (1×2, SGD rate parity scatter)
  - fig06c_sgd_hdrift_r02   (single, SGD H-drift for Runge-0.2)
  - fig06c_sgd_hdrift_r05   (single, SGD H-drift for Runge-0.5)
  - fig06_runge_0.2_adam_H_drift  (single, Adam H-drift for Runge-0.2)
  - fig06_runge_0.5_adam_H_drift  (single, Adam H-drift for Runge-0.5)
  - fig06d_adam_hdrift_r02  (single, Adam H-drift detail for Runge-0.2)
  - fig06c_adam_piecewise_parity  (1×3, Adam piecewise rate parity)
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import linregress

from utils.plotting import (
    setup_paper_style, COLORS, save_figure, add_panel_label, place_legend,
    FIG_SINGLE, FIG_DOUBLE, FIG_TRIPLE,
)

PAPER_FIG_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"
DATA_DIR = ROOT / "results" / "core_exp_b" / "data"
SEEDS = [42, 123, 456, 789, 1024]

FREQS = [2, 4, 6, 8]
FREQ_COLORS = {
    2: COLORS["blue"],
    4: COLORS["orange"],
    6: COLORS["green"],
    8: COLORS["pink"],
}
FREQ_MARKERS = {2: "o", 4: "s", 6: "^", 8: "D"}

EPOCH_CUTOFF = 8000


def load_data(target, optimizer):
    """Load all seed runs for a given target and optimizer."""
    runs = []
    for seed in SEEDS:
        path = DATA_DIR / f"{target}_{optimizer}_seed{seed}.npz"
        if not path.exists():
            print(f"  [WARN] Missing: {path.name}")
            continue
        runs.append(np.load(path, allow_pickle=True))
    return runs


def compute_log_ratio(residuals_col):
    """Compute ln|r_k(t)/r_k(0)| with zero protection."""
    r0 = residuals_col[0]
    if np.abs(r0) < 1e-15:
        r0 = 1.0
    ratio = residuals_col / r0
    return np.log(np.maximum(np.abs(ratio), 1e-30))


# ======================================================================
# Figure 1: fig04_sgd_residual — SGD residual curves (1×2)
# ======================================================================

def plot_fig04_sgd_residual():
    """SGD residual decay curves for Runge-0.2 and Runge-0.5."""
    print("\n[fig04_sgd_residual] Generating...")
    setup_paper_style()

    targets = [("runge_0.2", r"Runge-0.2"), ("runge_0.5", r"Runge-0.5")]
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    for panel_idx, (target, label) in enumerate(targets):
        ax = axes[panel_idx]
        runs = load_data(target, "sgd")
        if not runs:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            continue

        epochs = runs[0]["record_epochs"]
        mask = epochs <= EPOCH_CUTOFF

        for k in FREQS:
            seed_curves = []
            for run in runs:
                col = run["residuals"][:, k]
                seed_curves.append(compute_log_ratio(col))
            seed_curves = np.array(seed_curves)
            mean_curve = np.mean(seed_curves, axis=0)

            for sc in seed_curves:
                ax.plot(epochs[mask], sc[mask], "-",
                        color=FREQ_COLORS[k], alpha=0.15, lw=0.5)
            ax.plot(epochs[mask], mean_curve[mask], "-",
                    color=FREQ_COLORS[k], lw=1.8, label=f"$k={k}$")

        ax.set_xlabel("Epoch")
        if panel_idx == 0:
            ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
        ax.set_xlim(0, EPOCH_CUTOFF)

        all_means = []
        for k in FREQS:
            seed_curves = []
            for run in runs:
                seed_curves.append(compute_log_ratio(run["residuals"][:, k]))
            all_means.append(np.mean(seed_curves, axis=0)[mask])
        stacked = np.concatenate(all_means)
        ymin, ymax = stacked.min(), stacked.max()
        margin = (ymax - ymin) * 0.06
        ax.set_ylim(ymin - margin, ymax + margin)

        ax.legend(loc="lower left", fontsize=9)
        panel_char = chr(ord("a") + panel_idx)
        add_panel_label(ax, f"({panel_char}) {label}")

    out = str(PAPER_FIG_DIR / "fig04_sgd_residual")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)


# ======================================================================
# Figure 2: fig05_sgd_parity — SGD rate parity (1×2)
# ======================================================================

def plot_fig05_sgd_parity():
    """SGD rate parity: measured vs theory decay rates (linear scale)."""
    print("\n[fig05_sgd_parity] Generating...")
    setup_paper_style()

    targets = [("runge_0.2", r"Runge-0.2"), ("runge_0.5", r"Runge-0.5")]
    lr = 1e-3
    fit_range = (100, 3000)

    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    panel_data = []
    for target, label in targets:
        runs = load_data(target, "sgd")
        points = {k: ([], []) for k in FREQS}
        if not runs:
            panel_data.append(points)
            continue

        for run in runs:
            epochs = run["record_epochs"]
            residuals = run["residuals"]
            eigs = run["H_ep0_eigs"]
            ep_mask = (epochs >= fit_range[0]) & (epochs <= fit_range[1])
            if ep_mask.sum() < 5:
                continue

            for k in FREQS:
                r_k = np.abs(residuals[:, k])
                valid = r_k > 1e-30
                combined = ep_mask & valid
                if combined.sum() < 5:
                    continue

                x = epochs[combined].astype(float)
                y = np.log(r_k[combined])
                res = linregress(x, y)
                measured_slope = res.slope
                r2 = res.rvalue ** 2

                theory_rate = -lr * eigs[k]

                if r2 < 0.3 or measured_slope >= 0 or theory_rate >= 0:
                    continue

                points[k][0].append(theory_rate)
                points[k][1].append(measured_slope)

        panel_data.append(points)

    for panel_idx, (target, label) in enumerate(targets):
        ax = axes[panel_idx]
        points = panel_data[panel_idx]

        all_t, all_m = [], []
        for k in FREQS:
            t_vals, m_vals = points[k]
            if t_vals:
                ax.scatter(t_vals, m_vals, marker=FREQ_MARKERS[k],
                           color=FREQ_COLORS[k], s=60, alpha=0.85,
                           edgecolors="black", linewidths=0.4,
                           label=f"$k={k}$", zorder=5)
                all_t.extend(t_vals)
                all_m.extend(m_vals)

        if all_t:
            corner = min(min(all_t), min(all_m)) * 1.15
            pad = abs(corner) * 0.05
            ax.plot([corner, pad], [corner, pad], "--", color=COLORS["gray"],
                    lw=1.0, label="$y=x$", zorder=2)
            ax.set_xlim(corner, pad)
            ax.set_ylim(corner, pad)
            ax.set_aspect("equal")

            res = linregress(all_t, all_m)
            r2_all = res.rvalue ** 2
            slope_all = res.slope
            ax.text(0.05, 0.92,
                    f"$R^2 = {r2_all:.3f}$\nslope = {slope_all:.2f}",
                    transform=ax.transAxes, fontsize=8, va="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

        ax.set_xlabel(r"$-\alpha \lambda_k(H_0)$ (theory)")
        if panel_idx == 0:
            ax.set_ylabel("Measured decay rate")

        place_legend(ax, loc="lower right")
        add_panel_label(ax, f"({chr(ord('a') + panel_idx)}) {label}")

    out = str(PAPER_FIG_DIR / "fig05_sgd_parity")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)


# ======================================================================
# Figure 3: fig06c_sgd_hdrift — SGD H-drift (2 separate single panels)
# ======================================================================

def plot_hdrift_single(target, optimizer, color, out_name):
    """Plot H-drift for a single target/optimizer as standalone figure."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=(3.3, 2.5))

    runs = load_data(target, optimizer)
    if not runs:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        save_figure(fig, str(PAPER_FIG_DIR / out_name), formats=("pdf", "png"))
        plt.close(fig)
        return

    all_drifts = []
    for run in runs:
        drift_epochs = run["H_drift_epochs"]
        drift_vals = run["H_drift_values"]
        ax.plot(drift_epochs, drift_vals, "-", color=COLORS["gray"],
                alpha=0.3, lw=0.8)
        all_drifts.append(drift_vals)

    all_drifts = np.array(all_drifts)
    mean_drift = np.mean(all_drifts, axis=0)
    ax.plot(drift_epochs, mean_drift, "-", color=color, lw=1.5, label="Mean")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\|H_t - H_0\|_F / \|H_0\|_F$")

    save_figure(fig, str(PAPER_FIG_DIR / out_name), formats=("pdf", "png"))
    plt.close(fig)


def plot_fig06c_sgd_hdrift():
    """SGD H-drift for both targets."""
    print("\n[fig06c_sgd_hdrift] Generating...")
    plot_hdrift_single("runge_0.2", "sgd", COLORS["blue"], "fig06c_sgd_hdrift_r02")
    plot_hdrift_single("runge_0.5", "sgd", COLORS["blue"], "fig06c_sgd_hdrift_r05")


# ======================================================================
# Figure 4: fig06_adam_H_drift — Adam H-drift (2 separate single panels)
# ======================================================================

def plot_fig06_adam_hdrift():
    """Adam H-drift for both targets."""
    print("\n[fig06_adam_H_drift] Generating...")
    plot_hdrift_single("runge_0.2", "adam", COLORS["orange"],
                       "fig06_runge_0.2_adam_H_drift")
    plot_hdrift_single("runge_0.5", "adam", COLORS["orange"],
                       "fig06_runge_0.5_adam_H_drift")


# ======================================================================
# Figure 5: fig06d_adam_hdrift_r02 — Adam H-drift detail (FIG_SINGLE)
# ======================================================================

def plot_fig06d_adam_hdrift_r02():
    """Adam H-drift detail for Runge-0.2 at FIG_SINGLE size."""
    print("\n[fig06d_adam_hdrift_r02] Generating...")
    setup_paper_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)

    runs = load_data("runge_0.2", "adam")
    if not runs:
        ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
        save_figure(fig, str(PAPER_FIG_DIR / "fig06d_adam_hdrift_r02"),
                    formats=("pdf", "png"))
        plt.close(fig)
        return

    all_drifts = []
    for run in runs:
        drift_epochs = run["H_drift_epochs"]
        drift_vals = run["H_drift_values"]
        ax.plot(drift_epochs, drift_vals, "-", color=COLORS["gray"],
                alpha=0.3, lw=0.8)
        all_drifts.append(drift_vals)

    all_drifts = np.array(all_drifts)
    mean_drift = np.mean(all_drifts, axis=0)
    ax.plot(drift_epochs, mean_drift, "-", color=COLORS["orange"], lw=1.5,
            label="Mean")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\|H_t - H_0\|_F / \|H_0\|_F$")

    save_figure(fig, str(PAPER_FIG_DIR / "fig06d_adam_hdrift_r02"),
                formats=("pdf", "png"))
    plt.close(fig)


# ======================================================================
# Figure 6: fig06c_adam_piecewise_parity — Adam piecewise rate parity (1×3)
# ======================================================================

def plot_fig06c_adam_piecewise_parity():
    """Adam piecewise rate parity across 3 training segments (log-log)."""
    print("\n[fig06c_adam_piecewise_parity] Generating...")
    setup_paper_style()

    target = "runge_0.2"
    lr = 1e-4
    segments = [
        ("Early (ep 0\u2013500)", (0, 500), "H_ep500_eigs"),
        ("Mid (ep 4500\u20135000)", (4500, 5000), "H_ep5000_eigs"),
        ("Late (ep 7500\u20138000)", (7500, 8000), "H_ep8000_eigs"),
    ]

    fig, axes = plt.subplots(1, 3, figsize=FIG_TRIPLE)
    runs = load_data(target, "adam")

    global_lo, global_hi = 1e30, 0

    panel_points = []
    for seg_idx, (seg_label, (ep_lo, ep_hi), eig_key) in enumerate(segments):
        seg_points = {k: ([], []) for k in FREQS}

        if runs:
            for run in runs:
                epochs = run["record_epochs"]
                residuals = run["residuals"]
                if eig_key not in run:
                    continue
                eigs = run[eig_key]
                ep_mask = (epochs >= ep_lo) & (epochs <= ep_hi)
                if ep_mask.sum() < 5:
                    continue

                for k in FREQS:
                    if k >= len(eigs):
                        continue
                    r_k = np.abs(residuals[:, k])
                    valid = r_k > 1e-30
                    combined = ep_mask & valid
                    if combined.sum() < 5:
                        continue

                    x = epochs[combined].astype(float)
                    y = np.log(r_k[combined])
                    res = linregress(x, y)
                    measured_slope = res.slope
                    r2 = res.rvalue ** 2

                    theory_rate = lr * eigs[k]

                    if r2 < 0.3 or measured_slope >= 0 or theory_rate <= 0:
                        continue

                    t_abs = theory_rate
                    m_abs = np.abs(measured_slope)
                    seg_points[k][0].append(t_abs)
                    seg_points[k][1].append(m_abs)
                    global_lo = min(global_lo, t_abs, m_abs)
                    global_hi = max(global_hi, t_abs, m_abs)

        panel_points.append(seg_points)

    if global_lo < 1e30:
        lo = global_lo * 0.3
        hi = global_hi * 3.0
    else:
        lo, hi = 1e-7, 1e-2

    for seg_idx, (seg_label, _, _) in enumerate(segments):
        ax = axes[seg_idx]
        seg_points = panel_points[seg_idx]

        all_t, all_m = [], []
        for k in FREQS:
            t_vals, m_vals = seg_points[k]
            if t_vals:
                ax.scatter(t_vals, m_vals, marker=FREQ_MARKERS[k],
                           color=FREQ_COLORS[k], s=60, alpha=0.85,
                           edgecolors="black", linewidths=0.4,
                           label=f"$k={k}$", zorder=5)
                all_t.extend(t_vals)
                all_m.extend(m_vals)

        ax.plot([lo, hi], [lo, hi], "--", color=COLORS["gray"],
                lw=1.0, label="$y=x$", zorder=2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)
        ax.set_aspect("equal")

        ax.set_xlabel(r"$\alpha \lambda_k(H)$ (theory)")
        if seg_idx == 0:
            ax.set_ylabel("Measured decay rate")

        if all_t and all_m:
            log_t = np.log10(all_t)
            log_m = np.log10(all_m)
            res = linregress(log_t, log_m)
            r2_seg = res.rvalue ** 2
            slope_seg = res.slope
            ax.text(0.05, 0.92,
                    f"$R^2 = {r2_seg:.3f}$\nslope = {slope_seg:.2f}",
                    transform=ax.transAxes, fontsize=8, va="top",
                    bbox=dict(boxstyle="round,pad=0.3", fc="white", alpha=0.8))

        if seg_idx == 0:
            ax.legend(loc="lower right", fontsize=9)

        add_panel_label(ax, f"({chr(ord('a') + seg_idx)}) {seg_label}")

    out = str(PAPER_FIG_DIR / "fig06c_adam_piecewise_parity")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)


# ======================================================================
# Main
# ======================================================================

def main():
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Replot Paper Group 2: Core Experiment B (Error Dynamics)")
    print("=" * 60)

    plot_fig04_sgd_residual()
    plot_fig05_sgd_parity()
    plot_fig06c_sgd_hdrift()
    plot_fig06_adam_hdrift()
    plot_fig06d_adam_hdrift_r02()
    plot_fig06c_adam_piecewise_parity()

    print("\n" + "=" * 60)
    print("All Group 2 figures generated.")
    print(f"Output directory: {PAPER_FIG_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
