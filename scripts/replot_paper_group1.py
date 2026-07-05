"""
Replot paper figures: Group 1 — Core Experiment A.

Generates:
  fig02_H_diagonal_heatmap   (1×2) diagonal decay + H heatmap
  fig02b_eig_decay           (1×3) eigenvalue decay for 3 targets
  fig03_parity               (1×2) diagonal & eigenvalue slope parity
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.linear_model import LinearRegression

from utils.plotting import (
    setup_paper_style, COLORS, save_figure, add_panel_label,
    THEORY_STYLE, MEASURED_STYLE, place_legend,
    FIG_SINGLE, FIG_DOUBLE, FIG_TRIPLE, FIG_WIDE, FIG_TALL,
)

PAPER_FIG_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"
DATA_DIR = ROOT / "results" / "core_exp_a" / "data"
SEEDS = [42, 123, 456, 789, 1024]
TARGET_NAMES = ["runge_0.2", "runge_0.5", "runge_1.0"]
TARGET_RHO = {"runge_0.2": 1.220, "runge_0.5": 1.618, "runge_1.0": 2.414}

TARGET_COLOR = {
    "runge_0.2": COLORS["blue"],
    "runge_0.5": COLORS["green"],
    "runge_1.0": COLORS["orange"],
}
TARGET_MARKER = {"runge_0.2": "o", "runge_0.5": "s", "runge_1.0": "D"}
TARGET_LABEL = {"runge_0.2": "Runge-0.2", "runge_0.5": "Runge-0.5", "runge_1.0": "Runge-1.0"}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def fit_slope(values, k_start=1, k_end=None):
    """Fit ln(values) vs k via linear regression (matches core_exp_a_h_matrix)."""
    K = len(values)
    if k_end is None:
        k_end = K
    safe = np.clip(values, 1e-300, None)
    lv = np.log(safe)
    ks = np.arange(K, dtype=float)
    mask = (ks >= k_start) & (ks < k_end) & np.isfinite(lv)
    if mask.sum() < 3:
        return 0.0, 0.0, 0.0
    X = ks[mask].reshape(-1, 1)
    y = lv[mask]
    reg = LinearRegression().fit(X, y)
    return reg.coef_[0], reg.intercept_, reg.score(X, y)


def adaptive_fit(values, starts=(1, 2, 3, 4, 5), min_end=20, max_end=45):
    """Scan (start, end) windows and pick the one with highest R²
    (matches core_exp_a_h_matrix.adaptive_fit exactly)."""
    K = len(values)
    max_end = min(max_end, K)
    best = (0.0, 0.0, -1.0, 1, max_end)
    for s in starts:
        for e in range(min_end, max_end + 1):
            if e - s < 10:
                continue
            sl, ic, r2 = fit_slope(values, s, e)
            if r2 > best[2]:
                best = (sl, ic, r2, s, e)
    return best


def load_final_epoch(target_name, seed):
    """Load final-epoch data for one (target, seed) pair.

    Returns dict with keys: eigs, diag, H, theta, checkpoints.
    Returns None if the file is missing or unreadable.
    """
    path = DATA_DIR / f"{target_name}_seed{seed}.npz"
    if not path.exists():
        print(f"  [WARN] missing: {path.name}")
        return None
    try:
        data = np.load(path, allow_pickle=True)
        checkpoints = data["checkpoints"].tolist()
        last_ep = int(checkpoints[-1])
        return {
            "eigs": data[f"ep{last_ep}_eigs"],
            "diag": data[f"ep{last_ep}_diag"],
            "H": data[f"ep{last_ep}_H"],
            "theta": float(data[f"ep{last_ep}_theta"]),
            "checkpoints": checkpoints,
        }
    except Exception as e:
        print(f"  [WARN] failed to load {path.name}: {e}")
        return None


def noise_floor_cutoff(values, rel_threshold=1e-13, min_points=10):
    """Return the index where values drop below the noise floor."""
    abs_v = np.abs(values)
    if len(abs_v) == 0:
        return 0
    peak = abs_v[0] if abs_v[0] > 0 else abs_v.max()
    threshold = peak * rel_threshold
    above = np.where(abs_v > threshold)[0]
    if len(above) == 0:
        return min(min_points, len(abs_v))
    return max(above[-1] + 1, min_points)


# ------------------------------------------------------------------
# Figure 1: fig02_H_diagonal_heatmap  (1×2)
# ------------------------------------------------------------------

def replot_fig02():
    """H diagonal decay + full H heatmap for Runge-0.5."""
    print("\n--- Fig 02: H diagonal heatmap (Runge-0.5) ---")
    target = "runge_0.5"

    all_diag, all_H, thetas = [], [], []
    for seed in SEEDS:
        rec = load_final_epoch(target, seed)
        if rec is None:
            continue
        all_diag.append(np.abs(rec["diag"]))
        all_H.append(rec["H"])
        thetas.append(rec["theta"])

    if not all_diag:
        print("  [ERROR] no data for Runge-0.5, skipping fig02")
        return

    K = min(d.shape[0] for d in all_diag)
    diag_stack = np.array([d[:K] for d in all_diag])
    diag_mean = diag_stack.mean(axis=0)
    diag_std = diag_stack.std(axis=0)
    theta_mean = float(np.mean(thetas))

    H_stack = np.array([h[:K, :K] for h in all_H])
    H_mean = np.mean(np.abs(H_stack), axis=0)

    cutoff = noise_floor_cutoff(diag_mean)
    k_arr = np.arange(cutoff)
    C = diag_mean[0]
    theory = C * theta_mean ** (-2 * k_arr)

    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    # --- (a) diagonal decay ---
    ax = axes[0]
    ax.semilogy(k_arr, diag_mean[:cutoff], **MEASURED_STYLE)
    ax.fill_between(
        k_arr,
        np.maximum(diag_mean[:cutoff] - diag_std[:cutoff], 1e-30),
        diag_mean[:cutoff] + diag_std[:cutoff],
        color=COLORS["blue"], alpha=0.15,
    )
    theory_label = (
        r"$C\,\rho_{\min}^{-2k}$" + f", " + r"$\rho_{{\min}}$" + f"={theta_mean:.2f}"
    )
    ax.semilogy(k_arr, theory, **{**THEORY_STYLE, "label": theory_label})
    ax.set_xlabel(r"Frequency index $k$")
    ax.set_ylabel(r"$|H_{kk}|$")
    place_legend(ax, loc="upper right")

    # --- (b) H heatmap ---
    ax = axes[1]
    log_H = np.log10(np.maximum(H_mean, 1e-30))
    im = ax.imshow(log_H, cmap="viridis", origin="upper", aspect="equal")
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.03)
    cbar.set_label(r"$\log_{10}|H_{kk'}|$", fontsize=10)
    cbar.ax.tick_params(labelsize=9)
    ax.set_xlabel(r"$k'$")
    ax.set_ylabel(r"$k$")

    add_panel_label(axes[0], "(a) Diagonal decay")
    add_panel_label(axes[1], "(b) H-matrix heatmap")

    out = str(PAPER_FIG_DIR / "fig02_H_diagonal_heatmap")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 2: fig02b_eig_decay  (merged 1×3)
# ------------------------------------------------------------------

def replot_fig02b_merged():
    """Eigenvalue decay for all 3 targets, merged 1×3."""
    print("\n--- Fig 02b: Eigenvalue decay (merged 1×3) ---")
    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=FIG_TRIPLE)

    for idx, target in enumerate(TARGET_NAMES):
        ax = axes[idx]
        all_eigs, thetas = [], []

        for seed in SEEDS:
            rec = load_final_epoch(target, seed)
            if rec is None:
                continue
            all_eigs.append(rec["eigs"])
            thetas.append(rec["theta"])

        if not all_eigs:
            ax.text(0.5, 0.5, "No data", transform=ax.transAxes, ha="center")
            add_panel_label(ax, f"({chr(97+idx)}) {TARGET_LABEL[target]}")
            continue

        K = min(e.shape[0] for e in all_eigs)
        eig_stack = np.array([e[:K] for e in all_eigs])
        eig_mean = eig_stack.mean(axis=0)
        theta_mean = float(np.mean(thetas))

        cutoff = noise_floor_cutoff(eig_mean, rel_threshold=1e-15)
        k_arr = np.arange(cutoff)

        for i, e in enumerate(all_eigs):
            ax.semilogy(k_arr, e[:cutoff], color=COLORS["cyan"], alpha=0.2, lw=0.5)

        ax.semilogy(k_arr, eig_mean[:cutoff], **MEASURED_STYLE)

        C = eig_mean[0]
        theory = C * theta_mean ** (-2 * k_arr)
        theory_label = r"$C\,\rho_{\min}^{-2k}$"
        ax.semilogy(k_arr, theory, **{**THEORY_STYLE, "label": theory_label})

        ax.set_xlabel(r"Eigenvalue index $k$")
        if idx == 0:
            ax.set_ylabel(r"$\lambda_k(H)$")

        if idx == 0:
            place_legend(ax, loc="upper right")

        add_panel_label(ax, f"({chr(97+idx)}) {TARGET_LABEL[target]}")

    out = str(PAPER_FIG_DIR / "fig02b_eig_decay")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 3: fig03_parity  (merged 1×2)
# ------------------------------------------------------------------

def replot_fig03_merged():
    """Diagonal + eigenvalue slope parity, merged 1×2."""
    print("\n--- Fig 03: Parity plot (merged 1×2) ---")

    diag_theory_slopes, diag_meas_slopes = [], []
    eig_theory_slopes, eig_meas_slopes = [], []
    point_colors, point_markers, point_labels = [], [], []
    seen_targets = set()

    for target in TARGET_NAMES:
        for seed in SEEDS:
            rec = load_final_epoch(target, seed)
            if rec is None:
                continue

            theta = rec["theta"]
            theory_slope = -2.0 * np.log(theta)

            diag_slope, _, _, _, _ = adaptive_fit(np.abs(rec["diag"]))
            eig_slope, _, _, _, _ = adaptive_fit(rec["eigs"])

            diag_theory_slopes.append(theory_slope)
            diag_meas_slopes.append(diag_slope)
            eig_theory_slopes.append(theory_slope)
            eig_meas_slopes.append(eig_slope)

            point_colors.append(TARGET_COLOR[target])
            point_markers.append(TARGET_MARKER[target])
            label = TARGET_LABEL[target] if target not in seen_targets else None
            point_labels.append(label)
            seen_targets.add(target)

    if not diag_theory_slopes:
        print("  [ERROR] no data for parity, skipping fig03")
        return

    diag_theory = np.array(diag_theory_slopes)
    diag_meas = np.array(diag_meas_slopes)
    eig_theory = np.array(eig_theory_slopes)
    eig_meas = np.array(eig_meas_slopes)

    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    for panel_idx, (theory_arr, meas_arr, ylabel_text) in enumerate([
        (diag_theory, diag_meas, "Measured diagonal slope"),
        (eig_theory, eig_meas, "Measured eigenvalue slope"),
    ]):
        ax = axes[panel_idx]

        panel_vals = np.concatenate([theory_arr, meas_arr])
        lo, hi = panel_vals.min(), panel_vals.max()
        pad = (hi - lo) * 0.1
        lim = (lo - pad, hi + pad)

        ax.plot(lim, lim, "--", color=COLORS["gray"], lw=1.0, zorder=1)

        for i in range(len(theory_arr)):
            ax.scatter(
                theory_arr[i], meas_arr[i],
                c=point_colors[i], marker=point_markers[i],
                s=60, edgecolors="black", linewidths=0.4,
                label=point_labels[i] if panel_idx == 0 else None,
                zorder=10,
            )

        ax.set_xlabel(r"Theory slope $-2\ln\rho_{\min}$")
        ax.set_ylabel(ylabel_text)
        ax.set_xlim(lim)
        ax.set_ylim(lim)
        ax.set_aspect("equal", adjustable="box")

        if panel_idx == 0:
            place_legend(ax, loc="upper left")

    add_panel_label(axes[0], "(a) Diagonal slope parity")
    add_panel_label(axes[1], "(b) Eigenvalue slope parity")

    out = str(PAPER_FIG_DIR / "fig03_parity")
    save_figure(fig, out, formats=("pdf", "png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

if __name__ == "__main__":
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    print("=" * 60)
    print("Replotting paper figures: Group 1 (Core Exp A)")
    print("=" * 60)
    replot_fig02()
    replot_fig02b_merged()
    replot_fig03_merged()
    print("\nDone. All figures saved to:", PAPER_FIG_DIR)
