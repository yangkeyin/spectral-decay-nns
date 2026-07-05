"""
Replot paper figures: Group 3 — Core Experiment C + Experiment D.

Generates:
  fig07_theta_residual    (1×2) frequency-resolved residual by init_std
  fig08_theta_convergence (1×1) ρ_min vs 1/e convergence epoch
  fig09_pe_diagonal       (1×1) PE H-matrix diagonal decay
  fig10b_rho_parity       (1×1) ρ parity (weights vs H diagonal)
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
    setup_paper_style, COLORS, save_figure, add_panel_label, place_legend,
    FIG_SINGLE, FIG_DOUBLE, FIG_TRIPLE,
)

PAPER_FIG_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"
SEEDS = [42, 123, 456, 789, 1024]

# Exp C parameters
EXPC_DATA_DIR = ROOT / "results" / "core_exp_c" / "data"
INIT_STDS = [0.1, 0.3, 1.0, 2.0, 3.0]
STD_COLORS = {
    0.1: COLORS["blue"],
    0.3: COLORS["green"],
    1.0: COLORS["yellow"],
    2.0: COLORS["pink"],
    3.0: COLORS["orange"],
}

# Exp D parameters
EXPD_DATA_DIR = ROOT / "results" / "exp_d" / "data"
PE_M_VALUES = [0, 1, 2, 4, 8]
PE_COLORS = {
    0: COLORS["blue"],
    1: COLORS["cyan"],
    2: COLORS["green"],
    4: COLORS["yellow"],
    8: COLORS["orange"],
}
PE_MARKERS = {0: "o", 1: "v", 2: "s", 4: "D", 8: "^"}


# ------------------------------------------------------------------
# Helpers
# ------------------------------------------------------------------

def load_expc_data(init_std, seed):
    """Load Exp C data for given init_std and seed."""
    fname = EXPC_DATA_DIR / f"runge_0.2_std{init_std}_seed{seed}.npz"
    if not fname.exists():
        return None
    return np.load(fname)


def load_expd_data(arch_key, seed):
    """Load Exp D data for given architecture and seed."""
    fname = EXPD_DATA_DIR / f"runge_0.2_{arch_key}_seed{seed}.npz"
    if not fname.exists():
        return None
    return np.load(fname)


def adaptive_fit(values, min_points=20):
    """Fit log-linear slope on semilogy data, truncating noise floor."""
    abs_vals = np.abs(values)
    threshold = abs_vals[0] * 1e-13 if abs_vals[0] > 0 else 1e-15
    valid = abs_vals > threshold
    n_valid = max(min_points, valid.sum())
    n_valid = min(n_valid, len(abs_vals))

    k = np.arange(n_valid).reshape(-1, 1)
    log_vals = np.log(np.maximum(abs_vals[:n_valid], 1e-30))
    reg = LinearRegression().fit(k, log_vals)
    return reg.coef_[0], reg.intercept_


# ------------------------------------------------------------------
# Figure 1: fig07_theta_residual
# ------------------------------------------------------------------

def plot_fig07_theta_residual():
    """Exp C frequency-resolved residual decay for different init_stds."""
    print("Plotting fig07_theta_residual...")
    setup_paper_style()

    display_ks = [4, 14]
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    for panel_idx, k_freq in enumerate(display_ks):
        ax = axes[panel_idx]

        for std_val in INIT_STDS:
            curves = []
            rho_inits = []
            epochs = None

            for seed in SEEDS:
                data = load_expc_data(std_val, seed)
                if data is None:
                    print(f"  WARNING: missing runge_0.2_std{std_val}_seed{seed}.npz")
                    continue

                residuals = data["residuals"]
                record_epochs = data["record_epochs"]
                theta_init = float(data["theta_init"].flat[0])

                if epochs is None:
                    epochs = record_epochs

                r_k = np.abs(residuals[:, k_freq])
                r_k0 = r_k[0] if r_k[0] > 0 else 1e-30
                ln_ratio = np.log(np.maximum(r_k, 1e-30) / r_k0)
                curves.append(ln_ratio)
                rho_inits.append(theta_init)

            if not curves:
                continue

            curves = np.array(curves)
            mean_curve = np.mean(curves, axis=0)
            std_curve = np.std(curves, axis=0)
            rho_init = np.mean(rho_inits)

            color = STD_COLORS[std_val]
            label = f"std={std_val} ($\\rho_{{\\min}}$={rho_init:.2f})"
            ax.plot(epochs, mean_curve, color=color, lw=1.5, label=label)
            ax.fill_between(epochs, mean_curve - std_curve, mean_curve + std_curve,
                            color=color, alpha=0.15)

        ax.axhline(0, color=COLORS["gray"], ls=":", lw=0.8)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
        ax.legend(loc="lower left", fontsize=7)

    add_panel_label(axes[0], r"(a) $k=4$")
    add_panel_label(axes[1], r"(b) $k=14$")

    save_figure(fig, str(PAPER_FIG_DIR / "fig07_theta_residual"), formats=("pdf", "png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 2: fig08_theta_convergence
# ------------------------------------------------------------------

def plot_fig08_theta_convergence():
    """Exp C: ρ_min vs 1/e convergence epoch scatter."""
    print("Plotting fig08_theta_convergence...")
    setup_paper_style()

    fig, ax = plt.subplots(figsize=(4.9, 3.5))

    freq_list = [2, 4, 6, 8]
    freq_colors = {
        2: COLORS["blue"], 4: COLORS["orange"],
        6: COLORS["green"], 8: COLORS["pink"],
    }
    freq_markers = {2: "o", 4: "s", 6: "^", 8: "D"}
    max_epoch = 15000

    for k_freq in freq_list:
        x_vals, y_vals = [], []
        x_nc, y_nc = [], []

        for std_val in INIT_STDS:
            for seed in SEEDS:
                data = load_expc_data(std_val, seed)
                if data is None:
                    continue

                residuals = data["residuals"]
                record_epochs = data["record_epochs"]
                theta_init = float(data["theta_init"].flat[0])

                r_k = np.abs(residuals[:, k_freq])
                r_k0 = r_k[0] if r_k[0] > 0 else 1e-30
                ln_ratio = np.log(np.maximum(r_k, 1e-30) / r_k0)

                converged_mask = ln_ratio < -1.0
                if converged_mask.any():
                    conv_epoch = record_epochs[np.argmax(converged_mask)]
                    x_vals.append(theta_init)
                    y_vals.append(conv_epoch)
                else:
                    x_nc.append(theta_init)
                    y_nc.append(max_epoch)

        color = freq_colors[k_freq]
        marker = freq_markers[k_freq]
        if x_vals:
            ax.scatter(x_vals, y_vals, marker=marker, s=40, alpha=0.8,
                       color=color, edgecolors="black", linewidths=0.3,
                       label=f"$k={k_freq}$", zorder=5)
        if x_nc:
            ax.scatter(x_nc, y_nc, marker=marker, s=40, alpha=0.4,
                       facecolors="none", edgecolors=color, linewidths=0.8,
                       zorder=4)

    ax.set_xlabel(r"$\rho_{\min}$")
    ax.set_ylabel(r"$1/e$-convergence epoch")
    ax.set_ylim(0, max_epoch * 1.05)
    ax.legend(loc="upper left", fontsize=9)

    save_figure(fig, str(PAPER_FIG_DIR / "fig08_theta_convergence"), formats=("pdf", "png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 3: fig09_pe_diagonal
# ------------------------------------------------------------------

def plot_fig09_pe_diagonal():
    """Exp D: PE H-matrix diagonal decay for different architectures."""
    print("Plotting fig09_pe_diagonal...")
    setup_paper_style()

    fig, ax = plt.subplots(figsize=(5.25, 3.5))

    architectures = [(f"pe_m{m}", m, f"PE $m={m}$", PE_COLORS[m]) for m in PE_M_VALUES]
    architectures.append(("siren", "siren", "SIREN", COLORS["pink"]))

    for arch_key, m_val, label, color in architectures:
        diag_all = []
        for seed in SEEDS:
            data = load_expd_data(arch_key, seed)
            if data is None:
                print(f"  WARNING: missing runge_0.2_{arch_key}_seed{seed}.npz")
                continue

            # Find diagonal key: prefer ep15000, fallback to ep10000
            diag_key = None
            for ep in [15000, 10000, 5000, 2000]:
                candidate = f"ep{ep}_diag"
                if candidate in data.files:
                    diag_key = candidate
                    break

            if diag_key is None:
                print(f"  WARNING: no diagonal key found in {arch_key}_seed{seed}")
                print(f"    Available keys: {data.files}")
                continue

            diag = np.abs(data[diag_key])
            diag_all.append(diag)

        if not diag_all:
            continue

        diag_all = np.array(diag_all)
        mean_diag = np.mean(diag_all, axis=0)

        # Truncate noise floor
        threshold = mean_diag[0] * 1e-13
        valid_n = np.sum(mean_diag > threshold)
        valid_n = max(20, valid_n)
        valid_n = min(valid_n, len(mean_diag))

        k = np.arange(valid_n)
        ax.semilogy(k, mean_diag[:valid_n], "-", color=color, lw=1.5, label=label)

    ax.set_xlabel(r"Frequency index $k$")
    ax.set_ylabel(r"$|H_{kk}|$")
    place_legend(ax, top=True, ncol=3)

    save_figure(fig, str(PAPER_FIG_DIR / "fig09_pe_diagonal"), formats=("pdf", "png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Figure 4: fig10b_rho_parity
# ------------------------------------------------------------------

def plot_fig10b_rho_parity():
    """Exp D: ρ parity — weights-computed vs H-diagonal-slope."""
    print("Plotting fig10b_rho_parity...")
    setup_paper_style()

    fig, ax = plt.subplots(figsize=FIG_SINGLE)

    all_rho_exact = []
    all_rho_measured = []

    for m_val in PE_M_VALUES:
        arch_key = f"pe_m{m_val}"
        color = PE_COLORS[m_val]
        marker = PE_MARKERS[m_val]
        first = True

        for seed in SEEDS:
            data = load_expd_data(arch_key, seed)
            if data is None:
                continue

            # Find rho keys: prefer ep15000
            rho_exact_key = None
            rho_measured_key = None
            for ep in [15000, 10000, 5000]:
                exact_candidate = f"ep{ep}_rho_exact"
                measured_candidate = f"ep{ep}_rho_measured"
                if exact_candidate in data.files and measured_candidate in data.files:
                    rho_exact_key = exact_candidate
                    rho_measured_key = measured_candidate
                    break

            if rho_exact_key is None:
                print(f"  WARNING: no rho keys in {arch_key}_seed{seed}")
                print(f"    Available keys: {data.files}")
                continue

            rho_exact = float(data[rho_exact_key])
            rho_measured = float(data[rho_measured_key])

            all_rho_exact.append(rho_exact)
            all_rho_measured.append(rho_measured)

            label = f"$m={m_val}$" if first else None
            ax.scatter(rho_exact, rho_measured, c=color, marker=marker,
                       s=60, alpha=0.85, edgecolors="black", label=label, linewidths=0.4)
            first = False

    # y=x reference line
    if all_rho_exact:
        lo = min(min(all_rho_exact), min(all_rho_measured)) * 0.9
        hi = max(max(all_rho_exact), max(all_rho_measured)) * 1.1
        ax.plot([lo, hi], [lo, hi], "--", color=COLORS["gray"], lw=1.0, zorder=0)
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

    ax.set_aspect("equal")
    ax.set_xlabel(r"$\rho_{\min}$ from weights (exact)")
    ax.set_ylabel(r"$\rho_{\min}$ from $H$ diagonal slope")
    place_legend(ax, loc="upper left")

    save_figure(fig, str(PAPER_FIG_DIR / "fig10b_rho_parity"), formats=("pdf", "png"))
    plt.close(fig)


# ------------------------------------------------------------------
# Main
# ------------------------------------------------------------------

def main():
    PAPER_FIG_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {PAPER_FIG_DIR}")
    print("=" * 60)

    plot_fig07_theta_residual()
    plot_fig08_theta_convergence()
    plot_fig09_pe_diagonal()
    plot_fig10b_rho_parity()

    print("=" * 60)
    print("All Group 3 figures generated successfully.")


if __name__ == "__main__":
    main()
