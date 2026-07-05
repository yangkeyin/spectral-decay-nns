"""
SGD rate parity (log-log, 1×2 panel) with predicted γ correction line.

Replicates fig05_sgd_parity_loglog and overlays the theoretical
correction slope γ = (1 - ln ρ_t / ln ρ_net) / 2.

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python results/core_exp_b/plot_sgd_parity_with_gamma.py
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils.plotting import (
    setup_paper_style, COLORS, save_figure, add_panel_label,
    FIG_DOUBLE,
)

DATA_DIR = ROOT / "results" / "core_exp_b" / "data"
OUT_DIR = ROOT / "results" / "core_exp_b" / "figures"

SEEDS = [42, 123, 456, 789, 1024]
LR = 1e-3

SELECTED_KS = [2, 4, 6, 8]
K_COLORS = {
    2: COLORS["blue"],
    4: COLORS["orange"],
    6: COLORS["green"],
    8: COLORS["pink"],
}
K_MARKERS = {2: "o", 4: "s", 6: "^", 8: "D"}

TARGETS = [
    ("runge_0.2", "Runge-0.2", 0.2),
    ("runge_0.5", "Runge-0.5", 0.5),
]


def estimate_rho_net(eigs, ks_for_fit=(2, 4, 6)):
    """Estimate ρ_net from eigenvalue ratios: λ_k/λ_{k+2} = ρ_net^4."""
    ratios = []
    for k in ks_for_fit:
        if k + 2 < len(eigs) and eigs[k + 2] > 0:
            ratios.append(eigs[k] / eigs[k + 2])
    if not ratios:
        return 5.0  # fallback
    return float(np.mean(ratios)) ** 0.25


def compute_parity_data(target_name):
    all_theory, all_measured, all_ks = [], [], []
    rho_nets = []

    for seed in SEEDS:
        d = np.load(DATA_DIR / f"{target_name}_sgd_seed{seed}.npz",
                     allow_pickle=True)
        eigs_0 = d["H_ep0_eigs"]
        residuals = d["residuals"]
        record_epochs = d["record_epochs"]

        rho_nets.append(estimate_rho_net(eigs_0))

        for k in SELECTED_KS:
            if k >= residuals.shape[1] or k >= len(eigs_0):
                continue
            r_k = np.abs(residuals[:, k])
            mask = ((record_epochs >= 100) & (record_epochs <= 3000)
                    & (r_k > 1e-15))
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

            theory_rate = -LR * eigs_0[k]
            if slope >= 0 or theory_rate >= 0:
                continue

            all_theory.append(theory_rate)
            all_measured.append(slope)
            all_ks.append(k)

    rho_net = float(np.mean(rho_nets))
    return (np.array(all_theory), np.array(all_measured),
            np.array(all_ks), rho_net)


def main():
    print("=" * 60)
    print("  SGD Parity (log-log) with γ correction line")
    print("=" * 60)

    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    # Collect global axis limits
    all_abs = []
    all_data = []
    for target_name, _, beta in TARGETS:
        theory, measured, ks, rho_net = compute_parity_data(target_name)
        all_data.append((theory, measured, ks, rho_net))
        all_abs.extend(np.abs(theory).tolist())
        all_abs.extend(np.abs(measured).tolist())

    if not all_abs:
        print("  ERROR: no valid data")
        return

    lo = float(np.min(all_abs)) * 0.5
    hi = float(np.max(all_abs)) * 2.0

    for ti, (target_name, target_label, beta) in enumerate(TARGETS):
        ax = axes[ti]
        theory, measured, ks, rho_net = all_data[ti]

        if len(theory) < 3:
            print(f"  WARNING: too few points for {target_name}")
            continue

        abs_theory = np.abs(theory)
        abs_measured = np.abs(measured)

        # Scatter points by k
        for i in range(len(abs_theory)):
            k = int(ks[i])
            ax.scatter(abs_theory[i], abs_measured[i],
                       c=K_COLORS.get(k, COLORS["gray"]),
                       marker=K_MARKERS.get(k, "o"), s=60,
                       edgecolors="k", linewidths=0.3, zorder=3)

        # Dummy entries for legend
        for k in SELECTED_KS:
            ax.scatter([], [], c=K_COLORS[k], marker=K_MARKERS[k],
                       s=60, edgecolors="k", linewidths=0.3,
                       label=f"$k = {k}$")

        # y = x line
        diag = [lo, hi]
        ax.plot(diag, diag, "k--", linewidth=1, alpha=0.5, label="$y = x$")

        # --- Predicted γ correction line ---
        rho_t = beta + np.sqrt(beta**2 + 1)
        gamma_pred = 0.5 * (1 - np.log(rho_t) / np.log(rho_net))

        # Fit intercept using predicted γ:
        # log10(measured) = γ * log10(theory) + b
        log_t = np.log10(abs_theory)
        log_m = np.log10(abs_measured)
        b_fit = np.mean(log_m - gamma_pred * log_t)

        # Draw γ line across full range
        x_line = np.array([lo, hi])
        y_line = 10 ** (gamma_pred * np.log10(x_line) + b_fit)
        ax.plot(x_line, y_line, "-", color=COLORS["orange"], linewidth=1.8,
                label=rf"$\gamma = {gamma_pred:.2f}$ (predicted)")

        # R² and slope in log-log (measured from data)
        x_m_l, y_m_l = log_t.mean(), log_m.mean()
        ss_xy = np.sum((log_t - x_m_l) * (log_m - y_m_l))
        ss_xx = np.sum((log_t - x_m_l) ** 2)
        slope_fit = ss_xy / ss_xx if ss_xx > 0 else 0
        y_pred = slope_fit * (log_t - x_m_l) + y_m_l
        ss_res = np.sum((log_m - y_pred) ** 2)
        ss_tot = np.sum((log_m - y_m_l) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        ax.text(0.05, 0.95,
                f"$R^2 = {r2:.3f}$\n"
                f"slope $= {slope_fit:.2f}$\n"
                rf"$\gamma_{{pred}} = {gamma_pred:.2f}$",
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

        ax.legend(loc="lower right", fontsize=8)
        add_panel_label(ax, f"({chr(97 + ti)}) {target_label}")

    save_figure(fig, str(OUT_DIR / "sgd_parity_with_gamma"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  Saved sgd_parity_with_gamma")
    print("Done.")


if __name__ == "__main__":
    main()
