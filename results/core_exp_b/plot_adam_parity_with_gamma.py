"""
Adam piecewise rate parity (log-log, 1×3 panel) with predicted γ correction line.

Replicates fig06c_adam_piecewise_parity and overlays the theoretical
correction slope γ = (1 - ln ρ_t / ln ρ_net) / 2, where ρ_net is
estimated from the H matrix eigenvalues at each segment's reference epoch.

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python results/core_exp_b/plot_adam_parity_with_gamma.py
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
    FIG_TRIPLE,
)

DATA_DIR = ROOT / "results" / "core_exp_b" / "data"
OUT_DIR = ROOT / "results" / "core_exp_b" / "figures"

SEEDS = [42, 123, 456, 789, 1024]
LR = 1e-4          # Adam uses lr=1e-4
BETA = 0.2          # Runge-0.2 only
RHO_T = BETA + np.sqrt(BETA**2 + 1)

SELECTED_KS = [2, 4, 6, 8]
K_COLORS = {
    2: COLORS["blue"],
    4: COLORS["orange"],
    6: COLORS["green"],
    8: COLORS["pink"],
}
K_MARKERS = {2: "o", 4: "s", 6: "^", 8: "D"}

SEGMENTS = [
    ("Early (ep 0\u2013500)",    0,    500,  "H_ep500_eigs"),
    ("Mid (ep 4500\u20135000)",  4500, 5000, "H_ep5000_eigs"),
    ("Late (ep 7500\u20138000)", 7500, 8000, "H_ep8000_eigs"),
]


def estimate_rho_net(eigs, ks_for_fit=(2, 4, 6)):
    """Estimate ρ_net from eigenvalue ratios: λ_k/λ_{k+2} = ρ_net^4."""
    ratios = []
    for k in ks_for_fit:
        if k + 2 < len(eigs) and eigs[k + 2] > 0:
            ratios.append(eigs[k] / eigs[k + 2])
    if not ratios:
        return 5.0
    return float(np.mean(ratios)) ** 0.25


def load_adam_data():
    runs = {}
    for seed in SEEDS:
        path = DATA_DIR / f"runge_0.2_adam_seed{seed}.npz"
        d = np.load(path, allow_pickle=True)
        runs[seed] = dict(d)
    return runs


def compute_segment_parity(runs, ep_start, ep_end, h_key):
    all_theory, all_measured, all_ks = [], [], []
    rho_nets = []

    for seed in SEEDS:
        d = runs[seed]
        eigs = d[h_key]
        residuals = d["residuals"]
        record_epochs = d["record_epochs"]

        rho_nets.append(estimate_rho_net(eigs))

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

    rho_net = float(np.mean(rho_nets)) if rho_nets else 5.0
    return (np.array(all_theory), np.array(all_measured),
            np.array(all_ks), rho_net)


def main():
    print("=" * 60)
    print("  Adam Piecewise Parity (log-log) with γ correction line")
    print("=" * 60)

    runs = load_adam_data()
    setup_paper_style()

    # Collect data and global limits
    all_abs = []
    seg_data = []
    for label, ep_s, ep_e, h_key in SEGMENTS:
        theory, measured, ks, rho_net = compute_segment_parity(
            runs, ep_s, ep_e, h_key)
        seg_data.append((label, theory, measured, ks, rho_net))
        if len(theory) > 0:
            all_abs.extend(theory.tolist())
            all_abs.extend(measured.tolist())

    if not all_abs:
        print("  ERROR: no valid data")
        return

    lo = float(np.min(all_abs)) * 0.3
    hi = float(np.max(all_abs)) * 3.0

    fig, axes = plt.subplots(1, 3, figsize=FIG_TRIPLE)

    for ti, (label, theory, measured, ks, rho_net) in enumerate(seg_data):
        ax = axes[ti]

        if len(theory) < 2:
            print(f"  WARNING: too few points for {label}")
            add_panel_label(ax, f"({chr(97 + ti)}) {label}")
            continue

        # Scatter points
        for i in range(len(theory)):
            k = int(ks[i])
            ax.scatter(theory[i], measured[i],
                       c=K_COLORS.get(k, COLORS["gray"]),
                       marker=K_MARKERS.get(k, "o"), s=60,
                       edgecolors="k", linewidths=0.3, zorder=3)

        # y = x line
        diag = [lo, hi]
        ax.plot(diag, diag, "k--", linewidth=1, alpha=0.5, label="$y = x$")

        # --- Predicted γ correction line ---
        gamma_pred = 0.5 * (1 - np.log(RHO_T) / np.log(rho_net))

        log_t = np.log10(theory)
        log_m = np.log10(measured)
        b_fit = np.mean(log_m - gamma_pred * log_t)

        x_line = np.array([lo, hi])
        y_line = 10 ** (gamma_pred * np.log10(x_line) + b_fit)
        ax.plot(x_line, y_line, "-", color=COLORS["orange"], linewidth=1.8,
                label=rf"$\gamma = {gamma_pred:.2f}$")

        # R² and slope (measured from data)
        x_m_l, y_m_l = log_t.mean(), log_m.mean()
        ss_xy = np.sum((log_t - x_m_l) * (log_m - y_m_l))
        ss_xx = np.sum((log_t - x_m_l) ** 2)
        slope_fit = ss_xy / ss_xx if ss_xx > 0 else 0
        y_pred = slope_fit * (log_t - x_m_l) + y_m_l
        ss_res = np.sum((log_m - y_pred) ** 2)
        ss_tot = np.sum((log_m - y_m_l) ** 2)
        r2 = 1 - ss_res / ss_tot if ss_tot > 0 else 0

        ax.text(0.05, 0.95,
                f"$R^2 = {r2:.3f}$\nslope $= {slope_fit:.2f}$\n"
                rf"$\gamma_{{pred}} = {gamma_pred:.2f}$"
                f"\n$\\rho_{{net}} = {rho_net:.2f}$",
                transform=ax.transAxes, va="top", ha="left", fontsize=7,
                bbox=dict(facecolor="white", alpha=0.85, edgecolor="0.7",
                          boxstyle="round,pad=0.3"))

        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlabel(r"$\alpha \lambda_k(H)$ (theory)")
        if ti == 0:
            ax.set_ylabel("Measured decay rate")
        ax.set_xlim(lo, hi)
        ax.set_ylim(lo, hi)

        if ti == 0:
            for k in SELECTED_KS:
                ax.scatter([], [], c=K_COLORS[k], marker=K_MARKERS[k],
                           s=60, edgecolors="k", linewidths=0.3,
                           label=f"$k = {k}$")
            ax.legend(loc="lower right", fontsize=7)

        add_panel_label(ax, f"({chr(97 + ti)}) {label}")

    save_figure(fig, str(OUT_DIR / "adam_parity_with_gamma"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("  Saved adam_parity_with_gamma")
    print("Done.")


if __name__ == "__main__":
    main()
