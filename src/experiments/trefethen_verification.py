"""
Trefethen verification: neural network Chebyshev coefficients decay as ρ^{-k}.

Extracts final-epoch Chebyshev coefficients from Core Exp A data and compares
against the theoretical prediction |c_k| ~ C·ρ_ideal^{-k}.

Since the Runge function is even, only even-indexed Chebyshev coefficients are
non-zero; the fit uses even indices only for a clean decay slope.
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from utils.config import TARGET_FUNCTIONS, SEEDS
from utils.plotting import setup_plot_style, COLORS, save_figure

DATA_DIR = os.path.join(os.path.dirname(__file__), "../../results/core_exp_a/data")
FIG_DIR = os.path.join(os.path.dirname(__file__), "../../results/core_exp_a/figures")
K_MAX = 50


def load_final_coeffs(target_name, seeds):
    """Load final-epoch Chebyshev coefficients for all seeds."""
    all_coeffs = []
    for seed in seeds:
        path = os.path.join(DATA_DIR, f"{target_name}_seed{seed}.npz")
        data = np.load(path, allow_pickle=True)
        checkpoints = data["checkpoints"]
        last_ep = int(checkpoints[-1])
        coeffs = data[f"ep{last_ep}_coeffs"][:K_MAX]
        all_coeffs.append(coeffs)
    return np.array(all_coeffs)


def fit_even_slope(log_coeffs_mean, noise_floor=-12.0):
    """Fit log10|c_k| vs k on even indices above the noise floor.

    Returns (slope_per_k, intercept) so that
        log10|c_k| ≈ intercept + slope_per_k * k
    and ρ_measured = 10^(-slope_per_k).
    """
    even_k = np.arange(2, K_MAX, 2)
    even_vals = log_coeffs_mean[even_k]
    mask = even_vals > noise_floor
    if mask.sum() < 3:
        return np.nan, np.nan
    k_fit = even_k[mask].reshape(-1, 1)
    y_fit = even_vals[mask]
    reg = LinearRegression().fit(k_fit, y_fit)
    return reg.coef_[0], reg.intercept_


def main():
    setup_plot_style()
    os.makedirs(FIG_DIR, exist_ok=True)

    targets = ["runge_0.2", "runge_0.5", "runge_1.0"]
    betas = [0.2, 0.5, 1.0]

    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    k = np.arange(K_MAX)
    even_k = np.arange(0, K_MAX, 2)

    for idx, (tname, beta) in enumerate(zip(targets, betas)):
        ax = axes[idx]
        rho_ideal = TARGET_FUNCTIONS[tname]["rho_ideal"]

        all_coeffs = load_final_coeffs(tname, SEEDS)
        log_all = np.log10(np.clip(all_coeffs, 1e-30, None))

        for s in range(len(SEEDS)):
            vals = log_all[s, even_k]
            ax.plot(even_k, vals, color=COLORS[0], alpha=0.15, linewidth=0.7)

        mean_log = np.mean(log_all, axis=0)
        ax.plot(even_k, mean_log[even_k], "o-", color=COLORS[0], linewidth=1.8,
                markersize=3, label="NN output (mean)")

        C_theory = np.mean(all_coeffs[:, 0])
        theory_log = np.log10(C_theory) - even_k * np.log10(rho_ideal)
        ax.plot(even_k, theory_log, "--", color=COLORS[1], linewidth=1.8,
                label=f"Theory $\\rho_{{ideal}}={rho_ideal:.3f}$")

        slope, intercept = fit_even_slope(mean_log)
        rho_meas = 10 ** (-slope) if np.isfinite(slope) else np.nan
        fit_line = intercept + slope * k
        ax.plot(k, fit_line, ":", color=COLORS[2], linewidth=1.5,
                label=f"OLS fit $\\rho_{{meas}}={rho_meas:.3f}$")

        ax.set_xlim(-1, K_MAX)
        ymin = max(mean_log[even_k].min() - 1, -15)
        ax.set_ylim(ymin, mean_log[0] + 1)
        ax.set_xlabel("Frequency index $k$")
        if idx == 0:
            ax.set_ylabel("$\\log_{10}|c_k|$")
        ax.set_title(f"$\\beta={beta}$,  $\\rho_{{ideal}}={rho_ideal:.3f}$")
        ax.legend(fontsize=8, loc="lower left")

        print(f"{tname}: ρ_ideal={rho_ideal:.4f}, ρ_measured={rho_meas:.4f}, "
              f"ratio={rho_meas / rho_ideal:.3f}")

    fig.suptitle("Trefethen's theorem applies to neural networks",
                 fontsize=13, y=1.02)
    fig.tight_layout()

    base_path = os.path.join(FIG_DIR, "fig0_trefethen_verification")
    save_figure(fig, base_path)
    plt.close(fig)
    print("Done.")


if __name__ == "__main__":
    main()
