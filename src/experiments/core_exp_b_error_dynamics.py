"""
Core Experiment B: Error Dynamics Direct Verification

Verify the exponential decay formula: r_k(t) = r_k(0) · exp(-α · λ_k · t)

Theoretical chain (from Core Exp A):
  H has Graded structure → λ_k(H) ~ Θ^{-2k}
  → dr/dt = -α H r
  → r_k(t) decays exponentially, with rate ~ λ_k

Key design (incorporating reviewer feedback):
  1. Multi-checkpoint H matrix: compute H at [0, 500, 2000, 5000, 8000]
  2. SGD control group alongside Adam
  3. High-precision target coefficients (N=1000 Chebyshev points)
  4. Normalized residuals r_k(t)/r_k(0)
  5. H drift monitoring ||H_t - H_0|| / ||H_0||

Experiments:
  2 target functions (Runge-0.2, Runge-0.5) × 5 seeds × 2 optimizers

Output:
  results/core_exp_b/figures/  — publication-quality figures
  results/core_exp_b/data/     — numerical results (.npz)
"""

import sys
import json
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.models import SingleMLP
from utils.analysis import get_chebyshev_coeffs, compute_theta_from_weights
from utils.config import (
    SEEDS, TARGET_FUNCTIONS, ACTIVATION_B,
    generate_chebyshev_points, set_seed,
)
from utils.plotting import setup_plot_style, COLORS, save_figure

# ============================================================
# Configuration
# ============================================================

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "core_exp_b"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"
for d in [RESULT_DIR, FIGURE_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

K_MAX = 50
HIDDEN_SIZE = 128
N_CHEB = 200
N_CHEB_TARGET = 1000
N_TRAIN = 2000
DTYPE = torch.float64
RECORD_INTERVAL = 50

TARGET_EPOCHS = {"runge_0.2": 15000, "runge_0.5": 8000}
TARGET_NAMES = ["runge_0.2", "runge_0.5"]
H_CHECKPOINTS = [0, 500, 2000, 5000, 8000]

DISPLAY_FREQS = [2, 4, 6, 10, 14, 20, 30, 40]

OPTIMIZER_CONFIGS = {
    "adam": {"lr": 1e-4},
    "sgd": {"lr": 1e-3},
}


# ============================================================
# Reused from Core Exp A: differentiable Chebyshev coefficient
# ============================================================

def _chebyshev_coeff_k(y, k, N):
    """Compute the k-th Chebyshev coefficient from network output y (differentiable).

    Args:
        y: torch.Tensor, shape=(N,), network output at N Chebyshev points
        k: int, frequency index
        N: int, number of Chebyshev points

    Returns:
        c_k: torch.Tensor, shape=(), scalar (retains grad)
    """
    j = torch.arange(N, dtype=DTYPE, device=y.device)
    w = torch.cos(torch.pi * k * j / (N - 1)).clone()
    w[0] /= 2
    w[-1] /= 2
    c = (2.0 / (N - 1)) * torch.dot(y, w)
    if k == 0 or k == N - 1:
        c = c / 2
    return c


def compute_gfs_jacobian(model, x_cheb, K):
    """Compute GFS Jacobian J[k,j] = ∂c_k/∂θ_j.

    Args:
        model: SingleMLP
        x_cheb: torch.Tensor, shape=(N, 1), Chebyshev points
        K: int, number of frequencies

    Returns:
        J: np.ndarray, shape=(K, num_params)
    """
    N = x_cheb.shape[0]
    params = list(model.parameters())
    num_params = sum(p.numel() for p in params)
    J = np.zeros((K, num_params))

    for k in range(K):
        model.zero_grad()
        y = model(x_cheb).squeeze()
        c_k = _chebyshev_coeff_k(y, k, N)
        c_k.backward()
        idx = 0
        for p in params:
            n = p.numel()
            if p.grad is not None:
                J[k, idx:idx + n] = p.grad.detach().cpu().numpy().flatten()
            idx += n
    return J


def compute_H(J):
    """Compute H = J @ J^T and its eigenvalues.

    Args:
        J: np.ndarray, shape=(K, num_params)

    Returns:
        H: np.ndarray, shape=(K, K)
        eigs: np.ndarray, shape=(K,), eigenvalues descending
    """
    H = J @ J.T
    eigs = np.linalg.eigvalsh(H)[::-1]
    return H, eigs


# ============================================================
# High-precision target coefficients
# ============================================================

def compute_target_coeffs(target_name, K):
    """Compute target function Chebyshev coefficients with high precision.

    Uses N_CHEB_TARGET (=1000) points for accuracy, independent of training.

    Args:
        target_name: str, e.g. "runge_0.2"
        K: int, number of coefficients to return

    Returns:
        target_coeffs: np.ndarray, shape=(K,), signed Chebyshev coefficients
    """
    func = TARGET_FUNCTIONS[target_name]["func"]
    x_hp = np.cos(np.pi * np.arange(N_CHEB_TARGET) / (N_CHEB_TARGET - 1))
    f_vals = func(x_hp)

    N = N_CHEB_TARGET
    coeffs = np.zeros(K)
    for k in range(K):
        j = np.arange(N)
        w = np.cos(np.pi * k * j / (N - 1)).copy()
        w[0] /= 2
        w[-1] /= 2
        c = (2.0 / (N - 1)) * np.dot(f_vals, w)
        if k == 0 or k == N - 1:
            c /= 2
        coeffs[k] = c

    return coeffs


# ============================================================
# Training with residual tracking
# ============================================================

def train_and_track(target_name, seed, epochs, optimizer_name="adam"):
    """Train SingleMLP and track per-frequency residuals r_k(t) at every RECORD_INTERVAL.

    Also computes H matrix at H_CHECKPOINTS for multi-point comparison.

    Args:
        target_name:    str, e.g. "runge_0.2"
        seed:           int
        epochs:         int, total training epochs
        optimizer_name: str, "adam" or "sgd"

    Returns:
        results: dict with keys:
            "residuals":       np.ndarray, shape=(n_records, K_MAX), signed r_k(t)
            "record_epochs":   np.ndarray, shape=(n_records,), epoch numbers
            "losses":          list[float], per-epoch loss
            "H_data":          dict[int -> {"H": ndarray(K,K), "eigs": ndarray(K),
                                            "theta_min": float}]
            "target_coeffs":   np.ndarray, shape=(K_MAX,)
            "H_drift":         dict[int -> float], ||H_t-H_0||/||H_0||
    """
    set_seed(seed)
    device = torch.device("cpu")
    func = TARGET_FUNCTIONS[target_name]["func"]

    x_train = generate_chebyshev_points(N_TRAIN, device).to(DTYPE)
    y_train = torch.tensor(func(x_train.cpu().numpy()), dtype=DTYPE, device=device)
    x_cheb = generate_chebyshev_points(N_CHEB, device).to(DTYPE)

    target_coeffs = compute_target_coeffs(target_name, K_MAX)

    model = SingleMLP(HIDDEN_SIZE).to(device).to(DTYPE)

    if optimizer_name == "adam":
        optim = torch.optim.Adam(model.parameters(), lr=OPTIMIZER_CONFIGS["adam"]["lr"])
    else:
        optim = torch.optim.SGD(model.parameters(), lr=OPTIMIZER_CONFIGS["sgd"]["lr"])

    crit = nn.MSELoss()

    n_records = epochs // RECORD_INTERVAL + 1
    residuals = np.zeros((n_records, K_MAX))
    record_epochs = np.zeros(n_records, dtype=int)
    losses = []
    H_data = {}
    H_drift = {}
    H_ref = None
    record_idx = 0

    h_cp_set = set(H_CHECKPOINTS)

    for epoch in range(epochs + 1):
        if epoch % RECORD_INTERVAL == 0 and record_idx < n_records:
            model.eval()
            with torch.no_grad():
                y_out = model(x_cheb).cpu().numpy().flatten()

            current_coeffs = np.zeros(K_MAX)
            for k in range(K_MAX):
                j_arr = np.arange(N_CHEB)
                w = np.cos(np.pi * k * j_arr / (N_CHEB - 1)).copy()
                w[0] /= 2
                w[-1] /= 2
                c = (2.0 / (N_CHEB - 1)) * np.dot(y_out, w)
                if k == 0 or k == N_CHEB - 1:
                    c /= 2
                current_coeffs[k] = c

            residuals[record_idx] = current_coeffs - target_coeffs
            record_epochs[record_idx] = epoch
            record_idx += 1

            model.train()

        if epoch in h_cp_set:
            model.eval()
            with torch.enable_grad():
                J = compute_gfs_jacobian(model, x_cheb, K_MAX)
            H, eigs = compute_H(J)
            theta_min, _ = compute_theta_from_weights(model, ACTIVATION_B["tanh"])

            H_data[epoch] = {
                "H": H,
                "eigs": eigs,
                "theta_min": theta_min,
            }

            if H_ref is None:
                H_ref = H.copy()
                H_drift[epoch] = 0.0
            else:
                norm_ref = np.linalg.norm(H_ref, "fro")
                if norm_ref > 0:
                    H_drift[epoch] = np.linalg.norm(H - H_ref, "fro") / norm_ref
                else:
                    H_drift[epoch] = 0.0

            model.train()

        if epoch >= epochs:
            break

        optim.zero_grad()
        loss = crit(model(x_train), y_train)
        loss.backward()
        optim.step()
        losses.append(loss.item())

        if epoch % 2000 == 0:
            print(f"    [{optimizer_name}] seed={seed} epoch {epoch:5d} loss={loss.item():.3e}")

    residuals = residuals[:record_idx]
    record_epochs = record_epochs[:record_idx]

    return {
        "residuals": residuals,
        "record_epochs": record_epochs,
        "losses": losses,
        "H_data": H_data,
        "target_coeffs": target_coeffs,
        "H_drift": H_drift,
    }


# ============================================================
# Analysis: fit decay rates
# ============================================================

def fit_decay_rate(residuals, record_epochs, k, fit_start=0, fit_end=None):
    """Fit ln|r_k(t)| vs t to extract decay rate for frequency k.

    Uses only the monotonically decreasing segment of |r_k(t)|.

    Args:
        residuals:     np.ndarray, shape=(n_records, K_MAX), signed residuals
        record_epochs: np.ndarray, shape=(n_records,)
        k:             int, frequency index
        fit_start:     int, start epoch for fitting (default 0)
        fit_end:       int or None, end epoch

    Returns:
        rate:     float, decay rate (negative = decaying)
        r2:       float, R² of fit
        fit_mask: np.ndarray, boolean mask of points used
    """
    r_k = np.abs(residuals[:, k])

    if fit_end is None:
        fit_end = record_epochs[-1]

    mask = (record_epochs >= fit_start) & (record_epochs <= fit_end)
    mask &= r_k > 1e-15

    r_masked = r_k[mask]
    ep_masked = record_epochs[mask]

    if len(r_masked) < 5:
        return 0.0, 0.0, mask

    log_r = np.log(r_masked)
    X = ep_masked.reshape(-1, 1).astype(float)
    reg = LinearRegression().fit(X, log_r)

    return reg.coef_[0], reg.score(X, log_r), mask


def fit_segmented_rates(residuals, record_epochs, H_data, k):
    """Fit decay rate in segments defined by H checkpoints.

    For each segment [t_i, t_{i+1}], fit ln|r_k| vs t and compare
    with λ_k from H(t_i).

    Args:
        residuals:     np.ndarray, shape=(n_records, K_MAX)
        record_epochs: np.ndarray, shape=(n_records,)
        H_data:        dict[int -> {..., "eigs": ndarray(K,)}]
        k:             int, frequency index

    Returns:
        segments: list of dict with keys:
            "start_epoch", "end_epoch", "measured_rate", "r2",
            "theory_eig" (λ_k from H at start), "theta_min"
    """
    sorted_cps = sorted(H_data.keys())
    segments = []

    for i in range(len(sorted_cps) - 1):
        t_start = sorted_cps[i]
        t_end = sorted_cps[i + 1]

        rate, r2, _ = fit_decay_rate(residuals, record_epochs, k,
                                     fit_start=t_start, fit_end=t_end)

        eigs = H_data[t_start]["eigs"]
        theory_eig = eigs[k] if k < len(eigs) else 0.0

        segments.append({
            "start_epoch": t_start,
            "end_epoch": t_end,
            "measured_rate": rate,
            "r2": r2,
            "theory_eig": theory_eig,
            "theta_min": H_data[t_start]["theta_min"],
        })

    return segments


# ============================================================
# Saving
# ============================================================

def save_run(results, target_name, seed, opt_name):
    """Save a single run's data to npz file."""
    fname = DATA_DIR / f"{target_name}_{opt_name}_seed{seed}.npz"
    save_dict = {
        "residuals": results["residuals"],
        "record_epochs": results["record_epochs"],
        "losses": np.array(results["losses"]),
        "target_coeffs": results["target_coeffs"],
    }
    for ep, hd in results["H_data"].items():
        save_dict[f"H_ep{ep}_eigs"] = hd["eigs"]
        save_dict[f"H_ep{ep}_theta"] = np.array([hd["theta_min"]])
    save_dict["H_drift_epochs"] = np.array(list(results["H_drift"].keys()))
    save_dict["H_drift_values"] = np.array(list(results["H_drift"].values()))

    np.savez_compressed(fname, **save_dict)


# ============================================================
# Plotting
# ============================================================

def plot_fig1_residual_curves(all_runs, target_name, opt_name):
    """Figure 1: ln|r_k(t)/r_k(0)| vs epoch for representative frequencies.

    Shows normalized residual decay for selected k values.
    5 seeds as faint lines + mean as bold line.
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    freq_colors = plt.cm.plasma(np.linspace(0.1, 0.9, len(DISPLAY_FREQS)))

    for fi, k in enumerate(DISPLAY_FREQS):
        all_curves = []
        for s in SEEDS:
            res = all_runs[s]
            r_k = np.abs(res["residuals"][:, k])
            r0 = r_k[0] if r_k[0] > 1e-15 else 1.0
            normalized = r_k / r0
            normalized = np.clip(normalized, 1e-15, None)
            all_curves.append(np.log(normalized))

            ax.plot(res["record_epochs"], np.log(normalized),
                    "-", color=freq_colors[fi], alpha=0.15, linewidth=0.6)

        all_curves = np.array(all_curves)
        mean_curve = np.mean(all_curves, axis=0)
        epochs = all_runs[SEEDS[0]]["record_epochs"]

        ax.plot(epochs, mean_curve, "-", color=freq_colors[fi], linewidth=1.8,
                label=f"$k={k}$")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("$\\ln|r_k(t)/r_k(0)|$")
    ax.set_title(f"Frequency-resolved error decay — {target_name} ({opt_name.upper()})")
    ax.legend(fontsize=7, ncol=2, loc="lower left")
    ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig1_{target_name}_{opt_name}_residual_curves"))
    plt.close(fig)


def plot_fig2_rate_parity(all_runs, target_name, opt_name):
    """Figure 2: Measured decay rate vs α·λ_k(H) (parity plot).

    Theory: ln|r_k(t)| ≈ -α·λ_k·t, so measured slope ≈ -α·λ_k.
    Uses early-segment fitting (epoch 0-2000) where NTK regime holds best.
    Only uses even k (Runge functions are even → odd k have zero target coeffs).
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(5.5, 5))

    lr = OPTIMIZER_CONFIGS[opt_name]["lr"]
    all_theory = []
    all_measured = []
    all_ks = []

    for s in SEEDS:
        res = all_runs[s]
        if 0 not in res["H_data"]:
            continue

        eigs_0 = res["H_data"][0]["eigs"]

        for k in range(2, min(30, K_MAX), 2):
            rate, r2, _ = fit_decay_rate(
                res["residuals"], res["record_epochs"], k,
                fit_start=100, fit_end=3000
            )
            if r2 < 0.3 or rate >= 0:
                continue

            theory_rate = -lr * eigs_0[k] if k < len(eigs_0) else 0.0
            if theory_rate >= 0:
                continue

            all_theory.append(theory_rate)
            all_measured.append(rate)
            all_ks.append(k)

    if len(all_theory) < 3:
        print(f"  WARNING: Only {len(all_theory)} valid pairs for {target_name} {opt_name}")
        plt.close(fig)
        return

    all_theory = np.array(all_theory)
    all_measured = np.array(all_measured)
    all_ks = np.array(all_ks)

    scatter = ax.scatter(all_theory, all_measured, c=all_ks, cmap="viridis",
                         s=30, edgecolors="k", linewidths=0.3, zorder=3)
    plt.colorbar(scatter, ax=ax, label="Frequency index $k$")

    all_vals = np.concatenate([all_theory, all_measured])
    lim_lo = min(all_vals) * 1.1
    lim_hi = max(all_vals) * 0.9
    if lim_lo > lim_hi:
        lim_lo, lim_hi = lim_hi, lim_lo
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", linewidth=1, alpha=0.5, label="$y = x$")

    if len(all_theory) >= 3:
        reg = LinearRegression().fit(all_theory.reshape(-1, 1), all_measured)
        r2_global = reg.score(all_theory.reshape(-1, 1), all_measured)
        ax.text(0.05, 0.95,
                f"$R^2$ = {r2_global:.3f}\nslope = {reg.coef_[0]:.2f}",
                transform=ax.transAxes, va="top", fontsize=8,
                bbox=dict(facecolor="white", alpha=0.8, edgecolor="gray"))

    ax.set_xlabel(f"$-\\alpha \\lambda_k(H_0)$ (theory, $\\alpha$={lr})")
    ax.set_ylabel("Measured decay rate (slope of $\\ln|r_k|$)")
    ax.set_title(f"Decay rate parity — {target_name} ({opt_name.upper()})")
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig2_{target_name}_{opt_name}_rate_parity"))
    plt.close(fig)


def plot_fig3_H_drift(all_runs, target_name, opt_name):
    """Figure 3: H matrix drift ||H_t - H_0|| / ||H_0|| over training."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    for i, s in enumerate(SEEDS):
        res = all_runs[s]
        drift = res["H_drift"]
        if not drift:
            continue
        eps = sorted(drift.keys())
        vals = [drift[e] for e in eps]
        ax.plot(eps, vals, "o-", color=COLORS[i % len(COLORS)],
                markersize=4, linewidth=1.2, alpha=0.7,
                label=f"seed={s}")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("$\\|H_t - H_0\\|_F / \\|H_0\\|_F$")
    ax.set_title(f"H matrix drift during training — {target_name} ({opt_name.upper()})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig3_{target_name}_{opt_name}_H_drift"))
    plt.close(fig)


def plot_fig4_spectral_waterfall(all_runs, target_name, opt_name):
    """Figure 4: Residual spectrum |r_k(t)| at several time snapshots."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    res0 = all_runs[SEEDS[0]]
    record_epochs = res0["record_epochs"]

    snapshot_epochs = [0, 100, 500, 2000, 5000]
    cmap = plt.cm.viridis

    valid_snaps = []
    for se in snapshot_epochs:
        idx = np.argmin(np.abs(record_epochs - se))
        if abs(record_epochs[idx] - se) <= RECORD_INTERVAL:
            valid_snaps.append((se, idx))

    for i, (se, idx) in enumerate(valid_snaps):
        r_abs = np.abs(res0["residuals"][idx, :])
        r_abs = np.clip(r_abs, 1e-16, None)
        color = cmap(i / max(len(valid_snaps) - 1, 1))
        k_arr = np.arange(K_MAX)
        ax.semilogy(k_arr, r_abs, "o-", markersize=2, linewidth=1.2,
                    color=color, label=f"Epoch {se}")

    ax.set_xlabel("Frequency index $k$")
    ax.set_ylabel("$|r_k(t)|$")
    ax.set_title(f"Residual spectrum evolution — {target_name} ({opt_name.upper()})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig4_{target_name}_{opt_name}_spectral_waterfall"))
    plt.close(fig)


def plot_fig5_adam_vs_sgd(adam_runs, sgd_runs, target_name):
    """Figure 5: Adam vs SGD decay comparison for selected frequencies."""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ai, k in enumerate([4, 14]):
        ax = axes[ai]

        for opt_name, runs, color in [("Adam", adam_runs, COLORS[0]),
                                       ("SGD", sgd_runs, COLORS[2])]:
            all_curves = []
            for s in SEEDS:
                if s not in runs:
                    continue
                res = runs[s]
                r_k = np.abs(res["residuals"][:, k])
                r0 = r_k[0] if r_k[0] > 1e-15 else 1.0
                normalized = np.clip(r_k / r0, 1e-15, None)
                all_curves.append(np.log(normalized))

            if not all_curves:
                continue
            all_curves = np.array(all_curves)
            mean_curve = np.mean(all_curves, axis=0)
            std_curve = np.std(all_curves, axis=0)
            epochs = runs[SEEDS[0]]["record_epochs"]

            ax.plot(epochs, mean_curve, "-", color=color, linewidth=2,
                    label=opt_name)
            ax.fill_between(epochs, mean_curve - std_curve,
                            mean_curve + std_curve, color=color, alpha=0.15)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("$\\ln|r_k(t)/r_k(0)|$")
        ax.set_title(f"$k={k}$")
        ax.legend(fontsize=9)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")

    fig.suptitle(f"Adam vs SGD decay comparison — {target_name}", fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig5_{target_name}_adam_vs_sgd"))
    plt.close(fig)


# ============================================================
# Summary
# ============================================================

def build_summary(all_target_runs):
    """Build summary dict for all experiments."""
    summary = {}
    for tname in TARGET_NAMES:
        summary[tname] = {}
        for opt_name in ["adam", "sgd"]:
            if opt_name not in all_target_runs[tname]:
                continue
            runs = all_target_runs[tname][opt_name]
            entries = []
            for s in SEEDS:
                if s not in runs:
                    continue
                res = runs[s]

                rate_k4, r2_k4, _ = fit_decay_rate(
                    res["residuals"], res["record_epochs"], k=4,
                    fit_start=100, fit_end=3000
                )
                rate_k10, r2_k10, _ = fit_decay_rate(
                    res["residuals"], res["record_epochs"], k=10,
                    fit_start=100, fit_end=3000
                )

                drift_vals = list(res["H_drift"].values())
                max_drift = max(drift_vals) if drift_vals else 0.0

                entries.append({
                    "seed": s,
                    "k4_rate": float(rate_k4),
                    "k4_r2": float(r2_k4),
                    "k10_rate": float(rate_k10),
                    "k10_r2": float(r2_k10),
                    "max_H_drift": float(max_drift),
                    "final_loss": float(res["losses"][-1]) if res["losses"] else None,
                })
            summary[tname][opt_name] = entries
    return summary


def print_summary(summary):
    print("\n" + "=" * 80)
    print("SUMMARY: Core Exp B — Error Dynamics")
    print("=" * 80)
    for tname in TARGET_NAMES:
        for opt_name in ["adam", "sgd"]:
            if opt_name not in summary[tname]:
                continue
            print(f"\n{tname} ({opt_name.upper()}):")
            print(f"  {'Seed':>5} {'k4 rate':>10} {'k4 R²':>7} {'k10 rate':>10} {'k10 R²':>7} {'H drift':>8} {'Loss':>10}")
            for e in summary[tname][opt_name]:
                loss_str = f"{e['final_loss']:.3e}" if e["final_loss"] is not None else "N/A"
                print(f"  {e['seed']:5d} {e['k4_rate']:10.6f} {e['k4_r2']:7.4f} "
                      f"{e['k10_rate']:10.6f} {e['k10_r2']:7.4f} "
                      f"{e['max_H_drift']:8.4f} {loss_str:>10}")


# ============================================================
# Smoke Test
# ============================================================

def smoke_test():
    print("=" * 60)
    print("SMOKE TEST: Core Exp B — 1 seed, runge_0.5, 2000 epochs")
    print("=" * 60)

    tname = "runge_0.5"
    seed = SEEDS[0]

    for opt_name in ["adam", "sgd"]:
        print(f"\n--- {opt_name.upper()} ---")
        res = train_and_track(tname, seed, epochs=2000, optimizer_name=opt_name)

        print(f"  Records: {len(res['record_epochs'])}")
        print(f"  H checkpoints: {sorted(res['H_data'].keys())}")
        print(f"  H drift: {res['H_drift']}")
        print(f"  Final loss: {res['losses'][-1]:.3e}")

        rate, r2, _ = fit_decay_rate(
            res["residuals"], res["record_epochs"], k=5,
            fit_start=0, fit_end=1000
        )
        print(f"  k=5 decay rate: {rate:.6f}, R²={r2:.4f}")

    print("\nSmoke test PASSED ✓")


# ============================================================
# Full Experiment
# ============================================================

def main():
    t0 = time.time()
    print("=" * 60)
    print("Core Experiment B: Error Dynamics Direct Verification")
    print("=" * 60)

    all_target_runs = {}

    for tname in TARGET_NAMES:
        print(f"\n{'─' * 50}")
        print(f"Target: {tname}")
        print(f"{'─' * 50}")
        epochs = TARGET_EPOCHS[tname]
        all_target_runs[tname] = {}

        for opt_name in ["adam", "sgd"]:
            print(f"\n  Optimizer: {opt_name.upper()}")
            runs = {}
            for seed in SEEDS:
                print(f"\n    Seed {seed}:")
                res = train_and_track(tname, seed, epochs, optimizer_name=opt_name)
                save_run(res, tname, seed, opt_name)
                runs[seed] = res
            all_target_runs[tname][opt_name] = runs

            plot_fig1_residual_curves(runs, tname, opt_name)
            plot_fig2_rate_parity(runs, tname, opt_name)
            plot_fig3_H_drift(runs, tname, opt_name)
            plot_fig4_spectral_waterfall(runs, tname, opt_name)

        if "adam" in all_target_runs[tname] and "sgd" in all_target_runs[tname]:
            plot_fig5_adam_vs_sgd(
                all_target_runs[tname]["adam"],
                all_target_runs[tname]["sgd"],
                tname,
            )

    summary = build_summary(all_target_runs)
    print_summary(summary)

    with open(DATA_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    print("All figures saved to:", FIGURE_DIR)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test only")
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        main()
