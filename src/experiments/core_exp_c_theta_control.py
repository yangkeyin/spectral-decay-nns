"""
Core Experiment C: Θ Controls Frequency Learning Speed

Demonstrate that different initialization variances → different Θ
→ predictable frequency learning speed changes.

Theoretical prediction:
  Small init_std → small |w_l| → large Θ → high-freq learns SLOW
  Large init_std → large |w_l| → small Θ → high-freq learns FASTER

Key design (incorporating reviewer feedback):
  1. init_std range: [0.1, 0.3, 1.0, 2.0, 3.0] (log-uniform spacing)
  2. Gradient norm monitoring (detect saturation)
  3. Two target functions: Runge-0.2 (primary) + Runge-0.5 (validation)
  4. 1/e-time convergence metric with envelope smoothing
  5. 5 seeds per configuration

Experiments:
  2 targets × 5 init_stds × 5 seeds = 50 runs

Output:
  results/core_exp_c/figures/  — publication-quality figures
  results/core_exp_c/data/     — numerical results (.npz)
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

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "core_exp_c"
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
EPOCHS = 15000
LR = 1e-4

INIT_STDS = [0.1, 0.3, 1.0, 2.0, 3.0]
TARGET_NAMES = ["runge_0.2", "runge_0.5"]

DISPLAY_FREQS_PRIMARY = [4, 14]
DISPLAY_FREQS_EXTENDED = [2, 4, 10, 14, 20, 30]


# ============================================================
# Custom initialization
# ============================================================

def create_model_with_init(hidden_size, init_std, seed):
    """Create a SingleMLP with custom first-layer weight initialization.

    Only the first layer weights are modified (they determine Θ).
    Biases and second layer use default PyTorch initialization.

    Args:
        hidden_size: int, number of hidden neurons
        init_std:    float, std of N(0, init_std²) for first layer weights
        seed:        int, random seed

    Returns:
        model: SingleMLP with modified initialization, dtype=float64
    """
    set_seed(seed)
    model = SingleMLP(hidden_size)
    first_layer = list(model.net.children())[0]
    nn.init.normal_(first_layer.weight, mean=0.0, std=init_std)
    return model.to(torch.device("cpu")).to(DTYPE)


# ============================================================
# Target coefficients (reused from Exp B)
# ============================================================

def compute_target_coeffs(target_name, K):
    """Compute target function Chebyshev coefficients with high precision.

    Args:
        target_name: str
        K: int

    Returns:
        np.ndarray, shape=(K,), signed Chebyshev coefficients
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
# Training with residual + gradient tracking
# ============================================================

def train_and_track(target_name, seed, init_std):
    """Train SingleMLP with custom init and track residuals + gradient norms.

    Args:
        target_name: str, e.g. "runge_0.2"
        seed:        int
        init_std:    float

    Returns:
        results: dict with keys:
            "residuals":      np.ndarray, shape=(n_records, K_MAX), signed r_k(t)
            "record_epochs":  np.ndarray, shape=(n_records,)
            "losses":         list[float]
            "grad_norms":     list[float], gradient norm at each record point
            "theta_init":     float, Θ_min at initialization
            "theta_final":    float, Θ_min at end of training
            "theta_all_init": np.ndarray, shape=(H,), all Θ_l at init
            "init_std":       float
    """
    device = torch.device("cpu")
    func = TARGET_FUNCTIONS[target_name]["func"]

    x_train = generate_chebyshev_points(N_TRAIN, device).to(DTYPE)
    y_train = torch.tensor(func(x_train.cpu().numpy()), dtype=DTYPE, device=device)
    x_cheb = generate_chebyshev_points(N_CHEB, device).to(DTYPE)

    target_coeffs = compute_target_coeffs(target_name, K_MAX)

    model = create_model_with_init(HIDDEN_SIZE, init_std, seed)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.MSELoss()

    theta_init, theta_all_init = compute_theta_from_weights(model, ACTIVATION_B["tanh"])

    # Compute initial gradient norm before training loop
    model.train()
    init_loss = crit(model(x_train), y_train)
    init_loss.backward()
    init_grad_norm = sum(p.grad.data.norm(2).item() ** 2
                         for p in model.parameters() if p.grad is not None) ** 0.5
    optim.zero_grad()

    n_records = EPOCHS // RECORD_INTERVAL + 1
    residuals = np.zeros((n_records, K_MAX))
    record_epochs = np.zeros(n_records, dtype=int)
    losses = []
    grad_norms = [init_grad_norm]
    record_idx = 0

    for epoch in range(EPOCHS + 1):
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

            if epoch > 0:
                total_norm = 0.0
                for p in model.parameters():
                    if p.grad is not None:
                        total_norm += p.grad.data.norm(2).item() ** 2
                grad_norms.append(total_norm ** 0.5)

            model.train()

        if epoch >= EPOCHS:
            break

        optim.zero_grad()
        loss = crit(model(x_train), y_train)
        loss.backward()
        optim.step()
        losses.append(loss.item())

        if epoch % 3000 == 0:
            print(f"    [std={init_std}] seed={seed} epoch {epoch:5d} loss={loss.item():.3e}")

    residuals = residuals[:record_idx]
    record_epochs = record_epochs[:record_idx]

    theta_final, _ = compute_theta_from_weights(model, ACTIVATION_B["tanh"])

    return {
        "residuals": residuals,
        "record_epochs": record_epochs,
        "losses": losses,
        "grad_norms": grad_norms,
        "theta_init": theta_init,
        "theta_final": theta_final,
        "theta_all_init": theta_all_init,
        "init_std": init_std,
        "target_coeffs": target_coeffs,
    }


# ============================================================
# Convergence time computation
# ============================================================

def compute_convergence_time(residuals, record_epochs, k, threshold_factor=np.e):
    """Compute 1/e-time: epoch when |r_k| first drops below |r_k(0)| / e.

    Uses envelope smoothing (running max over 5-point window) to handle oscillations.

    Args:
        residuals:        np.ndarray, shape=(n_records, K_MAX)
        record_epochs:    np.ndarray, shape=(n_records,)
        k:                int, frequency index
        threshold_factor: float, convergence factor (default e ≈ 2.718)

    Returns:
        conv_epoch: int, epoch of convergence (-1 if never converges)
    """
    r_k = np.abs(residuals[:, k])
    if r_k[0] < 1e-15:
        return 0

    threshold = r_k[0] / threshold_factor

    window = 5
    smoothed = np.copy(r_k)
    for i in range(len(smoothed)):
        start = max(0, i - window // 2)
        end = min(len(smoothed), i + window // 2 + 1)
        smoothed[i] = np.max(r_k[start:end])

    below = np.where(smoothed < threshold)[0]
    if len(below) == 0:
        return -1

    return int(record_epochs[below[0]])


# ============================================================
# Saving
# ============================================================

def save_run(results, target_name, seed, init_std):
    fname = DATA_DIR / f"{target_name}_std{init_std}_seed{seed}.npz"
    np.savez_compressed(
        fname,
        residuals=results["residuals"],
        record_epochs=results["record_epochs"],
        losses=np.array(results["losses"]),
        grad_norms=np.array(results["grad_norms"]),
        theta_init=np.array([results["theta_init"]]),
        theta_final=np.array([results["theta_final"]]),
        init_std=np.array([results["init_std"]]),
    )


# ============================================================
# Plotting
# ============================================================

def plot_fig1_residual_comparison(all_std_runs, target_name):
    """Figure 1: r_k(t) evolution for different init_stds at k=5 and k=15.

    Two subplots (k=5 mid-freq, k=15 high-freq), each with 5 init_std lines.
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    std_colors = plt.cm.coolwarm(np.linspace(0.1, 0.9, len(INIT_STDS)))

    for ai, k in enumerate(DISPLAY_FREQS_PRIMARY):
        ax = axes[ai]
        for si, init_std in enumerate(INIT_STDS):
            all_curves = []
            for s in SEEDS:
                res = all_std_runs[(init_std, s)]
                r_k = np.abs(res["residuals"][:, k])
                r0 = r_k[0] if r_k[0] > 1e-15 else 1.0
                normalized = np.clip(r_k / r0, 1e-15, None)
                all_curves.append(np.log(normalized))

            all_curves = np.array(all_curves)
            mean_curve = np.mean(all_curves, axis=0)
            std_curve = np.std(all_curves, axis=0)
            epochs = all_std_runs[(init_std, SEEDS[0])]["record_epochs"]

            theta_init = np.mean([
                all_std_runs[(init_std, s)]["theta_init"] for s in SEEDS
            ])

            ax.plot(epochs, mean_curve, "-", color=std_colors[si], linewidth=2,
                    label=f"std={init_std} ($\\Theta$={theta_init:.2f})")
            ax.fill_between(epochs, mean_curve - std_curve,
                            mean_curve + std_curve, color=std_colors[si], alpha=0.12)

        ax.set_xlabel("Epoch")
        ax.set_ylabel("$\\ln|r_k(t)/r_k(0)|$")
        ax.set_title(f"$k={k}$")
        ax.legend(fontsize=7)
        ax.axhline(0, color="gray", linewidth=0.5, linestyle=":")

    fig.suptitle(f"Init variance → convergence speed — {target_name}", fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig1_{target_name}_residual_comparison"))
    plt.close(fig)


def plot_fig2_theta_vs_convergence(all_std_runs, target_name):
    """Figure 2: Θ_init vs convergence epoch (scatter + regression).

    Multi-panel: one panel per frequency k.
    """
    setup_plot_style()
    display_ks = [4, 10, 14, 20]
    fig, axes = plt.subplots(1, len(display_ks), figsize=(4 * len(display_ks), 4))

    for ki, k in enumerate(display_ks):
        ax = axes[ki]
        all_theta = []
        all_conv = []

        for init_std in INIT_STDS:
            for s in SEEDS:
                res = all_std_runs[(init_std, s)]
                theta = res["theta_init"]
                conv = compute_convergence_time(res["residuals"], res["record_epochs"], k)

                if conv > 0:
                    all_theta.append(theta)
                    all_conv.append(conv)
                    ax.scatter(theta, conv, color=plt.cm.coolwarm(
                        INIT_STDS.index(init_std) / (len(INIT_STDS) - 1)),
                        s=40, edgecolors="k", linewidths=0.3, zorder=3)

        if len(all_theta) >= 3:
            X = np.array(all_theta).reshape(-1, 1)
            y = np.array(all_conv)
            reg = LinearRegression().fit(np.log(X), np.log(y))
            r2 = reg.score(np.log(X), np.log(y))

            x_fit = np.linspace(min(all_theta), max(all_theta), 100)
            y_fit = np.exp(reg.predict(np.log(x_fit.reshape(-1, 1))))
            ax.plot(x_fit, y_fit, "k--", linewidth=1, alpha=0.5)
            ax.text(0.05, 0.95, f"$R^2$={r2:.3f}\nslope={reg.coef_[0]:.2f}",
                    transform=ax.transAxes, va="top", fontsize=7,
                    bbox=dict(facecolor="white", alpha=0.8))

        ax.set_xlabel("$\\Theta_{\\rm init}$")
        ax.set_ylabel("Convergence epoch")
        ax.set_title(f"$k={k}$")

    fig.suptitle(f"$\\Theta_{{\\rm init}}$ vs convergence time — {target_name}",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig2_{target_name}_theta_vs_convergence"))
    plt.close(fig)


def plot_fig3_gradient_norms(all_std_runs, target_name):
    """Figure 3: Initial gradient norms vs init_std (detect saturation)."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    for si, init_std in enumerate(INIT_STDS):
        norms = []
        for s in SEEDS:
            res = all_std_runs[(init_std, s)]
            if res["grad_norms"]:
                norms.append(res["grad_norms"][0])

        if norms:
            mean_n = np.mean(norms)
            std_n = np.std(norms)
            ax.bar(si, mean_n, yerr=std_n, color=COLORS[si % len(COLORS)],
                   alpha=0.7, capsize=3, label=f"std={init_std}")

    ax.set_xticks(range(len(INIT_STDS)))
    ax.set_xticklabels([f"{s}" for s in INIT_STDS])
    ax.set_xlabel("Init std")
    ax.set_ylabel("Initial gradient norm $\\|\\nabla L\\|$")
    ax.set_title(f"Gradient norm at initialization — {target_name}")
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig3_{target_name}_gradient_norms"))
    plt.close(fig)


def plot_fig4_theta_init_vs_std(all_std_runs, target_name):
    """Figure 4: Init std → Θ_init mapping."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(6, 4))

    for si, init_std in enumerate(INIT_STDS):
        thetas = [all_std_runs[(init_std, s)]["theta_init"] for s in SEEDS]
        mean_t = np.mean(thetas)
        std_t = np.std(thetas)
        ax.errorbar(init_std, mean_t, yerr=std_t, fmt="o", color=COLORS[0],
                     markersize=8, capsize=4, linewidth=1.5)

    ax.set_xlabel("Init std")
    ax.set_ylabel("$\\Theta_{\\rm init}$")
    ax.set_title(f"Init variance → $\\Theta$ mapping — {target_name}")

    x_theory = np.linspace(0.05, 3.5, 100)
    B = ACTIVATION_B["tanh"]
    w_typical = x_theory
    ratio = B / np.maximum(w_typical, 1e-10)
    theta_theory = ratio + np.sqrt(1 + ratio**2)
    ax.plot(x_theory, theta_theory, "--", color=COLORS[1], linewidth=1.5,
            label="Theory: $\\Theta = B/|w| + \\sqrt{1+(B/|w|)^2}$\n($|w| \\approx$ std)")
    ax.legend(fontsize=8)

    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig4_{target_name}_theta_vs_std"))
    plt.close(fig)


# ============================================================
# Summary
# ============================================================

def build_summary(all_target_std_runs):
    summary = {}
    for tname in TARGET_NAMES:
        if tname not in all_target_std_runs:
            continue
        all_std_runs = all_target_std_runs[tname]
        entries = []
        for init_std in INIT_STDS:
            for s in SEEDS:
                key = (init_std, s)
                if key not in all_std_runs:
                    continue
                res = all_std_runs[key]
                conv5 = compute_convergence_time(res["residuals"], res["record_epochs"], 4)
                conv15 = compute_convergence_time(res["residuals"], res["record_epochs"], 14)
                entries.append({
                    "init_std": init_std,
                    "seed": s,
                    "theta_init": float(res["theta_init"]),
                    "theta_final": float(res["theta_final"]),
                    "conv_k4": conv5,
                    "conv_k14": conv15,
                    "final_loss": float(res["losses"][-1]) if res["losses"] else None,
                    "init_grad_norm": float(res["grad_norms"][0]) if res["grad_norms"] else None,
                })
        summary[tname] = entries
    return summary


def print_summary(summary):
    print("\n" + "=" * 80)
    print("SUMMARY: Core Exp C — Θ Controls Frequency Learning Speed")
    print("=" * 80)
    for tname in TARGET_NAMES:
        if tname not in summary:
            continue
        print(f"\n{tname}:")
        print(f"  {'std':>5} {'seed':>5} {'Θ_init':>8} {'Θ_final':>8} "
              f"{'conv_k4':>8} {'conv_k14':>9} {'loss':>10} {'grad':>8}")
        for e in summary[tname]:
            loss_str = f"{e['final_loss']:.3e}" if e["final_loss"] is not None else "N/A"
            grad_str = f"{e['init_grad_norm']:.3f}" if e["init_grad_norm"] is not None else "N/A"
            print(f"  {e['init_std']:5.1f} {e['seed']:5d} {e['theta_init']:8.3f} "
                  f"{e['theta_final']:8.3f} {e['conv_k4']:8d} {e['conv_k14']:9d} "
                  f"{loss_str:>10} {grad_str:>8}")


# ============================================================
# Smoke Test
# ============================================================

def smoke_test():
    print("=" * 60)
    print("SMOKE TEST: Core Exp C — 2 stds, 1 seed, 2000 epochs")
    print("=" * 60)

    global EPOCHS
    EPOCHS = 2000
    tname = "runge_0.5"
    seed = SEEDS[0]

    for init_std in [0.1, 2.0]:
        print(f"\n--- std={init_std} ---")
        res = train_and_track(tname, seed, init_std)
        print(f"  Θ_init  = {res['theta_init']:.4f}")
        print(f"  Θ_final = {res['theta_final']:.4f}")
        print(f"  Records: {len(res['record_epochs'])}")
        print(f"  Final loss: {res['losses'][-1]:.3e}")
        print(f"  Init grad norm: {res['grad_norms'][0]:.4f}")

        conv4 = compute_convergence_time(res["residuals"], res["record_epochs"], 4)
        conv14 = compute_convergence_time(res["residuals"], res["record_epochs"], 14)
        print(f"  Conv k=4: epoch {conv4}")
        print(f"  Conv k=14: epoch {conv14}")

    EPOCHS = 15000
    print("\nSmoke test PASSED ✓")


# ============================================================
# Full Experiment
# ============================================================

def main():
    t0 = time.time()
    print("=" * 60)
    print("Core Experiment C: Θ Controls Frequency Learning Speed")
    print("=" * 60)

    all_target_std_runs = {}

    for tname in TARGET_NAMES:
        print(f"\n{'─' * 50}")
        print(f"Target: {tname}")
        print(f"{'─' * 50}")

        all_std_runs = {}

        for init_std in INIT_STDS:
            print(f"\n  Init std = {init_std}:")
            for seed in SEEDS:
                print(f"    Seed {seed}:")
                res = train_and_track(tname, seed, init_std)
                save_run(res, tname, seed, init_std)
                all_std_runs[(init_std, seed)] = res

        all_target_std_runs[tname] = all_std_runs

        plot_fig1_residual_comparison(all_std_runs, tname)
        plot_fig2_theta_vs_convergence(all_std_runs, tname)
        plot_fig3_gradient_norms(all_std_runs, tname)
        plot_fig4_theta_init_vs_std(all_std_runs, tname)

    summary = build_summary(all_target_std_runs)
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
