"""
Component decomposition of r_k(t) into eigenmodes.

For each frequency index k, decompose:
    r_k(t) = Σ_j V[k,j] · q_j(0) · exp(-α λ_j t)

Plot the self-component (j=k, bold) and top leakage components (j≠k, light)
to visualize which eigenmode dominates the *change* of r_k over training.

Data sources:
    - core_exp_a: H matrix at epoch 0 (for eigenvectors V)
    - core_exp_b: residual trajectories r_k(t) from SGD training

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python src/experiments/exp_b_component_decomposition.py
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
    FIG_WIDE,
)

# --------------- config ---------------
DATA_A = ROOT / "results" / "core_exp_a" / "data" / "runge_0.2_seed42.npz"
DATA_B = ROOT / "results" / "core_exp_b" / "data" / "runge_0.2_sgd_seed42.npz"
OUT_DIR = ROOT / "results" / "core_exp_b" / "figures"

SELECTED_KS = [2, 4, 6]
LEGEND_JS = [2, 4, 6, 8]   # only these j appear in legend
EPOCH_CUTOFF = 8000
N_LEAKAGE = 4          # number of top leakage components to show
LR = 1e-3

# Colors for j=2,4,6,8 (consistent across all panels)
J_COLORS = {
    2: COLORS["blue"],
    4: COLORS["orange"],
    6: COLORS["green"],
    8: COLORS["pink"],
}

# Leakage components not in LEGEND_JS use gray tones
UNLABELED_COLOR = "#BBBBBB"


def load_data():
    """Load H matrix (exp_a) and residuals (exp_b)."""
    d_a = np.load(DATA_A, allow_pickle=True)
    d_b = np.load(DATA_B, allow_pickle=True)

    H = d_a["ep0_H"]
    eigs_raw, V_raw = np.linalg.eigh(H)
    idx = np.argsort(eigs_raw)[::-1]
    eigs = eigs_raw[idx]
    V = V_raw[:, idx]

    residuals = d_b["residuals"]
    record_epochs = d_b["record_epochs"]
    r0 = residuals[0, :][:len(eigs)]

    # Transform to eigenspace
    q0 = V.T @ r0

    return eigs, V, q0, residuals, record_epochs


def get_top_leakage(V, q0, k, n_top):
    """Find the top-n leakage sources for mode k (by |V[k,j]*q_j(0)|, j≠k)."""
    n = len(q0)
    contributions = []
    for j in range(n):
        if j == k:
            continue
        contributions.append((j, abs(V[k, j] * q0[j])))
    contributions.sort(key=lambda x: x[1], reverse=True)
    return [c[0] for c in contributions[:n_top]]


def plot_decomposition():
    eigs, V, q0, residuals, record_epochs = load_data()
    mask = record_epochs <= EPOCH_CUTOFF
    epochs = record_epochs[mask]

    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=FIG_WIDE)

    for pi, k in enumerate(SELECTED_KS):
        ax = axes[pi]

        # Actual r_k(t)
        actual_rk = residuals[mask, k]
        ax.plot(epochs, actual_rk, "-", color="k", linewidth=2.0,
                label=r"$r_{%d}(t)$" % k, zorder=10)

        # Self component (j=k): bold, with legend
        self_comp = V[k, k] * q0[k] * np.exp(-LR * eigs[k] * epochs)
        ax.plot(epochs, self_comp, "-", color=J_COLORS[k], linewidth=2.5,
                label=r"$j=%d$ (self)" % k, zorder=9)

        # Leakage components: only draw j in LEGEND_JS (j≠k)
        for j in LEGEND_JS:
            if j == k:
                continue
            comp_j = V[k, j] * q0[j] * np.exp(-LR * eigs[j] * epochs)
            ax.plot(epochs, comp_j, "-", color=J_COLORS[j], linewidth=1.5,
                    label=r"$j=%d$" % j, zorder=5)

        ax.set_xlabel("Epoch")
        if pi == 0:
            ax.set_ylabel(r"Component value")
        ax.set_xlim(0, EPOCH_CUTOFF)

        # Build legend: only entries with labels, ordered j=2,4,6,8
        handles, labels = ax.get_legend_handles_labels()
        # Sort: r_k actual first, then j=2,4,6,8
        order_map = {r"$r_{%d}(t)$" % k: -1}
        for idx_j, jj in enumerate(LEGEND_JS):
            order_map[r"$j=%d$ (self)" % jj] = idx_j
            order_map[r"$j=%d$" % jj] = idx_j
        sorted_pairs = sorted(
            [(h, l) for h, l in zip(handles, labels) if l is not None],
            key=lambda x: order_map.get(x[1], 99)
        )
        if sorted_pairs:
            ax.legend([p[0] for p in sorted_pairs],
                      [p[1] for p in sorted_pairs],
                      fontsize=7, loc="best", frameon=True,
                      facecolor="white", edgecolor="0.8", framealpha=0.9)

        add_panel_label(ax, f"({chr(97+pi)}) $k={k}$")

    save_figure(fig, str(OUT_DIR / "component_decomposition_runge0.2"),
                formats=("pdf", "png"))
    plt.close(fig)
    print("Saved component decomposition figure")

    return eigs, V, q0, record_epochs[mask]


def print_report(eigs, V, q0, epochs):
    """Print key numbers for the report."""
    T = EPOCH_CUTOFF
    lines = []
    lines.append("# Component Decomposition Report — Runge-0.2\n")
    lines.append("## 1. Purpose\n")
    lines.append("Decompose r_k(t) = Σ_j V[k,j] · q_j(0) · exp(-α λ_j t) to visualize")
    lines.append("which eigenmode component dominates the value vs the change of r_k.\n")
    lines.append("## 2. Setup\n")
    lines.append(f"- Target: Runge-0.2 (β=0.2)")
    lines.append(f"- Model: SingleMLP(hidden_size=50), tanh activation")
    lines.append(f"- Optimizer: SGD, lr={LR}")
    lines.append(f"- Seed: 42")
    lines.append(f"- H matrix from core_exp_a epoch 0, residuals from core_exp_b\n")
    lines.append("## 3. Key Formulas\n")
    lines.append("```")
    lines.append("H = V Λ V^T  (eigendecomposition)")
    lines.append("q = V^T r    (transform to eigenspace)")
    lines.append("q_j(t) = q_j(0) exp(-α λ_j t)  (independent decay in eigenspace)")
    lines.append("r_k(t) = Σ_j V[k,j] · q_j(t)   (transform back to frequency space)")
    lines.append("```\n")
    lines.append("## 4. Quantitative Analysis\n")

    for k in SELECTED_KS:
        lines.append(f"### k = {k}\n")
        lines.append(f"| Component j | V[{k},j] | q_j(0) | V·q (t=0) | αλ_j | "
                     f"exp(-αλ_j·{T}) | V·q (t={T}) | ΔV·q |")
        lines.append("|---|---|---|---|---|---|---|---|")

        # Self + top leakage
        top_js = get_top_leakage(V, q0, k, N_LEAKAGE)
        all_js = [k] + top_js
        for j in all_js:
            Vkj = V[k, j]
            c0 = Vkj * q0[j]
            decay = np.exp(-LR * eigs[j] * T)
            cT = c0 * decay
            delta = c0 - cT
            marker = " **(self)**" if j == k else ""
            lines.append(
                f"| {j}{marker} | {Vkj:+.4f} | {q0[j]:+.4f} | {c0:+.6f} | "
                f"{LR*eigs[j]:.2e} | {decay:.6f} | {cT:+.6f} | {delta:+.6f} |"
            )

        # Total change
        total_delta = sum(
            V[k, j] * q0[j] * (1 - np.exp(-LR * eigs[j] * T))
            for j in range(len(eigs))
        )
        self_delta = V[k, k] * q0[k] * (1 - np.exp(-LR * eigs[k] * T))
        lines.append(f"\nTotal Δr_{k} = {total_delta:+.6f}")
        lines.append(f"Self contribution to Δr_{k}: {self_delta:+.6f} "
                     f"({abs(self_delta/total_delta)*100:.1f}%)\n")

    lines.append("## 5. Results\n")
    lines.append("![Component Decomposition](figures/component_decomposition_runge0.2.png)\n")
    lines.append("## 6. Conclusions\n")
    lines.append("- For k=2: self-component dominates both value AND change — "
                 "theory r_k ≈ exp(-αλ_k t) works well.")
    lines.append("- For k=4,6: self-component dominates the VALUE (>95%), but the CHANGE "
                 "is dominated by leakage from fast-decaying lower modes (j=0,2).")
    lines.append("- Root cause: |V[k,j]·αλ_j| >> |V[k,k]·αλ_k| for j<k, because "
                 "eigenvalues span 8+ orders of magnitude while V is only approximately diagonal.")
    lines.append("- This explains why the parity plot (comparing measured slope vs αλ_k) "
                 "deviates for high-k modes: the measured slope reflects leakage, not intrinsic decay.")

    report_path = ROOT / "results" / "core_exp_b" / "component_decomposition_report.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    print(f"Saved report: {report_path}")


def main():
    print("=" * 60)
    print("  Component Decomposition: r_k(t) into eigenmodes")
    print("=" * 60)
    eigs, V, q0, epochs = plot_decomposition()
    print_report(eigs, V, q0, epochs)
    print("Done.")


if __name__ == "__main__":
    main()
