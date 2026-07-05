"""
Replot Fig 17 (fig11b_spectral_decay): Chebyshev spectrum comparison.

Data source: results/exp_g_1std/ (full-scale rho-aware init)
Changes:
  - Target spectrum alpha increased (0.6 -> 0.3)
  - Keep envelope (dashed line)
  - Y-axis cutoff at 1e-16
  - No suptitle
  - Publication style

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python scripts/replot_fig11b_spectral_decay.py
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils.plotting import (
    setup_paper_style, save_figure, add_panel_label, place_legend,
    METHOD_STYLE, FIG_TRIPLE,
)
from utils.config import SEEDS, TARGET_FUNCTIONS, ACTIVATION_B
from utils.analysis import get_chebyshev_coeffs

DATA_DIR = ROOT / "results" / "exp_g_1std" / "data"
OUT_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"

TARGET_NAMES = ["runge_0.2", "runge_0.5", "runge_1.0"]
METHOD_NAMES = ["rho_aware", "xavier", "he", "small_0.1", "large_5.0"]

INIT_METHOD_LABELS = {
    "rho_aware": r"$\rho$-aware",
    "xavier": "Xavier",
    "he": "He",
    "small_0.1": "Small(0.1)",
    "large_5.0": "Large(5.0)",
}

K_MAX = 50
N_CHEB_TARGET = 1000


def _get_method_style(name):
    key = name
    if name == "small_0.1":
        key = "small"
    elif name == "large_5.0":
        key = "large"
    return METHOD_STYLE.get(key, {"color": "#999999"})


def main():
    print("=" * 60)
    print("  Replot fig11b_spectral_decay (from exp_g_1std)")
    print("=" * 60)

    setup_paper_style()
    fig, axes = plt.subplots(1, 3, figsize=FIG_TRIPLE)

    for ti, tname in enumerate(TARGET_NAMES):
        ax = axes[ti]

        func = TARGET_FUNCTIONS[tname]["func"]
        x_hp = np.cos(np.pi * np.arange(N_CHEB_TARGET) / (N_CHEB_TARGET - 1))
        target_abs = get_chebyshev_coeffs(func(x_hp))[:K_MAX]

        ax.semilogy(np.arange(K_MAX), target_abs, "--", color="#AAAAAA",
                    linewidth=1.2, alpha=0.4, label=r"Target $|\hat{c}_k|$")

        for mname in METHOD_NAMES:
            style = _get_method_style(mname)
            coeffs_list = []
            for seed in SEEDS:
                f = DATA_DIR / f"{tname}_{mname}_seed{seed}.npz"
                if not f.exists():
                    print(f"  WARNING: missing {f.name}")
                    continue
                d = np.load(f)
                if "final_coeffs_abs" not in d.files:
                    print(f"  WARNING: no final_coeffs_abs in {f.name}")
                    continue
                coeffs_list.append(d["final_coeffs_abs"][:K_MAX])

            if not coeffs_list:
                continue

            coeffs_mean = np.mean(coeffs_list, axis=0)
            ax.semilogy(np.arange(K_MAX), np.maximum(coeffs_mean, 1e-18),
                        "o-", color=style["color"], markersize=2, linewidth=1,
                        label=INIT_METHOD_LABELS.get(mname, mname))

        ax.set_ylim(bottom=1e-16)
        ax.set_xlabel(r"Frequency index $k$")
        if ti == 0:
            ax.set_ylabel(r"$|c_k|$")

        beta = TARGET_FUNCTIONS[tname]["beta"]
        target_label = f"Runge-{beta}"
        add_panel_label(ax, f"({chr(97 + ti)}) {target_label}")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center",
               bbox_to_anchor=(0.5, 1.02), ncol=6, fontsize=8,
               framealpha=0.95, edgecolor="0.8", borderpad=0.3)

    save_figure(fig, str(OUT_DIR / "fig11b_spectral_decay"), formats=("pdf", "png"))
    plt.close(fig)
    print("  fig11b_spectral_decay saved (PDF + PNG)")
    print("Done.")


if __name__ == "__main__":
    main()
