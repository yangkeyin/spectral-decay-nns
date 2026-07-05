"""
Replot fig14c_psnr_curves: PSNR convergence for 2D INR.

Uses all seeds' data from results/exp_2d_inr/data/.

Usage:
    .conda/bin/python scripts/replot_fig14c_psnr_curves.py
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils.plotting import setup_paper_style, save_figure, add_panel_label, COLORS, FIG_DOUBLE

DATA_DIR = ROOT / "results" / "exp_2d_inr" / "data"
OUT_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"

SEEDS = [42, 123, 456, 789, 1024]
TARGETS = ["runge2d_0.3", "runge2d_0.5"]

METHODS = [
    ("rho_aware", r"$\rho$-aware", COLORS["orange"]),
    ("xavier", "Xavier", COLORS["blue"]),
    ("small_0.1", "Small(0.1)", COLORS["cyan"]),
]


def main():
    setup_paper_style()
    fig, axes = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    for ti, tname in enumerate(TARGETS):
        ax = axes[ti]
        for mname, mlabel, color in METHODS:
            curves = []
            epochs = None
            for seed in SEEDS:
                f = DATA_DIR / f"{tname}_{mname}_seed{seed}.npz"
                if not f.exists():
                    continue
                d = np.load(f)
                if "record_psnrs" in d.files:
                    curves.append(d["record_psnrs"])
                    if epochs is None:
                        epochs = d["record_epochs"]

            if not curves or epochs is None:
                continue

            min_len = min(len(c) for c in curves)
            stacked = np.array([c[:min_len] for c in curves])
            mean_c = stacked.mean(axis=0)
            std_c = stacked.std(axis=0)

            ax.plot(epochs[:min_len], mean_c, "-", color=color,
                    linewidth=1.5, label=mlabel)
            ax.fill_between(epochs[:min_len], mean_c - std_c, mean_c + std_c,
                            color=color, alpha=0.15)

        beta_str = tname.split("_")[-1]
        ax.set_xlabel("Epoch")
        if ti == 0:
            ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"Runge2D ($\\beta$={beta_str})")
        ax.legend(fontsize=8)
        add_panel_label(ax, f"({'ab'[ti]})")

    save_figure(fig, str(OUT_DIR / "fig14c_psnr_curves"), formats=("pdf", "png"))
    plt.close(fig)
    print("  fig14c_psnr_curves saved")


if __name__ == "__main__":
    main()
