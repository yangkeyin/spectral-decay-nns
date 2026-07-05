"""
Replot fig04a/fig04b: SGD residual curves for Runge-0.2 and Runge-0.5.

Tries multiple frequency combos, picks the one with best visual separation.
Discrete high-contrast colors, zero protection, no in-figure title.
Unified ylim across both subfigures.
"""
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from pathlib import Path

DATA_DIR = Path(__file__).resolve().parent.parent / "results" / "core_exp_b" / "data"
OUT_DIR = Path(__file__).resolve().parent.parent / "docs" / "thesis" / "小论文撰写" / "figures"

SEEDS = [42, 123, 456, 789, 1024]
TARGETS = [
    ("runge_0.2", "fig04a_sgd_residual_r02"),
    ("runge_0.5", "fig04b_sgd_residual_r05"),
]

COMBOS = {
    "A": [2, 4, 6, 14],
}

FREQ_COLORS_4 = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728"]

LW_MEAN = 1.8
LW_SEED = 0.6
ALPHA_SEED = 0.18
FIGSIZE = (5.5, 3.5)
DPI = 300


def setup_style():
    plt.rcParams.update({
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "font.size": 11,
        "mathtext.fontset": "cm",
        "axes.labelsize": 12,
        "axes.titlesize": 11,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,
        "xtick.labelsize": 10,
        "ytick.labelsize": 10,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,
        "legend.fontsize": 9,
        "legend.framealpha": 0.85,
        "legend.edgecolor": "0.8",
        "lines.linewidth": 1.5,
        "lines.markersize": 5,
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,
        "savefig.dpi": DPI,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
        "text.usetex": False,
    })


def load_sgd_data(target_name):
    all_runs = {}
    for seed in SEEDS:
        path = DATA_DIR / f"{target_name}_sgd_seed{seed}.npz"
        d = np.load(path, allow_pickle=True)
        all_runs[seed] = {
            "residuals": d["residuals"],
            "record_epochs": d["record_epochs"],
        }
    return all_runs


def compute_curves(all_runs, k):
    seed_curves = []
    for seed in SEEDS:
        res = all_runs[seed]
        r_k = res["residuals"][:, k]
        r0 = r_k[0]
        if np.abs(r0) < 1e-15:
            r0 = 1.0
        ratio = r_k / r0
        log_ratio = np.log(np.maximum(np.abs(ratio), 1e-16))
        seed_curves.append(log_ratio)
    seed_curves = np.array(seed_curves)
    mean_curve = np.mean(seed_curves, axis=0)
    epochs = all_runs[SEEDS[0]]["record_epochs"]
    return epochs, seed_curves, mean_curve


def generate_combo(combo_name, freqs, suffix=""):
    setup_style()

    freq_colors = {f: FREQ_COLORS_4[i] for i, f in enumerate(freqs)}

    all_data = {}
    for target_name, _ in TARGETS:
        runs = load_sgd_data(target_name)
        curves = {}
        for k in freqs:
            epochs, seed_curves, mean_curve = compute_curves(runs, k)
            curves[k] = (epochs, seed_curves, mean_curve)
        all_data[target_name] = curves

    global_min = 0.0
    global_max = 0.0
    for target_name in all_data:
        for k in freqs:
            _, _, mean_curve = all_data[target_name][k]
            global_min = min(global_min, mean_curve.min())
            global_max = max(global_max, mean_curve.max())

    y_margin = (global_max - global_min) * 0.05
    ylim = (global_min - y_margin, global_max + y_margin)

    for target_name, fig_name in TARGETS:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        curves = all_data[target_name]

        for k in freqs:
            epochs, seed_curves, mean_curve = curves[k]
            color = freq_colors[k]

            for sc in seed_curves:
                ax.plot(epochs, sc, "-", color=color, alpha=ALPHA_SEED, linewidth=LW_SEED)

            ax.plot(epochs, mean_curve, "-", color=color, linewidth=LW_MEAN,
                    label=f"$k={k}$")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
        ax.set_ylim(ylim)
        ax.legend(loc="lower right", frameon=True, fontsize=9)

        out_path = OUT_DIR / f"{fig_name}_{combo_name}{suffix}"
        for fmt in ["png"]:
            fig.savefig(f"{out_path}.{fmt}", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
        print(f"  [{combo_name}] {target_name}: ylim={ylim[0]:.2f}..{ylim[1]:.2f}, freqs={freqs}")
        print(f"    Saved: {out_path}.png")
        plt.close(fig)


def generate_per_figure_ylim(combo_name, freqs, suffix=""):
    """Each figure gets its own ylim based on its data only."""
    setup_style()
    freq_colors = {f: FREQ_COLORS_4[i] for i, f in enumerate(freqs)}

    for target_name, fig_name in TARGETS:
        runs = load_sgd_data(target_name)
        curves = {}
        fig_min, fig_max = 0.0, 0.0
        for k in freqs:
            epochs, seed_curves, mean_curve = compute_curves(runs, k)
            curves[k] = (epochs, seed_curves, mean_curve)
            fig_min = min(fig_min, mean_curve.min())
            fig_max = max(fig_max, mean_curve.max())

        y_margin = (fig_max - fig_min) * 0.06
        ylim = (fig_min - y_margin, fig_max + y_margin)

        fig, ax = plt.subplots(figsize=FIGSIZE)
        for k in freqs:
            epochs, seed_curves, mean_curve = curves[k]
            color = freq_colors[k]
            for sc in seed_curves:
                ax.plot(epochs, sc, "-", color=color, alpha=ALPHA_SEED, linewidth=LW_SEED)
            ax.plot(epochs, mean_curve, "-", color=color, linewidth=LW_MEAN,
                    label=f"$k={k}$")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
        ax.set_ylim(ylim)
        ax.legend(loc="lower right", frameon=True, fontsize=9)

        out_path = OUT_DIR / f"{fig_name}_{combo_name}{suffix}"
        for fmt in ["png"]:
            fig.savefig(f"{out_path}.{fmt}", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
        print(f"  [{combo_name}{suffix}] {target_name}: ylim={ylim[0]:.2f}..{ylim[1]:.2f}")
        plt.close(fig)


def generate_capped_ylim(combo_name, freqs, ylim_cap, suffix=""):
    """Unified ylim but capped to a maximum range."""
    setup_style()
    freq_colors = {f: FREQ_COLORS_4[i] for i, f in enumerate(freqs)}

    all_data = {}
    for target_name, _ in TARGETS:
        runs = load_sgd_data(target_name)
        curves = {}
        for k in freqs:
            epochs, seed_curves, mean_curve = compute_curves(runs, k)
            curves[k] = (epochs, seed_curves, mean_curve)
        all_data[target_name] = curves

    for target_name, fig_name in TARGETS:
        fig, ax = plt.subplots(figsize=FIGSIZE)
        curves = all_data[target_name]
        for k in freqs:
            epochs, seed_curves, mean_curve = curves[k]
            color = freq_colors[k]
            for sc in seed_curves:
                ax.plot(epochs, sc, "-", color=color, alpha=ALPHA_SEED, linewidth=LW_SEED)
            ax.plot(epochs, mean_curve, "-", color=color, linewidth=LW_MEAN,
                    label=f"$k={k}$")

        ax.set_xlabel("Epoch")
        ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
        ax.set_ylim(ylim_cap)
        ax.legend(loc="lower right", frameon=True, fontsize=9)

        out_path = OUT_DIR / f"{fig_name}_{combo_name}{suffix}"
        for fmt in ["png"]:
            fig.savefig(f"{out_path}.{fmt}", dpi=DPI, bbox_inches="tight", pad_inches=0.02)
        print(f"  [{combo_name}{suffix}] {target_name}: ylim={ylim_cap}")
        plt.close(fig)


def main():
    freqs = [2, 4, 6, 14]

    print("=== D: per-figure ylim ===")
    generate_per_figure_ylim("D", freqs)

    print("\n=== E: unified capped ylim [-2.5, 0.15] ===")
    generate_capped_ylim("E", freqs, (-2.5, 0.15))


if __name__ == "__main__":
    main()
