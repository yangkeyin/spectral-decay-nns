"""
Core Experiment B — Supplementary Analysis

Two analyses to address reviewer concerns about Adam's poor R² at high k:

1. R² vs H_drift scatter plot:
   Shows R² degrades predictably with H matrix drift.
   When H drift < 0.05 (NTK regime), all R² > 0.93.

2. Piecewise exponential fitting:
   Splits training trajectory at H checkpoints.
   Uses each segment's local H eigenvalues for prediction.
   Demonstrates R² improvement over global fitting.

Data source: results/core_exp_b/data/ (summary.json + .npz files)
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.plotting import setup_plot_style, COLORS, save_figure

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "core_exp_b"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"

TARGET_NAMES = ["runge_0.2", "runge_0.5"]
OPTIMIZERS = ["adam", "sgd"]
SEEDS = [42, 123, 456, 789, 1024]
H_CHECKPOINTS = [0, 500, 2000, 5000, 8000]
K_MAX = 50
NTK_BOUNDARY = 0.05


# ============================================================
# Task 1: R² vs H_drift scatter plot
# ============================================================

def load_summary():
    with open(DATA_DIR / "summary.json") as f:
        return json.load(f)


def plot_r2_vs_hdrift(summary):
    """Scatter plot: R² vs max H_drift, showing NTK regime boundary."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    opt_colors = {"adam": COLORS[0], "sgd": COLORS[2]}
    target_markers_k4 = {"runge_0.2": "o", "runge_0.5": "s"}
    target_markers_k10 = {"runge_0.2": "^", "runge_0.5": "D"}

    legend_handles = []

    for tname in TARGET_NAMES:
        beta_label = tname.replace("runge_", "β=")
        for opt_name in OPTIMIZERS:
            entries = summary[tname][opt_name]
            drifts = [e["max_H_drift"] for e in entries]
            r2_k4 = [e["k4_r2"] for e in entries]
            r2_k10 = [e["k10_r2"] for e in entries]

            h_k4 = ax.scatter(
                drifts, r2_k4,
                marker=target_markers_k4[tname],
                c=opt_colors[opt_name],
                s=60, edgecolors="k", linewidths=0.4, zorder=3,
            )
            h_k10 = ax.scatter(
                drifts, r2_k10,
                marker=target_markers_k10[tname],
                c=opt_colors[opt_name],
                s=60, edgecolors="k", linewidths=0.4, zorder=3,
            )

    ax.axvline(NTK_BOUNDARY, color="gray", linestyle="--", linewidth=1.2, zorder=2)
    ax.text(
        NTK_BOUNDARY + 0.008, 0.50,
        "NTK regime\nboundary",
        fontsize=8, color="gray", va="center", ha="left",
    )

    all_r2_ntk = []
    for tname in TARGET_NAMES:
        for opt_name in OPTIMIZERS:
            for e in summary[tname][opt_name]:
                if e["max_H_drift"] < NTK_BOUNDARY:
                    all_r2_ntk.extend([e["k4_r2"], e["k10_r2"]])
    if all_r2_ntk:
        min_r2_ntk = min(all_r2_ntk)
        ax.text(
            0.02, 0.97,
            f"H drift < {NTK_BOUNDARY}: all $R^2$ > {min_r2_ntk:.2f}",
            transform=ax.transAxes, fontsize=9, va="top",
            bbox=dict(facecolor="#e8f5e9", alpha=0.9, edgecolor="#4caf50", boxstyle="round,pad=0.3"),
        )

    ax.axhspan(0.93, 1.01, color="#e8f5e9", alpha=0.3, zorder=0)

    from matplotlib.lines import Line2D
    legend_elements = [
        Line2D([0], [0], marker="o", color="w", markerfacecolor="gray",
               markersize=7, label="$k=4$, β=0.2"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor="gray",
               markersize=7, label="$k=4$, β=0.5"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor="gray",
               markersize=7, label="$k=10$, β=0.2"),
        Line2D([0], [0], marker="D", color="w", markerfacecolor="gray",
               markersize=7, label="$k=10$, β=0.5"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[0],
               markersize=7, label="Adam"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=COLORS[2],
               markersize=7, label="SGD"),
    ]
    ax.legend(handles=legend_elements, fontsize=7.5, loc="lower left",
              ncol=2, framealpha=0.9)

    ax.set_xlabel("Max H-matrix drift $\\|H_t - H_0\\|_F / \\|H_0\\|_F$")
    ax.set_ylabel("$R^2$ of exponential decay fit")
    ax.set_title("Prediction accuracy degrades with H-matrix drift")
    ax.set_xlim(-0.01, 0.55)
    ax.set_ylim(0.1, 1.02)

    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig_supp1_r2_vs_hdrift"))
    plt.close(fig)


# ============================================================
# Task 2: Piecewise exponential fitting
# ============================================================

def load_npz(target_name, opt_name, seed):
    fname = DATA_DIR / f"{target_name}_{opt_name}_seed{seed}.npz"
    return np.load(fname)


def fit_decay_segment(residuals, record_epochs, k, t_start, t_end):
    """Fit ln|r_k| vs epoch in [t_start, t_end].

    Returns (rate, r2, n_points).
    """
    r_k = np.abs(residuals[:, k])
    mask = (record_epochs >= t_start) & (record_epochs <= t_end) & (r_k > 1e-15)

    r_masked = r_k[mask]
    ep_masked = record_epochs[mask]

    if len(r_masked) < 5:
        return 0.0, 0.0, len(r_masked)

    log_r = np.log(r_masked)
    X = ep_masked.reshape(-1, 1).astype(np.float64)
    reg = LinearRegression().fit(X, log_r)

    return reg.coef_[0], reg.score(X, log_r), len(r_masked)


def fit_global(residuals, record_epochs, k, fit_start=100, fit_end=3000):
    """Global fit over [fit_start, fit_end], matching Core Exp B's convention."""
    return fit_decay_segment(residuals, record_epochs, k, fit_start, fit_end)


def piecewise_analysis_single(data, k):
    """Run piecewise fitting for a single .npz file and frequency k.

    Returns list of segment dicts + global fit dict.
    """
    residuals = data["residuals"]
    record_epochs = data["record_epochs"]

    global_rate, global_r2, global_n = fit_global(residuals, record_epochs, k)

    segments = []
    sorted_cps = sorted(H_CHECKPOINTS)

    for i in range(len(sorted_cps) - 1):
        t_start = sorted_cps[i]
        t_end = sorted_cps[i + 1]

        rate, r2, n_pts = fit_decay_segment(residuals, record_epochs, k, t_start, t_end)

        eig_key = f"H_ep{t_start}_eigs"
        eigs = data[eig_key] if eig_key in data else None
        theory_eig = float(eigs[k]) if eigs is not None and k < len(eigs) else None

        segments.append({
            "interval": f"[{t_start}, {t_end}]",
            "rate": rate,
            "r2": r2,
            "n_points": n_pts,
            "theory_eig": theory_eig,
        })

    weighted_r2 = 0.0
    total_n = 0
    for seg in segments:
        if seg["n_points"] >= 5:
            weighted_r2 += seg["r2"] * seg["n_points"]
            total_n += seg["n_points"]
    avg_seg_r2 = weighted_r2 / total_n if total_n > 0 else 0.0

    return {
        "global_r2": global_r2,
        "global_rate": global_rate,
        "segments": segments,
        "weighted_avg_seg_r2": avg_seg_r2,
    }


def run_piecewise_analysis():
    """Run piecewise analysis across all runs and build comparison table."""
    results_table = []

    for tname in TARGET_NAMES:
        for opt_name in OPTIMIZERS:
            for seed in SEEDS:
                data = load_npz(tname, opt_name, seed)

                for k in [4, 10]:
                    analysis = piecewise_analysis_single(data, k)
                    results_table.append({
                        "target": tname,
                        "optimizer": opt_name,
                        "seed": seed,
                        "k": k,
                        "global_r2": analysis["global_r2"],
                        "weighted_seg_r2": analysis["weighted_avg_seg_r2"],
                        "segments": analysis["segments"],
                    })

    return results_table


def print_piecewise_table(results_table):
    print("\n" + "=" * 90)
    print("PIECEWISE FITTING ANALYSIS: Global R² vs Weighted-Average Segment R²")
    print("=" * 90)

    header = f"{'Target':>12} {'Opt':>5} {'Seed':>5} {'k':>3} {'Global R²':>10} {'Seg Avg R²':>11} {'Δ R²':>8}"
    print(header)
    print("-" * len(header))

    improvements = {"adam": [], "sgd": []}

    for row in results_table:
        delta = row["weighted_seg_r2"] - row["global_r2"]
        improvements[row["optimizer"]].append(delta)
        print(
            f"{row['target']:>12} {row['optimizer']:>5} {row['seed']:>5} "
            f"{row['k']:>3} {row['global_r2']:>10.4f} {row['weighted_seg_r2']:>11.4f} "
            f"{delta:>+8.4f}"
        )

    print("-" * len(header))
    for opt in ["adam", "sgd"]:
        vals = improvements[opt]
        if vals:
            print(f"  {opt.upper()} mean ΔR² = {np.mean(vals):+.4f} "
                  f"(median {np.median(vals):+.4f}, "
                  f"min {np.min(vals):+.4f}, max {np.max(vals):+.4f})")


def print_segment_detail(results_table):
    """Print per-segment detail for a representative run."""
    print("\n" + "=" * 90)
    print("SEGMENT DETAIL: runge_0.2, Adam, seed=42")
    print("=" * 90)

    for row in results_table:
        if row["target"] == "runge_0.2" and row["optimizer"] == "adam" and row["seed"] == 42:
            print(f"\n  k={row['k']}  (global R² = {row['global_r2']:.4f})")
            print(f"  {'Interval':>16} {'Rate':>12} {'R²':>8} {'λ_k(H)':>12} {'n_pts':>6}")
            for seg in row["segments"]:
                eig_str = f"{seg['theory_eig']:.4e}" if seg["theory_eig"] is not None else "N/A"
                print(f"  {seg['interval']:>16} {seg['rate']:>12.6e} {seg['r2']:>8.4f} "
                      f"{eig_str:>12} {seg['n_points']:>6}")


def plot_piecewise_comparison(results_table):
    """Bar chart: global R² vs piecewise R² for Adam k=10 (the problematic case)."""
    setup_plot_style()

    adam_k10 = [r for r in results_table
                if r["optimizer"] == "adam" and r["k"] == 10]

    labels = [f"{r['target'].replace('runge_', 'β=')}\nseed={r['seed']}" for r in adam_k10]
    global_r2s = [r["global_r2"] for r in adam_k10]
    seg_r2s = [r["weighted_seg_r2"] for r in adam_k10]

    x = np.arange(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 5))
    bars1 = ax.bar(x - width / 2, global_r2s, width, label="Global fit $R^2$",
                   color=COLORS[0], alpha=0.8, edgecolor="k", linewidth=0.3)
    bars2 = ax.bar(x + width / 2, seg_r2s, width, label="Piecewise fit $R^2$",
                   color=COLORS[2], alpha=0.8, edgecolor="k", linewidth=0.3)

    ax.set_ylabel("$R^2$")
    ax.set_title("Adam $k=10$: Global vs Piecewise exponential fit")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.5)
    ax.legend(fontsize=9)
    ax.set_ylim(0, 1.05)
    ax.axhline(0.93, color="gray", linestyle=":", linewidth=0.8, alpha=0.7)
    ax.text(len(labels) - 0.5, 0.935, "$R^2 = 0.93$", fontsize=7, color="gray", va="bottom")

    for bar_g, bar_s in zip(bars1, bars2):
        ax.text(bar_g.get_x() + bar_g.get_width() / 2, bar_g.get_height() + 0.01,
                f"{bar_g.get_height():.2f}", ha="center", va="bottom", fontsize=6.5)
        ax.text(bar_s.get_x() + bar_s.get_width() / 2, bar_s.get_height() + 0.01,
                f"{bar_s.get_height():.2f}", ha="center", va="bottom", fontsize=6.5)

    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig_supp2_piecewise_comparison"))
    plt.close(fig)


# ============================================================
# Main
# ============================================================

def main():
    print("=" * 60)
    print("Core Exp B — Supplementary Analysis")
    print("=" * 60)

    summary = load_summary()
    print("\n[Task 1] R² vs H_drift scatter plot")
    plot_r2_vs_hdrift(summary)
    print("  Done.")

    print("\n[Task 2] Piecewise exponential fitting analysis")
    results_table = run_piecewise_analysis()
    print_piecewise_table(results_table)
    print_segment_detail(results_table)
    plot_piecewise_comparison(results_table)
    print("\n  Piecewise comparison figure saved.")

    print("\n" + "=" * 60)
    print("All supplementary analyses complete.")
    print(f"Figures saved to: {FIGURE_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
