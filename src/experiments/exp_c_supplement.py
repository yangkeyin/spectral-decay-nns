"""
Supplement to Core Experiment C: Quantitative Power-Law Fitting

Fits conv_epoch ~ Θ^α via log-log linear regression.
Theoretical prediction: log(conv_time) ~ 2k·log(Θ), so slope α ≈ 2k.

Reads summary.json produced by core_exp_c_theta_control.py.
"""

import sys
import json
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.plotting import setup_plot_style, COLORS, save_figure

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "core_exp_c"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"

FREQ_KEYS = {"k=4": "conv_k4", "k=14": "conv_k14"}
FREQ_THEORY = {"k=4": 8, "k=14": 28}
MARKERS = {"k=4": "o", "k=14": "s"}
COLOR_MAP = {"k=4": COLORS[0], "k=14": COLORS[1]}


def load_summary():
    with open(DATA_DIR / "summary.json") as f:
        return json.load(f)


def fit_power_law(theta_arr, conv_arr):
    """log-log linear regression: log(conv) = α·log(Θ) + b."""
    log_theta = np.log(theta_arr).reshape(-1, 1)
    log_conv = np.log(conv_arr)
    reg = LinearRegression().fit(log_theta, log_conv)
    alpha = reg.coef_[0]
    intercept = reg.intercept_
    r2 = reg.score(log_theta, log_conv)
    return alpha, intercept, r2


def collect_valid_points(entries, conv_key):
    """Extract (theta_init, conv_epoch) pairs, filtering conv == -1."""
    thetas, convs, stds = [], [], []
    for e in entries:
        if e[conv_key] > 0:
            thetas.append(e["theta_init"])
            convs.append(e[conv_key])
            stds.append(e["init_std"])
    return np.array(thetas), np.array(convs), np.array(stds)


def plot_regression(entries, target_name):
    """Scatter + regression for k=4 and k=14 on a single log-log plot."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5.5))

    all_init_stds = sorted(set(e["init_std"] for e in entries))
    std_cmap = plt.cm.coolwarm(np.linspace(0.1, 0.9, len(all_init_stds)))
    std_to_color = dict(zip(all_init_stds, std_cmap))

    for freq_label, conv_key in FREQ_KEYS.items():
        thetas, convs, stds = collect_valid_points(entries, conv_key)
        if len(thetas) < 3:
            continue

        alpha, intercept, r2 = fit_power_law(thetas, convs)
        theory_slope = FREQ_THEORY[freq_label]
        marker = MARKERS[freq_label]
        color = COLOR_MAP[freq_label]

        for si, s_val in enumerate(all_init_stds):
            mask = stds == s_val
            if not np.any(mask):
                continue
            label_str = None
            if freq_label == "k=4" and si == 0:
                label_str = "_nolegend_"
            ax.scatter(thetas[mask], convs[mask],
                       marker=marker, s=55, edgecolors="k", linewidths=0.4,
                       facecolors=std_to_color[s_val], alpha=0.8, zorder=3,
                       label=label_str)

        theta_fit = np.linspace(thetas.min() * 0.85, thetas.max() * 1.15, 200)
        conv_fit = np.exp(intercept) * theta_fit ** alpha
        ax.plot(theta_fit, conv_fit, "-", color=color, linewidth=2.0,
                label=(f"{freq_label}: $\\alpha$={alpha:.2f}, "
                       f"$R^2$={r2:.3f} (theory {theory_slope})"))

    handles_std = []
    for s_val in all_init_stds:
        h = plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="k",
                        markerfacecolor=std_to_color[s_val], markersize=7,
                        label=f"std={s_val}")
        handles_std.append(h)
    handles_marker = [
        plt.Line2D([0], [0], marker="o", color="w", markeredgecolor="gray",
                    markerfacecolor="gray", markersize=7, label="k=4"),
        plt.Line2D([0], [0], marker="s", color="w", markeredgecolor="gray",
                    markerfacecolor="gray", markersize=7, label="k=14"),
    ]

    leg1 = ax.legend(loc="upper left", fontsize=8)
    leg2 = ax.legend(handles=handles_std + handles_marker, loc="lower right",
                     fontsize=7, title="Init std / Freq", title_fontsize=7,
                     ncol=2)
    ax.add_artist(leg1)

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("$\\Theta_{\\rm init}$")
    ax.set_ylabel("Convergence epoch (1/$e$ time)")
    ax.set_title(f"Power-law fit: conv $\\sim \\Theta^\\alpha$ — {target_name}")
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig5_{target_name}_power_law_fit"))
    plt.close(fig)


def print_regression_table(summary):
    """Print a formatted summary table of all regressions."""
    header = (f"{'Target':>12} {'Freq':>6} {'N pts':>6} {'α (slope)':>10} "
              f"{'intercept':>10} {'R²':>8} {'theory α':>10} {'Δ%':>8}")
    sep = "─" * len(header)

    print("\n" + sep)
    print("QUANTITATIVE FIT: conv_epoch ~ Θ^α  (log-log regression)")
    print(sep)
    print(header)
    print(sep)

    for tname, entries in summary.items():
        for freq_label, conv_key in FREQ_KEYS.items():
            thetas, convs, _ = collect_valid_points(entries, conv_key)
            if len(thetas) < 3:
                print(f"{tname:>12} {freq_label:>6} {'<3 pts':>6} "
                      f"{'---':>10} {'---':>10} {'---':>8} "
                      f"{FREQ_THEORY[freq_label]:>10} {'---':>8}")
                continue
            alpha, intercept, r2 = fit_power_law(thetas, convs)
            theory = FREQ_THEORY[freq_label]
            delta_pct = (alpha - theory) / theory * 100
            print(f"{tname:>12} {freq_label:>6} {len(thetas):>6d} "
                  f"{alpha:>10.3f} {intercept:>10.3f} {r2:>8.4f} "
                  f"{theory:>10d} {delta_pct:>+7.1f}%")

    print(sep)
    print("Theory: conv_time ~ ρ^{2k}, so α_theory = 2k  (k=4→8, k=14→28)")
    print(sep)

    print("\nRATIO ANALYSIS: α(k=14) / α(k=4)  (theory = 28/8 = 3.50)")
    print("─" * 50)
    for tname, entries in summary.items():
        t4, c4, _ = collect_valid_points(entries, "conv_k4")
        t14, c14, _ = collect_valid_points(entries, "conv_k14")
        if len(t4) >= 3 and len(t14) >= 3:
            a4, _, _ = fit_power_law(t4, c4)
            a14, _, _ = fit_power_law(t14, c14)
            ratio = a14 / a4
            print(f"  {tname:>12}: α(k=14)/α(k=4) = {a14:.3f}/{a4:.3f} = {ratio:.2f}  "
                  f"(theory 3.50, Δ={((ratio - 3.5) / 3.5 * 100):+.1f}%)")
    print("─" * 50 + "\n")


def main():
    summary = load_summary()

    print_regression_table(summary)

    for tname, entries in summary.items():
        plot_regression(entries, tname)
        print(f"Plot saved for {tname}")


if __name__ == "__main__":
    main()
