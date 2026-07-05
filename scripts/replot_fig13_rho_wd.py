"""
Replot Fig 18 (fig13_rho_wd): 5-panel ρ+WD comprehensive comparison.

Layout:
  Row 1: [Fit (a)] [Spectral (b)]
  Row 2: [Test loss curves (c)] [Test MSE bar (d)] [ρ evolution (e)]

Data source: results/exp_h_v4_lse/data/

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python scripts/replot_fig13_rho_wd.py
"""
import sys
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec, GridSpecFromSubplotSpec
from pathlib import Path
from scipy.fftpack import dct

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils.plotting import setup_paper_style, save_figure, add_panel_label, COLORS

DATA_FILE = ROOT / "results" / "exp_h_v4_lse" / "data" / "exp_h_v4_adam_n60_uniform_logsumexp.npz"
OUT_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"

RHO_IDEAL = 0.5 + np.sqrt(0.25 + 1)  # 1.618
N_TEST = 500
N_SEEDS = 5

PLOT_ORDER = ['NoReg', 'WD 1e-3', 'WD 3e-3', 'WD 1e-2', 'ρ+WD(v3)', 'ρ+WD(LSE)']
PLOT_COLORS = {
    'NoReg': '#888888', 'WD 1e-3': '#56B4E9', 'WD 3e-3': '#009E73',
    'WD 1e-2': '#E69F00', 'ρ+WD(v3)': '#D55E00', 'ρ+WD(LSE)': '#CC79A7',
}

BAR_ORDER = ['NoReg', 'ρ+WD(v3)', 'ρ+WD(LSE)', 'WD 1e-3', 'WD 3e-3', 'WD 1e-2']


def _label(nm):
    """Display label: rename ρ+WD(v3) → ρ+WD(softmin)."""
    return nm.replace('ρ+WD(v3)', 'ρ+WD(softmin)')


def target_function(x):
    return (1.0 / (1.0 + 4.0 * x**2)
            + 0.3 * np.sin(8.0 * np.pi * x) / (1.0 + x**2)
            + 0.1 * np.cos(20.0 * np.pi * x) / (1.0 + 4.0 * x**2))


def chebyshev_coeffs_from_uniform(vals, K=60):
    x_u = np.linspace(-1, 1, len(vals))
    x_c = np.cos(np.pi * np.arange(K) / (K - 1))
    f_c = np.interp(x_c, x_u, vals)
    c = dct(f_c, type=1) / (K - 1)
    c[0] /= 2
    c[-1] /= 2
    return np.abs(c)


def main():
    print("=" * 60)
    print("  Replot fig13_rho_wd (5-panel publication figure)")
    print("=" * 60)

    if not DATA_FILE.exists():
        print(f"ERROR: {DATA_FILE} not found!")
        return

    d = np.load(DATA_FILE, allow_pickle=True)

    x_test = np.linspace(-1, 1, N_TEST)
    y_test = target_function(x_test)
    K = 60

    setup_paper_style()
    plt.rcParams["figure.constrained_layout.use"] = False

    fig = plt.figure(figsize=(7.2, 5.0))
    outer_gs = GridSpec(2, 1, figure=fig, hspace=0.52,
                        left=0.07, right=0.98, top=0.91, bottom=0.08)
    gs_top = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer_gs[0], wspace=0.35)
    gs_bot_outer = GridSpecFromSubplotSpec(1, 2, subplot_spec=outer_gs[1], wspace=0.15,
                                          width_ratios=[2.6, 1.15])
    gs_bot_left = GridSpecFromSubplotSpec(1, 2, subplot_spec=gs_bot_outer[0], wspace=0.50)

    # --- (a) Fit (seed 0) ---
    ax_fit = fig.add_subplot(gs_top[0])
    ax_fit.plot(x_test, y_test, 'k-', linewidth=1.8, label='True $f(x)$', zorder=10)

    key_x_train = f"NoReg_x_train"
    key_y_train = f"NoReg_y_train"
    if key_x_train in d.files:
        ax_fit.scatter(d[key_x_train], d[key_y_train], c='red', s=10, zorder=15,
                       label='Train (noisy)', edgecolors='k', linewidths=0.2, alpha=0.6)

    for nm in ['NoReg', 'WD 3e-3', 'ρ+WD(v3)', 'ρ+WD(LSE)']:
        key = f"{nm}_pred_test"
        if key in d.files:
            pred_test_all = d[key]
            ax_fit.plot(x_test, pred_test_all[0], '--',
                        color=PLOT_COLORS.get(nm), linewidth=1.0, label=_label(nm), alpha=0.85)
    ax_fit.set_xlabel('$x$')
    ax_fit.set_ylabel('$f(x)$')
    ax_fit.legend(fontsize=5.5, ncol=3, loc='lower center',
                  bbox_to_anchor=(0.5, 1.02), framealpha=0.95, borderaxespad=0)
    add_panel_label(ax_fit, '(a)')

    # --- (b) Spectral ---
    ax_spec = fig.add_subplot(gs_top[1])
    c_true = chebyshev_coeffs_from_uniform(y_test, K)
    ax_spec.semilogy(np.arange(K), c_true, 'k-o', markersize=1.2, linewidth=1.3,
                     label='True $|\\hat{c}_k|$', zorder=10, alpha=0.4)

    for nm in PLOT_ORDER:
        key = f"{nm}_pred_test"
        if key not in d.files:
            continue
        pred_test_all = d[key]
        ac = chebyshev_coeffs_from_uniform(pred_test_all[0], K)
        ax_spec.semilogy(np.arange(K), np.maximum(ac, 1e-18), '-',
                         color=PLOT_COLORS.get(nm), linewidth=0.9, label=_label(nm))
    ax_spec.set_xlabel('Frequency index $k$')
    ax_spec.set_ylabel('$|c_k|$')
    ax_spec.set_xlim(0, K - 1)
    ax_spec.legend(fontsize=5.5, ncol=4, loc='lower center',
                   bbox_to_anchor=(0.5, 1.02), framealpha=0.95, borderaxespad=0)
    add_panel_label(ax_spec, '(b)')

    # --- (c) Test loss curves ---
    ax_loss = fig.add_subplot(gs_bot_left[0])
    for nm in PLOT_ORDER:
        epoch_key = f"{nm}_history_s0_epochs"
        if epoch_key not in d.files:
            continue
        eps = d[epoch_key]
        te_curves = []
        for si in range(N_SEEDS):
            te_key = f"{nm}_history_s{si}_test_mse"
            if te_key in d.files:
                te_curves.append(d[te_key])
        if not te_curves:
            continue
        min_len = min(len(c) for c in te_curves)
        stacked = np.array([c[:min_len] for c in te_curves])
        mean_te = stacked.mean(axis=0)
        ax_loss.semilogy(eps[:min_len], mean_te, '-', color=PLOT_COLORS.get(nm),
                         linewidth=1.0, label=_label(nm))
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Test MSE')
    ax_loss.legend(fontsize=5.5, ncol=2, loc='upper right', framealpha=0.85)
    add_panel_label(ax_loss, '(c)')

    # --- (d) Test MSE bar ---
    ax_bar = fig.add_subplot(gs_bot_left[1])
    bar_names = [n for n in BAR_ORDER if f"{n}_test_loss" in d.files]
    means = [d[f"{n}_test_loss"].mean() for n in bar_names]
    stds = [d[f"{n}_test_loss"].std() for n in bar_names]
    cols = [PLOT_COLORS.get(n, 'gray') for n in bar_names]
    ax_bar.bar(range(len(bar_names)), means, yerr=stds, capsize=3,
               color=cols, edgecolor='black', linewidth=0.3)
    ax_bar.set_xticks(range(len(bar_names)))
    short_names = []
    for n in bar_names:
        dn = _label(n)
        sn = dn.replace('ρ+WD(', 'ρ+WD\n(')
        if sn.startswith('WD '):
            sn = sn.replace('WD ', 'WD\n')
        short_names.append(sn)
    ax_bar.set_xticklabels(short_names, fontsize=6)
    ax_bar.set_ylabel('Test MSE')
    if all(m > 0 for m in means):
        ax_bar.set_yscale('log')
    add_panel_label(ax_bar, '(d)')

    # --- (e) ρ evolution ---
    ax_rho = fig.add_subplot(gs_bot_outer[1])
    rho_clip_max = RHO_IDEAL * 3
    for nm in PLOT_ORDER:
        epoch_key = f"{nm}_history_s0_epochs"
        if epoch_key not in d.files:
            continue
        eps = d[epoch_key]
        rho_curves = []
        for si in range(N_SEEDS):
            rho_key = f"{nm}_history_s{si}_theta_min"
            if rho_key in d.files:
                rho_curves.append(d[rho_key])
        if not rho_curves:
            continue
        min_len = min(len(c) for c in rho_curves)
        stacked = np.array([c[:min_len] for c in rho_curves])
        mean_rho = np.clip(stacked.mean(axis=0), 0, rho_clip_max)
        ax_rho.plot(eps[:min_len], mean_rho, '-', color=PLOT_COLORS.get(nm),
                    linewidth=1.0, label=_label(nm))
    ax_rho.axhline(y=RHO_IDEAL, color='red', linestyle=':', linewidth=1.3,
                   label=f'$\\rho_{{ideal}}$={RHO_IDEAL:.3f}')
    ax_rho.set_xlabel('Epoch')
    ax_rho.set_ylabel(r'$\rho_{\min}$')
    ax_rho.set_ylim(0.9, rho_clip_max + 0.2)
    ax_rho.legend(fontsize=5.5, ncol=2, loc='upper right', framealpha=0.85)
    add_panel_label(ax_rho, '(e)')

    save_figure(fig, str(OUT_DIR / "fig13_rho_wd"), formats=("pdf", "png"))
    plt.close(fig)
    print("  fig13_rho_wd saved (PDF + PNG)")
    print("Done.")


if __name__ == "__main__":
    main()
