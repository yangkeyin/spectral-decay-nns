"""
Reload saved data from core_exp_a and regenerate all figures with updated style.

Usage:
    python scripts/replot_core_exp_a.py
"""
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from experiments.core_exp_a_h_matrix import (
    plot_fig1_eigenvalue_decay,
    plot_fig2_training_evolution,
    plot_fig3_diagonal_and_heatmap,
    plot_fig4_diagonal_evolution,
    plot_fig5_eig_parity,
    plot_fig6_diag_parity,
    adaptive_fit,
    SEEDS, TARGET_NAMES, K_MAX, DATA_DIR, FIGURE_DIR,
    get_checkpoints,
)


def load_run(target_name, seed):
    """Load saved .npz and reconstruct the results dict expected by plot functions."""
    path = DATA_DIR / f"{target_name}_seed{seed}.npz"
    data = np.load(path, allow_pickle=True)
    checkpoints = data["checkpoints"].tolist()

    results = {"losses": data["losses"]}
    for ep in checkpoints:
        eigs = data[f"ep{ep}_eigs"]
        diag = data[f"ep{ep}_diag"]
        H = data[f"ep{ep}_H"]
        theta = float(data[f"ep{ep}_theta"])
        coeffs = data[f"ep{ep}_coeffs"]

        theory_slope = -2.0 * np.log(theta)

        eig_sl, _, eig_r2, eig_s, eig_e = adaptive_fit(eigs)
        abs_diag = np.abs(diag)
        diag_sl, _, diag_r2, diag_s, diag_e = adaptive_fit(abs_diag)

        results[ep] = {
            "eigenvalues": eigs,
            "diagonal": diag,
            "H": H,
            "theta_min": theta,
            "coeffs": coeffs,
            "theory_slope": theory_slope,
            "eig_slope": eig_sl,
            "eig_r2": eig_r2,
            "diag_slope": diag_sl,
            "diag_r2": diag_r2,
            "loss": None,
        }
    return results


def main():
    import experiments.core_exp_a_h_matrix as mod
    original_save = mod.save_figure

    def save_with_png(fig, path, formats=("pdf",)):
        original_save(fig, path, formats=("pdf", "png"))

    mod.save_figure = save_with_png

    print("=" * 60)
    print("Replotting Core Experiment A figures with updated style")
    print("=" * 60)

    all_target_runs = {}

    for tname in TARGET_NAMES:
        cps = get_checkpoints(tname)
        runs = {}
        for seed in SEEDS:
            path = DATA_DIR / f"{tname}_seed{seed}.npz"
            if not path.exists():
                print(f"  SKIP: {path} not found")
                continue
            runs[seed] = load_run(tname, seed)
        all_target_runs[tname] = runs

        if runs:
            print(f"\n  Plotting {tname}...")
            plot_fig1_eigenvalue_decay(runs, tname, cps)
            plot_fig2_training_evolution(runs, tname, cps)
            plot_fig3_diagonal_and_heatmap(runs, tname, cps)
            plot_fig4_diagonal_evolution(runs, tname, cps)

    print("\n  Plotting parity plots...")
    plot_fig5_eig_parity(all_target_runs)
    plot_fig6_diag_parity(all_target_runs)
    print(f"\nAll figures saved to: {FIGURE_DIR}")


if __name__ == "__main__":
    main()
