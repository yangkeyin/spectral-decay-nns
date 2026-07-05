"""
Replot Fig 19/20 (fig14/fig14b): 2D INR visual comparison.

Layout: 1×4 single row per target
  Col 1: Ground truth
  Col 2-4: Error maps |pred - GT| for each method

Data source: results/exp_2d_inr/data/

Usage:
    cd NN-Complex-Singularity
    .conda/bin/python scripts/replot_fig14_2d_inr.py
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from utils.plotting import setup_paper_style, save_figure, add_panel_label

DATA_DIR = ROOT / "results" / "exp_2d_inr" / "data"
OUT_DIR = ROOT / "docs" / "thesis" / "小论文撰写" / "figures"

SEEDS = [42, 123, 456, 789, 1024]
SEED_REPR = 42

TARGETS_FIG = [
    ("runge2d_0.3", "fig14_2d_inr_r03"),
    ("runge2d_0.5", "fig14b_2d_inr_r05"),
]

METHODS = [
    ("rho_aware", r"$\rho$-aware"),
    ("xavier", "Xavier"),
    ("small_0.1", "Small(0.1)"),
]


def load_data(target_name, method_name, seed):
    f = DATA_DIR / f"{target_name}_{method_name}_seed{seed}.npz"
    if not f.exists():
        return None
    d = np.load(f)
    result = {}
    for k in d.files:
        result[k] = d[k]
    return result


def main():
    print("=" * 60)
    print("  Replot fig14: 2D INR (2×4 merged layout)")
    print("=" * 60)

    setup_paper_style()
    plt.rcParams["figure.constrained_layout.use"] = False

    all_rows = []
    for target_name, _ in TARGETS_FIG:
        gt_data = load_data(target_name, METHODS[0][0], SEED_REPR)
        if gt_data is None or "target_image" not in gt_data:
            print(f"  SKIP {target_name}: no data")
            continue
        gt_img = gt_data["target_image"]

        method_preds, method_labels, method_psnrs = [], [], []
        for mname, mlabel in METHODS:
            d = load_data(target_name, mname, SEED_REPR)
            if d is None or "final_pred_2d" not in d:
                continue
            method_preds.append(d["final_pred_2d"])
            method_labels.append(mlabel)
            method_psnrs.append(float(d["final_psnr"][0]) if "final_psnr" in d else 0.0)

        if method_preds:
            all_rows.append((target_name, gt_img, method_preds, method_labels, method_psnrs))

    if len(all_rows) < 2:
        print("  ERROR: need 2 rows of data")
        return

    fig, axes = plt.subplots(2, 4, figsize=(12.0, 6.4))
    fig.subplots_adjust(hspace=0.50, wspace=0.08, left=0.05, right=0.93,
                        top=0.93, bottom=0.10)

    for row, (target_name, gt_img, method_preds, method_labels, method_psnrs) in enumerate(all_rows):
        ax_gt = axes[row, 0]
        im_gt = ax_gt.imshow(gt_img, cmap="viridis", extent=[-1, 1, -1, 1], origin="lower")
        ax_gt.set_xlabel("$x$")
        ax_gt.set_ylabel("$y$")
        panel_id = chr(ord('a') + row * 4)
        add_panel_label(ax_gt, f"({panel_id})")
        cbar_gt = fig.colorbar(im_gt, ax=ax_gt, shrink=0.85, pad=0.02)
        cbar_gt.ax.tick_params(labelsize=8)

        vmax_err = max(np.abs(p - gt_img).max() for p in method_preds)

        for i, (pred, label, psnr) in enumerate(zip(method_preds, method_labels, method_psnrs)):
            ax = axes[row, i + 1]
            err = np.abs(pred - gt_img)
            im = ax.imshow(err, cmap="hot", extent=[-1, 1, -1, 1], origin="lower",
                           vmin=0, vmax=vmax_err)
            ax.set_xlabel("$x$")
            ax.set_yticklabels([])

            panel_id = chr(ord('a') + row * 4 + i + 1)
            add_panel_label(ax, f"({panel_id}) PSNR={psnr:.1f} dB")

        cbar = fig.colorbar(im, ax=axes[row, 1:].tolist(), shrink=0.85, pad=0.02,
                            label="$|\\hat{f} - f|$")
        cbar.ax.tick_params(labelsize=8)

    save_figure(fig, str(OUT_DIR / "fig14_2d_inr"), formats=("pdf", "png"))
    plt.close(fig)
    print("  fig14_2d_inr saved (merged 2×4)")
    print("Done.")


if __name__ == "__main__":
    main()
