"""
Publication-quality plotting for Neural Networks (Elsevier) submission.

Design principles:
- No figure suptitle (all info goes in LaTeX caption)
- Legend never obscures data (use bbox_to_anchor or best loc with framealpha)
- Font large enough for single-column print (~88mm wide)
- Consistent color/style mapping across all figures
- Colorblind-friendly palette (Wong 2011)
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib


# ==============================================================
# Color palette: colorblind-safe (Wong, Nature Methods 2011)
# ==============================================================
COLORS = {
    "blue":   "#0072B2",
    "orange": "#D55E00",
    "green":  "#009E73",
    "pink":   "#CC79A7",
    "yellow": "#E69F00",
    "cyan":   "#56B4E9",
    "black":  "#000000",
    "gray":   "#999999",
}

# Semantic mapping: same meaning = same color across all figures
METHOD_STYLE = {
    "rho_aware": {"color": COLORS["orange"], "ls": "-",  "marker": "o", "label": r"$\rho$-aware"},
    "xavier":    {"color": COLORS["blue"],   "ls": "-",  "marker": "s", "label": "Xavier"},
    "he":        {"color": COLORS["green"],  "ls": "-",  "marker": "^", "label": "He"},
    "small":     {"color": COLORS["pink"],   "ls": "-",  "marker": "d", "label": "Small(0.1)"},
    "large":     {"color": COLORS["yellow"], "ls": "-",  "marker": "v", "label": "Large(5.0)"},
    "noreg":     {"color": COLORS["gray"],   "ls": "-",  "marker": "x", "label": "NoReg"},
    "wd":        {"color": COLORS["green"],  "ls": "--", "marker": "s", "label": "WD"},
    "rho_wd":    {"color": COLORS["orange"], "ls": "-",  "marker": "o", "label": r"$\rho$+WD"},
}

# Theory vs measured
THEORY_STYLE = {"color": COLORS["orange"], "ls": "--", "lw": 2.0, "label": "Theory", "zorder": 5}
MEASURED_STYLE = {"color": COLORS["blue"], "ls": "-", "lw": 1.5, "label": "Measured", "zorder": 10}

# Figure sizes (inches) for Neural Networks single-column format
FIG_SINGLE = (3.5, 2.8)      # single small panel
FIG_WIDE = (7.0, 3.0)        # full-width, short
FIG_DOUBLE = (7.0, 2.8)      # two panels side by side
FIG_TRIPLE = (7.0, 2.5)      # three panels side by side
FIG_TALL = (7.0, 5.5)        # full-width, tall (e.g., multi-row)


def setup_paper_style():
    """Set publication-quality matplotlib defaults for Neural Networks (Elsevier).

    Call this once at the start of any plotting script.
    Designed for readability at single-column width (~88mm).

    Font hierarchy (3 tiers, serif):
        Tier 1 — Panel label: 11pt bold (set in add_panel_label)
        Tier 2 — Axis labels: 10pt
        Tier 3 — Tick labels + legend: 9pt (unified)
    """
    plt.rcParams.update({
        # Font: serif (Times New Roman)
        "font.family": "serif",
        "font.serif": ["Times New Roman", "DejaVu Serif", "Computer Modern Roman"],
        "font.size": 10,
        "mathtext.fontset": "cm",

        # Tier 2: axis labels (10pt)
        "axes.labelsize": 10,
        "axes.titlesize": 10,
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "axes.axisbelow": True,

        # Tier 3: tick labels + legend (9pt, unified)
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "xtick.major.width": 0.8,
        "ytick.major.width": 0.8,
        "xtick.direction": "in",
        "ytick.direction": "in",

        # Grid
        "grid.alpha": 0.25,
        "grid.linestyle": "--",
        "grid.linewidth": 0.5,

        # Legend (Tier 3, same as tick labels: 9pt)
        "legend.fontsize": 9,
        "legend.framealpha": 0.95,
        "legend.edgecolor": "0.8",
        "legend.borderpad": 0.4,
        "legend.handlelength": 1.8,

        # Lines
        "lines.linewidth": 1.5,
        "lines.markersize": 5,

        # Figure
        "figure.dpi": 150,
        "figure.constrained_layout.use": True,

        # Saving
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,

        # No LaTeX (faster, avoid dependency issues)
        "text.usetex": False,
    })


def get_method_style(method_name):
    """Get consistent style dict for a given method name.

    Returns a dict with keys: color, ls, marker, label.
    Falls back to gray with the method name as label.
    """
    key = method_name.lower().replace("-", "_").replace(" ", "_")
    if key in METHOD_STYLE:
        return METHOD_STYLE[key].copy()
    return {"color": COLORS["gray"], "ls": "-", "marker": "o", "label": method_name}


def place_legend(ax, loc="best", outside=False, top=False, ncol=None,
                 auto_top_threshold=4):
    """Place legend ensuring it doesn't obscure data.

    Priority: (1) empty space inside axes → (2) top of axes if overlap is unavoidable.

    Auto-top: when legend entries >= auto_top_threshold, automatically switches
    to top placement to prevent overlap (unless loc is explicitly specified as
    something other than "best").

    Args:
        ax: matplotlib Axes
        loc: standard matplotlib loc string (used when outside=False and top=False)
        outside: if True, place legend outside the axes (right side)
        top: if True, place legend at top center (above the data area)
        ncol: number of columns in legend (auto-detected if None)
        auto_top_threshold: auto-switch to top when entries >= this (default 4)
    """
    handles, labels = ax.get_legend_handles_labels()
    if not handles:
        return

    if ncol is None:
        ncol = min(len(handles), 3)

    # Auto-top: many entries are likely to overlap data inside the axes
    if not top and not outside and loc == "best" and len(handles) >= auto_top_threshold:
        top = True

    if top:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.02),
                  ncol=ncol, framealpha=0.95, borderaxespad=0, fontsize=9)
    elif outside:
        ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", borderaxespad=0)
    else:
        ax.legend(loc=loc, framealpha=0.85)


def add_panel_label(ax, label, loc="below"):
    """Add panel label like (a), (b), (c) or (a) description to subplot.

    Tier 1 font (11pt bold) — largest element in the figure.
    Default placement is BELOW the axes, centered, with visible gap from xlabel.
    Uses offset points (not axes fraction) to maintain consistent physical
    distance regardless of figure height.

    Supports both bare labels "(a)" and descriptive labels "(a) SGD residual".

    Args:
        ax: matplotlib Axes
        label: str, e.g., "(a)" or "(a) Eigenvalue decay for Runge-0.2"
        loc: "below" (default, centered under axes) or legacy "upper left"/"upper right"
    """
    if loc == "below":
        # Fixed physical offset: 35pt below axes bottom edge
        # = tick_labels(9pt) + tick_pad(2pt) + xlabel(10pt) + label_pad(4pt) + gap(6pt) + buffer(4pt)
        ax.annotate(label, xy=(0.5, 0), xycoords="axes fraction",
                    xytext=(0, -35), textcoords="offset points",
                    fontsize=11, fontweight="bold", va="top", ha="center",
                    annotation_clip=False)
    else:
        x = 0.03 if "left" in loc else 0.97
        ha = "left" if "left" in loc else "right"
        ax.text(x, 0.95, label, transform=ax.transAxes,
                fontsize=11, fontweight="bold", va="top", ha=ha)


def save_figure(fig, path, formats=("pdf",)):
    """Save figure in specified formats.

    Args:
        fig: matplotlib Figure
        path: str, base path without extension
        formats: tuple of format strings (default: pdf only for submission)
    """
    for fmt in formats:
        fig.savefig(f"{path}.{fmt}", dpi=300, bbox_inches="tight", pad_inches=0.02)
    print(f"  Saved: {path}.{{{','.join(formats)}}}")


# ==============================================================
# Domain-specific plot helpers
# ==============================================================

def plot_spectrum(ax, coeffs, label=None, color=None, slope=None, intercept=None):
    """Plot Chebyshev coefficient decay on semilogy scale."""
    k = np.arange(len(coeffs))
    ax.semilogy(k, coeffs, "o", markersize=3, color=color, alpha=0.6)

    if slope is not None and intercept is not None:
        fit_line = np.exp(-slope * k + intercept)
        rho = np.exp(slope)
        fit_label = f"{label} " + r"($\rho$" + f"={rho:.2f})" if label else r"$\rho$" + f"={rho:.2f}"
        ax.semilogy(k, fit_line, "-", color=color, label=fit_label, linewidth=1.8)
    elif label:
        ax.semilogy([], [], "o", color=color, label=label, markersize=5)

    ax.set_xlabel(r"Frequency index $k$")
    ax.set_ylabel(r"$|c_k|$")


def plot_eigenvalue_decay(ax, eigenvalues, rho_min=None, label_measured="Measured"):
    """Plot eigenvalue decay with optional theoretical bound overlay.

    Args:
        ax: matplotlib Axes
        eigenvalues: array of eigenvalues (descending order)
        rho_min: if provided, overlay theoretical bound C * rho_min^{-2k}
        label_measured: label for measured data
    """
    k = np.arange(len(eigenvalues))
    ax.semilogy(k, eigenvalues, "-", **MEASURED_STYLE, label=label_measured)

    if rho_min is not None:
        C = eigenvalues[0]
        theory = C * rho_min ** (-2 * k)
        ax.semilogy(k, theory, **THEORY_STYLE,
                    label=r"$C\,\rho_{\min}^{-2k}$" + f" ({rho_min:.2f})")

    ax.set_xlabel(r"Eigenvalue index $k$")
    ax.set_ylabel(r"$\lambda_k(H)$")


WONG_CYCLE = [
    COLORS["blue"], COLORS["orange"], COLORS["green"],
    COLORS["pink"], COLORS["yellow"], COLORS["cyan"],
    COLORS["black"], COLORS["gray"],
]


def plot_residual_curves(ax, epochs, residuals_dict, title=None):
    """Plot frequency-resolved residual decay curves.

    Uses Wong colorblind-safe discrete palette (not viridis).

    Args:
        ax: matplotlib Axes
        epochs: array of epoch numbers
        residuals_dict: dict mapping frequency k or condition label -> residual array
        title: optional subplot title (e.g., "(a) SGD")
    """
    freqs = sorted(residuals_dict.keys())

    for i, k in enumerate(freqs):
        color = WONG_CYCLE[i % len(WONG_CYCLE)]
        r = residuals_dict[k]
        valid = r > 0
        if valid.any():
            ax.plot(epochs[valid], np.log(r[valid] / r[valid][0]),
                    color=color, lw=1.5, label=f"$k={k}$" if isinstance(k, int) else str(k))

    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\ln|r_k(t)/r_k(0)|$")
    if title:
        ax.set_title(title)


def plot_singularity_heatmap(ax, X, Y, output_abs, ellipses=None, singularity_positions=None):
    """Plot singularity heatmap in the complex plane."""
    log_output = np.log10(np.clip(output_abs, 1e-10, None))
    im = ax.pcolormesh(X, Y, log_output, cmap="hot", shading="auto",
                       vmin=-1, vmax=5)
    plt.colorbar(im, ax=ax, label=r"$\log_{10}|f(z)|$")

    if ellipses:
        for ex, ey, elabel, ecolor in ellipses:
            ax.plot(ex, ey, "--", color=ecolor, linewidth=1.5, label=elabel)

    if singularity_positions:
        for sr, si in singularity_positions:
            ax.plot(sr, si, "x", color="cyan", markersize=10, markeredgewidth=2)

    ax.set_xlabel(r"$\mathrm{Re}(z)$")
    ax.set_ylabel(r"$\mathrm{Im}(z)$")
    ax.set_aspect("equal")


def plot_ellipse(ax, rho, label=None, color=None, linestyle="--"):
    """Add a Bernstein ellipse to an existing axes."""
    theta = np.linspace(0, 2 * np.pi, 200)
    a = (rho + 1 / rho) / 2
    b = (rho - 1 / rho) / 2
    x = a * np.cos(theta)
    y = b * np.sin(theta)
    ax.plot(x, y, linestyle, color=color, linewidth=1.5, label=label)
