from .models import SingleMLP, DoubleMLP
from .analysis import (
    get_chebyshev_coeffs,
    calculate_envelope_slope,
    complex_inference,
    get_ellipse_pts,
    compute_rho_from_slope,
    compute_theta_from_weights,
)
from .plotting import (
    setup_paper_style, plot_spectrum, plot_singularity_heatmap, plot_ellipse,
    save_figure, place_legend, add_panel_label, get_method_style,
    COLORS, METHOD_STYLE, THEORY_STYLE, MEASURED_STYLE,
    FIG_SINGLE, FIG_WIDE, FIG_DOUBLE, FIG_TRIPLE, FIG_TALL,
)
# Backward compatibility
setup_plot_style = setup_paper_style
from .config import DEFAULT_CONFIG, SEEDS, TARGET_FUNCTIONS
