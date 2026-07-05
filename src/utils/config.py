"""
Default configuration for all experiments.
"""

import numpy as np

# Random seeds for reproducibility (5 seeds for each experiment)
SEEDS = [42, 123, 456, 789, 1024]

# Target functions: name -> (function, singularity_positions, rho_ideal)
TARGET_FUNCTIONS = {
    "runge_0.2": {
        "func": lambda x: 1.0 / (1.0 + 25.0 * x**2),
        "beta": 0.2,
        "singularity_imag": 0.2,  # singularities at ±0.2i
        "rho_ideal": 0.2 + np.sqrt(0.2**2 + 1),  # ≈ 1.22
        "description": "Runge function 1/(1+25x²), hard to fit",
    },
    "runge_0.5": {
        "func": lambda x: 1.0 / (1.0 + 4.0 * x**2),
        "beta": 0.5,
        "singularity_imag": 0.5,
        "rho_ideal": 0.5 + np.sqrt(0.5**2 + 1),  # ≈ 1.62
        "description": "Runge function 1/(1+4x²), medium difficulty",
    },
    "runge_1.0": {
        "func": lambda x: 1.0 / (1.0 + x**2),
        "beta": 1.0,
        "singularity_imag": 1.0,
        "rho_ideal": 1.0 + np.sqrt(1.0**2 + 1),  # ≈ 2.41
        "description": "Runge function 1/(1+x²), easy to fit",
    },
}

# Activation function singularity distances from real axis
ACTIVATION_B = {
    "tanh": np.pi / 2,     # ≈ 1.5708, singularities at ±iπ/2
    "sigmoid": np.pi,       # ≈ 3.1416, singularities at ±iπ
    "softplus_1": None,     # depends on beta, approximately ln(2)/beta
    "relu": None,           # no complex singularity (non-analytic)
}

# Default training hyperparameters
DEFAULT_CONFIG = {
    "hidden_size": 128,
    "learning_rate": 1e-4,
    "epochs": 8000,
    "train_samples": 2000,      # Chebyshev extremal points for training
    "spectrum_samples": 100,    # Chebyshev points for spectral analysis
    "optimizer": "adam",
    "loss": "mse",
    # Spectral analysis
    "n_bins": 20,
    "threshold": 1e-12,
    "start_k": 5,              # skip first few low-frequency coefficients
    # Complex plane visualization
    "grid_x_range": 1.5,
    "grid_y_range": 0.8,
    "grid_resolution": 400,
}


def generate_chebyshev_points(n, device=None):
    """Generate n Chebyshev extremal points on [-1, 1].

    x_k = cos(pi * k / (n-1)), k = 0, ..., n-1
    """
    import torch
    x = torch.cos(torch.pi * torch.linspace(0, 1, n))
    if device is not None:
        x = x.to(device)
    return x.view(-1, 1)


def set_seed(seed):
    """Set random seed for reproducibility."""
    import torch
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
