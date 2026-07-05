"""
Core analysis functions for singularity experiments.

Extracted from 实验_20260123_神经网络解析区域和频谱系数的关系.ipynb
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.fftpack import dct
from sklearn.linear_model import LinearRegression


def get_chebyshev_coeffs(f_vals):
    """用 DCT-I 计算函数的切比雪夫系数 |c_k|。

    【小羊理解指南】
    给定一个函数在 N 个切比雪夫极值点上的值 f(x_0), f(x_1), ..., f(x_{N-1})，
    用离散余弦变换（DCT-I）算出它的切比雪夫展开系数：
        f(x) ≈ Σ_k  c_k · T_k(x)
    返回的是 |c_k|（绝对值），因为我们关心的是衰减速度，不是正负号。

    这里用的是 scipy 的 DCT type-I，和 core_exp_a 里手写的 _chebyshev_coeff_k
    本质上是同一个公式，只是这个更快（一次性算出所有 k 的系数）。
    但这个版本不可微分（numpy/scipy），所以不能用于反向传播。

    参数:
        f_vals: np.ndarray, shape=(N,)
                函数在 N 个切比雪夫极值点 x_j = cos(πj/(N-1)) 上的值。
                例如 N=200 时，f_vals[0] = f(1), f_vals[199] = f(-1)。

    返回:
        np.ndarray, shape=(N,)
        |c_k| 切比雪夫系数的绝对值。
        c_k[0] 是常数项（最低频），c_k[k] 是第 k 频率分量的强度。
        理论上 |c_k| ~ ρ^{-k}（指数衰减，斜率和奇点位置有关）。
    """
    N = len(f_vals)
    coeffs = dct(f_vals, type=1) / (N - 1)
    coeffs[0] /= 2
    coeffs[-1] /= 2
    return np.abs(coeffs)


def calculate_envelope_slope(coeffs, n_bins=20, threshold=1e-12, start_k=0):
    """Estimate exponential decay rate via binned envelope + log-linear regression.

    Divides the spectrum into bins, finds the local maximum in each bin (envelope),
    and fits ln|c_k| ~ -slope * k + intercept.

    Args:
        coeffs: np.ndarray, shape (N,), absolute Chebyshev coefficients |c_k|
        n_bins: int, number of bins for envelope extraction
        threshold: float, coefficients below this are filtered out
        start_k: int, start fitting from this frequency index

    Returns:
        slope: float, the decay rate (-ln(rho)), where rho is the Bernstein ellipse parameter
        intercept: float, the intercept of the log-linear fit
    """
    degrees = np.arange(len(coeffs))

    valid_mask = (degrees >= start_k) & (coeffs > threshold)

    if np.sum(valid_mask) < 2:
        return 0.0, 0.0

    valid_coeffs = np.log(coeffs[valid_mask])
    valid_degrees = degrees[valid_mask]

    bins = np.linspace(valid_degrees.min(), valid_degrees.max(), n_bins + 1)
    which_bin = np.digitize(valid_degrees, bins)

    peak_x = []
    peak_y = []

    for i in range(1, n_bins + 1):
        mask = which_bin == i
        if np.any(mask):
            existing_peaks = valid_coeffs[mask]
            peak_idx = np.argmax(existing_peaks)
            peak_x.append(valid_degrees[mask][peak_idx])
            peak_y.append(existing_peaks[peak_idx])

    peak_x = np.array(peak_x).reshape(-1, 1)
    peak_y = np.array(peak_y)

    if len(peak_x) > 1:
        reg = LinearRegression()
        reg.fit(peak_x, peak_y)
        slope = -reg.coef_[0]
        intercept = reg.intercept_
    else:
        slope, intercept = 0.0, 0.0

    return slope, intercept


def compute_rho_from_slope(slope):
    """Convert decay slope to Bernstein ellipse parameter rho.

    slope = ln(rho), so rho = exp(slope)
    Note: slope from calculate_envelope_slope is already positive.
    """
    return np.exp(slope)


def get_ellipse_pts(rho, n_pts=200):
    """Compute Bernstein ellipse E_rho coordinates.

    The Bernstein ellipse with parameter rho has foci at +-1,
    semi-major axis a = (rho + 1/rho)/2, semi-minor axis b = (rho - 1/rho)/2.

    z = 0.5 * (rho * exp(i*theta) + (1/rho) * exp(-i*theta))

    Args:
        rho: float, Bernstein ellipse parameter (rho > 1)
        n_pts: int, number of points on the ellipse

    Returns:
        x: np.ndarray, real parts (x-coordinates)
        y: np.ndarray, imaginary parts (y-coordinates)
        b: float, semi-minor axis length
    """
    theta = np.linspace(0, 2 * np.pi, n_pts)
    z = 0.5 * (rho * np.exp(1j * theta) + (1 / rho) * np.exp(-1j * theta))
    b = 0.5 * (rho - 1 / rho)
    return z.real, z.imag, b


def complex_inference(model, complex_grid, device=None):
    """Forward pass with complex inputs to detect singularities.

    Converts model weights to complex64 and evaluates the network
    on a complex-valued grid. Large |output| values indicate proximity to singularities.

    Args:
        model: nn.Module, the MLP model (must use nn.Sequential with Linear+Tanh layers)
        complex_grid: np.ndarray, 2D complex grid (X + 1j*Y)
        device: torch.device, computation device (default: same as model)

    Returns:
        np.ndarray, |f(z)| values, same shape as complex_grid
    """
    if device is None:
        device = next(model.parameters()).device

    z = torch.tensor(complex_grid, dtype=torch.complex64).to(device)
    layers = list(model.net.children())
    curr = z.unsqueeze(-1)

    for layer in layers:
        if isinstance(layer, nn.Linear):
            W = layer.weight.to(torch.complex64)
            b = layer.bias.to(torch.complex64)
            curr = torch.matmul(curr, W.t()) + b
        elif isinstance(layer, (nn.Tanh, nn.Sigmoid)):
            curr = torch.tanh(curr) if isinstance(layer, nn.Tanh) else torch.sigmoid(curr)
        elif isinstance(layer, nn.Softplus):
            # Softplus: log(1 + exp(beta*z)) / beta — complex extension
            beta = layer.beta
            curr = torch.log(1 + torch.exp(beta * curr)) / beta
        elif isinstance(layer, nn.ReLU):
            # ReLU has no smooth complex extension; use real part for visualization
            curr = torch.clamp(curr.real, min=0).to(torch.complex64)

    return torch.abs(curr).squeeze().detach().cpu().numpy()


def compute_theta_from_weights(model, activation_B):
    """从单隐藏层 MLP 的权重计算理论 Θ（Bernstein 椭圆参数）。

    【小羊理解指南】
    这是把"网络参数"和"复分析理论"连接起来的关键公式。

    回顾：tanh(z) 在复平面上的奇点是 z = ±iπ/2（到实轴距离 B = π/2）。
    但网络里的激活是 tanh(w_l · x + b_l)，做变量替换后，
    关于 x 的奇点变成 x = (±iπ/2 - b_l) / w_l，到实轴距离 = B/|w_l|。

    对应的 Bernstein 椭圆参数：
        Θ_l = B/|w_l| + √(1 + (B/|w_l|)²)

    |w_l| 越大 → B/|w_l| 越小 → Θ_l 越小 → 那个神经元的奇点越近 → 衰减越快。
    整个网络的 Θ_min 由"最大的 |w_l|"决定（它对应最近的奇点）。

    参数:
        model:        SingleMLP 模型
        activation_B: float, 激活函数的奇点到实轴的距离
                      tanh → B = π/2 ≈ 1.5708
                      sigmoid → B = π ≈ 3.1416

    返回:
        theta_min:  float
                    所有神经元中最小的 Θ —— 决定了 H 矩阵特征值的衰减率
                    理论预测：λ_k(H) ≤ C · Θ_min^{-2k}
        theta_all:  np.ndarray, shape=(H,), 例如 (128,)
                    每个隐藏神经元的 Θ_l 值
    """
    # 提取第一层权重 w_l，shape=(128,1) → flatten → (128,)
    # 这些 w_l 就是每个神经元的输入权重
    first_layer = list(model.net.children())[0]
    w = first_layer.weight.detach().cpu().numpy().flatten()  # shape: (128,)
    w_abs = np.abs(w)  # 取绝对值

    w_abs = np.maximum(w_abs, 1e-10)  # 防止除零

    # Θ_l = B/|w_l| + √(1 + (B/|w_l|)²)
    # 这个公式来自 Bernstein 椭圆的参数化：
    # 如果函数在复平面上离实轴距离 d 处有奇点，
    # 对应的 Bernstein 椭圆参数 ρ = d + √(1 + d²)
    ratio = activation_B / w_abs               # B/|w_l|, shape: (128,)
    theta_all = ratio + np.sqrt(1 + ratio**2)  # shape: (128,)
    theta_min = np.min(theta_all)              # 标量：最小的 Θ

    return theta_min, theta_all


def make_complex_grid(x_range=1.5, y_range=0.8, resolution=400):
    """Create a complex-valued grid for singularity heatmaps.

    Args:
        x_range: float, grid extends from -x_range to +x_range on real axis
        y_range: float, grid extends from -y_range to +y_range on imaginary axis
        resolution: int, number of grid points per axis

    Returns:
        complex_grid: np.ndarray, shape (resolution, resolution), complex values
        X: np.ndarray, real part meshgrid
        Y: np.ndarray, imaginary part meshgrid
    """
    X, Y = np.meshgrid(
        np.linspace(-x_range, x_range, resolution),
        np.linspace(-y_range, y_range, resolution),
    )
    return X + 1j * Y, X, Y
