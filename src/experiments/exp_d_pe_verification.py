"""
Experiment D: MLP + Fourier Position Encoding — 验证 ρ_eff

论文位置: §4.1-4.2 "ρ as a Diagnostic Tool for Spectral Bias"

核心假设:
  Fourier PE 将激活函数的有效复平面奇点拉近实轴:
    B_eff ≈ B_σ / max_x |g_l'(x)|
    ρ_eff = B_eff + √(1 + B_eff²)
  当 PE 频率层数 m 增大时, ω_max ↑ → max|g_l'| ↑ → B_eff ↓ → ρ_eff → 1
  → H 矩阵对角斜率趋向 0 → 频谱偏好消失

实验设计:
  - FourierPEMLP(m=0,1,2,4,8) × Runge-0.2 × 5 seeds (主实验)
  - FourierPEMLP(m=0,4,8) × Runge-0.5 × 2 seeds (验证)
  - SirenMLP(ω₀=30) × Runge-0.2 × 5 seeds (经验参照)

输出:
  results/exp_d/figures/ — 7 张论文图 (PNG + PDF)
  results/exp_d/data/    — 数值结果 (.npz + summary.json)
"""

import sys
import json
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.models import SingleMLP, FourierPEMLP, SirenMLP
from utils.analysis import get_chebyshev_coeffs, compute_theta_from_weights
from utils.config import SEEDS, TARGET_FUNCTIONS, ACTIVATION_B, generate_chebyshev_points, set_seed
from utils.plotting import setup_plot_style, COLORS, save_figure

# ============================================================
# Configuration
# ============================================================

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "exp_d"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"
for d in [RESULT_DIR, FIGURE_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

K_MAX = 50
HIDDEN_SIZE = 128
LR = 1e-4
N_TRAIN = 2000
EPOCHS = 15000
DTYPE = torch.float64
B_TANH = ACTIVATION_B["tanh"]  # π/2 ≈ 1.5708

PE_M_VALUES = [0, 1, 2, 4, 8]
SIREN_OMEGA0 = 30.0
CHECKPOINTS = [0, 500, 2000, 5000, 10000, 15000]

MAIN_TARGET = "runge_0.2"
VALIDATION_TARGET = "runge_0.5"
VALIDATION_M_VALUES = [0, 4, 8]
VALIDATION_SEEDS = SEEDS[:2]


def get_n_cheb(m):
    """根据 PE 频率层数选择切比雪夫采样点数。

    m 越大 → 模型输出频率越高 → 需要更多采样点避免 aliasing。

    Args:
        m: int, PE 频率层数

    Returns:
        int, 切比雪夫点数 N_CHEB
    """
    if m <= 4:
        return 200
    return 500


# ============================================================
# 切比雪夫系数计算（可微分版本，复用 core_exp_a）
# ============================================================

def _chebyshev_coeff_k(y, k, N):
    """从网络输出中计算第 k 个切比雪夫系数（可微分，用于反向传播构造 Jacobian）。

    公式: c_k = (2/(N-1)) · Σ'' y_j · cos(πkj/(N-1))
    其中 '' 表示首尾项减半。

    Args:
        y: torch.Tensor, shape=(N,), float64
           网络在 N 个切比雪夫极值点上的输出值
        k: int, 频率索引 (0 ≤ k < K_MAX)
        N: int, 切比雪夫点数

    Returns:
        torch.Tensor, shape=(), 标量, float64
            第 k 个切比雪夫系数（保留计算图，可 backward）
    """
    j = torch.arange(N, dtype=DTYPE, device=y.device)
    w = torch.cos(torch.pi * k * j / (N - 1)).clone()
    w[0] /= 2
    w[-1] /= 2
    c = (2.0 / (N - 1)) * torch.dot(y, w)
    if k == 0 or k == N - 1:
        c = c / 2
    return c


# ============================================================
# GFS Jacobian（广义傅里叶级数的雅可比矩阵）
# ============================================================

def compute_gfs_jacobian(model, x_cheb, K):
    """计算 GFS Jacobian 矩阵 J，其中 J[k,j] = ∂c_k/∂θ_j。

    适用于任意将 (N,1) 映射到 (N,1) 的模型（SingleMLP, FourierPEMLP, SirenMLP）。

    Args:
        model: nn.Module, 任意模型
               FourierPEMLP: 参数数 = (2m+1)*H + H + H + 1
               SirenMLP: 参数数 = H + H + H + 1 = 385
        x_cheb: torch.Tensor, shape=(N, 1), float64
                N 个切比雪夫极值点
        K: int, 分析的频率分量数 (K_MAX=50)

    Returns:
        J: np.ndarray, shape=(K, num_params), float64
           J[k, j] = ∂c_k/∂θ_j
    """
    N = x_cheb.shape[0]
    params = list(model.parameters())
    num_params = sum(p.numel() for p in params)
    J = np.zeros((K, num_params))

    for k in range(K):
        model.zero_grad()
        y = model(x_cheb).squeeze()  # (N,)
        c_k = _chebyshev_coeff_k(y, k, N)  # scalar
        c_k.backward()

        idx = 0
        for p in params:
            n = p.numel()
            if p.grad is not None:
                J[k, idx:idx + n] = p.grad.detach().cpu().numpy().flatten()
            idx += n

    return J


def compute_H(J):
    """从 Jacobian 构造 H 矩阵并求特征值。

    H = J · J^T，H[k][k'] 表示频率 k 和 k' 的耦合强度。

    Args:
        J: np.ndarray, shape=(K, num_params)

    Returns:
        H: np.ndarray, shape=(K, K)
        eigs: np.ndarray, shape=(K,), 特征值从大到小排列
    """
    H = J @ J.T
    eigs = np.linalg.eigvalsh(H)[::-1]
    return H, eigs


def fit_slope(values, k_start=1, k_end=None):
    """对 ln(values) vs k 做线性回归，测量衰减斜率。

    Args:
        values: np.ndarray, shape=(K,), 正数数组
        k_start: int, 拟合起点
        k_end: int or None, 拟合终点

    Returns:
        slope: float, 回归斜率（负数 = 衰减）
        intercept: float
        r_squared: float, 拟合优度
    """
    K = len(values)
    if k_end is None:
        k_end = K
    safe = np.clip(values, 1e-300, None)
    lv = np.log(safe)
    ks = np.arange(K, dtype=float)
    mask = (ks >= k_start) & (ks < k_end) & np.isfinite(lv)
    if mask.sum() < 3:
        return 0.0, 0.0, 0.0
    X = ks[mask].reshape(-1, 1)
    y = lv[mask]
    reg = LinearRegression().fit(X, y)
    return reg.coef_[0], reg.intercept_, reg.score(X, y)


def adaptive_fit(values, starts=(1, 2, 3, 4, 5), min_end=15, max_end=45):
    """自动寻找最佳回归窗口（选 R² 最高的区间）。

    Args:
        values: np.ndarray, shape=(K,)
        starts: tuple, 候选起始点
        min_end: int, 终点最小值
        max_end: int, 终点最大值

    Returns:
        (slope, intercept, r2, best_start, best_end): tuple
    """
    K = len(values)
    max_end = min(max_end, K)
    best = (0.0, 0.0, -1.0, 1, max_end)
    for s in starts:
        for e in range(min_end, max_end + 1):
            if e - s < 8:
                continue
            sl, ic, r2 = fit_slope(values, s, e)
            if r2 > best[2]:
                best = (sl, ic, r2, s, e)
    return best


# ============================================================
# ρ_eff 计算（四种方式）
# ============================================================

def compute_rho_eff_simple(m):
    """理论简化预测（趋势参考，假设权重 O(1)）。

    公式: ρ_eff ≈ 1 + 1/2^{m+1}
    当 m=0: 无意义（应使用标准 Θ 公式），返回 None

    Args:
        m: int, PE 频率层数

    Returns:
        float or None
    """
    if m == 0:
        return None
    return 1.0 + 1.0 / (2 ** (m + 1))


def compute_rho_eff_from_weights_ub(model, B_sigma=B_TANH):
    """从权重计算 ρ_eff（upper bound 版本，用三角不等式）。

    对 FourierPEMLP 第 l 个神经元:
        max|g_l'(x)| ≤ |w_{l,0}| + Σᵢ ωᵢ √(w²_{l,sin_i} + w²_{l,cos_i})
        (第一项 |w_{l,0}| 对应 raw x 的导数贡献)
        B_eff_l = B_σ / max|g_l'|
        ρ_eff_l = B_eff_l + √(1 + B_eff_l²)
        ρ_eff = min_l(ρ_eff_l)

    对 m=0 (等价于 SingleMLP): 退化为标准 Θ 公式。
    对 SirenMLP: 不适用（返回 None）。

    Args:
        model: FourierPEMLP 实例
        B_sigma: float, 激活函数奇点距离 (tanh: π/2)

    Returns:
        rho_eff_min: float, 网络的有效 ρ (所有神经元中最小的)
        rho_eff_all: np.ndarray, shape=(H,), 每个神经元的 ρ_eff
    """
    if not isinstance(model, FourierPEMLP):
        return None, None

    m = model.pe_freqs
    first_layer = model.net[0]
    W = first_layer.weight.detach().cpu().numpy()  # shape: (H, 2m+1)

    if m == 0:
        # 退化为标准 Θ 公式: w 只有一列
        w_abs = np.abs(W[:, 0])  # (H,)
        w_abs = np.maximum(w_abs, 1e-10)
        ratio = B_sigma / w_abs
        rho_all = ratio + np.sqrt(1 + ratio ** 2)
        return float(np.min(rho_all)), rho_all

    freqs = model.freqs.cpu().numpy()  # (m,)

    # W 列布局: [raw_x(1), sin_1(1), cos_1(1), sin_2(1), cos_2(1), ...]
    # W[:, 0] = raw x 的权重
    # W[:, 1::2] = sin 权重 (m 个)
    # W[:, 2::2] = cos 权重 (m 个)
    w_raw = np.abs(W[:, 0])  # (H,) raw x 的权重贡献
    w_sin = W[:, 1::2]  # (H, m)
    w_cos = W[:, 2::2]  # (H, m)
    amplitudes = np.sqrt(w_sin ** 2 + w_cos ** 2)  # (H, m)

    # max|g_l'(x)| ≤ |w_raw| + Σᵢ ωᵢ · amplitude_i
    # freqs: (m,), amplitudes: (H, m) → sum: (H,)
    max_g_prime_ub = w_raw + np.sum(freqs[np.newaxis, :] * amplitudes, axis=1)  # (H,)
    max_g_prime_ub = np.maximum(max_g_prime_ub, 1e-10)

    B_eff = B_sigma / max_g_prime_ub  # (H,)
    rho_all = B_eff + np.sqrt(1 + B_eff ** 2)  # (H,)
    return float(np.min(rho_all)), rho_all


def compute_rho_eff_from_weights_exact(model, B_sigma=B_TANH, n_eval=2000):
    """从权重计算 ρ_eff（精确版本，数值求 max|g_l'(x)|）。

    在 n_eval 个均匀点上评估 |g_l'(x)|，取最大值（不依赖三角不等式）。

    Args:
        model: FourierPEMLP 实例
        B_sigma: float, 激活函数奇点距离
        n_eval: int, 数值评估点数

    Returns:
        rho_eff_min: float
        rho_eff_all: np.ndarray, shape=(H,)
    """
    if not isinstance(model, FourierPEMLP):
        return None, None

    m = model.pe_freqs
    first_layer = model.net[0]
    W = first_layer.weight.detach().cpu().numpy()  # (H, 2m+1)

    if m == 0:
        w_abs = np.abs(W[:, 0])
        w_abs = np.maximum(w_abs, 1e-10)
        ratio = B_sigma / w_abs
        rho_all = ratio + np.sqrt(1 + ratio ** 2)
        return float(np.min(rho_all)), rho_all

    freqs = model.freqs.cpu().numpy()  # (m,)
    x_eval = np.linspace(-1, 1, n_eval)  # (n_eval,)

    # 计算 g_l'(x) = w_{raw} + Σᵢ ωᵢ [w_{sin,i} cos(ωᵢx) - w_{cos,i} sin(ωᵢx)]
    w_raw = W[:, 0]  # (H,)
    w_sin = W[:, 1::2]  # (H, m)
    w_cos = W[:, 2::2]  # (H, m)

    # freq_x: (n_eval, m) = x_eval(n_eval,1) × freqs(m,)
    freq_x = x_eval[:, np.newaxis] * freqs[np.newaxis, :]  # (n_eval, m)
    cos_fx = np.cos(freq_x)  # (n_eval, m)
    sin_fx = np.sin(freq_x)  # (n_eval, m)

    # g_l'(x) 对每个神经元 l:
    # = w_raw[l] + Σᵢ ωᵢ (w_sin[l,i] cos(ωᵢx) - w_cos[l,i] sin(ωᵢx))
    # 用矩阵运算:
    # contrib[x, l] = Σᵢ ωᵢ (w_sin[l,i] cos_fx[x,i] - w_cos[l,i] sin_fx[x,i])
    # = Σᵢ (ωᵢ·w_sin[l,i]) cos_fx[x,i] - Σᵢ (ωᵢ·w_cos[l,i]) sin_fx[x,i]

    # (m,) * (H, m) → (H, m), 然后 cos_fx(n_eval, m) @ (H, m).T → (n_eval, H)
    freq_w_sin = freqs[np.newaxis, :] * w_sin  # (H, m)
    freq_w_cos = freqs[np.newaxis, :] * w_cos  # (H, m)

    # g_prime[x, l] = w_raw[l] + cos_fx[x,:] @ freq_w_sin[l,:] - sin_fx[x,:] @ freq_w_cos[l,:]
    g_prime = (w_raw[np.newaxis, :]  # (1, H)
               + cos_fx @ freq_w_sin.T  # (n_eval, H)
               - sin_fx @ freq_w_cos.T)  # (n_eval, H)

    max_g_prime = np.max(np.abs(g_prime), axis=0)  # (H,)
    max_g_prime = np.maximum(max_g_prime, 1e-10)

    B_eff = B_sigma / max_g_prime  # (H,)
    rho_all = B_eff + np.sqrt(1 + B_eff ** 2)  # (H,)
    return float(np.min(rho_all)), rho_all


def compute_rho_from_H_slope(diag_slope):
    """从 H 矩阵对角斜率反推实测 ρ。

    理论: H_{kk} ~ ρ^{-2k} → ln(H_{kk}) ≈ -2ln(ρ)·k → slope = -2ln(ρ)
    → ρ = exp(-slope/2)

    Args:
        diag_slope: float, H 对角元素 ln|H_{kk}| vs k 的回归斜率（负数）

    Returns:
        float, 实测的 ρ (> 1)
    """
    if diag_slope >= 0:
        return float("inf")
    return float(np.exp(-diag_slope / 2))


# ============================================================
# 训练 + 检查点分析
# ============================================================

def create_model(model_type, m=0, hidden_size=HIDDEN_SIZE):
    """创建指定类型的模型。

    Args:
        model_type: str, "pe" 或 "siren"
        m: int, PE 频率层数 (仅 model_type="pe" 时使用)
        hidden_size: int

    Returns:
        nn.Module, 创建的模型
    """
    if model_type == "pe":
        return FourierPEMLP(pe_freqs=m, hidden_size=hidden_size)
    elif model_type == "siren":
        return SirenMLP(hidden_size=hidden_size, omega_0=SIREN_OMEGA0)
    else:
        raise ValueError(f"Unknown model_type: {model_type}")


def train_and_analyze(model_type, m, target_name, seed, checkpoints=CHECKPOINTS, epochs=EPOCHS):
    """训练模型并在检查点分析 H 矩阵。

    Args:
        model_type: str, "pe" 或 "siren"
        m: int, PE 频率层数
        target_name: str, 目标函数名 (如 "runge_0.2")
        seed: int, 随机种子
        checkpoints: list[int], 分析时间点
        epochs: int, 总训练轮数

    Returns:
        results: dict
            results[epoch] = {
                "H": np.ndarray (K, K),
                "eigenvalues": np.ndarray (K,),
                "diagonal": np.ndarray (K,),
                "coeffs": np.ndarray (N_CHEB,),
                "diag_slope": float,
                "diag_r2": float,
                "rho_measured": float,
                "rho_eff_ub": float or None,
                "rho_eff_exact": float or None,
                "loss": float,
            }
            results["losses"] = list[float]
            results["model_type"] = str
            results["m"] = int
    """
    set_seed(seed)
    device = torch.device("cpu")
    func = TARGET_FUNCTIONS[target_name]["func"]
    n_cheb = get_n_cheb(m if model_type == "pe" else 0)

    x_train = generate_chebyshev_points(N_TRAIN, device).to(DTYPE)
    y_train = torch.tensor(func(x_train.cpu().numpy()), dtype=DTYPE, device=device)
    x_cheb = generate_chebyshev_points(n_cheb, device).to(DTYPE)

    model = create_model(model_type, m).to(device).to(DTYPE)
    optim = torch.optim.Adam(model.parameters(), lr=LR)
    crit = nn.MSELoss()

    results = {"model_type": model_type, "m": m}
    losses = []
    cp_set = set(checkpoints)

    for epoch in range(epochs + 1):
        if epoch in cp_set:
            model.eval()
            with torch.enable_grad():
                J = compute_gfs_jacobian(model, x_cheb, K_MAX)
            H, eigs = compute_H(J)
            diag = np.abs(np.diag(H))

            with torch.no_grad():
                y_out = model(x_cheb).cpu().numpy().flatten()
            coeffs = get_chebyshev_coeffs(y_out)

            diag_sl, diag_ic, diag_r2, diag_s, diag_e = adaptive_fit(diag)
            rho_meas = compute_rho_from_H_slope(diag_sl)

            rho_ub_min, rho_ub_all = compute_rho_eff_from_weights_ub(model)
            rho_ex_min, rho_ex_all = compute_rho_eff_from_weights_exact(model)

            results[epoch] = dict(
                H=H, eigenvalues=eigs, diagonal=diag, coeffs=coeffs,
                diag_slope=diag_sl, diag_r2=diag_r2,
                diag_fit_range=(diag_s, diag_e),
                rho_measured=rho_meas,
                rho_eff_ub=rho_ub_min,
                rho_eff_exact=rho_ex_min,
                loss=losses[-1] if losses else None,
            )
            model.train()

        if epoch >= epochs:
            break

        optim.zero_grad()
        loss = crit(model(x_train), y_train)
        loss.backward()
        optim.step()
        losses.append(loss.item())

        if epoch % 3000 == 0:
            tag = f"PE(m={m})" if model_type == "pe" else f"SIREN(ω₀={SIREN_OMEGA0})"
            print(f"    [{tag} seed={seed}] epoch {epoch:5d}  loss={loss.item():.3e}")

    results["losses"] = losses
    return results


# ============================================================
# 保存数据
# ============================================================

def save_run(results, target_name, seed, label):
    """保存单次运行数据。

    Args:
        results: dict, train_and_analyze 的返回值
        target_name: str
        seed: int
        label: str, 如 "pe_m0", "pe_m4", "siren"
    """
    checkpoints = [k for k in results if isinstance(k, int)]
    data = dict(
        checkpoints=checkpoints,
        losses=results["losses"],
    )
    for e in checkpoints:
        r = results[e]
        data[f"ep{e}_eigs"] = r["eigenvalues"]
        data[f"ep{e}_diag"] = r["diagonal"]
        data[f"ep{e}_H"] = r["H"]
        data[f"ep{e}_coeffs"] = r["coeffs"]
        data[f"ep{e}_diag_slope"] = r["diag_slope"]
        data[f"ep{e}_rho_measured"] = r["rho_measured"]
        if r["rho_eff_ub"] is not None:
            data[f"ep{e}_rho_ub"] = r["rho_eff_ub"]
        if r["rho_eff_exact"] is not None:
            data[f"ep{e}_rho_exact"] = r["rho_eff_exact"]

    np.savez_compressed(DATA_DIR / f"{target_name}_{label}_seed{seed}.npz", **data)


# ============================================================
# 画图函数
# ============================================================

def _final_epoch(res, checkpoints=CHECKPOINTS):
    return max(e for e in checkpoints if e in res)


def plot_fig_d1_diagonal_decay(all_pe_runs, siren_runs, target_name):
    """fig_d1: H 对角衰减曲线，对比不同 m 值 + SIREN。

    每条线 = 5 seed 均值。展示 m↑ → 衰减变平。

    Args:
        all_pe_runs: dict, {m: {seed: results}}
        siren_runs: dict, {seed: results}
        target_name: str
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))
    k_arr = np.arange(K_MAX)

    color_map = {0: "#0072B2", 1: "#56B4E9", 2: "#009E73", 4: "#F0E442", 8: "#D55E00"}

    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        seeds_available = [s for s in SEEDS if s in runs]
        if not seeds_available:
            continue
        fe = _final_epoch(runs[seeds_available[0]])
        diag_matrix = np.array([np.abs(runs[s][fe]["diagonal"]) for s in seeds_available])
        mean_d = diag_matrix.mean(axis=0)
        color = color_map.get(m_val, "#999999")
        label = f"m={m_val}" if m_val > 0 else "m=0 (no PE)"
        ax.semilogy(k_arr, mean_d, "o-", markersize=2, linewidth=1.5, color=color, label=label)

    if siren_runs:
        seeds_available = [s for s in SEEDS if s in siren_runs]
        if seeds_available:
            fe = _final_epoch(siren_runs[seeds_available[0]])
            diag_matrix = np.array([np.abs(siren_runs[s][fe]["diagonal"]) for s in seeds_available])
            mean_d = diag_matrix.mean(axis=0)
            ax.semilogy(k_arr, mean_d, "s--", markersize=2, linewidth=1.5,
                         color="#CC79A7", label="SIREN (ω₀=30)")

    ax.set_xlabel("Frequency index $k$")
    ax.set_ylabel("$|H_{kk}|$")
    ax.set_title(f"H diagonal decay — {target_name}")
    ax.legend(fontsize=8, ncol=2)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig_d1_{target_name}_diagonal_decay"))
    plt.close(fig)


def plot_fig_d2_slope_vs_m(all_pe_runs, siren_runs, target_name):
    """fig_d2: H 对角斜率 vs PE 频率层数 m。

    关键结果图: 展示 m↑ → slope → 0。
    含两条理论线: simple 预测 + 从权重精确计算。

    Args:
        all_pe_runs: dict, {m: {seed: results}}
        siren_runs: dict, {seed: results}
        target_name: str
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    m_vals_plot = []
    slopes_mean = []
    slopes_std = []
    theory_simple_slopes = []
    theory_exact_slopes = []

    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        seeds_available = [s for s in SEEDS if s in runs]
        if not seeds_available:
            continue
        fe = _final_epoch(runs[seeds_available[0]])
        slopes = [runs[s][fe]["diag_slope"] for s in seeds_available]
        m_vals_plot.append(m_val)
        slopes_mean.append(np.mean(slopes))
        slopes_std.append(np.std(slopes))

        # 理论简化
        rho_s = compute_rho_eff_simple(m_val)
        if rho_s is not None:
            theory_simple_slopes.append(-2 * np.log(rho_s))
        else:
            theory_simple_slopes.append(None)

        # 从权重精确计算的 ρ → 理论斜率
        rho_exacts = [runs[s][fe].get("rho_eff_exact") for s in seeds_available]
        rho_exacts = [r for r in rho_exacts if r is not None]
        if rho_exacts:
            theory_exact_slopes.append(-2 * np.log(np.mean(rho_exacts)))
        else:
            theory_exact_slopes.append(None)

    m_arr = np.array(m_vals_plot)
    slopes_arr = np.array(slopes_mean)
    slopes_err = np.array(slopes_std)

    ax.errorbar(m_arr, slopes_arr, yerr=slopes_err, fmt="o-", color=COLORS[0],
                markersize=6, linewidth=2, capsize=3, label="Measured (from H)")

    # 理论简化线 (虚线)
    m_theory = [m_arr[i] for i in range(len(m_arr)) if theory_simple_slopes[i] is not None]
    s_theory = [theory_simple_slopes[i] for i in range(len(m_arr)) if theory_simple_slopes[i] is not None]
    if m_theory:
        ax.plot(m_theory, s_theory, "^--", color=COLORS[1], markersize=5,
                linewidth=1.5, label="Theory (simple: $-2\\ln(1+2^{-(m+1)})$)")

    # 从权重精确计算线 (点划线)
    m_exact = [m_arr[i] for i in range(len(m_arr)) if theory_exact_slopes[i] is not None]
    s_exact = [theory_exact_slopes[i] for i in range(len(m_arr)) if theory_exact_slopes[i] is not None]
    if m_exact:
        ax.plot(m_exact, s_exact, "D-.", color=COLORS[2], markersize=5,
                linewidth=1.5, label="From weights (exact $\\max|g_l'|$)")

    # SIREN 参考线
    if siren_runs:
        seeds_available = [s for s in SEEDS if s in siren_runs]
        if seeds_available:
            fe = _final_epoch(siren_runs[seeds_available[0]])
            siren_slopes = [siren_runs[s][fe]["diag_slope"] for s in seeds_available]
            ax.axhline(np.mean(siren_slopes), color="#CC79A7", linestyle=":", linewidth=1.5,
                        label=f"SIREN (ω₀=30): slope={np.mean(siren_slopes):.3f}")

    ax.axhline(0, color="gray", linewidth=0.5, linestyle="-")
    ax.set_xlabel("PE frequency bands $m$")
    ax.set_ylabel("H diagonal slope (log-linear)")
    ax.set_title(f"Spectral bias reduction via PE — {target_name}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig_d2_{target_name}_slope_vs_m"))
    plt.close(fig)


def plot_fig_d3_rho_comparison(all_pe_runs, target_name):
    """fig_d3: ρ_eff 四种计算方式对比 vs m。

    Args:
        all_pe_runs: dict, {m: {seed: results}}
        target_name: str
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    m_vals_plot = []
    rho_measured_mean, rho_measured_std = [], []
    rho_ub_mean, rho_exact_mean = [], []
    rho_simple_vals = []

    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        seeds_available = [s for s in SEEDS if s in runs]
        if not seeds_available:
            continue
        fe = _final_epoch(runs[seeds_available[0]])

        m_vals_plot.append(m_val)
        rho_m = [runs[s][fe]["rho_measured"] for s in seeds_available]
        rho_measured_mean.append(np.mean(rho_m))
        rho_measured_std.append(np.std(rho_m))

        rho_ub = [runs[s][fe]["rho_eff_ub"] for s in seeds_available if runs[s][fe]["rho_eff_ub"] is not None]
        rho_ub_mean.append(np.mean(rho_ub) if rho_ub else None)

        rho_ex = [runs[s][fe]["rho_eff_exact"] for s in seeds_available if runs[s][fe]["rho_eff_exact"] is not None]
        rho_exact_mean.append(np.mean(rho_ex) if rho_ex else None)

        rho_simple_vals.append(compute_rho_eff_simple(m_val))

    m_arr = np.array(m_vals_plot)

    ax.errorbar(m_arr, rho_measured_mean, yerr=rho_measured_std, fmt="o-",
                color=COLORS[0], markersize=6, linewidth=2, capsize=3, label="From H (measured)")

    m_ub = [m_arr[i] for i, v in enumerate(rho_ub_mean) if v is not None]
    v_ub = [v for v in rho_ub_mean if v is not None]
    if m_ub:
        ax.plot(m_ub, v_ub, "s--", color=COLORS[2], markersize=5, linewidth=1.5,
                label="From weights (upper bound)")

    m_ex = [m_arr[i] for i, v in enumerate(rho_exact_mean) if v is not None]
    v_ex = [v for v in rho_exact_mean if v is not None]
    if m_ex:
        ax.plot(m_ex, v_ex, "D-.", color=COLORS[3], markersize=5, linewidth=1.5,
                label="From weights (exact)")

    m_si = [m_arr[i] for i, v in enumerate(rho_simple_vals) if v is not None]
    v_si = [v for v in rho_simple_vals if v is not None]
    if m_si:
        ax.plot(m_si, v_si, "^:", color=COLORS[1], markersize=5, linewidth=1.5,
                label="Theory simple")

    ax.axhline(1.0, color="gray", linewidth=0.5, linestyle="-", alpha=0.5)
    ax.set_xlabel("PE frequency bands $m$")
    ax.set_ylabel("Effective $\\rho$")
    ax.set_title(f"$\\rho_{{eff}}$ comparison — {target_name}")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig_d3_{target_name}_rho_comparison"))
    plt.close(fig)


def plot_fig_d4_loss_curves(all_pe_runs, siren_runs, target_name):
    """fig_d4: 训练 loss 曲线对比。

    Args:
        all_pe_runs: dict, {m: {seed: results}}
        siren_runs: dict, {seed: results}
        target_name: str
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    color_map = {0: "#0072B2", 1: "#56B4E9", 2: "#009E73", 4: "#F0E442", 8: "#D55E00"}

    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        seeds_available = [s for s in SEEDS if s in runs]
        if not seeds_available:
            continue
        all_losses = np.array([runs[s]["losses"] for s in seeds_available])
        mean_loss = all_losses.mean(axis=0)
        color = color_map.get(m_val, "#999999")
        label = f"m={m_val}" if m_val > 0 else "m=0 (no PE)"
        ax.semilogy(mean_loss, linewidth=1.2, color=color, label=label)

    if siren_runs:
        seeds_available = [s for s in SEEDS if s in siren_runs]
        if seeds_available:
            all_losses = np.array([siren_runs[s]["losses"] for s in seeds_available])
            mean_loss = all_losses.mean(axis=0)
            ax.semilogy(mean_loss, linewidth=1.2, color="#CC79A7", linestyle="--", label="SIREN")

    ax.set_xlabel("Epoch")
    ax.set_ylabel("Training Loss (MSE)")
    ax.set_title(f"Training convergence — {target_name}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig_d4_{target_name}_loss_curves"))
    plt.close(fig)


def plot_fig_d5_rho_evolution(all_pe_runs, target_name):
    """fig_d5: ρ_eff (从权重精确计算) 随 epoch 演化。

    展示网络在训练中是否自适应调节有效带宽。

    Args:
        all_pe_runs: dict, {m: {seed: results}}
        target_name: str
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 4.5))

    color_map = {0: "#0072B2", 1: "#56B4E9", 2: "#009E73", 4: "#F0E442", 8: "#D55E00"}

    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        seeds_available = [s for s in SEEDS if s in runs]
        if not seeds_available:
            continue

        for s in seeds_available:
            res = runs[s]
            epochs_list = sorted([e for e in res if isinstance(e, int)])
            rho_vals = []
            for e in epochs_list:
                r = res[e].get("rho_eff_exact")
                rho_vals.append(r if r is not None else np.nan)
            color = color_map.get(m_val, "#999999")
            ax.plot(epochs_list, rho_vals, "-", color=color, alpha=0.3, linewidth=0.8)

        mean_rho = []
        for e in CHECKPOINTS:
            vals = [runs[s][e].get("rho_eff_exact") for s in seeds_available
                    if e in runs[s] and runs[s][e].get("rho_eff_exact") is not None]
            mean_rho.append(np.mean(vals) if vals else np.nan)
        color = color_map.get(m_val, "#999999")
        label = f"m={m_val}" if m_val > 0 else "m=0"
        ax.plot(CHECKPOINTS, mean_rho, "o-", color=color, markersize=4, linewidth=1.5, label=label)

    ax.set_xlabel("Epoch")
    ax.set_ylabel("$\\rho_{eff}$ (from weights, exact)")
    ax.set_title(f"$\\rho_{{eff}}$ evolution during training — {target_name}")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig_d5_{target_name}_rho_evolution"))
    plt.close(fig)


def plot_fig_d6_heatmap_comparison(all_pe_runs, target_name):
    """fig_d6: H 矩阵热力图对比 (m=0 vs m=8)。

    直观展示 Graded 结构的消失。

    Args:
        all_pe_runs: dict, {m: {seed: results}}
        target_name: str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))

    for idx, m_val in enumerate([0, 8]):
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        s0 = SEEDS[0] if SEEDS[0] in runs else list(runs.keys())[0]
        fe = _final_epoch(runs[s0])
        H = runs[s0][fe]["H"]
        ax = axes[idx]
        im = ax.imshow(np.log10(np.abs(H) + 1e-30), cmap="viridis", aspect="auto", origin="upper")
        plt.colorbar(im, ax=ax, label="$\\log_{10}|H_{kk'}|$")
        ax.set_xlabel("$k'$ (frequency)")
        ax.set_ylabel("$k$ (frequency)")
        title = f"m={m_val}" if m_val > 0 else "m=0 (no PE)"
        ax.set_title(f"H matrix — {title}")

    fig.suptitle(f"H matrix structure: PE effect — {target_name}", fontsize=12, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig_d6_{target_name}_heatmap_compare"))
    plt.close(fig)


def plot_fig_d7_parity(all_pe_runs, target_name):
    """fig_d7: ρ_weights vs ρ_measured parity plot。

    检验从权重计算的 ρ_eff 是否与从 H 实测的 ρ 一致。

    Args:
        all_pe_runs: dict, {m: {seed: results}}
        target_name: str
    """
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(5.5, 5))

    markers = {0: "o", 1: "v", 2: "s", 4: "D", 8: "^"}
    color_map = {0: "#0072B2", 1: "#56B4E9", 2: "#009E73", 4: "#F0E442", 8: "#D55E00"}

    all_x, all_y = [], []
    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        for s in SEEDS:
            if s not in runs:
                continue
            fe = _final_epoch(runs[s])
            rho_w = runs[s][fe].get("rho_eff_exact")
            rho_m = runs[s][fe].get("rho_measured")
            if rho_w is None or rho_m is None or rho_m > 100:
                continue
            ax.scatter(rho_w, rho_m, marker=markers.get(m_val, "o"),
                       color=color_map.get(m_val, "#999"), s=50, edgecolors="k",
                       linewidths=0.5, zorder=3)
            all_x.append(rho_w)
            all_y.append(rho_m)

    for m_val in PE_M_VALUES:
        ax.scatter([], [], marker=markers.get(m_val, "o"),
                   color=color_map.get(m_val, "#999"), s=50, edgecolors="k",
                   linewidths=0.5, label=f"m={m_val}")

    if all_x:
        lo = min(min(all_x), min(all_y)) * 0.95
        hi = max(max(all_x), max(all_y)) * 1.05
        ax.plot([lo, hi], [lo, hi], "k--", linewidth=1, alpha=0.5, label="$y=x$")

    ax.set_xlabel("$\\rho_{eff}$ from weights (exact)")
    ax.set_ylabel("$\\rho$ from H diagonal slope")
    ax.set_title("Parity: weight-based vs H-measured $\\rho$")
    ax.legend(fontsize=8)
    ax.set_aspect("equal", adjustable="datalim")
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig_d7_{target_name}_parity"))
    plt.close(fig)


# ============================================================
# Summary
# ============================================================

def print_summary(all_pe_runs, siren_runs, target_name):
    """打印实验结果汇总表。"""
    print("\n" + "=" * 90)
    print(f"SUMMARY: Exp D — {target_name}")
    print("=" * 90)
    header = f"{'Model':>15} {'Seed':>5} {'Slope':>8} {'R²':>7} {'ρ_meas':>8} {'ρ_exact':>8} {'ρ_ub':>7} {'ρ_simple':>9} {'Loss':>10}"
    print(header)
    print("-" * len(header))

    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        for s in SEEDS:
            if s not in runs:
                continue
            fe = _final_epoch(runs[s])
            d = runs[s][fe]
            rho_s = compute_rho_eff_simple(m_val)
            rho_s_str = f"{rho_s:.4f}" if rho_s is not None else "   N/A"
            rho_ub_str = f"{d['rho_eff_ub']:.4f}" if d['rho_eff_ub'] is not None else "   N/A"
            rho_ex_str = f"{d['rho_eff_exact']:.4f}" if d['rho_eff_exact'] is not None else "   N/A"
            rho_m_str = f"{d['rho_measured']:.4f}" if d['rho_measured'] < 100 else "    inf"
            loss_str = f"{d['loss']:.3e}" if d['loss'] is not None else "     N/A"
            print(f"{'PE(m='+str(m_val)+')':>15} {s:5d} {d['diag_slope']:8.4f} {d['diag_r2']:7.4f} "
                  f"{rho_m_str:>8} {rho_ex_str:>8} {rho_ub_str:>7} {rho_s_str:>9} {loss_str:>10}")

    if siren_runs:
        for s in SEEDS:
            if s not in siren_runs:
                continue
            fe = _final_epoch(siren_runs[s])
            d = siren_runs[s][fe]
            rho_m_str = f"{d['rho_measured']:.4f}" if d['rho_measured'] < 100 else "    inf"
            loss_str = f"{d['loss']:.3e}" if d['loss'] is not None else "     N/A"
            print(f"{'SIREN':>15} {s:5d} {d['diag_slope']:8.4f} {d['diag_r2']:7.4f} "
                  f"{rho_m_str:>8} {'N/A':>8} {'N/A':>7} {'N/A':>9} {loss_str:>10}")

    print("=" * 90)


def save_summary_json(all_pe_runs, siren_runs, target_name):
    """保存结构化 JSON 汇总。"""
    summary = {}
    for m_val in PE_M_VALUES:
        if m_val not in all_pe_runs:
            continue
        runs = all_pe_runs[m_val]
        entries = []
        for s in SEEDS:
            if s not in runs:
                continue
            fe = _final_epoch(runs[s])
            d = runs[s][fe]
            entries.append(dict(
                seed=s, m=m_val,
                diag_slope=float(d["diag_slope"]), diag_r2=float(d["diag_r2"]),
                rho_measured=float(d["rho_measured"]) if d["rho_measured"] < 100 else None,
                rho_eff_exact=float(d["rho_eff_exact"]) if d["rho_eff_exact"] is not None else None,
                rho_eff_ub=float(d["rho_eff_ub"]) if d["rho_eff_ub"] is not None else None,
                rho_eff_simple=compute_rho_eff_simple(m_val),
                final_loss=float(d["loss"]) if d["loss"] is not None else None,
            ))
        summary[f"pe_m{m_val}"] = entries

    if siren_runs:
        entries = []
        for s in SEEDS:
            if s not in siren_runs:
                continue
            fe = _final_epoch(siren_runs[s])
            d = siren_runs[s][fe]
            entries.append(dict(
                seed=s, model="siren",
                diag_slope=float(d["diag_slope"]), diag_r2=float(d["diag_r2"]),
                rho_measured=float(d["rho_measured"]) if d["rho_measured"] < 100 else None,
                final_loss=float(d["loss"]) if d["loss"] is not None else None,
            ))
        summary["siren"] = entries

    with open(DATA_DIR / f"summary_{target_name}.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {DATA_DIR / f'summary_{target_name}.json'}")


# ============================================================
# Smoke Test
# ============================================================

def smoke_test():
    """快速测试: 1 seed, m=0 和 m=2, 2000 epochs。"""
    print("=" * 60)
    print("SMOKE TEST: Exp D pipeline verification")
    print("=" * 60)

    seed = SEEDS[0]
    tname = "runge_1.0"

    for m_val in [0, 2]:
        print(f"\n  PE(m={m_val}), seed={seed}, 2000 epochs...")
        res = train_and_analyze("pe", m_val, tname, seed,
                                checkpoints=[0, 1000, 2000], epochs=2000)
        fe = 2000
        d = res[fe]
        print(f"    slope={d['diag_slope']:.4f}, R²={d['diag_r2']:.4f}")
        print(f"    ρ_measured={d['rho_measured']:.4f}")
        if d['rho_eff_exact'] is not None:
            print(f"    ρ_exact={d['rho_eff_exact']:.4f}")
        print(f"    loss={d['loss']:.3e}")

    print(f"\n  SIREN, seed={seed}, 2000 epochs...")
    res = train_and_analyze("siren", 0, tname, seed,
                            checkpoints=[0, 1000, 2000], epochs=2000)
    d = res[2000]
    print(f"    slope={d['diag_slope']:.4f}, R²={d['diag_r2']:.4f}")
    print(f"    ρ_measured={d['rho_measured']:.4f}")
    print(f"    loss={d['loss']:.3e}")

    print("\nSmoke test PASSED ✓")


# ============================================================
# Full Experiment
# ============================================================

def run_main_experiment():
    """运行主实验: PE(m=0..8) × Runge-0.2 × 5 seeds + SIREN × 5 seeds。"""
    t0 = time.time()
    tname = MAIN_TARGET
    print("=" * 60)
    print(f"Exp D MAIN: {tname}")
    print("=" * 60)

    all_pe_runs = {}

    for m_val in PE_M_VALUES:
        print(f"\n{'─' * 50}")
        print(f"PE(m={m_val})")
        print(f"{'─' * 50}")
        runs = {}
        for seed in SEEDS:
            print(f"  Seed {seed}:")
            res = train_and_analyze("pe", m_val, tname, seed)
            save_run(res, tname, seed, f"pe_m{m_val}")
            runs[seed] = res
        all_pe_runs[m_val] = runs

    print(f"\n{'─' * 50}")
    print("SIREN (ω₀=30)")
    print(f"{'─' * 50}")
    siren_runs = {}
    for seed in SEEDS:
        print(f"  Seed {seed}:")
        res = train_and_analyze("siren", 0, tname, seed)
        save_run(res, tname, seed, "siren")
        siren_runs[seed] = res

    # 画图
    print("\nGenerating figures...")
    plot_fig_d1_diagonal_decay(all_pe_runs, siren_runs, tname)
    plot_fig_d2_slope_vs_m(all_pe_runs, siren_runs, tname)
    plot_fig_d3_rho_comparison(all_pe_runs, tname)
    plot_fig_d4_loss_curves(all_pe_runs, siren_runs, tname)
    plot_fig_d5_rho_evolution(all_pe_runs, tname)
    plot_fig_d6_heatmap_comparison(all_pe_runs, tname)
    plot_fig_d7_parity(all_pe_runs, tname)

    # 汇总
    print_summary(all_pe_runs, siren_runs, tname)
    save_summary_json(all_pe_runs, siren_runs, tname)

    elapsed = time.time() - t0
    print(f"\nMain experiment done: {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    return all_pe_runs, siren_runs


def run_validation():
    """验证实验: PE(m=0,4,8) × Runge-0.5 × 2 seeds。"""
    t0 = time.time()
    tname = VALIDATION_TARGET
    print("\n" + "=" * 60)
    print(f"Exp D VALIDATION: {tname}")
    print("=" * 60)

    all_pe_runs = {}
    for m_val in VALIDATION_M_VALUES:
        print(f"\n  PE(m={m_val})")
        runs = {}
        for seed in VALIDATION_SEEDS:
            print(f"    Seed {seed}:")
            res = train_and_analyze("pe", m_val, tname, seed)
            save_run(res, tname, seed, f"pe_m{m_val}")
            runs[seed] = res
        all_pe_runs[m_val] = runs

    # 快速画一张斜率对比图
    plot_fig_d2_slope_vs_m(all_pe_runs, {}, tname)
    print_summary(all_pe_runs, {}, tname)
    save_summary_json(all_pe_runs, {}, tname)

    elapsed = time.time() - t0
    print(f"\nValidation done: {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    return all_pe_runs


def main():
    run_main_experiment()
    run_validation()
    print("\n" + "=" * 60)
    print("ALL DONE. Results in:", RESULT_DIR)
    print("=" * 60)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test only")
    parser.add_argument("--main-only", action="store_true", help="Skip validation")
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    elif args.main_only:
        run_main_experiment()
    else:
        main()
