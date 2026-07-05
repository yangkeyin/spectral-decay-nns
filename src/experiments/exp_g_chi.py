"""
Exp G (Chi): ρ-aware 初始化 — 统一使用 chi 分布公式确定最优初始化方差

★ 与 exp_g_rho_aware_init.py 的区别：
  唯一修改：ρ-aware 的 init_std 计算统一使用 chi 分布期望公式
    σ = |w|_opt / μ_n, μ_n = √2 · Γ((n+1)/2) / Γ(n/2)
  对 n=1 (1D 输入): μ_1 = √(2/π) ≈ 0.7979
    → σ = |w|_opt / √(2/π) ≈ 1.2533 · |w|_opt
  确保 E[|w|] = |w|_opt 精确匹配，而非旧版的 E[|w|] ≈ 0.798 · |w|_opt

★ 新增内容：
  - 测试集评估 (500 个均匀等距点)
  - Fig 6: Final test loss 柱状图
  - Fig 7: Test loss 收敛曲线

★ 不变部分：
  - 模型架构、训练超参、seeds、对比方法 (Xavier/He/Small/Large) 完全不变
  - Fig 1-5 格式和布局完全不变

★ 对比方案（5 种初始化 × 3 目标 × 5 seeds = 75 runs）：
  | 方法       | init_std                       | 来源         |
  |-----------|-------------------------------|-------------|
  | ρ-aware   | 从 ρ_ideal 反推 (chi 分布校正)  | 我们的方法    |
  | Xavier    | xavier_normal_(gain=5/3)       | tanh 推荐    |
  | He        | kaiming_normal_(fan_in)        | ReLU 推荐    |
  | Small     | 0.1                           | 保守初始化    |
  | Large     | 5.0                           | 激进初始化    |

Output:
  results/exp_g_chi/figures/  — publication-quality figures (PNG + PDF)
  results/exp_g_chi/data/     — numerical results (.npz, .json)
"""

import sys
import json
import math
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.models import SingleMLP
from utils.analysis import (
    get_chebyshev_coeffs, calculate_envelope_slope,
    compute_rho_from_slope, compute_theta_from_weights,
)
from utils.config import SEEDS, TARGET_FUNCTIONS, ACTIVATION_B, set_seed
from utils.plotting import setup_plot_style, COLORS, save_figure

# ============================================================
# Configuration
# ============================================================

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "exp_g_chi"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"
for d in [RESULT_DIR, FIGURE_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

HIDDEN_SIZE = 128
N_TRAIN = 2000          # 切比雪夫训练点
N_TEST = 500            # 均匀等距测试点
N_CHEB_TARGET = 1000    # 高精度目标系数
N_CHEB_EVAL = 200       # 频谱分析评估点
K_MAX = 50              # 最大频率
DTYPE = torch.float64
RECORD_INTERVAL = 50    # 每 50 epoch 记录
EPOCHS = 15000
LR = 1e-4

B_TANH = ACTIVATION_B["tanh"]  # π/2 ≈ 1.5708

TARGET_NAMES = ["runge_0.2", "runge_0.5", "runge_1.0"]

HIGH_FREQ_KS = [10, 20, 30]

CONV_THRESHOLDS = [1e-3, 1e-4]


# ============================================================
# ρ-aware init 核心公式（chi 分布统一版）
# ============================================================

def compute_rho_aware_init_std(rho_ideal, B=B_TANH, n_input=1):
    """从 ρ_ideal 反推最优 init_std，使用 chi 分布期望匹配。

    统一公式（论文 §4.2.1 Eq. rayleigh_init）：
      σ = |w|_opt / μ_n
      μ_n = √2 · Γ((n+1)/2) / Γ(n/2)

    对 n=1: μ_1 = √(2/π) ≈ 0.7979, σ ≈ 1.2533 · |w|_opt
    确保 E[|w|] = |w|_opt

    Args:
        rho_ideal: float, 目标函数的理论 Bernstein 椭圆参数
        B:         float, 激活函数奇点到实轴距离 (tanh: π/2)
        n_input:   int, 输入维度 (本实验为 1)

    Returns:
        init_std:  float, 推荐的元素标准差 (σ)
        w_optimal: float, 理论最优 |w| 值
        r_value:   float, B/|w|_optimal
        mu_n:      float, chi 分布期望系数
    """
    r = (rho_ideal**2 - 1) / (2 * rho_ideal)
    w_optimal = B / r
    mu_n = math.sqrt(2) * math.gamma((n_input + 1) / 2) / math.gamma(n_input / 2)
    init_std = w_optimal / mu_n
    return init_std, w_optimal, r, mu_n


# ============================================================
# 初始化方法定义
# ============================================================

def get_init_configs(target_name):
    """获取给定目标函数的所有初始化方法配置。

    Args:
        target_name: str, 如 "runge_0.2"

    Returns:
        list of dict, 每个 dict 包含:
            name:      str, 方法名称（用于图例和文件名）
            init_std:  float or None, 自定义 std（None 表示用 PyTorch 内置方法）
            init_type: str, "custom" | "xavier" | "he"
            color:     str, 绘图颜色
    """
    rho_ideal = TARGET_FUNCTIONS[target_name]["rho_ideal"]
    rho_std, _, _, _ = compute_rho_aware_init_std(rho_ideal)

    configs = [
        {
            "name": "rho_aware",
            "init_std": rho_std,
            "init_type": "custom",
            "color": "#E69F00",       # 金色 — 我们的方法，最醒目
        },
        {
            "name": "xavier",
            "init_std": None,
            "init_type": "xavier",
            "color": "#0072B2",       # 蓝色
        },
        {
            "name": "he",
            "init_std": None,
            "init_type": "he",
            "color": "#009E73",       # 绿色
        },
        {
            "name": "small_0.1",
            "init_std": 0.1,
            "init_type": "custom",
            "color": "#56B4E9",       # 浅蓝
        },
        {
            "name": "large_5.0",
            "init_std": 5.0,
            "init_type": "custom",
            "color": "#D55E00",       # 深橙
        },
    ]
    return configs


INIT_METHOD_LABELS = {
    "rho_aware": r"$\rho$-aware (ours)",
    "xavier": "Xavier (tanh)",
    "he": "He / Kaiming",
    "small_0.1": "Small (std=0.1)",
    "large_5.0": "Large (std=5.0)",
}


def create_model_with_init(hidden_size, init_config, seed):
    """创建 SingleMLP 并按指定方式初始化第一层权重。

    Args:
        hidden_size: int, 隐藏层宽度 (如 128)
        init_config: dict, 包含 name, init_std, init_type
        seed:        int, 随机种子

    Returns:
        model: SingleMLP, dtype=float64, 已初始化
        actual_std: float, 实际使用的 std（供记录）
    """
    set_seed(seed)
    model = SingleMLP(hidden_size)
    first_layer = model.net[0]  # Linear(1, H)

    init_type = init_config["init_type"]

    if init_type == "custom":
        std = init_config["init_std"]
        nn.init.normal_(first_layer.weight, mean=0.0, std=std)
        actual_std = std
    elif init_type == "xavier":
        nn.init.xavier_normal_(first_layer.weight, gain=5.0 / 3.0)
        actual_std = first_layer.weight.std().item()
    elif init_type == "he":
        nn.init.kaiming_normal_(first_layer.weight, mode='fan_in', nonlinearity='relu')
        actual_std = first_layer.weight.std().item()
    else:
        raise ValueError(f"Unknown init_type: {init_type}")

    return model.to(torch.device("cpu")).to(DTYPE), actual_std


# ============================================================
# 目标系数（高精度 DCT）
# ============================================================

def compute_target_coeffs(target_name, K):
    """用 1000 点高精度 DCT 计算目标函数的切比雪夫系数（带符号）。

    Args:
        target_name: str, 如 "runge_0.2"
        K:           int, 返回前 K 个系数

    Returns:
        coeffs: np.ndarray, shape=(K,), 带符号的切比雪夫系数
                c_k[0] = 常数项, c_k[k] = 第 k 频率的系数
    """
    func = TARGET_FUNCTIONS[target_name]["func"]
    x_hp = np.cos(np.pi * np.arange(N_CHEB_TARGET) / (N_CHEB_TARGET - 1))
    f_vals = func(x_hp)
    N = N_CHEB_TARGET
    coeffs = np.zeros(K)
    for k in range(K):
        j = np.arange(N)
        w = np.cos(np.pi * k * j / (N - 1)).copy()  # shape: (N,)
        w[0] /= 2
        w[-1] /= 2
        c = (2.0 / (N - 1)) * np.dot(f_vals, w)
        if k == 0 or k == N - 1:
            c /= 2
        coeffs[k] = c
    return coeffs


# ============================================================
# 训练 + 记录
# ============================================================

def train_and_track(target_name, seed, init_config):
    """训练 SingleMLP 并追踪 loss、频谱残差、Θ 变化。

    Args:
        target_name: str, 如 "runge_0.2"
        seed:        int
        init_config: dict, 初始化配置

    Returns:
        result: dict with keys:
            losses:         np.ndarray, shape=(EPOCHS,), 每 epoch 的 train loss
            test_losses:    np.ndarray, shape=(EPOCHS,), 每 epoch 的 test loss
            record_epochs:  np.ndarray, shape=(n_records,), 记录点 epoch
            record_losses:  np.ndarray, shape=(n_records,), 记录点 train loss
            record_test_losses: np.ndarray, shape=(n_records,), 记录点 test loss
            theta_init:     float, 初始 Θ_min
            theta_final:    float, 最终 Θ_min
            theta_all_init: np.ndarray, shape=(H,), 所有神经元初始 Θ
            final_coeffs:   np.ndarray, shape=(K_MAX,), 最终 epoch 的 |c_k|
            final_residuals: np.ndarray, shape=(K_MAX,), |c_k(final) - ĉ_k|
            conv_epochs:    dict, {threshold: epoch} 到达各阈值的 epoch(-1 表示未到)
            init_name:      str
            actual_std:     float
    """
    device = torch.device("cpu")
    func = TARGET_FUNCTIONS[target_name]["func"]

    # 训练数据：2000 个切比雪夫点
    j_train = torch.arange(N_TRAIN, dtype=DTYPE, device=device)
    x_train = torch.cos(torch.pi * j_train / (N_TRAIN - 1)).view(-1, 1)  # (2000, 1)
    y_train = torch.tensor(
        func(x_train.cpu().numpy()), dtype=DTYPE, device=device
    )  # (2000, 1)

    # 测试数据：500 个均匀等距点
    x_test = torch.linspace(-1, 1, N_TEST, dtype=DTYPE, device=device).view(-1, 1)
    y_test = torch.tensor(
        func(x_test.cpu().numpy()), dtype=DTYPE, device=device
    )

    # 频谱评估点
    j_cheb = torch.arange(N_CHEB_EVAL, dtype=DTYPE, device=device)
    x_cheb = torch.cos(torch.pi * j_cheb / (N_CHEB_EVAL - 1)).view(-1, 1)  # (200, 1)

    target_coeffs = compute_target_coeffs(target_name, K_MAX)  # (K_MAX,), 带符号

    model, actual_std = create_model_with_init(HIDDEN_SIZE, init_config, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    theta_init, theta_all_init = compute_theta_from_weights(model, B_TANH)

    # 记录存储
    n_records = EPOCHS // RECORD_INTERVAL + 1
    record_epochs = np.zeros(n_records, dtype=int)
    record_losses = np.zeros(n_records)
    record_test_losses = np.zeros(n_records)
    all_losses = []
    all_test_losses = []
    record_idx = 0

    # 收敛 epoch 追踪
    conv_epochs = {thr: -1 for thr in CONV_THRESHOLDS}

    for epoch in range(EPOCHS + 1):
        if epoch % RECORD_INTERVAL == 0 and record_idx < n_records:
            model.eval()
            with torch.no_grad():
                loss_val = criterion(model(x_train), y_train).item()
                test_loss_val = criterion(model(x_test), y_test).item()
            record_epochs[record_idx] = epoch
            record_losses[record_idx] = loss_val
            record_test_losses[record_idx] = test_loss_val
            record_idx += 1
            model.train()

        if epoch >= EPOCHS:
            break

        optimizer.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()

        loss_item = loss.item()
        all_losses.append(loss_item)

        with torch.no_grad():
            test_loss_item = criterion(model(x_test), y_test).item()
        all_test_losses.append(test_loss_item)

        for thr in CONV_THRESHOLDS:
            if conv_epochs[thr] == -1 and loss_item < thr:
                conv_epochs[thr] = epoch

        if epoch % 3000 == 0:
            print(f"    [{init_config['name']}] seed={seed} epoch={epoch:5d} "
                  f"loss={loss_item:.3e} test={test_loss_item:.3e}")

    record_epochs = record_epochs[:record_idx]
    record_losses = record_losses[:record_idx]
    record_test_losses = record_test_losses[:record_idx]

    # 最终频谱分析
    model.eval()
    with torch.no_grad():
        y_cheb_final = model(x_cheb).cpu().numpy().flatten()  # (200,)

    final_coeffs_abs = get_chebyshev_coeffs(y_cheb_final)[:K_MAX]  # (K_MAX,), |c_k|

    # 带符号系数（用于计算残差）
    N_eval = N_CHEB_EVAL
    final_coeffs_signed = np.zeros(K_MAX)
    for k in range(K_MAX):
        j_arr = np.arange(N_eval)
        w = np.cos(np.pi * k * j_arr / (N_eval - 1)).copy()
        w[0] /= 2
        w[-1] /= 2
        c = (2.0 / (N_eval - 1)) * np.dot(y_cheb_final, w)
        if k == 0 or k == N_eval - 1:
            c /= 2
        final_coeffs_signed[k] = c

    final_residuals = np.abs(final_coeffs_signed - target_coeffs)  # (K_MAX,)

    theta_final, _ = compute_theta_from_weights(model, B_TANH)

    return {
        "losses": np.array(all_losses),
        "test_losses": np.array(all_test_losses),
        "record_epochs": record_epochs,
        "record_losses": record_losses,
        "record_test_losses": record_test_losses,
        "theta_init": theta_init,
        "theta_final": theta_final,
        "theta_all_init": theta_all_init,
        "final_coeffs_abs": final_coeffs_abs,
        "final_residuals": final_residuals,
        "target_coeffs": target_coeffs,
        "conv_epochs": conv_epochs,
        "init_name": init_config["name"],
        "actual_std": actual_std,
    }


# ============================================================
# Plotting
# ============================================================

def _get_label(name):
    """获取方法的显示标签。"""
    return INIT_METHOD_LABELS.get(name, name)


def plot_fig1_final_loss_bar(all_results, target_names):
    """Fig 1: 柱状图 — 各初始化方法在 3 个目标函数上的 final train loss。

    布局：1×3 子图，每个子图 = 1 个目标函数，5 个柱子 = 5 种初始化。
    Y 轴用 log scale。

    Args:
        all_results: dict, (target_name, init_name, seed) → result dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs(tname)
        method_names = [c["name"] for c in configs]
        method_colors = [c["color"] for c in configs]

        means, stds_val = [], []
        for cfg in configs:
            losses = []
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    losses.append(all_results[key]["losses"][-1])
            if losses:
                means.append(np.mean(losses))
                stds_val.append(np.std(losses))
            else:
                means.append(0)
                stds_val.append(0)

        x_pos = np.arange(len(method_names))
        bars = ax.bar(x_pos, means, yerr=stds_val, color=method_colors,
                      alpha=0.85, capsize=4, edgecolor="black", linewidth=0.5)

        ax.set_yscale("log")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([_get_label(n) for n in method_names],
                           rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("Final Train Loss")

        rho_ideal = TARGET_FUNCTIONS[tname]["rho_ideal"]
        beta = TARGET_FUNCTIONS[tname]["beta"]
        ax.set_title(f"Runge-{beta} ($\\rho_{{ideal}}$={rho_ideal:.3f})")

    fig.suptitle("Final Loss Comparison: ρ-aware Init vs Baselines",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig1_final_loss_comparison"))
    plt.close(fig)


def plot_fig2_convergence_curves(all_results, target_names):
    """Fig 2: 收敛曲线 — train loss vs epoch（mean ± std across seeds）。

    布局：1×3 子图，每个子图 = 1 个目标函数，5 条线 = 5 种初始化。

    Args:
        all_results: dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs(tname)

        for cfg in configs:
            curves = []
            epochs = None
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    res = all_results[key]
                    curves.append(res["record_losses"])
                    if epochs is None:
                        epochs = res["record_epochs"]

            if not curves or epochs is None:
                continue

            min_len = min(len(c) for c in curves)
            stacked = np.array([c[:min_len] for c in curves])  # (n_seeds, n_records)
            mean_curve = stacked.mean(axis=0)
            std_curve = stacked.std(axis=0)

            ax.semilogy(epochs[:min_len], mean_curve, "-",
                        color=cfg["color"], linewidth=1.5,
                        label=_get_label(cfg["name"]))
            ax.fill_between(epochs[:min_len],
                            np.clip(mean_curve - std_curve, 1e-15, None),
                            mean_curve + std_curve,
                            color=cfg["color"], alpha=0.12)

        beta = TARGET_FUNCTIONS[tname]["beta"]
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Train Loss (MSE)")
        ax.set_title(f"Runge-{beta}")
        ax.legend(fontsize=6, loc="upper right")

    fig.suptitle("Convergence Curves: ρ-aware Init vs Baselines",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig2_convergence_curves"))
    plt.close(fig)


def plot_fig3_high_freq_accuracy(all_results, target_names):
    """Fig 3: 高频精度 — |c_k(final) - ĉ_k| at k=10, 20, 30。

    布局：1×3 子图（3 个目标函数），每个子图内分组柱状图（3 频率 × 5 方法）。

    Args:
        all_results: dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    n_methods = 5
    n_freqs = len(HIGH_FREQ_KS)
    bar_width = 0.15

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs(tname)

        for fi, k in enumerate(HIGH_FREQ_KS):
            for mi, cfg in enumerate(configs):
                residuals_at_k = []
                for s in SEEDS:
                    key = (tname, cfg["name"], s)
                    if key in all_results:
                        residuals_at_k.append(all_results[key]["final_residuals"][k])

                if residuals_at_k:
                    x = fi + mi * bar_width - (n_methods - 1) * bar_width / 2
                    mean_r = np.mean(residuals_at_k)
                    std_r = np.std(residuals_at_k)
                    ax.bar(x, mean_r, bar_width * 0.9, yerr=std_r,
                           color=cfg["color"], alpha=0.85, capsize=2,
                           edgecolor="black", linewidth=0.3,
                           label=_get_label(cfg["name"]) if fi == 0 else None)

        ax.set_yscale("log")
        ax.set_xticks(range(n_freqs))
        ax.set_xticklabels([f"k={k}" for k in HIGH_FREQ_KS])
        ax.set_ylabel("$|c_k^{\\rm net} - \\hat{c}_k|$")

        beta = TARGET_FUNCTIONS[tname]["beta"]
        ax.set_title(f"Runge-{beta}")
        if ti == 0:
            ax.legend(fontsize=5, loc="upper left")

    fig.suptitle("High-Frequency Accuracy: ρ-aware Init vs Baselines",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig3_high_freq_accuracy"))
    plt.close(fig)


def plot_fig4_theta_scatter(all_results, target_names):
    """Fig 4: 散点图 — Θ_init vs final_loss（核心理论证据图）。

    每个目标函数一个子图，每种初始化方法一个颜色，5 个 seed 5 个点。
    叠加 log-log 回归线和 R²。

    Args:
        all_results: dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs(tname)

        all_thetas, all_losses_val = [], []
        for cfg in configs:
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    res = all_results[key]
                    theta = res["theta_init"]
                    loss_val = res["losses"][-1]
                    ax.scatter(theta, loss_val, color=cfg["color"],
                               s=50, edgecolors="black", linewidths=0.5,
                               label=_get_label(cfg["name"]) if s == SEEDS[0] else None,
                               zorder=3)
                    all_thetas.append(theta)
                    all_losses_val.append(loss_val)

        if len(all_thetas) >= 5:
            X = np.log(np.array(all_thetas)).reshape(-1, 1)
            y = np.log(np.array(all_losses_val))
            mask = np.isfinite(X.flatten()) & np.isfinite(y)
            if mask.sum() >= 3:
                reg = LinearRegression().fit(X[mask], y[mask])
                r2 = reg.score(X[mask], y[mask])
                x_fit = np.linspace(min(all_thetas), max(all_thetas), 100)
                y_fit = np.exp(reg.predict(np.log(x_fit).reshape(-1, 1)))
                ax.plot(x_fit, y_fit, "k--", linewidth=1, alpha=0.5)
                ax.text(0.05, 0.95, f"$R^2$={r2:.3f}",
                        transform=ax.transAxes, va="top", fontsize=8,
                        bbox=dict(facecolor="white", alpha=0.8))

        ax.set_yscale("log")
        ax.set_xlabel("$\\Theta_{\\rm init}$")
        ax.set_ylabel("Final Train Loss")
        beta = TARGET_FUNCTIONS[tname]["beta"]
        rho_ideal = TARGET_FUNCTIONS[tname]["rho_ideal"]
        ax.set_title(f"Runge-{beta} ($\\rho_{{ideal}}$={rho_ideal:.3f})")
        ax.axvline(rho_ideal, color="red", linestyle=":", linewidth=1,
                   alpha=0.5, label=f"$\\rho_{{ideal}}$" if s == SEEDS[0] else None)
        if ti == 0:
            ax.legend(fontsize=5, loc="upper right")

    fig.suptitle("$\\Theta_{\\rm init}$ vs Final Loss (Theory ↔ Experiment)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig4_theta_vs_loss_scatter"))
    plt.close(fig)


def plot_fig5_spectral_decay(all_results, target_names):
    """Fig 5: 频谱衰减图 — |c_k| vs k（所有方法在一张图上）。

    1×3 子图，黑色虚线 = 目标系数。

    Args:
        all_results: dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs(tname)

        func = TARGET_FUNCTIONS[tname]["func"]
        x_hp = np.cos(np.pi * np.arange(1000) / 999)
        target_abs = get_chebyshev_coeffs(func(x_hp))[:K_MAX]  # (K_MAX,)
        ax.semilogy(np.arange(K_MAX), target_abs, "k--", linewidth=1.5,
                    alpha=0.6, label="Target $|\\hat{c}_k|$")

        for cfg in configs:
            coeffs_list = []
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    coeffs_list.append(all_results[key]["final_coeffs_abs"])
            if not coeffs_list:
                continue
            coeffs_mean = np.mean(coeffs_list, axis=0)  # (K_MAX,)
            ax.semilogy(np.arange(K_MAX), coeffs_mean, "o-",
                        color=cfg["color"], markersize=2, linewidth=1,
                        label=_get_label(cfg["name"]))

        ax.set_xlabel("Frequency index $k$")
        ax.set_ylabel("$|c_k|$")
        beta = TARGET_FUNCTIONS[tname]["beta"]
        ax.set_title(f"Runge-{beta}")
        ax.legend(fontsize=5)

    fig.suptitle("Spectral Decay: ρ-aware Init vs Baselines",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig5_spectral_decay"))
    plt.close(fig)


def plot_fig6_final_test_loss_bar(all_results, target_names):
    """Fig 6: 并排柱状图 — Train vs Test Loss 对比。

    每个方法 2 个柱子（train 实色 / test 斜线填充），直观展示泛化性。

    Args:
        all_results: dict, (target_name, init_name, seed) → result dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))
    bar_width = 0.35

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs(tname)
        method_names = [c["name"] for c in configs]
        method_colors = [c["color"] for c in configs]

        train_means, train_stds = [], []
        test_means, test_stds = [], []
        for cfg in configs:
            tr_losses, te_losses = [], []
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    tr_losses.append(all_results[key]["losses"][-1])
                    te_losses.append(all_results[key]["test_losses"][-1])
            train_means.append(np.mean(tr_losses) if tr_losses else 0)
            train_stds.append(np.std(tr_losses) if tr_losses else 0)
            test_means.append(np.mean(te_losses) if te_losses else 0)
            test_stds.append(np.std(te_losses) if te_losses else 0)

        x_pos = np.arange(len(method_names))
        ax.bar(x_pos - bar_width / 2, train_means, bar_width,
               yerr=train_stds, color=method_colors,
               alpha=0.85, capsize=3, edgecolor="black", linewidth=0.5,
               label="Train" if ti == 0 else None)
        ax.bar(x_pos + bar_width / 2, test_means, bar_width,
               yerr=test_stds, color=method_colors,
               alpha=0.45, capsize=3, edgecolor="black", linewidth=0.5,
               hatch="//",
               label="Test" if ti == 0 else None)

        ax.set_yscale("log")
        ax.set_xticks(x_pos)
        ax.set_xticklabels([_get_label(n) for n in method_names],
                           rotation=30, ha="right", fontsize=7)
        ax.set_ylabel("Final Loss (MSE)")

        rho_ideal = TARGET_FUNCTIONS[tname]["rho_ideal"]
        beta = TARGET_FUNCTIONS[tname]["beta"]
        ax.set_title(f"Runge-{beta} ($\\rho_{{ideal}}$={rho_ideal:.3f})")

        if ti == 0:
            ax.legend(fontsize=8, loc="upper left")

    fig.suptitle("Train vs Test Loss: ρ-aware Init vs Baselines",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig6_final_test_loss_comparison"))
    plt.close(fig)


def plot_fig7_test_convergence_curves(all_results, target_names):
    """Fig 7: Train vs Test 收敛曲线对比（每个方法 2 条线）。

    每个方法画 train (实线) 和 test (虚线)，直观展示泛化 gap。

    Args:
        all_results: dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.5))

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs(tname)

        for cfg in configs:
            train_curves, test_curves = [], []
            epochs = None
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    res = all_results[key]
                    train_curves.append(res["record_losses"])
                    test_curves.append(res["record_test_losses"])
                    if epochs is None:
                        epochs = res["record_epochs"]

            if not train_curves or epochs is None:
                continue

            min_len = min(min(len(c) for c in train_curves),
                          min(len(c) for c in test_curves))
            tr_stacked = np.array([c[:min_len] for c in train_curves])
            te_stacked = np.array([c[:min_len] for c in test_curves])
            tr_mean = tr_stacked.mean(axis=0)
            te_mean = te_stacked.mean(axis=0)

            label = _get_label(cfg["name"])
            ax.semilogy(epochs[:min_len], tr_mean, "-",
                        color=cfg["color"], linewidth=1.5,
                        label=f"{label} (train)")
            ax.semilogy(epochs[:min_len], te_mean, "--",
                        color=cfg["color"], linewidth=1.2, alpha=0.7,
                        label=f"{label} (test)")

        beta = TARGET_FUNCTIONS[tname]["beta"]
        ax.set_xlabel("Epoch")
        ax.set_ylabel("Loss (MSE)")
        ax.set_title(f"Runge-{beta}")
        ax.legend(fontsize=4.5, loc="upper right", ncol=2)

    fig.suptitle("Train (solid) vs Test (dashed) Convergence",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig7_test_convergence_curves"))
    plt.close(fig)


# ============================================================
# Summary
# ============================================================

def build_summary(all_results, target_names):
    """构建汇总表（含 train 和 test loss）。

    Args:
        all_results: dict, (target_name, init_name, seed) → result dict
        target_names: list of str

    Returns:
        summary: list of dict, 每行一个 (target, method) 对
    """
    rows = []
    for tname in target_names:
        configs = get_init_configs(tname)
        for cfg in configs:
            losses, test_losses_list, thetas_i, thetas_f, stds_actual = [], [], [], [], []
            conv_1e3, conv_1e4 = [], []
            hf_residuals = {k: [] for k in HIGH_FREQ_KS}

            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key not in all_results:
                    continue
                res = all_results[key]
                losses.append(res["losses"][-1])
                test_losses_list.append(res["test_losses"][-1])
                thetas_i.append(res["theta_init"])
                thetas_f.append(res["theta_final"])
                stds_actual.append(res["actual_std"])
                conv_1e3.append(res["conv_epochs"].get(1e-3, -1))
                conv_1e4.append(res["conv_epochs"].get(1e-4, -1))
                for k in HIGH_FREQ_KS:
                    hf_residuals[k].append(res["final_residuals"][k])

            if not losses:
                continue

            rows.append({
                "target": tname,
                "method": cfg["name"],
                "final_loss": f"{np.mean(losses):.3e} ± {np.std(losses):.3e}",
                "final_loss_mean": float(np.mean(losses)),
                "final_test_loss": f"{np.mean(test_losses_list):.3e} ± {np.std(test_losses_list):.3e}",
                "final_test_loss_mean": float(np.mean(test_losses_list)),
                "theta_init": f"{np.mean(thetas_i):.3f} ± {np.std(thetas_i):.3f}",
                "theta_final": f"{np.mean(thetas_f):.3f} ± {np.std(thetas_f):.3f}",
                "actual_std": f"{np.mean(stds_actual):.3f}",
                "conv_1e-3": f"{np.mean([c for c in conv_1e3 if c > 0]):.0f}"
                    if any(c > 0 for c in conv_1e3)
                    else "never",
                "conv_1e-4": f"{np.mean([c for c in conv_1e4 if c > 0]):.0f}"
                    if any(c > 0 for c in conv_1e4)
                    else "never",
                "hf_k10": f"{np.mean(hf_residuals[10]):.3e}",
                "hf_k20": f"{np.mean(hf_residuals[20]):.3e}",
                "hf_k30": f"{np.mean(hf_residuals[30]):.3e}",
            })
    return rows


def print_summary(rows):
    """打印汇总表到终端。"""
    print("\n" + "=" * 140)
    print("SUMMARY: Exp G (Chi) — ρ-aware Initialization with Chi Distribution")
    print("=" * 140)
    print(f"{'Target':<12} {'Method':<15} {'Final Train Loss':<22} "
          f"{'Final Test Loss':<22} "
          f"{'Θ_init':<18} {'Θ_final':<18} {'Conv(1e-3)':<12} {'Conv(1e-4)':<12}")
    print("-" * 140)
    for row in rows:
        print(f"{row['target']:<12} {row['method']:<15} {row['final_loss']:<22} "
              f"{row['final_test_loss']:<22} "
              f"{row['theta_init']:<18} {row['theta_final']:<18} "
              f"{row['conv_1e-3']:<12} {row['conv_1e-4']:<12}")


# ============================================================
# Smoke Test
# ============================================================

def smoke_test():
    """快速验证：2 methods × 1 target × 1 seed × 2000 epochs。"""
    print("=" * 60)
    print("SMOKE TEST: Exp G (Chi) — 2 methods, 1 target, 2000 epochs")
    print("=" * 60)

    global EPOCHS
    orig_epochs = EPOCHS
    EPOCHS = 2000

    tname = "runge_0.5"
    seed = SEEDS[0]
    configs = get_init_configs(tname)

    rho_ideal = TARGET_FUNCTIONS[tname]["rho_ideal"]
    rho_std, w_opt, r_val, mu_n = compute_rho_aware_init_std(rho_ideal)
    print(f"\nρ_ideal = {rho_ideal:.4f}")
    print(f"r = (ρ²-1)/(2ρ) = {r_val:.4f}")
    print(f"|w|_optimal = B/r = {w_opt:.4f}")
    print(f"μ_n (n=1) = {mu_n:.4f}")
    print(f"init_std_rho = |w|_opt / μ_n = {rho_std:.4f}")

    for cfg in [configs[0], configs[1]]:  # rho_aware, xavier
        print(f"\n--- {cfg['name']} ---")
        res = train_and_track(tname, seed, cfg)
        print(f"  Actual std: {res['actual_std']:.4f}")
        print(f"  Θ_init  = {res['theta_init']:.4f}")
        print(f"  Θ_final = {res['theta_final']:.4f}")
        print(f"  Final train loss: {res['losses'][-1]:.3e}")
        print(f"  Final test loss:  {res['test_losses'][-1]:.3e}")
        print(f"  Conv(1e-3): {res['conv_epochs'].get(1e-3, -1)}")
        print(f"  |r_10|: {res['final_residuals'][10]:.3e}")
        print(f"  |r_20|: {res['final_residuals'][20]:.3e}")

    EPOCHS = orig_epochs
    print("\nSmoke test PASSED ✓")


# ============================================================
# Full Experiment
# ============================================================

def main():
    t0 = time.time()
    print("=" * 60)
    print("Exp G (Chi): ρ-aware Initialization (Chi Distribution)")
    print("=" * 60)

    # 打印 ρ-aware init_std 计算（chi 分布版）
    print("\nρ-aware init_std 计算（chi 分布统一公式）:")
    for tname in TARGET_NAMES:
        rho_ideal = TARGET_FUNCTIONS[tname]["rho_ideal"]
        rho_std, w_opt, r_val, mu_n = compute_rho_aware_init_std(rho_ideal)
        print(f"  {tname}: ρ_ideal={rho_ideal:.4f}, r={r_val:.4f}, "
              f"|w|={w_opt:.4f}, μ_1={mu_n:.4f}, "
              f"σ=|w|/μ_1={rho_std:.4f}")

    all_results = {}

    for tname in TARGET_NAMES:
        print(f"\n{'━' * 50}")
        print(f"Target: {tname}")
        print(f"{'━' * 50}")

        configs = get_init_configs(tname)

        for cfg in configs:
            print(f"\n  Method: {cfg['name']} (std={cfg['init_std']})")
            for seed in SEEDS:
                print(f"    Seed {seed}:")
                res = train_and_track(tname, seed, cfg)
                all_results[(tname, cfg["name"], seed)] = res

                np.savez_compressed(
                    DATA_DIR / f"{tname}_{cfg['name']}_seed{seed}.npz",
                    losses=res["losses"],
                    test_losses=res["test_losses"],
                    record_epochs=res["record_epochs"],
                    record_losses=res["record_losses"],
                    record_test_losses=res["record_test_losses"],
                    theta_init=np.array([res["theta_init"]]),
                    theta_final=np.array([res["theta_final"]]),
                    final_coeffs_abs=res["final_coeffs_abs"],
                    final_residuals=res["final_residuals"],
                    actual_std=np.array([res["actual_std"]]),
                )

    # Plotting
    print("\nGenerating figures...")
    plot_fig1_final_loss_bar(all_results, TARGET_NAMES)
    plot_fig2_convergence_curves(all_results, TARGET_NAMES)
    plot_fig3_high_freq_accuracy(all_results, TARGET_NAMES)
    plot_fig4_theta_scatter(all_results, TARGET_NAMES)
    plot_fig5_spectral_decay(all_results, TARGET_NAMES)
    plot_fig6_final_test_loss_bar(all_results, TARGET_NAMES)
    plot_fig7_test_convergence_curves(all_results, TARGET_NAMES)

    # Summary
    rows = build_summary(all_results, TARGET_NAMES)
    print_summary(rows)

    with open(DATA_DIR / "summary.json", "w") as f:
        json.dump(rows, f, indent=2, default=str)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    print("All figures saved to:", FIGURE_DIR)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test only")
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        main()
