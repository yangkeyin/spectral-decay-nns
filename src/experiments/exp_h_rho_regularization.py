"""
Exp H+: ρ-targeted 正则化 — 过拟合场景下的频谱偏好控制

★ 理论背景（经四方审阅修订）：
  dr/dt = -α·H·r 只在 GD/SGD 下严格成立（推导第一步 dθ/dt = -α∂L/∂θ 就是 GD）。
  但 ρ 控制的是高频梯度信号的绝对量级 ∂c_k/∂θ ~ Θ^{-k}，
  当 Θ 很大时高频梯度趋近于 0 → 任何基于梯度的优化器都无法更新 → 频谱偏好。

★ 双轨设计：
  - SGD 主线：理论精确适用条件下的验证（theoretically guaranteed）
  - Adam 补充：主流优化器下的实用性验证（empirically validated, theory-informed）

★ 对比方法：
  1. No Reg:       loss = MSE
  2. WD(1e-4):     loss = MSE + 1e-4·Σw²   (手动 L2，公平对比)
  3. WD(1e-3):     loss = MSE + 1e-3·Σw²
  4. WD(1e-2):     loss = MSE + 1e-2·Σw²
  5. ρ-targeted:   loss = MSE + λ_ρ·mean(relu(ρ_target - θ_all)²)  (warmup 2000 epochs)

★ ρ-targeted 设计要点（经三方审阅共识）：
  - 单侧惩罚：只惩罚 θ_l < ρ_target 的神经元（把奇点推到 Bernstein 椭圆外）
  - 所有违反约束的神经元都收到梯度（不是只有 argmin）
  - Warmup：前 2000 epochs 不加 ρ penalty，让网络先学基本形状
  - 优化器统一：WD 用手动 L2（不用 AdamW），保证公平对比

Output:
  results/exp_h/figures/  — publication-quality figures (PNG + PDF)
  results/exp_h/data/     — numerical results (.npz)
  results/exp_h/report_exp_h.md — experiment report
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

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "exp_h"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"
for d in [RESULT_DIR, FIGURE_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

HIDDEN_SIZE = 128
N_TRAIN = 32             # 小样本 → 过拟合
N_TEST = 500             # 测试集
N_CHEB_EVAL = 200        # 频谱分析用的切比雪夫点数
K_MAX = 50               # 最大频率
DTYPE = torch.float64
RECORD_INTERVAL = 50     # 每 50 epoch 记录
RHO_SPECTRAL_INTERVAL = 500  # 每 500 epoch 记录 ρ_spectral
EPOCHS = 15000
WARMUP_EPOCHS = 2000     # ρ penalty warmup
INIT_STD = 5.0           # ★ 大 init_std 使 ρ_init ≈ 1.1（低于 ρ_ideal=1.22）→ 过拟合风险
NOISE_STD = 0.05         # ★ 训练标签加噪制造过拟合压力

B_TANH = ACTIVATION_B["tanh"]  # π/2 ≈ 1.5708

# ρ_target 鲁棒性扫描的比例因子
RHO_TARGET_FACTORS = [0.8, 1.0, 1.2, 1.5]

# 正则化方法定义
# (method_name, optimizer_type, wd_lambda, rho_lambda, rho_target_factor)
# optimizer_type: "sgd" or "adam"
# wd_lambda: Weight Decay 系数 (手动 L2)
# rho_lambda: ρ-targeted penalty 系数
# rho_target_factor: ρ_target = factor × ρ_ideal


def build_method_configs(optimizer_type, rho_ideal):
    """构建给定优化器下的所有正则化方法配置。

    Args:
        optimizer_type: str, "sgd" or "adam"
        rho_ideal:      float, 目标函数的理论 ρ_ideal

    Returns:
        list of dict, 每个 dict 包含:
            name:        str, 方法名
            opt_type:    str, "sgd" or "adam"
            wd_lambda:   float, WD 系数 (0 表示无 WD)
            rho_lambda:  float, ρ penalty 系数 (0 表示无 ρ penalty)
            rho_target:  float or None, ρ_target 值
            bilateral:   bool, True=双侧 penalty (ρ-ρ_target)², False=单侧 relu
    """
    configs = [
        {"name": "no_reg",   "opt_type": optimizer_type,
         "wd_lambda": 0.0,   "rho_lambda": 0.0, "rho_target": None, "bilateral": False},
        {"name": "wd_1e-4",  "opt_type": optimizer_type,
         "wd_lambda": 1e-4,  "rho_lambda": 0.0, "rho_target": None, "bilateral": False},
        {"name": "wd_1e-3",  "opt_type": optimizer_type,
         "wd_lambda": 1e-3,  "rho_lambda": 0.0, "rho_target": None, "bilateral": False},
        {"name": "wd_1e-2",  "opt_type": optimizer_type,
         "wd_lambda": 1e-2,  "rho_lambda": 0.0, "rho_target": None, "bilateral": False},
        {"name": "rho_onesided", "opt_type": optimizer_type,
         "wd_lambda": 0.0,   "rho_lambda": 1.0, "rho_target": 1.0 * rho_ideal, "bilateral": False},
        {"name": "rho_bilateral", "opt_type": optimizer_type,
         "wd_lambda": 0.0,   "rho_lambda": 1.0, "rho_target": 1.0 * rho_ideal, "bilateral": True},
    ]
    return configs


def build_rho_sensitivity_configs(optimizer_type, rho_ideal):
    """构建 ρ_target 敏感性扫描配置（仅 Runge-0.2，使用双侧 penalty）。

    Args:
        optimizer_type: str, "sgd" or "adam"
        rho_ideal:      float

    Returns:
        list of dict, 同 build_method_configs 格式
    """
    configs = []
    for factor in RHO_TARGET_FACTORS:
        configs.append({
            "name": f"rho_targeted_{factor}x",
            "opt_type": optimizer_type,
            "wd_lambda": 0.0,
            "rho_lambda": 1.0,
            "rho_target": factor * rho_ideal,
            "bilateral": True,
        })
    return configs


# ============================================================
# Core: Differentiable ρ computation
# ============================================================

def compute_rho_penalty(model, rho_target, bilateral=False):
    """计算可微分的 ρ-targeted penalty（单侧或双侧），在 log 空间操作以改善梯度。

    ★ 关键设计：使用 log(Θ) 空间而非 Θ 空间。
    原因：Θ = B/|w| + √(1+(B/|w|)²)，当 |w| 很大时 dΘ/dw → 0（梯度消失）。
    在 log 空间中，d(logΘ)/dw = (1/Θ)·(dΘ/dw)，在大 |w| 区域梯度更均衡。

    单侧：只惩罚 θ_l < ρ_target 的神经元 → 防止 ρ 过小（防过拟合）
    双侧：惩罚所有 θ_l 偏离 ρ_target → 精确控制 ρ

    Args:
        model:      SingleMLP, 包含 net[0] = Linear(1, H)
        rho_target: float, 目标 ρ 值 (如 ρ_ideal ≈ 1.22)
        bilateral:  bool, True=双侧惩罚, False=单侧

    Returns:
        penalty: torch.Tensor, scalar
        rho_min: float, 当前 ρ_min = min(θ_all)

    Internal shapes:
        w_abs:     (H, 1)
        theta_all: (H, 1), 每个神经元的 Θ_l
        log_theta: (H, 1), log(Θ_l)
    """
    first_layer = model.net[0]
    w_abs = first_layer.weight.abs()             # (H, 1)
    ratio = B_TANH / w_abs.clamp(min=1e-10)      # (H, 1)
    theta_all = ratio + (1 + ratio ** 2).sqrt()   # (H, 1)

    log_theta = torch.log(theta_all)              # (H, 1)
    log_target = np.log(rho_target)               # scalar

    if bilateral:
        penalty = ((log_theta - log_target) ** 2).mean()
    else:
        violations = torch.relu(log_target - log_theta)  # (H, 1)
        penalty = (violations ** 2).mean()

    rho_min = theta_all.min().item()
    return penalty, rho_min


def compute_wd_penalty(model):
    """计算手动 L2 Weight Decay penalty（不使用 AdamW）。

    Args:
        model: SingleMLP

    Returns:
        penalty: torch.Tensor, scalar = Σ_p Σ_i p_i²
    """
    return sum(p.pow(2).sum() for p in model.parameters())


# ============================================================
# Training
# ============================================================

def generate_train_points(n, device):
    """生成 n 个切比雪夫节点作为训练点。

    Args:
        n:      int, 训练点数 (如 32)
        device: torch.device

    Returns:
        x: torch.Tensor, shape=(n, 1), dtype=float64, 切比雪夫极值点
    """
    j = torch.arange(n, dtype=DTYPE, device=device)
    x = torch.cos(torch.pi * j / (n - 1))
    return x.view(-1, 1)


def generate_test_points(n, device):
    """生成 n 个均匀采样测试点。

    Args:
        n:      int, 测试点数 (如 500)
        device: torch.device

    Returns:
        x: torch.Tensor, shape=(n, 1), dtype=float64, 均匀采样 [-1, 1]
    """
    x = torch.linspace(-1, 1, n, dtype=DTYPE, device=device)
    return x.view(-1, 1)


def generate_cheb_eval_points(n, device):
    """生成 n 个切比雪夫点用于频谱分析。

    Args:
        n:      int (如 200)
        device: torch.device

    Returns:
        x: torch.Tensor, shape=(n, 1), dtype=float64
    """
    j = torch.arange(n, dtype=DTYPE, device=device)
    x = torch.cos(torch.pi * j / (n - 1))
    return x.view(-1, 1)


def train_single_run(target_name, seed, method_config):
    """执行单次训练并记录所有指标。

    Args:
        target_name:   str, 如 "runge_0.2"
        seed:          int
        method_config: dict with keys: name, opt_type, wd_lambda, rho_lambda, rho_target

    Returns:
        result: dict with keys:
            train_losses:   np.ndarray, shape=(n_records,), 纯 MSE train loss
            test_losses:    np.ndarray, shape=(n_records,), 纯 MSE test loss
            rho_weights:    np.ndarray, shape=(n_records,), Θ_min at each checkpoint
            rho_spectrals:  np.ndarray, shape=(n_spectral_records,), ρ from spectral slope
            spectral_epochs: np.ndarray, shape=(n_spectral_records,)
            record_epochs:  np.ndarray, shape=(n_records,)
            final_coeffs:   np.ndarray, shape=(K_MAX,), 最终 epoch 的 |c_k|
            final_loss_train: float
            final_loss_test:  float
            final_rho_weight: float
            final_rho_spectral: float
            method_name:    str
            opt_type:       str
            seed:           int
    """
    device = torch.device("cpu")
    func = TARGET_FUNCTIONS[target_name]["func"]

    x_train = generate_train_points(N_TRAIN, device)       # (32, 1)
    y_train = torch.tensor(
        func(x_train.cpu().numpy()), dtype=DTYPE, device=device
    )  # (32, 1)
    x_test = generate_test_points(N_TEST, device)           # (500, 1)
    y_test = torch.tensor(
        func(x_test.cpu().numpy()), dtype=DTYPE, device=device
    )  # (500, 1)
    x_cheb = generate_cheb_eval_points(N_CHEB_EVAL, device) # (200, 1)

    set_seed(seed)
    model = SingleMLP(HIDDEN_SIZE).to(DTYPE).to(device)
    # ★ 用大 init_std 使 ρ_init ≈ 1.5（接近 ρ_ideal），而非默认 Xavier (ρ ≈ 4)
    nn.init.normal_(model.net[0].weight, mean=0.0, std=INIT_STD)

    # ★ 训练标签加噪声制造过拟合压力
    if NOISE_STD > 0:
        noise = torch.randn_like(y_train) * NOISE_STD
        y_train = y_train + noise

    opt_type = method_config["opt_type"]
    if opt_type == "sgd":
        optimizer = torch.optim.SGD(model.parameters(), lr=1e-2)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    crit = nn.MSELoss()

    wd_lambda = method_config["wd_lambda"]
    rho_lambda = method_config["rho_lambda"]
    rho_target = method_config["rho_target"]
    bilateral = method_config.get("bilateral", False)

    n_records = EPOCHS // RECORD_INTERVAL + 1
    train_losses = np.zeros(n_records)
    test_losses = np.zeros(n_records)
    rho_weights = np.zeros(n_records)
    record_epochs = np.zeros(n_records, dtype=int)

    spectral_records = []
    spectral_epoch_list = []

    record_idx = 0

    for epoch in range(EPOCHS + 1):
        # ---- Record ----
        if epoch % RECORD_INTERVAL == 0 and record_idx < n_records:
            model.eval()
            with torch.no_grad():
                pred_train = model(x_train)           # (32, 1)
                pred_test = model(x_test)             # (500, 1)
                mse_train = crit(pred_train, y_train).item()
                mse_test = crit(pred_test, y_test).item()

            theta_min, _ = compute_theta_from_weights(model, B_TANH)

            train_losses[record_idx] = mse_train
            test_losses[record_idx] = mse_test
            rho_weights[record_idx] = theta_min
            record_epochs[record_idx] = epoch
            record_idx += 1

            # ρ_spectral（每 RHO_SPECTRAL_INTERVAL epoch）
            if epoch % RHO_SPECTRAL_INTERVAL == 0:
                with torch.no_grad():
                    y_cheb = model(x_cheb).cpu().numpy().flatten()  # (200,)
                coeffs = get_chebyshev_coeffs(y_cheb)       # (200,)
                slope, _ = calculate_envelope_slope(coeffs)
                rho_s = compute_rho_from_slope(slope)
                spectral_records.append(rho_s)
                spectral_epoch_list.append(epoch)

            model.train()

        if epoch >= EPOCHS:
            break

        # ---- Train step ----
        optimizer.zero_grad()
        pred = model(x_train)  # (32, 1)
        loss = crit(pred, y_train)

        if wd_lambda > 0:
            loss = loss + wd_lambda * compute_wd_penalty(model)

        if rho_lambda > 0 and rho_target is not None:
            effective_rho_lambda = rho_lambda
            if epoch < WARMUP_EPOCHS:
                effective_rho_lambda = 0.0
            elif epoch < WARMUP_EPOCHS + 1000:
                frac = (epoch - WARMUP_EPOCHS) / 1000.0
                effective_rho_lambda = rho_lambda * frac

            if effective_rho_lambda > 0:
                rho_pen, _ = compute_rho_penalty(model, rho_target, bilateral=bilateral)
                loss = loss + effective_rho_lambda * rho_pen

        loss.backward()
        optimizer.step()

        if epoch % 3000 == 0:
            print(f"    [{method_config['name']}][{opt_type}] "
                  f"seed={seed} epoch={epoch:5d} "
                  f"train={train_losses[max(0, record_idx-1)]:.3e} "
                  f"test={test_losses[max(0, record_idx-1)]:.3e}")

    # ---- Final spectral analysis ----
    model.eval()
    with torch.no_grad():
        y_cheb_final = model(x_cheb).cpu().numpy().flatten()  # (200,)
    final_coeffs = get_chebyshev_coeffs(y_cheb_final)  # (200,)
    slope_final, _ = calculate_envelope_slope(final_coeffs)
    rho_spectral_final = compute_rho_from_slope(slope_final)

    train_losses = train_losses[:record_idx]
    test_losses = test_losses[:record_idx]
    rho_weights = rho_weights[:record_idx]
    record_epochs = record_epochs[:record_idx]

    # 保存模型 state_dict 供 fig5 使用
    model_path = (DATA_DIR /
                  f"{target_name}_{method_config['opt_type']}_"
                  f"{method_config['name']}_seed{seed}_model.pt")
    torch.save(model.state_dict(), model_path)

    return {
        "train_losses": train_losses,
        "test_losses": test_losses,
        "rho_weights": rho_weights,
        "rho_spectrals": np.array(spectral_records),
        "spectral_epochs": np.array(spectral_epoch_list, dtype=int),
        "record_epochs": record_epochs,
        "final_coeffs": final_coeffs[:K_MAX],
        "final_loss_train": train_losses[-1],
        "final_loss_test": test_losses[-1],
        "final_rho_weight": rho_weights[-1],
        "final_rho_spectral": rho_spectral_final,
        "method_name": method_config["name"],
        "opt_type": method_config["opt_type"],
        "seed": seed,
    }


# ============================================================
# Plotting
# ============================================================

METHOD_COLORS = {
    "no_reg": "#999999",
    "wd_1e-4": "#0072B2",
    "wd_1e-3": "#009E73",
    "wd_1e-2": "#D55E00",
    "rho_onesided": "#CC79A7",
    "rho_bilateral": "#E69F00",
    "rho_targeted_0.8x": "#56B4E9",
    "rho_targeted_1.0x": "#CC79A7",
    "rho_targeted_1.2x": "#F0E442",
    "rho_targeted_1.5x": "#000000",
}

METHOD_LABELS = {
    "no_reg": "No Reg",
    "wd_1e-4": r"WD $\lambda$=1e-4",
    "wd_1e-3": r"WD $\lambda$=1e-3",
    "wd_1e-2": r"WD $\lambda$=1e-2",
    "rho_onesided": r"$\rho$-tgt (one-sided)",
    "rho_bilateral": r"$\rho$-tgt (bilateral)",
    "rho_targeted_0.8x": r"$\rho$-tgt 0.8$\times$",
    "rho_targeted_1.0x": r"$\rho$-tgt 1.0$\times$",
    "rho_targeted_1.2x": r"$\rho$-tgt 1.2$\times$",
    "rho_targeted_1.5x": r"$\rho$-tgt 1.5$\times$",
}


def _get_color(name):
    return METHOD_COLORS.get(name, "#333333")


def _get_label(name):
    return METHOD_LABELS.get(name, name)


def _aggregate(all_runs, method_name, key):
    """聚合同一方法 across seeds 的某个指标。

    Args:
        all_runs:    dict, (method_name, seed) → result dict
        method_name: str
        key:         str, result dict 中的 key（需为 np.ndarray, shape=(n_records,)）

    Returns:
        mean: np.ndarray, shape=(n_records,)
        std:  np.ndarray, shape=(n_records,)
        epochs: np.ndarray, shape=(n_records,)
    """
    arrays = []
    epochs = None
    for seed in SEEDS:
        k = (method_name, seed)
        if k in all_runs:
            arrays.append(all_runs[k][key])
            if epochs is None:
                epochs = all_runs[k]["record_epochs"]
    if not arrays:
        return None, None, None
    min_len = min(len(a) for a in arrays)
    arrays = [a[:min_len] for a in arrays]
    stacked = np.array(arrays)  # (n_seeds, n_records)
    return stacked.mean(axis=0), stacked.std(axis=0), epochs[:min_len]


def plot_fig1_loss_curves(all_runs, method_names, opt_type, target_name):
    """Fig 1: Train/Test loss curves (mean±std across seeds).

    两个子图：左 train loss，右 test loss。每种方法一条线。
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for mi, mname in enumerate(method_names):
        for ai, key in enumerate(["train_losses", "test_losses"]):
            mean, std, epochs = _aggregate(all_runs, mname, key)
            if mean is None:
                continue
            ax = axes[ai]
            c = _get_color(mname)
            lab = _get_label(mname)
            ax.semilogy(epochs, mean, "-", color=c, linewidth=1.5, label=lab)
            ax.fill_between(epochs, np.clip(mean - std, 1e-15, None),
                            mean + std, color=c, alpha=0.12)

    for ai, title in enumerate(["Train Loss (MSE)", "Test Loss (MSE)"]):
        axes[ai].set_xlabel("Epoch")
        axes[ai].set_ylabel("MSE")
        axes[ai].set_title(title)
        axes[ai].legend(fontsize=7)

    fig.suptitle(f"Loss Curves — {target_name} ({opt_type.upper()})",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig1_{target_name}_{opt_type}_loss_curves"))
    plt.close(fig)


def plot_fig2_rho_evolution(all_runs, method_names, opt_type, target_name, rho_ideal):
    """Fig 2: ρ_weight evolution during training."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    for mname in method_names:
        mean, std, epochs = _aggregate(all_runs, mname, "rho_weights")
        if mean is None:
            continue
        c = _get_color(mname)
        ax.plot(epochs, mean, "-", color=c, linewidth=1.5, label=_get_label(mname))
        ax.fill_between(epochs, mean - std, mean + std, color=c, alpha=0.12)

    ax.axhline(rho_ideal, color="red", linestyle=":", linewidth=1, label=f"$\\rho_{{ideal}}$={rho_ideal:.3f}")
    ax.axvline(WARMUP_EPOCHS, color="gray", linestyle="--", linewidth=0.8, alpha=0.5, label="Warmup end")
    ax.set_xlabel("Epoch")
    ax.set_ylabel(r"$\rho_{weight}$ ($\Theta_{min}$)")
    ax.set_title(f"$\\rho$ Evolution — {target_name} ({opt_type.upper()})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig2_{target_name}_{opt_type}_rho_evolution"))
    plt.close(fig)


def plot_fig3_spectral_decay(all_runs, method_names, opt_type, target_name, rho_ideal):
    """Fig 3: Spectral decay |c_k| vs k at final epoch."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(8, 5))

    func = TARGET_FUNCTIONS[target_name]["func"]
    x_hp = np.cos(np.pi * np.arange(1000) / 999)
    target_coeffs = get_chebyshev_coeffs(func(x_hp))[:K_MAX]
    ax.semilogy(np.arange(K_MAX), target_coeffs, "k--", linewidth=1,
                alpha=0.5, label="Target $|\\hat{c}_k|$")

    for mname in method_names:
        coeffs_list = []
        for seed in SEEDS:
            k = (mname, seed)
            if k in all_runs:
                coeffs_list.append(all_runs[k]["final_coeffs"])
        if not coeffs_list:
            continue
        coeffs_mean = np.mean(coeffs_list, axis=0)  # (K_MAX,)
        c = _get_color(mname)
        ax.semilogy(np.arange(K_MAX), coeffs_mean, "o-", color=c,
                    markersize=2, linewidth=1, label=_get_label(mname))

    ax.set_xlabel("Frequency index $k$")
    ax.set_ylabel("$|c_k|$")
    ax.set_title(f"Spectral Decay — {target_name} ({opt_type.upper()})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig3_{target_name}_{opt_type}_spectral_decay"))
    plt.close(fig)


def plot_fig4_rho_vs_test_loss(all_runs, method_names, opt_type, target_name):
    """Fig 4: ρ_final vs test_loss scatter plot."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    for mname in method_names:
        rhos, losses = [], []
        for seed in SEEDS:
            k = (mname, seed)
            if k in all_runs:
                rhos.append(all_runs[k]["final_rho_weight"])
                losses.append(all_runs[k]["final_loss_test"])
        if not rhos:
            continue
        c = _get_color(mname)
        ax.scatter(rhos, losses, color=c, s=40, edgecolors="k",
                   linewidths=0.3, label=_get_label(mname), zorder=3)

    ax.set_xlabel(r"$\rho_{final}$ ($\Theta_{min}$)")
    ax.set_ylabel("Test Loss (MSE)")
    ax.set_yscale("log")
    ax.set_title(f"$\\rho_{{final}}$ vs Test Loss — {target_name} ({opt_type.upper()})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig4_{target_name}_{opt_type}_rho_vs_test"))
    plt.close(fig)


def plot_fig5_fitted_functions(all_runs, method_names, opt_type, target_name):
    """Fig 5: Fitted functions vs target, one seed representative."""
    setup_plot_style()
    func = TARGET_FUNCTIONS[target_name]["func"]
    x_plot = np.linspace(-1, 1, 500)
    y_true = func(x_plot)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.plot(x_plot, y_true, "k-", linewidth=2, label="Target")

    seed_repr = SEEDS[0]
    for mname in method_names:
        k = (mname, seed_repr)
        if k not in all_runs:
            continue
        res = all_runs[k]
        set_seed(seed_repr)
        model = SingleMLP(HIDDEN_SIZE).to(DTYPE)
        model.load_state_dict(torch.load(
            DATA_DIR / f"{target_name}_{opt_type}_{mname}_seed{seed_repr}_model.pt",
            weights_only=True
        ))
        model.eval()
        with torch.no_grad():
            x_t = torch.tensor(x_plot, dtype=DTYPE).view(-1, 1)
            y_pred = model(x_t).cpu().numpy().flatten()  # (500,)
        c = _get_color(mname)
        ax.plot(x_plot, y_pred, "-", color=c, linewidth=1, alpha=0.8,
                label=_get_label(mname))

    ax.set_xlabel("$x$")
    ax.set_ylabel("$f(x)$")
    ax.set_title(f"Fitted Functions — {target_name} ({opt_type.upper()}, seed={seed_repr})")
    ax.legend(fontsize=7)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig5_{target_name}_{opt_type}_fitted_functions"))
    plt.close(fig)


def plot_fig6_rho_sensitivity(all_runs, opt_type, target_name, rho_ideal):
    """Fig 6: ρ_target sensitivity (test loss vs ρ_target factor)."""
    setup_plot_style()
    fig, ax = plt.subplots(figsize=(7, 5))

    factors = []
    mean_losses = []
    std_losses = []

    for factor in RHO_TARGET_FACTORS:
        mname = f"rho_targeted_{factor}x"
        losses = []
        for seed in SEEDS:
            k = (mname, seed)
            if k in all_runs:
                losses.append(all_runs[k]["final_loss_test"])
        if losses:
            factors.append(factor)
            mean_losses.append(np.mean(losses))
            std_losses.append(np.std(losses))

    if factors:
        ax.errorbar(factors, mean_losses, yerr=std_losses, fmt="o-",
                    color=COLORS[0], markersize=8, capsize=4, linewidth=1.5)

    no_reg_losses = [all_runs[("no_reg", s)]["final_loss_test"]
                     for s in SEEDS if ("no_reg", s) in all_runs]
    if no_reg_losses:
        ax.axhline(np.mean(no_reg_losses), color="gray", linestyle=":",
                   linewidth=1, label=f"No Reg (mean={np.mean(no_reg_losses):.3e})")

    ax.set_xlabel(r"$\rho_{target} / \rho_{ideal}$")
    ax.set_ylabel("Test Loss (MSE)")
    ax.set_yscale("log")
    ax.set_title(f"$\\rho_{{target}}$ Sensitivity — {target_name} ({opt_type.upper()})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig6_{target_name}_{opt_type}_rho_sensitivity"))
    plt.close(fig)


# ============================================================
# Summary Table
# ============================================================

def build_summary_table(all_runs, method_names, opt_type, target_name):
    """Build summary table: method, mean±std of train/test/ρ across seeds.

    Returns:
        list of dict, each with keys: method, train_loss, test_loss,
                                       rho_weight, rho_spectral, gen_gap
    """
    rows = []
    for mname in method_names:
        trains, tests, rws, rss = [], [], [], []
        for seed in SEEDS:
            k = (mname, seed)
            if k in all_runs:
                trains.append(all_runs[k]["final_loss_train"])
                tests.append(all_runs[k]["final_loss_test"])
                rws.append(all_runs[k]["final_rho_weight"])
                rss.append(all_runs[k]["final_rho_spectral"])
        if not trains:
            continue
        rows.append({
            "method": mname,
            "opt_type": opt_type,
            "target": target_name,
            "train_loss": f"{np.mean(trains):.3e} ± {np.std(trains):.3e}",
            "test_loss": f"{np.mean(tests):.3e} ± {np.std(tests):.3e}",
            "rho_weight": f"{np.mean(rws):.3f} ± {np.std(rws):.3f}",
            "rho_spectral": f"{np.mean(rss):.3f} ± {np.std(rss):.3f}",
            "gen_gap": f"{np.mean(tests)/np.mean(trains):.1f}x",
            "test_loss_mean": np.mean(tests),
        })
    return rows


# ============================================================
# Smoke Test
# ============================================================

def smoke_test():
    """快速验证：2 methods × 1 seed × 2000 epochs。"""
    print("=" * 60)
    print("SMOKE TEST: Exp H+ — 2 methods, 1 seed, 2000 epochs")
    print("=" * 60)

    global EPOCHS, WARMUP_EPOCHS
    orig_epochs, orig_warmup = EPOCHS, WARMUP_EPOCHS
    EPOCHS = 2000
    WARMUP_EPOCHS = 500

    target_name = "runge_0.2"
    rho_ideal = TARGET_FUNCTIONS[target_name]["rho_ideal"]
    seed = SEEDS[0]

    for opt_type in ["sgd", "adam"]:
        configs = [
            {"name": "no_reg", "opt_type": opt_type,
             "wd_lambda": 0.0, "rho_lambda": 0.0, "rho_target": None, "bilateral": False},
            {"name": "rho_bilateral", "opt_type": opt_type,
             "wd_lambda": 0.0, "rho_lambda": 1.0, "rho_target": rho_ideal, "bilateral": True},
        ]
        for cfg in configs:
            print(f"\n--- {cfg['name']} ({opt_type}) ---")
            res = train_single_run(target_name, seed, cfg)
            print(f"  Final train loss: {res['final_loss_train']:.3e}")
            print(f"  Final test loss:  {res['final_loss_test']:.3e}")
            print(f"  Final ρ_weight:   {res['final_rho_weight']:.4f}")
            print(f"  Final ρ_spectral: {res['final_rho_spectral']:.4f}")
            print(f"  Records: {len(res['record_epochs'])}")

    EPOCHS, WARMUP_EPOCHS = orig_epochs, orig_warmup
    print("\nSmoke test PASSED ✓")


# ============================================================
# Full Experiment
# ============================================================

def run_full_experiment():
    t0 = time.time()
    print("=" * 60)
    print("Exp H+: ρ-targeted Regularization (Dual-Track)")
    print("=" * 60)

    target_configs = {
        "runge_0.2": TARGET_FUNCTIONS["runge_0.2"]["rho_ideal"],
        "runge_0.5": TARGET_FUNCTIONS["runge_0.5"]["rho_ideal"],
    }

    all_results = {}
    all_summaries = []

    for target_name, rho_ideal in target_configs.items():
        for opt_type in ["sgd", "adam"]:
            print(f"\n{'━' * 50}")
            print(f"Target: {target_name} | Optimizer: {opt_type.upper()}")
            print(f"{'━' * 50}")

            method_configs = build_method_configs(opt_type, rho_ideal)
            method_names = [c["name"] for c in method_configs]
            all_runs = {}

            for cfg in method_configs:
                print(f"\n  Method: {cfg['name']}")
                for seed in SEEDS:
                    print(f"    Seed {seed}:")
                    res = train_single_run(target_name, seed, cfg)
                    all_runs[(cfg["name"], seed)] = res

                    np.savez_compressed(
                        DATA_DIR / f"{target_name}_{opt_type}_{cfg['name']}_seed{seed}.npz",
                        train_losses=res["train_losses"],
                        test_losses=res["test_losses"],
                        rho_weights=res["rho_weights"],
                        record_epochs=res["record_epochs"],
                        final_coeffs=res["final_coeffs"],
                    )

                    # model state_dict 已在 train_single_run 中自动保存

            # ρ_target sensitivity (only Runge-0.2, only SGD for theory purity)
            if target_name == "runge_0.2":
                sens_configs = build_rho_sensitivity_configs(opt_type, rho_ideal)
                for cfg in sens_configs:
                    if cfg["name"] == "rho_targeted_1.0x":
                        continue  # already run above
                    print(f"\n  Sensitivity: {cfg['name']}")
                    for seed in SEEDS:
                        print(f"    Seed {seed}:")
                        res = train_single_run(target_name, seed, cfg)
                        all_runs[(cfg["name"], seed)] = res

            # ---- Plotting ----
            print(f"\n  Generating figures for {target_name}/{opt_type}...")
            plot_fig1_loss_curves(all_runs, method_names, opt_type, target_name)
            plot_fig2_rho_evolution(all_runs, method_names, opt_type, target_name, rho_ideal)
            plot_fig3_spectral_decay(all_runs, method_names, opt_type, target_name, rho_ideal)
            plot_fig4_rho_vs_test_loss(all_runs, method_names, opt_type, target_name)

            if target_name == "runge_0.2":
                sens_names = [f"rho_targeted_{f}x" for f in RHO_TARGET_FACTORS]
                plot_fig6_rho_sensitivity(all_runs, opt_type, target_name, rho_ideal)

            # ---- Summary ----
            rows = build_summary_table(all_runs, method_names, opt_type, target_name)
            all_summaries.extend(rows)

            key = f"{target_name}_{opt_type}"
            all_results[key] = {
                "runs": {f"{mn}_{s}": {
                    "train": float(all_runs[(mn, s)]["final_loss_train"]),
                    "test": float(all_runs[(mn, s)]["final_loss_test"]),
                    "rho_w": float(all_runs[(mn, s)]["final_rho_weight"]),
                    "rho_s": float(all_runs[(mn, s)]["final_rho_spectral"]),
                } for mn in method_names for s in SEEDS if (mn, s) in all_runs},
            }

    # ---- Save summary ----
    with open(DATA_DIR / "summary.json", "w") as f:
        json.dump({"summaries": all_summaries, "details": all_results},
                  f, indent=2, default=str)

    # ---- Print summary ----
    print("\n" + "=" * 80)
    print("SUMMARY TABLE")
    print("=" * 80)
    print(f"{'Method':<22} {'Opt':<5} {'Target':<12} {'Train Loss':<20} "
          f"{'Test Loss':<20} {'ρ_weight':<16} {'Gap':<8}")
    print("-" * 105)
    for row in all_summaries:
        print(f"{row['method']:<22} {row['opt_type']:<5} {row['target']:<12} "
              f"{row['train_loss']:<20} {row['test_loss']:<20} "
              f"{row['rho_weight']:<16} {row['gen_gap']:<8}")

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
        run_full_experiment()
