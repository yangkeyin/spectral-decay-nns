"""
2D INR Demo: ρ-aware 初始化在 2D 隐式神经表示中的验证

★ 理论背景：
  前面所有实验都在 1D 函数上。本实验证明 ρ-aware 初始化在 2D 任务上也有效，
  脱离"1D toy problem"的局限。

★ 目标函数（经审阅修订——使用 2D Runge 保证 ρ_target 可定义）：
  f(x, y) = 1 / (1 + (x/β)² + (y/β)²)
  奇点在 x² + y² = -β²，沿径向的奇点距实域距离 = β
  → ρ_ideal = β + √(β² + 1)，与 1D Runge 一致

★ ρ-aware init 2D 推广：
  第一层 Linear(2, H)，每个神经元有 2 个权重 w₁, w₂。
  有效权重 |w_eff| = √(w₁² + w₂²)，理论上 Θ_l = B/|w_eff| + √(1+(B/|w_eff|)²)。
  若 w₁, w₂ ~ N(0, σ²) iid，|w_eff| 服从 Rayleigh 分布：E[|w_eff|] = σ√(π/2)。
  为使 E[|w_eff|] = |w|_optimal（1D 公式），需：
    σ = |w|_optimal · √(2/π) ≈ 0.7979 · |w|_optimal

★ 模型（经审阅修订——用单隐层保持理论一致）：
  Linear(2, 512) → Tanh → Linear(512, 1)
  （2D 需要更大容量，512 足以拟合 128×128）

★ 对比方案（3 种 init × 2 目标 × 5 seeds = 30 runs）：
  | 方法       | init_std                  |
  |-----------|---------------------------|
  | ρ-aware   | σ = |w|_opt · √(2/π)       |
  | Xavier    | xavier_normal_(gain=5/3)   |
  | Small     | 0.1                       |

Output:
  results/exp_2d_inr/figures/  — figures (PNG + PDF)
  results/exp_2d_inr/data/     — numerical results (.npz)
"""

import sys
import json
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.config import SEEDS, ACTIVATION_B, set_seed
from utils.plotting import setup_paper_style as setup_plot_style, save_figure

# ============================================================
# Configuration
# ============================================================

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "exp_2d_inr"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"
for d in [RESULT_DIR, FIGURE_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

HIDDEN_SIZE = 512       # 2D 任务需要更大容量
INPUT_DIM = 2           # (x, y)
RESOLUTION = 128        # 128×128 像素
DTYPE = torch.float64
RECORD_INTERVAL = 100   # 每 100 epoch 记录
EPOCHS = 10000
LR = 1e-3

B_TANH = ACTIVATION_B["tanh"]  # π/2

# 2D 目标函数配置
TARGET_2D_CONFIGS = {
    "runge2d_0.3": {
        "beta": 0.3,
        "rho_ideal": 0.3 + np.sqrt(0.3**2 + 1),  # ≈ 1.344
        "description": "2D Runge 1/(1+(x/0.3)²+(y/0.3)²), medium difficulty",
    },
    "runge2d_0.5": {
        "beta": 0.5,
        "rho_ideal": 0.5 + np.sqrt(0.5**2 + 1),  # ≈ 1.618
        "description": "2D Runge 1/(1+(x/0.5)²+(y/0.5)²), easier",
    },
}

TARGET_2D_NAMES = ["runge2d_0.3", "runge2d_0.5"]


# ============================================================
# 2D 单隐层 MLP
# ============================================================

class SingleMLP2D(nn.Module):
    """2D 单隐层 MLP: Linear(2, H) → Tanh → Linear(H, 1)。

    理论精确适用于单隐层。与 1D SingleMLP 的区别仅在输入维度。

    Args:
        hidden_size: int, 隐藏层宽度 (如 512)

    Forward:
        Input:  x, shape=(N, 2), 2D 坐标 (x, y) ∈ [-1,1]²
        Output: y, shape=(N, 1), 函数值
    """

    def __init__(self, hidden_size=512):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(INPUT_DIM, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        """
        Args:
            x: torch.Tensor, shape=(N, 2)
        Returns:
            torch.Tensor, shape=(N, 1)
        """
        return self.net(x)


# ============================================================
# 2D 目标函数
# ============================================================

def runge_2d(xy, beta):
    """2D Runge 函数: f(x,y) = 1 / (1 + (x/β)² + (y/β)²)。

    奇点在 x² + y² = -β²（复域），沿径向距实域距离 = β。
    ρ_ideal = β + √(β² + 1)。

    Args:
        xy:   np.ndarray, shape=(N, 2), 每行是 (x, y) 坐标
        beta: float, 控制奇点距离（越小越难拟合）

    Returns:
        f:    np.ndarray, shape=(N,), 函数值
    """
    x, y = xy[:, 0], xy[:, 1]
    return 1.0 / (1.0 + (x / beta) ** 2 + (y / beta) ** 2)


# ============================================================
# ρ-aware init 2D 推广
# ============================================================

def compute_rho_aware_init_std_2d(rho_ideal, B=B_TANH, input_dim=INPUT_DIM):
    """从 ρ_ideal 反推 2D 单隐层 MLP 的最优 init_std（每个分量的 σ）。

    推导：
      1D: |w|_optimal = 2Bρ / (ρ² - 1)
      2D: |w_eff| = √(w₁² + w₂²)，若 w_i ~ N(0, σ²) iid：
          |w_eff| ~ Rayleigh(σ)，E[|w_eff|] = σ · √(π/2) ≈ 1.2533σ
      要求 E[|w_eff|] = |w|_optimal：
          σ = |w|_optimal / √(π/2) = |w|_optimal · √(2/π) ≈ 0.7979 · |w|_optimal

    Args:
        rho_ideal: float, 目标 Bernstein 椭圆参数
        B:         float, 激活函数奇点距离 (tanh: π/2)
        input_dim: int, 输入维度 (2 for 2D)

    Returns:
        sigma:      float, 每个权重分量的 init_std
        w_optimal:  float, 理论最优 |w_eff| 值（与 1D 相同）
    """
    r = (rho_ideal**2 - 1) / (2 * rho_ideal)
    w_optimal = B / r

    # Rayleigh 修正：E[||w||_2] = σ√(π/2) for 2D
    sigma = w_optimal * np.sqrt(2.0 / np.pi)

    return sigma, w_optimal


def compute_theta_2d(model, B=B_TANH):
    """从 2D 单隐层 MLP 的第一层权重计算 Θ（用 L2 范数）。

    Args:
        model: SingleMLP2D
        B:     float, 激活函数奇点距离

    Returns:
        theta_min: float, min(Θ_l) over all neurons
        theta_all: np.ndarray, shape=(H,), 每个神经元的 Θ_l
    """
    first_layer = model.net[0]  # Linear(2, H)
    w = first_layer.weight.detach().cpu().numpy()  # shape: (H, 2)
    w_eff = np.linalg.norm(w, axis=1)              # shape: (H,), L2 norm per neuron
    w_eff = np.maximum(w_eff, 1e-10)

    ratio = B / w_eff                               # shape: (H,)
    theta_all = ratio + np.sqrt(1 + ratio**2)       # shape: (H,)
    theta_min = np.min(theta_all)

    return theta_min, theta_all


# ============================================================
# 初始化配置
# ============================================================

def get_init_configs_2d(target_name):
    """获取 2D INR 的初始化方法配置。

    Args:
        target_name: str, 如 "runge2d_0.3"

    Returns:
        list of dict, 每个包含 name, init_std, init_type, color
    """
    rho_ideal = TARGET_2D_CONFIGS[target_name]["rho_ideal"]
    sigma, w_opt = compute_rho_aware_init_std_2d(rho_ideal)

    configs = [
        {
            "name": "rho_aware",
            "init_std": sigma,
            "init_type": "custom",
            "color": "#E69F00",
        },
        {
            "name": "xavier",
            "init_std": None,
            "init_type": "xavier",
            "color": "#0072B2",
        },
        {
            "name": "small_0.1",
            "init_std": 0.1,
            "init_type": "custom",
            "color": "#56B4E9",
        },
    ]
    return configs


INIT_METHOD_LABELS_2D = {
    "rho_aware": r"$\rho$-aware (ours)",
    "xavier": "Xavier (tanh)",
    "small_0.1": "Small (std=0.1)",
}


def create_model_2d(hidden_size, init_config, seed):
    """创建 SingleMLP2D 并初始化第一层权重。

    Args:
        hidden_size: int
        init_config: dict
        seed:        int

    Returns:
        model:      SingleMLP2D, dtype=float64
        actual_std: float
    """
    set_seed(seed)
    model = SingleMLP2D(hidden_size)
    first_layer = model.net[0]  # Linear(2, H)

    init_type = init_config["init_type"]
    if init_type == "custom":
        std = init_config["init_std"]
        nn.init.normal_(first_layer.weight, mean=0.0, std=std)
        actual_std = std
    elif init_type == "xavier":
        nn.init.xavier_normal_(first_layer.weight, gain=5.0 / 3.0)
        actual_std = first_layer.weight.std().item()
    else:
        raise ValueError(f"Unknown init_type: {init_type}")

    return model.to(torch.device("cpu")).to(DTYPE), actual_std


# ============================================================
# 数据生成
# ============================================================

def generate_2d_grid(resolution):
    """生成 2D 均匀网格坐标和对应索引。

    Args:
        resolution: int, 每个轴的采样点数 (如 128)

    Returns:
        xy:    np.ndarray, shape=(resolution², 2), 所有像素的 (x, y) 坐标
        x_1d:  np.ndarray, shape=(resolution,), x 轴坐标
        y_1d:  np.ndarray, shape=(resolution,), y 轴坐标
    """
    x_1d = np.linspace(-1, 1, resolution)
    y_1d = np.linspace(-1, 1, resolution)
    X, Y = np.meshgrid(x_1d, y_1d, indexing='ij')  # (res, res) each
    xy = np.stack([X.flatten(), Y.flatten()], axis=1)  # (res², 2)
    return xy, x_1d, y_1d


def compute_psnr(pred, target):
    """计算 PSNR（峰值信噪比）。

    PSNR = 10 · log10(max_val² / MSE)
    对归一化到 [0,1] 的图像，max_val = 1。
    但这里函数值不在 [0,1]，所以用 data_range = max - min。

    Args:
        pred:   np.ndarray, 预测值
        target: np.ndarray, 真实值（形状与 pred 相同）

    Returns:
        psnr: float, dB 值
    """
    mse = np.mean((pred - target) ** 2)
    if mse < 1e-20:
        return 100.0
    data_range = target.max() - target.min()
    return 10.0 * np.log10(data_range ** 2 / mse)


# ============================================================
# 训练
# ============================================================

def train_2d_inr(target_name, seed, init_config):
    """训练 2D INR 并追踪 PSNR、loss、Θ。

    Args:
        target_name: str, 如 "runge2d_0.3"
        seed:        int
        init_config: dict

    Returns:
        result: dict with keys:
            record_epochs:  np.ndarray, shape=(n_records,)
            record_losses:  np.ndarray, shape=(n_records,), MSE
            record_psnrs:   np.ndarray, shape=(n_records,), PSNR (dB)
            theta_init:     float
            theta_final:    float
            final_pred:     np.ndarray, shape=(res, res), 最终重建图像
            target_image:   np.ndarray, shape=(res, res), 目标图像
            final_psnr:     float
            final_loss:     float
            init_name:      str
            actual_std:     float
    """
    device = torch.device("cpu")
    beta = TARGET_2D_CONFIGS[target_name]["beta"]

    # 数据：128×128 网格，全做训练集
    xy_np, x_1d, y_1d = generate_2d_grid(RESOLUTION)  # (16384, 2)
    target_np = runge_2d(xy_np, beta)                   # (16384,)
    target_image = target_np.reshape(RESOLUTION, RESOLUTION)  # (128, 128)

    x_train = torch.tensor(xy_np, dtype=DTYPE, device=device)      # (16384, 2)
    y_train = torch.tensor(target_np, dtype=DTYPE, device=device).view(-1, 1)  # (16384, 1)

    model, actual_std = create_model_2d(HIDDEN_SIZE, init_config, seed)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    theta_init, _ = compute_theta_2d(model)

    n_records = EPOCHS // RECORD_INTERVAL + 1
    record_epochs = np.zeros(n_records, dtype=int)
    record_losses = np.zeros(n_records)
    record_psnrs = np.zeros(n_records)
    record_idx = 0

    for epoch in range(EPOCHS + 1):
        if epoch % RECORD_INTERVAL == 0 and record_idx < n_records:
            model.eval()
            with torch.no_grad():
                pred = model(x_train).cpu().numpy().flatten()  # (16384,)
                mse = np.mean((pred - target_np) ** 2)
                psnr = compute_psnr(pred, target_np)

            record_epochs[record_idx] = epoch
            record_losses[record_idx] = mse
            record_psnrs[record_idx] = psnr
            record_idx += 1
            model.train()

        if epoch >= EPOCHS:
            break

        optimizer.zero_grad()
        loss = criterion(model(x_train), y_train)
        loss.backward()
        optimizer.step()

        if epoch % 2000 == 0:
            print(f"    [{init_config['name']}] seed={seed} epoch={epoch:5d} "
                  f"loss={loss.item():.3e}")

    record_epochs = record_epochs[:record_idx]
    record_losses = record_losses[:record_idx]
    record_psnrs = record_psnrs[:record_idx]

    # 最终预测
    model.eval()
    with torch.no_grad():
        final_pred = model(x_train).cpu().numpy().flatten()  # (16384,)

    final_image = final_pred.reshape(RESOLUTION, RESOLUTION)  # (128, 128)
    final_psnr = compute_psnr(final_pred, target_np)
    final_loss = np.mean((final_pred - target_np) ** 2)

    theta_final, _ = compute_theta_2d(model)

    return {
        "record_epochs": record_epochs,
        "record_losses": record_losses,
        "record_psnrs": record_psnrs,
        "theta_init": theta_init,
        "theta_final": theta_final,
        "final_pred": final_image,
        "target_image": target_image,
        "final_psnr": final_psnr,
        "final_loss": final_loss,
        "init_name": init_config["name"],
        "actual_std": actual_std,
    }


# ============================================================
# Plotting
# ============================================================

def _label_2d(name):
    return INIT_METHOD_LABELS_2D.get(name, name)


def plot_fig1_visual_comparison(all_results, target_name):
    """Fig 1: 视觉对比 — GT + 各方法重建 + 误差热力图。

    布局：2 行 × (1 + n_methods) 列
      第 1 行：图像（GT + 各方法重建）
      第 2 行：误差热力图（|pred - GT|）

    Args:
        all_results: dict, (target_name, init_name, seed) → result
        target_name: str
    """
    setup_plot_style()
    configs = get_init_configs_2d(target_name)
    n_methods = len(configs)
    seed_repr = SEEDS[0]

    fig, axes = plt.subplots(2, n_methods + 1, figsize=(4 * (n_methods + 1), 8))

    # GT
    key0 = (target_name, configs[0]["name"], seed_repr)
    if key0 not in all_results:
        plt.close(fig)
        return
    gt = all_results[key0]["target_image"]  # (128, 128)

    axes[0, 0].imshow(gt, cmap="viridis", extent=[-1, 1, -1, 1], origin="lower")
    axes[0, 0].set_title("Ground Truth", fontsize=10)
    axes[1, 0].axis("off")
    axes[1, 0].text(0.5, 0.5, "Reference", ha="center", va="center",
                    fontsize=10, transform=axes[1, 0].transAxes)

    # 统一 error colorbar 范围
    vmax_err = 0
    for ci, cfg in enumerate(configs):
        key = (target_name, cfg["name"], seed_repr)
        if key in all_results:
            err = np.abs(all_results[key]["final_pred"] - gt)
            vmax_err = max(vmax_err, err.max())

    for ci, cfg in enumerate(configs):
        key = (target_name, cfg["name"], seed_repr)
        if key not in all_results:
            continue
        res = all_results[key]
        pred_img = res["final_pred"]   # (128, 128)
        err_img = np.abs(pred_img - gt)  # (128, 128)

        axes[0, ci + 1].imshow(pred_img, cmap="viridis",
                                extent=[-1, 1, -1, 1], origin="lower")
        axes[0, ci + 1].set_title(
            f"{_label_2d(cfg['name'])}\nPSNR={res['final_psnr']:.1f} dB",
            fontsize=9)

        im = axes[1, ci + 1].imshow(err_img, cmap="hot",
                                     extent=[-1, 1, -1, 1], origin="lower",
                                     vmin=0, vmax=vmax_err)
        axes[1, ci + 1].set_title("$|\\hat{f} - f|$", fontsize=9)

    fig.colorbar(im, ax=axes[1, :], shrink=0.6, label="Absolute Error")

    beta = TARGET_2D_CONFIGS[target_name]["beta"]
    fig.suptitle(f"2D INR Reconstruction — Runge2D (β={beta}), seed={seed_repr}",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig1_{target_name}_visual_comparison"))
    plt.close(fig)


def plot_fig2_psnr_curves(all_results, target_names):
    """Fig 2: PSNR 收敛曲线（mean ± std across seeds）。

    1×2 子图，每个子图 = 1 个 2D 目标函数。

    Args:
        all_results: dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, len(target_names), figsize=(7 * len(target_names), 5))
    if len(target_names) == 1:
        axes = [axes]

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs_2d(tname)

        for cfg in configs:
            curves = []
            epochs = None
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    curves.append(all_results[key]["record_psnrs"])
                    if epochs is None:
                        epochs = all_results[key]["record_epochs"]
            if not curves or epochs is None:
                continue

            min_len = min(len(c) for c in curves)
            stacked = np.array([c[:min_len] for c in curves])
            mean_c = stacked.mean(axis=0)
            std_c = stacked.std(axis=0)

            ax.plot(epochs[:min_len], mean_c, "-", color=cfg["color"],
                    linewidth=1.5, label=_label_2d(cfg["name"]))
            ax.fill_between(epochs[:min_len], mean_c - std_c, mean_c + std_c,
                            color=cfg["color"], alpha=0.15)

        beta = TARGET_2D_CONFIGS[tname]["beta"]
        rho = TARGET_2D_CONFIGS[tname]["rho_ideal"]
        ax.set_xlabel("Epoch")
        ax.set_ylabel("PSNR (dB)")
        ax.set_title(f"Runge2D (β={beta}, $\\rho_{{ideal}}$={rho:.3f})")
        ax.legend(fontsize=8)

    fig.suptitle("PSNR Convergence: ρ-aware Init vs Baselines (2D INR)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig2_psnr_curves"))
    plt.close(fig)


def plot_fig3_radial_spectrum(all_results, target_name):
    """Fig 3: 径向频谱分析 — 2D FFT 后按径向平均。

    对比 GT 和各方法的径向功率谱。

    Args:
        all_results: dict
        target_name: str
    """
    setup_plot_style()
    configs = get_init_configs_2d(target_name)
    seed_repr = SEEDS[0]

    fig, ax = plt.subplots(figsize=(8, 5))

    key0 = (target_name, configs[0]["name"], seed_repr)
    if key0 not in all_results:
        plt.close(fig)
        return
    gt = all_results[key0]["target_image"]  # (128, 128)

    def radial_profile(image):
        """计算 2D FFT 的径向平均功率谱。

        Args:
            image: np.ndarray, shape=(H, W), 2D 图像

        Returns:
            radii: np.ndarray, shape=(max_radius,), 频率半径
            profile: np.ndarray, shape=(max_radius,), 对应的平均功率
        """
        fft2 = np.fft.fftshift(np.fft.fft2(image))
        power = np.abs(fft2) ** 2  # (H, W)
        H, W = power.shape
        cy, cx = H // 2, W // 2
        Y, X = np.ogrid[:H, :W]
        r = np.sqrt((X - cx) ** 2 + (Y - cy) ** 2).astype(int)
        max_r = min(cy, cx)
        profile = np.zeros(max_r)
        for ri in range(max_r):
            mask = r == ri
            if mask.any():
                profile[ri] = power[mask].mean()
        return np.arange(max_r), profile

    radii_gt, prof_gt = radial_profile(gt)
    ax.semilogy(radii_gt, prof_gt, "k--", linewidth=2, alpha=0.7, label="Ground Truth")

    for cfg in configs:
        key = (target_name, cfg["name"], seed_repr)
        if key not in all_results:
            continue
        pred = all_results[key]["final_pred"]  # (128, 128)
        radii, prof = radial_profile(pred)
        ax.semilogy(radii, prof, "-", color=cfg["color"], linewidth=1.5,
                    label=_label_2d(cfg["name"]))

    ax.set_xlabel("Radial Frequency")
    ax.set_ylabel("Power Spectrum (log)")
    beta = TARGET_2D_CONFIGS[target_name]["beta"]
    ax.set_title(f"Radial Power Spectrum — Runge2D (β={beta})")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / f"fig3_{target_name}_radial_spectrum"))
    plt.close(fig)


def plot_fig4_psnr_bar(all_results, target_names):
    """Fig 4: 最终 PSNR 柱状图。

    Args:
        all_results: dict
        target_names: list of str
    """
    setup_plot_style()
    fig, axes = plt.subplots(1, len(target_names),
                             figsize=(6 * len(target_names), 5))
    if len(target_names) == 1:
        axes = [axes]

    for ti, tname in enumerate(target_names):
        ax = axes[ti]
        configs = get_init_configs_2d(tname)

        means, stds_val, colors = [], [], []
        for cfg in configs:
            psnrs = []
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key in all_results:
                    psnrs.append(all_results[key]["final_psnr"])
            if psnrs:
                means.append(np.mean(psnrs))
                stds_val.append(np.std(psnrs))
            else:
                means.append(0)
                stds_val.append(0)
            colors.append(cfg["color"])

        x_pos = np.arange(len(configs))
        ax.bar(x_pos, means, yerr=stds_val, color=colors,
               alpha=0.85, capsize=4, edgecolor="black", linewidth=0.5)
        ax.set_xticks(x_pos)
        ax.set_xticklabels([_label_2d(c["name"]) for c in configs],
                           rotation=15, ha="right", fontsize=8)
        ax.set_ylabel("Final PSNR (dB)")
        beta = TARGET_2D_CONFIGS[tname]["beta"]
        rho = TARGET_2D_CONFIGS[tname]["rho_ideal"]
        ax.set_title(f"Runge2D (β={beta}, $\\rho$={rho:.3f})")

    fig.suptitle("Final PSNR: ρ-aware Init vs Baselines (2D INR)",
                 fontsize=13, y=1.02)
    fig.tight_layout()
    save_figure(fig, str(FIGURE_DIR / "fig4_final_psnr_bar"))
    plt.close(fig)


# ============================================================
# Summary
# ============================================================

def build_summary_2d(all_results, target_names):
    """构建 2D INR 汇总。

    Returns:
        list of dict
    """
    rows = []
    for tname in target_names:
        configs = get_init_configs_2d(tname)
        for cfg in configs:
            psnrs, losses, thetas_i, thetas_f = [], [], [], []
            for s in SEEDS:
                key = (tname, cfg["name"], s)
                if key not in all_results:
                    continue
                res = all_results[key]
                psnrs.append(res["final_psnr"])
                losses.append(res["final_loss"])
                thetas_i.append(res["theta_init"])
                thetas_f.append(res["theta_final"])

            if not psnrs:
                continue
            rows.append({
                "target": tname,
                "method": cfg["name"],
                "psnr": f"{np.mean(psnrs):.2f} ± {np.std(psnrs):.2f}",
                "psnr_mean": float(np.mean(psnrs)),
                "loss": f"{np.mean(losses):.3e} ± {np.std(losses):.3e}",
                "theta_init": f"{np.mean(thetas_i):.3f} ± {np.std(thetas_i):.3f}",
                "theta_final": f"{np.mean(thetas_f):.3f} ± {np.std(thetas_f):.3f}",
            })
    return rows


# ============================================================
# Smoke Test
# ============================================================

def smoke_test():
    """快速验证：2 methods × 1 target × 1 seed × 1000 epochs。"""
    print("=" * 60)
    print("SMOKE TEST: 2D INR — 2 methods, 1 target, 1000 epochs")
    print("=" * 60)

    global EPOCHS
    orig = EPOCHS
    EPOCHS = 1000

    tname = "runge2d_0.5"
    seed = SEEDS[0]
    configs = get_init_configs_2d(tname)

    rho_ideal = TARGET_2D_CONFIGS[tname]["rho_ideal"]
    sigma, w_opt = compute_rho_aware_init_std_2d(rho_ideal)
    print(f"\nρ_ideal = {rho_ideal:.4f}")
    print(f"|w|_optimal = {w_opt:.4f}")
    print(f"σ (per component) = {sigma:.4f}")
    print(f"E[|w_eff|] = σ√(π/2) = {sigma * np.sqrt(np.pi/2):.4f}")

    for cfg in [configs[0], configs[1]]:  # rho_aware, xavier
        print(f"\n--- {cfg['name']} ---")
        res = train_2d_inr(tname, seed, cfg)
        print(f"  Actual std: {res['actual_std']:.4f}")
        print(f"  Θ_init  = {res['theta_init']:.4f}")
        print(f"  Θ_final = {res['theta_final']:.4f}")
        print(f"  Final loss: {res['final_loss']:.3e}")
        print(f"  Final PSNR: {res['final_psnr']:.2f} dB")

    EPOCHS = orig
    print("\nSmoke test PASSED ✓")


# ============================================================
# Full Experiment
# ============================================================

def main():
    t0 = time.time()
    print("=" * 60)
    print("2D INR Demo: ρ-aware Initialization in 2D")
    print("=" * 60)

    # 打印 ρ-aware init 计算
    print("\n2D ρ-aware init_std (per component):")
    for tname in TARGET_2D_NAMES:
        rho = TARGET_2D_CONFIGS[tname]["rho_ideal"]
        sigma, w_opt = compute_rho_aware_init_std_2d(rho)
        print(f"  {tname}: ρ_ideal={rho:.4f}, |w|_opt={w_opt:.4f}, "
              f"σ={sigma:.4f}, E[|w|]={sigma*np.sqrt(np.pi/2):.4f}")

    all_results = {}

    for tname in TARGET_2D_NAMES:
        print(f"\n{'━' * 50}")
        print(f"Target: {tname}")
        print(f"{'━' * 50}")

        configs = get_init_configs_2d(tname)

        for cfg in configs:
            print(f"\n  Method: {cfg['name']}")
            for seed in SEEDS:
                print(f"    Seed {seed}:")
                res = train_2d_inr(tname, seed, cfg)
                all_results[(tname, cfg["name"], seed)] = res

                np.savez_compressed(
                    DATA_DIR / f"{tname}_{cfg['name']}_seed{seed}.npz",
                    record_epochs=res["record_epochs"],
                    record_losses=res["record_losses"],
                    record_psnrs=res["record_psnrs"],
                    theta_init=np.array([res["theta_init"]]),
                    theta_final=np.array([res["theta_final"]]),
                    final_psnr=np.array([res["final_psnr"]]),
                    final_loss=np.array([res["final_loss"]]),
                    final_pred_2d=res["final_pred"],
                    target_image=res["target_image"],
                )

    # Plotting
    print("\nGenerating figures...")
    for tname in TARGET_2D_NAMES:
        plot_fig1_visual_comparison(all_results, tname)
        plot_fig3_radial_spectrum(all_results, tname)
    plot_fig2_psnr_curves(all_results, TARGET_2D_NAMES)
    plot_fig4_psnr_bar(all_results, TARGET_2D_NAMES)

    # Summary
    rows = build_summary_2d(all_results, TARGET_2D_NAMES)
    print("\n" + "=" * 100)
    print("SUMMARY: 2D INR")
    print("=" * 100)
    print(f"{'Target':<16} {'Method':<15} {'PSNR (dB)':<18} {'Loss':<20} {'Θ_init':<18}")
    print("-" * 100)
    for row in rows:
        print(f"{row['target']:<16} {row['method']:<15} {row['psnr']:<18} "
              f"{row['loss']:<20} {row['theta_init']:<18}")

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
