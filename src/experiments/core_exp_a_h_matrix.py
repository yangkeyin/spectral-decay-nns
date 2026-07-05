"""
Core Experiment A: Direct Verification of H Matrix Graded Structure

Central experiment of the paper. We directly compute the GFS (Generalized
Fourier Series) Jacobian matrix H and verify eigenvalues decay as Θ^{-2k}.

Theoretical chain:
  σ analytic → ∂c_k/∂θ ~ Θ^{-k} (Trefethen) → H_{kk'} ~ Θ^{-(k+k')}
  → H = DBD (Graded) → λ_k(H) ≤ C · Θ^{-2k} → low-freq bias

Where Θ_min = min_l { B/|w_l| + √(1 + (B/|w_l|)²) }, B = π/2 for tanh.

Experiments:
  3 Runge functions × 5 seeds × 7-9 checkpoints.

Output:
  results/core_exp_a/figures/  — publication-quality figures
  results/core_exp_a/data/     — numerical results (.npz)
"""

import sys
import json
import time
import torch
import torch.nn as nn
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.ticker
from pathlib import Path
from sklearn.linear_model import LinearRegression

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from utils.models import SingleMLP
from utils.analysis import (
    get_chebyshev_coeffs,
    compute_theta_from_weights,
)
from utils.config import (
    SEEDS, TARGET_FUNCTIONS, ACTIVATION_B,
    generate_chebyshev_points, set_seed,
)
from utils.plotting import (
    setup_paper_style, COLORS, save_figure, add_panel_label,
    THEORY_STYLE, MEASURED_STYLE, FIG_SINGLE, FIG_WIDE, FIG_DOUBLE,
)

setup_plot_style = setup_paper_style  # backward compat

# ============================================================
# Configuration
# ============================================================

RESULT_DIR = Path(__file__).resolve().parent.parent.parent / "results" / "core_exp_a"
FIGURE_DIR = RESULT_DIR / "figures"
DATA_DIR = RESULT_DIR / "data"
for d in [RESULT_DIR, FIGURE_DIR, DATA_DIR]:
    d.mkdir(parents=True, exist_ok=True)

K_MAX = 50
HIDDEN_SIZE = 128
LR = 1e-4
N_CHEB = 200
N_TRAIN = 2000
DTYPE = torch.float64

TARGET_EPOCHS = {"runge_0.2": 15000, "runge_0.5": 8000, "runge_1.0": 8000}
CHECKPOINTS_STD = [0, 100, 500, 1000, 2000, 5000, 8000]
CHECKPOINTS_EXT = CHECKPOINTS_STD + [10000, 15000]
TARGET_NAMES = ["runge_0.2", "runge_0.5", "runge_1.0"]


def get_checkpoints(target_name):
    return CHECKPOINTS_EXT if target_name == "runge_0.2" else CHECKPOINTS_STD


# ============================================================
# 切比雪夫系数计算（可微分版本）
# ============================================================

def _chebyshev_coeff_k(y, k, N):
    """从网络输出 y 中计算第 k 个切比雪夫系数 c_k（可微分，用于反向传播）。

    【小羊理解指南】
    你已经知道：任何函数可以分解成切比雪夫多项式的叠加
        f(x) = Σ_k  c_k · T_k(x)
    这里 c_k 就是"第 k 频率分量的强度"。k 越大 = 频率越高 = 震荡越快。

    这个函数做的事：给定网络在 N 个切比雪夫点上的输出值 y，
    计算出 c_k（第 k 个系数）。公式是 DCT-I（离散余弦变换）：
        c_k = (2/(N-1)) * Σ'' y_j · cos(πkj/(N-1))
    其中 '' 表示首尾项减半。

    【关键】这个 c_k 是一个 PyTorch 标量，保留了对网络参数的计算图，
    所以后面可以 .backward() 求出 ∂c_k/∂θ_j —— 这正是构造 H 矩阵需要的。

    参数:
        y:  torch.Tensor, shape=(N,), float64
            网络在 N 个切比雪夫点上的输出值。
            例如 N=200，那 y 就是 200 个数：y[0]=f(x_0), y[1]=f(x_1), ...
        k:  int
            我们要算第几个频率的系数。k=0 是最低频（常数项），k=49 是最高频。
        N:  int
            切比雪夫点的个数（本实验中 N=200）

    返回:
        c_k: torch.Tensor, shape=(), 标量（0维张量）, float64
             第 k 个切比雪夫系数。
             重要：这个标量与网络参数相连（可以 backward），
             不是一个普通的数字。
    """
    # cos 基函数：cos(π·k·j/(N-1))，j=0,1,...,N-1
    # 含义：这是切比雪夫多项式 T_k 在切比雪夫点上的值
    # shape: (N,)  例如 (200,)
    j = torch.arange(N, dtype=DTYPE, device=y.device)
    w = torch.cos(torch.pi * k * j / (N - 1)).clone()

    # DCT-I 端点修正：首尾项减半（数学公式要求）
    w[0] /= 2
    w[-1] /= 2

    # c_k = (2/(N-1)) * Σ y_j · w_j   （就是加权内积）
    # 这一步是可微分的：y 来自 model(x)，所以 c_k 对模型参数有梯度
    # shape: () 标量
    c = (2.0 / (N - 1)) * torch.dot(y, w)

    # k=0（常数项）和 k=N-1（最高频）需要额外除以 2（DCT-I 归一化约定）
    if k == 0 or k == N - 1:
        c = c / 2

    return c


# ============================================================
# GFS Jacobian（广义傅里叶级数的雅可比矩阵）
# ============================================================

def compute_gfs_jacobian(model, x_cheb, K):
    """计算 GFS Jacobian 矩阵 J，其中 J[k,j] = ∂c_k/∂θ_j。

    【小羊理解指南】
    回顾理论：
    - c_k(θ) 是网络输出的第 k 个切比雪夫系数，它是所有网络参数 θ 的函数
    - ∂c_k/∂θ_j 表示："如果我微调参数 θ_j，第 k 个频率的系数会变多少？"
    - 把所有 (k, j) 组合排成矩阵，就是 Jacobian J

    为什么需要 J？因为 H 矩阵的定义是：
        H_{kk'} = Σ_j  (∂c_k/∂θ_j) · (∂c_{k'}/∂θ_j)
    写成矩阵就是 H = J · J^T 。

    【方法】
    对每个频率 k=0,1,...,K-1：
      1. 前向传播：把切比雪夫点喂入网络，得到输出 y
      2. 计算 c_k：用 DCT-I 把输出 y 变成第 k 个切比雪夫系数
      3. 反向传播：c_k.backward()，PyTorch 自动算出 ∂c_k/∂θ_j 对每个参数 j
      4. 把这些梯度收集起来，存入 J 的第 k 行

    总共需要 K 次前向+反向传播。K=50 时大约 1-2 秒。

    参数:
        model:   SingleMLP, float64
                 单隐藏层网络 Linear(1,128) → Tanh → Linear(128,1)
        x_cheb:  torch.Tensor, shape=(N, 1), float64
                 N 个切比雪夫极值点，例如 (200, 1)
                 这些点就是 x_j = cos(πj/(N-1)), j=0,...,199
        K:       int
                 要分析多少个频率分量（本实验 K=50）

    返回:
        J:  np.ndarray, shape=(K, num_params), float64
            GFS Jacobian 矩阵。
            K=50 行（频率 k=0..49），num_params≈385 列（网络的所有参数）
            J[k, j] = ∂c_k/∂θ_j

            具体来说，385 个参数是：
            - 第一层权重 W1: (128, 1) → 128 个参数
            - 第一层偏置 b1: (128,)  → 128 个参数
            - 第二层权重 W2: (1, 128) → 128 个参数
            - 第二层偏置 b2: (1,)    → 1 个参数
            合计 128 + 128 + 128 + 1 = 385
    """
    N = x_cheb.shape[0]                              # 200（切比雪夫点数）
    params = list(model.parameters())                 # [W1, b1, W2, b2] 四个参数张量
    num_params = sum(p.numel() for p in params)       # 385
    J = np.zeros((K, num_params))                     # shape: (50, 385)

    for k in range(K):  # k = 0, 1, 2, ..., 49
        # ① 清零梯度（否则会累加上一轮 k 的梯度）
        model.zero_grad()

        # ② 前向传播：网络在所有切比雪夫点上的输出
        #    x_cheb: (200, 1) → model → (200, 1) → squeeze → (200,)
        y = model(x_cheb).squeeze()  # shape: (200,)

        # ③ 从网络输出 y 中提取第 k 个切比雪夫系数 c_k
        #    c_k 是标量，但保留了计算图（可以 backward）
        c_k = _chebyshev_coeff_k(y, k, N)  # shape: () 标量

        # ④ 反向传播：PyTorch 自动计算 ∂c_k/∂θ_j 对每个参数 θ_j
        #    执行后，model 每个参数的 .grad 属性就填上了梯度值
        c_k.backward()

        # ⑤ 收集梯度，拼成 J 的第 k 行
        #    按 [W1(128), b1(128), W2(128), b2(1)] 的顺序拼接成长度 385 的向量
        idx = 0
        for p in params:
            n = p.numel()
            if p.grad is not None:
                # p.grad 的形状和 p 相同，flatten 后变成一维
                J[k, idx:idx + n] = p.grad.detach().cpu().numpy().flatten()
            idx += n

    return J  # shape: (50, 385)


def verify_jacobian(model, x_cheb, K, n_checks=10, eps=1e-6):
    """Cross-check autograd Jacobian against central finite differences.

    Uses .view(-1) to guarantee in-place modification via a view.
    Only counts relative error when both values exceed an absolute threshold
    to avoid false alarms from near-zero gradient entries.
    """
    N = x_cheb.shape[0]
    J_auto = compute_gfs_jacobian(model, x_cheb, K)

    params = list(model.parameters())
    total_p = sum(p.numel() for p in params)
    rng = np.random.RandomState(0)
    max_rel = 0.0
    n_valid = 0

    for _ in range(n_checks):
        k = rng.randint(0, min(K, 10))  # focus on low-k where gradients are larger
        j = rng.randint(0, total_p)

        off, tgt, loc = 0, None, j
        for p in params:
            n = p.numel()
            if loc < n:
                tgt = p
                break
            loc -= n
            off += n

        flat = tgt.data.view(-1)
        orig = flat[loc].item()

        with torch.no_grad():
            flat[loc] = orig + eps
            cp = _chebyshev_coeff_k(model(x_cheb).squeeze(), k, N).item()

            flat[loc] = orig - eps
            cm = _chebyshev_coeff_k(model(x_cheb).squeeze(), k, N).item()

            flat[loc] = orig

        fd = (cp - cm) / (2 * eps)
        ag = J_auto[k, j]

        abs_thr = 1e-8
        if max(abs(fd), abs(ag)) < abs_thr:
            continue
        n_valid += 1
        rel = abs(fd - ag) / max(abs(fd), abs(ag))
        max_rel = max(max_rel, rel)

    if n_valid == 0:
        print("  WARNING: all checked entries below absolute threshold")
        max_rel = 0.0

    return max_rel, J_auto


# ============================================================
# H 矩阵分析
# ============================================================

def compute_H(J):
    """从 Jacobian J 构造 H 矩阵并计算特征值。

    【小羊理解指南】
    你在肖老师文献解读里看到的 H 矩阵就是这样算的：
        H_{kk'} = Σ_j  (∂c_k/∂θ_j) · (∂c_{k'}/∂θ_j)
    写成矩阵乘法就是 H = J · J^T。

    H 矩阵的含义（回顾）：
    - H[k][k'] 大 → 频率 k 和 k' 通过参数"耦合"了（改一个另一个也动）
    - H[k][k] 大 → 梯度下降对频率 k 的"推动力"大 → 这个频率学得快
    - 理论预测：H[k][k'] ~ Θ^{-(k+k')}，即离对角线越远衰减越快

    特征值 λ_k 的含义：
    - λ_0（最大特征值）对应"最好学"的方向
    - λ_{K-1}（最小特征值）对应"最难学"的方向
    - 理论预测：λ_k ≤ C · Θ^{-2k}（指数衰减的上界）

    参数:
        J:  np.ndarray, shape=(K, num_params), 例如 (50, 385)
            GFS Jacobian 矩阵

    返回:
        H:     np.ndarray, shape=(K, K), 例如 (50, 50)
               H 矩阵。H[k][k'] 表示频率 k 和 k' 之间的耦合强度。
        eigs:  np.ndarray, shape=(K,), 例如 (50,)
               H 的特征值，从大到小排列。
               eigs[0] 是最大特征值（低频方向），eigs[49] 是最小的。
    """
    # J: (50, 385), J.T: (385, 50)  →  H: (50, 50)
    H = J @ J.T

    # eigvalsh 返回实对称矩阵的特征值（升序），[::-1] 翻转为降序
    eigs = np.linalg.eigvalsh(H)[::-1]  # shape: (50,), 从大到小

    return H, eigs


def fit_slope(values, k_start=1, k_end=None):
    """对 ln(values) vs k 做线性回归，测量衰减斜率。

    【小羊理解指南】
    理论说特征值 λ_k ~ C · Θ^{-2k}，取 log 两边得：
        ln(λ_k) ≈ ln(C) + (-2·lnΘ) · k
    这是一条直线！斜率 = -2·lnΘ，截距 = ln(C)。

    所以我们对 (k, ln(λ_k)) 做线性回归，如果得到的 R² 很高（>0.99），
    说明特征值确实在指数衰减。斜率的值则可以和理论预测 -2·lnΘ 对比。

    参数:
        values:   np.ndarray, shape=(K,)
                  特征值或对角元素（正数数组）
        k_start:  int, 从第几个点开始拟合（跳过 k=0 因为归一化常数在那）
        k_end:    int, 到第几个点结束

    返回:
        slope:     float, 回归斜率（负数，越负 = 衰减越快）
        intercept: float, 回归截距
        r_squared: float, 拟合优度 R²（越接近 1 = 越线性 = 越符合理论）
    """
    K = len(values)
    if k_end is None:
        k_end = K

    # 取 log（clip 防止 log(0)）
    safe = np.clip(values, 1e-300, None)
    lv = np.log(safe)                      # shape: (K,), 例如 (50,)
    ks = np.arange(K, dtype=float)          # [0, 1, 2, ..., 49]

    # 只取 [k_start, k_end) 范围内且值有效的点
    mask = (ks >= k_start) & (ks < k_end) & np.isfinite(lv)
    if mask.sum() < 3:
        return 0.0, 0.0, 0.0

    X = ks[mask].reshape(-1, 1)  # shape: (n_points, 1) —— sklearn 要求 2D 输入
    y = lv[mask]                 # shape: (n_points,)

    reg = LinearRegression().fit(X, y)
    return reg.coef_[0], reg.intercept_, reg.score(X, y)


def adaptive_fit(values, starts=(1, 2, 3, 4, 5), min_end=20, max_end=45):
    """自动寻找最佳回归窗口，选 R² 最高的区间。

    【小羊理解指南】
    直接对所有 50 个特征值做回归，可能被两端的噪声干扰：
    - 前几个（k=0,1,2）可能有归一化效应
    - 后面的（k>40）可能因为数值精度而不准

    所以我们扫描不同的 (起点, 终点) 组合，选出 R² 最高的那个区间。
    这样得到的斜率最可靠。

    参数:
        values:  np.ndarray, shape=(K,), 例如 (50,)
                 特征值或对角元素数组
        starts:  tuple, 可能的起始位置
        min_end: int, 终点最小值
        max_end: int, 终点最大值

    返回: (slope, intercept, r2, best_start, best_end) 五元组
        slope:      float, 最佳区间上的回归斜率
        intercept:  float, 截距
        r2:         float, 该区间的 R²
        best_start: int, 最佳区间起点
        best_end:   int, 最佳区间终点
    """
    K = len(values)
    max_end = min(max_end, K)
    best = (0.0, 0.0, -1.0, 1, max_end)

    for s in starts:
        for e in range(min_end, max_end + 1):
            if e - s < 10:  # 至少 10 个点才有统计意义
                continue
            sl, ic, r2 = fit_slope(values, s, e)
            if r2 > best[2]:
                best = (sl, ic, r2, s, e)

    return best


# ============================================================
# Training with Checkpoints
# ============================================================

def train_and_analyze(target_name, seed, checkpoints, epochs):
    """训练单隐藏层 MLP，在每个检查点暂停训练，计算 H 矩阵并分析。

    【小羊理解指南——这是整个实验的核心流程】

    这个实验要验证的理论是：
        "H 矩阵的特征值按 Θ^{-2k} 指数衰减"
    具体做法是：
        1. 训练一个 MLP 去拟合目标函数（如 Runge 函数）
        2. 训练过程中，在几个时间节点"暂停"（检查点）
        3. 每次暂停时，计算当前网络的 H 矩阵
        4. 看 H 的特征值是否真的按理论预测的速度衰减

    为什么要在多个时间节点检查？因为我们想看：
    - 训练初期：权重小 → Θ 大 → 衰减慢 → Graded 结构弱
    - 训练后期：权重大 → Θ 小 → 衰减快 → Graded 结构强
    这个演化过程本身就是一个有趣的发现。

    参数:
        target_name:  str, 例如 "runge_0.2"
                      决定我们拟合哪个目标函数
        seed:         int, 例如 42
                      随机种子，保证可复现
        checkpoints:  list[int], 例如 [0, 100, 500, 1000, 2000, 5000, 8000]
                      在哪些 epoch 暂停分析
        epochs:       int, 例如 8000 或 15000
                      总训练轮数

    返回:
        results: dict
            results[epoch] = {  # 每个检查点的分析结果
                "H":            np.ndarray (50,50)  — H 矩阵
                "eigenvalues":  np.ndarray (50,)    — H 的特征值（降序）
                "diagonal":     np.ndarray (50,)    — |H_{kk}|（对角元素绝对值）
                "coeffs":       np.ndarray (200,)   — 网络输出的切比雪夫系数
                "theta_min":    float               — 从权重算出的 Θ_min
                "theta_all":    np.ndarray (128,)   — 每个神经元的 Θ_l
                "loss":         float               — 当前训练损失
                "eig_slope":    float               — 特征值的实测衰减斜率
                "eig_r2":       float               — 特征值回归的 R²
                "diag_slope":   float               — 对角元素的实测衰减斜率
                "diag_r2":      float               — 对角元素回归的 R²
                "theory_slope": float               — 理论预测斜率 = -2·ln(Θ_min)
                ...
            }
            results["losses"] = list[float]  — 每个 epoch 的训练损失
    """
    # ============================
    # 第一步：准备数据和模型
    # ============================
    set_seed(seed)
    device = torch.device("cpu")  # MLP 很小，CPU 完全够用
    func = TARGET_FUNCTIONS[target_name]["func"]  # 目标函数，例如 f(x) = 1/(1+25x²)

    # 训练数据：2000 个切比雪夫极值点上的 (x, f(x)) 对
    # x_train: shape=(2000, 1), 值域 [-1, 1], 在两端密集（切比雪夫分布）
    # y_train: shape=(2000, 1), 对应的目标函数值
    x_train = generate_chebyshev_points(N_TRAIN, device).to(DTYPE)  # (2000, 1)
    y_train = torch.tensor(func(x_train.cpu().numpy()), dtype=DTYPE, device=device)  # (2000, 1)

    # 谱分析用的切比雪夫点（比训练点少，200个就够做 DCT）
    x_cheb = generate_chebyshev_points(N_CHEB, device).to(DTYPE)  # (200, 1)

    # 模型：Linear(1,128) → Tanh → Linear(128,1)，共 385 个参数
    # .to(DTYPE) 把所有参数转成 float64，保证高频小特征值的数值精度
    model = SingleMLP(HIDDEN_SIZE).to(device).to(DTYPE)
    optim = torch.optim.Adam(model.parameters(), lr=LR)  # Adam 优化器
    crit = nn.MSELoss()  # 损失函数 = MSE = (1/N)Σ(预测-真实)²

    results, losses = {}, []
    cp_set = set(checkpoints)  # 转成集合方便快速查找

    # ============================
    # 第二步：训练循环 + 检查点分析
    # ============================
    for epoch in range(epochs + 1):

        # ---- 检查点：暂停训练，分析 H 矩阵 ----
        if epoch in cp_set:
            model.eval()  # 切换到评估模式（对本模型无实际影响，但是好习惯）

            # ★ 核心步骤 A：计算 GFS Jacobian
            # J[k,j] = ∂c_k/∂θ_j，即"参数 j 对频率 k 的影响力"
            # J: shape=(50, 385)
            with torch.enable_grad():  # eval 模式下需要显式开启梯度
                J = compute_gfs_jacobian(model, x_cheb, K_MAX)

            # ★ 核心步骤 B：构造 H 矩阵并求特征值
            # H = J·J^T: shape=(50, 50)
            # eigs: shape=(50,), 特征值从大到小排列
            H, eigs = compute_H(J)

            # ★ 核心步骤 C：提取 H 的对角元素 |H_{kk}|
            # 理论预测 H_{kk} ~ Θ^{-2k}，这是比特征值更直接的验证
            # 因为特征值是 H 整体结构的结果，而 H_{kk} 直接对应 DBD 分解中的 D²
            # diag: shape=(50,)
            diag = np.abs(np.diag(H))

            # ★ 核心步骤 D：从当前网络权重计算理论 Θ_min
            # Θ_l = B/|w_l| + √(1 + (B/|w_l|)²)，B = π/2（tanh 的奇点距离）
            # Θ_min = min(Θ_l)，对应权重最大的那个神经元
            # 含义：权重越大 → 激活函数的奇点被"拉近"实轴 → Θ 越小 → 衰减越快
            # theta_min: float（一个数）
            # theta_all: shape=(128,)（每个神经元的 Θ）
            theta_min, theta_all = compute_theta_from_weights(model, ACTIVATION_B["tanh"])

            # 附加：也计算一下当前网络输出的切比雪夫系数（用于画频谱衰减图）
            with torch.no_grad():
                y_out = model(x_cheb).cpu().numpy().flatten()  # shape: (200,)
            coeffs = get_chebyshev_coeffs(y_out)  # shape: (200,), |c_k| 绝对值

            # ★ 核心步骤 E：测量斜率并与理论对比
            # 对 ln(λ_k) vs k 做线性回归 → 实测斜率
            # 理论斜率 = -2·ln(Θ_min)
            # 如果两者接近，说明理论预测正确！
            eig_sl, eig_ic, eig_r2, eig_s, eig_e = adaptive_fit(eigs)
            diag_sl, diag_ic, diag_r2, diag_s, diag_e = adaptive_fit(diag)
            theory_slope = -2.0 * np.log(theta_min)

            # 把这个检查点的所有分析结果存起来
            results[epoch] = dict(
                H=H, eigenvalues=eigs, diagonal=diag, coeffs=coeffs,
                theta_min=theta_min, theta_all=theta_all,
                loss=losses[-1] if losses else None,
                eig_slope=eig_sl, eig_r2=eig_r2, eig_fit_range=(eig_s, eig_e),
                diag_slope=diag_sl, diag_r2=diag_r2, diag_fit_range=(diag_s, diag_e),
                theory_slope=theory_slope,
            )
            model.train()  # 切回训练模式

        # ---- 常规训练步骤 ----
        if epoch >= epochs:
            break

        # 标准的梯度下降：前向 → 算损失 → 反向 → 更新参数
        optim.zero_grad()
        loss = crit(model(x_train), y_train)  # MSE loss, 标量
        loss.backward()                        # 计算 ∂loss/∂θ
        optim.step()                           # θ ← θ - lr·grad（Adam 版本）
        losses.append(loss.item())

        if epoch % 2000 == 0:
            print(f"    [seed={seed}] epoch {epoch:5d}  loss={loss.item():.3e}")

    results["losses"] = losses
    return results


# ============================================================
# Saving
# ============================================================

def save_run(results, target_name, seed):
    checkpoints = [k for k in results if isinstance(k, int)]
    np.savez_compressed(
        DATA_DIR / f"{target_name}_seed{seed}.npz",
        checkpoints=checkpoints,
        losses=results["losses"],
        **{f"ep{e}_eigs": results[e]["eigenvalues"] for e in checkpoints},
        **{f"ep{e}_diag": results[e]["diagonal"] for e in checkpoints},
        **{f"ep{e}_H": results[e]["H"] for e in checkpoints},
        **{f"ep{e}_theta": results[e]["theta_min"] for e in checkpoints},
        **{f"ep{e}_coeffs": results[e]["coeffs"] for e in checkpoints},
    )


# ============================================================
# Plotting
# ============================================================

def _final_epoch(results_dict, checkpoints):
    return max(e for e in checkpoints if e in results_dict)


def plot_fig1_eigenvalue_decay(all_runs, target_name, checkpoints):
    """Figure 1: Eigenvalue decay λ_k vs k (one per target).

    5 seeds light lines + mean + theory bound C·ρ_min^{-2k}.
    Auto-truncates x-axis where data hits float64 noise floor.
    """
    setup_paper_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)

    fe = _final_epoch(all_runs[SEEDS[0]], checkpoints)
    K_FULL = 50
    eig_matrix = np.array([all_runs[s][fe]["eigenvalues"][:K_FULL] for s in SEEDS])
    mean_eig = eig_matrix.mean(axis=0)

    rho_vals = [all_runs[s][fe]["theta_min"] for s in SEEDS]
    avg_rho = np.mean(rho_vals)
    C_fit = mean_eig[0]

    # Auto-determine x range: truncate where data hits float64 noise floor
    # Eigenvalues from eigh() are stable to ~||H||*eps ≈ 1e-15 relative
    noise_threshold = mean_eig[0] * 1e-15
    above_noise = np.where(mean_eig > noise_threshold)[0]
    k_cutoff = above_noise[-1] if len(above_noise) > 0 else 35

    K_PLOT = min(max(k_cutoff + 2, 20), 40)
    k_plot = np.arange(K_PLOT)
    theory = C_fit * avg_rho ** (-2.0 * k_plot)

    ylim_lo = mean_eig[k_cutoff] * 0.2
    ylim_hi = mean_eig[0] * 5

    for i, s in enumerate(SEEDS):
        eig_clipped = np.clip(eig_matrix[i, :K_PLOT], ylim_lo, None)
        ax.semilogy(k_plot, eig_clipped, "-", color=COLORS["blue"], alpha=0.15, linewidth=0.6)
    mean_clipped = np.clip(mean_eig[:K_PLOT], ylim_lo, None)
    ax.semilogy(k_plot, mean_clipped, "o-", color=COLORS["blue"], markersize=3,
                linewidth=1.5, label="Measured (mean)")

    theory_clipped = np.clip(theory, ylim_lo, None)
    ax.semilogy(k_plot, theory_clipped, "--", color=COLORS["orange"], linewidth=2,
                label=r"$C\,\rho_{\min}^{-2k}$" + f", $\\rho_{{\\min}}$={avg_rho:.2f}")

    ax.set_xlim(-0.5, K_PLOT - 0.5)
    ax.set_ylim(ylim_lo, ylim_hi)
    ax.yaxis.set_major_locator(matplotlib.ticker.LogLocator(base=10, numticks=8))
    ax.yaxis.set_minor_locator(matplotlib.ticker.LogLocator(base=10, subs='auto', numticks=50))

    ax.set_xlabel(r"Eigenvalue index $k$")
    ax.set_ylabel(r"$\lambda_k(H)$")
    ax.legend(loc="upper right", fontsize=9)

    save_figure(fig, str(FIGURE_DIR / f"fig1_{target_name}_eig_decay"))
    plt.close(fig)


def plot_fig2_training_evolution(all_runs, target_name, checkpoints):
    """Figure 2: H eigenvalue evolution during training (one per target).

    Overlays multiple checkpoints with progressively darker colors.
    Dashed lines = theory at each checkpoint's ρ_min.
    Truncated to k=35.
    """
    setup_paper_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    K_PLOT = 35
    k_arr = np.arange(K_PLOT)

    res0 = all_runs[SEEDS[0]]
    cmap = plt.cm.viridis
    n_cp = len([c for c in checkpoints if c in res0])

    for i, ep in enumerate(checkpoints):
        if ep not in res0:
            continue
        eigs = res0[ep]["eigenvalues"][:K_PLOT]
        rho = res0[ep]["theta_min"]
        color = cmap(i / max(n_cp - 1, 1))

        ax.semilogy(k_arr, eigs, "o-", markersize=1.8, linewidth=1.2, color=color,
                    label=f"Ep {ep} ($\\rho_{{\\min}}$={rho:.2f})")

        C = eigs[0]
        th_line = C * rho ** (-2.0 * k_arr)
        ax.semilogy(k_arr, th_line, "--", color=color, alpha=0.4, linewidth=0.8)

    ax.set_xlim(-0.5, K_PLOT - 0.5)
    ax.set_xlabel(r"Eigenvalue index $k$")
    ax.set_ylabel(r"$\lambda_k(H)$")
    ax.legend(fontsize=7, ncol=2, loc="lower left")

    save_figure(fig, str(FIGURE_DIR / f"fig2_{target_name}_evolution"))
    plt.close(fig)


def plot_fig3_diagonal_and_heatmap(all_runs, target_name, checkpoints):
    """Figure 3: |H_{kk}| diagonal decay + H heatmap (one per target).

    Left: direct DBD test |H_{kk}| ~ ρ_min^{-2k}.
    Right: H matrix heatmap showing graded structure.
    Both truncated to k=35 for clarity.
    """
    setup_paper_style()
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=FIG_DOUBLE)

    fe = _final_epoch(all_runs[SEEDS[0]], checkpoints)
    K_PLOT = 35
    k_arr = np.arange(K_PLOT)

    # Left panel: diagonal decay
    diag_matrix = np.array([np.abs(all_runs[s][fe]["diagonal"][:K_PLOT]) for s in SEEDS])
    mean_d = diag_matrix.mean(axis=0)
    std_d = diag_matrix.std(axis=0)

    avg_rho = np.mean([all_runs[s][fe]["theta_min"] for s in SEEDS])
    C_d = mean_d[0]
    theory_d = C_d * avg_rho ** (-2.0 * k_arr)

    # Auto-truncate: find last k where data is well above float64 noise floor
    # Noise floor ~ H[0,0] * N_CHEB * machine_eps ≈ C_d * 1e-13
    noise_threshold = C_d * 1e-13
    above_noise = np.where(mean_d > noise_threshold)[0]
    k_show = min(K_PLOT, above_noise[-1] + 2) if len(above_noise) > 0 else K_PLOT
    k_disp = np.arange(k_show)

    ax1.semilogy(k_disp, mean_d[:k_show], "s-", color=COLORS["blue"], markersize=3,
                 linewidth=1.5, label=r"$|H_{kk}|$ (mean)")
    lo = np.clip(mean_d[:k_show] - std_d[:k_show], 1e-300, None)
    ax1.fill_between(k_disp, lo, mean_d[:k_show] + std_d[:k_show], color=COLORS["blue"], alpha=0.12)

    ax1.semilogy(k_disp, theory_d[:k_show], "--", color=COLORS["orange"], linewidth=2,
                 label=r"$C\,\rho_{\min}^{-2k}$" + f", $\\rho_{{\\min}}$={avg_rho:.2f}")

    ylim_lo = min(mean_d[k_show - 1], theory_d[k_show - 1]) * 0.3
    ylim_hi = mean_d[0] * 5
    ax1.set_xlim(-0.5, k_show - 0.5)
    ax1.set_ylim(ylim_lo, ylim_hi)
    ax1.set_xlabel(r"Frequency index $k$")
    ax1.set_ylabel(r"$|H_{kk}|$")
    ax1.legend(loc="upper right", fontsize=9)
    add_panel_label(ax1, "(a)")

    # Right panel: H heatmap (truncated to K_PLOT × K_PLOT)
    H0 = all_runs[SEEDS[0]][fe]["H"][:K_PLOT, :K_PLOT]
    vmin = np.log10(np.abs(H0[H0 != 0]).min() + 1e-30)
    vmax = np.log10(np.abs(H0).max())
    im = ax2.imshow(np.log10(np.abs(H0) + 1e-30), cmap="viridis",
                    aspect="auto", origin="upper", vmin=vmin, vmax=vmax)
    plt.colorbar(im, ax=ax2, label=r"$\log_{10}|H_{kk'}|$")
    ax2.set_xlabel(r"$k'$")
    ax2.set_ylabel(r"$k$")
    add_panel_label(ax2, "(b)")

    save_figure(fig, str(FIGURE_DIR / f"fig3_{target_name}_diagonal_heatmap"))
    plt.close(fig)


def plot_fig4_diagonal_evolution(all_runs, target_name, checkpoints):
    """Figure 4: |H_{kk}| diagonal evolution during training (one per target).

    Similar to Fig 2 but for diagonal elements (physically more direct).
    Truncated to k=35.
    """
    setup_paper_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)
    K_PLOT = 35
    k_arr = np.arange(K_PLOT)

    res0 = all_runs[SEEDS[0]]
    cmap = plt.cm.viridis
    n_cp = len([c for c in checkpoints if c in res0])

    for i, ep in enumerate(checkpoints):
        if ep not in res0:
            continue
        diag = np.abs(res0[ep]["diagonal"][:K_PLOT])
        rho = res0[ep]["theta_min"]
        color = cmap(i / max(n_cp - 1, 1))

        ax.semilogy(k_arr, diag, "s-", markersize=1.5, linewidth=1.2, color=color,
                    label=f"Ep {ep} ($\\rho_{{\\min}}$={rho:.2f})")

        C = diag[0]
        th_line = C * rho ** (-2.0 * k_arr)
        ax.semilogy(k_arr, th_line, "--", color=color, alpha=0.4, linewidth=0.8)

    ax.set_xlim(-0.5, K_PLOT - 0.5)
    ax.set_xlabel(r"Frequency index $k$")
    ax.set_ylabel(r"$|H_{kk}|$")
    ax.legend(fontsize=7, ncol=2, loc="lower left")

    save_figure(fig, str(FIGURE_DIR / f"fig4_{target_name}_diag_evolution"))
    plt.close(fig)


def _plot_parity_generic(all_target_runs, slope_key, ylabel, filename):
    """Generic parity plot: theory slope vs measured slope across all targets × seeds."""
    setup_paper_style()
    fig, ax = plt.subplots(figsize=FIG_SINGLE)

    markers = {"runge_0.2": "o", "runge_0.5": "s", "runge_1.0": "D"}
    colors_map = {
        "runge_0.2": COLORS["blue"],
        "runge_0.5": COLORS["green"],
        "runge_1.0": COLORS["orange"],
    }
    display_names = {
        "runge_0.2": "Runge-0.2",
        "runge_0.5": "Runge-0.5",
        "runge_1.0": "Runge-1.0",
    }

    all_th, all_ms = [], []

    for tname, runs_dict in all_target_runs.items():
        for s in SEEDS:
            if s not in runs_dict:
                continue
            res = runs_dict[s]
            cps = [k for k in res if isinstance(k, int)]
            fe = max(cps)
            th = res[fe]["theory_slope"]
            ms = res[fe][slope_key]
            ax.scatter(th, ms, marker=markers[tname], color=colors_map[tname],
                       s=50, edgecolors="k", linewidths=0.5, zorder=3)
            all_th.append(th)
            all_ms.append(ms)

    for tname in TARGET_NAMES:
        ax.scatter([], [], marker=markers[tname], color=colors_map[tname],
                   s=50, edgecolors="k", linewidths=0.5, label=display_names[tname])

    lim_lo = min(min(all_th), min(all_ms)) * 1.1
    lim_hi = max(max(all_th), max(all_ms)) * 0.9
    ax.plot([lim_lo, lim_hi], [lim_lo, lim_hi], "k--", linewidth=1, alpha=0.5, label="$y = x$")

    ax.set_xlabel(r"Theory slope $-2\ln\rho_{\min}$")
    ax.set_ylabel(ylabel)
    ax.legend(fontsize=9)
    ax.set_aspect("equal", adjustable="datalim")

    save_figure(fig, str(FIGURE_DIR / filename))
    plt.close(fig)


def plot_fig5_eig_parity(all_target_runs):
    """Figure 5: Eigenvalue slope parity plot (theory vs measured, all targets × seeds)."""
    _plot_parity_generic(
        all_target_runs,
        slope_key="eig_slope",
        ylabel="Measured eigenvalue slope",
        filename="fig5_eig_parity",
    )


def plot_fig6_diag_parity(all_target_runs):
    """Figure 6: Diagonal slope parity plot (theory vs measured, all targets × seeds)."""
    _plot_parity_generic(
        all_target_runs,
        slope_key="diag_slope",
        ylabel="Measured diagonal slope",
        filename="fig6_diag_parity",
    )


# ============================================================
# Summary
# ============================================================

def print_summary(all_target_runs):
    print("\n" + "=" * 72)
    print("SUMMARY: Theory vs Measured Slope (final epoch)")
    print("=" * 72)
    header = f"{'Target':>12} {'Seed':>5} {'Θ_min':>7} {'Theory':>9} {'Eig slope':>10} {'R²':>7} {'Diag slope':>11} {'R²':>7}"
    print(header)
    print("-" * len(header))
    for tname in TARGET_NAMES:
        runs = all_target_runs[tname]
        for s in SEEDS:
            res = runs[s]
            cps = [k for k in res if isinstance(k, int)]
            fe = max(cps)
            d = res[fe]
            print(f"{tname:>12} {s:5d} {d['theta_min']:7.3f} {d['theory_slope']:9.4f} "
                  f"{d['eig_slope']:10.4f} {d['eig_r2']:7.4f} "
                  f"{d['diag_slope']:11.4f} {d['diag_r2']:7.4f}")
        # per-target mean
        vals = [runs[s][max(k for k in runs[s] if isinstance(k, int))] for s in SEEDS]
        mt = np.mean([v["theta_min"] for v in vals])
        mts = np.mean([v["theory_slope"] for v in vals])
        mes = np.mean([v["eig_slope"] for v in vals])
        mer = np.mean([v["eig_r2"] for v in vals])
        mds = np.mean([v["diag_slope"] for v in vals])
        mdr = np.mean([v["diag_r2"] for v in vals])
        print(f"{'MEAN':>12} {'':>5} {mt:7.3f} {mts:9.4f} {mes:10.4f} {mer:7.4f} {mds:11.4f} {mdr:7.4f}")
        print()
    print("=" * 72)


def save_summary_json(all_target_runs):
    summary = {}
    for tname in TARGET_NAMES:
        runs = all_target_runs[tname]
        entries = []
        for s in SEEDS:
            res = runs[s]
            fe = max(k for k in res if isinstance(k, int))
            d = res[fe]
            entries.append(dict(
                seed=s, theta_min=float(d["theta_min"]),
                theory_slope=float(d["theory_slope"]),
                eig_slope=float(d["eig_slope"]), eig_r2=float(d["eig_r2"]),
                diag_slope=float(d["diag_slope"]), diag_r2=float(d["diag_r2"]),
                final_loss=float(d["loss"]) if d["loss"] is not None else None,
            ))
        summary[tname] = entries
    with open(DATA_DIR / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Summary saved to {DATA_DIR / 'summary.json'}")


# ============================================================
# Smoke Test
# ============================================================

def smoke_test():
    """Quick single-seed run on runge_1.0 (easiest) to verify pipeline."""
    print("=" * 60)
    print("SMOKE TEST: 1 seed, runge_1.0, 2000 epochs")
    print("=" * 60)

    tname = "runge_1.0"
    seed = SEEDS[0]
    cps = [0, 500, 1000, 2000]

    # Jacobian verification first
    set_seed(seed)
    model = SingleMLP(HIDDEN_SIZE).to(torch.device("cpu")).to(DTYPE)
    x_cheb = generate_chebyshev_points(N_CHEB).to(DTYPE)
    print("\nVerifying Jacobian (autograd vs finite-diff)...")
    max_rel, _ = verify_jacobian(model, x_cheb, K_MAX, n_checks=20)
    print(f"  Max relative error: {max_rel:.2e}")
    assert max_rel < 1e-3, f"Jacobian verification FAILED: rel_error={max_rel:.2e}"
    print("  PASSED ✓")

    print(f"\nTraining {tname}, seed={seed}...")
    res = train_and_analyze(tname, seed, cps, epochs=2000)

    fe = max(k for k in res if isinstance(k, int))
    d = res[fe]
    print(f"\nResults at epoch {fe}:")
    print(f"  Θ_min        = {d['theta_min']:.4f}")
    print(f"  Theory slope = {d['theory_slope']:.4f}")
    print(f"  Eig slope    = {d['eig_slope']:.4f}  (R²={d['eig_r2']:.4f})")
    print(f"  Diag slope   = {d['diag_slope']:.4f}  (R²={d['diag_r2']:.4f})")
    print(f"  Final loss   = {d['loss']:.3e}")
    print("\nSmoke test PASSED ✓")
    return res


# ============================================================
# Full Experiment
# ============================================================

def main():
    t0 = time.time()
    print("=" * 60)
    print("Core Experiment A: H Matrix Graded Structure Verification")
    print("=" * 60)

    all_target_runs = {}

    for tname in TARGET_NAMES:
        print(f"\n{'─' * 50}")
        print(f"Target: {tname}  (ρ_ideal={TARGET_FUNCTIONS[tname]['rho_ideal']:.3f})")
        print(f"{'─' * 50}")
        epochs = TARGET_EPOCHS[tname]
        cps = get_checkpoints(tname)

        runs = {}
        for seed in SEEDS:
            print(f"\n  Seed {seed}:")
            res = train_and_analyze(tname, seed, cps, epochs)
            save_run(res, tname, seed)
            runs[seed] = res

        all_target_runs[tname] = runs

        # Generate per-target figures (6 types)
        plot_fig1_eigenvalue_decay(runs, tname, cps)
        plot_fig2_training_evolution(runs, tname, cps)
        plot_fig3_diagonal_and_heatmap(runs, tname, cps)
        plot_fig4_diagonal_evolution(runs, tname, cps)

    # Summary parity plots
    plot_fig5_eig_parity(all_target_runs)
    plot_fig6_diag_parity(all_target_runs)

    # Summary table & JSON
    print_summary(all_target_runs)
    save_summary_json(all_target_runs)

    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.0f}s ({elapsed / 60:.1f} min)")
    print("All figures saved to:", FIGURE_DIR)
    print("All data saved to:  ", DATA_DIR)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Run smoke test only")
    args = parser.parse_args()

    if args.smoke:
        smoke_test()
    else:
        main()
