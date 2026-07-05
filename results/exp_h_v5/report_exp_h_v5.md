# Exp H v5: 复平面梯度法 ρ 计算 + 自适应正则化

---

## 1. 改进要点

### 核心改进一览

- **ρ 计算方法从"按层 min Θ 公式"改为"复平面梯度法"**：在 z=x+iy 网格上做完整前向传播，沿 y 方向找 |f(z)| 梯度陡峭的位置作为奇点距离
- **Adaptive-WD 检查间隔从 100ep 改为 1000ep**（复平面搜索耗时 ~3s/次）
- **ρ Evolution 图改为展示复平面法的 ρ**（不再是公式法）
- 其余与 v4 一致：5 层 FlexibleMLP(256)、比例控制+EMA+dead zone+warmup、7 种对比方法

### 为什么要改 ρ 计算方法

v4 使用的"按层 min Θ 公式"对单层网络是精确的（Θ_l = B/|w_l| + √(1+(B/|w_l|)²)），但对多层网络有根本性缺陷：

1. **公式只考虑单个神经元**，没有考虑多层 tanh 复合映射对奇点位置的影响
2. **后续层的输入不是 x**，而是前面所有层的复合结果，公式 Θ = B/|w| 不适用
3. 实验表明公式法系统性高估 ρ（给出 ρ=2~3，而复平面法给出 ρ=1.0~1.2）

### 复平面梯度法原理

根据 Trefethen 的 Bernstein 椭圆定理，ρ 由**函数 f(z) 在复平面上最近奇点到实轴的距离 d** 决定：ρ = d + √(1+d²)。

对于多层网络，奇点不会让 |f(z)| 发散到 ∞（多层 tanh 的压缩效应），但奇点附近 |f(z)| 的**变化速率（梯度）一定是最大的**——这是解析函数在解析边界附近的基本性质。

做法：在 z=x+iy 的网格上做完整前向传播，沿 y 方向求 d|f|/dy，从 y=0 往上扫描，找到梯度首次超过该列最大梯度 30% 的 y 位置。所有 x 列中最小的 y 就是 d。

```python
def compute_rho_complex_gradient(model, x_range=(-1.5, 1.5), y_range=(0.001, 2.0),
                                  nx=200, ny=500, relative_threshold=0.3):
    x_grid = np.linspace(x_range[0], x_range[1], nx)
    y_grid = np.linspace(y_range[0], y_range[1], ny)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = X + 1j * Y

    # 复数双精度前向传播
    with torch.no_grad():
        mag = _complex_forward_f64(model, Z)  # |f(z)|

    # 沿 y 方向求梯度
    grad_y = np.abs(np.gradient(mag, y_grid, axis=0))

    # 对每列从 y=0 扫描，找梯度首次超过 (列最大值 × 30%) 的 y
    min_d = y_range[1]
    for ix in range(nx):
        col = grad_y[:, ix]
        col_max = col.max()
        if col_max < 1e-3:
            continue
        threshold = col_max * relative_threshold
        above = np.where(col > threshold)[0]
        if len(above) > 0:
            y_val = y_grid[above[0]]
            if y_val < min_d:
                min_d = y_val

    rho = min_d + np.sqrt(1 + min_d**2)
    return rho, min_d
```

**单层验证**：在 SingleMLP(128) 上，relative_threshold=0.3 时复平面梯度法给出 ρ=1.221，精确值 ρ=1.226，误差 0.4%。

### 完整的自适应控制代码（与 v4 相同，仅 ρ 来源不同）

```python
lambda_wd = 1e-3
rho_ema = None

for ep in range(30000):
    loss = MSELoss(pred, yt)

    # 每 1000ep 用复平面梯度法计算 ρ（warmup 2000ep 后开始）
    if method == 'adaptive':
        if ep >= 2000 and ep % 1000 == 0:
            rho_current, _ = compute_rho_complex_gradient(model)  # ← 改为复平面法
            if rho_ema is None:
                rho_ema = rho_current
            else:
                rho_ema = 0.9 * rho_ema + 0.1 * rho_current
            error = (rho_ema - 1.618) / 1.618
            if abs(error) > 0.05:
                log_lam = math.log(lambda_wd) - 0.15 * error
                lambda_wd = math.exp(log_lam)
                lambda_wd = max(1e-5, min(1e-2, lambda_wd))

    if lambda_wd > 0:
        loss = loss + lambda_wd * sum(p.pow(2).sum() for p in model.parameters())
    loss.backward()
    optimizer.step()
```

### λ_wd 演化图说明

- **纵轴（λ_wd）**：weight decay 强度。越大越压制权重（ρ 上升），越小权重自由增长（ρ 下降）
- **紫色线（Adaptive）**：复平面法发现 ρ < ρ_ideal，所以持续保持较高的 λ_wd（~1e-3），不像 v4 那样急速下降到 1e-5
- **青色线（Cosine-WD）**：按时间表衰减，不看 ρ

---

## 2. Adam 结果

### N=60 均匀采样

![Adam N=60 Uniform](figures/exp_h_v5_adam_n60_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | ρ_复平面 | ρ_公式 |
|------|-----------|----------|---------|---------|--------|
| NoReg | 2.78e-04 | 3.69e-02 | 3201x | 1.001 | — |
| WD 1e-3 | 6.68e-02 | **3.46e-02** | 0.5x | 1.086 | — |
| WD 3e-3 | 8.00e-02 | 4.91e-02 | 0.6x | 1.669 | — |
| WD 1e-2 | 1.31e-01 | 1.02e-01 | 0.8x | 4.236 | — |
| ρ+WD(v3) | 6.94e-02 | 3.60e-02 | 0.5x | 1.001 | 1.606 |
| **Adaptive** | **6.92e-02** | **3.57e-02** | **0.5x** | **1.031** | 2.679 |
| Cosine-WD | 5.00e-02 | 3.39e-02 | 1.1x | 1.059 | — |

### Adam 分析

1. **复平面法 ρ 全部集中在 1.0~1.7 范围**，远小于公式法的 2~4。这说明 5 层网络在复平面上的有效解析区域比单层公式估计的要小得多

2. **Adaptive-WD 的行为完全不同于 v4**：
   - v4（公式法 ρ≈2.7 > ρ_ideal）：控制器减小 WD → λ_wd 降到 1e-5 → 接近 NoReg → 过拟合
   - **v5（复平面法 ρ≈1.0 < ρ_ideal）：控制器增大 WD → λ_wd 保持在 ~1e-3 → 有效正则化**
   
3. **Adaptive test=3.57e-02 与 WD 1e-3 (3.46e-02) 基本持平**，Gen Gap=0.5x（不过拟合）。这是一个巨大改善——v4 中 Adaptive 的 test 是 3.47e-02 但 Gen Gap=62x（严重过拟合）

4. **ρ+WD(v3) 的 30000ep test=3.60e-02**，不再是之前 8000ep 的 1.74e-02。这证实了 v4 报告附录 B 的发现：ρ+WD 在长训练中过度正则化

5. **Cosine-WD test=3.39e-02 是最低的**，但这可能是 WD schedule 恰好匹配了数据量

6. 从 ρ Evolution 图看，复平面 ρ 初始较高（~2.4），训练后降到 1.0~1.7。NoReg 的 ρ 最终降到 1.0（完全过拟合），WD 越强 ρ 越高

---

## 3. SGD 结果

### N=60 均匀采样

![SGD N=60 Uniform](figures/exp_h_v5_sgd_n60_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | ρ_复平面 |
|------|-----------|----------|---------|---------|
| NoReg | 6.44e-02 | 3.64e-02 | 0.6x | 1.138 |
| WD 1e-3 | 6.66e-02 | **3.48e-02** | 0.5x | 1.062 |
| WD 3e-3 | 6.92e-02 | 3.52e-02 | 0.5x | 1.055 |
| WD 1e-2 | 7.91e-02 | 4.61e-02 | 0.6x | 1.037 |
| ρ+WD(v3) | 6.88e-02 | 3.50e-02 | 0.5x | 1.064 |
| Adaptive | 6.94e-02 | 3.56e-02 | 0.5x | 1.094 |
| Cosine-WD | 6.66e-02 | 3.49e-02 | 0.5x | 1.056 |

### SGD 分析

SGD 在 5 层网络上学习仍然不充分（lr=0.01 太小）：
- 所有方法的 test MSE 都在 3.4~4.6e-02 范围内，差异极小
- ρ Evolution 图上 SGD 的 ρ 保持在 1.0~1.3，变化缓慢
- Adaptive 的 λ_wd 同样在 warmup 后保持较高水平，行为合理但没有产生显著差异

---

## 4. 问题分析

### 复平面法 ρ 全部接近 1.0 意味着什么？

ρ ≈ 1.0 意味着网络在复平面上的解析区域非常小——奇点几乎在实轴上。这可能有两个原因：

1. **多层 tanh 复合确实把有效解析区域压缩了**：每层 tanh 的输出范围是 [-1,1]，但输入虚部传播后，梯度在虚轴方向积累很快
2. **梯度法本身的局限**：relative_threshold=0.3 可能在某些情况下过于敏感，把正常的函数变化误判为"奇点附近的梯度"

### Adaptive-WD 在 v5 中的改善

v5 的 Adaptive-WD 相比 v4 有实质性改善：

| 维度 | v4 (公式法 ρ) | v5 (复平面法 ρ) |
|------|-------------|---------------|
| 控制器发现 ρ 偏向 | ρ > ρ_ideal → 减小 WD | ρ < ρ_ideal → 增大 WD |
| λ_wd 最终值 | ~1e-5（接近 NoReg）| ~1e-3（有效正则化）|
| test MSE | 3.47e-02 (Gap=62x) | **3.57e-02 (Gap=0.5x)** |
| 是否过拟合 | 是（严重）| **否** |

复平面法让控制器做出了正确的决策方向。

### 但 Adaptive-WD 仍未超越固定 WD

Adaptive test=3.57e-02 略差于 WD 1e-3 的 3.46e-02。可能的原因：
- 复平面 ρ 在所有方法上都接近 1.0，区分度不够
- 检查间隔 1000ep 仍然太稀
- ρ_ideal=1.618 可能不是复平面法意义下的正确目标

---

## 5. 与 v4 的关键对比

| 维度 | v4 (公式法) | **v5 (复平面法)** |
|------|-----------|-----------------|
| ρ 范围 | 1.3~3.3 | **1.0~1.7** |
| ρ_ideal 是否可达 | 是（ρ+WD θ→1.6） | 否（所有方法 ρ<1.7） |
| Adaptive 行为 | 减小 WD → 过拟合 | **增大 WD → 有效正则化** |
| Adaptive test | 3.47e-02 (过拟合) | **3.57e-02 (不过拟合)** |
| 最优方法 | WD 3e-3 | **Cosine-WD / WD 1e-3** |

---

## 6. 后续改进方向

1. **确定复平面法意义下的正确 ρ_ideal**：当前仍用 1.618（基于目标函数奇点 ±0.5i 的 d），但多层网络的有效 ρ 可能需要不同的目标值
2. **增大 SGD 学习率**：lr=0.01 对 5 层太小，需要 0.05~0.1
3. **对比更多数据配置**：20/40/80 点
4. **研究复平面梯度法的 relative_threshold 敏感性**

---

## 7. 图片索引

| 图 | 内容 | 文件 |
|----|------|------|
| Adam N=60 | 7 子图 | `exp_h_v5_adam_n60_uniform.png` |
| SGD N=60 | 7 子图 | `exp_h_v5_sgd_n60_uniform.png` |

所有图片在 `results/exp_h_v5/figures/`。

---

## 8. 复现

```bash
cd NN-Complex-Singularity

# Smoke test（~5 分钟）
.conda/bin/python src/experiments/exp_h_v5_complex_rho.py --smoke --opt adam --ntrain 60 --sampling uniform --suffix _n60_uniform

# 完整实验（~2 小时）
.conda/bin/python src/experiments/exp_h_v5_complex_rho.py --ntrain 60 --sampling uniform --suffix _n60_uniform --opt both
```

代码：`src/experiments/exp_h_v5_complex_rho.py`
数据：`results/exp_h_v5/data/exp_h_v5_{adam,sgd}_n60_uniform.npz`
