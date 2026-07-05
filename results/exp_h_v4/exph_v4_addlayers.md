# Exp H v4 实验汇总：增大网络层数 + ρ-观测驱动自适应正则化

---

## 1. 改进要点

### 核心改进一览

- **选择 5 层网络**：经过 2～6 层 × 5 seed 的全面搜索测试，5 层时所有 seed 都能完全过拟合噪声（训练曲线穿过每个噪声点）
- **画图展示单个 seed 的曲线**：之前用 5 个 seed 取均值画拟合曲线，不同 seed 的过拟合振荡方向不同，均值会互相抵消变得"平滑"，看不出过拟合。改为展示 seed=42 的单次结果
- **自适应 ρ 控制（Adaptive-WD）**：不把 ρ 放入 loss（v3 的做法），而是观察 ρ 的当前值来动态调整 weight decay 强度。控制律采用 4 个机制协同工作（详见下文）
- **对比方法 7 种**：NoReg / WD 1e-3 / WD 3e-3 / WD 1e-2 / ρ+WD(v3 baseline) / Adaptive-WD(新) / Cosine-WD(对照)

### 自适应控制律的 4 个机制

自适应 WD 的核心思想：每隔一段时间观察当前 ρ（Bernstein 椭圆参数），如果 ρ 偏高就减小 WD 让权重增长，如果 ρ 偏低就增大 WD 压制权重。但直接实现"高了就减、低了就加"会导致来回震荡，所以引入 4 个稳定机制：

**机制 1：比例控制**

偏差越大调整幅度越大，偏差越小调整幅度越小。接近目标时自然减速，避免过冲。

```python
error = (rho_ema - RHO_IDEAL) / RHO_IDEAL  # 归一化误差
# ρ=2.0 时 error=0.24，大幅调整
# ρ=1.65 时 error=0.02，微幅调整
log_lam = math.log(lambda_wd) - ADAPTIVE_ALPHA * error  # 在 log 空间做比例调整
lambda_wd = math.exp(log_lam)
```

**机制 2：EMA 平滑**

对 ρ 做指数移动平均（Exponential Moving Average），平滑掉训练过程中的短期波动，避免一次偶然的 ρ 跳变就让控制器过度反应。

```python
# β=0.9：新值只占 10%，旧值占 90%，变化缓慢且稳定
rho_ema = ADAPTIVE_EMA_BETA * rho_ema + (1 - ADAPTIVE_EMA_BETA) * rho_current
```

**机制 3：Dead zone（死区）**

当 ρ 偏差 < 5% 时不再调整 λ_wd。"够近了就别折腾了"，防止在目标附近做无意义的微调引发抖动。

```python
if abs(error) > ADAPTIVE_EPSILON:  # ε=0.05，即 5%
    # 偏差够大才调整
    ...
# 否则跳过，保持 lambda_wd 不变
```

**机制 4：Warmup（预热）**

前 2000 个 epoch 固定 λ_wd=1e-3 不做自适应。因为训练刚开始权重是随机的，ρ 值没有参考意义，先让网络学到基本函数形状再开启控制。

```python
if ep >= ADAPTIVE_WARMUP and ep % ADAPTIVE_CHECK_INTERVAL == 0:
    # warmup 结束后，每 100 epoch 检查一次
    ...
```

### 完整的自适应控制代码

以下是训练循环中 Adaptive-WD 的完整实现：

```python
lambda_wd = 1e-3   # 初始 WD 强度
rho_ema = None      # EMA 平滑后的 ρ

for ep in range(30000):
    # --- 正常前向传播 ---
    pred = model(xt)
    loss = MSELoss(pred, yt)

    # --- Adaptive-WD: 根据 ρ 动态调整 λ_wd ---
    if ep >= 2000 and ep % 100 == 0:              # warmup + 检查间隔
        rho_current = compute_theta_min(model)      # 计算当前 ρ = 所有层 min Θ
        if rho_ema is None:
            rho_ema = rho_current
        else:
            rho_ema = 0.9 * rho_ema + 0.1 * rho_current  # EMA 平滑
        error = (rho_ema - 1.618) / 1.618           # 归一化误差
        if abs(error) > 0.05:                        # dead zone
            log_lam = math.log(lambda_wd) - 0.15 * error  # 比例控制
            lambda_wd = math.exp(log_lam)
            lambda_wd = max(1e-5, min(1e-2, lambda_wd))   # 限幅

    # --- 加上 WD 正则化项 ---
    if lambda_wd > 0:
        l2 = sum(p.pow(2).sum() for p in model.parameters())
        loss = loss + lambda_wd * l2

    loss.backward()
    optimizer.step()
```

### 多层 ρ 计算代码（已更新为复平面网格搜索）

之前的版本用"按层公式计算 Θ 取最小值"，但这个方法对多层网络不准确（单神经元公式不适用于复合映射）。现已改为**复平面网格搜索**：在 z = x + iy 网格上逐层前向传播，找到每个 tanh 层输入的虚部接近 ±π/2（tanh 极点）的位置，对应的 y 值就是最近奇点到实轴的距离。

```python
def compute_rho_complex_plane(model, x_range=(-1.5, 1.5), y_range=(0.001, 1.5),
                               nx=100, ny=300, pole_tol=0.1):
    """复平面网格搜索计算 ρ。
    
    原理：tanh(z) 在 Im(z) = ±π/2 处有极点。
    对多层网络，逐层做复数前向传播：
      z → Linear → (检查虚部是否接近 ±π/2) → Tanh → 下一层...
    找到使得某个神经元的 tanh 输入虚部接近 ±π/2 的最小 y 值。
    """
    x_grid = np.linspace(x_range[0], x_range[1], nx)
    y_grid = np.linspace(y_range[0], y_range[1], ny)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = X + 1j * Y

    z = torch.tensor(Z, dtype=torch.complex128)
    curr = z.unsqueeze(-1)  # (ny, nx, 1)
    min_y = y_range[1]

    for i, layer in enumerate(model.net):
        if isinstance(layer, nn.Linear):
            W = layer.weight.to(torch.complex128)
            b = layer.bias.to(torch.complex128)
            curr_linear = torch.matmul(curr, W.t()) + b  # (..., H)

            if i+1 < len(model.net) and isinstance(model.net[i+1], nn.Tanh):
                # 检查每个神经元的 tanh 输入虚部是否接近 ±π/2
                imag_part = curr_linear.imag.detach().cpu().numpy()
                dist_pos = np.abs(imag_part - np.pi/2)
                dist_neg = np.abs(imag_part + np.pi/2)
                dist_min = np.minimum(dist_pos, dist_neg)

                # 从最小的 y 开始扫描，找到第一个"接近极点"的 y
                for iy in range(ny):
                    if dist_min[iy, :, :].min() < pole_tol:
                        if y_grid[iy] < min_y:
                            min_y = y_grid[iy]
                        break

                curr = torch.tanh(curr_linear)
            else:
                curr = curr_linear
        elif isinstance(layer, nn.Tanh):
            pass

    rho = min_y + np.sqrt(1 + min_y**2)  # ρ = d + √(1+d²)
    return rho, min_y
```

**与旧方法的对比**（smoke test, 60pt uniform, 5000ep）：

| 方法 | ρ_复平面 | ρ_公式(旧) | 差异 |
|------|---------|-----------|------|
| NoReg | 1.016 | 1.285 | 公式高估 21% |
| WD 1e-3 | 1.522 | 2.674 | 公式高估 76% |
| ρ+WD(v3) | 1.047 | 1.426 | 公式高估 36% |

结论：按层公式对多层网络**系统性高估 ρ**，因为它没有考虑多层复合映射把奇点推近实轴的效应。

旧的按层公式仍保留用于 ρ+WD 的 loss penalty 计算（需要可微分，复平面搜索不可微）：

```python
def compute_all_layer_theta(model):
    """按层公式（仅用于 ρ+WD 的 loss penalty，需要可微分）"""
    thetas = []
    for i, layer in enumerate(model.net):
        if isinstance(layer, nn.Linear) and i+1 < len(model.net) and isinstance(model.net[i+1], nn.Tanh):
            w = layer.weight
            if w.shape[1] == 1:
                w_abs = w.abs().squeeze(1)
            else:
                w_abs = w.norm(dim=1)
            r = B_TANH / w_abs.clamp(min=1e-10)
            theta = r + (1.0 + r**2).sqrt()
            thetas.append(theta)
    return torch.cat(thetas)
```

### ρ+WD (v3 baseline) 代码

作为对照，v3 的方法是把 ρ 直接放入 loss，用 softmin 做可微估计：

```python
def compute_rho_penalty(model, rho_target, lam_rho, tau=0.2):
    theta_all = compute_all_layer_theta(model)
    # softmin: 聚焦最小的 Θ，可微分
    log_theta = torch.log(theta_all)
    weights = torch.softmax(-log_theta / tau, dim=0)
    rho_current = (weights * theta_all).sum()
    # penalty: (log ρ_current - log ρ_target)²
    log_diff = torch.log(rho_current) - math.log(rho_target)
    penalty = lam_rho * log_diff**2  # lam_rho=5000
    return penalty, rho_current.item()

# 在训练循环中：
# loss = MSE + 3e-3 * Σw² + 5000 * (log ρ - log ρ_target)²
```

### Cosine-WD 代码

WD 强度按余弦曲线从 3e-3 衰减到 0，不看 ρ，只按时间走：

```python
lambda_wd = 3e-3 * 0.5 * (1 + math.cos(math.pi * epoch / 30000))
# epoch=0 → λ=3e-3 (最强)
# epoch=15000 → λ=1.5e-3 (一半)
# epoch=30000 → λ≈0 (接近无正则化)
```

### λ_wd 演化图解释

下图展示了不同方法的 WD 强度（λ_wd）随训练 epoch 的变化：

![λ_wd Evolution](figures/exp_h_v4_adam_n40_uniform.png)
（取自 N=40 uniform Adam 结果的右下子图）

- **纵轴（λ_wd）**：weight decay 的强度系数。λ_wd 越大，对权重的惩罚越强，网络越倾向于小权重（高频能力弱）；λ_wd 越小，惩罚越弱，网络权重自由增长（高频能力强但易过拟合）
- **横轴**：训练 epoch
- **紫色线（Adaptive）**：前 2000 epoch 固定在 1e-3（warmup），之后根据 ρ 动态调整。可以看到它持续下降到 ~1e-5 附近并稳定——说明控制器发现 ρ 偏高，持续减小 WD 让权重增长
- **青色线（Cosine-WD）**：按余弦曲线平滑衰减到接近 0
- **虚线（WD 1e-3 / 3e-3 / 1e-2）**：固定值，不随训练变化

**画这张图的意义**：直观展示 Adaptive-WD 的控制律是否在工作——它是否根据 ρ 做出了合理的调整。从图中可以看到控制器确实在持续减小 WD（因为 ρ 偏高），但最终稳定在 ~1e-5，接近无正则化状态。

---

## 2. Adam 结果

### 2.1 N=20 切比雪夫采样

![Adam N=20 Chebyshev](figures/exp_h_v4_adam_n20_cheb.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 5.43e-06 | 8.01e-02 | 1.5e+7x | 1.259 |
| WD 1e-3 | 4.61e-02 | 5.03e-02 | 1.2x | 2.583 |
| WD 3e-3 | 5.24e-02 | **4.66e-02** | 1.0x | 2.765 |
| WD 1e-2 | 9.48e-02 | 9.64e-02 | 1.1x | 3336 |
| ρ+WD(v3) | 5.33e-02 | 5.72e-02 | 1.1x | **1.601** |
| Adaptive | 7.10e-03 | 7.51e-02 | 221x | 1.770 |
| Cosine-WD | 2.89e-02 | 8.46e-02 | 6.7x | 1.674 |

**观察**：NoReg 完全过拟合（拟合曲线剧烈振荡穿过所有噪声点）。WD 3e-3 test MSE 最低，ρ+WD 的 θ 精确收敛到 ρ_ideal。Adaptive 的 θ=1.770 方向正确但 test MSE 偏高。

### 2.2 N=40 均匀采样

![Adam N=40 Uniform](figures/exp_h_v4_adam_n40_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 5.02e-05 | 3.73e-02 | 2.1e+8x | 1.201 |
| WD 1e-3 | 6.29e-02 | 3.81e-02 | 0.7x | 3.299 |
| WD 3e-3 | 6.91e-02 | 3.67e-02 | 0.5x | 3.570 |
| WD 1e-2 | 1.48e-01 | 1.02e-01 | 0.7x | 17653 |
| ρ+WD(v3) | 6.85e-02 | 3.77e-02 | 0.6x | **1.599** |
| **Adaptive** | 1.77e-04 | **3.38e-02** | 1588x | 2.015 |
| Cosine-WD | 6.91e-02 | 4.98e-02 | 0.8x | 6.3e+9 |

**观察**：Adaptive 达到了最低 test MSE（3.38e-02），但 Gen Gap=1588x 说明仍在严重过拟合——它的低 test MSE 可能来自"刚好还没过拟合太多"的临界点，方差很大。

### 2.3 N=60 均匀采样

![Adam N=60 Uniform](figures/exp_h_v4_adam_n60_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 2.78e-04 | 3.69e-02 | 3201x | 1.138 |
| WD 1e-3 | 6.68e-02 | **3.46e-02** | 0.5x | 2.782 |
| WD 3e-3 | 8.00e-02 | 4.91e-02 | 0.6x | 829 |
| WD 1e-2 | 1.31e-01 | 1.02e-01 | 0.8x | 5197 |
| ρ+WD(v3) | 6.94e-02 | 3.60e-02 | 0.5x | **1.606** |
| Adaptive | 2.28e-03 | 3.47e-02 | 62x | 1.762 |
| Cosine-WD | 5.00e-02 | 3.39e-02 | 1.1x | 1.661 |

**观察**：Adaptive test MSE（3.47e-02）与 WD 1e-3（3.46e-02）持平，但 Gen Gap=62x 仍然显著过拟合。

### 2.4 N=80 均匀采样

![Adam N=80 Uniform](figures/exp_h_v4_adam_n80_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 2.86e-05 | 3.50e-02 | 13435x | 1.124 |
| WD 1e-3 | 5.97e-02 | 3.37e-02 | 0.6x | 2.916 |
| WD 3e-3 | 6.46e-02 | 3.81e-02 | 0.6x | 3.122 |
| WD 1e-2 | 1.21e-01 | 9.11e-02 | 0.8x | 2032 |
| ρ+WD(v3) | 6.24e-02 | 3.62e-02 | 0.6x | **1.609** |
| **Adaptive** | 3.65e-03 | **3.18e-02** | 17.7x | 1.708 |
| Cosine-WD | 7.11e-02 | 4.77e-02 | 0.6x | 33.1 |

**观察**：Adaptive 再次达到最低 test MSE（3.18e-02），但 Gen Gap=17.7x 仍在过拟合。

### Adam 小结

1. **ρ+WD(v3) 的 θ→ρ_ideal 收敛极其稳定**：无论数据量（20～80）和采样方式，θ_final 始终在 1.599～1.609，精确锁定 ρ_ideal=1.618
2. **Adaptive-WD 在 20/60 点时 test MSE 不是最低，在 40/80 点时 test MSE 最低**——但即使最低，Gen Gap 仍然很大（17.7～1588x），说明仍在过拟合
3. **从拟合曲线图看，Adaptive 的曲线仍然有明显振荡**，频谱系数图也没有显著改善——ρ 虽然接近目标，但网络实际上仍在记忆噪声
4. **数据量越大，方法间差异越小**：80 点时所有方法的 test MSE 都在 3.2～3.8e-2 范围内

---

## 3. SGD 结果

### 3.1 N=20 切比雪夫采样

![SGD N=20 Chebyshev](figures/exp_h_v4_sgd_n20_cheb.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 2.73e-02 | 7.45e-02 | 2.9x | 2.463 |
| WD 3e-3 | 5.16e-02 | 4.63e-02 | 1.0x | 3.150 |
| ρ+WD(v3) | 5.00e-02 | 4.74e-02 | 1.1x | **1.510** |
| Adaptive | 2.82e-02 | 7.60e-02 | 2.8x | 2.440 |

### 3.2 N=40 均匀采样

![SGD N=40 Uniform](figures/exp_h_v4_sgd_n40_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 5.91e-02 | 4.11e-02 | 0.8x | 2.971 |
| WD 3e-3 | 6.67e-02 | 3.57e-02 | 0.5x | 3.097 |
| ρ+WD(v3) | 6.45e-02 | 3.69e-02 | 0.6x | **1.507** |
| Adaptive | 5.93e-02 | 4.06e-02 | 0.7x | 3.038 |

### 3.3 N=60 均匀采样

![SGD N=60 Uniform](figures/exp_h_v4_sgd_n60_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 6.44e-02 | 3.64e-02 | 0.6x | 3.191 |
| WD 3e-3 | 6.92e-02 | 3.52e-02 | 0.5x | 3.143 |
| ρ+WD(v3) | 6.88e-02 | 3.50e-02 | 0.5x | **1.508** |
| Adaptive | 6.47e-02 | 3.62e-02 | 0.6x | 3.306 |

### 3.4 N=80 均匀采样

![SGD N=80 Uniform](figures/exp_h_v4_sgd_n80_uniform.png)

| 方法 | Train MSE | Test MSE | Gen Gap | θ_final |
|------|-----------|----------|---------|---------|
| NoReg | 5.82e-02 | 3.48e-02 | 0.6x | 3.398 |
| WD 3e-3 | 6.13e-02 | 3.43e-02 | 0.6x | 3.271 |
| ρ+WD(v3) | 6.05e-02 | 3.35e-02 | 0.6x | **1.509** |
| Adaptive | 5.82e-02 | 3.48e-02 | 0.6x | 3.540 |

### SGD 小结

**SGD（lr=0.01）在 5 层深网络上基本没有充分学习**：

1. **ρ 几乎不变**：从 ρ 演化图看，所有方法的 ρ 都停在 3.0～3.5 附近（远高于 ρ_ideal=1.618），说明 SGD 的学习率太小，权重几乎没怎么增长
2. **NoReg 也没有过拟合**：Gen Gap 仅 0.6～2.9x，拟合曲线虽有振荡但振幅远不如 Adam
3. **Adaptive 的 λ_wd 迅速降到下限 1e-5**：控制器检测到 ρ >> ρ_ideal，持续减小 WD，但即使 WD 降到最低，SGD 的学习也不够快来让权重增长
4. **各方法 test MSE 差异极小**（3.3～4.1e-2），正则化方法没有发挥空间
5. **结论：SGD 的低学习率 + 5 层深度导致训练不充分**，无法作为正则化方法的有效测试场景

---

## 4. 问题分析

### 问题 1：Adaptive-WD 在 20/60 点时 test MSE 不是最低

在 20 点切比雪夫和 60 点均匀条件下，Adaptive 的 test MSE 分别为 7.51e-02 和 3.47e-02，不如 WD 3e-3（4.66e-02）和 WD 1e-3（3.46e-02）。

**原因**：Adaptive 的 λ_wd 在训练后期降到 ~1e-5，接近无正则化。控制器虽然检测到 ρ 在 ρ_ideal 附近，但 WD 已经太弱，无法阻止网络继续过拟合噪声。

### 问题 2：40/80 点时 Adaptive test MSE 最低，但方差大

在 40 点和 80 点条件下，Adaptive 的均值 test MSE 最低（3.38e-02 和 3.18e-02），但 Gen Gap 很大（1588x 和 17.7x）。

**原因**：这本质上是"幸存者偏差"——Adaptive 在部分 seed 上因为 λ_wd 恰好在合适的时机到达合适的值，泛化效果不错；但在其他 seed 上可能完全过拟合。平均下来 test MSE 可能低，但不稳定。

### 问题 3：ρ 趋近目标但拟合仍然过拟合，频谱没改善

**这是最关键的问题。** 即使 Adaptive 的 θ_final 接近 ρ_ideal（如 N=80 时 θ=1.708，偏差仅 5.6%），从拟合曲线看仍然有明显的过拟合振荡，频谱系数图也没有显示出明显的高频压制。

**根因分析**：

ρ 的计算是 `min Θ across all layers`，取的是所有神经元中最小的一个 Θ。这意味着：
- 即使全局 min Θ ≈ ρ_ideal，**绝大多数神经元的 Θ 可能远大于或远小于 ρ_ideal**
- 少数几个大权重神经元（Θ 很小）就足以让网络记住噪声
- 全局 WD 对所有参数施加相同的惩罚，无法针对这些"问题神经元"精准施压

换言之：**ρ 作为 min Θ 的宏观指标接近目标，但微观上网络的频率分布仍然不均匀。**

### 问题 4：间接控制的根本局限

| 维度 | ρ+WD (v3, 直接控制) | Adaptive-WD (间接控制) |
|------|-------------------|---------------------|
| ρ 的角色 | Loss 中的梯度项，每步优化 | 只是观测量，每 100ep 调一次 |
| 控制链路 | ρ → ∂L/∂w → Δw（1步直达）| ρ → λ_wd → ∂L/∂w → Δw → ρ（多步延迟）|
| 针对性 | ρ-penalty 梯度对每个神经元不同 | 全局 WD 对所有参数相同 |
| θ→ρ_ideal 精度 | 偏差 ≤ 1.2% | 偏差 5～50% |

---

## 5. 后续改进方向

1. **分层/分神经元的自适应 WD**：不对所有参数施加相同的 λ_wd，而是根据每层（甚至每个神经元）的 Θ 值分别调整——Θ 太小的神经元加强惩罚，Θ 已经够大的减弱惩罚

2. **结合直接 + 间接控制**：保留 ρ+WD(v3) 的 ρ-penalty 提供梯度方向，同时用 Adaptive 机制动态调整 WD 的基础强度

3. **改善 SGD 场景**：增大 SGD 学习率（如 0.05～0.1），或使用 SGD + momentum，确保 SGD 在 5 层网络上也能充分学习

4. **增加训练 epoch**：当前 30000 epoch 在 5 层网络上可能不够，尤其对于 Adaptive-WD 需要更多时间让控制律收敛

---

更新时间: 2026-04-25 19:30
