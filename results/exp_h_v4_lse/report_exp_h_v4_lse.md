# Exp H v4-LSE: LogSumExp smooth-min 替换实验

## 一句话结论

**LogSumExp smooth-min (β=10) 对 min(Θ) 的逼近精度远优于旧版 soft_min（偏差 6% vs 48%），但 ρ+WD(LSE) 无论 lam_rho 取 5k/15k/30k/50k，test loss 都稳定在 3.56-3.63e-02，无法接近 ρ+WD(v3) 的 1.74e-02。根因不是 lam_rho 不够大——而是 LSE 和 v3 产生了本质不同的优化动力学：v3 的 soft_min 高估 ρ 导致 ρ 先 overshoot 到 ~1.3 再回升（U 形），在 overshoot 阶段完成了充分拟合；LSE 则单调缓降到 ~1.8 后进入 WD 主导的欠拟合平衡态。**

---

## 1. 实验动机

### 1.1 v3 soft_min 的缺陷

ρ+WD(v3) 中用 `soft_min_theta(tau=0.2)` 近似 min(Θ)：

```
weights = softmax(-log(θ)/τ)
ρ_soft = Σ weights_i · θ_i
```

这是一个**幂均值**，不是 smooth-min。对初始权重（hard min=3.434）：

| 方法 | ρ 估计值 | 偏差 |
|------|---------|------|
| hard min | 3.434 | 基准 |
| soft_min(τ=0.2) | **5.091** | **+48%** |
| LSE(β=10) | **3.225** | **−6%** |
| LSE(β=20) | **3.352** | −2.4% |

soft_min 严重高估 ρ，梯度传播路径也更复杂。

### 1.2 LogSumExp smooth-min

$$\rho_{\min} \approx -\frac{1}{\beta} \ln\left(\sum_l e^{-\beta \rho_l}\right), \quad \beta \to \infty$$

优势：
- 精确逼近 min（β=10 偏差仅 6%）
- 梯度干净：∂ρ_min/∂ρ_l = softmin_l
- `torch.logsumexp` 自带数值稳定处理
- β 有明确物理意义（越大越接近硬 min）

---

## 2. 实验设计

### 2.1 参数配置

| 参数 | 值 |
|------|------|
| 架构 | FlexibleMLP(256, num_hidden=5, tanh) |
| 数据 | N=60 uniform, σ=0.20 |
| Epochs | 8000 |
| Seeds | [42] |
| 优化器 | Adam, lr=1e-3 |

### 2.2 对比方法（11 种）

在 v4 的 7 种方法基础上新增 4 个 LSE 变体（扫描 lam_rho）：

| 方法 | ρ 近似 | lam_rho |
|------|--------|---------|
| ρ+WD(v3) | soft_min(τ=0.2) | 5000 |
| LSE-5k | LogSumExp(β=10) | 5,000 |
| LSE-15k | LogSumExp(β=10) | 15,000 |
| LSE-30k | LogSumExp(β=10) | 30,000 |
| LSE-50k | LogSumExp(β=10) | 50,000 |

---

## 3. 结果

### 3.1 数值汇总

| Method | Train | Test | Gap | θ_fin |
|--------|-------|------|-----|-------|
| NoReg | 2.85e-02 | 5.28e-02 | 1.9x | 1.285 |
| WD 1e-3 | 6.40e-02 | 3.47e-02 | 0.5x | 2.674 |
| WD 3e-3 | 7.10e-02 | 4.22e-02 | 0.6x | 2.433 |
| WD 1e-2 | 8.39e-02 | 5.40e-02 | 0.6x | 3.722 |
| **ρ+WD(v3)** | **2.31e-02** | **1.74e-02** | **0.8x** | **1.426** |
| LSE-5k | 6.44e-02 | 3.59e-02 | 0.6x | 1.743 |
| LSE-15k | 6.43e-02 | 3.56e-02 | 0.6x | 1.804 |
| LSE-30k | 6.41e-02 | 3.63e-02 | 0.6x | 1.808 |
| LSE-50k | 6.41e-02 | 3.59e-02 | 0.6x | 1.803 |
| Adaptive | 6.35e-02 | 3.58e-02 | 0.6x | 2.204 |
| Cosine-WD | 6.35e-02 | 3.60e-02 | 0.6x | 1.885 |

### 3.2 关键发现：增大 lam_rho 对 LSE 几乎无效

| 方法 | lam_rho | Test MSE | θ_fin |
|------|---------|----------|-------|
| LSE-5k | 5,000 | 3.59e-02 | 1.743 |
| LSE-15k | 15,000 | 3.56e-02 | 1.804 |
| LSE-30k | 30,000 | 3.63e-02 | 1.808 |
| LSE-50k | 50,000 | 3.59e-02 | 1.803 |
| **ρ+WD(v3)** | 5,000 | **1.74e-02** | **1.426** |

**lam_rho 从 5k 增大 10 倍到 50k，test loss 毫无改善（3.56~3.63e-02），θ_fin 反而从 1.743 升到 ~1.80（远离 ρ_ideal=1.618）！**

这排除了"LSE 只是需要更大的 lam_rho"的假设。差距的根因不在 penalty 系数。

---

## 4. 分析：两种本质不同的优化动力学

### 4.1 ρ 演化轨迹对比

从 ρ Evolution 图可以清晰看到：

**ρ+WD(v3)** — U 形轨迹（overshoot + recovery）：
```
epoch 0→500:    ρ 从 ~3.4 急降到 ~1.3  （penalty 主导，权重剧增）
epoch 500→8000: ρ 从 ~1.3 缓慢回升到 1.43 （WD 接管，权重被压回）
```

**LSE-{5k..50k}** — 单调缓降，全部收敛到同一平衡态：
```
epoch 0→3000:   ρ 从 ~3.4 缓慢降到 ~2.0  （penalty 弱于 v3）
epoch 3000→8000: ρ 继续降到 ~1.8 后稳定   （WD 和 penalty 平衡）
```

### 4.2 v3 为什么有 overshoot？

训练开始时 soft_min 高估 ρ=5.09（实际=3.43），产生的 penalty：

| 方法 | ρ 估计 | penalty = lam·(log ρ − log ρ_ideal)² |
|------|--------|-------------------------------------|
| v3 (lam=5k) | 5.091 | **6,567** |
| LSE (lam=5k) | 3.225 | 2,374 |
| LSE (lam=50k) | 3.225 | **23,740** |

即使 LSE-50k 的名义 penalty 也远大于 v3，但关键区别不在初始强度 — 而在于 **ρ 估计随权重变化的敏感度**。

### 4.3 核心机制：v3 的"正反馈"效应

v3 的 soft_min 高估程度随 θ 变化**非线性增大**：
- θ 分布窄（初始）→ 高估 ~48%
- 权重增长后，少数神经元 θ 很小 → 幂均值被 θ 大的神经元拉高 → 高估更严重
- 高估更多 → penalty 更强 → 权重增长更快 → **正反馈回路**

这个正反馈把 ρ 快速推到 ρ_ideal 以下（overshoot），然后 WD 的恢复力才能把它拉回来。

LSE 始终准确逼近 min → 无正反馈 → penalty 随 ρ→ρ_ideal 自然减弱 → 在 ρ ≈ 1.8 处与 WD 达成平衡，**不足以 overshoot**。

### 4.4 为什么 overshoot 阶段对 test loss 至关重要？

v3 在 overshoot 阶段（θ ≈ 1.3，低于 ρ_ideal）：
- ρ < ρ_ideal → 网络有更强的高频拟合能力
- 同时 WD 仍在控制整体权重不至于爆炸
- **这个阶段网络同时学到了低频和适当的高频成分**
- train=2.31e-02 说明拟合充分

LSE 始终 θ ≈ 1.7-1.8（高于 ρ_ideal）：
- 网络始终处于"保守"状态，高频能力不足
- **WD 和 penalty 都在压制权重，网络欠拟合**
- train=6.4e-02 说明连训练数据都没充分学到

### 4.5 增大 lam_rho 为什么不管用？

增大 lam_rho → 初始 penalty 更大 → 权重增长更快 → θ 降得更快 → **但同时 ρ_LSE 也更快接近 ρ_ideal → penalty 自然消退**。

LSE 的准确性创造了一个"自限"效应：penalty 因为准确而恰好在 ρ 到达 ρ_ideal 附近时消失，然后 WD 接管把 θ 推回 ~1.8。更大的 lam_rho 只是加速了"到达平衡点"的过程，但**平衡点本身不变**。

这解释了为什么 θ_fin 在 lam_rho=5k..50k 时几乎相同（1.74~1.81）。

---

## 5. 结论

### 5.1 负面结果的理论意义

这个实验揭示了一个反直觉的现象：**对 min(Θ) 的更准确的可微近似不一定导致更好的优化结果**。

soft_min 的"不准确"（高估 ρ）恰好创造了正反馈效应，使得 ρ overshoot 到目标以下 → 网络在低 ρ 区间充分拟合 → WD 把 ρ 拉回目标。这个动力学类似于 **momentum** 效应：先走过头再回来，沿途学到更多。

而 LogSumExp 的准确性消除了这个 momentum，使得 penalty 始终温和、ρ 单调逼近、网络始终处于欠拟合状态。

### 5.2 对实验方案的建议

1. **保留 v3 的 soft_min 用于 ρ+WD**：它的"不准确"是有益的设计特性
2. **如果要用 LSE，需要配合 ρ-overshoot 策略**：例如设定 ρ_target < ρ_ideal（如 1.3），让 LSE 把 ρ 推到过低位置，再靠 WD 恢复
3. **或用 LSE + 退火**：前期用大 β（接近硬 min），后期减小 β（允许更大的梯度扩散）

---

## 6. 数值验证：smooth-min 方法对比

5 层 256H 网络（1280 个神经元），初始权重 hard min(Θ) = 3.434：

| 方法 | 公式 | 值 | 偏差 |
|------|------|-----|------|
| hard min | min(Θ) | 3.434 | — |
| soft_min(τ=0.2) | Σ(θ^{-5}/Σθ^{-5})·θ | 5.091 | +48% |
| LSE(β=5) | −ln(Σ exp(−5θ))/5 | 2.903 | −15% |
| LSE(β=10) | −ln(Σ exp(−10θ))/10 | 3.225 | −6% |
| LSE(β=20) | −ln(Σ exp(−20θ))/20 | 3.352 | −2.4% |

LSE 总是**低估** min（因为 logsumexp ≥ max），β 越大越准。soft_min 是高估。

---

## 7. 复现

```bash
cd NN-Complex-Singularity

# 完整实验（11 methods, 1 seed, ~4 分钟）
.conda/bin/python3 src/experiments/exp_h_v4_logsumexp.py --opt adam

# 自定义 beta
.conda/bin/python3 src/experiments/exp_h_v4_logsumexp.py --opt adam --beta 20

# 多 seed
.conda/bin/python3 src/experiments/exp_h_v4_logsumexp.py --opt adam --seeds 42 123 456 789 1024
```

代码：`src/experiments/exp_h_v4_logsumexp.py`
数据：`results/exp_h_v4_lse/data/exp_h_v4_adam_n60_uniform_logsumexp.npz`
图片：`results/exp_h_v4_lse/figures/exp_h_v4_adam_n60_uniform_logsumexp.{png,pdf}`

---

更新时间: 2026-05-24
