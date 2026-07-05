# k* Crossover Point: std Comparison Report

## 实验目的

通过改变初始化 std 来移动交叉点 k*，使 parity plot 上的拐点更明显。

## k* 计算方法

1. **ρ_net**（参数法）：θ_min = min_l [B/|w_l| + √(1 + (B/|w_l|)²)]，B = π/2
2. **H_kk**：H 矩阵对角元素（epoch 0，J@Jᵀ 的对角线）
3. **μ_k**：|measured slope| / LR（训练窗口 [100, 3000] 的线性回归）
4. **f(k) = H_kk / μ_k**：自身项占比
5. **k\***：在 ln(f) vs k 空间线性插值，找 f(k*) = 0.5
6. **γ_∞ = ½(1 - ln ρ_t / ln ρ_net)**

无循环依赖：直接从 H_kk 和 measured slope 计算，不需要先确定 S̄。

## 参数对比

| 参数 | Default init | std=0.8 |
|------|-------------|---------|
| init 方式 | PyTorch uniform U[-1,1] | Normal(0, 0.8²) |
| 实际 std | 0.5746 | 0.8303 |
| ρ_net | 3.4499 | 1.9258 |
| ρ_t | 1.2198 | 1.2198 |
| ρ_t / ρ_net | 0.3536 | 0.6334 |
| ρ_net⁻² | 0.0840 | 0.2696 |
| k* | **2.92** | **2.32** |
| γ_∞ | 0.4198 | 0.3484 |

## f(k) 自身项占比

| k | f(k) default | f(k) std=0.8 |
|---|-------------|-------------|
| 2 | 1.851996 | 0.654989 |
| 4 | 0.106642 | 0.119451 |
| 6 | 0.006251 | 0.026222 |
| 8 | 0.000783 | 0.006669 |
| 10 | 0.000063 | 0.002005 |

## 物理解释

增大 std（0.58 → 0.80）的效果链条：
- 第一层权重 |w_l| 更大 → tanh 奇点对应的 ρ_l = B/|w_l| + √(1+(B/|w_l|)²) 更小
- ρ_net 从 3.45 降到 1.93
- 自身项衰减基底 ρ_net⁻² 从 0.0840 增大到 0.2696（自身项衰减更慢）
- 耦合项衰减基底 ρ_t/ρ_net 从 0.3536 增大到 0.6334（耦合项也更慢）
- 但两者的比值变化使得自身项在更高 k 处仍能主导 → k* 增大

## 输出文件

- `figures/sgd_parity_kstar_default.{pdf,png}`：原始 std 的 parity plot
- `figures/sgd_parity_kstar_std0p8.{pdf,png}`：std=0.8 的 parity plot
- 本文档：`kstar_std_comparison.md`

## 实验配置

- Model: SingleMLP(128), tanh, float64
- Target: Runge-0.2, f(x) = 1/(1+(x/0.2)²)
- Optimizer: SGD, lr=1e-3
- Epochs: 15000
- Seeds: [42, 123, 456, 789, 1024]
- Training points: 2000 Chebyshev
- Decay rate fit window: epoch [100, 3000]
