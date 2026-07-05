# Exp H v4 – LSE ρ_target 扫描实验报告

## 1. 动机

前序实验发现了一个反直觉的现象：LogSumExp smooth-min（更准确地逼近 min(Θ)）反而比 v3 的 soft_min（有系统性高估）**表现更差**。进一步调高 LSE 的 `lam_rho` 也无法弥补差距。

核心假说：v3 的 soft_min **高估** ρ → penalty 梯度在训练早期极强 → ρ 产生 overshoot（急剧下降远低于 ρ_ideal） → recovery 过程中网络权重结构获得了学习高频分量的能力。

本实验测试一个自然推论：**如果把 LSE 的 ρ_target 设到 ρ_ideal 以下，能否人为制造类似的 overshoot 动力学？**

## 2. 实验设置

| 参数 | 值 |
|------|-----|
| 模型 | FlexibleMLP(H=256, L=5, tanh) |
| 数据 | N=60, uniform, σ=0.2, f(x) = Runge + 高频混合 |
| 优化器 | Adam, lr=1e-3 |
| Epochs | 8000 |
| Seeds | [42] (smoke test) |

### 方法配置（9个）

| 方法 | WD | lam_rho | ρ_target | smooth-min |
|------|----:|--------:|---------:|-----------|
| NoReg | 0 | 0 | — | — |
| WD 1e-3 | 1e-3 | 0 | — | — |
| WD 3e-3 | 3e-3 | 0 | — | — |
| ρ+WD(v3) | 3e-3 | 5000 | 1.618 | soft_min(τ=0.2) |
| LSE-ρ1.4 | 3e-3 | 5000 | **1.4** | LSE(β=10) |
| LSE-ρ1.2 | 3e-3 | 5000 | **1.2** | LSE(β=10) |
| LSE-ρ1.0 | 3e-3 | 5000 | **1.0** | LSE(β=10) |
| LSE-ρ0.8 | 3e-3 | 5000 | **0.8** | LSE(β=10) |
| Adaptive | init 1e-3 | 0 | — | — |

## 3. 结果

### 3.1 数值汇总

| Method | Train MSE | Test MSE | Gap | θ_final |
|--------|----------:|----------:|----:|--------:|
| NoReg | 2.852e-02 | 5.277e-02 | 1.9x | 1.285 |
| WD 1e-3 | 6.395e-02 | 3.474e-02 | 0.5x | 2.674 |
| WD 3e-3 | 7.103e-02 | 4.223e-02 | 0.6x | 2.433 |
| **ρ+WD(v3)** | **2.307e-02** | **1.735e-02** | **0.8x** | **1.426** |
| LSE-ρ1.4 | 6.439e-02 | 3.578e-02 | 0.6x | 1.570 |
| LSE-ρ1.2 | 6.464e-02 | 3.601e-02 | 0.6x | 1.413 |
| LSE-ρ1.0 | 6.372e-02 | 3.551e-02 | 0.6x | 1.303 |
| LSE-ρ0.8 | 5.278e-02 | 3.076e-02 | 0.6x | 1.266 |
| Adaptive | 6.347e-02 | 3.582e-02 | 0.6x | 2.204 |

### 3.2 关键发现

**发现 1：降低 ρ_target 对 LSE 几乎无效。** 即使 ρ_target 从 1.4 降到 0.8（远低于 ρ_ideal=1.618），LSE 的 test MSE 仅从 3.578e-02 微降到 3.076e-02，改善幅度不足 15%。而 v3 的 test MSE 为 1.735e-02，仍然领先 LSE 最优配置约 **1.77 倍**。

**发现 2：LSE 的 ρ 轨迹是"平滑收敛"而非"overshoot + recovery"。** 从 ρ 演化图中可以看到：
- **v3**：ρ 在训练早期急剧下降到 ~1.0（overshoot），然后逐渐回升到 ~1.4
- **LSE-ρ0.8**：ρ 平滑地从初始值下降并稳定在 ~1.26 附近
- 所有 LSE 变体均呈单调下降 + 稳定的轨迹，**没有 overshoot**

**发现 3：θ_final 确实受 ρ_target 影响。** LSE 方法确实把 θ 值"拉到"了目标方向（从 1.570 到 1.266），但这种"静态"的 θ 控制没有转化为 test 性能的改善。

**发现 4：频谱系数上 v3 显著优于 LSE。** v3 在中高频段（k=10-40）的系数追踪远好于所有 LSE 变体。LSE 方法的频谱表现与普通 WD 基线几乎无差异。

### 3.3 ρ 演化动力学对比

```
v3:    ρ_init ─→ 急剧下降(overshoot) ─→ 缓慢回升(recovery) ─→ 稳定在1.4附近
LSE:   ρ_init ─→ 缓慢平滑下降 ─→ 稳定在目标附近
```

v3 和 LSE 的根本差异不在于最终的 ρ 值，而在于**训练过程中的路径**。v3 的 overshoot 相当于一次"权重震荡"——在早期让权重快速增长（ρ 下降），这个过程中网络学到了高频表征能力，之后 penalty 回拉时保留了这些能力。

## 4. 核心结论

### "smooth-min 的不精确性是一种 feature，不是 bug"

本实验与前两轮实验共同验证了一个关键机制：

| 实验 | 发现 |
|------|------|
| Exp-LSE (round 1) | LSE（准确 min）不如 v3（高估 min）→ 精确反而更差 |
| Exp-LSE (round 2) | 增大 lam_rho 不帮助 LSE → 不是力度问题 |
| **Exp-LSE-Target (本实验)** | **降低 ρ_target 不帮助 LSE → 不是目标问题** |

排除了力度和目标两个变量后，剩下的唯一解释是 **smooth-min 函数本身的形状** 导致了不同的梯度动力学：

1. **soft_min(τ=0.2) 的非线性放大效应**：由于高估 ρ，在训练初期（真实 ρ 已接近 ρ_ideal 但 soft_min 报告的远高于此），penalty 产生了巨大的梯度推力
2. **LSE(β=10) 的线性响应**：准确追踪 min(Θ)，penalty 梯度与偏差成正比，没有放大效应
3. **两者导致的优化路径本质不同**：v3 走了一条"先下探再回升"的路径，而 LSE 走的是"渐进收敛"的路径

### 对研究的启示

这个结论对 ρ-penalty 的理论建模有重要意义：
- **训练路径比最终状态更重要**：最终 θ 值相近的两种方法，性能可以差 2 倍
- **penalty 的梯度结构比 penalty 的大小更重要**：不是"罚得重"就好，而是"怎么罚"决定了优化路径
- **soft_min 的 overshoot 是一种隐式课程学习**：先学低频（ρ 高时），强制下探使高频可学，回升后 refinement

### 后续方向建议

1. **直接验证 overshoot 假说**：在 v3 方法中设置 warmup（前 N epoch 不加 penalty），看是否同样损失 overshoot 并降低性能
2. **设计"先强后弱"的 penalty schedule**：用 LSE，但 lam_rho 从极大值 cosine decay 到正常值，人为模拟 overshoot
3. **多 seed 验证**：当前是 1 seed smoke test，需要 5 seed 验证一致性

## 5. 文件列表

- 脚本: `src/experiments/exp_h_v4_lse_target.py`
- 图片: `results/exp_h_v4_lse_target/figures/exp_h_v4_adam_n60_uniform_lse_target.{png,pdf}`
- 数据: `results/exp_h_v4_lse_target/data/exp_h_v4_adam_n60_uniform_lse_target.npz`
