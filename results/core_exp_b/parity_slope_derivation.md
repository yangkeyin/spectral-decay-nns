# Parity Plot 斜率偏差的理论推导

## 0. 问题描述

在 parity plot 中，我们画 |measured slope of $\ln|r_k(t)||$| vs |theory prediction $\alpha\lambda_k$|。

- 如果理论完美，所有点落在 $y=x$ 线上。
- 实测结果：**低频 k=2 接近 $y=x$，高频 k=4,6,8 系统性偏离。**
- 在 log-log 图中，偏离表现为 $\log|\text{measured}|$ vs $\log|\text{theory}|$ 的斜率 $\gamma \approx 0.4$，而非 1。

**目标：推导出 $\gamma$ 的解析公式，并解释其物理含义。**

---

## 1. 出发点：频率空间的 ODE

训练动力学为：
$$\frac{dr}{dt} = -\alpha H r$$

其中 $r_k(t)$ 是第 $k$ 个频率模式的残差，$H$ 是 GFS（Generalized Fourier Spectrum）Gram 矩阵。

对单个模式 $k$ 展开：
$$\frac{dr_k}{dt} = -\alpha \sum_{k'} H_{kk'}\, r_{k'}$$

两边除以 $r_k$：
$$\frac{d}{dt}\ln|r_k| = -\alpha \frac{\sum_{k'} H_{kk'}\, r_{k'}}{r_k}$$

定义**有效衰减率**（effective decay rate）：
$$\mu_k(t) \;\equiv\; \frac{\sum_{k'} H_{kk'}\, r_{k'}(t)}{r_k(t)}$$

则：
$$\frac{d}{dt}\ln|r_k| = -\alpha\,\mu_k(t)$$

**如果 $H$ 是严格对角矩阵**，则 $\mu_k = H_{kk}$，parity plot 完美成立。

**实际 $H$ 有非对角元素**，所以：
$$\mu_k = H_{kk} + \underbrace{\sum_{k'\neq k} H_{kk'}\frac{r_{k'}}{r_k}}_{\text{耦合修正项}}$$

---

## 2. H 矩阵的结构：$H = DBD$

论文中已证明（Proposition 5.2）：

$$H = D\,B\,D$$

其中 $D = \mathrm{diag}(\rho_{\min}^{0},\; \rho_{\min}^{-1},\; \rho_{\min}^{-2},\; \ldots)$ 是衰减对角矩阵。

**这里我们引入一个更一般的记法**：实际上 $\rho_{\min}$ 取决于网络参数（激活函数的奇点位置、权重大小等），在初始化时由网络结构决定，与目标函数无关。我们记为 $\rho_{\text{net}}$。

所以 $H$ 矩阵的每个元素满足：
$$H_{kk'} = D_k\, B_{kk'}\, D_{k'} = \rho_{\text{net}}^{-k}\; B_{kk'}\; \rho_{\text{net}}^{-k'}$$

即：
$$\boxed{H_{kk'} = B_{kk'}\;\rho_{\text{net}}^{-(k+k')}}$$

其中 $B$ 是一个"归一化"矩阵，其元素的量级相对均匀（不随 $k,k'$ 指数变化）。

**特别地**：
- 对角元素 $H_{kk} = B_{kk}\,\rho_{\text{net}}^{-2k}$，这就是论文中验证的 $|H_{kk}| \sim \rho^{-2k}$。
- 非对角元素 $H_{kk'}$ 也按 $\rho_{\text{net}}^{-(k+k')}$ 衰减。

---

## 3. 初始残差的结构：$r_k(0) \sim \rho_t^{-k}$

初始化时网络输出接近零（小权重初始化），因此：
$$r_k(0) \approx -c_k^{\text{target}}$$

其中 $c_k^{\text{target}}$ 是目标函数的第 $k$ 个切比雪夫系数。

对于 Runge 函数 $f(x) = 1/(1+(x/\beta)^2)$，切比雪夫系数满足（Trefethen 理论）：
$$|c_k| \sim C_c\;\rho_t^{-k}$$

其中 $\rho_t = \beta + \sqrt{\beta^2+1}$ 是目标函数的 Bernstein 椭圆参数。

所以：
$$\boxed{r_k(0) \sim C_r\;\rho_t^{-k}}$$

---

## 4. 耦合修正项的推导

### 为什么分析 $H_{kk'}\frac{r_{k'}}{r_k}$

回顾 $\mu_k$ 的定义（第 1 节）：

$$\mu_k = \frac{\sum_{k'} H_{kk'}\, r_{k'}}{r_k} = H_{kk} + \sum_{k'\neq k} H_{kk'}\frac{r_{k'}}{r_k}$$

$H_{kk'}\frac{r_{k'}}{r_k}$ 不是人为引入的，而是把 $\mu_k$ 按 $k'=k$ 和 $k'\neq k$ 拆分后**自然出现**的。每一项 $H_{kk'}\frac{r_{k'}}{r_k}$ 描述的是频率模式 $k'$ 对模式 $k$ 的有效衰减率的贡献。

### 代入 $H$ 和 $r$ 的结构

将 $H_{kk'} = B_{kk'}\,\rho_{\text{net}}^{-(k+k')}$（第 2 节）代入。对于残差比值 $r_{k'}/r_k$，**不直接用 $r_k(0)$ 代入**，而是保留时间依赖。假设各模式近似按自身特征值衰减：

$$r_k(t) \approx r_k(0)\,e^{-\alpha\lambda_k t}$$

则：

$$\frac{r_{k'}(t)}{r_k(t)} = \frac{r_{k'}(0)}{r_k(0)} \cdot e^{-\alpha(\lambda_{k'}-\lambda_k)t} = \rho_t^{k-k'} \cdot e^{-\alpha(\lambda_{k'}-\lambda_k)t}$$

代入耦合修正项：

$$H_{kk'}\frac{r_{k'}(t)}{r_k(t)} = B_{kk'}\,\rho_{\text{net}}^{-(k+k')} \cdot \rho_t^{k-k'} \cdot e^{-\alpha(\lambda_{k'}-\lambda_k)t}$$

整理指数（与之前相同），并将 $e^{-\alpha(\lambda_{k'}-\lambda_k)t} = e^{\alpha\lambda_k t} \cdot e^{-\alpha\lambda_{k'} t}$ 拆分：

$$= B_{kk'}\;\left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k \cdot e^{\alpha\lambda_k t} \cdot (\rho_t\,\rho_{\text{net}})^{-k'} \cdot e^{-\alpha\lambda_{k'} t}$$

### 对 $k'$ 求和

对 $k'$ 求和，注意 $e^{\alpha\lambda_k t}$ 不含 $k'$，可以提出来：

$$\sum_{k'\neq k} H_{kk'}\frac{r_{k'}(t)}{r_k(t)} = \left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k \cdot e^{\alpha\lambda_k t} \cdot \underbrace{\sum_{k'\neq k} B_{kk'}\;(\rho_t\,\rho_{\text{net}})^{-k'}\;e^{-\alpha\lambda_{k'} t}}_{S(t)}$$

定义**时间依赖的耦合强度**：
$$S(t) \;\equiv\; \sum_{k'\neq k} B_{kk'}\;(\rho_t\,\rho_{\text{net}})^{-k'}\;e^{-\alpha\lambda_{k'} t}$$

**近似**：如果 $B$ 矩阵的行元素对不同 $k$ 变化不大，则 $S(t)$ 对不同 $k$ 近似相同。

此时 $\mu_k(t)$ 的完整表达式为：

$$\boxed{\mu_k(t) \;=\; \underbrace{B_{kk}\,\rho_{\text{net}}^{-2k}}_{\text{自身项}} \;+\; \underbrace{\left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k \cdot e^{\alpha\lambda_k t} \cdot S(t)}_{\text{耦合修正项}}}$$

### 关键观察：$e^{\alpha\lambda_k t}$ 因子与适用条件

与直接用 $r_k(0)$ 代入相比，多出了一个 $e^{\alpha\lambda_k t}$ 因子。它依赖 $k$，破坏了 $(\rho_t/\rho_{\text{net}})^k$ 的完美分离。

但由于 $\lambda_k \sim C_\lambda\,\rho_{\text{net}}^{-2k}$，这个因子的大小取决于 $\alpha\lambda_k T$（训练窗口长度 $T$）：

| $k$ | $\alpha\lambda_k \cdot T$（Runge-0.2, $T=8000$） | $e^{\alpha\lambda_k T}$ | 影响 |
|-----|-----|-----|------|
| 2 | 1.56 | 4.74 | **不可忽略** |
| 4 | 0.002 | 1.002 | ≈ 1 |
| 6 | 4×10⁻⁶ | 1.000004 | ≈ 1 |
| 8 | 6×10⁻⁹ | ≈ 1 | ≈ 1 |

**当 $\alpha\lambda_k T \ll 1$ 时**（$k \geq 4$），$e^{\alpha\lambda_k t} \approx 1$，耦合修正项简化为 $(\rho_t/\rho_{\text{net}})^k \cdot S(t)$，$k$ 依赖性完美分离。

**当 $\alpha\lambda_k T$ 不小时**（$k = 2$），$e^{\alpha\lambda_k t}$ 不可忽略，$(\rho_t/\rho_{\text{net}})^k$ 的分离不成立——但此时自身项本身就主导了 $\mu_k$（$k=2$ 落在 $y=x$ 线上），耦合修正项的具体形式不重要。

因此，$\gamma$ 公式的适用条件 **$\alpha\lambda_k T \ll 1$** 与"耦合修正主导"的条件是**同一个条件**：自身衰减在训练窗口内不可观测 $\Leftrightarrow$ $e^{\alpha\lambda_k t} \approx 1$ $\Leftrightarrow$ 耦合项的 $k$ 依赖性由 $(\rho_t/\rho_{\text{net}})^k$ 完全决定。

在此条件下，measured slope 是训练窗口 $[t_1,t_2]$ 上 $-\alpha\mu_k(t)$ 的时间平均：

$$|\text{measured slope}_k| \approx \alpha\left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k \cdot \bar{S}$$

其中 $\bar{S} = \langle S(t) \rangle_T$ 是与 $k$ 无关的时间平均常数。

---

## 5. 两项的竞争与交叉

$\mu_k$ 由两项组成，两项都随 $k$ 增大而衰减，但**衰减速度不同**：

| 项 | 随 $k$ 增大的衰减基底 | Runge-0.2 数值 |
|---|---|---|
| 自身项 $B_{kk}\,\rho_{\text{net}}^{-2k}$ | $\rho_{\text{net}}^{-2} \approx 0.040$ | 每增加 $k=1$ 缩小 25 倍 |
| 耦合修正项 $S(\rho_t/\rho_{\text{net}})^k$ | $\rho_t/\rho_{\text{net}} \approx 0.243$ | 每增加 $k=1$ 缩小 4 倍 |

因为 $\rho_t/\rho_{\text{net}} \gg \rho_{\text{net}}^{-2}$（0.243 >> 0.040），自身项衰减得**快得多**。随着 $k$ 增大，必然存在一个交叉点 $k^*$：

- $k < k^*$：自身项 $\gg$ 耦合项 → $\mu_k \approx H_{kk} \approx \lambda_k$ → parity 准确
- $k > k^*$：耦合项 $\gg$ 自身项 → $\mu_k$ 偏离 $\lambda_k$ → parity 偏离

### 统一表述

注意到自身项 $B_{kk}\,\rho_{\text{net}}^{-2k} \approx \lambda_k$（$H$ 近似对角时特征值 ≈ 对角元素），所以 $\mu_k$ 可以写成：

$$\alpha\mu_k \;=\; \underbrace{\alpha\lambda_k}_{\text{theory}_k} \;+\; \underbrace{\alpha S\left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k}_{\text{耦合修正}}$$

即：**measured = theory + 耦合修正**。

- 当 $\text{theory}_k \gg \text{修正}$（低频）：measured $\approx$ theory，点落在 parity plot 的 $y=x$ 线上。
- 当 $\text{修正} \gg \text{theory}_k$（高频）：measured $\approx$ 修正，点偏离 $y=x$ 线，落在 $\gamma$ 线上。

实验数据验证：$k=2$ 的点落在 $y=x$ 附近，$k \geq 4$ 开始系统性偏离，说明交叉点在 $k=2$ 和 $k=4$ 之间。

---

## 6. 推导 log-log parity 斜率 $\gamma(k)$

### 通用公式推导

由第 4、5 节，measured slope 的绝对值为：

$$|\text{measured}_k| = \alpha\langle\mu_k(t)\rangle_T = \alpha\bigl[A(k) + E(k)\bigr]$$

其中：
- $A(k) = C_\lambda\,\rho_{\text{net}}^{-2k} \approx \lambda_k$（自身项）
- $E(k) = \bar{S}\left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k$（耦合修正项，$\bar{S}$ 吸收了 $e^{\alpha\lambda_k t}$ 的时间平均）
- $C_\lambda$ 是与 $k$ 无关的比例常数

理论预测：$|\text{theory}_k| = \alpha\lambda_k \sim \alpha\,C_\lambda\,\rho_{\text{net}}^{-2k}$。

在 log-log 空间中，$\gamma$ 定义为 $\ln|\text{measured}|$ 对 $\ln|\text{theory}|$ 的斜率。将 $k$ 视为连续变量：

$$\gamma(k) = \frac{d\ln|\text{measured}_k|/dk}{d\ln|\text{theory}_k|/dk}$$

**分母**：
$$\frac{d}{dk}\ln|\text{theory}_k| = \frac{d}{dk}\bigl[\ln(\alpha C_\lambda) - 2k\ln\rho_{\text{net}}\bigr] = -2\ln\rho_{\text{net}}$$

**分子**：
$$\frac{d}{dk}\ln(A+E) = \frac{A'(k) + E'(k)}{A(k) + E(k)}$$

其中：
$$A'(k) = -2A\ln\rho_{\text{net}}, \qquad E'(k) = E\ln\left(\frac{\rho_t}{\rho_{\text{net}}}\right)$$

代入：
$$\gamma(k) = \frac{-2A\ln\rho_{\text{net}} + E\ln(\rho_t/\rho_{\text{net}})}{(A+E)\cdot(-2\ln\rho_{\text{net}})}$$

$$= \frac{A}{A+E} + \frac{E}{A+E}\cdot\frac{-\ln(\rho_t/\rho_{\text{net}})}{2\ln\rho_{\text{net}}}$$

注意到：
$$\frac{-\ln(\rho_t/\rho_{\text{net}})}{2\ln\rho_{\text{net}}} = \frac{\ln\rho_{\text{net}} - \ln\rho_t}{2\ln\rho_{\text{net}}} = \frac{1}{2}\left(1 - \frac{\ln\rho_t}{\ln\rho_{\text{net}}}\right) \equiv \gamma_\infty$$

定义**自身项占比** $f(k) = A(k)/\bigl[A(k)+E(k)\bigr]$，得到通用公式：

$$\boxed{\gamma(k) = f(k)\cdot 1 + \bigl(1-f(k)\bigr)\cdot\gamma_\infty}$$

**$\gamma(k)$ 是完美 parity 斜率（$=1$）与高频极限斜率（$=\gamma_\infty$）的加权平均**，权重 $f(k)$ 是自身项在 $\mu_k$ 中的相对占比。

### 极限验证

| 条件 | $f(k)$ | $\gamma(k)$ | 含义 |
|------|--------|-------------|------|
| $k$ 小（$k=2$），自身项主导 | $f \to 1$ | $\gamma \to 1$ | 点落在 $y=x$ 线上 ✓ |
| $k$ 大（$k \geq 4$），耦合项主导 | $f \to 0$ | $\gamma \to \gamma_\infty$ | 点落在 $\gamma$ 修正线上 ✓ |

其中高频极限值为：

$$\boxed{\gamma_\infty = \frac{1}{2}\left(1 - \frac{\ln\rho_t}{\ln\rho_{\text{net}}}\right)}$$

### 关于 $e^{\alpha\lambda_k t}$ 因子的说明

严格来说，耦合修正项中 $\bar{S}_k = \langle e^{\alpha\lambda_k t}\,S(t)\rangle_T$ 依赖 $k$（通过 $\lambda_k$），所以 $E(k)$ 不是纯粹的 $(\rho_t/\rho_{\text{net}})^k$。但 $\bar{S}_k$ 随 $k$ 的变化（来自 $e^{\alpha\lambda_k t}$）远慢于 $(\rho_t/\rho_{\text{net}})^k$ 的指数衰减，因此 $E'(k) \approx E\ln(\rho_t/\rho_{\text{net}})$ 仍是好的近似。更关键的是：$\bar{S}_k$ 变化显著的区域（$\alpha\lambda_k T$ 不小，即 $k=2$）恰好是 $f \approx 1$ 的区域，此时 $\gamma(k) \approx 1$，$\bar{S}_k$ 的具体值不影响结果。

---

## 6B. 通用 $\gamma(k)$ 的完整推导链

本节**不做高频近似、不丢弃自身项**，从 $r_k(t) = r_k(0)\,e^{-\alpha\lambda_k t}$ 出发，保留所有项，一条推导链完整地得到通用 $\gamma(k)$ 公式。

### Step 1：$\mu_k(t)$ 的完整表达式

由第 1 节的定义：

$$\mu_k(t) = H_{kk} + \sum_{k'\neq k} H_{kk'}\,\frac{r_{k'}(t)}{r_k(t)}$$

代入 $r_{k'}(t) = r_{k'}(0)\,e^{-\alpha\lambda_{k'} t}$，残差比值为：

$$\frac{r_{k'}(t)}{r_k(t)} = \frac{r_{k'}(0)}{r_k(0)}\cdot e^{-\alpha(\lambda_{k'}-\lambda_k)t}$$

代入 $H_{kk'} = B_{kk'}\,\rho_{\text{net}}^{-(k+k')}$（第 2 节）和 $r_{k'}(0)/r_k(0) \approx \rho_t^{k-k'}$（第 3 节），整理得：

$$\mu_k(t) = \underbrace{B_{kk}\,\rho_{\text{net}}^{-2k}}_{A(k)} + \left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k \cdot e^{\alpha\lambda_k t} \cdot S(t)$$

其中 $S(t) = \sum_{k'\neq k} B_{kk'}\,(\rho_t\rho_{\text{net}})^{-k'}\,e^{-\alpha\lambda_{k'} t}$ 不依赖 $k$（详见第 4 节）。

### Step 2：定义 measured 和 theory

**measured slope**（训练窗口 $[t_1,t_2]$ 上 $\ln|r_k|$ 对 $t$ 的线性回归斜率）：

$$|\text{measured}_k| = \alpha\langle\mu_k(t)\rangle_T = \alpha\bigl[A(k) + E(k)\bigr]$$

其中：
$$A(k) = C_\lambda\,\rho_{\text{net}}^{-2k} \approx \lambda_k \qquad\text{（自身项）}$$
$$E(k) = \left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k \cdot \bar{S}_k \qquad\text{（耦合修正项）}$$
$$\bar{S}_k = \langle e^{\alpha\lambda_k t}\,S(t)\rangle_T \qquad\text{（包含时间依赖的有效耦合强度）}$$

**theory slope**（独立衰减预测）：

$$|\text{theory}_k| = \alpha\lambda_k \sim \alpha\,C_\lambda\,\rho_{\text{net}}^{-2k}$$

注：$C_\lambda$ 是与 $k$ 无关的比例常数，最终会被消去。

### Step 3：计算 $\gamma(k)$

在 log-log 空间中，$\gamma(k)$ 定义为局部斜率：

$$\gamma(k) = \frac{d\ln|\text{measured}_k|/dk}{d\ln|\text{theory}_k|/dk}$$

**分母**（只含 theory）：
$$\frac{d}{dk}\ln|\text{theory}_k| = -2\ln\rho_{\text{net}}$$

**分子**（含 $A+E$ 两项）：

$$\frac{d}{dk}\ln\bigl[A(k)+E(k)\bigr] = \frac{A'(k)+E'(k)}{A(k)+E(k)}$$

各项导数：
$$A'(k) = \frac{dA}{dk} = -2\,C_\lambda\,\rho_{\text{net}}^{-2k}\,\ln\rho_{\text{net}} = -2A\ln\rho_{\text{net}}$$

$$E'(k) \approx E\,\ln\!\left(\frac{\rho_t}{\rho_{\text{net}}}\right)$$

> $E'(k)$ 的近似说明：严格来说 $\bar{S}_k$ 也依赖 $k$（通过 $\lambda_k$），但其变化速度远慢于 $(\rho_t/\rho_{\text{net}})^k$ 的指数衰减，可忽略。见第 4 节的讨论。

**代入**：

$$\gamma(k) = \frac{-2A\ln\rho_{\text{net}} + E\ln(\rho_t/\rho_{\text{net}})}{(A+E)\cdot(-2\ln\rho_{\text{net}})}$$

**拆分**为 $A$ 和 $E$ 各自的贡献：

$$= \frac{A}{A+E}\cdot\frac{-2\ln\rho_{\text{net}}}{-2\ln\rho_{\text{net}}} + \frac{E}{A+E}\cdot\frac{\ln(\rho_t/\rho_{\text{net}})}{-2\ln\rho_{\text{net}}}$$

$$= \frac{A}{A+E}\cdot 1 + \frac{E}{A+E}\cdot\frac{\ln\rho_{\text{net}} - \ln\rho_t}{2\ln\rho_{\text{net}}}$$

### Step 4：识别 $\gamma_\infty$

第二项的系数恰好等于：

$$\frac{\ln\rho_{\text{net}} - \ln\rho_t}{2\ln\rho_{\text{net}}} = \frac{1}{2}\left(1 - \frac{\ln\rho_t}{\ln\rho_{\text{net}}}\right) \equiv \gamma_\infty$$

### Step 5：最终公式

定义**自身项占比**：
$$f(k) \;\equiv\; \frac{A(k)}{A(k)+E(k)} = \frac{\lambda_k}{\lambda_k + \bar{S}_k\left(\frac{\rho_t}{\rho_{\text{net}}}\right)^k}$$

得到：

$$\boxed{\gamma(k) = f(k)\cdot 1 + \bigl(1-f(k)\bigr)\cdot\gamma_\infty}$$

其中：

$$\boxed{\gamma_\infty = \frac{1}{2}\left(1 - \frac{\ln\rho_t}{\ln\rho_{\text{net}}}\right)}$$

### 公式解读

- $\gamma(k)$ 是 $1$（完美 parity）和 $\gamma_\infty$（高频极限）的**加权平均**
- 权重 $f(k)$ 是自身项在有效衰减率 $\mu_k$ 中的占比
- $f(k)$ 随 $k$ 增大**单调递减**（因为自身项衰减基底 $\rho_{\text{net}}^{-2} \approx 0.04$ 远小于耦合项基底 $\rho_t/\rho_{\text{net}} \approx 0.24$）
- 这个公式对**所有 $k$ 成立**，不需要区分"低频"和"高频"
- 在 parity plot 上：$y=x$ 线和 $\gamma_\infty$ 修正线是同一公式在 $f \to 1$ 和 $f \to 0$ 两个极限下的表现

### 与前文的关系

| 情况 | $f(k)$ | $\gamma(k)$ | 对应前文 |
|------|--------|-------------|---------|
| $k=2$，$\alpha\lambda_2 T = 1.56$ | $f \approx 1$ | $\gamma \approx 1$ | 第 5 节：自身项主导 |
| $k=4$，$\alpha\lambda_4 T = 0.002$ | $f \ll 1$ | $\gamma \approx \gamma_\infty$ | 第 6 节：耦合修正主导 |
| $k=6,8$ | $f \to 0$ | $\gamma = \gamma_\infty$ | 高频极限 |

---

## 7. 公式解读

### 7.1 参数含义

| 符号 | 含义 | 如何获得 |
|------|------|---------|
| $\rho_t$ | 目标函数的 Bernstein 椭圆参数 | 由目标函数解析性质决定：$\rho_t = \beta + \sqrt{\beta^2+1}$ |
| $\rho_{\text{net}}$ | 网络的有效 Bernstein 参数 | 从 H 矩阵特征值衰减率拟合：$\lambda_k/\lambda_{k+2} \approx \rho_{\text{net}}^4$ |
| $\gamma(k)$ | 模式 $k$ 处 log-log parity 的局部斜率 | $\gamma(k) = f\cdot 1 + (1-f)\cdot\gamma_\infty$，$f$ 为自身项占比 |
| $\gamma_\infty$ | 高频极限斜率 | $\gamma_\infty = \frac{1}{2}(1 - \ln\rho_t/\ln\rho_{\text{net}})$ |

### 7.2 极端情况（$\gamma_\infty$ 的取值范围）

| 条件 | $\gamma_\infty$ 值 | 含义 |
|------|-----------|------|
| $\rho_t \to 1$（非光滑目标）| $\gamma_\infty \to 1/2$ | 偏离最大，高频 measured $\propto$ theory$^{1/2}$ |
| $\rho_t = \rho_{\text{net}}$ | $\gamma_\infty = 0$ | measured 不再随 theory 变化（完全耦合主导） |
| $\rho_t \to \infty$（极光滑目标）| $\gamma_\infty < 0$ | 物理上不出现（$\rho_t$ 不会大于 $\rho_{\text{net}}$） |

注：通用公式 $\gamma(k) = f\cdot 1 + (1-f)\cdot\gamma_\infty$ 保证了 $\gamma(k) \in [\gamma_\infty,\; 1]$，低频端恒为 1。

### 7.3 物理图像

1. **理论预测** $\alpha\lambda_k$ 描述的是"如果每个频率模式独立衰减"的速率。
2. **实际训练**中，频率模式通过 $H$ 的非对角元素耦合。低频模式（$k'$ 小）衰减快、残差大，通过 $H_{kk'}$ 把高频模式"拖拽"着一起衰减。
3. 这种拖拽效应的强度正比于 $(\rho_t/\rho_{\text{net}})^k$：
   - $\rho_t$ 大（目标光滑）→ 低频残差相对高频更大 → 拖拽更强 → $\gamma$ 更小
   - $\rho_{\text{net}}$ 大（网络表达能力强）→ H 的非对角耦合更弱 → 拖拽更弱 → $\gamma$ 更大

---

## 8. 数值验证

### 8.1 $\rho_{\text{net}}$ 的估计

从 H 矩阵特征值：$\lambda_k/\lambda_{k+2}$ 的均值（$k=2,4,6$）为 635.4。

因为 $\lambda_k/\lambda_{k+2} = \rho_{\text{net}}^{-2k}/\rho_{\text{net}}^{-2(k+2)} = \rho_{\text{net}}^4$：
$$\rho_{\text{net}} = 635.4^{1/4} = 5.02$$

注意：$\rho_{\text{net}}$ 是网络属性（取决于架构和初始化），**与目标函数无关**。
Runge-0.2 和 Runge-0.5 使用同样的网络架构（SingleMLP, hidden_size=50, tanh），
所以共享相同的 $\rho_{\text{net}} = 5.02$。

### 8.2 $\gamma$ 的预测 vs 实测

| 目标函数 | $\rho_t$ | $\gamma_{\text{predicted}}$ | $\gamma_{\text{measured}}$（5 seeds 均值 ± std） |
|---------|---------|---------------------------|------------------------------------------------|
| Runge-0.2 | 1.220 | $\frac{1}{2}(1 - \frac{\ln 1.220}{\ln 5.021}) = 0.438$ | $0.446 \pm 0.029$ |
| Runge-0.5 | 1.618 | $\frac{1}{2}(1 - \frac{\ln 1.618}{\ln 5.021}) = 0.351$ | $0.364 \pm 0.029$ |

预测误差：2-4%，在种子间方差范围内。

### 8.3 每 2 模式衰减倍率的验证

理论预测：$|measured_{k}|/|measured_{k+2}| = (\rho_{\text{net}}/\rho_t)^2$

| 目标函数 | 预测倍率 | k=2→4 | k=4→6 | k=6→8 |
|---------|---------|-------|-------|-------|
| Runge-0.2 | 16.9 | 13.3 | 14.7 | 22.1 |
| Runge-0.5 | 9.6 | 7.8 | 8.7 | 13.3 |

量级吻合，但存在波动（$B$ 矩阵非严格恒定的效应）。

---

## 9. 推导中的关键假设

| 假设 | 说明 | 合理性 |
|------|------|--------|
| $H_{kk'} \sim \rho_{\text{net}}^{-(k+k')}$ | $H = DBD$ 分解 | 论文 Proposition 5.2 已证明 |
| $r_k(0) \sim \rho_t^{-k}$ | 初始残差 ≈ 目标切比雪夫系数 | 小权重初始化下模型输出 ≈ 0 |
| $S(t)$ 对不同 $k$ 近似相同 | $B$ 矩阵行求和对不同 $k$ 变化不大 | 近似成立；数据显示约 2-3x 波动 |
| $r_k(t) \approx r_k(0)\,e^{-\alpha\lambda_k t}$ | 各模式近似按自身特征值衰减 | 一阶近似；$H$ 近似对角时成立 |
| $\alpha\lambda_k T \ll 1$（$k \geq 4$） | $\gamma$ 公式需要 $e^{\alpha\lambda_k t} \approx 1$，等价于耦合项 $\gg$ 自身项 | 数据验证：$k=4$ 时 $\alpha\lambda_4 T = 0.002$；$k=2$ 不满足（$\alpha\lambda_2 T = 1.56$），但 $k=2$ 由自身项主导，不需要此近似 |

---

## 10. 总结

从 $\frac{d}{dt}\ln|r_k| = -\alpha\mu_k$ 出发，将有效衰减率 $\mu_k$ 分解为自身项（$\propto \rho_{\text{net}}^{-2k}$）和耦合修正项（$\propto (\rho_t/\rho_{\text{net}})^k$），保留 $r_k(t) = r_k(0)\,e^{-\alpha\lambda_k t}$ 的时间依赖，推导出通用的 log-log parity 局部斜率：

$$\gamma(k) = f(k)\cdot 1 + \bigl(1-f(k)\bigr)\cdot\gamma_\infty$$

其中 $f(k)$ 是自身项在 $\mu_k$ 中的占比，高频极限值为：

$$\gamma_\infty = \frac{1}{2}\left(1 - \frac{\ln\rho_t}{\ln\rho_{\text{net}}}\right)$$

**物理图像**：$\gamma(k)$ 是完美 parity（$=1$）和高频极限（$=\gamma_\infty$）的加权平均。低频模式（自身衰减可观测）由自身项主导，$\gamma \approx 1$；高频模式（自身衰减不可观测）由耦合修正主导，$\gamma \approx \gamma_\infty$。偏差完全由两个可观测量决定：目标函数的 $\rho_t$ 和网络的 $\rho_{\text{net}}$。
