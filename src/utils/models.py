"""
Neural network models for singularity experiments.

SingleMLP: 1 hidden layer (theory applies exactly)
DoubleMLP: 2 hidden layers (experimental extension)
FourierPEMLP: SingleMLP + Fourier position encoding (Exp D)
SirenMLP: sin activation with ω₀ scaling (Exp D comparison)
"""

import numpy as np
import torch
import torch.nn as nn


class SingleMLP(nn.Module):
    """Single hidden layer MLP: Linear(1,H) -> Tanh -> Linear(H,1)

    Theory (Graded H matrix) applies exactly to this architecture.
    """

    def __init__(self, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x)


class DoubleMLP(nn.Module):
    """Double hidden layer MLP: Linear(1,H) -> Tanh -> Linear(H,H) -> Tanh -> Linear(H,1)

    Theory does NOT directly apply; used for experimental extension to multi-layer.
    """

    def __init__(self, hidden_size=128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(1, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def forward(self, x):
        return self.net(x)


class FourierPEMLP(nn.Module):
    """单隐层 MLP + Fourier 位置编码 (Position Encoding)。

    架构: x → γ(x) → Linear(2m+1, H) → Tanh → Linear(H, 1)

    PE 编码包含原始 x（审阅共识：保证 m=0 退化为 SingleMLP）:
        γ(x) = [x, sin(ω₁x), cos(ω₁x), sin(ω₂x), cos(ω₂x), ..., sin(ωₘx), cos(ωₘx)]
    其中 ωᵢ = 2^{i-1} · π (NeRF 标准设置)

    当 m=0 时, γ(x) = [x]，输入维度 = 1，等价于 SingleMLP。

    Args:
        pe_freqs: int, PE 频率层数 m。m=0 表示无 PE（退化为 SingleMLP）。
                  m=2 → ω_max=2π, m=4 → ω_max=8π, m=8 → ω_max=128π
        hidden_size: int, 隐藏层神经元数量

    Attributes:
        pe_freqs: int, 存储的 PE 频率层数
        freqs: torch.Tensor, shape=(m,), PE 频率 [π, 2π, 4π, ..., 2^{m-1}π]
        net: nn.Sequential, 主网络 [Linear, Tanh, Linear]
    """

    def __init__(self, pe_freqs=4, hidden_size=128):
        super().__init__()
        self.pe_freqs = pe_freqs

        input_dim = 2 * pe_freqs + 1  # raw x + sin/cos pairs

        if pe_freqs > 0:
            freqs = torch.tensor(
                [2 ** i * np.pi for i in range(pe_freqs)], dtype=torch.float64
            )
            self.register_buffer("freqs", freqs)

        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, 1),
        )

    def encode(self, x):
        """Fourier 位置编码：将标量 x 映射为高维特征向量。

        Args:
            x: torch.Tensor, shape=(N, 1), 输入坐标，值域 [-1, 1]

        Returns:
            torch.Tensor, shape=(N, 2m+1)
                m=0 时: shape=(N, 1), 就是原始 x
                m>0 时: [x, sin(ω₁x), cos(ω₁x), ..., sin(ωₘx), cos(ωₘx)]
        """
        if self.pe_freqs == 0:
            return x

        # x: (N, 1), self.freqs: (m,) → freq_x: (N, m)
        freq_x = x * self.freqs  # broadcasting: (N,1) × (m,) → (N,m)
        # cat: [x(N,1), sin(N,m), cos(N,m)] → (N, 2m+1)
        return torch.cat([x, torch.sin(freq_x), torch.cos(freq_x)], dim=-1)

    def forward(self, x):
        """前向传播: x → PE编码 → MLP。

        Args:
            x: torch.Tensor, shape=(N, 1)

        Returns:
            torch.Tensor, shape=(N, 1)
        """
        return self.net(self.encode(x))


class SirenMLP(nn.Module):
    """SIREN 风格单隐层 MLP: Linear(1,H) → sin(ω₀·) → Linear(H,1)。

    使用 sin 激活函数（整函数，复平面无有限奇点），配合 SIREN 标准初始化。
    在 ρ 框架中作为**经验参照**——sin 无有限奇点意味着 ρ 理论不直接适用，
    但我们预期 H 矩阵的频率分级会大幅减弱。

    初始化方案 (Sitzmann et al., 2020):
        第一层: w ~ U(-1, 1), b ~ U(-π, π)
        输出层: w ~ U(-√(6/H)/ω₀, √(6/H)/ω₀)

    Args:
        hidden_size: int, 隐藏层神经元数量
        omega_0: float, sin 前的频率缩放因子。标准 SIREN 使用 ω₀=30。

    Attributes:
        omega_0: float, 频率缩放
        linear1: nn.Linear(1, H), 第一层
        linear2: nn.Linear(H, 1), 输出层
    """

    def __init__(self, hidden_size=128, omega_0=30.0):
        super().__init__()
        self.omega_0 = omega_0
        self.linear1 = nn.Linear(1, hidden_size)
        self.linear2 = nn.Linear(hidden_size, 1)
        self._siren_init()

    def _siren_init(self):
        """SIREN 标准初始化 (Sitzmann et al., 2020)。"""
        with torch.no_grad():
            nn.init.uniform_(self.linear1.weight, -1.0, 1.0)
            nn.init.uniform_(self.linear1.bias, -np.pi, np.pi)
            H = self.linear2.in_features
            bound = np.sqrt(6.0 / H) / self.omega_0
            nn.init.uniform_(self.linear2.weight, -bound, bound)
            nn.init.zeros_(self.linear2.bias)

    def forward(self, x):
        """前向传播: x → Linear → sin(ω₀·) → Linear。

        Args:
            x: torch.Tensor, shape=(N, 1)

        Returns:
            torch.Tensor, shape=(N, 1)
        """
        h = torch.sin(self.omega_0 * self.linear1(x))  # (N, H)
        return self.linear2(h)  # (N, 1)


class FlexibleMLP(nn.Module):
    """MLP with configurable depth and activation.

    Args:
        hidden_size: width of hidden layers
        num_hidden: number of hidden layers (1, 2, 3, ...)
        activation: 'tanh', 'sigmoid', 'softplus', 'relu'
        softplus_beta: beta parameter for softplus activation
    """

    def __init__(self, hidden_size=128, num_hidden=2, activation="tanh", softplus_beta=1.0):
        super().__init__()
        layers = [nn.Linear(1, hidden_size), self._get_activation(activation, softplus_beta)]
        for _ in range(num_hidden - 1):
            layers.extend([
                nn.Linear(hidden_size, hidden_size),
                self._get_activation(activation, softplus_beta),
            ])
        layers.append(nn.Linear(hidden_size, 1))
        self.net = nn.Sequential(*layers)

    @staticmethod
    def _get_activation(name, softplus_beta=1.0):
        if name == "tanh":
            return nn.Tanh()
        elif name == "sigmoid":
            return nn.Sigmoid()
        elif name == "softplus":
            return nn.Softplus(beta=softplus_beta)
        elif name == "relu":
            return nn.ReLU()
        else:
            raise ValueError(f"Unknown activation: {name}")

    def forward(self, x):
        return self.net(x)
