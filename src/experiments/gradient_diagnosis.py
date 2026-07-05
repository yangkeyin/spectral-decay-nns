"""
梯度诊断：定量比较 soft_min(v3) vs LogSumExp 的 penalty 梯度差异。

分析三个因子：
  ∂L_pen/∂w = 2λ · A · B · C
  A = log(ρ) - log(ρ*)         （log-偏差信号）
  B = 1/ρ                       （ρ 逆缩放）
  C = ∂ρ/∂w                     （链式法则灵敏度）
"""
import sys, os, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec

from src.utils.models import FlexibleMLP

DTYPE = torch.float64
DEVICE = torch.device('cpu')
B_TANH = np.pi / 2
RHO_IDEAL = 0.5 + np.sqrt(0.25 + 1)

HIDDEN = 256
NUM_HIDDEN = 5
N_TRAIN = 60
NOISE_STD = 0.2
LAM_RHO = 5000
LSE_BETA = 10.0
TAU = 0.2


def target_function(x):
    return (1.0 / (1.0 + 4.0 * x**2)
            + 0.3 * np.sin(8.0 * np.pi * x) / (1.0 + x**2)
            + 0.1 * np.cos(20.0 * np.pi * x) / (1.0 + 4.0 * x**2))


def compute_all_layer_theta(model):
    thetas = []
    for i, layer in enumerate(model.net):
        if isinstance(layer, nn.Linear) and i + 1 < len(model.net) and isinstance(model.net[i + 1], nn.Tanh):
            w = layer.weight
            if w.shape[1] == 1:
                w_abs = w.abs().squeeze(1)
            else:
                w_abs = w.norm(dim=1)
            r = B_TANH / w_abs.clamp(min=1e-10)
            theta = r + (1.0 + r**2).sqrt()
            thetas.append(theta)
    return torch.cat(thetas)


def logsumexp_smooth_min(theta_all, beta=10.0):
    return -1.0 / beta * torch.logsumexp(-beta * theta_all, dim=0)


def soft_min_theta(theta_all, tau=0.2):
    log_theta = torch.log(theta_all)
    weights = torch.softmax(-log_theta / tau, dim=0)
    return (weights * theta_all).sum()


def analyze_gradient_factors(model, rho_target_v3, rho_target_lse, lam_rho):
    """分解 penalty 梯度的三个因子。"""
    theta_all = compute_all_layer_theta(model)
    theta_np = theta_all.detach().numpy()

    rho_v3 = soft_min_theta(theta_all, TAU)
    rho_lse = logsumexp_smooth_min(theta_all, LSE_BETA)
    rho_true = theta_all.min()

    A_v3 = (torch.log(rho_v3) - math.log(rho_target_v3)).item()
    A_lse = (torch.log(rho_lse) - math.log(rho_target_lse)).item()

    B_v3 = 1.0 / rho_v3.item()
    B_lse = 1.0 / rho_lse.item()

    pen_v3 = lam_rho * A_v3**2
    pen_lse = lam_rho * A_lse**2

    # softmax weights for LSE: p_i = exp(-β θ_i) / Σ exp(-β θ_j)
    lse_weights = torch.softmax(-LSE_BETA * theta_all, dim=0).detach().numpy()

    # softmin weights for v3: s_i ∝ θ_i^{-1/τ}
    log_theta = torch.log(theta_all)
    v3_weights = torch.softmax(-log_theta / TAU, dim=0).detach().numpy()

    # effective grad per neuron (∂ρ/∂θ_i component):
    # LSE: ∂ρ_LSE/∂θ_i = p_i
    # v3:  more complex, but weight distribution shows gradient spread

    return {
        'theta_min': rho_true.item(),
        'theta_mean': theta_np.mean(),
        'theta_std': theta_np.std(),
        'theta_percentiles': np.percentile(theta_np, [1, 5, 10, 25, 50, 75, 90]),
        'n_theta': len(theta_np),
        'rho_v3': rho_v3.item(),
        'rho_lse': rho_lse.item(),
        'rho_true': rho_true.item(),
        'overestimate_ratio': rho_v3.item() / rho_true.item(),
        'A_v3': A_v3, 'A_lse': A_lse,
        'B_v3': B_v3, 'B_lse': B_lse,
        'AB_v3': abs(A_v3) * B_v3,
        'AB_lse': abs(A_lse) * B_lse,
        'pen_v3': pen_v3, 'pen_lse': pen_lse,
        'lse_max_weight': lse_weights.max(),
        'lse_top5': np.sort(lse_weights)[-5:][::-1],
        'lse_effective_n': 1.0 / (lse_weights**2).sum(),
        'v3_max_weight': v3_weights.max(),
        'v3_top5': np.sort(v3_weights)[-5:][::-1],
        'v3_effective_n': 1.0 / (v3_weights**2).sum(),
    }


def compute_full_gradient_norm(model, x_tensor, y_tensor, rho_target, lam_rho, method, wd=3e-3):
    """计算完整 penalty 梯度 L2 范数。"""
    model.zero_grad()
    pred = model(x_tensor)
    loss_mse = nn.MSELoss()(pred, y_tensor)
    loss = loss_mse.clone()

    l2 = sum(p.pow(2).sum() for p in model.parameters())
    loss = loss + wd * l2

    if method == 'v3':
        theta_all = compute_all_layer_theta(model)
        rho = soft_min_theta(theta_all, TAU)
        log_diff = torch.log(rho) - math.log(rho_target)
        pen = lam_rho * log_diff**2
        loss = loss + pen
    elif method == 'lse':
        theta_all = compute_all_layer_theta(model)
        rho = logsumexp_smooth_min(theta_all, LSE_BETA)
        log_diff = torch.log(rho) - math.log(rho_target)
        pen = lam_rho * log_diff**2
        loss = loss + pen

    loss.backward()

    total_grad = 0.0
    pen_grad = 0.0
    for p in model.parameters():
        if p.grad is not None:
            total_grad += p.grad.data.norm()**2

    model.zero_grad()
    pen_only = torch.tensor(0.0, dtype=DTYPE)
    if method == 'v3':
        theta_all = compute_all_layer_theta(model)
        rho = soft_min_theta(theta_all, TAU)
        log_diff = torch.log(rho) - math.log(rho_target)
        pen_only = lam_rho * log_diff**2
    elif method == 'lse':
        theta_all = compute_all_layer_theta(model)
        rho = logsumexp_smooth_min(theta_all, LSE_BETA)
        log_diff = torch.log(rho) - math.log(rho_target)
        pen_only = lam_rho * log_diff**2
    pen_only.backward()

    for p in model.parameters():
        if p.grad is not None:
            pen_grad += p.grad.data.norm()**2

    return math.sqrt(total_grad.item()), math.sqrt(pen_grad.item())


def run_training_diagnosis(seed=42, epochs=2000, log_every=50):
    np.random.seed(seed)
    torch.manual_seed(seed)

    x_train = np.linspace(-1, 1, N_TRAIN)
    y_train = target_function(x_train) + np.random.randn(N_TRAIN) * NOISE_STD
    xt = torch.tensor(x_train.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    yt = torch.tensor(y_train.reshape(-1, 1), dtype=DTYPE, device=DEVICE)

    configs = {
        'v3 (ρ*=1.618)': ('v3', RHO_IDEAL),
        'LSE (ρ*=1.618)': ('lse', RHO_IDEAL),
        'LSE (ρ*=0.8)': ('lse', 0.8),
    }

    all_histories = {}

    for label, (method, rho_target) in configs.items():
        np.random.seed(seed)
        torch.manual_seed(seed)
        model = FlexibleMLP(HIDDEN, num_hidden=NUM_HIDDEN, activation='tanh').to(DTYPE).to(DEVICE)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

        history = []
        for ep in range(epochs):
            factors = analyze_gradient_factors(model, RHO_IDEAL, rho_target, LAM_RHO)
            total_gn, pen_gn = compute_full_gradient_norm(model, xt, yt, rho_target, LAM_RHO, method)

            if ep % log_every == 0:
                history.append({
                    'epoch': ep,
                    'rho_est': factors['rho_v3'] if method == 'v3' else factors['rho_lse'],
                    'rho_true': factors['rho_true'],
                    'A': factors['A_v3'] if method == 'v3' else factors['A_lse'],
                    'B': factors['B_v3'] if method == 'v3' else factors['B_lse'],
                    'AB': factors['AB_v3'] if method == 'v3' else factors['AB_lse'],
                    'penalty': factors['pen_v3'] if method == 'v3' else factors['pen_lse'],
                    'pen_grad_norm': pen_gn,
                    'total_grad_norm': total_gn,
                    'overestimate': factors['overestimate_ratio'],
                    'effective_n': factors['v3_effective_n'] if method == 'v3' else factors['lse_effective_n'],
                })

            model.zero_grad()
            pred = model(xt)
            loss = nn.MSELoss()(pred, yt)
            l2 = sum(p.pow(2).sum() for p in model.parameters())
            loss = loss + 3e-3 * l2
            if method == 'v3':
                theta_all = compute_all_layer_theta(model)
                rho = soft_min_theta(theta_all, TAU)
                log_diff = torch.log(rho) - math.log(rho_target)
                loss = loss + LAM_RHO * log_diff**2
            elif method == 'lse':
                theta_all = compute_all_layer_theta(model)
                rho = logsumexp_smooth_min(theta_all, LSE_BETA)
                log_diff = torch.log(rho) - math.log(rho_target)
                loss = loss + LAM_RHO * log_diff**2

            loss.backward()
            optimizer.step()

        all_histories[label] = history
        print(f"  {label}: final rho_est={history[-1]['rho_est']:.4f}, "
              f"rho_true={history[-1]['rho_true']:.4f}")

    return all_histories


def plot_diagnosis(histories, out_dir):
    fig, axes = plt.subplots(3, 3, figsize=(18, 14))
    fig.suptitle('Gradient Diagnosis: soft_min(v3) vs LogSumExp\n'
                 'Why does lowering ρ_target not help LSE?',
                 fontsize=14, fontweight='bold')

    colors = {
        'v3 (ρ*=1.618)': '#d62728',
        'LSE (ρ*=1.618)': '#1f77b4',
        'LSE (ρ*=0.8)': '#ff7f0e',
    }

    def get_arr(label, key):
        return np.array([h[key] for h in histories[label]])

    for label in histories:
        eps = get_arr(label, 'epoch')
        c = colors[label]

        # (0,0) ρ estimate vs true
        axes[0, 0].plot(eps, get_arr(label, 'rho_est'), '-', color=c, linewidth=2, label=f'{label} (est)')
        axes[0, 0].plot(eps, get_arr(label, 'rho_true'), '--', color=c, linewidth=1, alpha=0.5)

        # (0,1) Factor A: log-deviation
        axes[0, 1].plot(eps, get_arr(label, 'A'), '-', color=c, linewidth=2, label=label)

        # (0,2) Factor B: 1/ρ
        axes[0, 2].plot(eps, get_arr(label, 'B'), '-', color=c, linewidth=2, label=label)

        # (1,0) |A| × B: effective signal before chain rule
        axes[1, 0].plot(eps, get_arr(label, 'AB'), '-', color=c, linewidth=2, label=label)

        # (1,1) penalty value
        axes[1, 1].semilogy(eps, np.maximum(get_arr(label, 'penalty'), 1e-12),
                            '-', color=c, linewidth=2, label=label)

        # (1,2) penalty gradient norm
        axes[1, 2].semilogy(eps, np.maximum(get_arr(label, 'pen_grad_norm'), 1e-12),
                            '-', color=c, linewidth=2, label=label)

        # (2,0) overestimate ratio (ρ_est / ρ_true)
        axes[2, 0].plot(eps, get_arr(label, 'overestimate'), '-', color=c, linewidth=2, label=label)

        # (2,1) effective number of neurons receiving gradient
        axes[2, 1].plot(eps, get_arr(label, 'effective_n'), '-', color=c, linewidth=2, label=label)

        # (2,2) total gradient norm
        axes[2, 2].semilogy(eps, np.maximum(get_arr(label, 'total_grad_norm'), 1e-12),
                            '-', color=c, linewidth=2, label=label)

    axes[0, 0].axhline(y=RHO_IDEAL, color='gray', linestyle=':', linewidth=1, label='ρ_ideal')
    axes[0, 0].axhline(y=0.8, color='orange', linestyle=':', linewidth=1, alpha=0.5, label='ρ*=0.8')
    axes[0, 0].set_title('ρ Estimates (solid=est, dash=true)')
    axes[0, 0].set_ylabel('ρ'); axes[0, 0].legend(fontsize=7)

    axes[0, 1].axhline(y=0, color='gray', linestyle='-', linewidth=0.5)
    axes[0, 1].set_title('Factor A: log(ρ) - log(ρ*)')
    axes[0, 1].set_ylabel('A'); axes[0, 1].legend(fontsize=7)

    axes[0, 2].set_title('Factor B: 1/ρ')
    axes[0, 2].set_ylabel('B'); axes[0, 2].legend(fontsize=7)

    axes[1, 0].set_title('|A| × B: Effective gradient signal')
    axes[1, 0].set_ylabel('|A|·B'); axes[1, 0].legend(fontsize=7)

    axes[1, 1].set_title('Penalty value: λ·A²')
    axes[1, 1].set_ylabel('Penalty'); axes[1, 1].legend(fontsize=7)

    axes[1, 2].set_title('Penalty gradient ‖∂L_pen/∂w‖₂')
    axes[1, 2].set_ylabel('‖∇L_pen‖'); axes[1, 2].legend(fontsize=7)

    axes[2, 0].axhline(y=1.0, color='gray', linestyle=':', linewidth=1)
    axes[2, 0].set_title('Overestimate ratio: ρ_est / ρ_true')
    axes[2, 0].set_ylabel('ratio'); axes[2, 0].legend(fontsize=7)

    axes[2, 1].set_title('Effective # neurons receiving gradient')
    axes[2, 1].set_ylabel('n_eff'); axes[2, 1].legend(fontsize=7)

    axes[2, 2].set_title('Total gradient ‖∂L/∂w‖₂')
    axes[2, 2].set_ylabel('‖∇L‖'); axes[2, 2].legend(fontsize=7)

    for ax in axes.flat:
        ax.set_xlabel('Epoch')
        ax.grid(True, alpha=0.3)

    path = os.path.join(out_dir, 'gradient_diagnosis.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f'Saved: {path}')


def print_init_analysis(seed=42):
    """初始化时刻的详细因子分解。"""
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = FlexibleMLP(HIDDEN, num_hidden=NUM_HIDDEN, activation='tanh').to(DTYPE).to(DEVICE)

    f = analyze_gradient_factors(model, RHO_IDEAL, 0.8, LAM_RHO)

    print("=" * 70)
    print("  初始化时刻 梯度因子分解 (seed=42)")
    print("=" * 70)

    print(f"\n  θ 分布: n={f['n_theta']}, "
          f"min={f['theta_min']:.4f}, mean={f['theta_mean']:.2f}, std={f['theta_std']:.2f}")
    print(f"  percentiles [1,5,10,25,50,75,90]: {[f'{x:.3f}' for x in f['theta_percentiles']]}")

    print(f"\n  ρ 估计值:")
    print(f"    ρ_true (hard min)  = {f['rho_true']:.6f}")
    print(f"    ρ_LSE  (β=10)     = {f['rho_lse']:.6f}")
    print(f"    ρ_v3   (τ=0.2)    = {f['rho_v3']:.6f}")
    print(f"    高估比 ρ_v3/ρ_true = {f['overestimate_ratio']:.4f}x")

    print(f"\n  Factor A (log-偏差, ρ*=1.618):")
    print(f"    v3:  log({f['rho_v3']:.4f}) - log(1.618) = {f['A_v3']:.6f}")
    print(f"    LSE: log({f['rho_lse']:.4f}) - log(1.618) = {f['A_lse']:.6f}")
    print(f"    |A_v3| / |A_lse| = {abs(f['A_v3']) / max(abs(f['A_lse']), 1e-15):.2f}x")

    A_lse_08 = math.log(f['rho_lse']) - math.log(0.8)
    print(f"\n  Factor A (ρ*=0.8 for LSE):")
    print(f"    LSE: log({f['rho_lse']:.4f}) - log(0.8) = {A_lse_08:.6f}")
    print(f"    |A_v3| / |A_lse(0.8)| = {abs(f['A_v3']) / max(abs(A_lse_08), 1e-15):.2f}x")

    print(f"\n  Factor B (1/ρ):")
    print(f"    v3:  1/{f['rho_v3']:.4f} = {f['B_v3']:.6f}")
    print(f"    LSE: 1/{f['rho_lse']:.4f} = {f['B_lse']:.6f}")

    AB_v3 = abs(f['A_v3']) * f['B_v3']
    AB_lse_ideal = abs(f['A_lse']) * f['B_lse']
    AB_lse_08 = abs(A_lse_08) * f['B_lse']
    print(f"\n  Factor A×B (不含链式法则):")
    print(f"    v3  (ρ*=1.618):  {AB_v3:.6f}")
    print(f"    LSE (ρ*=1.618):  {AB_lse_ideal:.6f}")
    print(f"    LSE (ρ*=0.8):    {AB_lse_08:.6f}")
    print(f"    v3/LSE(0.8) = {AB_v3 / max(AB_lse_08, 1e-15):.2f}x")

    print(f"\n  Factor C: 梯度扩散度 (effective # neurons):")
    print(f"    v3  (τ=0.2): n_eff = {f['v3_effective_n']:.1f} / {f['n_theta']} neurons")
    print(f"    LSE (β=10):  n_eff = {f['lse_effective_n']:.1f} / {f['n_theta']} neurons")
    print(f"    v3 top-5 weights: {[f'{w:.4f}' for w in f['v3_top5']]}")
    print(f"    LSE top-5 weights: {[f'{w:.4f}' for w in f['lse_top5']]}")

    pen_v3 = LAM_RHO * f['A_v3']**2
    pen_lse_ideal = LAM_RHO * f['A_lse']**2
    pen_lse_08 = LAM_RHO * A_lse_08**2
    print(f"\n  Penalty 值 (λ=5000):")
    print(f"    v3  (ρ*=1.618):  {pen_v3:.4f}")
    print(f"    LSE (ρ*=1.618):  {pen_lse_ideal:.4f}")
    print(f"    LSE (ρ*=0.8):    {pen_lse_08:.4f}")
    print(f"    v3/LSE(1.618) = {pen_v3 / max(pen_lse_ideal, 1e-15):.1f}x")
    print(f"    v3/LSE(0.8)   = {pen_v3 / max(pen_lse_08, 1e-15):.1f}x")
    print("=" * 70)


if __name__ == '__main__':
    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'exp_h_v4_lse_target', 'figures')
    os.makedirs(out_dir, exist_ok=True)

    print_init_analysis(seed=42)

    print("\nRunning 2000-epoch training diagnosis...")
    histories = run_training_diagnosis(seed=42, epochs=2000, log_every=50)
    plot_diagnosis(histories, out_dir)
    print("Done.")
