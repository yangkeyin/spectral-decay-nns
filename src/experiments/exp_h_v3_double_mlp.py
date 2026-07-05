"""
Exp H+ v3：DoubleMLP 上的 ρ-targeted 正则化实验。

改进点 vs v2：
  - DoubleMLP（两隐层）替代 SingleMLP → 表达能力更强 → 更容易过拟合噪声
  - ρ 计算：对所有含 tanh 的层取 min Θ（理论上界估计）
  - Adam 和 SGD 参数都经过调优，确保两者都能充分学习

目标函数：f(x) = 1/(1+4x²) + 0.3·sin(8πx)/(1+x²) + 0.1·cos(20πx)/(1+4x²)
  整体 ρ_ideal = 1.618（奇点 ±0.5i）

核心叙事：
  NoReg 过拟合噪声（train MSE << σ²）
  WD 压死高频信号（test MSE 恶化）
  ρ-targeted 保留信号、抑制噪声过拟合
"""
import sys, os, argparse, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.fftpack import dct

from src.utils.models import DoubleMLP

# ==================== 常量 ====================
DTYPE = torch.float64
DEVICE = torch.device('cpu')
B_TANH = np.pi / 2
RHO_IDEAL = 0.5 + np.sqrt(0.25 + 1)  # 1.618

SEEDS = [42, 123, 456, 789, 1024]
N_TRAIN = 20
N_TEST = 500
NOISE_STD = 0.20
HIDDEN = 256
INIT_STD = 2.0
EPOCHS = 30000
LOG_EVERY = 300
SAMPLING = 'chebyshev'  # 'chebyshev' or 'uniform'


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


# ==================== 目标函数 ====================

def target_function(x):
    """多尺度目标函数。

    Args:
        x: np.ndarray, shape=(N,)
    Returns:
        np.ndarray, shape=(N,)
    """
    return (1.0 / (1.0 + 4.0 * x**2)
            + 0.3 * np.sin(8.0 * np.pi * x) / (1.0 + x**2)
            + 0.1 * np.cos(20.0 * np.pi * x) / (1.0 + 4.0 * x**2))


# ==================== 多层 Θ 计算 ====================

def compute_all_layer_theta(model):
    """计算 DoubleMLP 所有含 tanh 层的 Θ，返回全局拼接。

    DoubleMLP 结构: net[0]=Linear(1,H), net[1]=Tanh, net[2]=Linear(H,H), net[3]=Tanh, net[4]=Linear(H,1)
    第一层 net[0]: 每个神经元权重是标量 w_l → Θ_l = B/|w_l| + √(1+(B/|w_l|)²)
    第二层 net[2]: 每个神经元权重是向量 w_j ∈ R^H → 有效 |w| = ||w_j||₂

    Args:
        model: DoubleMLP
    Returns:
        theta_all: torch.Tensor, shape=(2H,), 所有神经元的 Θ 值（可微分）
    """
    thetas = []

    # 第一层: Linear(1, H), weight shape = (H, 1)
    w1_abs = model.net[0].weight.abs().squeeze(1)  # (H,)
    r1 = B_TANH / w1_abs.clamp(min=1e-10)
    theta1 = r1 + (1.0 + r1**2).sqrt()
    thetas.append(theta1)

    # 第二层: Linear(H, H), weight shape = (H, H)
    w2 = model.net[2].weight  # (H, H)
    w2_norm = w2.norm(dim=1)  # (H,), L2 norm per neuron
    r2 = B_TANH / w2_norm.clamp(min=1e-10)
    theta2 = r2 + (1.0 + r2**2).sqrt()
    thetas.append(theta2)

    return torch.cat(thetas)


def compute_theta_min_numpy(model):
    """返回全局 min Θ（numpy, 不可微）。"""
    with torch.no_grad():
        return compute_all_layer_theta(model).min().item()


def soft_min_theta(theta_all, tau=0.2):
    """Log 域 softmin。

    Args:
        theta_all: torch.Tensor, shape=(2H,)
        tau: float
    Returns:
        scalar tensor
    """
    log_theta = torch.log(theta_all)
    weights = torch.softmax(-log_theta / tau, dim=0)
    return (weights * theta_all).sum()


def compute_rho_penalty(model, rho_target, lam_rho, tau=0.2):
    """ρ-targeted penalty，基于所有层的 min Θ。

    Args:
        model: DoubleMLP
        rho_target: float
        lam_rho: float
        tau: float
    Returns:
        penalty (scalar tensor), rho_current (float)
    """
    theta_all = compute_all_layer_theta(model)
    rho_current = soft_min_theta(theta_all, tau)
    log_diff = torch.log(rho_current) - np.log(rho_target)
    penalty = lam_rho * log_diff**2
    return penalty, rho_current.item()


# ==================== 训练 ====================

def train_one_run(config, seed):
    """训练一次。

    Args:
        config: dict
        seed: int
    Returns:
        result dict
    """
    set_seed(seed)

    if SAMPLING == 'chebyshev':
        j = np.arange(N_TRAIN)
        x_train = np.cos(np.pi * j / (N_TRAIN - 1))
    else:
        x_train = np.linspace(-1, 1, N_TRAIN)
    y_clean = target_function(x_train)
    y_train = y_clean + np.random.randn(N_TRAIN) * NOISE_STD

    x_test = np.linspace(-1, 1, N_TEST)
    y_test = target_function(x_test)

    model = DoubleMLP(HIDDEN).to(DTYPE).to(DEVICE)
    with torch.no_grad():
        nn.init.normal_(model.net[0].weight, mean=0.0, std=config['init_std'])
        nn.init.normal_(model.net[2].weight, mean=0.0, std=config['init_std'] / (HIDDEN**0.5))

    theta_init = compute_theta_min_numpy(model)

    xt = torch.tensor(x_train.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    yt = torch.tensor(y_train.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    xte = torch.tensor(x_test.reshape(-1, 1), dtype=DTYPE, device=DEVICE)
    yte = torch.tensor(y_test.reshape(-1, 1), dtype=DTYPE, device=DEVICE)

    lr = config.get('lr', 0.01 if config['opt_type'] == 'sgd' else 1e-3)
    if config['opt_type'] == 'sgd':
        optimizer = torch.optim.SGD(model.parameters(), lr=lr)
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)

    crit = nn.MSELoss()
    history = []

    for ep in range(EPOCHS):
        model.train()
        optimizer.zero_grad()

        pred = model(xt)
        loss_mse = crit(pred, yt)
        loss = loss_mse.clone()

        if config['wd_lambda'] > 0:
            l2 = sum(p.pow(2).sum() for p in model.parameters())
            loss = loss + config['wd_lambda'] * l2

        if config['rho_lambda'] > 0:
            rho_pen, _ = compute_rho_penalty(model, config['rho_target'], config['rho_lambda'])
            loss = loss + rho_pen

        loss.backward()

        if torch.isnan(loss):
            break

        optimizer.step()

        if ep % LOG_EVERY == 0 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                tr_mse = crit(model(xt), yt).item()
                te_mse = crit(model(xte), yte).item()
                theta_now = compute_theta_min_numpy(model)
            history.append({'epoch': ep, 'train_mse': tr_mse, 'test_mse': te_mse, 'theta_min': theta_now})

    model.eval()
    with torch.no_grad():
        final_train = crit(model(xt), yt).item()
        final_test = crit(model(xte), yte).item()
        pred_test = model(xte).cpu().numpy().flatten()
        pred_train = model(xt).cpu().numpy().flatten()
        theta_final = compute_theta_min_numpy(model)

    return {
        'config_name': config['name'], 'seed': seed,
        'train_loss': final_train, 'test_loss': final_test,
        'gen_gap': final_test / max(final_train, 1e-15),
        'theta_init': theta_init, 'theta_final': theta_final,
        'pred_test': pred_test, 'pred_train': pred_train,
        'history': history,
        'x_train': x_train, 'y_train': y_train,
        'x_test': x_test, 'y_test': y_test,
    }


# ==================== 配置 ====================

def get_configs(opt_type):
    base = {'opt_type': opt_type, 'init_std': INIT_STD}
    if opt_type == 'sgd':
        base['lr'] = 0.01
    else:
        base['lr'] = 1e-3
    return [
        {**base, 'name': 'NoReg', 'wd_lambda': 0, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 1e-4', 'wd_lambda': 1e-4, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 1e-3', 'wd_lambda': 1e-3, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 3e-3', 'wd_lambda': 3e-3, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 1e-2', 'wd_lambda': 1e-2, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'ρ-tgt λ=5k', 'wd_lambda': 0, 'rho_lambda': 5000, 'rho_target': RHO_IDEAL},
        {**base, 'name': 'ρ+WD', 'wd_lambda': 3e-3, 'rho_lambda': 5000, 'rho_target': RHO_IDEAL},
    ]


# ==================== 频谱 ====================

def chebyshev_coeffs_from_uniform(vals, K=60):
    """从均匀采样函数值估算切比雪夫系数。"""
    x_u = np.linspace(-1, 1, len(vals))
    x_c = np.cos(np.pi * np.arange(K) / (K - 1))
    f_c = np.interp(x_c, x_u, vals)
    c = dct(f_c, type=1) / (K - 1)
    c[0] /= 2; c[-1] /= 2
    return np.abs(c)


# ==================== 画图 ====================

COLORS = {
    'NoReg': '#888888', 'WD 1e-4': '#1f77b4', 'WD 1e-3': '#2ca02c',
    'WD 3e-3': '#17becf', 'WD 1e-2': '#ff7f0e',
    'ρ-tgt λ=5k': '#d62728', 'ρ+WD': '#9467bd',
}


def plot_all(all_results, opt_type, out_dir):
    """画 5 子图：拟合曲线 / test loss 柱状 / loss 曲线 / ρ 演化 / 频谱系数。"""
    fig = plt.figure(figsize=(24, 10))
    gs = GridSpec(2, 3, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle(f'Exp H+ v3 (DoubleMLP): Multi-scale Function — {opt_type.upper()}',
                 fontsize=16, fontweight='bold')

    x_test = np.linspace(-1, 1, N_TEST)
    y_test = target_function(x_test)
    names = list(all_results.keys())

    # --- 1: 拟合曲线 ---
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x_test, y_test, 'k-', linewidth=2.5, label='True f(x)', zorder=10)
    r0 = list(all_results.values())[0][0]
    ax.scatter(r0['x_train'], r0['y_train'], c='red', s=30, zorder=15,
               label='Train (noisy)', edgecolors='k', linewidths=0.3)
    for nm in ['NoReg', 'WD 3e-3', 'ρ+WD']:
        if nm in all_results:
            pm = np.mean([r['pred_test'] for r in all_results[nm]], axis=0)
            ax.plot(x_test, pm, '--', color=COLORS.get(nm), linewidth=1.5, label=nm, alpha=0.85)
    ax.set_xlabel('x'); ax.set_ylabel('f(x)')
    ax.set_title('Function Fit'); ax.legend(fontsize=8)

    # --- 2: test loss 柱状图 ---
    ax = fig.add_subplot(gs[0, 1])
    means = [np.mean([r['test_loss'] for r in all_results[n]]) for n in names]
    stds = [np.std([r['test_loss'] for r in all_results[n]]) for n in names]
    cols = [COLORS.get(n, 'gray') for n in names]
    ax.bar(range(len(names)), means, yerr=stds, capsize=4, color=cols, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=30, ha='right', fontsize=8)
    ax.set_ylabel('Test MSE'); ax.set_title('Test Loss (mean ± std)')
    if all(m > 0 for m in means):
        ax.set_yscale('log')
    for i, m in enumerate(means):
        ax.text(i, m * 1.15, f'{m:.2e}', ha='center', va='bottom', fontsize=7)

    # --- 3: loss 曲线 ---
    ax = fig.add_subplot(gs[1, 0])
    for nm in names:
        hists = [r['history'] for r in all_results[nm]]
        eps = [h['epoch'] for h in hists[0]]
        te_c = np.array([[h['test_mse'] for h in hi] for hi in hists])
        ax.semilogy(eps, te_c.mean(axis=0), '-', color=COLORS.get(nm), linewidth=1.3, label=nm)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Test MSE')
    ax.set_title('Test Loss Curves'); ax.legend(fontsize=7)

    # --- 4: ρ 演化 ---
    ax = fig.add_subplot(gs[1, 1])
    for nm in names:
        hists = [r['history'] for r in all_results[nm]]
        eps = [h['epoch'] for h in hists[0]]
        rho_c = np.array([[h['theta_min'] for h in hi] for hi in hists])
        ax.plot(eps, rho_c.mean(axis=0), '-', color=COLORS.get(nm), linewidth=1.3, label=nm)
    ax.axhline(y=RHO_IDEAL, color='red', linestyle=':', linewidth=1.5, label=f'ρ_ideal={RHO_IDEAL:.3f}')
    ax.set_xlabel('Epoch'); ax.set_ylabel('ρ_weight (min Θ)')
    ax.set_title('ρ Evolution'); ax.legend(fontsize=7)

    # --- 5: 频谱系数 ---
    ax = fig.add_subplot(gs[0, 2])
    K = 60
    c_true = chebyshev_coeffs_from_uniform(y_test, K)
    ax.semilogy(np.arange(K), c_true, 'k-o', markersize=2, linewidth=2, label='True f(x)', zorder=10)
    for nm in ['NoReg', 'WD 1e-3', 'WD 1e-2', 'ρ+WD']:
        if nm not in all_results:
            continue
        ac = np.mean([chebyshev_coeffs_from_uniform(r['pred_test'], K) for r in all_results[nm]], axis=0)
        ax.semilogy(np.arange(K), np.maximum(ac, 1e-18), '--', color=COLORS.get(nm), linewidth=1.3, label=nm)
    ax.set_xlabel('Frequency index k'); ax.set_ylabel('|c_k|')
    ax.set_title('Spectral Coefficients'); ax.legend(fontsize=8)
    ax.set_xlim(0, K-1); ax.grid(True, alpha=0.3)

    # --- 6: 数据表 ---
    ax = fig.add_subplot(gs[1, 2])
    ax.axis('off')
    col_labels = ['Method', 'Train', 'Test', 'Gap', 'θ_fin']
    rows = []
    for nm, runs in all_results.items():
        tr = np.mean([r['train_loss'] for r in runs])
        te = np.mean([r['test_loss'] for r in runs])
        gg = np.mean([r['gen_gap'] for r in runs])
        tf = np.mean([r['theta_final'] for r in runs])
        rows.append([nm, f'{tr:.2e}', f'{te:.2e}', f'{gg:.1f}x', f'{tf:.3f}'])
    tbl = ax.table(cellText=rows, colLabels=col_labels, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(9); tbl.scale(1.0, 1.6)
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor('#d4e6f1')
        tbl[0, j].set_text_props(fontweight='bold')
    ax.set_title('Summary', pad=15)

    path = os.path.join(out_dir, f'exp_h_v3_{opt_type}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--opt', default='both', choices=['sgd', 'adam', 'both'])
    args = parser.parse_args()

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'exp_h_v3')
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'data'), exist_ok=True)

    global EPOCHS, SEEDS
    if args.smoke:
        EPOCHS = 8000
        SEEDS = [42]
        print("=== SMOKE TEST ===")

    opt_types = ['adam', 'sgd'] if args.opt == 'both' else [args.opt]

    for opt_type in opt_types:
        print(f"\n{'='*70}")
        print(f"  Exp H+ v3 — DoubleMLP — {opt_type.upper()}")
        print(f"  f(x) = 1/(1+4x²) + 0.3·sin(8πx)/(1+x²) + 0.1·cos(20πx)/(1+4x²)")
        print(f"  ρ_ideal={RHO_IDEAL:.4f}, N={N_TRAIN}, σ={NOISE_STD}, H={HIDDEN}")
        print(f"  Epochs={EPOCHS}, Seeds={len(SEEDS)}")
        print(f"{'='*70}")

        configs = get_configs(opt_type)
        all_results = {}

        for cfg in configs:
            all_results[cfg['name']] = []
            for seed in SEEDS:
                print(f"  {cfg['name']:>15s} | seed={seed} ...", end='', flush=True)
                t0 = time.time()
                result = train_one_run(cfg, seed)
                dt = time.time() - t0
                print(f" tr={result['train_loss']:.3e} te={result['test_loss']:.3e} "
                      f"gap={result['gen_gap']:.1f}x θ={result['theta_final']:.3f} [{dt:.1f}s]")
                all_results[cfg['name']].append(result)

        plot_all(all_results, opt_type, os.path.join(out_dir, 'figures'))

        print(f"\n--- {opt_type.upper()} Summary ---")
        print(f"{'Method':<15s} {'Train':>10s} {'Test':>10s} {'Gap':>8s} {'θ_fin':>8s}")
        print("-" * 55)
        for nm, runs in all_results.items():
            tr = np.mean([r['train_loss'] for r in runs])
            te = np.mean([r['test_loss'] for r in runs])
            gg = np.mean([r['gen_gap'] for r in runs])
            tf = np.mean([r['theta_final'] for r in runs])
            print(f"{nm:<15s} {tr:>10.3e} {te:>10.3e} {gg:>7.1f}x {tf:>8.3f}")

        np.savez(os.path.join(out_dir, 'data', f'exp_h_v3_{opt_type}.npz'),
                 **{f"{nm}_{k}": np.array([r[k] for r in runs])
                    for nm, runs in all_results.items()
                    for k in ['train_loss', 'test_loss', 'gen_gap', 'theta_init', 'theta_final']})

    print(f"\nAll saved to: {out_dir}")


if __name__ == '__main__':
    main()
