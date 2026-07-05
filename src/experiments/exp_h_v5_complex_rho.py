"""
Exp H v5: 5层 MLP + 复平面梯度法 ρ 计算 + 自适应正则化

核心改进 vs v4:
  - ρ 计算从"按层 min Θ 公式"改为"复平面梯度法"
    在 z=x+iy 网格上做完整前向传播，沿 y 方向求 |f(z)| 的梯度，
    找到梯度首次显著增大的 y 位置 = 最近奇点距离 d → ρ = d + √(1+d²)
  - Adaptive-WD 检查间隔从 100ep 改为 1000ep（复平面搜索耗时 ~3s）
  - 其余与 v4 相同：5层MLP、比例控制+EMA+dead zone+warmup、7种对比

目标函数: f(x) = 1/(1+4x²) + 0.3·sin(8πx)/(1+x²) + 0.1·cos(20πx)/(1+4x²)
  ρ_ideal = 1.618
"""
import sys, os, argparse, time, math
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', '..'))

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from scipy.fftpack import dct

from src.utils.models import FlexibleMLP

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
NUM_HIDDEN = 5
EPOCHS = 30000
LOG_EVERY = 300
SAMPLING = 'chebyshev'

# 自适应 WD 超参
ADAPTIVE_WARMUP = 2000
ADAPTIVE_CHECK_INTERVAL = 1000
ADAPTIVE_ALPHA = 0.15
ADAPTIVE_EPSILON = 0.05
ADAPTIVE_EMA_BETA = 0.9
ADAPTIVE_LAMBDA_INIT = 1e-3
ADAPTIVE_LAMBDA_MIN = 1e-5
ADAPTIVE_LAMBDA_MAX = 1e-2


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


# ==================== 目标函数 ====================

def target_function(x):
    return (1.0 / (1.0 + 4.0 * x**2)
            + 0.3 * np.sin(8.0 * np.pi * x) / (1.0 + x**2)
            + 0.1 * np.cos(20.0 * np.pi * x) / (1.0 + 4.0 * x**2))


# ==================== 多层 Θ 计算 ====================

def compute_all_layer_theta(model):
    """计算 FlexibleMLP 所有含 tanh 层的 Θ。

    FlexibleMLP(num_hidden=3) 结构:
      net[0]=Linear(1,H), net[1]=Tanh,
      net[2]=Linear(H,H), net[3]=Tanh,
      net[4]=Linear(H,H), net[5]=Tanh,
      net[6]=Linear(H,1)

    每个含 tanh 的层 (idx 0,2,4):
      第一层(1→H): 标量权重 w_l → Θ_l = B/|w_l| + √(1+(B/|w_l|)²)
      后续层(H→H): 向量权重 w_j ∈ R^H → 有效 |w| = ||w_j||₂
    """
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


def compute_theta_min_numpy(model):
    with torch.no_grad():
        return compute_all_layer_theta(model).min().item()


def soft_min_theta(theta_all, tau=0.2):
    log_theta = torch.log(theta_all)
    weights = torch.softmax(-log_theta / tau, dim=0)
    return (weights * theta_all).sum()


def compute_rho_penalty(model, rho_target, lam_rho, tau=0.2):
    theta_all = compute_all_layer_theta(model)
    rho_current = soft_min_theta(theta_all, tau)
    log_diff = torch.log(rho_current) - np.log(rho_target)
    penalty = lam_rho * log_diff**2
    return penalty, rho_current.item()


# ==================== 复平面梯度法 ρ 计算 ====================

def _complex_forward_f64(model, Z):
    """双精度复数前向传播，返回 |f(z)|。"""
    z = torch.tensor(Z, dtype=torch.complex128)
    curr = z.unsqueeze(-1)
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            W = layer.weight.to(torch.complex128)
            b = layer.bias.to(torch.complex128)
            curr = torch.matmul(curr, W.t()) + b
        elif isinstance(layer, nn.Tanh):
            curr = torch.tanh(curr)
    return torch.abs(curr).squeeze().detach().cpu().numpy()


def compute_rho_complex_gradient(model, x_range=(-1.5, 1.5), y_range=(0.001, 2.0),
                                  nx=200, ny=500, relative_threshold=0.3):
    """复平面梯度法计算 ρ。

    在 z = x+iy 网格上做完整前向传播得到 |f(z)|，
    沿 y 方向求梯度 d|f|/dy，对每列找梯度首次超过
    (该列最大值 × relative_threshold) 的 y 位置。
    所有列中最小的 y = 最近奇点距离 d → ρ = d + √(1+d²)。
    """
    x_grid = np.linspace(x_range[0], x_range[1], nx)
    y_grid = np.linspace(y_range[0], y_range[1], ny)
    X, Y = np.meshgrid(x_grid, y_grid)
    Z = X + 1j * Y

    with torch.no_grad():
        mag = _complex_forward_f64(model, Z)

    grad_y = np.abs(np.gradient(mag, y_grid, axis=0))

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


# ==================== 训练 ====================

def train_one_run(config, seed):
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

    model = FlexibleMLP(HIDDEN, num_hidden=NUM_HIDDEN, activation='tanh').to(DTYPE).to(DEVICE)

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

    method = config['method']
    lambda_wd = config.get('wd_lambda', 0.0)
    rho_ema = None
    lambda_wd_history = []

    # Cosine-WD: λ 从 cosine_wd_init cosine 衰减到 0
    cosine_wd_init = config.get('cosine_wd_init', 3e-3)

    for ep in range(EPOCHS):
        model.train()
        optimizer.zero_grad()

        pred = model(xt)
        loss_mse = crit(pred, yt)
        loss = loss_mse.clone()

        # 确定当前 epoch 的 WD 强度
        if method == 'adaptive':
            if ep >= ADAPTIVE_WARMUP and ep % ADAPTIVE_CHECK_INTERVAL == 0:
                rho_current, _ = compute_rho_complex_gradient(model)
                if rho_ema is None:
                    rho_ema = rho_current
                else:
                    rho_ema = ADAPTIVE_EMA_BETA * rho_ema + (1 - ADAPTIVE_EMA_BETA) * rho_current
                error = (rho_ema - RHO_IDEAL) / RHO_IDEAL
                if abs(error) > ADAPTIVE_EPSILON:
                    log_lam = math.log(lambda_wd) - ADAPTIVE_ALPHA * error
                    lambda_wd = math.exp(log_lam)
                    lambda_wd = max(ADAPTIVE_LAMBDA_MIN, min(ADAPTIVE_LAMBDA_MAX, lambda_wd))
        elif method == 'cosine_wd':
            lambda_wd = cosine_wd_init * 0.5 * (1 + math.cos(math.pi * ep / EPOCHS))

        if lambda_wd > 0:
            l2 = sum(p.pow(2).sum() for p in model.parameters())
            loss = loss + lambda_wd * l2

        if method == 'rho_wd':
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
            entry = {
                'epoch': ep, 'train_mse': tr_mse, 'test_mse': te_mse,
                'theta_min': theta_now, 'lambda_wd': lambda_wd,
                'rho_complex': float('nan'),
            }
            if ep % ADAPTIVE_CHECK_INTERVAL == 0 or ep == EPOCHS - 1:
                rho_cx, _ = compute_rho_complex_gradient(model)
                entry['rho_complex'] = rho_cx
            history.append(entry)

    model.eval()
    with torch.no_grad():
        final_train = crit(model(xt), yt).item()
        final_test = crit(model(xte), yte).item()
        pred_test = model(xte).cpu().numpy().flatten()
        pred_train = model(xt).cpu().numpy().flatten()
        theta_final_formula = compute_theta_min_numpy(model)
        theta_final_complex, _ = compute_rho_complex_gradient(model)

    return {
        'config_name': config['name'], 'seed': seed,
        'train_loss': final_train, 'test_loss': final_test,
        'gen_gap': final_test / max(final_train, 1e-15),
        'theta_init': theta_init,
        'theta_final': theta_final_complex,
        'theta_final_formula': theta_final_formula,
        'pred_test': pred_test, 'pred_train': pred_train,
        'history': history,
        'x_train': x_train, 'y_train': y_train,
        'x_test': x_test, 'y_test': y_test,
    }


# ==================== 配置 ====================

def get_configs(opt_type):
    base = {'opt_type': opt_type}
    if opt_type == 'sgd':
        base['lr'] = 0.01
    else:
        base['lr'] = 1e-3
    return [
        {**base, 'name': 'NoReg', 'method': 'noreg', 'wd_lambda': 0, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 1e-3', 'method': 'fixed_wd', 'wd_lambda': 1e-3, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 3e-3', 'method': 'fixed_wd', 'wd_lambda': 3e-3, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 1e-2', 'method': 'fixed_wd', 'wd_lambda': 1e-2, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'ρ+WD(v3)', 'method': 'rho_wd', 'wd_lambda': 3e-3, 'rho_lambda': 5000, 'rho_target': RHO_IDEAL},
        {**base, 'name': 'Adaptive', 'method': 'adaptive', 'wd_lambda': ADAPTIVE_LAMBDA_INIT, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'Cosine-WD', 'method': 'cosine_wd', 'wd_lambda': 0, 'cosine_wd_init': 3e-3, 'rho_lambda': 0, 'rho_target': 0},
    ]


# ==================== 频谱 ====================

def chebyshev_coeffs_from_uniform(vals, K=60):
    x_u = np.linspace(-1, 1, len(vals))
    x_c = np.cos(np.pi * np.arange(K) / (K - 1))
    f_c = np.interp(x_c, x_u, vals)
    c = dct(f_c, type=1) / (K - 1)
    c[0] /= 2; c[-1] /= 2
    return np.abs(c)


# ==================== 画图 ====================

COLORS = {
    'NoReg': '#888888', 'WD 1e-3': '#1f77b4', 'WD 3e-3': '#2ca02c',
    'WD 1e-2': '#ff7f0e', 'ρ+WD(v3)': '#d62728',
    'Adaptive': '#9467bd', 'Cosine-WD': '#17becf',
}


def plot_all(all_results, opt_type, out_dir, suffix=''):
    """7 子图: 拟合 / test loss 柱状 / 频谱 / loss曲线 / ρ演化 / λ_wd演化 / 数据表"""
    fig = plt.figure(figsize=(28, 14))
    gs = GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle(f'Exp H v5 ({NUM_HIDDEN}-layer MLP): Complex-ρ Adaptive WD — {opt_type.upper()}\n'
                 f'N={N_TRAIN}({SAMPLING}), σ={NOISE_STD}, H={HIDDEN}, L={NUM_HIDDEN}',
                 fontsize=14, fontweight='bold')

    x_test = np.linspace(-1, 1, N_TEST)
    y_test = target_function(x_test)
    names = list(all_results.keys())
    K = 60

    # --- 1: 拟合曲线（单个 seed，不取均值，避免振荡被抹平） ---
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x_test, y_test, 'k-', linewidth=2.5, label='True f(x)', zorder=10)
    r0 = list(all_results.values())[0][0]
    ax.scatter(r0['x_train'], r0['y_train'], c='red', s=30, zorder=15,
               label='Train (noisy)', edgecolors='k', linewidths=0.3)
    for nm in ['NoReg', 'WD 3e-3', 'Adaptive', 'ρ+WD(v3)']:
        if nm in all_results:
            ax.plot(x_test, all_results[nm][0]['pred_test'], '--', color=COLORS.get(nm),
                    linewidth=1.5, label=nm, alpha=0.85)
    ax.set_xlabel('x'); ax.set_ylabel('f(x)')
    ax.set_title(f'Function Fit (seed={SEEDS[0]})'); ax.legend(fontsize=7)

    # --- 2: test loss 柱状图 ---
    ax = fig.add_subplot(gs[0, 1])
    means = [np.mean([r['test_loss'] for r in all_results[n]]) for n in names]
    stds = [np.std([r['test_loss'] for r in all_results[n]]) for n in names]
    cols = [COLORS.get(n, 'gray') for n in names]
    ax.bar(range(len(names)), means, yerr=stds, capsize=4, color=cols, edgecolor='black', linewidth=0.5)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=35, ha='right', fontsize=7)
    ax.set_ylabel('Test MSE'); ax.set_title('Test Loss (mean ± std)')
    if all(m > 0 for m in means):
        ax.set_yscale('log')
    for i, m in enumerate(means):
        ax.text(i, m * 1.15, f'{m:.2e}', ha='center', va='bottom', fontsize=6)

    # --- 3: 频谱系数（单个 seed） ---
    ax = fig.add_subplot(gs[0, 2])
    c_true = chebyshev_coeffs_from_uniform(y_test, K)
    ax.semilogy(np.arange(K), c_true, 'k-o', markersize=2, linewidth=2, label='True f(x)', zorder=10)
    for nm in ['NoReg', 'WD 1e-3', 'WD 1e-2', 'Adaptive', 'ρ+WD(v3)']:
        if nm not in all_results:
            continue
        ac = chebyshev_coeffs_from_uniform(all_results[nm][0]['pred_test'], K)
        ax.semilogy(np.arange(K), np.maximum(ac, 1e-18), '--', color=COLORS.get(nm), linewidth=1.3, label=nm)
    ax.set_xlabel('Frequency index k'); ax.set_ylabel('|c_k|')
    ax.set_title(f'Spectral Coefficients (seed={SEEDS[0]})'); ax.legend(fontsize=7)
    ax.set_xlim(0, K - 1); ax.grid(True, alpha=0.3)

    # --- 4: test loss 曲线 ---
    ax = fig.add_subplot(gs[1, 0])
    for nm in names:
        hists = [r['history'] for r in all_results[nm]]
        if not hists or not hists[0]:
            continue
        eps = [h['epoch'] for h in hists[0]]
        te_c = np.array([[h['test_mse'] for h in hi] for hi in hists])
        ax.semilogy(eps, te_c.mean(axis=0), '-', color=COLORS.get(nm), linewidth=1.3, label=nm)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Test MSE')
    ax.set_title('Test Loss Curves'); ax.legend(fontsize=6, ncol=2)

    # --- 5: ρ 演化（复平面梯度法） ---
    ax = fig.add_subplot(gs[1, 1])
    rho_clip_max = RHO_IDEAL * 1.5
    for nm in names:
        hists = [r['history'] for r in all_results[nm]]
        if not hists or not hists[0]:
            continue
        rho_vals = [[h['rho_complex'] for h in hi] for hi in hists]
        rho_arr = np.array(rho_vals)
        eps_arr = np.array([h['epoch'] for h in hists[0]])
        valid_mask = np.isfinite(rho_arr.mean(axis=0))
        if valid_mask.any():
            eps_valid = eps_arr[valid_mask]
            rho_valid = np.clip(rho_arr[:, valid_mask].mean(axis=0), 0.9, rho_clip_max)
            ax.plot(eps_valid, rho_valid, '-o', color=COLORS.get(nm), linewidth=1.3,
                    markersize=2, label=nm)
    ax.axhline(y=RHO_IDEAL, color='red', linestyle=':', linewidth=2, label=f'ρ_ideal={RHO_IDEAL:.3f}')
    ax.set_xlabel('Epoch'); ax.set_ylabel('ρ (complex plane)')
    ax.set_title('ρ Evolution (complex gradient)'); ax.legend(fontsize=6, ncol=2)
    ax.set_ylim(0.9, rho_clip_max + 0.1)

    # --- 6: λ_wd 演化 ---
    ax = fig.add_subplot(gs[1, 2])
    for nm in ['Adaptive', 'Cosine-WD']:
        if nm not in all_results:
            continue
        hists = [r['history'] for r in all_results[nm]]
        if not hists or not hists[0]:
            continue
        eps = [h['epoch'] for h in hists[0]]
        lam_c = np.array([[h['lambda_wd'] for h in hi] for hi in hists])
        ax.semilogy(eps, lam_c.mean(axis=0), '-', color=COLORS.get(nm), linewidth=1.5, label=nm)
    for nm in ['WD 1e-3', 'WD 3e-3', 'WD 1e-2']:
        if nm in all_results:
            val = float(nm.split()[-1])
            ax.axhline(y=val, color=COLORS.get(nm), linestyle=':', linewidth=1, alpha=0.6, label=nm)
    ax.set_xlabel('Epoch'); ax.set_ylabel('λ_wd')
    ax.set_title('λ_wd Evolution'); ax.legend(fontsize=7)
    ax.grid(True, alpha=0.3)

    # --- 7: 数据表 ---
    ax = fig.add_subplot(gs[0, 3])
    ax.axis('off')
    col_labels = ['Method', 'Train', 'Test', 'Gap', 'θ_fin']
    rows = []
    for nm, runs in all_results.items():
        tr = np.mean([r['train_loss'] for r in runs])
        te = np.mean([r['test_loss'] for r in runs])
        gg = np.mean([r['gen_gap'] for r in runs])
        tf = np.mean([r['theta_final'] for r in runs])
        if gg > 1e6:
            gap_str = f'{gg:.1e}x'
        else:
            gap_str = f'{gg:.1f}x'
        rows.append([nm, f'{tr:.2e}', f'{te:.2e}', gap_str, f'{tf:.3f}'])
    tbl = ax.table(cellText=rows, colLabels=col_labels, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.0, 1.6)
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor('#d4e6f1')
        tbl[0, j].set_text_props(fontweight='bold')
    ax.set_title('Summary', pad=15)

    # --- 8: 额外信息面板 ---
    ax = fig.add_subplot(gs[1, 3])
    ax.axis('off')
    info_lines = [
        f'Model: FlexibleMLP(H={HIDDEN}, L={NUM_HIDDEN}, tanh)',
        f'Data: N_train={N_TRAIN} ({SAMPLING}), σ={NOISE_STD}',
        f'ρ_ideal = {RHO_IDEAL:.4f}',
        f'Epochs: {EPOCHS}, Seeds: {len(SEEDS)}',
        '',
        'Adaptive-WD params:',
        f'  warmup={ADAPTIVE_WARMUP}, interval={ADAPTIVE_CHECK_INTERVAL}',
        f'  α={ADAPTIVE_ALPHA}, ε={ADAPTIVE_EPSILON}, EMA β={ADAPTIVE_EMA_BETA}',
        f'  λ_init={ADAPTIVE_LAMBDA_INIT}, range=[{ADAPTIVE_LAMBDA_MIN}, {ADAPTIVE_LAMBDA_MAX}]',
    ]
    ax.text(0.05, 0.95, '\n'.join(info_lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    path = os.path.join(out_dir, f'exp_h_v5_{opt_type}{suffix}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ==================== Main ====================

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--opt', default='both', choices=['sgd', 'adam', 'both'])
    parser.add_argument('--ntrain', type=int, default=None, help='Override N_TRAIN')
    parser.add_argument('--sampling', default=None, choices=['chebyshev', 'uniform'])
    parser.add_argument('--suffix', default='', help='Output filename suffix, e.g. _n40_uniform')
    args = parser.parse_args()

    global EPOCHS, SEEDS, N_TRAIN, SAMPLING
    if args.ntrain is not None:
        N_TRAIN = args.ntrain
    if args.sampling is not None:
        SAMPLING = args.sampling

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'exp_h_v5')
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'data'), exist_ok=True)

    if args.smoke:
        EPOCHS = 8000
        SEEDS = [42]
        print("=== SMOKE TEST ===")

    suffix = args.suffix
    opt_types = ['adam', 'sgd'] if args.opt == 'both' else [args.opt]

    for opt_type in opt_types:
        print(f"\n{'='*70}")
        print(f"  Exp H v5 — {NUM_HIDDEN}-layer MLP — Complex-ρ Adaptive WD — {opt_type.upper()}")
        print(f"  f(x) = 1/(1+4x²) + 0.3·sin(8πx)/(1+x²) + 0.1·cos(20πx)/(1+4x²)")
        print(f"  ρ_ideal={RHO_IDEAL:.4f}, N={N_TRAIN}({SAMPLING}), σ={NOISE_STD}, H={HIDDEN}, L={NUM_HIDDEN}")
        print(f"  Epochs={EPOCHS}, Seeds={len(SEEDS)}")
        print(f"{'='*70}")

        configs = get_configs(opt_type)
        all_results = {}

        for cfg in configs:
            all_results[cfg['name']] = []
            for seed in SEEDS:
                print(f"  {cfg['name']:>12s} | seed={seed} ...", end='', flush=True)
                t0 = time.time()
                result = train_one_run(cfg, seed)
                dt = time.time() - t0
                print(f" tr={result['train_loss']:.3e} te={result['test_loss']:.3e} "
                      f"gap={result['gen_gap']:.1f}x ρ_cx={result['theta_final']:.3f} ρ_fm={result['theta_final_formula']:.3f} [{dt:.1f}s]")
                all_results[cfg['name']].append(result)

        plot_all(all_results, opt_type, os.path.join(out_dir, 'figures'), suffix=suffix)

        print(f"\n--- {opt_type.upper()} Summary ---")
        print(f"{'Method':<15s} {'Train':>10s} {'Test':>10s} {'Gap':>12s} {'θ_fin':>8s}")
        print("-" * 55)
        for nm, runs in all_results.items():
            tr = np.mean([r['train_loss'] for r in runs])
            te = np.mean([r['test_loss'] for r in runs])
            gg = np.mean([r['gen_gap'] for r in runs])
            tf = np.mean([r['theta_final'] for r in runs])
            if gg > 1e6:
                gap_str = f'{gg:.1e}x'
            else:
                gap_str = f'{gg:.1f}x'
            print(f"{nm:<15s} {tr:>10.3e} {te:>10.3e} {gap_str:>12s} {tf:>8.3f}")

        np.savez(os.path.join(out_dir, 'data', f'exp_h_v5_{opt_type}{suffix}.npz'),
                 **{f"{nm}_{k}": np.array([r[k] for r in runs])
                    for nm, runs in all_results.items()
                    for k in ['train_loss', 'test_loss', 'gen_gap', 'theta_init', 'theta_final']})

    print(f"\nAll saved to: {out_dir}")


if __name__ == '__main__':
    main()
