"""
Exp H v4 – LSE Target Sweep: LogSumExp + 低 ρ_target 扫描

核心思路：
  LSE 准确逼近 min(Θ) → penalty 太弱 → 无 overshoot → 欠拟合。
  不改 lam_rho，而是降低 ρ_target（<ρ_ideal），人为加大 penalty 力度，
  让 LSE 也产生类似 soft_min 的 overshoot + recovery 动力学。

对照：ρ+WD(v3) 用 soft_min(tau=0.2) + ρ_target=ρ_ideal=1.618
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

SEEDS = [42]
N_TRAIN = 60
N_TEST = 500
NOISE_STD = 0.20
HIDDEN = 256
NUM_HIDDEN = 5
EPOCHS = 8000
LOG_EVERY = 100
SAMPLING = 'uniform'

LSE_BETA = 10.0

ADAPTIVE_WARMUP = 2000
ADAPTIVE_CHECK_INTERVAL = 100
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


# ==================== LogSumExp smooth-min ====================

def logsumexp_smooth_min(theta_all, beta=10.0):
    return -1.0 / beta * torch.logsumexp(-beta * theta_all, dim=0)


def compute_rho_penalty_lse(model, rho_target, lam_rho, beta=10.0):
    theta_all = compute_all_layer_theta(model)
    rho_current = logsumexp_smooth_min(theta_all, beta)
    log_diff = torch.log(rho_current) - math.log(rho_target)
    penalty = lam_rho * log_diff**2
    return penalty, rho_current.item()


# ==================== 旧版 soft_min (v3 对照) ====================

def soft_min_theta(theta_all, tau=0.2):
    log_theta = torch.log(theta_all)
    weights = torch.softmax(-log_theta / tau, dim=0)
    return (weights * theta_all).sum()


def compute_rho_penalty_v3(model, rho_target, lam_rho, tau=0.2):
    theta_all = compute_all_layer_theta(model)
    rho_current = soft_min_theta(theta_all, tau)
    log_diff = torch.log(rho_current) - math.log(rho_target)
    penalty = lam_rho * log_diff**2
    return penalty, rho_current.item()


# ==================== 训练 ====================

def train_one_run(config, seed):
    set_seed(seed)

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
    cosine_wd_init = config.get('cosine_wd_init', 3e-3)

    for ep in range(EPOCHS):
        model.train()
        optimizer.zero_grad()

        pred = model(xt)
        loss_mse = crit(pred, yt)
        loss = loss_mse.clone()

        if method == 'adaptive':
            if ep >= ADAPTIVE_WARMUP and ep % ADAPTIVE_CHECK_INTERVAL == 0:
                rho_current = compute_theta_min_numpy(model)
                if rho_ema is None:
                    rho_ema = rho_current
                else:
                    rho_ema = ADAPTIVE_EMA_BETA * rho_ema + (1 - ADAPTIVE_EMA_BETA) * rho_current
                error = (rho_ema - RHO_IDEAL) / RHO_IDEAL
                if abs(error) > ADAPTIVE_EPSILON:
                    log_lam = math.log(lambda_wd) - ADAPTIVE_ALPHA * error
                    lambda_wd = math.exp(log_lam)
                    lambda_wd = max(ADAPTIVE_LAMBDA_MIN, min(ADAPTIVE_LAMBDA_MAX, lambda_wd))

        if lambda_wd > 0:
            l2 = sum(p.pow(2).sum() for p in model.parameters())
            loss = loss + lambda_wd * l2

        if method == 'rho_wd_v3':
            rho_pen, _ = compute_rho_penalty_v3(model, config['rho_target'], config['rho_lambda'])
            loss = loss + rho_pen
        elif method == 'rho_wd_lse':
            rho_pen, _ = compute_rho_penalty_lse(model, config['rho_target'], config['rho_lambda'],
                                                  beta=config.get('lse_beta', LSE_BETA))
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
            history.append({
                'epoch': ep, 'train_mse': tr_mse, 'test_mse': te_mse,
                'theta_min': theta_now, 'lambda_wd': lambda_wd,
            })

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
    base = {'opt_type': opt_type, 'lr': 1e-3 if opt_type == 'adam' else 0.01}
    return [
        {**base, 'name': 'NoReg', 'method': 'noreg', 'wd_lambda': 0, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 1e-3', 'method': 'fixed_wd', 'wd_lambda': 1e-3, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'WD 3e-3', 'method': 'fixed_wd', 'wd_lambda': 3e-3, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'ρ+WD(v3)', 'method': 'rho_wd_v3', 'wd_lambda': 3e-3, 'rho_lambda': 5000, 'rho_target': RHO_IDEAL},
        {**base, 'name': 'LSE-ρ1.4', 'method': 'rho_wd_lse', 'wd_lambda': 3e-3, 'rho_lambda': 5000,
         'rho_target': 1.4, 'lse_beta': LSE_BETA},
        {**base, 'name': 'LSE-ρ1.2', 'method': 'rho_wd_lse', 'wd_lambda': 3e-3, 'rho_lambda': 5000,
         'rho_target': 1.2, 'lse_beta': LSE_BETA},
        {**base, 'name': 'LSE-ρ1.0', 'method': 'rho_wd_lse', 'wd_lambda': 3e-3, 'rho_lambda': 5000,
         'rho_target': 1.0, 'lse_beta': LSE_BETA},
        {**base, 'name': 'LSE-ρ0.8', 'method': 'rho_wd_lse', 'wd_lambda': 3e-3, 'rho_lambda': 5000,
         'rho_target': 0.8, 'lse_beta': LSE_BETA},
        {**base, 'name': 'Adaptive', 'method': 'adaptive', 'wd_lambda': ADAPTIVE_LAMBDA_INIT, 'rho_lambda': 0, 'rho_target': 0},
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
    'ρ+WD(v3)': '#d62728',
    'LSE-ρ1.4': '#e377c2', 'LSE-ρ1.2': '#ff7f0e',
    'LSE-ρ1.0': '#8c564b', 'LSE-ρ0.8': '#bcbd22',
    'Adaptive': '#9467bd',
}

LSE_METHODS = ['LSE-ρ1.4', 'LSE-ρ1.2', 'LSE-ρ1.0', 'LSE-ρ0.8']


def plot_all(all_results, opt_type, out_dir, suffix=''):
    fig = plt.figure(figsize=(28, 14))
    gs = GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle(f'Exp H v4 ({NUM_HIDDEN}-layer MLP): LSE ρ_target Sweep — {opt_type.upper()}\n'
                 f'N={N_TRAIN}({SAMPLING}), σ={NOISE_STD}, H={HIDDEN}, L={NUM_HIDDEN}',
                 fontsize=14, fontweight='bold')

    x_test = np.linspace(-1, 1, N_TEST)
    y_test = target_function(x_test)
    names = list(all_results.keys())
    K = 60

    # --- 1: 拟合曲线 ---
    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x_test, y_test, 'k-', linewidth=2.5, label='True f(x)', zorder=10)
    r0 = list(all_results.values())[0][0]
    ax.scatter(r0['x_train'], r0['y_train'], c='red', s=30, zorder=15,
               label='Train (noisy)', edgecolors='k', linewidths=0.3)
    for nm in ['NoReg', 'ρ+WD(v3)'] + LSE_METHODS:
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

    # --- 3: 频谱系数 ---
    ax = fig.add_subplot(gs[0, 2])
    c_true = chebyshev_coeffs_from_uniform(y_test, K)
    ax.semilogy(np.arange(K), c_true, 'k-o', markersize=2, linewidth=2, label='True f(x)', zorder=10)
    for nm in ['NoReg', 'ρ+WD(v3)'] + LSE_METHODS:
        if nm not in all_results:
            continue
        ac = chebyshev_coeffs_from_uniform(all_results[nm][0]['pred_test'], K)
        ax.semilogy(np.arange(K), np.maximum(ac, 1e-18), '--', color=COLORS.get(nm), linewidth=1.3, label=nm)
    ax.set_xlabel('Frequency index k'); ax.set_ylabel('|c_k|')
    ax.set_title(f'Spectral Coefficients (seed={SEEDS[0]})'); ax.legend(fontsize=7)
    ax.set_xlim(0, K - 1); ax.grid(True, alpha=0.3)

    # --- 4: 数据表 ---
    ax = fig.add_subplot(gs[0, 3])
    ax.axis('off')
    col_labels = ['Method', 'Train', 'Test', 'Gap', 'θ_fin']
    rows = []
    for nm, runs in all_results.items():
        tr = np.mean([r['train_loss'] for r in runs])
        te = np.mean([r['test_loss'] for r in runs])
        gg = np.mean([r['gen_gap'] for r in runs])
        tf = np.mean([r['theta_final'] for r in runs])
        gap_str = f'{gg:.1e}x' if gg > 1e6 else f'{gg:.1f}x'
        rows.append([nm, f'{tr:.2e}', f'{te:.2e}', gap_str, f'{tf:.3f}'])
    tbl = ax.table(cellText=rows, colLabels=col_labels, loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(8); tbl.scale(1.0, 1.6)
    for j in range(len(col_labels)):
        tbl[0, j].set_facecolor('#d4e6f1')
        tbl[0, j].set_text_props(fontweight='bold')
    ax.set_title('Summary', pad=15)

    # --- 5: test loss 曲线 ---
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

    # --- 6: ρ 演化 ---
    ax = fig.add_subplot(gs[1, 1])
    rho_clip_max = RHO_IDEAL * 3
    for nm in names:
        hists = [r['history'] for r in all_results[nm]]
        if not hists or not hists[0]:
            continue
        eps = [h['epoch'] for h in hists[0]]
        rho_c = np.array([[h['theta_min'] for h in hi] for hi in hists])
        mean_rho = np.clip(rho_c.mean(axis=0), 0, rho_clip_max)
        ax.plot(eps, mean_rho, '-', color=COLORS.get(nm), linewidth=1.3, label=nm)
    ax.axhline(y=RHO_IDEAL, color='red', linestyle=':', linewidth=2, label=f'ρ_ideal={RHO_IDEAL:.3f}')
    for tgt in [1.4, 1.2, 1.0, 0.8]:
        ax.axhline(y=tgt, color='gray', linestyle='--', linewidth=0.5, alpha=0.4)
    ax.set_xlabel('Epoch'); ax.set_ylabel('ρ (min Θ)')
    ax.set_title('ρ Evolution'); ax.legend(fontsize=6, ncol=2)
    ax.set_ylim(0.5, rho_clip_max + 0.2)

    # --- 7: test loss vs ρ_target 汇总 ---
    ax = fig.add_subplot(gs[1, 2])
    targets = [1.4, 1.2, 1.0, 0.8]
    lse_test = []
    lse_theta = []
    for tgt in targets:
        nm = f'LSE-ρ{tgt}'
        if nm in all_results:
            lse_test.append(np.mean([r['test_loss'] for r in all_results[nm]]))
            lse_theta.append(np.mean([r['theta_final'] for r in all_results[nm]]))
        else:
            lse_test.append(np.nan)
            lse_theta.append(np.nan)
    ax.plot(targets, lse_test, 'o-', color='#8c564b', linewidth=2, markersize=8, label='LSE test MSE')
    if 'ρ+WD(v3)' in all_results:
        v3_te = np.mean([r['test_loss'] for r in all_results['ρ+WD(v3)']])
        ax.axhline(y=v3_te, color='#d62728', linestyle='--', linewidth=2, label=f'v3 test={v3_te:.3e}')
    if 'WD 1e-3' in all_results:
        wd_te = np.mean([r['test_loss'] for r in all_results['WD 1e-3']])
        ax.axhline(y=wd_te, color='#1f77b4', linestyle=':', linewidth=1.5, label=f'WD1e-3={wd_te:.3e}')
    ax.set_xlabel('ρ_target'); ax.set_ylabel('Test MSE')
    ax.set_title('Test MSE vs ρ_target (LSE β=10)')
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.invert_xaxis()

    # --- 8: 信息面板 ---
    ax = fig.add_subplot(gs[1, 3])
    ax.axis('off')
    info_lines = [
        f'Model: FlexibleMLP(H={HIDDEN}, L={NUM_HIDDEN}, tanh)',
        f'Data: N_train={N_TRAIN} ({SAMPLING}), σ={NOISE_STD}',
        f'ρ_ideal = {RHO_IDEAL:.4f}',
        f'Epochs: {EPOCHS}, Seeds: {len(SEEDS)}',
        '',
        'ρ+WD(v3): soft_min(τ=0.2), ρ_target=ρ_ideal',
        f'LSE: β={LSE_BETA}, lam_rho=5000, WD=3e-3',
        f'LSE targets: {targets}',
        '',
        'Hypothesis:',
        '  Lower ρ_target → stronger penalty',
        '  → overshoot like v3 → better fit',
    ]
    ax.text(0.05, 0.95, '\n'.join(info_lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))

    path = os.path.join(out_dir, f'exp_h_v4_{opt_type}{suffix}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


# ==================== Main ====================

def main():
    global LSE_BETA, SEEDS

    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', default='adam', choices=['sgd', 'adam', 'both'])
    parser.add_argument('--beta', type=float, default=LSE_BETA)
    parser.add_argument('--seeds', type=int, nargs='+', default=None)
    args = parser.parse_args()

    LSE_BETA = args.beta
    if args.seeds is not None:
        SEEDS = args.seeds

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'exp_h_v4_lse_target')
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'data'), exist_ok=True)

    suffix = '_n60_uniform_lse_target'
    opt_types = ['adam', 'sgd'] if args.opt == 'both' else [args.opt]

    for opt_type in opt_types:
        print(f"\n{'='*70}")
        print(f"  Exp H v4-LSE-Target — {NUM_HIDDEN}-layer MLP — {opt_type.upper()}")
        print(f"  ρ_ideal={RHO_IDEAL:.4f}, N={N_TRAIN}({SAMPLING}), σ={NOISE_STD}")
        print(f"  Epochs={EPOCHS}, Seeds={SEEDS}, β_LSE={LSE_BETA}")
        print(f"  LSE targets: 1.4, 1.2, 1.0, 0.8")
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
                      f"gap={result['gen_gap']:.1f}x θ={result['theta_final']:.3f} [{dt:.1f}s]")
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
            gap_str = f'{gg:.1e}x' if gg > 1e6 else f'{gg:.1f}x'
            print(f"{nm:<15s} {tr:>10.3e} {te:>10.3e} {gap_str:>12s} {tf:>8.3f}")

        np.savez(os.path.join(out_dir, 'data', f'exp_h_v4_{opt_type}{suffix}.npz'),
                 **{f"{nm}_{k}": np.array([r[k] for r in runs])
                    for nm, runs in all_results.items()
                    for k in ['train_loss', 'test_loss', 'gen_gap', 'theta_init', 'theta_final']})

    print(f"\nAll saved to: {out_dir}")


if __name__ == '__main__':
    main()
