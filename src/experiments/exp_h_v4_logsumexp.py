"""
Exp H v4 – LogSumExp: 5层 MLP + LogSumExp smooth-min ρ penalty

基于 exp_h_v4_adaptive_wd.py，核心改动：
  - 将 ρ+WD 中的 soft_min_theta（加权平均近似 min）替换为
    LogSumExp smooth-min: ρ_min ≈ -1/β · ln(Σ exp(-β·ρ_l))
  - 便于梯度传播：∂ρ_min/∂ρ_l = softmin weight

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
    """计算 FlexibleMLP 所有含 tanh 层的 Θ。

    每个含 tanh 的层:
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


# ==================== LogSumExp smooth-min ====================

def logsumexp_smooth_min(theta_all, beta=10.0):
    """LogSumExp smooth-min: ρ_min ≈ -1/β · ln(Σ exp(-β·ρ_l))

    梯度: ∂ρ_min/∂ρ_l = exp(-β·ρ_l) / Σ_j exp(-β·ρ_j)  (softmin weights)
    β→∞ 时精确趋近 min(ρ_l)。torch.logsumexp 自带数值稳定处理。
    """
    return -1.0 / beta * torch.logsumexp(-beta * theta_all, dim=0)


def compute_rho_penalty_lse(model, rho_target, lam_rho, beta=10.0):
    theta_all = compute_all_layer_theta(model)
    rho_current = logsumexp_smooth_min(theta_all, beta)
    log_diff = torch.log(rho_current) - math.log(rho_target)
    penalty = lam_rho * log_diff**2
    return penalty, rho_current.item()


# ==================== 旧版 soft_min (用于 ρ+WD(v3) 对照) ====================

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
        elif method == 'cosine_wd':
            lambda_wd = cosine_wd_init * 0.5 * (1 + math.cos(math.pi * ep / EPOCHS))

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
        {**base, 'name': 'ρ+WD(v3)', 'method': 'rho_wd_v3', 'wd_lambda': 3e-3, 'rho_lambda': 5000, 'rho_target': RHO_IDEAL},
        {**base, 'name': 'ρ+WD(LSE)', 'method': 'rho_wd_lse', 'wd_lambda': 3e-3, 'rho_lambda': 5000,
         'rho_target': RHO_IDEAL, 'lse_beta': LSE_BETA},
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
    'WD 1e-2': '#ff7f0e', 'ρ+WD(v3)': '#d62728', 'ρ+WD(LSE)': '#e377c2',
    'Adaptive': '#9467bd', 'Cosine-WD': '#17becf',
}


def plot_all(all_results, opt_type, out_dir, suffix=''):
    """5-panel publication figure:
    Row 1: [Fit] [Spectral]
    Row 2: [Test loss curves] [Test MSE bar] [ρ evolution]
    """
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
    from utils.plotting import setup_paper_style, save_figure, add_panel_label

    setup_paper_style()

    fig = plt.figure(figsize=(7.0, 5.6))
    gs = GridSpec(2, 6, figure=fig, hspace=0.45, wspace=0.55,
                  height_ratios=[1, 1])

    x_test = np.linspace(-1, 1, N_TEST)
    y_test = target_function(x_test)
    names = list(all_results.keys())
    K = 60

    PLOT_ORDER = ['NoReg', 'WD 1e-3', 'WD 3e-3', 'WD 1e-2', 'ρ+WD(v3)', 'ρ+WD(LSE)']
    PLOT_COLORS = {
        'NoReg': '#888888', 'WD 1e-3': '#56B4E9', 'WD 3e-3': '#009E73',
        'WD 1e-2': '#E69F00', 'ρ+WD(v3)': '#D55E00', 'ρ+WD(LSE)': '#CC79A7',
    }

    # --- (a) Fit ---
    ax_fit = fig.add_subplot(gs[0, 0:3])
    ax_fit.plot(x_test, y_test, 'k-', linewidth=2, label='True $f(x)$', zorder=10)
    r0 = list(all_results.values())[0][0]
    ax_fit.scatter(r0['x_train'], r0['y_train'], c='red', s=12, zorder=15,
                   label='Train (noisy)', edgecolors='k', linewidths=0.2, alpha=0.7)
    for nm in PLOT_ORDER:
        if nm in all_results:
            ax_fit.plot(x_test, all_results[nm][0]['pred_test'], '--',
                        color=PLOT_COLORS.get(nm), linewidth=1.2, label=nm, alpha=0.85)
    ax_fit.set_xlabel('$x$')
    ax_fit.set_ylabel('$f(x)$')
    ax_fit.legend(fontsize=5.5, ncol=2, loc='upper right', framealpha=0.85)
    add_panel_label(ax_fit, '(a)')

    # --- (b) Spectral ---
    ax_spec = fig.add_subplot(gs[0, 3:6])
    c_true = chebyshev_coeffs_from_uniform(y_test, K)
    ax_spec.semilogy(np.arange(K), c_true, 'k-o', markersize=1.5, linewidth=1.5,
                     label='True $|\\hat{c}_k|$', zorder=10, alpha=0.5)
    for nm in PLOT_ORDER:
        if nm not in all_results:
            continue
        ac = chebyshev_coeffs_from_uniform(all_results[nm][0]['pred_test'], K)
        ax_spec.semilogy(np.arange(K), np.maximum(ac, 1e-18), '-',
                         color=PLOT_COLORS.get(nm), linewidth=1.1, label=nm)
    ax_spec.set_xlabel('Frequency index $k$')
    ax_spec.set_ylabel('$|c_k|$')
    ax_spec.set_xlim(0, K - 1)
    ax_spec.legend(fontsize=5.5, ncol=2, loc='upper right', framealpha=0.85)
    add_panel_label(ax_spec, '(b)')

    # --- (c) Test loss curves ---
    ax_loss = fig.add_subplot(gs[1, 0:2])
    for nm in PLOT_ORDER:
        if nm not in all_results:
            continue
        hists = [r['history'] for r in all_results[nm]]
        if not hists or not hists[0]:
            continue
        eps = [h['epoch'] for h in hists[0]]
        te_c = np.array([[h['test_mse'] for h in hi] for hi in hists])
        ax_loss.semilogy(eps, te_c.mean(axis=0), '-', color=PLOT_COLORS.get(nm),
                         linewidth=1.2, label=nm)
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Test MSE')
    ax_loss.legend(fontsize=5, ncol=2, loc='upper right', framealpha=0.85)
    add_panel_label(ax_loss, '(c)')

    # --- (d) Test MSE bar ---
    ax_bar = fig.add_subplot(gs[1, 2:4])
    bar_names = [n for n in PLOT_ORDER if n in all_results]
    means = [np.mean([r['test_loss'] for r in all_results[n]]) for n in bar_names]
    stds = [np.std([r['test_loss'] for r in all_results[n]]) for n in bar_names]
    cols = [PLOT_COLORS.get(n, 'gray') for n in bar_names]
    ax_bar.bar(range(len(bar_names)), means, yerr=stds, capsize=3,
               color=cols, edgecolor='black', linewidth=0.4)
    ax_bar.set_xticks(range(len(bar_names)))
    short_names = [n.replace('ρ+WD(', 'ρ+WD\n(').replace('WD ', 'WD\n') for n in bar_names]
    ax_bar.set_xticklabels(short_names, fontsize=6)
    ax_bar.set_ylabel('Test MSE')
    if all(m > 0 for m in means):
        ax_bar.set_yscale('log')
    add_panel_label(ax_bar, '(d)')

    # --- (e) ρ evolution ---
    ax_rho = fig.add_subplot(gs[1, 4:6])
    rho_clip_max = RHO_IDEAL * 3
    for nm in PLOT_ORDER:
        if nm not in all_results:
            continue
        hists = [r['history'] for r in all_results[nm]]
        if not hists or not hists[0]:
            continue
        eps = [h['epoch'] for h in hists[0]]
        rho_c = np.array([[h['theta_min'] for h in hi] for hi in hists])
        mean_rho = np.clip(rho_c.mean(axis=0), 0, rho_clip_max)
        ax_rho.plot(eps, mean_rho, '-', color=PLOT_COLORS.get(nm),
                    linewidth=1.2, label=nm)
    ax_rho.axhline(y=RHO_IDEAL, color='red', linestyle=':', linewidth=1.5,
                   label=f'$\\rho_{{ideal}}$={RHO_IDEAL:.3f}')
    ax_rho.set_xlabel('Epoch')
    ax_rho.set_ylabel(r'$\rho_{\min}$')
    ax_rho.set_ylim(0.9, rho_clip_max + 0.2)
    ax_rho.legend(fontsize=5, ncol=2, loc='upper right', framealpha=0.85)
    add_panel_label(ax_rho, '(e)')

    base = os.path.join(out_dir, f'exp_h_v4_{opt_type}{suffix}')
    save_figure(fig, base, formats=('pdf', 'png'))
    plt.close()
    print(f'  Saved: {base}')


# ==================== Main ====================

def main():
    global LSE_BETA, SEEDS

    parser = argparse.ArgumentParser()
    parser.add_argument('--opt', default='adam', choices=['sgd', 'adam', 'both'])
    parser.add_argument('--beta', type=float, default=LSE_BETA, help='LogSumExp β parameter')
    parser.add_argument('--seeds', type=int, nargs='+', default=None, help='Override seed list')
    args = parser.parse_args()

    LSE_BETA = args.beta
    if args.seeds is not None:
        SEEDS = args.seeds

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'exp_h_v4_lse')
    os.makedirs(os.path.join(out_dir, 'figures'), exist_ok=True)
    os.makedirs(os.path.join(out_dir, 'data'), exist_ok=True)

    suffix = '_n60_uniform_logsumexp'
    opt_types = ['adam', 'sgd'] if args.opt == 'both' else [args.opt]

    for opt_type in opt_types:
        print(f"\n{'='*70}")
        print(f"  Exp H v4-LSE — {NUM_HIDDEN}-layer MLP — LogSumExp ρ penalty — {opt_type.upper()}")
        print(f"  f(x) = 1/(1+4x²) + 0.3·sin(8πx)/(1+x²) + 0.1·cos(20πx)/(1+4x²)")
        print(f"  ρ_ideal={RHO_IDEAL:.4f}, N={N_TRAIN}({SAMPLING}), σ={NOISE_STD}, H={HIDDEN}, L={NUM_HIDDEN}")
        print(f"  Epochs={EPOCHS}, Seeds={SEEDS}, β_LSE={LSE_BETA}")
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
            if gg > 1e6:
                gap_str = f'{gg:.1e}x'
            else:
                gap_str = f'{gg:.1f}x'
            print(f"{nm:<15s} {tr:>10.3e} {te:>10.3e} {gap_str:>12s} {tf:>8.3f}")

        save_data = {}
        for nm, runs in all_results.items():
            for k in ['train_loss', 'test_loss', 'gen_gap', 'theta_init', 'theta_final']:
                save_data[f"{nm}_{k}"] = np.array([r[k] for r in runs])
            save_data[f"{nm}_pred_test"] = np.array([r['pred_test'] for r in runs])
            save_data[f"{nm}_pred_train"] = np.array([r['pred_train'] for r in runs])
            save_data[f"{nm}_x_train"] = runs[0]['x_train']
            save_data[f"{nm}_y_train"] = runs[0]['y_train']
            save_data[f"{nm}_x_test"] = runs[0]['x_test']
            save_data[f"{nm}_y_test"] = runs[0]['y_test']
            all_histories = []
            for r in runs:
                h = r['history']
                all_histories.append({
                    'epochs': np.array([e['epoch'] for e in h]),
                    'test_mse': np.array([e['test_mse'] for e in h]),
                    'train_mse': np.array([e['train_mse'] for e in h]),
                    'theta_min': np.array([e['theta_min'] for e in h]),
                    'lambda_wd': np.array([e['lambda_wd'] for e in h]),
                })
            for hi, hdata in enumerate(all_histories):
                for hk, hv in hdata.items():
                    save_data[f"{nm}_history_s{hi}_{hk}"] = hv
        np.savez(os.path.join(out_dir, 'data', f'exp_h_v4_{opt_type}{suffix}.npz'), **save_data)

    print(f"\nAll saved to: {out_dir}")


if __name__ == '__main__':
    main()
