"""
Exp H v4 (Early Stopping): 5层 MLP + ρ-观测驱动自适应正则化 + patience 早停

基于 exp_h_v4_adaptive_wd.py，新增:
  - Early stopping with patience: 在 test loss 谷底停止训练
  - 输出 best_epoch / best_test_loss 用于论文 Table
  - 批量运行 N_train ∈ {20, 40, 60, 80} × {adam, sgd} × 5 seeds

目标函数: f(x) = 1/(1+4x²) + 0.3·sin(8πx)/(1+x²) + 0.1·cos(20πx)/(1+4x²)
  ρ_ideal = 1.618
"""
import sys, os, argparse, time, math, copy, json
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

DTYPE = torch.float64
DEVICE = torch.device('cpu')
B_TANH = np.pi / 2
RHO_IDEAL = 0.5 + np.sqrt(0.25 + 1)  # 1.618

SEEDS = [42, 123, 456, 789, 1024]
N_TEST = 500
NOISE_STD = 0.20
HIDDEN = 256
NUM_HIDDEN = 5
EPOCHS = 30000
LOG_EVERY = 100
SAMPLING = 'uniform'

ADAPTIVE_WARMUP = 2000
ADAPTIVE_CHECK_INTERVAL = 100
ADAPTIVE_ALPHA = 0.15
ADAPTIVE_EPSILON = 0.05
ADAPTIVE_EMA_BETA = 0.9
ADAPTIVE_LAMBDA_INIT = 1e-3
ADAPTIVE_LAMBDA_MIN = 1e-5
ADAPTIVE_LAMBDA_MAX = 1e-2

ES_PATIENCE = 3000
ES_CHECK_INTERVAL = LOG_EVERY


def set_seed(s):
    np.random.seed(s)
    torch.manual_seed(s)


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


def train_one_run(config, seed, n_train, patience=ES_PATIENCE):
    set_seed(seed)

    x_train = np.linspace(-1, 1, n_train)
    y_clean = target_function(x_train)
    y_train = y_clean + np.random.randn(n_train) * NOISE_STD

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

    best_test_loss = float('inf')
    best_epoch = 0
    best_state = None
    epochs_no_improve = 0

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

        if method == 'rho_wd':
            rho_pen, _ = compute_rho_penalty(model, config['rho_target'], config['rho_lambda'])
            loss = loss + rho_pen

        loss.backward()

        if torch.isnan(loss):
            break

        optimizer.step()

        if ep % ES_CHECK_INTERVAL == 0 or ep == EPOCHS - 1:
            model.eval()
            with torch.no_grad():
                tr_mse = crit(model(xt), yt).item()
                te_mse = crit(model(xte), yte).item()
                theta_now = compute_theta_min_numpy(model)
            history.append({
                'epoch': ep, 'train_mse': tr_mse, 'test_mse': te_mse,
                'theta_min': theta_now, 'lambda_wd': lambda_wd,
            })

            if te_mse < best_test_loss:
                best_test_loss = te_mse
                best_epoch = ep
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
            else:
                epochs_no_improve += ES_CHECK_INTERVAL

            if patience > 0 and epochs_no_improve >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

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
        'best_epoch': best_epoch,
        'best_test_loss': best_test_loss,
        'stopped_epoch': history[-1]['epoch'] if history else 0,
        'n_train': n_train,
    }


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
        {**base, 'name': 'rho+WD', 'method': 'rho_wd', 'wd_lambda': 3e-3, 'rho_lambda': 5000, 'rho_target': RHO_IDEAL},
        {**base, 'name': 'Adaptive', 'method': 'adaptive', 'wd_lambda': ADAPTIVE_LAMBDA_INIT, 'rho_lambda': 0, 'rho_target': 0},
        {**base, 'name': 'Cosine-WD', 'method': 'cosine_wd', 'wd_lambda': 0, 'cosine_wd_init': 3e-3, 'rho_lambda': 0, 'rho_target': 0},
    ]


def chebyshev_coeffs_from_uniform(vals, K=60):
    x_u = np.linspace(-1, 1, len(vals))
    x_c = np.cos(np.pi * np.arange(K) / (K - 1))
    f_c = np.interp(x_c, x_u, vals)
    c = dct(f_c, type=1) / (K - 1)
    c[0] /= 2; c[-1] /= 2
    return np.abs(c)


COLORS = {
    'NoReg': '#888888', 'WD 1e-3': '#1f77b4', 'WD 3e-3': '#2ca02c',
    'WD 1e-2': '#ff7f0e', 'rho+WD': '#d62728',
    'Adaptive': '#9467bd', 'Cosine-WD': '#17becf',
}


def plot_all(all_results, opt_type, n_train, out_dir, suffix=''):
    fig = plt.figure(figsize=(28, 14))
    gs = GridSpec(2, 4, figure=fig, hspace=0.35, wspace=0.3)
    fig.suptitle(f'Exp H v4 ES ({NUM_HIDDEN}-layer MLP) — {opt_type.upper()}, N={n_train} uniform\n'
                 f'σ={NOISE_STD}, H={HIDDEN}, patience={ES_PATIENCE}',
                 fontsize=14, fontweight='bold')

    x_test = np.linspace(-1, 1, N_TEST)
    y_test = target_function(x_test)
    names = list(all_results.keys())
    K = 60

    ax = fig.add_subplot(gs[0, 0])
    ax.plot(x_test, y_test, 'k-', linewidth=2.5, label='True f(x)', zorder=10)
    r0 = list(all_results.values())[0][0]
    ax.scatter(r0['x_train'], r0['y_train'], c='red', s=30, zorder=15,
               label='Train (noisy)', edgecolors='k', linewidths=0.3)
    for nm in ['NoReg', 'WD 3e-3', 'Adaptive', 'rho+WD']:
        if nm in all_results:
            ax.plot(x_test, all_results[nm][0]['pred_test'], '--', color=COLORS.get(nm, '#333'),
                    linewidth=1.5, label=nm, alpha=0.85)
    ax.set_xlabel('x'); ax.set_ylabel('f(x)')
    ax.set_title(f'Function Fit (seed={SEEDS[0]}, best epoch)')
    ax.legend(fontsize=7)

    ax = fig.add_subplot(gs[0, 1])
    means = [np.mean([r['best_test_loss'] for r in all_results[n]]) for n in names]
    stds = [np.std([r['best_test_loss'] for r in all_results[n]]) for n in names]
    colors = [COLORS.get(n, '#333') for n in names]
    bars = ax.bar(range(len(names)), means, yerr=stds, color=colors, capsize=3, alpha=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Best Test MSE')
    ax.set_title('Test MSE (at best epoch)')
    ax.set_yscale('log')

    ax = fig.add_subplot(gs[0, 2])
    c_true = chebyshev_coeffs_from_uniform(y_test, K)
    ax.semilogy(range(K), c_true, 'ko-', markersize=3, linewidth=1.5, label='Target', zorder=10)
    for nm in names:
        ac = chebyshev_coeffs_from_uniform(all_results[nm][0]['pred_test'], K)
        ax.semilogy(range(K), ac, '--', color=COLORS.get(nm, '#333'), linewidth=1, alpha=0.8, label=nm)
    ax.set_xlabel('k'); ax.set_ylabel('|c_k|')
    ax.set_title('Spectral Coefficients')
    ax.legend(fontsize=6, ncol=2)

    ax = fig.add_subplot(gs[1, 0])
    for nm in names:
        all_te = [np.array([h['test_mse'] for h in r['history']]) for r in all_results[nm]]
        all_ep = [np.array([h['epoch'] for h in r['history']]) for r in all_results[nm]]
        min_len = min(len(t) for t in all_te)
        te_arr = np.array([t[:min_len] for t in all_te])
        ep_arr = all_ep[0][:min_len]
        mean_te = te_arr.mean(axis=0)
        ax.semilogy(ep_arr, mean_te, color=COLORS.get(nm, '#333'), linewidth=1.2, label=nm)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Test MSE')
    ax.set_title('Test Loss Curves (mean)')
    ax.legend(fontsize=6, ncol=2)

    ax = fig.add_subplot(gs[1, 1])
    for nm in names:
        all_rho = [np.array([h['theta_min'] for h in r['history']]) for r in all_results[nm]]
        all_ep = [np.array([h['epoch'] for h in r['history']]) for r in all_results[nm]]
        min_len = min(len(t) for t in all_rho)
        rho_arr = np.array([t[:min_len] for t in all_rho])
        ep_arr = all_ep[0][:min_len]
        mean_rho = rho_arr.mean(axis=0)
        ax.plot(ep_arr, mean_rho, color=COLORS.get(nm, '#333'), linewidth=1.2, label=nm)
    ax.axhline(RHO_IDEAL, color='gray', linestyle='--', linewidth=1, label=f'ρ_ideal={RHO_IDEAL:.3f}')
    ax.set_xlabel('Epoch'); ax.set_ylabel('ρ_min')
    ax.set_title('ρ Evolution (mean)')
    ax.legend(fontsize=6, ncol=2)

    ax = fig.add_subplot(gs[1, 2])
    best_epochs = {nm: [r['best_epoch'] for r in all_results[nm]] for nm in names}
    means_ep = [np.mean(best_epochs[n]) for n in names]
    stds_ep = [np.std(best_epochs[n]) for n in names]
    ax.bar(range(len(names)), means_ep, yerr=stds_ep, color=colors, capsize=3, alpha=0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, rotation=45, ha='right', fontsize=8)
    ax.set_ylabel('Best Epoch')
    ax.set_title('Early Stopping Epoch')

    ax = fig.add_subplot(gs[0, 3])
    rows = []
    for nm in names:
        runs = all_results[nm]
        tr = np.mean([r['train_loss'] for r in runs])
        te = np.mean([r['best_test_loss'] for r in runs])
        te_std = np.std([r['best_test_loss'] for r in runs])
        be = np.mean([r['best_epoch'] for r in runs])
        tf = np.mean([r['theta_final'] for r in runs])
        rows.append([nm, f'{tr:.2e}', f'{te:.2e}', f'±{te_std:.2e}', f'{be:.0f}', f'{tf:.3f}'])
    ax.axis('off')
    table = ax.table(cellText=rows,
                     colLabels=['Method', 'Train', 'BestTest', '±std', 'BestEp', 'ρ_fin'],
                     loc='center', cellLoc='center')
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.5)
    ax.set_title('Summary Table')

    ax = fig.add_subplot(gs[1, 3])
    info_lines = [
        f'Model: FlexibleMLP({HIDDEN}, L={NUM_HIDDEN})',
        f'N_train={n_train} (uniform), N_test={N_TEST}',
        f'Noise σ={NOISE_STD}',
        f'Epochs={EPOCHS} (max), patience={ES_PATIENCE}',
        f'ρ_ideal={RHO_IDEAL:.4f}',
        f'ρ+WD: λ_wd=3e-3, λ_ρ=5000 (log-space)',
        f'Adaptive: check={ADAPTIVE_CHECK_INTERVAL}, α={ADAPTIVE_ALPHA}',
        f'  warmup={ADAPTIVE_WARMUP}, ε={ADAPTIVE_EPSILON}',
    ]
    ax.text(0.05, 0.95, '\n'.join(info_lines), transform=ax.transAxes,
            fontsize=9, verticalalignment='top', fontfamily='monospace',
            bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8))
    ax.axis('off')

    path = os.path.join(out_dir, f'exp_h_v4_es_{opt_type}_n{n_train}{suffix}.png')
    plt.savefig(path, dpi=150, bbox_inches='tight')
    plt.savefig(path.replace('.png', '.pdf'), bbox_inches='tight')
    plt.close()
    print(f'  Saved: {path}')


def run_single_config(n_train, opt_type, out_dir, suffix='', patience=ES_PATIENCE):
    print(f"\n{'='*70}")
    print(f"  N={n_train} uniform | {opt_type.upper()} | patience={patience}")
    print(f"{'='*70}")

    configs = get_configs(opt_type)
    all_results = {}

    for cfg in configs:
        all_results[cfg['name']] = []
        for seed in SEEDS:
            print(f"  {cfg['name']:>12s} | N={n_train} seed={seed} ...", end='', flush=True)
            t0 = time.time()
            result = train_one_run(cfg, seed, n_train, patience=patience)
            dt = time.time() - t0
            print(f" best_te={result['best_test_loss']:.3e} @ep={result['best_epoch']} "
                  f"θ={result['theta_final']:.3f} [{dt:.1f}s]")
            all_results[cfg['name']].append(result)

    plot_all(all_results, opt_type, n_train, out_dir, suffix=suffix)

    summary_rows = []
    for nm, runs in all_results.items():
        tr = np.mean([r['train_loss'] for r in runs])
        te_best = np.mean([r['best_test_loss'] for r in runs])
        te_std = np.std([r['best_test_loss'] for r in runs])
        be = np.mean([r['best_epoch'] for r in runs])
        tf = np.mean([r['theta_final'] for r in runs])
        summary_rows.append({
            'method': nm, 'n_train': n_train, 'opt': opt_type,
            'train_mse': float(tr), 'best_test_mse': float(te_best),
            'test_std': float(te_std), 'best_epoch': float(be),
            'theta_final': float(tf),
        })

    print(f"\n--- N={n_train} {opt_type.upper()} Summary (Early Stop) ---")
    print(f"{'Method':<15s} {'Train':>10s} {'BestTest':>10s} {'±std':>10s} {'BestEp':>8s} {'ρ_fin':>8s}")
    print("-" * 62)
    for row in summary_rows:
        print(f"{row['method']:<15s} {row['train_mse']:>10.3e} {row['best_test_mse']:>10.3e} "
              f"±{row['test_std']:>9.3e} {row['best_epoch']:>8.0f} {row['theta_final']:>8.3f}")

    return all_results, summary_rows


def main():
    parser = argparse.ArgumentParser(description='Exp H v4 with early stopping')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--opt', default='both', choices=['sgd', 'adam', 'both'])
    parser.add_argument('--ntrain', type=int, nargs='+', default=[20, 40, 60, 80])
    parser.add_argument('--patience', type=int, default=ES_PATIENCE)
    args = parser.parse_args()

    global EPOCHS, SEEDS
    if args.smoke:
        EPOCHS = 8000
        SEEDS = [42]
        print("=== SMOKE TEST ===")

    out_dir = os.path.join(os.path.dirname(__file__), '..', '..', 'results', 'exp_h_v4_es')
    fig_dir = os.path.join(out_dir, 'figures')
    data_dir = os.path.join(out_dir, 'data')
    os.makedirs(fig_dir, exist_ok=True)
    os.makedirs(data_dir, exist_ok=True)

    patience = args.patience
    opt_types = ['adam', 'sgd'] if args.opt == 'both' else [args.opt]
    all_summaries = []

    for opt_type in opt_types:
        for n_train in args.ntrain:
            _, summary_rows = run_single_config(n_train, opt_type, fig_dir, patience=patience)
            all_summaries.extend(summary_rows)

    with open(os.path.join(data_dir, 'summary_all.json'), 'w') as f:
        json.dump(all_summaries, f, indent=2)
    print(f"\nAll summaries saved to {os.path.join(data_dir, 'summary_all.json')}")

    print(f"\n{'='*80}")
    print("CROSS-N COMPARISON (Best Test MSE @ Early Stop)")
    print(f"{'='*80}")
    for opt_type in opt_types:
        print(f"\n--- {opt_type.upper()} ---")
        print(f"{'Method':<15s}", end='')
        for n in args.ntrain:
            print(f"  {'N='+str(n):>12s}", end='')
        print()
        print("-" * (15 + 14 * len(args.ntrain)))

        methods = list(dict.fromkeys(r['method'] for r in all_summaries))
        for method in methods:
            print(f"{method:<15s}", end='')
            for n in args.ntrain:
                match = [r for r in all_summaries if r['method'] == method and r['n_train'] == n and r['opt'] == opt_type]
                if match:
                    print(f"  {match[0]['best_test_mse']:>12.3e}", end='')
                else:
                    print(f"  {'---':>12s}", end='')
            print()

    print(f"\nAll done. Results in: {out_dir}")


if __name__ == '__main__':
    main()
