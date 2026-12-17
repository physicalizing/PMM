"""Shared helpers of the evaluation scripts: repository paths, checkpoint loading, the test cells of the two tables."""

import os

EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(EVAL_DIR)

ASSETS = os.path.join(REPO, 'assets')
SUB_ENV = {
    **os.environ,
    'PYTHONPATH': os.pathsep.join(filter(None, [REPO, os.environ.get('PYTHONPATH')])),
}  # for `python -m eval.x`
ROUTES_DIR = os.path.join(EVAL_DIR, 'routes')
DEFAULT_LIB = os.path.join(REPO, 'data', 'library.npz')
DEFAULT_CKPT = os.path.join(REPO, 'checkpoints', 'pmm_seed0.pt')
DEFAULT_TRACKER = os.path.join(REPO, 'checkpoints', 'tracker_ind.pt')

# Table "generator alone" (kinematic row): 4 test routes x eval seeds 0-2, 64 characters each
KIN_ROUTES = ('v1', 'rand_s2000', 'rand_s2001', 'rand_s2002')
# Table "whole system" (benchmark row): the 3 flat benchmark routes x eval seeds 0-2, 64 characters each
SYS_ROUTES = ('bench_s2000', 'bench_s2001', 'bench_s2002')
EVAL_SEEDS = (0, 1, 2)


def route_path(name):
    return os.path.join(ROUTES_DIR, f'{name}.npz')


def cell_name(route, seed):
    return f'{route}_e{seed}'


def load_ckpt(path, device):
    """a training checkpoint or its slim export -> dict with cfg, g_meta, G_ema, policy and (if present) wm.

    Both formats carry the same keys for what the evaluation reads: cfg (the training config: g_latent, g_ff, g_layers,
    g_heads, g_dropout, latent), g_meta (K, F, bodies, root_mean, root_std), G_ema (the generator's EMA weights), policy
    and wm. The tracker checkpoint (the independent tracking policy) needs only policy and cfg['latent']."""
    import torch

    ck = torch.load(path, map_location=device, weights_only=False)
    if 'generator' in ck and 'G_ema' not in ck:  # tolerate a slim export that names the EMA generator 'generator'
        ck['G_ema'] = ck['generator']
    return ck
