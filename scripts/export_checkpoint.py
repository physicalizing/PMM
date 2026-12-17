"""Slim a train.py checkpoint to what inference and evaluation need, and check the result.

  python -m scripts.export_checkpoint --ckpt runs/pmm_seed0/ckpt_0200000.pt --out checkpoints/pmm_seed0.pt
  python -m scripts.export_checkpoint --check checkpoints/pmm_seed0.pt --against runs/pmm_seed0/ckpt_0200000.pt

Kept (format 'pmm-release-v1'; a superset of what the demo / inference code reads):
  cfg         the run's full configuration (every train.py field; path fields replaced by neutral relative paths)
  g_meta      G's frame layout and root normalisation: K, F, fps, bodies, parents, offsets, root_mean, root_std
  G_ema       G's EMA weights (the generator used at run time)
  policy      the tracker pi with its observation / goal normalisers
  wm          the world model W with its input / output normalisers
  it, train_time, name, format, source (the source file's name and md5)
Dropped: the critic, G's raw (non-EMA) weights, every optimiser state, the reset-sampling bins, the round-trip
gradient-ratio EMA. Training cannot resume from a slim checkpoint.

--check loads a slim checkpoint into the networks of pmm/ (strict state-dict loads of Generator, Policy, WorldModel)
and, with --against, compares every kept tensor with the training checkpoint's (bitwise).
"""

import argparse
import hashlib
import os
import sys

import torch

from pmm.generator.model import Generator, motion_rows
from pmm.physics.world_model import WorldModel
from pmm.physics.policy import Policy
from pmm.physics.task import GOAL_FRAME_DIM, NJ, OBS_DIM, XI_DIM, TaskCfg

FORMAT = 'pmm-release-v1'
WEIGHTS = ('G_ema', 'policy', 'wm')
META_KEYS = ('K', 'F', 'fps', 'bodies', 'parents', 'offsets', 'root_mean', 'root_std')


def md5(path):
    h = hashlib.md5()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b''):
            h.update(chunk)
    return h.hexdigest()


def neutral_cfg(cfg, name):
    """the run's cfg with machine-specific path strings replaced; every other value unchanged"""
    out = dict(cfg)
    out.update(lib='data/library.npz', out=f'runs/{name}', assets='assets')
    if out.get('g_init'):
        out['g_init'] = 'g_init.pt'
    return out


def export(ckpt, out, name):
    ck = torch.load(ckpt, map_location='cpu', weights_only=False)
    missing = [k for k in ('cfg', 'g_meta') + WEIGHTS if k not in ck]
    if missing:
        raise SystemExit(f'{ckpt}: missing {missing}')
    slim = dict(
        format=FORMAT,
        name=name,
        cfg=neutral_cfg(ck['cfg'], name),
        g_meta={k: ck['g_meta'][k] for k in META_KEYS},
        it=ck['it'],
        train_time=ck.get('train_time'),
        source=dict(file=os.path.basename(ckpt), md5=md5(ckpt)),
        **{k: ck[k] for k in WEIGHTS},
    )
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save(slim, out + '.tmp')
    os.replace(out + '.tmp', out)
    n = sum(v.numel() for k in WEIGHTS for v in slim[k].values())
    print(f'{out}: {name}, iteration {slim["it"]}, {n / 1e6:.1f} M values, {os.path.getsize(out) / 1e6:.1f} MB')


def build_networks(ck):
    """slim checkpoint -> (G, pi, W) of pmm/ with its weights loaded strictly (CPU). W gets no Task: only its MLP and
    normalisers are loaded here (WorldModel.step needs the Task of the simulator)"""
    cfg, gm, tc = ck['cfg'], ck['g_meta'], TaskCfg()
    G = Generator(len(gm['bodies']) + 1, gm['K'], gm['F'], cfg['g_latent'], cfg['g_ff'], cfg['g_layers'], cfg['g_heads'],
                  cfg['g_dropout'])  # fmt: skip
    assert motion_rows(ck['G_ema']) == G.njoints
    G.load_state_dict(ck['G_ema'])
    pi = Policy(OBS_DIM * tc.history, GOAL_FRAME_DIM * tc.future, latent=cfg['latent'])
    pi.load_state_dict(ck['policy'])
    feat_dim = ck['wm']['net.0.weight'].shape[1] - NJ - XI_DIM
    W = WorldModel(None, feat_dim, XI_DIM)
    W.load_state_dict(ck['wm'])
    return G.eval(), pi.eval(), W.eval()


def check(path, against=None):
    ck = torch.load(path, map_location='cpu', weights_only=False)
    assert ck.get('format') == FORMAT, ck.get('format')
    build_networks(ck)
    msg = f'{path}: loads into pmm Generator / Policy / WorldModel (strict)'
    if against:
        src = torch.load(against, map_location='cpu', weights_only=False)
        n = 0
        for part in WEIGHTS:
            assert ck[part].keys() == src[part].keys(), part
            for k, v in ck[part].items():
                w = src[part][k]
                assert v.dtype == w.dtype and v.shape == w.shape and torch.equal(v, w), (part, k)
                n += 1
        assert ck['g_meta'] == {k: src['g_meta'][k] for k in META_KEYS} and ck['it'] == src['it']
        paths = {'lib', 'out', 'assets', 'g_init'}
        assert all(ck['cfg'][k] == v for k, v in src['cfg'].items() if k not in paths)
        msg += f'; {n} tensors bitwise equal to {os.path.basename(against)}, g_meta / it / cfg (non-path keys) equal'
    print(msg)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ckpt', help='train.py checkpoint to slim')
    ap.add_argument('--out', help='slim checkpoint to write')
    ap.add_argument('--name', help='neutral run name stored in the checkpoint (default: --out without extension)')
    ap.add_argument('--check', help='slim checkpoint to check')
    ap.add_argument('--against', help='with --check: the training checkpoint it came from')
    args = ap.parse_args(argv)
    if args.check:
        check(args.check, args.against)
    elif args.ckpt and args.out:
        export(args.ckpt, args.out, args.name or os.path.splitext(os.path.basename(args.out))[0])
        check(args.out, args.ckpt)
    else:
        ap.error('--ckpt and --out, or --check')
    return 0


if __name__ == '__main__':
    sys.exit(main())
