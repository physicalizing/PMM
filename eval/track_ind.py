"""The independent tracking policy pi_ind on the generator's kinematic output (CPU MuJoCo): Fall and Err of the
"generator alone" table.

  python -m eval.track_ind --kin <kinematic cell>/closed_loop.npz --ckpt checkpoints/tracker_ind.pt \
      --out <dir>/track_ind.npz --workers 8

pi_ind is a tracking policy trained on captured motion only (no generator). Each character's timeline is
[the library start frame f0, the 3600 kinematic frames] at 60 Hz: step 0 resets onto the library frame with its own
velocities, later reference velocities are the timeline's central differences (pmm.physics.sim_cpu.reference). pi_ind tracks it
to the end and is reset onto the timeline after each fall (pmm.physics.sim_cpu's fall criterion, online).

Writes --out (.npz: executed qpos, per-step fall flags, n_falls, first_fall, err_local_t in cm, ...) and a .json beside it:
  falls_per_min          fall events over the tracked minutes ((length - 1) steps per character at 60 Hz)  -> Fall
  track_local_first_cm   root-relative error of the tracked bodies other than the root, per character before its first
                         fall, then the mean over characters                                                 -> Err
Parallel: chunks of --batch characters over --workers spawned processes, one torch thread each.
"""

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')  # before torch: the spawned workers would start an OpenMP pool each

import argparse
import json
import multiprocessing as mp
import sys
import time

import numpy as np
import torch

from eval._common import ASSETS, DEFAULT_LIB
from pmm.character import geno
from pmm.physics.sim_cpu import CpuTrackingEnv, reference, track, tracking_errors
from pmm.physics.policy import Policy
from pmm.data.ref_library import PhysLibrary
from pmm.physics.task import GOAL_FRAME_DIM, OBS_DIM, TaskCfg

W = {}  # per worker process: pi, the task config, an env per chunk size (_init)


def _init(ckpt, assets, fall_reset, threads):
    torch.set_num_threads(threads)
    t0 = time.time()
    ck = torch.load(ckpt, map_location='cpu', weights_only=False, mmap=True)
    tcfg = TaskCfg()
    pol = Policy(OBS_DIM * tcfg.history, GOAL_FRAME_DIM * tcfg.future, latent=ck['cfg']['latent'])
    pol.load_state_dict(ck['policy'])
    pol.eval()
    W.update(pol=pol, tcfg=tcfg, assets=assets, fall_reset=fall_reset, envs={}, init_s=time.time() - t0)


@torch.no_grad()
def _run(job):
    i0, qpos, vel0 = job
    t0 = time.time()
    B, T = qpos.shape[:2]
    if B not in W['envs']:
        W['envs'][B] = CpuTrackingEnv(B, W['tcfg'], W['assets'])
    env = W['envs'][B]
    q = torch.from_numpy(qpos)
    ref = reference(q, W['tcfg'].dt, W['tcfg'].future)
    for k, v in (vel0 or {}).items():  # the reset frame's own velocities (the library's at f0)
        ref[k][:, 0] = torch.from_numpy(v)
    out = track(env, W['pol'], ref, T, W['fall_reset'])
    tr = env.task.tracked
    e = tracking_errors(env.kin, out['qpos'], q, tr[tr != 0])  # the bodies other than the root
    out.update(err_t=100 * e['body'], err_local_t=100 * e['local'], err_root_t=100 * e['root'])
    return i0, {k: v.numpy() for k, v in out.items()}, time.time() - t0, os.getpid(), W['init_s']


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--kin', required=True, help='closed_loop.npz of eval.rollout --mode kin (qpos, f0)')
    ap.add_argument('--lib', default=DEFAULT_LIB, help='library.npz: the start frames f0 of --kin')
    ap.add_argument('--ckpt', required=True, help="the independent tracker: ck['policy'], ck['cfg']['latent']")
    ap.add_argument('--out', required=True, help='.npz (the .json beside it)')
    ap.add_argument('--assets', default=ASSETS)
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--batch', type=int, default=0, help='characters per chunk (0: N / workers, at most 256)')
    ap.add_argument('--threads', type=int, default=1, help='torch threads per worker')
    ap.add_argument('--fall-reset', action=argparse.BooleanOptionalAction, default=True,
                    help='reset onto the timeline at a fall (the paper protocol)')  # fmt: skip
    args = ap.parse_args(argv)
    z = np.load(args.kin)
    kin = z['qpos'].astype(np.float32)
    f0 = torch.as_tensor(z['f0']).long()
    fr = PhysLibrary(args.lib, 'cpu').frame(f0)
    start = torch.cat([fr['pos'], fr['quat'], fr['q']], -1).numpy()[:, None]
    qpos = np.concatenate([start, kin], 1)
    vel0 = {k: fr[k].numpy() for k in ('v', 'w', 'qd')}
    offset = 1
    length = np.full(len(qpos), qpos.shape[1])
    qpos = np.ascontiguousarray(qpos)
    N, T = qpos.shape[:2]
    length = np.minimum(length.astype(np.int64), T)
    bs = args.batch or min(256, -(-N // args.workers))
    jobs = [(i, qpos[i : i + bs], vel0 and {k: v[i : i + bs] for k, v in vel0.items()}) for i in range(0, N, bs)]
    nw = min(args.workers, len(jobs))
    print(f'{N} characters x {T} steps, {len(jobs)} chunks of <= {bs} on {nw} workers', flush=True)
    t0 = time.time()
    parts, chunk_s, init_s = {}, [], {}
    ctx = mp.get_context('spawn')
    with ctx.Pool(nw, initializer=_init, initargs=(args.ckpt, args.assets, args.fall_reset, args.threads)) as pool:
        for i0, out, dt, pid, ini in pool.imap_unordered(_run, jobs):
            parts[i0] = out
            chunk_s.append((len(out['qpos']), dt))
            init_s[pid] = ini
            print(f'  characters {i0}..{i0 + len(out["qpos"])}: {dt:.1f} s', flush=True)
    wall = time.time() - t0
    cat = lambda k: np.concatenate([parts[i][k] for i in sorted(parts)])  # noqa: E731
    ex, fall, div = cat('qpos'), cat('fall'), cat('diverged')
    err = {k: cat(f'err_{k}t') for k in ('', 'local_', 'root_')}
    t = np.arange(T)
    inside = t[None] < length[:, None]
    fall &= inside
    first = np.where(fall.any(1), fall.argmax(1), length)
    ev = fall & ~np.concatenate([np.zeros((N, 1), bool), fall[:, :-1]], 1) if not args.fall_reset else fall
    n_falls = ev.sum(1)
    scored = (t[None] >= 1) & ~fall & inside  # step 0 is the reset itself; a fall step holds the fallen state
    before = (t[None] >= 1) & (t[None] < first[:, None])
    per_char = lambda e, m: np.array([e[i, m[i]].mean() if m[i].any() else np.nan for i in range(N)])  # noqa: E731
    minutes = float((length - 1).sum()) / geno.CTRL_HZ / 60
    res = dict(kin=os.path.basename(os.path.dirname(os.path.abspath(args.kin))), ckpt=os.path.basename(args.ckpt),
               characters=N, steps=T, kin_offset=offset, fall_reset=args.fall_reset,
               falls_per_min=float(n_falls.sum() / minutes), fall_events=int(n_falls.sum()), minutes=minutes,
               fall_any=float(fall.any(1).mean()), diverged=int(div.sum()), workers=nw, threads=args.threads, batch=bs,
               wall_s=wall, err='track_local_first_cm')  # fmt: skip
    for k, e in err.items():
        nm = 'track_' + (k or 'body_')
        res[nm + 'cm'], res[nm + 'first_cm'] = (float(np.nanmean(per_char(e, m))) for m in (scored, before))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, qpos=ex, fall=fall, n_falls=n_falls, first_fall=first, diverged=div,
             **{f'err_{k}t': e.astype(np.float32) for k, e in err.items()}, kin_offset=offset, length=length,
             fall_reset=args.fall_reset, fps=np.float32(geno.CTRL_HZ))  # fmt: skip
    json.dump(res, open(os.path.splitext(args.out)[0] + '.json', 'w'), indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
