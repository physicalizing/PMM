"""The "whole system" benchmark table (Ours): the 9 benchmark cells of one checkpoint, executed in MuJoCo.

  python -m eval.eval_system --ckpt checkpoints/pmm_seed0.pt --out results/eval/pmm_seed0/system

Cells: the flat benchmark routes bench_s2000-2002 x eval seeds 0-2, 64 characters each, 60 s per character, one episode
per character (no reset after a fall). Per cell:
  1. eval.rollout --mode physics   G plans from the executed history, pi executes in MuJoCo Warp (GPU)
  2. eval.metrics.task             Fall, Deliv., Cover., Path, Dist., Latency up to each character's first fall (CPU)
Writes <out>/<route>_e<seed>/{closed_loop.npz, closed_loop.json, task_metrics.json} and <route>_e<seed>.log. A cell
whose outputs exist is skipped. MuJoCo Warp is not bitwise reproducible across runs: a rerun differs from the paper's
cells by about 0.1-1 % in the row values, and single falls come and go (see NOTES_eval.md).
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

from eval._common import SUB_ENV, DEFAULT_CKPT, DEFAULT_LIB, EVAL_SEEDS, SYS_ROUTES, cell_name, route_path
from eval.metrics import task


def write_task_metrics(cell_dir):
    z = np.load(os.path.join(cell_dir, 'closed_loop.npz'))
    rows = task.cell_rows(z, z['root0_xz'])
    res = {k: task.cell_value(rows, k) for k in task.KEYS}
    res.update(
        characters=len(rows),
        fallen=int(sum(r['fall'] for r in rows)),
        per_character={k: [None if not np.isfinite(r[k]) else float(r[k]) for r in rows] for k in task.KEYS + ('ff',)},
    )
    with open(os.path.join(cell_dir, 'task_metrics.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ckpt', default=DEFAULT_CKPT, help='PMM checkpoint (G, pi)')
    ap.add_argument('--out', default='results/eval/pmm_seed0/system')
    ap.add_argument('--lib', default=DEFAULT_LIB)
    ap.add_argument('--routes', nargs='+', default=list(SYS_ROUTES))
    ap.add_argument('--seeds', nargs='+', type=int, default=list(EVAL_SEEDS))
    ap.add_argument('--envs', type=int, default=64)
    args = ap.parse_args(argv)
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    for s in args.seeds:
        for r in args.routes:
            o = os.path.join(args.out, cell_name(r, s))
            if not os.path.isfile(os.path.join(o, 'closed_loop.json')):
                t1 = time.time()
                cmd = [sys.executable, '-m', 'eval.rollout', '--ckpt', args.ckpt, '--lib', args.lib,
                       '--mode', 'physics', '--envs', str(args.envs), '--seed', str(s), '--route', route_path(r),
                       '--out', o]  # fmt: skip
                with open(o + '.log', 'a') as fh:
                    fh.write('$ ' + ' '.join(cmd) + '\n')
                    fh.flush()
                    subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=True, env=SUB_ENV)
                print(f'rollout {cell_name(r, s)}: {time.time() - t1:.0f} s', flush=True)
            if not os.path.isfile(os.path.join(o, 'task_metrics.json')):
                res = write_task_metrics(o)
                print(f'  {cell_name(r, s)}: ' + ', '.join(f'{k} {res[k]:.4f}' for k in task.KEYS), flush=True)
    print(f'done in {(time.time() - t0) / 60:.1f} min -> {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
