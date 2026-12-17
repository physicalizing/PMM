"""The "generator alone" table (Ours, kinematic): the 12 test cells of one checkpoint.

  python -m eval.eval_kinematic --ckpt checkpoints/pmm_seed0.pt --tracker checkpoints/tracker_ind.pt \
      --out results/eval/pmm_seed0/kin

Cells: routes v1 + rand_s2000-2002 x eval seeds 0-2, 64 characters each. Per cell, in order:
  1. eval.rollout --mode kin --div 8   G alone on its own plans (GPU; deterministic given the seed): Path, Div
  2. eval.metrics.phys                 residual wrench, sliding, penetration, energy (CPU MuJoCo): F_res, Sliding,
                                          Pen, Energy
  3. eval.track_ind                    the independent tracker pi_ind executes the cell in CPU MuJoCo, with a reset
                                          after each fall: Fall, Err
Writes <out>/<route>_e<seed>/{closed_loop.npz, closed_loop.json, phys_metrics.json, track_ind.npz, track_ind.json} and
<route>_e<seed>.log. A cell whose outputs exist is skipped. eval.summarize reads the result.
"""

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from eval._common import (
    SUB_ENV,
    DEFAULT_CKPT,
    DEFAULT_LIB,
    DEFAULT_TRACKER,
    EVAL_SEEDS,
    KIN_ROUTES,
    cell_name,
    route_path,
)


def run(cmd, log):
    with open(log, 'a') as fh:
        fh.write('$ ' + ' '.join(cmd) + '\n')
        fh.flush()
        subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT, check=True, env=SUB_ENV)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument(
        '--ckpt', default=DEFAULT_CKPT, help='PMM checkpoint (G is read; pi and W are not used in kin mode)'
    )
    ap.add_argument('--tracker', default=DEFAULT_TRACKER, help='the independent tracking policy pi_ind')
    ap.add_argument('--out', default='results/eval/pmm_seed0/kin')
    ap.add_argument('--lib', default=DEFAULT_LIB)
    ap.add_argument('--routes', nargs='+', default=list(KIN_ROUTES))
    ap.add_argument('--seeds', nargs='+', type=int, default=list(EVAL_SEEDS))
    ap.add_argument('--envs', type=int, default=64)
    ap.add_argument('--track-workers', type=int, default=8, help='CPU processes per pi_ind cell')
    ap.add_argument('--cpu-jobs', type=int, default=4, help='cells scored on the CPU at once (steps 2 and 3)')
    ap.add_argument('--skip-rollout', action='store_true', help='only steps 2 and 3 (rollouts exist)')
    ap.add_argument('--no-score', action='store_true', help='only step 1 (GPU); score later with --skip-rollout')
    args = ap.parse_args(argv)
    py = sys.executable
    cells = [(r, s) for s in args.seeds for r in args.routes]
    os.makedirs(args.out, exist_ok=True)
    t0 = time.time()
    if not args.skip_rollout:  # step 1, one cell at a time on the GPU
        for r, s in cells:
            o = os.path.join(args.out, cell_name(r, s))
            if os.path.isfile(os.path.join(o, 'closed_loop.json')):
                continue
            t1 = time.time()
            run([py, '-m', 'eval.rollout', '--ckpt', args.ckpt, '--lib', args.lib, '--mode', 'kin',
                 '--div', '8', '--envs', str(args.envs), '--seed', str(s), '--route', route_path(r), '--out', o],
                o + '.log')  # fmt: skip
            print(f'rollout {cell_name(r, s)}: {time.time() - t1:.0f} s', flush=True)

    if args.no_score:
        print(f'rollouts done: {len(cells)} cells in {(time.time() - t0) / 60:.1f} min -> {args.out}')
        return 0

    def score(cell):  # steps 2 and 3 on the CPU
        r, s = cell
        o = os.path.join(args.out, cell_name(r, s))
        t1 = time.time()
        if not os.path.isfile(os.path.join(o, 'phys_metrics.json')):
            run([py, '-m', 'eval.metrics.phys', o], o + '.log')
        if not os.path.isfile(os.path.join(o, 'track_ind.json')):
            run([py, '-m', 'eval.track_ind', '--kin', os.path.join(o, 'closed_loop.npz'), '--lib',
                 args.lib, '--ckpt', args.tracker, '--out', os.path.join(o, 'track_ind.npz'), '--workers',
                 str(args.track_workers)], o + '.log')  # fmt: skip
        return cell_name(r, s), time.time() - t1

    os.environ['CUDA_VISIBLE_DEVICES'] = ''  # the CPU steps never touch a GPU
    with ThreadPoolExecutor(args.cpu_jobs) as ex:
        for name, dt in ex.map(score, cells):
            print(f'scored {name}: {dt:.0f} s', flush=True)
    print(f'done: {len(cells)} cells in {(time.time() - t0) / 60:.1f} min -> {args.out}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
