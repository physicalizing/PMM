"""Print the two evaluation rows of one checkpoint from its evaluated cells, in the paper's rounding.

  python -m eval.summarize --results results/eval/pmm_seed0
  python -m eval.summarize --results results/eval/pmm_seed0 --json results/eval/pmm_seed0/summary.json

Expects <results>/kin/<route>_e<seed>/ (python -m eval.eval_kinematic) and/or <results>/system/<route>_e<seed>/
(python -m eval.eval_system). Each cell value is the mean over its 64 characters; a row is the plain mean of its cells (12
kinematic cells, 9 system cells). With eval/reference/paper_cells.json present, the values of the paper's own cells for
the released checkpoint are printed below yours, with the relative difference per metric over the cells you have
(the kinematic rollout is deterministic; MuJoCo cells differ by about 0.1-1 % in a cell mean on a rerun).

Generator alone ("Ours, kinematic"):
  Path    windowed path error (cm), closed_loop.json win_path_cm
  F_res   residual force (% body weight), phys_metrics.json f_res_pct
  Fall    falls per minute of the independent tracker, with resets, track_ind.json falls_per_min
  Err     its root-relative error before the first fall (cm), track_ind.json track_local_first_cm
  Sliding foot sliding (cm/s), phys_metrics.json skate_cms
  Pen     share of frames > 2 cm below ground (%), 100 x phys_metrics.json pen2_frac
  Energy  kinetic energy (J/kg), phys_metrics.json energy_jkg
  Div     diversity (cm), closed_loop.json div_cm
Whole system on the benchmark routes ("Ours"): eval.metrics.task
  Fall /min, Deliv. %, Cover. %, Path cm, Dist. in statures l, Latency s
"""

import argparse
import json
import os
import sys

import numpy as np

from eval._common import EVAL_DIR, EVAL_SEEDS, KIN_ROUTES, SYS_ROUTES, cell_name
from eval.metrics import task

# (column, unit, decimals, scale)
KIN_COLS = (('Path', 'cm', 1, 1), ('F_res', '%BW', 1, 1), ('Fall', '/min', 2, 1), ('Err', 'cm', 2, 1),
            ('Sliding', 'cm/s', 0, 1), ('Pen', '%', 1, 1), ('Energy', 'J/kg', 1, 1), ('Div', 'cm', 2, 1))  # fmt: skip
SYS_COLS = (('Fall', '/min', 3, 1), ('Deliv.', '%', 1, 100), ('Cover.', '%', 1, 100), ('Path', 'cm', 1, 1),
            ('Dist.', 'l', 2, 1), ('Latency', 's', 3, 1))  # fmt: skip
SYS_KEY = dict(
    zip([c[0] for c in SYS_COLS], task.KEYS)
)  # Fall fall, Deliv. t1_A_wu, Cover. t4_A, Path win_cm_geno, ...


def kin_cell(d):
    cj = json.load(open(os.path.join(d, 'closed_loop.json')))
    pj = json.load(open(os.path.join(d, 'phys_metrics.json')))
    tj = json.load(open(os.path.join(d, 'track_ind.json')))
    return {'Path': cj['win_path_cm'], 'F_res': pj['f_res_pct'], 'Fall': tj['falls_per_min'],
            'Err': tj['track_local_first_cm'], 'Sliding': pj['skate_cms'], 'Pen': 100 * pj['pen2_frac'],
            'Energy': pj['energy_jkg'], 'Div': cj['div_cm']}  # fmt: skip


def sys_cell(d, lib_root):
    p = os.path.join(d, 'task_metrics.json')
    if os.path.isfile(p):
        tm = json.load(open(p))
        return {c: tm[k] for c, k in SYS_KEY.items()}
    z = np.load(os.path.join(d, 'closed_loop.npz'))
    if 'root0_xz' in z.files:
        root0 = z['root0_xz']
    else:  # cells without the start roots: the library root at each character's start frame
        assert lib_root is not None, f'{d}: no root0_xz in closed_loop.npz; pass --lib'
        root0 = lib_root[z['f0']][:, [0, 2]]
    rows = task.cell_rows(z, root0)
    return {c: task.cell_value(rows, k) for c, k in SYS_KEY.items()}


def read_table(d, routes, reader):
    cells = {}
    for s in EVAL_SEEDS:
        for r in routes:
            c = os.path.join(d, cell_name(r, s))
            if os.path.isfile(os.path.join(c, 'closed_loop.json')) or os.path.isfile(
                os.path.join(c, 'closed_loop.npz')
            ):
                cells[cell_name(r, s)] = reader(c)
    return cells


def mean_of(cells, cols):
    return {c: float(np.mean([v[c] for v in cells.values()])) for c, *_ in cols}


def fmt_row(name, vals, cols, width=9):
    return f'{name:<18}' + ''.join(f'{format(vals[c] * sc, f".{dec}f"):>{width}}' for c, _, dec, sc in cols)


def table(title, cells, cols, ref, n_expect):
    print(f'\n== {title}: {len(cells)}/{n_expect} cells')
    print(f'{"":<18}' + ''.join(f'{c:>9}' for c, *_ in cols))
    print(f'{"":<18}' + ''.join(f'{u:>9}' for _, u, *_ in cols))
    row = mean_of(cells, cols)
    print(fmt_row('yours', row, cols))
    out = dict(row=row, cells=cells)
    if ref:
        theirs = mean_of({k: ref[k] for k in cells}, cols)
        print(fmt_row('paper cells', theirs, cols))
        rel = {c: (row[c] - theirs[c]) / abs(theirs[c]) * 100 if theirs[c] else 0.0 for c, *_ in cols}
        print(f'{"difference":<18}' + ''.join(f'{rel[c]:>8.2f}%' for c, *_ in cols))
        out.update(paper=theirs, rel_diff_pct=rel)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--results', default='results/eval/pmm_seed0', help='dir holding kin/ and system/')
    ap.add_argument('--lib', default='', help='library.npz, only for system cells without root0_xz')
    ap.add_argument(
        '--reference',
        default=os.path.join(EVAL_DIR, 'reference', 'paper_cells.json'),
        help="the paper's cell values for the released checkpoint ('' = none)",
    )
    ap.add_argument('--json', default='', help='write every value to this file')
    args = ap.parse_args(argv)
    ref = json.load(open(args.reference)) if args.reference and os.path.isfile(args.reference) else {}
    lib_root = np.load(args.lib)['root'] if args.lib else None
    kin = read_table(os.path.join(args.results, 'kin'), KIN_ROUTES, kin_cell)
    sys_ = read_table(os.path.join(args.results, 'system'), SYS_ROUTES, lambda d: sys_cell(d, lib_root))
    out = {}
    if kin:
        out['kinematic'] = table('Generator alone (Ours, kinematic)', kin, KIN_COLS, ref.get('kinematic'), 12)
    if sys_:
        out['system'] = table('Whole system on the benchmark routes (Ours)', sys_, SYS_COLS, ref.get('system'), 9)
    if not out:
        print(f'no evaluated cells under {args.results}')
        return 1
    if args.json:
        with open(args.json, 'w') as fh:
            json.dump(out, fh, indent=1)
    return 0


if __name__ == '__main__':
    sys.exit(main())
