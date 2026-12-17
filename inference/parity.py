"""Parity of the offline loop (pmm_infer, numpy + onnxruntime + MuJoCo CPU).

  python inference/parity.py                      # vs the browser port: inference/test/golden_web.npz
  python inference/parity.py --vectors DIR        # vs the training-side PyTorch run recorded at export time

Golden (default, shipped): demo/loco/test/golden.mjs ran the browser demo's own JavaScript (onnxruntime-web +
MuJoCo WASM 3.17.0, the page's seeded noise) headless in Node on a 7 s scripted input with all four characters; this
script runs the same input and seed offline and compares every character's qpos at every 60 Hz step.

Vectors (--vectors, check.json + check.bin written by the exporter next to the ONNX files): the PyTorch reference
recorded every network call, window, plan, reference and simulator step of a 7 s session; the checks below are the
browser port's own parity checks (demo/loco/test/parity.mjs in the original tree), stage by stage, then the whole
session free-running on the recorded noise.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pmm_infer.control import Gait, InputScript, TrajectoryController, command  # noqa: E402
from pmm_infer.core import LocoLoop, NormalSource, RecordedSource, read_bundle  # noqa: E402
from pmm_infer.models import load_export, read_bytes  # noqa: E402
from pmm_infer.session import Session  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
fails = 0


def check(label, err, tol, extra=''):
    global fails
    ok = err <= tol
    fails += not ok
    print(f'{"ok  " if ok else "FAIL"} {label:<44} max|err| {err:8.1e}  (tol {tol:.0e}){extra}')


def mx(a, b):
    return float(np.abs(np.asarray(a, np.float64) - np.asarray(b, np.float64)).max())


def free_run(meta, L, start, infer, mj, modes, script, noise, seconds):
    ses = Session(L, infer, start, show=modes, noise=noise, mujoco=mj)
    sc, n = InputScript(script), int(round(seconds * 60))
    out = np.zeros((n, len(modes), 76))
    for k in range(n):
        sc.due(k / 60)
        ses.tick({'stick': sc.stick, 'gait': sc.gait, 'facing': None})
        for i, c in enumerate(ses.rt.chars):
            out[k, i] = L.qpos(c.state)
    return out, ses


def report_run(label, modes, q, ref):
    print(f'{label}: root position |err| (m) per character {" / ".join(modes)}:')
    for t in (0.5, 1, 2, 3, 5, 7, 10):
        k = int(round(t * 60)) - 1
        if k < len(q):
            e = np.abs(q[k, :, :3] - ref[k, :, :3]).max(-1)
            print(f'  t = {t} s: ' + ' / '.join(f'{x:.1e}' for x in e))
    first = []
    for i in range(len(modes)):
        bad = np.nonzero(np.abs(q[:, i, :3] - ref[:, i, :3]).max(-1) > 0.01)[0]
        first.append('never' if not len(bad) else f'{(bad[0] + 1) / 60:.2f} s')
    print('  first step with |err| > 1 cm: ' + ' / '.join(first))
    return np.abs(q[..., :3] - ref[..., :3]).max(axis=(0, 2))


def golden(path):
    z = np.load(path, allow_pickle=False)
    modes, script = [str(m) for m in z['modes']], json.loads(str(z['script']))
    meta, L, start, infer, mj = load_export(physics=True)
    t0 = time.time()
    q, ses = free_run(
        meta,
        L,
        start,
        infer,
        mj,
        modes,
        script,
        NormalSource(int(z['seed']), meta['g']['J_bank'], meta['K'] + meta['F']),
        float(z['seconds']),
    )
    print(f'offline run: {len(q)} steps, 4 characters, {time.time() - t0:.1f} s wall')
    ref = z['qpos']
    e = report_run(
        'offline (numpy + onnxruntime + MuJoCo) vs browser port (onnxruntime-web + MuJoCo WASM)', modes, q, ref
    )
    kin = [i for i, m in enumerate(modes) if m in ('kinematic', 'base')]
    check('kinematic characters, root, whole run (m)', float(e[kin].max()), 1e-4)
    check('physics / wm characters, root, whole run (m)', float(np.delete(e, kin).max()), 2e-2)
    check('falls (offline vs browser)', float(len(ses.falls) != int(z['falls'])), 0)


def vectors(vdir):
    info = json.load(open(os.path.join(vdir, 'check.json')))
    a = read_bundle(read_bytes(os.path.join(vdir, 'check.bin')), info['layout'])
    meta, L, start, infer, mj = load_export(physics=True)
    modes, B, T = info['modes'], len(info['modes']), meta['K'] + meta['F']
    nd = len(a['detail_blocks'])
    noise0 = a['noise0'].reshape(4, -1, T)

    def bank_at(nb):
        bank = [x.copy() for x in noise0]
        for k in range(nb):
            bank = [np.concatenate([old[:, 3:], a['draws'][k, s].reshape(-1, 3)], 1) for s, old in enumerate(bank)]
        return bank

    # G
    gerr, gms = {'ours': 0.0, 'base': 0.0}, []
    for d in range(nd):
        bank = bank_at(a['detail_blocks'][d])
        for i in range(B):
            role = 'base' if modes[i] == 'base' else 'ours'
            J = meta['g']['J_base'] if role == 'base' else meta['g']['J']
            noise = np.stack([b[: J * 6].reshape(J, 6, T) for b in bank])
            t0 = time.time()
            x = infer.sample(role, a['g_past'][d, i, :J], a['g_traj_pose'][d, i], a['g_traj_trans'][d, i], noise)
            gms.append(1000 * (time.time() - t0))
            gerr[role] = max(gerr[role], mx(x, a['g_x'][d, i, :J].reshape(-1)))
    check('G ours (sampler, onnxruntime vs torch)', gerr['ours'], 2e-4)
    check('G baseline', gerr['base'], 2e-4, f'   {np.mean(gms):.1f} ms / call')

    # window, plan, stitch, reference (stub G = the recorded outputs)
    e3 = {'past': 0, 'tp': 0, 'tt': 0, 'planR': 0, 'planRoot': 0}
    eref = {}
    for d in range(nd):
        blk = int(a['detail_blocks'][d])
        feeds = []

        class Stub:
            def sample(self, role, past, tp, tt, noise, _d=d):
                i = len(feeds)
                feeds.append((past, tp, tt))
                J = meta['g']['J_base'] if role == 'base' else meta['g']['J']
                return a['g_x'][_d, i, :J].reshape(-1)

        zero = RecordedSource(np.zeros((4, meta['g']['J_bank'] * 6, T), np.float32), None)
        rt = LocoLoop(L, Stub(), modes, hop=3, blend=2, noise=zero)
        rt.noise_src = type(
            'Z', (), {'next': lambda self, h: [np.zeros(meta['g']['J_bank'] * 6 * h, np.float32)] * 4}
        )()
        rt.noise = bank_at(blk)
        for i in range(B):
            c = rt.chars[i]
            c.hist_R = np.array(a['p_hist_R'][d, i], np.float64)
            c.hist_root = np.array(a['p_hist_root'][d, i], np.float64)
            c.prev = (
                {
                    'R': np.array(a['p_prev_R'][d, i], np.float64),
                    'root': np.array(a['p_prev_root'][d, i], np.float64),
                    'n': 15,
                }
                if a['p_has_prev'][d, i]
                else None
            )
        rt.plan([(a['traj_xz'][blk, i], a['traj_q'][blk, i]) for i in range(B)])
        for i in range(B):
            J = meta['g']['J_base'] if modes[i] == 'base' else meta['g']['J']
            past, tp, tt = feeds[i]
            e3['past'] = max(e3['past'], mx(past, a['g_past'][d, i, :J]))
            e3['tp'] = max(e3['tp'], mx(tp, a['g_traj_pose'][d, i]))
            e3['tt'] = max(e3['tt'], mx(tt, a['g_traj_trans'][d, i]))
            c = rt.chars[i]
            e3['planR'] = max(e3['planR'], mx(c.prev['R'], a['p_plan_R'][d, i]))
            e3['planRoot'] = max(e3['planRoot'], mx(c.prev['root'], a['p_plan_root'][d, i]))
            for k in ('pos', 'rot', 'quat', 'q', 'v', 'w', 'qd'):
                eref[k] = max(eref.get(k, 0), mx(c.ref[k], a['ref_' + k][d, i]))
    check('window: past rows (6D + root)', e3['past'], 1e-5)
    check('window: traj_pose', e3['tp'], 1e-6)
    check('window: traj_trans', e3['tt'], 0)
    check('plan: rotations after the stitch', e3['planR'], 2e-5)
    check('plan: root after the stitch (m)', e3['planRoot'], 2e-5)
    for k, tol in {'pos': 2e-5, 'rot': 2e-5, 'quat': 1e-3, 'q': 2e-4, 'v': 2e-3, 'w': 2e-3, 'qd': 2e-2}.items():
        check(f'reference {k}', eref[k], tol)

    # one control step (recorded state, observation history, reference)
    e4 = dict.fromkeys(('goal', 'a', 'sp', 'qpos', 'qvel', 'read', 'wm'), 0.0)
    d0 = mj.MjData(L.m)
    for d in range(nd):
        refs = []
        for i in range(B):
            refs.append(
                {k: np.array(a['ref_' + k][d, i], np.float64) for k in ('pos', 'rot', 'quat', 'q', 'v', 'w', 'qd')}
            )
        for j in range(6):
            row = d * 6 + j
            for n, i in enumerate(info['pis']):
                s = {k: np.array(a['st_s_' + k][row, n], np.float64) for k in ('pos', 'rot', 'q', 'v', 'w', 'qd')}
                s['rot'] = s['rot'].reshape(3, 3)
                ref = refs[i]
                goal = L.goal(s, ref, j)
                e4['goal'] = max(e4['goal'], mx(goal, a['st_goal'][row, n]))
                act = infer.policy(a['st_obs'][row, n], a['st_goal'][row, n])
                e4['a'] = max(e4['a'], mx(act, a['st_a'][row, n]))
                e4['sp'] = max(e4['sp'], mx(L.setpoint(a['st_a'][row, n], ref, j + 1), a['st_a_sp'][row, n]))
                sp_rec = a['st_a_sp'][row, n].astype(np.float64)
                if modes[i] == 'physics':
                    mj.mj_resetData(L.m, d0)
                    d0.qpos[:] = a['st_qpos0'][row, n]
                    d0.qvel[:] = a['st_qvel0'][row, n]
                    d0.ctrl[:69] = (np.float32(L.scale * sp_rec) + L.q0).astype(np.float32)  # as torch: float32
                    for _ in range(4):
                        mj.mj_step(L.m, d0)
                    e4['qpos'] = max(e4['qpos'], mx(d0.qpos, a['st_qpos1'][row, n]))
                    e4['qvel'] = max(e4['qvel'], mx(d0.qvel, a['st_qvel1'][row, n]))
                    s1 = L.read(d0)
                    e4['read'] = max(
                        e4['read'],
                        mx(s1['rot'].reshape(-1), a['st_n_rot'][row, n].reshape(-1)),
                        mx(s1['w'], a['st_n_w'][row, n]),
                    )
                else:
                    rt = LocoLoop.__new__(LocoLoop)
                    rt.L, rt.infer = L, infer
                    s1 = rt.wm_step(s, sp_rec)
                    for k in ('pos', 'rot', 'q', 'v', 'w', 'qd'):
                        e4['wm'] = max(e4['wm'], mx(np.reshape(s1[k], -1), a['st_n_' + k][row, n].reshape(-1)))
    check('goal (153 x 10)', e4['goal'], 2e-4)
    check('pi (onnxruntime vs torch)', e4['a'], 1e-4)
    check('setpoint action', e4['sp'], 1e-5)
    check('MuJoCo: 4 substeps qpos (same ctrl)', e4['qpos'], 1e-12)
    check('MuJoCo: 4 substeps qvel', e4['qvel'], 1e-10)
    check('state read (rot, w world)', e4['read'], 1e-6)
    check('world model step (state)', e4['wm'], 2e-3)

    # the controller on the recorded roots
    sc, nT, gait, cerr = InputScript(info['script']), a['tick_qpos'].shape[0], Gait(), 0.0
    ctl = []
    for i in range(B):
        c, p = TrajectoryController(), a['tick_ctl'][0, i]
        c.reset([p[0], 0.0, p[2]], [math.sin(math.pi), 0.0, math.cos(math.pi)])
        ctl.append(c)
    for k in range(nT):
        sc.due(k / 60)
        cmd = command(sc.stick, sc.gait, None, gait)
        for i in range(B):
            q, p0 = a['tick_qpos'][k - 1, i] if k else None, a['tick_ctl'][0, i]
            ctl[i].control([q[1], 0.0, q[0]] if k else [p0[0], 0.0, p0[2]], cmd['direction'], cmd['vel'], 1 / 60)
            cerr = max(cerr, mx(ctl[i].pos[0] + ctl[i].dir[0] + ctl[i].vel[0], a['tick_ctl'][k, i]))
    check('controller on the recorded roots (7 s)', cerr, 1e-6)

    # the session free-running on the recorded noise and input
    src = RecordedSource(noise0, a['draws'].reshape(a['draws'].shape[0], 4, -1))
    q, _ = free_run(meta, L, start, infer, mj, modes, info['script'], src, nT / 60)
    report_run('free run vs PyTorch', modes, q, a['tick_qpos'])


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--golden', default=os.path.join(HERE, 'test', 'golden_web.npz'))
    ap.add_argument(
        '--vectors', default='', help="a directory with check.json + check.bin (the exporter's test vectors)"
    )
    args = ap.parse_args()
    if args.vectors:
        vectors(args.vectors)
    else:
        golden(args.golden)
    print(f'{fails} FAILED' if fails else 'all checks passed')
    sys.exit(1 if fails else 0)


if __name__ == '__main__':
    main()
