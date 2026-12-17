"""Offline PMM locomotion on the CPU: a route or a scripted joystick drives G, executed kinematically, through the
learned world model, or in MuJoCo; writes the motion (npz) and a BVH of the skinned character's skeleton.

  python inference/run.py --route inference/routes/fast.npz --mode mujoco --model ours --seconds 40 --out out/fast.npz
  python inference/run.py --input inference/inputs/stop_and_turn.json --mode wm --out out/stick_wm.npz
  python inference/run.py --script sharp --mode kinematic --model baseline --out out/sharp_base.npz

Modes (--mode):
  kinematic  G alone, autoregressive on its own stitched plans (no tracker, no simulator)
  wm         G + pi + W: the tracker pi follows G's plan, the learned world model W predicts the next state
  mujoco     G + pi + MuJoCo (CPU): the tracker executes G's plan in physics; G's history is the simulated character
Models (--model): ours = the generator trained in the loop with pi and W (the paper's model); baseline = the generator
trained alone on mocap (G_kin; kinematic only).

Inputs (one of):
  --route PATH    a 30 fps route (inference/routes/*.npz: xz, facing in leg units / rad; the paper's evaluation routes).
                  G is conditioned on the route relative to the character's actual position (--anchor world, the
                  default: it catches up with the route) or relative to the route's own pivot row at every block
                  (--anchor demo: as in training and the web demo; drift is not corrected). Routes recorded from the joystick
                  controller (sharp, random_s2000: cond_xz) give G the controller's prediction at every block.
  --input JSON    scripted joystick events: [{"t": 0, "stick": [0, 1], "gait": "walk"}, {"t": 3, "stick": [1, 0],
                  "gait": "run"}, {"t": 5, "facing": 90}, {"t": 8, "end": true}]   stick x = right, y = forward
                  (camera looking along -Z); gait walk | run | sprint; facing = BVH yaw in degrees (null = face the
                  movement)
  --script NAME   a built-in script: tour, walk, run, sprint, turns, stop, idle, sharp

The character starts standing at the origin facing -Z (BVH; MuJoCo: -x). Output: an npz at 60 Hz (frame 0 = the
start; body_pos / body_quat = the 24 bodies in MuJoCo's world, qpos, plan_qpos, joint_quat_bvh, root_pos_bvh, fell,
the input per frame) and a BVH next to it (75 joints, cm, Y up; --bvh to change the path, --no-bvh to skip).
View it with demo/viewer/ or turn it into a video with visualize/render.py.
"""

import argparse
import json
import math
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from pmm_infer.control import SCRIPTS, InputScript  # noqa: E402
from pmm_infer.core import NormalSource  # noqa: E402
from pmm_infer.models import EXPORT, RIG, load_export  # noqa: E402
from pmm_infer.rig import load_rig, write_bvh  # noqa: E402
from pmm_infer.rot import mats_to_quats  # noqa: E402
from pmm_infer.session import Session  # noqa: E402

MODES = {'kinematic': 'kinematic', 'kin': 'kinematic', 'wm': 'wm', 'mujoco': 'physics', 'physics': 'physics'}
START_YAW = math.pi  # the session's start facing (BVH yaw; -Z)


def yaw_quat(yaw):
    yaw = np.asarray(yaw, np.float64)
    z = np.zeros_like(yaw)
    return np.stack([np.cos(yaw / 2), z, np.sin(yaw / 2), z], -1).astype(np.float32)


class Route:
    """a route npz -> G's path condition per block (traj_xz relative to the pivot (45,2), traj_q (45,4))"""

    def __init__(self, path, leg, K, F, hop):
        z = np.load(path)
        self.name = os.path.splitext(os.path.basename(path))[0]
        self.F, self.hop = F, hop
        c, s = math.cos(START_YAW), math.sin(START_YAW)
        rot = lambda xz: np.stack([c * xz[..., 0] + s * xz[..., 1], -s * xz[..., 0] + c * xz[..., 1]], -1)  # noqa: E731
        self.xz = rot(np.asarray(z['xz'], np.float64) * leg)  # (N,2) BVH xz, relative to the start
        self.face = np.asarray(z['facing'], np.float64) + START_YAW
        self.speed = np.asarray(z['speed'], np.float64) * leg
        self.n_eval = int(z['n_eval'])
        self.cond_xz = self.cond_face = None
        if 'cond_xz' in z.files:  # recorded from the joystick controller: G sees the controller's prediction
            self.cond_xz = rot(np.asarray(z['cond_xz'], np.float64) * leg)
            self.cond_face = np.asarray(z['cond_facing'], np.float64) + START_YAW

    def cond(self, blk, pivot=None):
        """block blk's condition; pivot = the character's actual pivot (BVH xz) for --anchor world, else None (demo)"""
        r0 = min(self.hop * blk, len(self.xz) - 1)
        off = np.zeros(2) if pivot is None else self.xz[r0] - np.asarray(pivot)  # world: catch up with the route
        if self.cond_xz is not None and blk < len(self.cond_xz):
            return (self.cond_xz[blk] + off).astype(np.float32), yaw_quat(self.cond_face[blk])
        rows = np.minimum(self.hop * blk + np.arange(1, self.F + 1), len(self.xz) - 1)
        return (self.xz[rows] - self.xz[r0] + off).astype(np.float32), yaw_quat(self.face[rows])


def main(argv=None):
    ap = argparse.ArgumentParser(
        description=__doc__.split('\n')[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__.split('\n', 2)[2],
    )
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument('--route', help='route npz (inference/routes/)')
    src.add_argument('--input', help='scripted joystick events (JSON)')
    src.add_argument('--script', choices=sorted(SCRIPTS), help='built-in scripted input')
    ap.add_argument('--anchor', default='world', choices=('demo', 'world'),
                    help="routes: world (default) = relative to the character's actual pivot (it is asked to catch up); demo = "
                         "the route relative to its own pivot row, as in training and the web demo (drift is not corrected)")  # fmt: skip
    ap.add_argument('--mode', default='mujoco', choices=sorted(MODES))
    ap.add_argument('--model', default='ours', choices=('ours', 'baseline'))
    ap.add_argument('--seconds', type=float, default=0.0, help='0 = the whole route / script')
    ap.add_argument('--out', required=True, help='output .npz')
    ap.add_argument('--bvh', default='', help='BVH path (default: next to --out)')
    ap.add_argument('--no-bvh', action='store_true')
    ap.add_argument('--seed', type=int, default=0, help='the noise seed (the web demo uses 0)')
    ap.add_argument('--threads', type=int, default=4, help='onnxruntime threads')
    ap.add_argument('--export', default=EXPORT, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    mode = MODES[args.mode]
    if args.model == 'baseline':
        if mode != 'kinematic':
            ap.error('the baseline is a kinematic generator (G_kin, no tracker of its own): use --mode kinematic')
        mode = 'base'
    t_load = time.time()
    meta, L, start, infer, mj = load_export(args.export, physics=mode == 'physics', roles=('base',) if mode == 'base' else ('ours',),
                                            policy=mode in ('physics', 'wm'), wm=mode == 'wm', threads=args.threads)  # fmt: skip
    t_load = time.time() - t_load
    noise = NormalSource(args.seed, meta['g']['J_bank'], meta['K'] + meta['F'])
    ses = Session(L, infer, start, show=[mode], noise=noise, mujoco=mj)

    route = script = None
    if args.route:
        leg = float(
            np.linalg.norm(L.k_off[L.body_names.index('LeftLeg')])
            + np.linalg.norm(L.k_off[L.body_names.index('LeftFoot')])
        )
        route = Route(args.route, leg, meta['K'], meta['F'], ses.hop)
        seconds = args.seconds or route.n_eval / 30
        desc = {'route': route.name, 'anchor': args.anchor}
    else:
        events = json.load(open(args.input)) if args.input else SCRIPTS[args.script]
        script = InputScript(events, args.script or os.path.basename(args.input))
        seconds = args.seconds or script.end
        desc = {'script': args.script} if args.script else {'input': os.path.basename(args.input), 'events': events}
    n = int(round(seconds * 60))

    T = n + 1
    rec = {k: np.zeros((T, 76)) for k in ('qpos', 'plan_qpos')}
    rec_state, rec_plan = [], []
    fell, stick, setpoint, cmd_vel, gait = np.zeros(T, bool), np.zeros((T, 2)), np.zeros(T), np.zeros((T, 3)), []
    c = ses.rt.chars[0]
    rec['qpos'][0] = rec['plan_qpos'][0] = L.qpos(c.state)
    rec_state.append(c.state)
    rec_plan.append(c.state)
    gait.append('walk')
    blk, t0, g_ms = 0, time.time(), []
    for k in range(n):
        if script:
            script.due(k / 60)
            inp = {'stick': script.stick, 'gait': script.gait, 'facing': script.facing}
        else:
            inp = {'stick': [0.0, 0.0], 'gait': 'walk', 'facing': None}
        conds = None
        if ses.j == 0:
            if route:
                h = ses.rt.chars[0].hist_root[-1]  # the plan's pivot (G frame: BVH x, y, z)
                conds = [route.cond(blk, [h[0], h[2]] if args.anchor == 'world' else None)]
            blk += 1
            a = time.time()
        cmd = ses.tick(inp, conds)
        if cmd['planned']:
            g_ms.append(1000 * (time.time() - a))  # the planning tick: G + one control step
        c = ses.rt.chars[0]
        plan = L.ref_state(c.ref, ses.j_step + 1)
        rec['qpos'][k + 1] = L.qpos(c.state)
        rec['plan_qpos'][k + 1] = L.qpos(plan)
        rec_state.append(c.state)
        rec_plan.append(plan)
        fell[k + 1] = c.fell
        stick[k + 1], setpoint[k + 1], cmd_vel[k + 1] = inp['stick'], cmd['setpoint'], cmd['vel']
        gait.append(inp['gait'])
        if k % 600 == 599:
            print(f'  {(k + 1) / 60:.0f} s simulated, {time.time() - t0:.1f} s wall', flush=True)
    wall = time.time() - t0

    def bodies(states):
        P, R = zip(*[L.fk({**s, 'v': np.zeros(3), 'w': np.zeros(3), 'qd': np.zeros(L.NJ)})[:2] for s in states])
        return np.array(P, np.float32), mats_to_quats(np.array(R)).astype(np.float32)

    body_pos, body_quat = bodies(rec_state)
    plan_pos, plan_quat = bodies(rec_plan)
    jrot, jroot = zip(*[L.state_to_g(s['pos'], s['rot'], s['q']) for s in rec_state])
    out = dict(
        fps=np.float32(60), mode=args.mode, model=args.model, seed=args.seed, input=json.dumps(desc),
        body_names=np.array(L.body_names), qpos=rec['qpos'].astype(np.float32), plan_qpos=rec['plan_qpos'].astype(np.float32),
        body_pos=body_pos, body_quat=body_quat, plan_body_pos=plan_pos, plan_body_quat=plan_quat,
        joint_quat_bvh=mats_to_quats(np.array(jrot)).astype(np.float32), root_pos_bvh=np.array(jroot, np.float32),
        fell=fell, falls=np.array([f'{t:.2f}' for t, _ in ses.falls]), stick=stick.astype(np.float32), gait=np.array(gait),
        setpoint=setpoint.astype(np.float32), cmd_vel_bvh=cmd_vel.astype(np.float32),
    )  # fmt: skip
    if route:
        out['route_xz_bvh'] = route.xz[: n // 2 + 1].astype(np.float32)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f'{args.model} / {args.mode}: {n} steps ({seconds:.1f} s) in {wall:.1f} s wall (x{seconds / wall:.2f} real time; '
          f'load {t_load:.1f} s, planning tick {np.median(g_ms):.1f} ms), falls {len(ses.falls)} -> {args.out}')  # fmt: skip
    if not args.no_bvh:
        bvh = args.bvh or os.path.splitext(args.out)[0] + '.bvh'
        write_bvh(bvh, load_rig(RIG), body_pos.astype(np.float64), body_quat.astype(np.float64))
        print(f'BVH (75 joints, cm, Y up, 60 fps) -> {bvh}')


if __name__ == '__main__':
    main()
