"""One evaluation cell: a one-minute joystick route drives the generator G for 64 characters.

  python -m eval.rollout --ckpt checkpoints/pmm_seed0.pt --mode kin --div 8 --seed 0 \
      --route eval/routes/v1.npz --out results/eval/pmm_seed0/kin/v1_e0
  python -m eval.rollout --ckpt checkpoints/pmm_seed0.pt --mode physics --seed 0 \
      --route eval/routes/bench_s2000.npz --out results/eval/pmm_seed0/system/bench_s2000_e0

Modes:
  kin      G alone, autoregressive on its own plans (no tracker, no simulator): the "generator alone" table
  physics  the whole system: G plans, the tracking policy pi executes the plan in MuJoCo (MuJoCo Warp, GPU), G continues
           from the executed history: the "whole system" table

The control signal is a user command, not a clip's own future. A route file holds 60 s at 30 fps in leg units (scaled by
Geno's leg, thigh + shin) and, for joystick routes, the trajectory controller's prediction G is conditioned on every
0.1 s (cond_xz / cond_facing). Every character starts on a library walking frame (locomotion ranges) whose pelvis speed is
close to the route's v0, the route rotated onto its facing and moved onto its root. Block b (every `hop` plan frames)
conditions G on the route relative to the pivot; plans are stitched (hop 3, blend 2, continue) with noise shared across
blocks and executed at 60 Hz.

Writes <out>/closed_loop.npz and closed_loop.json. Per character (npz): qpos (60 Hz), fell_row (first fall, 30 fps route
row, -1 = none), f0 (library start frame), root0_xz (the start root, BVH xz), route_xz (the command, 30 fps rows),
win_path_cm (windowed path error), div_cm (with --div), lc_exec (16 joints of the executed body per 30 fps row, MuJoCo
world; read by the whole-system metrics).
"""

import argparse
import json
import os
import sys

import numpy as np
import torch

from eval._common import ASSETS, DEFAULT_LIB, load_ckpt
from pmm.data import clips as clip_lists
from pmm.character import geno
from pmm.generator import transforms
from pmm.bridge import Bridge
from pmm.data.gen_library import STRIDE, GLibrary
from pmm.generator.model import Generator, ddpm_sample, ddpm_schedule, fk_window, motion_rows
from pmm.physics.world_model import WorldModel
from pmm.physics.policy import Policy
from pmm.data.ref_library import PhysLibrary
from pmm.physics.rotations import axis_angle_to_mat, mat_to_axis_angle, mat_to_quat
from pmm.physics.sim_gpu import EnvCfg, TrackingSimEnv
from pmm.physics.task import GOAL_FRAME_DIM, OBS_DIM, XI_DIM, TaskCfg

LYING_Z = 0.25  # m: root (Hips) below this = lying (standing ~0.85, deep crouch ~0.45)
TILT_COS = 0.4  # pelvis z axis . world up below this (> 66 deg) = tipped over; a crouch keeps the pelvis upright
TOE_H = 0.035  # m: toe joint height counted as planted (screening value; the reported Sliding is eval.metrics.phys's)
# the 16 joints logged per 30 fps row for the whole-system metrics (fall rule: pelvis index 0, head index 9)
LC_JOINTS = (
    'Hips',
    'LeftUpLeg',
    'RightUpLeg',
    'LeftLeg',
    'RightLeg',
    'LeftFoot',
    'RightFoot',
    'LeftToeBase',
    'RightToeBase',
    'Head',
    'LeftArm',
    'RightArm',
    'LeftForeArm',
    'RightForeArm',
    'LeftHand',
    'RightHand',
)


def yaw_quat(yaw):
    """yaw about +Y (+Z = 0) -> wxyz"""
    return torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.zeros_like(yaw)], -1)


def wrap(a):
    return torch.atan2(torch.sin(a), torch.cos(a))


def walking_starts(plib, glib, tag, v0, K, rng, n, tol=0.15, turn_deg=15.0, fwd_deg=20.0):
    """n library frames inside the tag's ranges whose pelvis speed over the last 0.5 s is within tol of v0 (m/s), whose
    hip facing turned less than turn_deg over it, and whose travel direction is within fwd_deg of the hip facing
    (forward walking: the route starts with "walk forward")"""
    lo = STRIDE * K + 30
    cand = []
    for clip, a, b in clip_lists.ranges(tag):
        for name in (clip, clip + '_mirror'):
            c = plib.names.index(name)
            s0 = int(plib.starts[c])
            cand.append(np.arange(s0 + a + lo, s0 + min(b, int(plib.lengths[c]))))
    f = torch.as_tensor(np.concatenate(cand), device=glib.root.device)
    v = (glib.root[f, :][:, [0, 2]] - glib.root[f - 30][:, [0, 2]]).norm(dim=-1) / 0.5
    fwd = transforms.quat2mat(glib.traj_pose[f, 0])[..., :, 2]
    fwd0 = transforms.quat2mat(glib.traj_pose[f - 30, 0])[..., :, 2]
    face = torch.atan2(fwd[:, 0], fwd[:, 2])
    turn = wrap(face - torch.atan2(fwd0[:, 0], fwd0[:, 2])).abs()
    d = glib.root[f][:, [0, 2]] - glib.root[f - 30][:, [0, 2]]
    off = wrap(torch.atan2(d[:, 0], d[:, 1]) - face).abs()
    ok = ((v - v0).abs() < tol * v0) & (turn < np.radians(turn_deg)) & (off < np.radians(fwd_deg))
    f = f[ok].cpu().numpy()
    assert len(f) >= n, f'only {len(f)} walking starts near {v0:.2f} m/s'
    return np.sort(rng.choice(f, n, replace=False))


@torch.no_grad()
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ckpt', required=True, help='a PMM checkpoint (G, pi, W)')
    ap.add_argument('--lib', default=DEFAULT_LIB, help='the motion library (library.npz)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--assets', default=ASSETS)
    ap.add_argument('--route', required=True, help='route .npz (eval/routes/)')
    ap.add_argument('--envs', type=int, default=64)
    ap.add_argument('--seconds', type=float, default=0.0, help='0 = the whole route (n_eval frames)')
    ap.add_argument('--hop', type=int, default=3)
    ap.add_argument('--blend', type=int, default=2)
    ap.add_argument('--stitch', default='continue', choices=('snap', 'continue'))
    ap.add_argument('--share-noise', action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument('--tag', default='locomotion')
    ap.add_argument('--anchor', default='demo', choices=('demo', 'world'),
                    help="demo: route rows relative to the route's own pivot row, applied at the character (the "
                         "training convention); world: minus the actual simulated pivot")  # fmt: skip
    ap.add_argument('--mode', default='physics', choices=('physics', 'kin', 'wm'),
                    help='physics: G + pi + MuJoCo; kin: G alone on its own plans; wm: G + pi + the learned world model '
                         'in place of the simulator')  # fmt: skip
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument(
        '--div',
        type=int,
        default=0,
        help='Div: N samples of the same history and condition, independent '
        'noise, at every --div-every-th G call; mean pairwise distance of root-relative body positions over '
        'the generated frames (cm). 0 = off; the paper uses N = 8',
    )
    ap.add_argument('--div-every', type=int, default=10, help='G calls between Div draws (10 = every second)')
    args = ap.parse_args(argv)
    dev = 'cuda'
    torch.manual_seed(args.seed)
    ck = load_ckpt(args.ckpt, dev)
    cfg, gm = ck['cfg'], ck['g_meta']
    K, F, hop = gm['K'], gm['F'], args.hop
    plib = PhysLibrary(args.lib, dev)
    glib = GLibrary(args.lib, dev, K, F)
    glib.root_mean, glib.root_std = torch.tensor(gm['root_mean'], device=dev), torch.tensor(gm['root_std'], device=dev)
    tcfg = TaskCfg()
    env = TrackingSimEnv(plib, EnvCfg(num_envs=args.envs, reset_noise=False, compile=False), tcfg, dev, args.assets)
    env.eval_mode = True
    task, kin = env.task, env.kin
    pol = Policy(OBS_DIM * tcfg.history, GOAL_FRAME_DIM * tcfg.future, latent=cfg['latent']).to(dev)
    pol.load_state_dict(ck['policy'])
    G = Generator(motion_rows(ck['G_ema']), K, F, cfg['g_latent'], cfg['g_ff'], cfg['g_layers'], cfg['g_heads'],
                  cfg['g_dropout'])  # fmt: skip
    G.load_state_dict(ck['G_ema'])
    G = G.to(dev).eval()
    J = len(gm['bodies'])  # G's rows: J rotations, the root (a contact row in older layouts)
    glib.contact_row = G.njoints == J + 2
    sched = ddpm_schedule(4, dev)
    br = Bridge(geno.load_spec(os.path.join(args.assets, 'geno_build.json')), dev)

    # the route in metres for Geno, rotated / moved onto each character's start
    rz = np.load(args.route)
    off = np.load(args.lib)['offsets']  # (24,3) m, the symmetric skeleton
    leg = float(np.linalg.norm(off[geno.BODIES.index('LeftLeg')]) + np.linalg.norm(off[geno.BODIES.index('LeftFoot')]))
    n_eval = int(rz['n_eval']) if not args.seconds else int(args.seconds * 30)
    n_plan = n_eval // hop
    n_eval = n_plan * hop
    t_ = lambda x: torch.as_tensor(np.asarray(x, np.float32), device=dev)  # noqa: E731
    xz_r, face_r = t_(rz['xz'] * leg), t_(rz['facing'])
    v0 = float(rz['v0_leg']) * leg
    rng = np.random.default_rng(args.seed)
    f0 = torch.as_tensor(walking_starts(plib, glib, args.tag, v0, K, rng, args.envs), device=dev)
    clips = plib.clip_of(f0).cpu().numpy()
    fwd0 = transforms.quat2mat(glib.traj_pose[f0, 0])[..., :, 2]
    yaw0 = torch.atan2(fwd0[:, 0], fwd0[:, 2])  # (B,) BVH yaw of the start facing
    c, s = torch.cos(yaw0)[:, None], torch.sin(yaw0)[:, None]
    route_xz = torch.stack([c * xz_r[:, 0] + s * xz_r[:, 1], -s * xz_r[:, 0] + c * xz_r[:, 1]], -1)  # (B,N,2)
    route_xz = route_xz + glib.root[f0][:, None][..., [0, 2]]
    route_face = face_r[None] + yaw0[:, None]  # (B,N)
    route_q = yaw_quat(route_face)
    cond_xz = cond_face = None
    if 'cond_xz' in rz.files:  # a joystick route: G sees the trajectory controller's prediction
        assert json.loads(str(rz['segments']))['hop'] == hop and rz['cond_xz'].shape[1] == F
        cx = t_(rz['cond_xz'] * leg)[None]  # (1, blocks, F, 2) relative to the pivot
        c3, s3 = c[:, :, None], s[:, :, None]
        cond_xz = torch.stack([c3 * cx[..., 0] + s3 * cx[..., 1], -s3 * cx[..., 0] + c3 * cx[..., 1]], -1)
        cond_face = t_(rz['cond_facing'])[None] + yaw0[:, None, None]

    env.reset_envs(torch.arange(args.envs, device=dev), f0)
    env._finish_resets(torch.arange(args.envs, device=dev))
    if args.mode == 'wm':
        wm = WorldModel(task, task.state_features(env.state).shape[-1], XI_DIM).to(dev)
        wm.load_state_dict(ck['wm'])
    hist_R, hist_root = [], []
    for i in range(K - 1, -1, -1):
        ref = plib.frame(f0 - STRIDE * i)
        R, root = br.state_to_g(ref['pos'], ref['rot'], ref['q'])
        hist_R.append(R)
        hist_root.append(root)
    hist_R, hist_root = torch.stack(hist_R, 1), torch.stack(hist_root, 1)
    qpos_log, root_log, lc_exec = [], [], []
    lc_J = [geno.BODIES.index(n) for n in LC_JOINTS]
    prev = None
    bank = [torch.randn(args.envs, G.njoints, 6, n_plan * hop + K + F, device=dev) for _ in range(4)]
    alive = torch.ones(args.envs, dtype=torch.bool, device=dev)
    fell_row = torch.full((args.envs,), -1, dtype=torch.long, device=dev)
    obs_hist = env.obs_hist.clone()
    skel, div_log, div_alive = glib.skel(), [], []
    for blk in range(n_plan):
        # the window's history slots come from the library start (only `contact` there is read: G's history is the
        # executed one below); traj = route rows after the pivot
        idx = f0[:, None] + STRIDE * (torch.arange(K + F, device=dev) - (K - 1))
        w = glib.gather(idx)
        rows = hop * blk + torch.arange(-(K - 1), F + 1, device=dev).clamp_min(0)  # window frame i -> route row
        pivot_xz = hist_root[:, -1, [0, 2]]
        w['traj_xz'] = route_xz[:, rows].clone()
        if args.anchor == 'world':
            w['traj_xz'][:, K - 1] = pivot_xz
        w['traj_q'] = route_q[:, rows]
        if cond_xz is not None:  # the controller's prediction at this block, from the pivot row
            w['traj_xz'][:, K:] = w['traj_xz'][:, K - 1 : K] + cond_xz[:, blk]
            w['traj_q'] = w['traj_q'].clone()
            w['traj_q'][:, K:] = yaw_quat(cond_face[:, blk])
        w['rot'] = torch.cat([transforms.mat2quat(hist_R), w['rot'][:, K:]], 1)
        w['root'] = torch.cat([hist_root, w['root'][:, K:]], 1)
        n_seq = hop + tcfg.future // STRIDE + 3
        b = glib.featurize(glib.canon(w, torch.zeros(args.envs, device=dev)))
        nz = [bank[i][..., blk * hop : blk * hop + K + F] for i in range(4)] if args.share_noise else None
        x = ddpm_sample(G, b['cond'], K, K + F, sched, noises=nz).permute(0, 3, 1, 2)
        if args.div and blk % args.div_every == 0:  # Div: N more samples of this history and condition
            cN = {k: v.repeat_interleave(args.div, 0) for k, v in b['cond'].items()}
            P = fk_window(ddpm_sample(G, cN, K, K + F, sched)[..., K:], skel, glib.root_mean, glib.root_std)
            P = P.view(args.envs, args.div, F, -1, 3)  # (B,N,F,J,3) m, G's frame (distances only)
            iu = torch.triu_indices(args.div, args.div, 1, device=dev)
            rel = P - P[..., :1, :]  # root-relative
            div_log.append((rel[:, iu[0]] - rel[:, iu[1]]).norm(dim=-1).mean((1, 2, 3)))
            div_alive.append(alive.clone())
        seq = x[:, K - 1 : K - 1 + n_seq]
        R = transforms.repr6d2mat(seq[:, :, :J])
        root = seq[:, :, J, :3] * glib.root_std + glib.root_mean
        root = torch.cat([root[..., :1] + pivot_xz[:, None, :1], root[..., 1:2], root[..., 2:3] + pivot_xz[:, None, 1:]],
                         -1)  # fmt: skip
        if prev is not None and args.blend:
            R, root = R.clone(), root.clone()
            if args.stitch == 'continue':
                R[:, 0], root[:, 0] = prev[0][:, hop], prev[1][:, hop]
            for k in range(1, args.blend + 1):
                wk = k / (args.blend + 1)
                Ro, ro = prev[0][:, hop + k], prev[1][:, hop + k]
                R[:, k] = Ro @ axis_angle_to_mat(wk * mat_to_axis_angle(Ro.transpose(-1, -2) @ R[:, k]))
                root[:, k] = (1 - wk) * ro + wk * root[:, k]
        prev = (R, root)
        ref = br.plan_reference(R, root, STRIDE * hop + tcfg.future)
        for j in range(STRIDE * hop):
            if args.mode == 'kin':  # G's plan is the character: no tracker, no simulator
                s1 = {k: ref[k][:, j + 1] for k in ('pos', 'rot', 'q', 'v', 'w', 'qd')}
            else:
                st = env.state
                fut = {k: v[:, j + 1 : j + 1 + tcfg.future] for k, v in ref.items()}
                a = pol(obs_hist.flatten(1), task.goal(st, fut))
                if (
                    args.mode == 'wm'
                ):  # as in training's imagination: setpoints relative to the reference, xi of the env
                    s1 = wm.step(st, task.setpoint_action(a, ref['q'][:, j + 1]), env.xi)
                else:
                    env.sim.data.ctrl[:] = env.action_scale * task.setpoint_action(a, ref['q'][:, j + 1]) + task.q0
                    for _ in range(env.decimation):
                        env.sim.step()
                    s1 = env.read_state()
                obs_hist = torch.cat([obs_hist[:, 1:], task.obs_clean(s1, a).unsqueeze(1)], 1)
                env.state = s1
            P = kin.forward(s1['pos'], s1['rot'], s1['q'], s1['v'], s1['w'], s1['qd'])[0]
            ok = (s1['pos'][:, 2] > LYING_Z) & (s1['rot'][:, 2, 2] > TILT_COS)
            fell_row = torch.where(alive & ~ok, torch.full_like(fell_row, hop * blk + (j + 1) // STRIDE), fell_row)
            alive &= ok
            qpos_log.append(torch.cat([s1['pos'], mat_to_quat(s1['rot']), s1['q']], -1))
            if j % STRIDE == STRIDE - 1:  # a 30 fps frame = route row hop * blk + (j + 1) // STRIDE
                Rg, rg = br.state_to_g(s1['pos'], s1['rot'], s1['q'])
                hist_R = torch.cat([hist_R[:, 1:], Rg[:, None]], 1)
                hist_root = torch.cat([hist_root[:, 1:], rg[:, None]], 1)
                root_log.append(rg[:, [0, 2]])
                lc_exec.append(P[:, lc_J].clone())  # executed, MuJoCo world
        if blk % 50 == 0:
            print(f'  block {blk + 1}/{n_plan}: alive {alive.float().mean():.2f}', flush=True)

    # against the command, rows 1 .. n_eval
    rx = torch.stack(root_log, 1)  # (B,n_eval,2) BVH xz
    root0 = glib.root[f0][:, None][..., [0, 2]]
    rx0 = torch.cat([root0, rx], 1)
    # Path: per 10-row (0.33 s) window, actual displacement vs commanded displacement (independent of accumulated drift)
    ends = torch.arange(10, n_eval + 1, 10, device=dev)
    cmd0 = route_xz[:, : n_eval + 1]
    win = ((rx0[:, ends] - rx0[:, ends - 10]) - (cmd0[:, ends] - cmd0[:, ends - 10])).norm(dim=-1)  # (B,W)
    qpos = torch.stack(qpos_log, 1).cpu().numpy()
    al = alive.cpu().numpy()
    a = alive
    m = lambda x: float(x[a].nanmean()) if a.any() else None  # noqa: E731
    div_res, div_char = {}, {}
    if div_log:  # over the characters alive at each draw
        dv, am = torch.stack(div_log, 1), torch.stack(div_alive, 1)
        div_res = dict(div_n=args.div, div_every=args.div_every, div_cm=float(100 * dv[am].mean()))
        # per character: its draws while alive (kin mode: every character is alive at every draw)
        div_char = dict(div_cm=(100 * torch.where(am, dv, torch.nan).nanmean(1)).cpu().numpy())
    res = dict(ckpt=os.path.basename(args.ckpt), route=os.path.basename(args.route), mode=args.mode, seed=args.seed,
               envs=args.envs, seconds=n_eval / 30, hop=hop, blend=args.blend, stitch=args.stitch,
               share_noise=args.share_noise, anchor=args.anchor, leg_m=leg, v0_mps=v0,
               n_fell=int((~a).sum().item()), win_path_cm=m(100 * win.mean(1)), **div_res)  # fmt: skip
    os.makedirs(args.out, exist_ok=True)
    np.savez(os.path.join(args.out, 'closed_loop.npz'), qpos=qpos, alive=al, clips=clips, f0=f0.cpu().numpy(),
             root0_xz=root0[:, 0].cpu().numpy(), fps=np.float32(geno.CTRL_HZ), fell_row=fell_row.cpu().numpy(),
             route_xz=route_xz[:, : n_eval + 1].cpu().numpy(), win_path_cm=(100 * win.mean(1)).cpu().numpy(),
             lc_exec=torch.stack(lc_exec, 1).cpu().numpy(), lc_names=np.array(LC_JOINTS), **div_char)  # fmt: skip
    with open(os.path.join(args.out, 'closed_loop.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps(res, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
