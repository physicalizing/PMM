"""PMM training: the generator G, the tracker pi and the world model W trained together in one loop.

  python train.py --lib data/library.npz --out runs/pmm_seed0 --seed 0                  # the paper model (defaults)
  python train.py --lib data/library.npz --out runs/tracker_ind --seed 100 --tracker-only true   # the independent tracker
  python train.py --lib data/library.npz --out runs/smoke --num-envs 128 --iterations 200 --pi-batch 128 \\
      --wm-batch 128 --g-batch 64 --g-obj2-batch 16 --warmup-steps 24 --log-every 10 --compile false \\
      --pi-plan-start 50 --g-lambda-start 50 --g-lambda-ramp 100                         # smoke: every term early

Where things live: G in pmm/generator/model.py, pi and its critic in pmm/physics/policy.py, W in
pmm/physics/world_model.py, the tracking MDP in pmm/physics/task.py, the simulator in pmm/physics/sim_gpu.py, the
data in pmm/data/ and G's motion -> pi's reference in pmm/bridge.py.

Every iteration (Trainer.run):
  1. collect (Trainer.collect): pi drives num_envs Geno ragdolls in MuJoCo Warp at 60 Hz. Three quarters track library
     clips; the last quarter (sim_plan_frac) runs the DEPLOY LOOP (Trainer.deploy_reference / Trainer.replan): G_ema
     replans every 0.1 s from the character's last K simulated frames and a user command (random routes or random stick
     input through the demo's trajectory controller), and pi tracks the plan, exactly as at run time. Transitions go to
     the replay buffer.
  2. W (Trainer.update_wm): k-step autoregressive prediction loss on replay windows.
  3. pi (Trainer.update_policy): back-propagation through time in the frozen W (Trainer.rollout), maximising the
     tracking return + a critic bootstrap; pi_plan_frac of the imagined batch tracks G_ema's plans (Trainer.plan_starts)
     instead of library clips. The critic fits lambda-returns of the same rollouts (Trainer.update_critic).
  4. G (Trainer.update_g), g_steps updates of
       pose objective: G's DDPM-4 x0 denoising loss stack on windows whose history is mocap or, for g_phys_frac of the
         batch, PHYSICAL HISTORIES (Trainer.g_windows / Trainer.sim_history_window): the last K simulated states of pi
         tracking a clip, with that clip's captured future as the target, inertialised onto the simulated pivot
         (Trainer.inertialise) and the path condition relative to the clip, as at run time;
       + lambda x ROUND TRIP (Trainer.g_objective2): a full 4-step sample of G from a physical history becomes a 60 Hz
         reference (pmm/bridge.py) that pi tracks for g_h steps inside the frozen W from the same physical state; the
         loss is the tracking-return shortfall in excess of the captured future's own, max(0, J(data) - J(G)), with
         gradients into G only (through W and pi). Its gradient is scaled to g_lambda x the pose objective's gradient
         norm (ramped over g_lambda_start .. + g_lambda_ramp iterations) and loses any component against the pose
         objective's gradient (projection), so to first order it never raises the pose loss.
Writes log.jsonl, last.pt (every ckpt_every iterations; --resume true continues from it), ckpt_<it>.pt (every
keep_every) and samples/it_<it>.npz (kinematic G rollouts on library paths, every sample_every).
"""

import argparse
import copy
import dataclasses
import json
import math
import os
import sys
import time

import numpy as np
import torch

from pmm.character import geno

from pmm.physics import layers

from pmm.generator import transforms
from pmm.bridge import Bridge
from pmm.data.gen_library import STRIDE, GLibrary
from pmm.generator.model import (
    Generator,
    ddpm_forward,
    ddpm_sample,
    ddpm_sample_last_grad,
    ddpm_schedule,
    generator_losses,
    motion_rows,
)
from pmm.physics.layers import run_mlp
from pmm.physics.world_model import WorldModel, apply_delta_c, state_delta_c, state_error
from pmm.physics.policy import Critic, Policy
from pmm.data.ref_library import PhysLibrary
from pmm.physics.replay import ReplayBuffer
from pmm.data.routes import random_routes, route_predictions, stick_routes, yaw_quat
from pmm.physics.rotations import axis_angle_to_mat, mat_to_axis_angle
from pmm.physics.sim_gpu import EnvCfg, TrackingSimEnv
from pmm.physics.task import GOAL_FRAME_DIM, OBS_DIM, SDIM, XI_DIM, TaskCfg, flat_to_state, state_to_flat

ASSETS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'assets')
TOE_H = 0.06  # m: a toe under this height counts as planted for the samples' skate metric


@dataclasses.dataclass
class Cfg:
    """Defaults = the paper model. Every field is a command-line flag (--num-envs, --g-lambda, ...)."""

    lib: str = ''
    out: str = ''
    assets: str = ASSETS
    seed: int = 0
    # the independent tracker pi_ind (the judge of the evaluation): pi and W trained on library clips only, G never
    # updated and never executed (sets g_steps = 0, pi_plan_frac = 0, sim_plan_frac = 0, g_lambda = 0)
    tracker_only: bool = False
    # ---- physics: simulator, replay, W, pi, critic
    num_envs: int = 4096
    buffer_steps: int = 500
    iterations: int = 200_000
    utd: float = 0.4  # model updates per iteration
    warmup_steps: int = 64
    k: int = 8  # W's training window (steps)
    wm_batch: int = 2048
    wm_batches: int = 10
    horizon: int = 32  # pi's imagined rollout (steps)
    pi_batch: int = 2048
    # share of pi's imagined batch that tracks G_ema's plans (as deployed, scored against the plan) instead of library
    # clips; from pi_plan_start on (G's plans are noise before; also sim_plan_frac)
    pi_plan_frac: float = 0.25
    pi_plan_start: int = 10_000
    # the deploy loop: this share of the simulated characters (the last envs) follows G_ema's plans as deployed --
    # replan every plan_hop plan frames from the last K simulated frames and a command, stitch over plan_blend frames;
    # half the commands are random routes (stop / walk / jog / run / sprint, turns), half random stick input through the
    # demo's trajectory controller, whose per-block prediction G sees as in the demo (pmm/data/routes.py). These envs start
    # on g_tag frames; pi's library imagination and G's physical windows skip them, pi_plan_frac and W use them
    sim_plan_frac: float = 0.25
    plan_hop: int = 3
    plan_blend: int = 2
    gamma: float = 0.99
    lam: float = 0.95
    lr: float = 2e-4
    lr_final_frac: float = 0.03
    lr_decay_iters: int = 250_000
    critic_epochs: int = 5
    critic_minibatches: int = 4
    action_noise: float = 0.1
    collect_det_frac: float = 0.25  # share of envs that collect without action noise (as deployed)
    pi_clip: float = 0.03125  # pi's gradient-norm clip
    # the critic's targets and bootstrap are clamped to +-max_step_reward / (1 - gamma), the reachable range; W's q / qd
    # error weights come from joint error propagation (clipped to [1 / c, c], mean 1)
    wm_joint_weight_clip: float = 4.0
    softmax_cap: float = 50.0  # cap of the low-return reset-sampling softmax
    latent: int = 128  # pi's latent size
    amp: bool = True
    tf32: bool = True
    compile: bool = True
    # ---- generator G (transformer diffusion model, DDPM-4 x0; pmm/generator/model.py)
    K: int = 10  # history frames (30 fps)
    F: int = 45  # future frames (30 fps)
    g_latent: int = 256
    g_ff: int = 1024
    g_layers: int = 4
    g_heads: int = 4
    g_dropout: float = 0.2
    g_contact_w: float = 0.0  # foot-contact term of the pose objective: off (the physics loop keeps the feet planted)
    # m added to the root height of the physical histories (not their targets): the soft contact sinks simulated feet
    # ~2.4 mm, and without the lift G learns a floor that much lower
    g_phys_lift: float = 0.0024
    g_batch: int = 512
    g_steps: int = 4  # G updates per model update
    g_phys_frac: float = 0.25  # share of the pose objective's batch with physical histories
    g_tag: str = 'locomotion'  # G's windows only inside this pmm/data/clips.py tag ('all' = every clip)
    g_obj2_batch: int = 128  # round-trip windows per G update
    g_h: int = 20  # imagined 60 Hz steps per round trip (~ one hop of 10 plan frames)
    # the round trip's weight as a target ratio |grad round trip| / |grad pose| on G's parameters (EMA of the measured
    # norms), 0 before g_lambda_start, then a linear ramp over g_lambda_ramp iterations. 0 = no round trip
    g_lambda: float = 1.0
    g_lambda_start: int = 10_000
    g_lambda_ramp: int = 30_000
    g_inertia: int = 12  # plan frames (0.4 s) over which a physical window's pivot offset to the mocap future decays
    g_lr: float = 1e-4
    g_lr_min_ratio: float = 0.1
    g_wd: float = 0.005
    g_ema: float = 0.995
    # ---- bookkeeping
    log_every: int = 100
    ckpt_every: int = 4000
    keep_every: int = 10000
    sample_every: int = 20000
    wall_hours: float = 1e9
    resume: bool = False

    def __post_init__(self):
        if self.tracker_only:
            self.g_steps, self.pi_plan_frac, self.sim_plan_frac, self.g_lambda = 0, 0.0, 0.0, 0.0


def lr_at(cfg, it):
    if it >= cfg.lr_decay_iters:
        return cfg.lr * cfg.lr_final_frac
    c = 0.5 * (1 + math.cos(math.pi * it / cfg.lr_decay_iters))
    return cfg.lr * (cfg.lr_final_frac + (1 - cfg.lr_final_frac) * c)


def zero_if_nonfinite(params, gnorm):
    ok = torch.isfinite(gnorm)
    for p in params:
        if p.grad is not None:
            p.grad.copy_(torch.where(ok, p.grad, torch.zeros_like(p.grad)))


def joint_error_weights(m, joint_ids, tracked_bodies):
    """joint error propagation on the Geno MJCF at qpos0 (the mean pose): per hinge, the sum over the tracked bodies in
    its subtree of |axis x (body - anchor)|^2 + 1 -> (len(joint_ids),) mean-1 weights"""
    import mujoco

    d = mujoco.MjData(m)
    mujoco.mj_kinematics(m, d)
    trk = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in tracked_bodies]
    out = []
    for j in joint_ids:
        b = m.jnt_bodyid[j]
        sub = {b}
        for k in range(b + 1, m.nbody):
            if m.body_parentid[k] in sub:
                sub.add(k)
        ks = [k for k in trk if k in sub]
        p, a = d.xanchor[j], d.xaxis[j]
        lever = np.linalg.norm(np.cross(a, d.xpos[ks] - p), axis=1) if ks else np.zeros(0)
        out.append((lever**2).sum() + len(ks))
    w = np.array(out) + 1e-3
    return w / w.mean()


# ---- G's kinematic sample rollouts (logged every sample_every iterations)
def sample_starts(lib, n, chunks, hop, seed):
    """n fixed library starts (60 fps index) with room for K + chunks * hop + F frames at 30 fps in one clip"""
    need = (lib.K + chunks * hop + lib.F) * STRIDE
    rng = np.random.default_rng(seed)
    clips = [c for c in rng.permutation(len(lib.clip_lengths)) if lib.clip_lengths[c] > need][:n]
    return [int(lib.clip_starts[c] + rng.integers(lib.clip_lengths[c] - need)) for c in clips]


@torch.no_grad()
def kinematic_rollout(model, lib, sched, starts, chunks, hop):
    """G alone, autoregressive on the ground-truth path -> gen / gt rot (S,T,24,4) wxyz, root (S,T,3) m"""
    K, F, dev = lib.K, lib.F, lib.device
    T = K + chunks * hop
    idx = torch.tensor(starts, device=dev)[:, None] + STRIDE * torch.arange(T + F, device=dev)
    gt_rot, gt_root = lib.rot[idx], lib.root[idx]  # world frame, no augmentation
    traj_q, traj_w = lib.traj_pose[idx, 0], lib.traj_xz[1][idx]
    rot, root = [gt_rot[:, :K]], [gt_root[:, :K]]
    for c in range(chunks):
        h_rot, h_root = torch.cat(rot, 1)[:, -K:], torch.cat(root, 1)[:, -K:].clone()
        pivot = h_root[:, -1:, [0, 2]]
        h_root[..., [0, 2]] -= pivot
        f0 = c * hop + K  # first future frame (index into the window)
        raw = dict(rot=torch.cat([h_rot, h_rot[:, -1:].expand(-1, F, -1, -1)], 1),
                   root_pos=torch.cat([h_root, h_root[:, -1:].expand(-1, F, -1)], 1),
                   contact=torch.zeros(len(starts), K + F, 2, device=dev),
                   traj_quat=traj_q[:, f0 : f0 + F], traj_xz=traj_w[:, f0 : f0 + F] - pivot)  # fmt: skip
        x = ddpm_sample(model, lib.featurize(raw)['cond'], K, K + F, sched)
        fut, J = x[..., K : K + hop].permute(0, 3, 1, 2), len(lib.bodies)
        rot.append(transforms.repr6d2quat(fut[:, :, :J]))
        r = fut[:, :, J, :3] * lib.root_std + lib.root_mean
        r[..., [0, 2]] += pivot
        root.append(r)
    return torch.cat(rot, 1), torch.cat(root, 1), gt_rot[:, :T], gt_root[:, :T]


def motion_metrics(lib, rot, root, gt_root):
    """traj_err_m: mean root xz distance to the ground truth; skate_mps: mean horizontal toe speed under TOE_H"""
    pos = transforms.neural_FK(transforms.quat2repr6d(rot), lib.offsets, root, lib.parents.tolist())
    toes = pos[:, :, lib.toes]  # (S,T,2,3)
    v = (toes[:, 1:, :, [0, 2]] - toes[:, :-1, :, [0, 2]]).norm(dim=-1) * (60.0 / STRIDE)
    low = toes[:, 1:, :, 1] < TOE_H
    skate = float(v[low].mean()) if low.any() else 0.0
    return dict(traj_err_m=float((root[..., [0, 2]] - gt_root[..., [0, 2]]).norm(dim=-1).mean()), skate_mps=skate)


class Trainer:
    def __init__(self, cfg: Cfg, device='cuda'):
        self.cfg, self.device = cfg, device
        torch.manual_seed(cfg.seed)
        if cfg.tf32:
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        layers.AMP['enabled'] = cfg.amp
        # task.analytics is compiled per batch size and sees several input variants: raise dynamo's recompile limit
        # (at the default 8 it falls back to eager)
        for k in ('recompile_limit', 'cache_size_limit'):
            if hasattr(torch._dynamo.config, k):
                setattr(torch._dynamo.config, k, 64)
        # ---- physics
        self.plib = PhysLibrary(cfg.lib, device)
        self.tcfg = TaskCfg()
        self.env = TrackingSimEnv(self.plib, EnvCfg(num_envs=cfg.num_envs, compile=cfg.compile, softmax_cap=cfg.softmax_cap),
                                  self.tcfg, device, cfg.assets, gamma=cfg.gamma)  # fmt: skip
        self.task = self.env.task
        self.task.compile_sizes |= {cfg.wm_batch, cfg.pi_batch, cfg.g_obj2_batch} if cfg.compile else set()
        s = self.env.reset()
        self.feat_dim = self.task.state_features(s).shape[-1]
        self.wm = WorldModel(self.task, self.feat_dim, XI_DIM).to(device)
        self.policy = Policy(OBS_DIM * self.tcfg.history, GOAL_FRAME_DIM * self.tcfg.future, latent=cfg.latent).to(
            device
        )
        self.critic = Critic(self.feat_dim + GOAL_FRAME_DIM * self.tcfg.future + XI_DIM + 1).to(device)
        self.opt_wm = torch.optim.Adam(self.wm.net.parameters(), lr=cfg.lr, fused=True)
        self.opt_pi = torch.optim.Adam(list(self.policy.encoder.parameters()) + list(self.policy.decoder.parameters()),
                                       lr=cfg.lr, betas=(0.9, 0.95), fused=True)  # fmt: skip
        self.opt_v = torch.optim.Adam(self.critic.net.parameters(), lr=cfg.lr, fused=True)
        self.buf = ReplayBuffer(cfg.num_envs, cfg.buffer_steps, XI_DIM, device, policy_actions=True)
        n_plan = int(round(cfg.sim_plan_frac * cfg.num_envs))
        self.n_lib = cfg.num_envs - n_plan
        self.pe = torch.arange(self.n_lib, cfg.num_envs, device=device)  # deploy-loop envs
        self.pe_hist = torch.zeros(
            STRIDE * (cfg.K - 1) + 1, n_plan, SDIM, device=device
        )  # their last states, oldest first
        self.pe_on = torch.zeros(n_plan, dtype=torch.bool, device=device)  # following plans (until the episode resets)
        self.pe_ref = self.pe_prev = None
        self.pe_j = 0
        self.pe_route = torch.zeros(n_plan, dtype=torch.long, device=device)  # the command: route, row, start yaw
        self.pe_row = torch.zeros(n_plan, dtype=torch.long, device=device)
        self.pe_yaw = torch.zeros(n_plan, device=device)
        self.vmax = self.tcfg.max_step_reward / (1 - cfg.gamma)  # the critic's reachable range
        self.wm_err_w = self._wm_error_weights()
        self.g_ratio_ema = None  # EMA of |grad pose| / |grad round trip|
        self.sim_terms, self.n_sim = {}, 0
        self._wm_loss = torch.compile(self.wm_window_loss, dynamic=False) if cfg.compile else self.wm_window_loss
        # ---- generator
        self.glib = GLibrary(cfg.lib, device, cfg.K, cfg.F)
        assert self.glib.names == self.plib.names and len(self.glib.rot) == self.plib.num_frames
        if cfg.g_tag != 'all':
            self.glib.restrict(cfg.g_tag)
        self.glib.fit_root_stats(seed=cfg.seed)
        if n_plan:  # the deploy loop's commands: random routes + random stick input, as per-block predictions
            sec = self.env.max_ep_len / geno.CTRL_HZ + 4.0
            xz, face, _ = random_routes(512, sec, seed=cfg.seed)
            cx, cf = route_predictions(xz, face, cfg.plan_hop, cfg.F)
            sx, sf, _, scx, scf = stick_routes(512, sec, cfg.plan_hop, cfg.F, seed=cfg.seed)
            xz, face, cx, cf = (np.concatenate(p) for p in ((xz, sx), (face, sf), (cx, scx), (cf, scf)))
            self.routes_cxz, self.routes_cface = torch.as_tensor(cx, device=device), torch.as_tensor(cf, device=device)
            self.routes_xz, self.routes_face = torch.as_tensor(xz, device=device), torch.as_tensor(face, device=device)
            fr = torch.arange(self.plib.num_frames, device=device)
            ok = self.glib.window_ok(fr, fr) & ~self.env.glitch & (self.plib.remaining(fr) >= 2 * geno.CTRL_HZ)
            self.env.start_pool = (torch.arange(cfg.num_envs, device=device) >= self.n_lib, ok.nonzero().squeeze(-1))
        self.skel = self.glib.skel()
        self.G = Generator(len(self.glib.bodies) + 1, cfg.K, cfg.F, cfg.g_latent, cfg.g_ff, cfg.g_layers, cfg.g_heads,
                           cfg.g_dropout).to(device)  # fmt: skip
        self.G_ema = copy.deepcopy(self.G).eval().requires_grad_(False)
        self.opt_g = torch.optim.AdamW(self.G.parameters(), lr=cfg.g_lr, weight_decay=cfg.g_wd)
        self.sched = ddpm_schedule(4, device)
        self.bridge = Bridge(geno.load_spec(os.path.join(cfg.assets, 'geno_build.json')), device)
        self.g_total = max(1, int(cfg.iterations * cfg.utd * cfg.g_steps))
        # ---- bookkeeping
        self.it = self.updates = self.g_updates = self.env_steps = 0
        self.train_time, self.update_credit = 0.0, 0.0
        self.ep = {k: [] for k in ('ret', 'norm_ret', 'term', 'len')}  # library envs
        self.ep_plan = {k: [] for k in ('norm_ret', 'term', 'len')}  # deploy-loop envs
        os.makedirs(os.path.join(cfg.out, 'samples'), exist_ok=True)
        self.log_f = open(os.path.join(cfg.out, 'log.jsonl'), 'a')
        if cfg.resume and os.path.exists(os.path.join(cfg.out, 'last.pt')):
            self.load(os.path.join(cfg.out, 'last.pt'))

    # ---- checkpoints
    def save(self, path):
        g = self.glib
        torch.save({'cfg': dataclasses.asdict(self.cfg), 'it': self.it, 'updates': self.updates, 'g_updates': self.g_updates,
                    'env_steps': self.env_steps, 'train_time': self.train_time,
                    'wm': self.wm.state_dict(), 'policy': self.policy.state_dict(), 'critic': self.critic.state_dict(),
                    'G': self.G.state_dict(), 'G_ema': self.G_ema.state_dict(),
                    'opt_wm': self.opt_wm.state_dict(), 'opt_pi': self.opt_pi.state_dict(), 'opt_v': self.opt_v.state_dict(),
                    'opt_g': self.opt_g.state_dict(), 'bin_G': self.env.bin_G, 'bin_visits': self.env.bin_visits,
                    'bin_past_w': self.env.bin_past_w, 'g_ratio_ema': self.g_ratio_ema, 'critic_targ': None,
                    'g_meta': {'K': self.cfg.K, 'F': self.cfg.F, 'fps': 60.0 / STRIDE, 'bodies': g.bodies,
                               'parents': g.parents.tolist(), 'offsets': g.offsets.cpu().tolist(),
                               'root_mean': g.root_mean.cpu().tolist(), 'root_std': g.root_std.cpu().tolist()}},
                   path + '.tmp')  # fmt: skip
        os.replace(path + '.tmp', path)

    def load(self, path):
        ck = torch.load(path, map_location=self.device, weights_only=False)
        if motion_rows(ck['G']) != self.G.njoints:
            raise SystemExit(f'{path}: G has {motion_rows(ck["G"])} motion rows, expected {self.G.njoints}')
        for k in ('wm', 'policy', 'critic', 'G', 'G_ema', 'opt_wm', 'opt_pi', 'opt_v', 'opt_g'):
            getattr(self, k).load_state_dict(ck[k])
        for k in ('bin_G', 'bin_visits', 'bin_past_w'):
            getattr(self.env, k)[:] = ck[k]
        self.g_ratio_ema = ck.get('g_ratio_ema')
        self.glib.root_mean = torch.tensor(ck['g_meta']['root_mean'], device=self.device)
        self.glib.root_std = torch.tensor(ck['g_meta']['root_std'], device=self.device)
        self.skel = self.glib.skel()
        self.it, self.updates, self.g_updates = ck['it'], ck['updates'], ck['g_updates']
        self.env_steps, self.train_time = ck['env_steps'], ck['train_time']
        print(f'resumed from {path} at iteration {self.it}', flush=True)

    # ---- 1. collection
    @torch.no_grad()
    def collect(self):
        """one 60 Hz simulator step of every env: library envs track their clip, deploy-loop envs G_ema's plans"""
        env = self.env
        ov = self.deploy_reference() if len(self.pe) else None
        obs, goal = env.policy_inputs()
        self.policy.obs_norm.update(obs)
        self.policy.goal_norm.update(goal)
        a_clean = self.policy(obs, goal)
        noise = self.cfg.action_noise * torch.randn_like(a_clean)
        noise[: int(round(self.cfg.collect_det_frac * env.num_envs))] = 0  # as deployed
        s_flat = state_to_flat(env.state)
        xi, frame, ep = env.xi.clone(), env.frame.clone(), env.ep_id.clone()
        # the noisy action is executed; the observation's last action, the action-rate term and the replay's a_pi
        # (imagination's obs histories) use the clean one, as imagination does
        s_next, info = env.step(a_clean + noise, obs_action=a_clean, ref_override=ov)
        if ov is not None:
            on = self.pe_on.float()
            self.sim_terms['plan_on'] = self.sim_terms.get('plan_on', 0.0) + on.mean()
            self.sim_terms['plan_term'] = self.sim_terms.get('plan_term', 0.0) + (
                info['terminated'][self.pe].float() * on
            ).sum() / on.sum().clamp_min(1)
            self.pe_on &= ~info['done'][self.pe]  # a reset env tracks the library until it has K frames again
        ep = torch.where(info['diverged'], torch.full_like(ep, -1), ep)
        self.buf.add(s_flat, info['action_sp'], state_to_flat(s_next), xi, frame, ep, a_pi=a_clean)
        for k, v in info['terms'].items():  # simulator reward terms, logged next to imagination's (img_*)
            self.sim_terms[k] = self.sim_terms.get(k, 0.0) + v.mean()
        self.n_sim += 1
        self.env_steps += env.num_envs
        if 'done_ep_return' in info:
            lib = info['done'].nonzero(as_tuple=False).squeeze(-1) < self.n_lib  # done_* follow the done envs' order
            vals = {'ret': info['done_ep_return'], 'norm_ret': info['done_norm_return'],
                    'term': info['done_terminated'].float(), 'len': info['done_ep_len'].float()}  # fmt: skip
            for m, d in ((lib, self.ep), (~lib, self.ep_plan)):
                if m.any():
                    for k in d:
                        d[k].append(vals[k][m].mean().item())

    @torch.no_grad()
    def deploy_reference(self):
        """the deploy loop -> the env's reference override for this step: (env ids, which follow a plan, the plan's
        reference at the next step and its future); None before pi_plan_start"""
        cfg, env = self.cfg, self.env
        self.pe_hist = torch.cat([self.pe_hist[1:], state_to_flat(env.state)[self.pe][None]])
        if self.it < cfg.pi_plan_start:
            return None
        if self.pe_j % (STRIDE * cfg.plan_hop) == 0:
            self.replan()
        self.pe_j += 1
        j, Kf = self.pe_j, self.tcfg.future
        return (self.pe, self.pe_on, {k: v[:, j] for k, v in self.pe_ref.items()},
                {k: v[:, j + 1 : j + 1 + Kf] for k, v in self.pe_ref.items()})  # fmt: skip

    def replan(self):
        """the deploy loop's replanning, as at run time: G_ema plans every deploy-loop env from its last K simulated
        frames (STRIDE apart) and its command (a route or the stick controller's prediction, rotated onto the facing at
        the start; demo anchoring), stitched onto the previous plan over plan_blend frames. An env starts following
        plans on a g_tag frame once its episode has K frames, then keeps them until it resets. The goal of the action
        taken now is recomputed from the new plan."""
        cfg, env, glib, plib, K, pe = self.cfg, self.env, self.glib, self.plib, self.cfg.K, self.pe
        hop, n, T = cfg.plan_hop, len(pe), cfg.K + cfg.F
        f = env.frame[pe]
        clip = plib.clip_of(f)
        last = plib.ends[clip] - 1
        ok = (env.ep_len[pe] >= STRIDE * (K - 1)) & glib.window_ok(f, f)  # a g_tag frame now (the history is simulated)
        was_on = self.pe_on
        on = was_on | ok
        idx = f[:, None] + STRIDE * (torch.arange(T, device=self.device) - (K - 1))
        idx = torch.minimum(torch.maximum(idx, plib.starts[clip][:, None]), last[:, None])
        w = glib.gather(idx)
        new = on & ~was_on
        fwd = transforms.quat2mat(glib.traj_pose[f, 0])[..., :, 2]
        self.pe_yaw = torch.where(new, torch.atan2(fwd[:, 0], fwd[:, 2]), self.pe_yaw)
        self.pe_route = torch.where(new, torch.randint_like(self.pe_route, len(self.routes_xz)), self.pe_route)
        self.pe_row = torch.where(new, torch.zeros_like(self.pe_row), self.pe_row)
        rows = (self.pe_row[:, None] + torch.arange(-(K - 1), cfg.F + 1, device=self.device)).clamp(
            0, self.routes_xz.shape[1] - 1)  # fmt: skip
        xz = self.routes_xz[self.pe_route[:, None], rows]
        c, s_ = torch.cos(self.pe_yaw)[:, None], torch.sin(self.pe_yaw)[:, None]
        w['traj_xz'] = torch.stack([c * xz[..., 0] + s_ * xz[..., 1], -s_ * xz[..., 0] + c * xz[..., 1]], -1)
        w['traj_q'] = yaw_quat(self.routes_face[self.pe_route[:, None], rows] + self.pe_yaw[:, None])
        blk = (self.pe_row // hop).clamp(max=self.routes_cxz.shape[1] - 1)  # the controller's prediction at this block
        cx = self.routes_cxz[self.pe_route, blk]
        w['traj_xz'][:, K:] = w['traj_xz'][:, K - 1 : K] + torch.stack(
            [c * cx[..., 0] + s_ * cx[..., 1], -s_ * cx[..., 0] + c * cx[..., 1]], -1)  # fmt: skip
        w['traj_q'][:, K:] = yaw_quat(self.routes_cface[self.pe_route, blk] + self.pe_yaw[:, None])
        self.pe_row = torch.where(on, self.pe_row + hop, self.pe_row)
        st = flat_to_state(self.pe_hist[0::STRIDE].transpose(0, 1))  # (n,K,...) oldest first, the last = now
        Rg, root = self.bridge.state_to_g(st['pos'], st['rot'], st['q'])
        w['rot'] = torch.cat([transforms.mat2quat(Rg), w['rot'][:, K:]], 1)
        w['root'] = torch.cat([root, w['root'][:, K:]], 1)
        b = glib.featurize(glib.canon(w, torch.zeros(n, device=self.device)))
        x = ddpm_sample(self.G_ema, b['cond'], K, T, self.sched)
        R, rt = self.plan_world(x[..., K - 1 : K + hop + self.tcfg.future // STRIDE + 2], root[:, -1, [0, 2]])
        if self.pe_prev is not None and cfg.plan_blend:  # cross-fade from the previous plan where it continues
            Ro, ro = self.pe_prev
            R2, r2 = R.clone(), rt.clone()
            R2[:, 0], r2[:, 0] = Ro[:, hop], ro[:, hop]
            for k in range(1, cfg.plan_blend + 1):
                a = k / (cfg.plan_blend + 1)
                R2[:, k] = Ro[:, hop + k] @ axis_angle_to_mat(
                    a * mat_to_axis_angle(Ro[:, hop + k].transpose(-1, -2) @ R[:, k])
                )
                r2[:, k] = (1 - a) * ro[:, hop + k] + a * rt[:, k]
            R = torch.where(was_on[:, None, None, None, None], R2, R)
            rt = torch.where(was_on[:, None, None], r2, rt)
        self.pe_prev = (R, rt)
        n_steps = STRIDE * hop + self.tcfg.future
        self.pe_ref = {k: v[:, : n_steps + 1] for k, v in self.bridge.plan_reference(R, rt, n_steps).items()}
        self.pe_on, self.pe_j = on, 0
        s = {k: v[pe] for k, v in env.state.items()}
        g = self.task.goal(s, {k: v[:, 1 : 1 + self.tcfg.future] for k, v in self.pe_ref.items()})
        env.goal_buf[pe] = torch.where(on[:, None], g, env.goal_buf[pe])

    # ---- 2. world model
    def update_wm(self):
        cfg, wm = self.cfg, self.wm
        st = {'wm_loss': 0.0, 'wm_err1': 0.0, 'wm_errk': 0.0}
        for bi in range(cfg.wm_batches):
            s0, A, S1, xi, mask = self.buf.sample_windows(cfg.wm_batch, cfg.k)
            if bi == 0 and self.updates % 5 == 0:
                with torch.no_grad():
                    prev, xs, ds = flat_to_state(s0), [], []
                    for j in range(cfg.k):
                        t1 = flat_to_state(S1[:, j])
                        xs.append(wm.inputs(prev, A[:, j], xi)[mask])
                        ds.append(state_delta_c(prev, t1)[mask])
                        prev = t1
                    wm.in_norm.update(torch.cat(xs))
                    wm.out_norm.update(torch.cat(ds))
            loss, e1, ek = self._wm_loss(s0, A, S1, xi, mask.float())
            self.opt_wm.zero_grad(set_to_none=True)
            loss.backward()
            zero_if_nonfinite(wm.net.parameters(), torch.nn.utils.clip_grad_norm_(wm.net.parameters(), 1.0))
            self.opt_wm.step()
            st['wm_loss'] += loss.detach() / cfg.wm_batches
            st['wm_err1'] += e1 / cfg.wm_batches
            st['wm_errk'] += ek / cfg.wm_batches
        return {k: float(v) for k, v in st.items()}

    def wm_window_loss(self, s0, A, S1, xi, m):
        """k-step autoregressive loss on logged windows"""
        wm, std = self.wm, self.wm.err_std
        s, loss, errs = flat_to_state(s0), 0.0, []
        for j in range(self.cfg.k):
            s = wm.step(s, A[:, j], xi)
            e = (state_error(s, flat_to_state(S1[:, j])) / std).pow(2)
            errs.append(e.mean(-1).detach())  # logged unweighted
            loss = loss + (e * self.wm_err_w).mean(-1)
        msum = m.sum().clamp_min(1)
        return (loss * m).sum() / msum, (errs[0] * m).sum() / msum, (errs[-1] * m).sum() / msum

    def _wm_error_weights(self):
        """(150,) weights on W's state-error dims: root 12 = 1, q 69 and qd 69 = joint error propagation weights
        clipped to [1/c, c], mean 1"""
        m, c = self.env.mj_model, self.cfg.wm_joint_weight_clip
        import mujoco

        ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in self.env.joint_names]
        w = torch.tensor(joint_error_weights(m, ids, geno.BODIES), dtype=torch.float32, device=self.device).clamp(
            1 / c, c
        )
        w = w / w.mean()
        return torch.cat([torch.ones(12, device=self.device), w, w])

    def value(self, x):
        """critic values, clamped to the reachable range"""
        return self.critic(x).clamp(-self.vmax, self.vmax)

    # ---- 3. tracker pi and critic
    def critic_input(self, feats, goal, xi, rem):
        return torch.cat([feats, goal, xi, rem[:, None]], dim=-1)

    def library_reference(self, frame, H):
        """(B,) start frames -> reference dict / kinematics over steps 0..H+future, valid (B,H+1), remaining (B,H+1)"""
        lib, K = self.plib, self.tcfg.future
        steps = torch.arange(0, H + K + 1, device=self.device)
        idx_raw = frame[:, None] + steps
        idx = lib.clamp_to_clip(idx_raw, frame)
        ref = lib.frame(idx)
        ref_kin = self.env.kin_c(ref['pos'], ref['rot'], ref['q'], ref['v'], ref['w'], ref['qd'])
        rem = lib.remaining(idx[:, : H + 1]).float().clamp(max=100) / 100.0
        return ref, ref_kin, (idx_raw == idx)[:, : H + 1].float(), rem

    def update_policy(self):
        """pi: BPTT through the frozen W on library starts (+ pi_plan_frac starts that track G_ema's plans)"""
        cfg, H = self.cfg, self.cfg.horizon
        n_p = int(round(cfg.pi_plan_frac * cfg.pi_batch)) if self.it >= cfg.pi_plan_start else 0
        plan = self.plan_starts(n_p) if n_p else None
        n_p = n_p if plan is not None else 0
        s0, xi, frame, obs_hist, a_prev, ok = self.buf.sample_starts(
            cfg.pi_batch - n_p, self.tcfg.history, self.task, with_ok=True, env_hi=self.n_lib
        )
        with torch.no_grad():
            ref, ref_kin, valid, rem = self.library_reference(frame, H)
        valid = valid * ok[:, None].float()
        if n_p:  # the library starts first, then the plan starts
            s0, xi, obs_hist, a_prev = (torch.cat([x, y]) for x, y in zip((s0, xi, obs_hist, a_prev), plan[:4]))
            ref = {k: torch.cat([v, plan[5][k]]) for k, v in ref.items()}
            ref_kin = tuple(torch.cat([x, y]) for x, y in zip(ref_kin, plan[6]))
            valid = torch.cat([valid, plan[4][:, None].float().expand(-1, H + 1)])
            rem = torch.cat([rem, torch.ones(n_p, H + 1, device=self.device)])  # a plan has no clip end
        self.wm.net.requires_grad_(False)
        J, c, rec, terms, xH = self.rollout(s0, xi, obs_hist, a_prev, ref, ref_kin, valid, rem, H, bootstrap=True)
        loss = -J.mean() / H
        self.opt_pi.zero_grad(set_to_none=True)
        loss.backward()
        params = [p for g in self.opt_pi.param_groups for p in g['params']]
        gnorm = torch.nn.utils.clip_grad_norm_(params, cfg.pi_clip)
        zero_if_nonfinite(params, gnorm)
        torch.nn.utils.clip_grad_value_(params, 0.1)
        self.opt_pi.step()
        self.wm.net.requires_grad_(True)
        self.critic.zero_grad(set_to_none=True)
        st = {'pi_J': J.mean().item(), 'pi_gnorm': gnorm.item(), 'img_survival': c.mean().item(),
              'pi_J_r': float(self.last_J[0]), 'pi_J_boot': float(self.last_J[1])}  # fmt: skip
        if n_p:
            st.update(pi_J_lib=J[:-n_p].mean().item(), pi_J_plan=J[-n_p:].mean().item(), pi_surv_plan=c[-n_p:].mean().item(),
                      pi_plan_valid=plan[7] / n_p)  # fmt: skip
        st.update({'img_' + k: float(v) for k, v in terms.items()})
        st.update(self.update_critic(rec, xH.detach(), valid))
        return st

    def rollout(self, s0, xi, obs_hist, a_prev, ref, ref_kin, valid, rem, H, bootstrap):
        """H imagined steps of pi tracking `ref` through the (frozen) W -> J (B,) discounted return [+ critic
        bootstrap], survival c (B,), critic records, mean reward terms, last critic input. Used for pi's update and,
        with gradients into the reference, for G's round trip"""
        cfg, task, K = self.cfg, self.task, self.tcfg.future
        B = s0.shape[0]
        at = lambda t: {k: v[:, t] for k, v in ref.items()}  # noqa: E731
        fut = lambda t: {k: v[:, t + 1 : t + 1 + K] for k, v in ref.items()}  # noqa: E731
        kin_at = lambda t: tuple(x[:, t] for x in ref_kin)  # noqa: E731
        s, hist = flat_to_state(s0), obs_hist + task.sample_obs_noise((B, self.tcfg.history))
        an = task.analytics_fast(s, at(0), kin_at(0), fut(0), a_prev, a_prev)
        c = torch.ones(B, device=self.device)
        J = torch.zeros(B, device=self.device)
        rec = {'x': [], 'r': [], 'd': [], 'm': [], 'c': []}
        terms = {}
        for t in range(H):
            rec['x'].append(self.critic_input(an['feats'], an['goal'], xi, rem[:, t]).detach())
            s1, hist, a, an = self.img_step(s, hist, an['goal'], an['feats'], a_prev, xi, at(t + 1), kin_at(t + 1),
                                            fut(t + 1))  # fmt: skip
            r, d, m = an['r'], an['soft'], valid[:, t + 1]
            J = J + (cfg.gamma**t) * c * r * m
            rec['r'].append((r * m).detach())
            rec['d'].append(d.detach())
            rec['m'].append(m)
            rec['c'].append(c.detach())
            for kk, vv in an['terms'].items():
                terms[kk] = terms.get(kk, 0.0) + vv.detach().mean() / H
            c = c * (1 - d)
            s, a_prev = s1, a
        xH = self.critic_input(an['feats'], an['goal'], xi, rem[:, H])
        boot = (cfg.gamma**H) * c * self.value(xH) * valid[:, H] if bootstrap else torch.zeros_like(J)
        self.last_J = (J.detach().mean(), boot.detach().mean())  # reward part, bootstrap part (logged)
        return J + boot, c, rec, terms, xH

    def img_step(self, s, hist, goal, feats, a_prev, xi, ref1, ref_kin1, fut1):
        """one imagined step: pi's action -> PD setpoint -> W's state change -> reward, termination, observation"""
        task, wm = self.task, self.wm
        a = self.policy(hist.flatten(1), goal)
        a_sp = task.setpoint_action(a, ref1['q'])
        dlt = run_mlp(wm.net, wm.in_norm(torch.cat([feats, a_sp, xi], dim=-1))) * wm.out_norm.std + wm.out_norm.mean
        s1 = apply_delta_c(s, dlt)
        an = task.analytics_fast(s1, ref1, ref_kin1, fut1, a, a_prev)
        o1 = an['obs'] + task.sample_obs_noise((a.shape[0],))  # noisy observations in imagination too
        hist1 = torch.cat([hist[:, 1:], o1.unsqueeze(1)], dim=1)
        return s1, hist1, a, {k: v for k, v in an.items() if k != 'kin'}

    def update_critic(self, rec, xH, valid):
        cfg, H = self.cfg, self.cfg.horizon
        X = torch.stack(rec['x'] + [xH], dim=1)
        self.critic.norm.update(X)
        with torch.no_grad():
            V = self.value(X) * valid
            R = torch.zeros_like(V)
            R[:, H] = V[:, H]
            for t in range(H - 1, -1, -1):
                R[:, t] = rec['r'][t] + cfg.gamma * (1 - rec['d'][t]) * rec['m'][t] * (
                    (1 - cfg.lam) * V[:, t + 1] + cfg.lam * R[:, t + 1])  # fmt: skip
            w = torch.stack(rec['c'], dim=1) * valid[:, :H]
        Xf, Rf, wf = X[:, :H].reshape(-1, X.shape[-1]), R[:, :H].reshape(-1), w.reshape(-1)
        n = Xf.shape[0]
        mb = n // cfg.critic_minibatches
        tot = torch.zeros((), device=self.device)
        for _ in range(cfg.critic_epochs):
            perm = torch.randperm(n, device=self.device)
            for i in range(cfg.critic_minibatches):
                j = perm[i * mb : (i + 1) * mb]
                loss = (((self.critic(Xf[j]) - Rf[j]) ** 2) * wf[j]).sum() / wf[j].sum().clamp_min(1)
                self.opt_v.zero_grad(set_to_none=True)
                loss.backward()
                zero_if_nonfinite(
                    self.critic.net.parameters(), torch.nn.utils.clip_grad_norm_(self.critic.net.parameters(), 1.0)
                )
                self.opt_v.step()
                tot = tot + loss.detach()
        v0 = self.critic(X[:, 0]).detach()  # unclamped: how far the critic itself drifts above the reachable bound
        return {'v_loss': tot.item() / (cfg.critic_epochs * cfg.critic_minibatches), 'v_mean': V[:, 0].mean().item(),
                'v_raw_max': v0.max().item(), 'v_over': float((v0 > self.vmax).float().mean())}  # fmt: skip

    # ---- 4. generator
    def g_lambda(self):
        """target |grad round trip| / |grad pose| at this iteration: 0 before g_lambda_start, then a linear ramp"""
        c = self.cfg
        return c.g_lambda * min(max((self.it - c.g_lambda_start) / max(c.g_lambda_ramp, 1), 0.0), 1.0)

    def inertialise(self, w, R_piv, root_piv, q_moc, root_moc):
        """physical histories: the target future is the clip's mocap, the history is the simulator's. Their offset at the
        pivot (every body's local rotation, root height) is carried into the future and decays to 0 over g_inertia plan
        frames (cosine), so the target starts where the character is and joins the clip smoothly; the root's xz offset
        is kept (the clip's displacement continues from the simulated pivot)"""
        K, F = self.cfg.K, self.cfg.F
        k = torch.arange(1, F + 1, device=self.device, dtype=torch.float32)
        alpha = 0.5 * (1 + torch.cos(math.pi * (k / self.cfg.g_inertia).clamp(max=1.0)))  # (F,)
        aa = mat_to_axis_angle(R_piv @ transforms.quat2mat(q_moc).transpose(-1, -2))  # (n,24,3)
        Rf = axis_angle_to_mat(alpha[None, :, None, None] * aa[:, None]) @ transforms.quat2mat(w['rot'][:, K:])
        w['rot'] = torch.cat([w['rot'][:, :K], transforms.mat2quat(Rf)], 1)
        a = alpha[None, :, None].expand(1, F, 3).clone()
        a[..., [0, 2]] = 1.0
        w['root'] = torch.cat([w['root'][:, :K], w['root'][:, K:] + a * (root_piv - root_moc)[:, None]], 1)

    def phys_windows(self, want, n_cand, env_hi=None):
        """n_cand random replay (env < env_hi, age) whose last K states at STRIDE stay in one episode, have the clip's
        future and (g_tag) lie inside the tag's ranges -> the first `want` of them: states (n,K,151) oldest first, the
        pivot's library frame (n,), env, age"""
        cfg, buf, dev, K = self.cfg, self.buf, self.device, self.cfg.K
        env = torch.randint(0, env_hi or buf.n, (n_cand,), device=dev)
        age = torch.randint(0, max(buf.size - STRIDE * (K - 1), 1), (n_cand,), device=dev)
        S, ep, fr = buf.states_at(env, age[:, None] + STRIDE * torch.arange(K - 1, -1, -1, device=dev))  # oldest first
        f = fr[:, -1]
        ok = (ep == ep[:, -1:]).all(1) & (ep[:, -1] >= 0) & (self.plib.remaining(f) >= STRIDE * cfg.F)
        ok &= self.glib.window_ok(f - STRIDE * (K - 1), f + STRIDE * cfg.F)
        sel = ok.nonzero(as_tuple=False).squeeze(-1)[:want]
        return S[sel], f[sel], env[sel], age[sel]

    def sim_history_window(self, S, f, sim_anchor=False):
        """physical history: (n,K,151) simulated states, (n,) pivot library frames -> world-frame window (the simulated
        history, the clip's future and path), the simulated history in G's layout (Rg, root), the pivot's mocap
        rotations / root. The path is relative to the clip's own pivot (demo anchoring, as deployed); sim_anchor=True:
        relative to the simulated pivot (only for pi_plan_frac > 0 without the deploy loop, not the paper model)"""
        K, T, glib, plib = self.cfg.K, self.cfg.K + self.cfg.F, self.glib, self.plib
        idx = f[:, None] + STRIDE * (torch.arange(T, device=self.device) - (K - 1))
        idx = torch.maximum(idx, plib.starts[plib.clip_of(f)][:, None])  # history slots only feed the traj pivot
        w = glib.gather(idx)
        q_moc, root_moc = w['rot'][:, K - 1].clone(), w['root'][:, K - 1].clone()
        st = flat_to_state(S)
        Rg, root = self.bridge.state_to_g(st['pos'], st['rot'], st['q'])
        w['rot'] = torch.cat([transforms.mat2quat(Rg), w['rot'][:, K:]], 1)
        w['root'] = torch.cat([root, w['root'][:, K:]], 1)
        if sim_anchor:
            w['traj_xz'] = w['traj_xz'].clone()
            w['traj_xz'][:, K - 1] = root[:, -1, [0, 2]]
        return w, Rg, root, q_moc, root_moc

    def decode_plan(self, x, pivot_xz, n_steps):
        """(n,J+1,6,1+m) normalised G frames, pivot first, root xz relative to pivot_xz (n,2) -> 60 Hz reference over
        steps 0..n_steps (every key), its kinematics (differentiable: the round trip's path into G)"""
        R, root = self.plan_world(x, pivot_xz)
        ref = {k: v[:, : n_steps + 1] for k, v in self.bridge.plan_reference(R, root, n_steps).items()}
        return ref, self.env.kin_c(ref['pos'], ref['rot'], ref['q'], ref['v'], ref['w'], ref['qd'])

    def plan_world(self, x, pivot_xz):
        """(n,J+1,6,T) normalised G frames, root xz relative to pivot_xz (n,2) -> rotations (n,T,24,3,3), root (n,T,3)"""
        glib = self.glib
        seq = x.permute(0, 3, 1, 2)
        J = len(glib.bodies)
        R = transforms.repr6d2mat(seq[:, :, :J])
        root = seq[:, :, J, :3] * glib.root_std + glib.root_mean
        root = torch.cat([root[..., :1] + pivot_xz[:, None, :1], root[..., 1:2], root[..., 2:3] + pivot_xz[:, None, 1:]],
                         -1)  # fmt: skip
        return R, root

    def plan_frames(self, n_steps):
        """plan frames after the pivot that 60 Hz steps 0..n_steps touch"""
        m = n_steps // (geno.CTRL_HZ * STRIDE // 60) + 2
        assert m <= self.cfg.F, (m, self.cfg.F)
        return m

    @torch.no_grad()
    def plan_starts(self, n):
        """pi on G's plans (pi_plan_frac): n physical windows -> G_ema's 4-step sample from the simulated history and the
        clip's path, as deployed -> imagination starts s0, xi, obs history, previous action, start ok, the 60 Hz
        reference over the horizon + future, its kinematics, how many windows were distinct; None if none"""
        cfg, K = self.cfg, self.cfg.K
        S, f, env, age = self.phys_windows(n, 8 * n)
        n_valid = len(f)
        if not n_valid:
            return None
        sel = torch.arange(n, device=self.device) % n_valid  # fixed batch: repeat the valid windows
        S, f, env, age = S[sel], f[sel], env[sel], age[sel]
        # demo anchoring: deploy-loop envs drift off their clip (sim_plan_frac), the clip's offset is no command
        w, _, root, _, _ = self.sim_history_window(S, f, sim_anchor=not self.cfg.sim_plan_frac)
        b = self.glib.featurize(self.glib.canon(w, torch.zeros(n, device=self.device)))
        x = ddpm_sample(self.G_ema, b['cond'], K, K + cfg.F, self.sched)
        n_steps = cfg.horizon + self.tcfg.future
        ref, ref_kin = self.decode_plan(x[..., K - 1 : K + self.plan_frames(n_steps)], root[:, -1, [0, 2]], n_steps)
        s0, xi, _, obs_hist, a_prev, ok = self.buf.starts_at(env, age, self.tcfg.history, self.task)
        return s0, xi, obs_hist, a_prev, ok, ref, ref_kin, n_valid

    def g_windows(self):
        """the pose objective's batch: physical histories first (the first n2 without yaw augmentation, for the round
        trip), then mocap windows -> featurised batch, round-trip inputs. Physical candidates are oversampled and must
        stay in one episode, have the clip's future and lie inside g_tag's ranges; the round trip always gets exactly
        g_obj2_batch of them (valid ones repeated if short), so its compiled rollout never sees a new batch size."""
        cfg, buf, glib = self.cfg, self.buf, self.glib
        K, T, dev = cfg.K, cfg.K + cfg.F, self.device
        lam = self.g_lambda()
        want = int(cfg.g_batch * cfg.g_phys_frac)
        S, f, env, age = self.phys_windows(want, 8 * max(want, cfg.g_obj2_batch if lam > 0 else 0), self.n_lib)
        n_valid = len(f)
        n2 = cfg.g_obj2_batch if lam > 0 and n_valid else 0
        if n2 > n_valid:  # fixed round-trip batch: repeat the valid windows
            sel = torch.arange(n2, device=dev) % n_valid
            S, f, env, age = S[sel], f[sel], env[sel], age[sel]
        n_phys = len(f)
        w, Rg, root, q_moc, root_moc = self.sim_history_window(S, f)
        lift = root.new_tensor([0.0, cfg.g_phys_lift, 0.0])  # BVH +Y up
        w['root'][:, :K] += lift  # the history only: the inertialised target joins the clip from the lifted pivot
        self.inertialise(w, Rg[:, -1], root[:, -1] + lift, q_moc, root_moc)
        n_mocap = cfg.g_batch - n_phys
        s_m = glib.starts[torch.randint(len(glib.starts), (n_mocap,), device=dev)]
        wm_ = glib.gather(s_m[:, None] + STRIDE * torch.arange(T, device=dev))
        both = {k: torch.cat([w[k], wm_[k]]) for k in w}
        theta = 2 * np.pi * torch.rand(cfg.g_batch, device=dev)
        theta[:n2] = 0.0
        b = glib.featurize(glib.canon(both, theta))
        extra = {'n2': n2, 'n_phys': n_phys, 'n_valid': n_valid}
        if n2:
            s0, xi, _, obs_hist, a_prev, _ = buf.starts_at(env[:n2], age[:n2], self.tcfg.history, self.task)
            extra.update(s0=s0, xi=xi, obs_hist=obs_hist, a_prev=a_prev, pivot_xz=both['root'][:n2, K - 1, [0, 2]])
        return b, extra

    def g_objective2(self, b, extra):
        """the ROUND TRIP on the first n2 windows: G's 4-step sample (the motion G shows at run time; gradient through
        the last denoising step) -> 60 Hz reference -> pi + frozen W for g_h steps from the window's physical state.
        Scored against G's own motion, in excess of the captured future's round trip from the same state:
        mean(max(0, J(captured future) - J(G))) / (g_h * max step reward); the captured future's rollout has no grad"""
        cfg, K, n2 = self.cfg, self.cfg.K, extra['n2']
        n_steps = cfg.g_h + self.tcfg.future
        m = self.plan_frames(n_steps)
        decode = lambda x: self.decode_plan(x, extra['pivot_xz'], n_steps)  # noqa: E731
        x = ddpm_sample_last_grad(self.G, {k: v[:n2] for k, v in b['cond'].items()}, K, K + cfg.F, self.sched)
        ref, ref_kin = decode(torch.cat([b['data'][:n2, ..., K - 1 : K], x[..., K : K + m]], -1))
        with torch.no_grad():
            ref_t, kin_t = decode(b['data'][:n2, ..., K - 1 : K + m])
        ones = torch.ones(n2, cfg.g_h + 1, device=self.device)
        args = (extra['s0'], extra['xi'], extra['obs_hist'], extra['a_prev'])
        norm = cfg.g_h * self.tcfg.max_step_reward
        with torch.no_grad():
            Jd = self.rollout(*args, ref_t, kin_t, ones, ones, cfg.g_h, bootstrap=False)[0]
        J, c, _, _, _ = self.rollout(*args, ref, ref_kin, ones, ones, cfg.g_h, bootstrap=False)
        return torch.relu(Jd - J).mean() / norm, c.mean()

    def update_g(self):
        """g_steps updates of G: pose objective + lambda_eff x projected round trip; then G_ema"""
        cfg = self.cfg
        lam = self.g_lambda()
        st = {}
        for _ in range(cfg.g_steps):
            for pg in self.opt_g.param_groups:
                c = 0.5 * (1 + math.cos(math.pi * min(self.g_updates / self.g_total, 1.0)))
                pg['lr'] = cfg.g_lr * (cfg.g_lr_min_ratio + (1 - cfg.g_lr_min_ratio) * c)
            b, extra = self.g_windows()
            out = ddpm_forward(self.G, b['data'], b['cond'], cfg.K, self.sched)
            L = generator_losses(out, b['cond'], self.skel, cfg.K, cfg.g_contact_w)
            loss = L['loss']
            self.opt_g.zero_grad(set_to_none=True)
            if extra['n2']:
                # the two objectives' gradients separately: lambda_eff = target ratio * EMA(|g1| / |g2|)
                params = list(self.G.parameters())
                g1, out = torch.autograd.grad(loss, params, allow_unused=True), None  # free the forward (peak memory)
                for p in list(self.policy.parameters()) + list(self.wm.parameters()):
                    p.requires_grad_(False)
                l2, surv = self.g_objective2(b, extra)
                for p in list(self.policy.encoder.parameters()) + list(self.policy.decoder.parameters()) + list(
                        self.wm.net.parameters()):  # fmt: skip
                    p.requires_grad_(True)
                g2 = torch.autograd.grad(l2, params, allow_unused=True)
                g1 = [torch.zeros_like(p) if g is None else g for g, p in zip(g1, params)]
                g2 = [torch.zeros_like(p) if g is None else g for g, p in zip(g2, params)]
                n1 = torch.sqrt(sum((g.float() ** 2).sum() for g in g1))
                n2 = torch.sqrt(sum((g.float() ** 2).sum() for g in g2))
                r = torch.nan_to_num(n1 / n2.clamp_min(1e-12), nan=0.0, posinf=0.0)
                self.g_ratio_ema = (
                    r.detach() if self.g_ratio_ema is None else 0.99 * self.g_ratio_ema + 0.01 * r.detach()
                )
                lam_eff = lam * self.g_ratio_ema
                # projection: the round trip's gradient loses its component against the pose objective's
                dot = sum((a_.float() * b_.float()).sum() for a_, b_ in zip(g1, g2))
                coef = torch.clamp(dot, max=0.0) / (n1**2).clamp_min(1e-24)
                g2 = [b_ - coef * a_ for a_, b_ in zip(g1, g2)]
                L['cos12'] = (dot / (n1 * n2).clamp_min(1e-24)).detach()
                for p, a_, b_ in zip(params, g1, g2):
                    p.grad = a_ + lam_eff * b_
                L['obj2_loss'], L['obj2_survival'] = l2.detach(), surv.detach()
                L['grad1'], L['grad2'], L['lambda_eff'] = n1.detach(), n2.detach(), lam_eff
            else:
                loss.backward()
            zero_if_nonfinite(self.G.parameters(), torch.nn.utils.clip_grad_norm_(self.G.parameters(), 1e9))
            self.opt_g.step()
            with torch.no_grad():
                for pe, pm in zip(self.G_ema.parameters(), self.G.parameters()):
                    pe.lerp_(pm, 1 - cfg.g_ema)
            self.g_updates += 1
            for k, v in L.items():
                st['g_' + k.replace('loss_', '')] = (
                    st.get('g_' + k.replace('loss_', ''), 0.0) + float(v.detach()) / cfg.g_steps
                )
            st['g_phys_frac'] = st.get('g_phys_frac', 0.0) + extra['n_phys'] / cfg.g_batch / cfg.g_steps
        st['g_lambda'] = lam
        return st

    @torch.no_grad()
    def g_samples(self):
        """kinematic rollouts of G_ema alone on fixed library paths -> samples/it_<it>.npz and two logged metrics"""
        chunks, hop = 10, 15
        starts = sample_starts(self.glib, 8, chunks, hop, seed=1234)
        rot, root, gt_rot, gt_root = kinematic_rollout(self.G_ema, self.glib, self.sched, starts, chunks, hop)
        m, mg = motion_metrics(self.glib, rot, root, gt_root), motion_metrics(self.glib, gt_rot, gt_root, gt_root)
        np.savez(os.path.join(self.cfg.out, 'samples', f'it_{self.it:07d}.npz'), rot=rot.cpu().numpy(),
                 root=root.cpu().numpy(), gt_rot=gt_rot.cpu().numpy(), gt_root=gt_root.cpu().numpy(),
                 fps=np.float32(60.0 / STRIDE), bodies=np.array(self.glib.bodies))  # fmt: skip
        return {
            'sample_traj_err_m': m['traj_err_m'],
            'sample_skate_mps': m['skate_mps'],
            'gt_skate_mps': mg['skate_mps'],
        }

    # ---- main loop
    def run(self):
        cfg = self.cfg
        while self.buf.size < cfg.warmup_steps:
            self.collect()
        agg, n_agg, t_last = {}, 0, time.time()
        while self.it < cfg.iterations and self.train_time / 3600 < cfg.wall_hours:
            t0 = time.time()
            lr = lr_at(cfg, self.it)
            for opt in (self.opt_wm, self.opt_pi, self.opt_v):
                for g in opt.param_groups:
                    g['lr'] = lr
            self.collect()  # 1
            self.update_credit += cfg.utd
            while self.update_credit >= 1.0:
                self.update_credit -= 1.0
                st = self.update_wm()  # 2
                st.update(self.update_policy())  # 3
                st.update(self.update_g())  # 4
                self.updates += 1
                for k, v in st.items():
                    agg[k] = agg.get(k, 0.0) + v
                n_agg += 1
            torch.cuda.synchronize()
            self.train_time += time.time() - t0
            self.it += 1
            if self.it % cfg.log_every == 0:
                rec = {k: v / max(n_agg, 1) for k, v in agg.items()}
                rec.update({f'ep_{k}': sum(v) / max(len(v), 1) for k, v in self.ep.items()})
                rec.update({f'ep_plan_{k}': sum(v) / len(v) for k, v in self.ep_plan.items() if v})
                rec.update({'sim_' + k: float(v) / max(self.n_sim, 1) for k, v in self.sim_terms.items()})
                self.sim_terms, self.n_sim = {}, 0
                rec.update(it=self.it, updates=self.updates, g_updates=self.g_updates, env_steps=self.env_steps,
                           hours=self.train_time / 3600, lr=lr, iter_s=(time.time() - t_last) / cfg.log_every,
                           bins_visited=(self.env.bin_visits > 0).float().mean().item(),
                           mem_gb=torch.cuda.max_memory_allocated() / 1e9)  # fmt: skip
                if self.it % cfg.sample_every == 0:
                    rec.update(self.g_samples())
                self.log_f.write(json.dumps(rec) + '\n')
                self.log_f.flush()
                print(
                    f'it {self.it} upd {self.updates} h {rec["hours"]:.2f} {rec["iter_s"]:.3f}s/it | ret '
                    f'{rec["ep_norm_ret"]:.3f} len {rec["ep_len"]:.0f} term {rec["ep_term"]:.3f} | wm1 '
                    f'{rec.get("wm_err1", 0):.4f} J {rec.get("pi_J", 0):.3f} (boot {rec.get("pi_J_boot", 0):.2f}) '
                    f'V {rec.get("v_mean", 0):.2f} max {rec.get("v_raw_max", 0):.1f} surv {rec.get("img_survival", 0):.3f} | '
                    f'G {rec.get("g_loss", 0):.3f} data {rec.get("g_data", 0):.3f} phys {rec.get("g_phys_frac", 0):.2f} '
                    f'lam {rec.get("g_lambda", 0):.2f} obj2 {rec.get("g_obj2_loss", 0):.3f} '
                    f'surv2 {rec.get("g_obj2_survival", 0):.3f} | {rec["mem_gb"]:.1f} GB',
                    flush=True,
                )
                agg, n_agg, t_last = {}, 0, time.time()
                self.ep = {k: [] for k in self.ep}
                self.ep_plan = {k: [] for k in self.ep_plan}
            if self.it % cfg.ckpt_every == 0:
                self.save(os.path.join(cfg.out, 'last.pt'))
            if self.it % cfg.keep_every == 0:
                self.save(os.path.join(cfg.out, f'ckpt_{self.it:07d}.pt'))
        self.save(os.path.join(cfg.out, 'last.pt'))
        open(os.path.join(cfg.out, 'DONE'), 'w').close()


def parse_cfg(argv=None):
    """command line -> Cfg (every field is a flag; booleans take true / false)"""
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    for f in dataclasses.fields(Cfg):
        if f.type is bool or isinstance(f.default, bool):
            ap.add_argument(
                '--' + f.name.replace('_', '-'), type=lambda x: x.lower() in ('1', 'true', 'yes'), default=f.default
            )
        else:
            ap.add_argument('--' + f.name.replace('_', '-'), type=type(f.default), default=f.default)
    ap.add_argument('--print-cfg', action='store_true', help='print the resolved configuration as JSON and exit')
    args = vars(ap.parse_args(argv))
    show = args.pop('print_cfg')
    return Cfg(**args), show


def main(argv=None):
    cfg, show = parse_cfg(argv)
    if show:
        print(json.dumps(dataclasses.asdict(cfg), indent=1))
        return 0
    if not cfg.lib or not cfg.out:
        raise SystemExit('--lib and --out are required')
    Trainer(cfg).run()
    return 0


if __name__ == '__main__':
    sys.exit(main())
