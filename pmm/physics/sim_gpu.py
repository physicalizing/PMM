"""Batched Geno ragdoll tracking simulator on MuJoCo Warp (mjlab Simulation on our MJCF, no mjlab Scene).

  env = TrackingSimEnv(PhysLibrary(...), EnvCfg(num_envs=4096), TaskCfg(), 'cuda', assets='assets')
  s = env.reset(); obs, goal = env.policy_inputs(); s_next, info = env.step(action)

Reset sampling: uniform + low-return softmax + past maxima over 1 s bins; BeyondMimic reset noise; termination / truncation and return bookkeeping. Geno specifics:
geno_scene.xml compiled directly (robot + floor), physics 1/240 s x 4 = 60 Hz control, q0 = 0, action_scale = 0.25 *
TAU_MAX / KP per joint (BeyondMimic's rule), position actuators in joint order. Domain randomisation is off (a game
character has no sim-to-real gap): xi = foot friction = 1. Observation noise (TaskCfg) on the policy's
history outside eval_mode, resets lifted out of the floor (9 % of library frames have a geom >= 1 cm below z = 0) and
kept off retarget glitches (hinge jumps > 30 deg / frame), the legs' previous action = the reference pose's.
"""

import os
from dataclasses import dataclass

import mujoco
import torch
from mjlab.sim import MujocoCfg, SimulationCfg
from mjlab.sim.sim import Simulation

from pmm.character import geno
from pmm.character.kinematics import Kinematics
from pmm.physics.rotations import quat_from_euler_xyz, quat_mul, quat_normalize, quat_to_mat
from pmm.physics.task import NA, NJ, OBS_DIM, Task, TaskCfg


@dataclass
class EnvCfg:
    num_envs: int = 4096
    episode_length_s: float = 10.0
    reset_noise: bool = True
    nconmax: int = 48
    njmax: int = 300
    compile: bool = True
    p_uniform: float = 0.5
    p_softmax: float = 0.4
    p_past: float = 0.1
    softmax_temp: float = 25.0
    softmax_cap: float = 50.0  # per-bin cap of the reset softmax, x the uniform share
    bin_ema: float = 0.1
    pose_range: tuple = ((-0.05, 0.05), (-0.05, 0.05), (-0.01, 0.01), (-0.1, 0.1), (-0.1, 0.1), (-0.2, 0.2))
    vel_range: tuple = ((-0.5, 0.5), (-0.5, 0.5), (-0.2, 0.2), (-0.52, 0.52), (-0.52, 0.52), (-0.78, 0.78))
    joint_pos_range: tuple = (-0.1, 0.1)


def _ranges(r, device):
    r = torch.tensor(r, dtype=torch.float32, device=device)
    return r[..., 0], r[..., 1]


def cap_probs(p, cap, iters=8):
    """(N,) distribution, per-entry cap -> distribution with no entry above cap (water-filling)"""
    for _ in range(iters):
        over = p > cap
        excess = (p - cap).clamp_min(0).sum()
        under = torch.where(over, torch.zeros_like(p), p)
        p = torch.where(over, torch.full_like(p, cap), p + excess * under / under.sum().clamp_min(1e-30))
    return p


def update_bins(bin_G, bin_visits, b, ratio, ema):
    """in place: EMA of the normalised discounted return per 1 s bin (duplicates averaged, all counted)"""
    ones = torch.ones_like(ratio)
    cnt = torch.zeros_like(bin_G).index_add_(0, b, ones)[b]
    mean = torch.zeros_like(bin_G).index_add_(0, b, ratio)[b] / cnt
    new = torch.where(bin_visits[b] > 0, (1 - ema) * bin_G[b] + ema * mean, mean)
    bin_G[b] = new.clamp(0, 1)
    bin_visits.index_add_(0, b, ones)


def _glitch_frames(lib, max_step=0.5236, pad=5):
    """(N,) bool: frames within `pad` of a hinge jump above max_step rad between consecutive frames of a clip"""
    dq = (lib.q[1:] - lib.q[:-1]).abs().max(-1).values
    same = lib.clip_of(torch.arange(1, lib.num_frames, device=lib.q.device)) == lib.clip_of(
        torch.arange(lib.num_frames - 1, device=lib.q.device)
    )
    jump = torch.zeros(lib.num_frames, dtype=torch.bool, device=lib.q.device)
    jump[1:] = (dq > max_step) & same
    bad = jump.clone()
    for k in range(1, pad + 1):
        bad[k:] |= jump[:-k]
        bad[:-k] |= jump[k:]
    return bad


class TrackingSimEnv:
    def __init__(self, lib, cfg: EnvCfg, task_cfg: TaskCfg, device, assets, gamma=0.99):
        self.lib, self.cfg, self.device, self.gamma = lib, cfg, device, gamma
        self.num_envs = n = cfg.num_envs
        m = mujoco.MjModel.from_xml_path(os.path.join(assets, 'geno_scene.xml'))
        sim_cfg = SimulationCfg(nconmax=cfg.nconmax, njmax=cfg.njmax,
                                mujoco=MujocoCfg(timestep=geno.TIMESTEP, iterations=10, ls_iterations=20))  # fmt: skip
        self.sim = Simulation(num_envs=n, cfg=sim_cfg, model=m, device=device)
        self.mj_model = m = self.sim.mj_model
        self.decimation = int(round(1.0 / geno.CTRL_HZ / geno.TIMESTEP))
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'Hips')
        self.kin = Kinematics(m, device, root_body=root)
        self.kin_c = torch.compile(self.kin.forward, dynamic=False) if cfg.compile else self.kin.forward
        jr = m.body_jntadr[root]
        self.root_qadr, self.root_vadr = m.jnt_qposadr[jr], m.jnt_dofadr[jr]
        hinge_ids = list(range(jr + 1, jr + 1 + NJ))
        self.joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in hinge_ids]
        assert self.joint_names == self.kin.joint_names and m.nu == NJ
        self.q_adr = torch.tensor([m.jnt_qposadr[j] for j in hinge_ids], device=device)
        self.qd_adr = torch.tensor([m.jnt_dofadr[j] for j in hinge_ids], device=device)
        jid_to_k = {j: k for k, j in enumerate(hinge_ids)}
        act_joint = [jid_to_k[m.actuator_trnid[a, 0]] for a in range(m.nu)]
        assert act_joint == list(range(NJ)), 'actuators must follow the joint order'
        lim = torch.tensor(m.jnt_range[hinge_ids], dtype=torch.float32)
        body_of = [nm.rsplit('_', 1)[0] for nm in self.joint_names]
        self.action_scale = torch.tensor([0.25 * geno.TAU_MAX[b] / geno.KP[b] for b in body_of], device=device)
        self.task = Task(self.kin, lim, self.action_scale, self.joint_names, task_cfg, device,
                         compile_sizes=(n,) if cfg.compile else ())  # fmt: skip
        self.tcfg = task_cfg
        self.pose_lo_hi, self.vel_lo_hi = _ranges(cfg.pose_range, device), _ranges(cfg.vel_range, device)
        self.future_off = torch.arange(1, task_cfg.future + 1, device=device)
        self.friction = torch.ones(n, device=device)
        self.frame = torch.zeros(n, dtype=torch.long, device=device)
        self.ep_len = torch.zeros(n, dtype=torch.long, device=device)
        self.ep_id = torch.zeros(n, dtype=torch.long, device=device)
        self._next_ep = n
        self.max_ep_len = int(round(cfg.episode_length_s / task_cfg.dt))
        self.prev_action = torch.zeros(n, NA, device=device)
        self.obs_hist = torch.zeros(n, task_cfg.history, OBS_DIM, device=device)
        nb = lib.num_bins
        self.bin_G, self.bin_visits, self.bin_past_w = (torch.zeros(nb, device=device) for _ in range(3))
        self.ep_bin = torch.zeros(n, dtype=torch.long, device=device)
        self.ep_disc_ret, self.ep_ret = torch.zeros(n, device=device), torch.zeros(n, device=device)
        self.eval_mode = False
        self.state = None
        self.goal_buf = None
        self.lift = self._floor_lift(m)
        self.glitch = _glitch_frames(lib)
        self.start_pool = None  # (env mask (n,), frame ids): those envs start uniformly on these frames (train_loco)

    @torch.no_grad()
    def _floor_lift(self, m, chunk=65536):
        """(N,) m to raise each library frame so that no collision geom is below z = 0 (0 for most frames)"""
        g = [i for i in range(m.ngeom) if m.geom_bodyid[i] > 0]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) for i in g]
        bidx = torch.tensor(self.kin.body_index(names), device=self.device)
        gpos = torch.tensor(m.geom_pos[g], dtype=torch.float32, device=self.device)
        gmat = quat_to_mat(torch.tensor(m.geom_quat[g], dtype=torch.float32, device=self.device))
        size = torch.tensor(m.geom_size[g], dtype=torch.float32, device=self.device)
        typ = torch.tensor(m.geom_type[g], device=self.device)
        out = []
        for a in range(0, self.lib.num_frames, chunk):
            idx = torch.arange(a, min(a + chunk, self.lib.num_frames), device=self.device)
            ref = self.lib.frame(idx)
            P, R = self.kin.forward(ref['pos'], ref['rot'], ref['q'])[:2]
            Pb, Rb = P[:, bidx], R[:, bidx]  # (n,G,3), (n,G,3,3)
            c = Pb + (Rb @ gpos.unsqueeze(-1)).squeeze(-1)
            Rg = Rb @ gmat  # geom frames
            zax = Rg[..., 2, :]  # world z row: z components of the geom axes
            capsule = c[..., 2] - (zax[..., 2].abs() * size[:, 1]) - size[:, 0]
            sphere = c[..., 2] - size[:, 0]
            box = c[..., 2] - (zax.abs() * size).sum(-1)
            low = torch.where(typ == int(mujoco.mjtGeom.mjGEOM_CAPSULE), capsule,
                              torch.where(typ == int(mujoco.mjtGeom.mjGEOM_BOX), box, sphere))  # fmt: skip
            out.append(torch.relu(-low.min(1).values))
        return torch.cat(out)

    # ---- state IO
    def read_state(self):
        qpos, qvel = self.sim.data.qpos, self.sim.data.qvel
        ra, va = self.root_qadr, self.root_vadr
        rot = quat_to_mat(quat_normalize(qpos[:, ra + 3 : ra + 7].clone()))
        w = (rot @ qvel[:, va + 3 : va + 6].clone().unsqueeze(-1)).squeeze(-1)  # free joint: local -> world
        return {'pos': qpos[:, ra : ra + 3].clone(), 'rot': rot, 'q': qpos[:, self.q_adr].clone(),
                'v': qvel[:, va : va + 3].clone(), 'w': w, 'qd': qvel[:, self.qd_adr].clone()}  # fmt: skip

    def _sanitize(self, s):
        """non-finite worlds -> finite placeholder + (N,) finite mask, no host sync"""
        finite = torch.stack([torch.isfinite(v).flatten(1).all(1) for v in s.values()]).all(0)
        out = {}
        for k, v in s.items():
            fill = torch.eye(3, device=v.device).expand_as(v) if k == 'rot' else torch.zeros_like(v)
            out[k] = torch.where(finite.view(-1, *[1] * (v.dim() - 1)), v, fill)
        return out, finite

    def write_state(self, env_ids, pos, quat, q, v, w_world, qd):
        ra, va = self.root_qadr, self.root_vadr
        w_loc = (quat_to_mat(quat).transpose(-1, -2) @ w_world.unsqueeze(-1)).squeeze(-1)
        qpos, qvel = self.sim.data.qpos[env_ids].clone(), self.sim.data.qvel[env_ids].clone()
        qpos[:, ra : ra + 3], qpos[:, ra + 3 : ra + 7], qpos[:, self.q_adr] = pos, quat, q
        qvel[:, va : va + 3], qvel[:, va + 3 : va + 6], qvel[:, self.qd_adr] = v, w_loc, qd
        self.sim.data.qpos[env_ids] = qpos
        self.sim.data.qvel[env_ids] = qvel

    @property
    def xi(self):
        return self.friction[:, None]

    # ---- reset sampling
    def _start_probs(self):
        c, nb, G = self.cfg, self.lib.num_bins, self.bin_G
        soft = torch.softmax(-c.softmax_temp * G, dim=0)
        if c.softmax_cap > 0:
            soft = cap_probs(soft, c.softmax_cap / nb)
        self.bin_past_w = torch.maximum(self.bin_past_w * 0.999, soft)
        return (
            c.p_uniform / nb + c.p_softmax * soft + c.p_past * self.bin_past_w / self.bin_past_w.sum().clamp_min(1e-12)
        )

    def _sample_start_frames(self, k):
        lib = self.lib
        bins = torch.multinomial(self._start_probs(), k, replacement=True)
        lo, hi = lib.bin_start[bins], lib.bin_end[bins]
        clip_last = lib.ends[lib.bin_clip[bins]] - 1
        hi = torch.minimum(hi, clip_last).clamp_min(lo + 1)
        frames = None
        for _ in range(4):  # redraw starts on retarget glitches (a few tries, no host sync)
            u = torch.rand(k, device=self.device)
            f = (lo + (u * (hi - lo).float()).long()).clamp(max=clip_last - 1).clamp_min(lib.starts[lib.bin_clip[bins]])
            frames = f if frames is None else torch.where(self.glitch[frames], f, frames)
        return frames, bins

    def reset_envs(self, env_ids, frames=None):
        k = len(env_ids)
        if k == 0:
            return
        if frames is None:
            frames, bins = self._sample_start_frames(k)
            if self.start_pool is not None:
                m, pool = self.start_pool
                r = m[env_ids]
                frames = torch.where(r, pool[torch.randint(len(pool), (k,), device=self.device)], frames)
                bins = torch.where(r, self.lib.bin_of(frames), bins)
        else:
            bins = self.lib.bin_of(frames)
        self.sim.reset(env_ids)
        ref = self.lib.frame(frames)
        pos, quat, q, v, w, qd = (ref[x].clone() for x in ('pos', 'quat', 'q', 'v', 'w', 'qd'))
        pos[:, 2] += self.lift[frames]
        q_ref = q.clone()
        if self.cfg.reset_noise and not self.eval_mode:
            lo, hi = self.pose_lo_hi
            r = torch.rand(k, 6, device=self.device) * (hi - lo) + lo
            pos = pos + r[:, :3]
            quat = quat_normalize(quat_mul(quat_from_euler_xyz(r[:, 3], r[:, 4], r[:, 5]), quat))
            lo, hi = self.vel_lo_hi
            r = torch.rand(k, 6, device=self.device) * (hi - lo) + lo
            v, w = v + r[:, :3], w + r[:, 3:]
            lo, hi = self.cfg.joint_pos_range
            q = torch.minimum(torch.maximum(q + torch.rand(k, NJ, device=self.device) * (hi - lo) + lo, self.task.qlo),
                              self.task.qhi)  # fmt: skip
        self.write_state(env_ids, pos, quat, q, v, w, qd)
        self.frame[env_ids], self.ep_len[env_ids] = frames, 0
        self.ep_id[env_ids] = torch.arange(self._next_ep, self._next_ep + k, device=self.device)
        self._next_ep += k
        self.prev_action[env_ids] = self.task.rest_action(q_ref)
        self.ep_bin[env_ids] = bins
        self.ep_disc_ret[env_ids] = 0.0
        self.ep_ret[env_ids] = 0.0

    def reset(self):
        ids = torch.arange(self.num_envs, device=self.device)
        self.reset_envs(ids)
        self._finish_resets(ids)
        return self.state

    def _finish_resets(self, env_ids):
        self.state = self.read_state()
        if len(env_ids):
            s = {kk: vv[env_ids] for kk, vv in self.state.items()}
            o = self.task.obs_clean(s, self.prev_action[env_ids]).unsqueeze(1).expand(-1, self.tcfg.history, -1)
            self.obs_hist[env_ids] = o + self._obs_noise((len(env_ids), self.tcfg.history))
            g = self.task.goal(s, self.ref_future(self.frame[env_ids]))
            if self.goal_buf is None:
                self.goal_buf = g
            else:
                self.goal_buf[env_ids] = g

    def _obs_noise(self, shape):
        return (
            torch.zeros(shape + (OBS_DIM,), device=self.device) if self.eval_mode else self.task.sample_obs_noise(shape)
        )

    # ---- policy inputs
    def ref_future(self, frames):
        return self.lib.frame(self.lib.clamp_to_clip(frames[:, None] + self.future_off, frames))

    def policy_inputs(self):
        return self.obs_hist.flatten(1), self.goal_buf

    # ---- step
    def step(self, action, obs_action=None, ref_override=None):
        """executes `action` (incl. exploration noise) -> pre-reset next state, transition info; finished episodes reset.
        ref_override = (env ids, (n,) bool, reference dict (n,...), its future (n,K,...)): those envs follow and are
        scored against that reference where the bool is set, instead of the library (train_loco sim_plan_frac)"""
        act_obs = action if obs_action is None else obs_action
        frames_next = self.frame + 1
        ref = self.lib.frame(frames_next)
        fut = self.ref_future(frames_next)
        if ref_override is not None:
            ids, on, r1, f1 = ref_override
            for d, o in ((ref, r1), (fut, f1)):
                for k in d:
                    d[k][ids] = torch.where(on.view(-1, *[1] * (o[k].dim() - 1)), o[k], d[k][ids])
        a_sp = self.task.setpoint_action(action, ref['q'])
        self.sim.data.ctrl[:] = self.action_scale * a_sp + self.task.q0
        for _ in range(self.decimation):
            self.sim.step()
        s_next, finite = self._sanitize(self.read_state())
        ref_kin = self.kin_c(ref['pos'], ref['rot'], ref['q'], ref['v'], ref['w'], ref['qd'])
        out = self.task.analytics_fast(s_next, ref, ref_kin, fut, act_obs, self.prev_action)
        r, hard = out['r'], out['hard'] | ~finite
        self.ep_len += 1
        truncated = ((self.lib.remaining(frames_next) <= 0) | (self.ep_len >= self.max_ep_len)) & ~hard
        done = hard | truncated
        self.ep_disc_ret += self.gamma ** (self.ep_len - 1).float() * r
        self.ep_ret += r
        info = {'reward': r, 'terms': out['terms'], 'terminated': hard, 'truncated': truncated, 'frame': self.frame.clone(),
                'ep_id': self.ep_id.clone(), 'ep_len': self.ep_len.clone(), 'diverged': ~finite, 'action_sp': a_sp}  # fmt: skip
        self.frame = frames_next
        self.prev_action = act_obs.clone()
        self.obs_hist = torch.cat(
            [self.obs_hist[:, 1:], (out['obs'] + self._obs_noise((self.num_envs,))).unsqueeze(1)], dim=1
        )
        self.goal_buf = out['goal']
        done_ids = done.nonzero(as_tuple=False).squeeze(-1)
        if len(done_ids):
            start = self.frame[done_ids] - self.ep_len[done_ids]
            horizon = torch.minimum(self.lib.remaining(start), torch.full_like(start, self.max_ep_len)).float()
            max_disc = self.tcfg.max_step_reward * (1 - self.gamma**horizon) / (1 - self.gamma)
            update_bins(self.bin_G, self.bin_visits, self.ep_bin[done_ids], self.ep_disc_ret[done_ids] / max_disc,
                        self.cfg.bin_ema)  # fmt: skip
            info['done_ep_return'] = self.ep_ret[done_ids].clone()
            info['done_ep_len'] = self.ep_len[done_ids].clone()
            info['done_terminated'] = hard[done_ids].clone()
            info['done_norm_return'] = self.ep_ret[done_ids] / (self.tcfg.max_step_reward * horizon.clamp_min(1))
            self.reset_envs(done_ids)
        self._finish_resets(done_ids)
        info['done'] = done
        return s_next, info
