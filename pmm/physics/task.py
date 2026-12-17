"""Geno motion-tracking MDP shared by the simulator and the world-model imagination (tracker pi, objective 2).

State (MuJoCo world frame: x forward, y left, z up):
  pos (B,3) root position      rot (B,3,3) root rotation
  q   (B,69) hinge angles      v (B,3) root linear velocity     w (B,3) root angular velocity (world)
  qd  (B,69) hinge velocities
Flat layout (151): pos 3 | quat wxyz 4 | q 69 | v 3 | w 3 | qd 69

A SuperMimic-style tracking task for the ragdoll: NJ = 69, q0 = 0 (the mean pose, geno_build.json `ref`), dt = 1/60.
Every body is tracked, with a local pose term; tied spine / neck hinges (NA = 57 actions); setpoints are clamped to the
joint ranges with a penalty on the excess (MuJoCo clamps ctrl at the range: the WM and the replay must see what the
simulator does); soft limits 5 deg inside the ranges (equal to them the joint-limit term never fired); uniform
observation noise (a BPTT regulariser, not only sim-to-real); heading 'twist' (the x-axis yaw jumps on lying frames).
Everything is differentiable so the analytic heads can sit on the learned dynamics.
"""

from dataclasses import dataclass

import torch

from pmm.character import geno

from pmm.physics import rotations
from pmm.physics.rotations import (
    heading_mat,
    mat_to_axis_angle,
    mat_to_quat,
    mm,
    mmt,
    mtm,
    mtv,
    mv,
    quat_to_mat,
    rot6d,
    yaw_from_mat,
    yaw_mat,
)

NJ = geno.NJ  # 69
# Tied hinges: in every library frame Spine1 = Spine2 = Spine3 (max 0.008 deg apart), Spine = 0.5 *
# Spine1 (rms 0.04 deg) and Neck1 = Neck (rms 0.11 deg) -- LAFAN1's retarget spreads the spine / neck bend evenly. With
# free hinges these 12 DoF are a null space the data never moves, and pi zig-zagged them onto their limits at ~1-3 % of
# the reward. pi now commands only the master's residual; the slave's residual angle = gain * the master's (the PD
# setpoints and the WM still see all 69 hinges, the slaves follow through their own PD loops).
TIED = {'Spine': ('Spine1', 0.5), 'Spine2': ('Spine1', 1.0), 'Spine3': ('Spine1', 1.0), 'Neck1': ('Neck', 1.0)}
NA = NJ - 3 * len(TIED)  # 57 policy outputs
SDIM = 7 + NJ + 6 + NJ  # 151
OBS_DIM = NJ + NJ + 3 + 3 + NA  # q - q0 | qd | gyro | gravity | previous action = 201
GOAL_FRAME_DIM = 3 + 6 + NJ + NJ + 3 + 3  # dp | 6D | q | qd | v | w (local) = 153
XI_DIM = 1  # sim context: foot friction (domain randomisation off by default -> constant)
# every body: with only BeyondMimic's G1-style subset (Hips, legs, Spine3, Head, arms) the reward left Spine..Spine2,
# Neck, Neck1 and the shoulders' twist free, and pi parked them on their joint limits (on mocap references:
# Neck_z at a limit 91 % of the time, spine z zig-zagging +-15-20 deg, LeftShoulder_z 69 %) -> visibly twisted torso
TRACKED_BODIES = geno.BODIES
LEG_BODIES = ('UpLeg', 'Leg', 'Foot', 'ToeBase')
ARM_BODIES = ('Arm', 'ForeArm', 'Hand')  # body-name suffixes (Left / Right); not the shoulders


@dataclass
class TaskCfg:
    # "res": q_sp = q_ref(t+1) + res_scale * action_scale * a (SuperTrack); "abs": q_sp = q0 + action_scale * a
    action: str = 'res'
    res_scale: float = 1.0
    res_legs: str = 'abs'  # legs absolute around q0, upper body residual
    heading: str = 'twist'
    dt: float = 1.0 / geno.CTRL_HZ
    history: int = 10
    future: int = 10
    w_body_pos: float = 1.0
    w_body_ori: float = 1.0
    w_body_lin: float = 1.0
    w_body_ang: float = 1.0
    w_root_pos: float = 0.5
    w_root_ori: float = 0.5
    w_pose: float = 1.0  # local rotation of every hinged body vs the reference (shoulder twist, residual redundancy)
    w_action_rate: float = -0.1
    w_joint_limit: float = -2.0
    w_sp_excess: float = (
        -1.0
    )  # sum over hinges of (setpoint beyond the joint range, rad)^2: a way back out of the clamp
    soft_margin: float = 0.0873  # rad (5 deg): soft limits = the joint ranges shrunk by this on each side
    std_body_pos: float = 0.3
    std_body_ori: float = 0.4
    std_body_lin: float = 1.0
    std_body_ang: float = 3.14
    std_root_pos: float = 0.3
    std_root_ori: float = 0.4
    std_pose: float = 0.3
    term_z: float = 0.25
    term_tilt: float = 0.8
    soft_temp_z: float = 0.02
    soft_temp_tilt: float = 0.04
    noise_q: float = 0.01  # uniform observation noise (sim and imagination; evaluation sees clean obs)
    noise_qd: float = 0.5
    noise_gyro: float = 0.2
    noise_grav: float = 0.05

    @property
    def max_step_reward(self):
        return self.dt * (
            self.w_body_pos + self.w_body_ori + self.w_body_lin + self.w_body_ang + self.w_root_pos + self.w_root_ori
            + self.w_pose
        )  # fmt: skip


def flat_to_state(x):
    return {
        'pos': x[..., 0:3],
        'rot': quat_to_mat(x[..., 3:7]),
        'q': x[..., 7 : 7 + NJ],
        'v': x[..., 7 + NJ : 10 + NJ],
        'w': x[..., 10 + NJ : 13 + NJ],
        'qd': x[..., 13 + NJ :],
    }


def state_to_flat(s):
    return torch.cat([s['pos'], mat_to_quat(s['rot']), s['q'], s['v'], s['w'], s['qd']], dim=-1)


class Task:
    def __init__(self, kin, limits, action_scale, joint_names, cfg: TaskCfg, device, compile_sizes=()):
        assert cfg.heading in ('xaxis', 'twist') and cfg.action in ('res', 'abs') and cfg.res_legs in ('res', 'abs')
        rotations.HEADING['mode'] = cfg.heading
        self.kin, self.cfg, self.device = kin, cfg, device
        self.compile_sizes, self._compiled = set(compile_sizes), {}
        self.q0 = torch.zeros(NJ, device=device)
        self.qlo, self.qhi = limits[:, 0].to(device), limits[:, 1].to(device)  # MuJoCo ranges (= ctrlrange)
        self.qmin, self.qmax = self.qlo + cfg.soft_margin, self.qhi - cfg.soft_margin  # joint-limit term
        self.action_scale = action_scale.to(device)
        legs = torch.tensor([any(n.split('_')[0].endswith(b) for b in LEG_BODIES) for n in joint_names], device=device)
        self.legs = legs
        self.res_w = torch.full((NJ,), float(cfg.res_scale), device=device)
        self.res_ref = torch.ones(NJ, device=device)
        if cfg.res_legs == 'abs':
            self.res_w[legs], self.res_ref[legs] = 1.0, 0.0
        # action space: the untied hinges in joint order; a tied hinge copies its master's residual angle
        body = [n.rsplit('_', 1)[0] for n in joint_names]
        masters = [i for i, b in enumerate(body) if b not in TIED]
        assert len(masters) == NA
        col = {joint_names[i]: k for k, i in enumerate(masters)}
        src, gain = [], []
        for i, n in enumerate(joint_names):
            b, ax = n.rsplit('_', 1)
            m, g = TIED.get(b, (b, 1.0))
            j = joint_names.index(f'{m}_{ax}')
            src.append(col[f'{m}_{ax}'])
            gain.append(g * float(self.action_scale[j] / self.action_scale[i]))  # in angle: dq_i = g * dq_master
        self.act_src, self.act_gain = torch.tensor(src, device=device), torch.tensor(gain, device=device)
        self.act_legs = legs[masters]  # (NA,) leg actions (absolute)
        self.act_joint = torch.tensor(masters, device=device)
        self.sp_lo, self.sp_hi = (self.qlo - self.q0) / self.action_scale, (self.qhi - self.q0) / self.action_scale
        self.tracked = torch.tensor(kin.body_index(TRACKED_BODIES), device=device)
        hinged = list(geno.BODIES[1:])
        self.pose_body = torch.tensor(kin.body_index(hinged), device=device)
        self.pose_parent = torch.tensor(kin.body_index([geno.BODIES[geno.PARENTS[geno.BODIES.index(b)]] for b in hinged]),
                                        device=device)  # fmt: skip
        self.obs_noise = torch.cat([torch.full((NJ,), cfg.noise_q), torch.full((NJ,), cfg.noise_qd),
                                    torch.full((3,), cfg.noise_gyro), torch.full((3,), cfg.noise_grav),
                                    torch.zeros(NA)]).to(device)  # fmt: skip
        self.gravity = torch.tensor([0.0, 0.0, -1.0], device=device)

    def body_kin(self, s):
        return self.kin.forward(s['pos'], s['rot'], s['q'], s['v'], s['w'], s['qd'])

    def obs_clean(self, s, prev_action):
        gyro = mtv(s['rot'], s['w'])
        grav = mtv(s['rot'], self.gravity.expand_as(s['w']))
        return torch.cat([s['q'] - self.q0, s['qd'], gyro, grav, prev_action], dim=-1)

    def sample_obs_noise(self, shape):
        return (torch.rand(shape + (OBS_DIM,), device=self.device) * 2 - 1) * self.obs_noise

    def setpoint_raw(self, a, q_ref_next):
        """(B,57) policy output, (B,69) next reference hinge angles -> unclamped absolute action (B,69)"""
        a = a[..., self.act_src] * self.act_gain
        if self.cfg.action == 'abs':
            return a
        return self.res_w * a + self.res_ref * ((q_ref_next - self.q0) / self.action_scale)

    def setpoint_action(self, a, q_ref_next):
        """(B,57) policy output, (B,69) next reference hinge angles -> absolute action a_sp (q_sp = q0 + scale * a_sp),
        clamped to the joint ranges as MuJoCo's ctrlrange does: what the simulator, the world model and the replay use"""
        return torch.minimum(torch.maximum(self.setpoint_raw(a, q_ref_next), self.sp_lo), self.sp_hi)

    def rest_action(self, q):
        """(B,69) hinge angles -> (B,57) the action holding them: the legs' absolute value, 0 residual elsewhere
        (the previous action after a reset, so the first action-rate term is not a jump from 0)"""
        a = torch.zeros(q.shape[:-1] + (NA,), device=q.device)
        if self.cfg.res_legs == 'abs' or self.cfg.action == 'abs':
            j = self.act_joint[self.act_legs]
            a[..., self.act_legs] = (q[..., j] - self.q0[j]) / self.action_scale[j]
        return a

    def goal(self, s, ref_future):
        """ref_future tensors (B,K,...) -> (B, K * GOAL_FRAME_DIM), root pose relative to the robot root"""
        R = s['rot'].unsqueeze(-3)
        dp = mtv(R, ref_future['pos'] - s['pos'].unsqueeze(-2))
        pose = torch.cat([dp, rot6d(mtm(R, ref_future['rot']))], dim=-1)
        v_loc = mtv(ref_future['rot'], ref_future['v'])
        w_loc = mtv(ref_future['rot'], ref_future['w'])
        return torch.cat([pose, ref_future['q'], ref_future['qd'], v_loc, w_loc], dim=-1).flatten(-2)

    def state_features(self, s, kin=None):
        if kin is None:
            kin = self.body_kin(s)
        P, Rb, V, W = kin
        H = heading_mat(s['rot'])
        Hb = H.unsqueeze(-3)
        rel = mtv(Hb, P[..., 1:, :] - s['pos'].unsqueeze(-2))
        vel = mtv(Hb, V[..., 1:, :])
        root = torch.cat([s['pos'][..., 2:3], rot6d(mtm(H, s['rot']))], dim=-1)
        return torch.cat([root, mtv(H, s['v']), mtv(s['rot'], s['w']), s['q'] - self.q0, s['qd'], rel.flatten(-2),
                          vel.flatten(-2)], dim=-1)  # fmt: skip

    def body_weights(self, arm_w):
        """per-body weights of the body and pose terms: arm_w on the arm / forearm / hand bodies, 1 elsewhere ->
        (tracked (n,), pose (n - 1,)); None at arm_w = 1 (the plain mean over bodies)"""
        if arm_w == 1.0:
            return None

        def w(names):
            return torch.tensor([arm_w if n.endswith(ARM_BODIES) else 1.0 for n in names], device=self.device)

        return w(TRACKED_BODIES), w(geno.BODIES[1:])

    def reward(self, s, kin, ref, ref_kin, action, prev_action, q_sp_ref=None, body_w=None):
        """q_sp_ref: the hinge reference the setpoint was built on, if not ref['q'] (objective 2 scores against the
        data target while pi follows G's plan); body_w: body_weights (objective 2), a weighted mean over bodies"""
        c = self.cfg
        tr = self.tracked
        P, Rb, V, W = kin[0][..., tr, :], kin[1][..., tr, :, :], kin[2][..., tr, :], kin[3][..., tr, :]
        rP, rR, rV, rW = (
            ref_kin[0][..., tr, :],
            ref_kin[1][..., tr, :, :],
            ref_kin[2][..., tr, :],
            ref_kin[3][..., tr, :],
        )
        pa, Ra, rpa, rRa = s['pos'], s['rot'], ref['pos'], ref['rot']
        # reference bodies re-anchored at the robot root (xy from the robot, z from the reference, yaw aligned)
        D = yaw_mat(yaw_from_mat(mmt(Ra, rRa))).unsqueeze(-3)
        rel_pos = torch.cat([pa[..., :2], rpa[..., 2:3]], dim=-1).unsqueeze(-2) + mv(D, rP - rpa.unsqueeze(-2))
        rel_rot = mm(D, rR)
        avg = lambda e, k: e.mean(-1) if body_w is None else (e * body_w[k]).sum(-1) / body_w[k].sum()  # noqa: E731
        e_pos = avg(((rel_pos - P) ** 2).sum(-1), 0)
        e_ori = avg((mat_to_axis_angle(mmt(rel_rot, Rb)) ** 2).sum(-1), 0)
        e_lin = avg(((rV - V) ** 2).sum(-1), 0)
        e_ang = avg(((rW - W) ** 2).sum(-1), 0)
        e_rpos = ((rpa - pa) ** 2).sum(-1)
        e_rori = (mat_to_axis_angle(mmt(rRa, Ra)) ** 2).sum(-1)
        Rall, rRall = kin[1], ref_kin[1]
        L = mtm(Rall[..., self.pose_parent, :, :], Rall[..., self.pose_body, :, :])  # local rotations
        rL = mtm(rRall[..., self.pose_parent, :, :], rRall[..., self.pose_body, :, :])
        e_pose = avg((mat_to_axis_angle(mtm(rL, L)) ** 2).sum(-1), 1)
        raw = self.setpoint_raw(action, ref['q'] if q_sp_ref is None else q_sp_ref)
        excess = (torch.relu(raw - self.sp_hi) + torch.relu(self.sp_lo - raw)) * self.action_scale
        terms = {
            'body_pos': c.w_body_pos * torch.exp(-e_pos / c.std_body_pos**2),
            'body_ori': c.w_body_ori * torch.exp(-e_ori / c.std_body_ori**2),
            'body_lin': c.w_body_lin * torch.exp(-e_lin / c.std_body_lin**2),
            'body_ang': c.w_body_ang * torch.exp(-e_ang / c.std_body_ang**2),
            'root_pos': c.w_root_pos * torch.exp(-e_rpos / c.std_root_pos**2),
            'root_ori': c.w_root_ori * torch.exp(-e_rori / c.std_root_ori**2),
            'pose': c.w_pose * torch.exp(-e_pose / c.std_pose**2),
            'sp_excess': c.w_sp_excess * (excess**2).sum(-1),
            'action_rate': c.w_action_rate * ((action - prev_action) ** 2).sum(-1),
            'joint_limit': c.w_joint_limit * (torch.relu(s['q'] - self.qmax) + torch.relu(self.qmin - s['q'])).sum(-1),
        }
        return sum(terms.values()) * c.dt, terms

    def termination(self, s, ref):
        """hard (simulator) and soft (imagination) termination of s against ref"""
        c = self.cfg
        ez = (s['pos'][..., 2] - ref['pos'][..., 2]).abs()
        etilt = (s['rot'][..., 2, 2] - ref['rot'][..., 2, 2]).abs()
        hard = (ez > c.term_z) | (etilt > c.term_tilt)
        soft = 1 - (1 - torch.sigmoid((ez - c.term_z) / c.soft_temp_z)) * (
            1 - torch.sigmoid((etilt - c.term_tilt) / c.soft_temp_tilt)
        )
        return hard, soft

    def analytics(self, s, ref, ref_kin, ref_future, action, prev_action, q_sp_ref=None, body_w=None):
        kin = self.body_kin(s)
        r, terms = self.reward(s, kin, ref, ref_kin, action, prev_action, q_sp_ref, body_w)
        hard, soft = self.termination(s, ref)
        return {'kin': kin, 'r': r, 'terms': terms, 'hard': hard, 'soft': soft, 'obs': self.obs_clean(s, action),
                'feats': self.state_features(s, kin), 'goal': self.goal(s, ref_future)}  # fmt: skip

    def features(self, s):
        return self.state_features(s, self.body_kin(s))

    def _maybe_compiled(self, name, fn, *args):
        if args[0]['pos'].shape[0] in self.compile_sizes:
            if name not in self._compiled:
                self._compiled[name] = torch.compile(fn, dynamic=False)
            return self._compiled[name](*args)
        return fn(*args)

    def analytics_fast(self, *args):
        return self._maybe_compiled('analytics', self.analytics, *args)

    def features_fast(self, s):
        return self._maybe_compiled('features', self.features, s)
