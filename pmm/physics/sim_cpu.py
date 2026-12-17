"""Batched Geno ragdoll tracking on CPU MuJoCo: B independent MjData stepped in a Python loop, pi's inputs in CPU torch.

  env = CpuTrackingEnv(64, TaskCfg(), 'assets')
  ref = reference(qpos, env.tcfg.dt, env.tcfg.future)   # (B,T,7+NJ) 60 Hz timeline -> PhysLibrary.frame-style dict
  out = track(env, pol, ref, T)                          # closed loop from step 0 to the end, falls reset

sim_gpu.py's semantics on CPU for Geno: geno_scene.xml, geno.TIMESTEP / TAU_MAX / KP, the pelvis' local z axis is up
(TILT_COS test on rot[:, 2, 2]), the floor lift in float32. Ragdoll holds the model side, so a world-model runner can
share it.

The paper's independent tracker (pi_ind) runs in CPU MuJoCo, not the MuJoCo Warp every policy was trained in. This
mirrors sim_gpu.TrackingSimEnv's evaluation semantics (eval_mode, reset_noise off) and an open-loop tracking step
without mjlab / mujoco_warp:
  model   geno_scene.xml with mjlab's MujocoCfg as sim_gpu sets it (timestep 1/240, Newton, iterations 10,
          ls_iterations 20, mjlab's defaults otherwise: tolerance 1e-8, ls_tolerance 0.01, pyramidal cone,
          implicitfast, jacobian auto; MujocoCfg.apply copied as apply_mujoco_cfg), 4 physics steps per 60 Hz control;
          domain randomisation off (foot friction 1; pi reads no xi). No nconmax / njmax caps (Warp: 48 / 300)
  state   read_state / write_state of sim_gpu on float64 qpos / qvel, cast to float32 (Warp's precision): the free
          joint's v is world, its angular velocity local in qvel and world in the state dict
  reset   reset_envs' eval path: mj_resetData (zero warm start, ctrl, act: mjwarp.reset_data), the reference state
          lifted out of the floor (sim_gpu._floor_lift's geom rule, on the frame itself), prev_action =
          task.rest_action(q_ref); then _finish_resets: the observation history = obs_clean(s, prev_action) repeated,
          noise-free (eval_mode)
  step    a = pi(history, task.goal(s, ref[t+1 .. t+F])), ctrl = action_scale *
          task.setpoint_action(a, q_ref[t+1]) + q0 (action_scale = 0.25 TAU_MAX / KP per joint), 4 mj_step, history
          <- obs_clean(s1, a) with the raw output a
Falls: root below LYING_Z or the pelvis z axis' world-z below TILT_COS; not counted while the reference itself is
lying / tipped within +-FALL_PAD steps; checked online at every step; the
character is reset onto the reference state of that step (fresh history, as a reset does) and the run continues.
track(fall_reset=False) keeps a fallen character running. A world MuJoCo flags as unstable (bad qpos /
qvel / qacc warnings: mj_step resets it to qpos0) or a non-finite state counts as a fall whatever the reference does
and is always reset. Not mirrored: Warp's contact caps and float32 integration.
"""

import os

import mujoco
import numpy as np
import torch

from pmm.character import geno
from pmm.character.kinematics import Kinematics
from pmm.physics.rotations import mat_to_axis_angle, mat_to_quat, quat_normalize, quat_to_mat
from pmm.physics.task import NA, NJ, OBS_DIM, Task

# fall criterion of the closed-loop evaluation
LYING_Z = 0.25  # m: root (Hips) below this = lying (standing ~0.85, deep crouch ~0.45)
TILT_COS = 0.4  # pelvis z axis . world up below this (> 66 deg) = tipped over
FALL_PAD = 15  # steps (0.25 s): a sim fall counts only if the reference is not lying / tipped within this window
UP_AXIS = 2  # the pelvis' local axis that points up: Geno's z
BAD = (mujoco.mjtWarning.mjWARN_BADQPOS, mujoco.mjtWarning.mjWARN_BADQVEL, mujoco.mjtWarning.mjWARN_BADQACC)


def apply_mujoco_cfg(m):
    """mjlab.sim.MujocoCfg(timestep=geno.TIMESTEP, iterations=10, ls_iterations=20).apply(m), copied (mjlab/sim/sim.py):
    the options sim_gpu's Simulation runs with"""
    m.opt.jacobian = mujoco.mjtJacobian.mjJAC_AUTO
    m.opt.cone = mujoco.mjtCone.mjCONE_PYRAMIDAL
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.solver = mujoco.mjtSolver.mjSOL_NEWTON
    m.opt.timestep = geno.TIMESTEP
    m.opt.impratio = 1.0
    m.opt.gravity[:] = (0.0, 0.0, -9.81)
    m.opt.iterations = 10
    m.opt.tolerance = 1e-8
    m.opt.ls_iterations = 20
    m.opt.ls_tolerance = 0.01
    m.opt.ccd_iterations = 50


def reference(qpos, dt, future):
    """(B,T,7+NJ) 60 Hz timeline, step 0 = the reset state -> PhysLibrary.frame's dict over T + future steps.
    On a timeline that already holds the start frame: central differences, one-sided
    at the ends; past the end the last frame is held with its velocities, as PhysLibrary.clamp_to_clip holds a clip's
    last frame"""
    pos, quat, q = qpos[..., :3], quat_normalize(qpos[..., 3:7]), qpos[..., 7:]
    rot = quat_to_mat(quat)
    cd = lambda x: torch.cat([(x[:, 1:2] - x[:, :1]) / dt, (x[:, 2:] - x[:, :-2]) / (2 * dt),  # noqa: E731
                              (x[:, -1:] - x[:, -2:-1]) / dt], 1)  # fmt: skip
    w = torch.cat([mat_to_axis_angle(rot[:, 1:2] @ rot[:, :1].transpose(-1, -2)) / dt,
                   mat_to_axis_angle(rot[:, 2:] @ rot[:, :-2].transpose(-1, -2)) / (2 * dt),
                   mat_to_axis_angle(rot[:, -1:] @ rot[:, -2:-1].transpose(-1, -2)) / dt], 1)  # fmt: skip
    ref = {'pos': pos, 'rot': rot, 'quat': quat, 'q': q, 'v': cd(pos), 'w': w, 'qd': cd(q)}
    pad = lambda x: torch.cat([x, x[:, -1:].expand(-1, future, *x.shape[2:])], 1)  # noqa: E731
    return {k: pad(v) for k, v in ref.items()}


def ref_down(z, up_z, pad=FALL_PAD):
    """(B,T) reference root height, UP axis' world-z -> (B,T) bool: the reference is lying / tipped within +-pad steps"""
    down = ((z < LYING_Z) | (up_z < TILT_COS)).float()[:, None]
    return torch.nn.functional.max_pool1d(down, 2 * pad + 1, stride=1, padding=pad)[:, 0] > 0


def sanitize(s):
    """sim_gpu._sanitize, copied: non-finite worlds -> finite placeholder + (B,) finite mask"""
    finite = torch.stack([torch.isfinite(v).flatten(1).all(1) for v in s.values()]).all(0)
    out = {}
    for k, v in s.items():
        fill = torch.eye(3).expand_as(v) if k == 'rot' else torch.zeros_like(v)
        out[k] = torch.where(finite.view(-1, *[1] * (v.dim() - 1)), v, fill)
    return out, finite


def tracking_errors(kin, qpos, ref_qpos, bodies):
    """(B,T,7+NJ) executed and reference qpos, body ids -> (B,T) m: body (mean world position error of the bodies), local
    (the same in each root's own frame: the pose without the drift), root (root position error)"""
    fk = lambda p, R, x: kin.forward(p, R, x[..., 7:])[0][..., bodies, :]  # noqa: E731
    p, pr = qpos[..., :3], ref_qpos[..., :3]
    R, Rr = quat_to_mat(quat_normalize(qpos[..., 3:7])), quat_to_mat(quat_normalize(ref_qpos[..., 3:7]))
    P, Pr = fk(p, R, qpos), fk(pr, Rr, ref_qpos)
    loc = lambda P_, p_, R_: (P_ - p_.unsqueeze(-2)) @ R_  # noqa: E731  (row vectors: R^T (P - p))
    return {'body': (P - Pr).norm(dim=-1).mean(-1), 'local': (loc(P, p, R) - loc(Pr, pr, Rr)).norm(dim=-1).mean(-1),
            'root': (p - pr).norm(dim=-1)}  # fmt: skip


class Ragdoll:
    """the model side a CPU MuJoCo or a world-model runner shares: MjModel with mjlab's options, kinematics, hinge
    addresses, action scale and Task as sim_gpu builds them, the floor lift, pi's reset convention"""

    def __init__(self, num_envs, task_cfg, assets):
        self.num_envs = n = num_envs
        self.tcfg = task_cfg
        self.m = m = mujoco.MjModel.from_xml_path(os.path.join(assets, 'geno_scene.xml'))
        apply_mujoco_cfg(m)
        root = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, 'Hips')
        self.kin = Kinematics(m, 'cpu', root_body=root)
        jr = m.body_jntadr[root]
        self.root_qadr, self.root_vadr = int(m.jnt_qposadr[jr]), int(m.jnt_dofadr[jr])
        hinge_ids = list(range(jr + 1, jr + 1 + NJ))
        self.joint_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) for j in hinge_ids]
        assert self.joint_names == self.kin.joint_names and m.nu == NJ
        self.q_adr = torch.tensor([m.jnt_qposadr[j] for j in hinge_ids])
        self.qd_adr = torch.tensor([m.jnt_dofadr[j] for j in hinge_ids])
        jid_to_k = {j: k for k, j in enumerate(hinge_ids)}
        assert [jid_to_k[m.actuator_trnid[a, 0]] for a in range(m.nu)] == list(range(NJ)), 'actuators in joint order'
        lim = torch.tensor(m.jnt_range[hinge_ids], dtype=torch.float32)
        body_of = [nm.rsplit('_', 1)[0] for nm in self.joint_names]
        self.action_scale = torch.tensor([0.25 * geno.TAU_MAX[b] / geno.KP[b] for b in body_of])
        self.up_axis = UP_AXIS
        self.task = Task(self.kin, lim, self.action_scale, self.joint_names, task_cfg, 'cpu')
        self.prev_action = torch.zeros(n, NA)
        self.obs_hist = torch.zeros(n, task_cfg.history, OBS_DIM)
        self.state = None
        # sim_gpu._floor_lift's collision geoms (every geom on a ragdoll body)
        g = [i for i in range(m.ngeom) if m.geom_bodyid[i] > 0]
        names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, int(m.geom_bodyid[i])) for i in g]
        self.g_body = torch.tensor(self.kin.body_index(names))
        self.g_pos = torch.tensor(m.geom_pos[g], dtype=torch.float32)
        self.g_mat = quat_to_mat(torch.tensor(m.geom_quat[g], dtype=torch.float32))
        self.g_size = torch.tensor(m.geom_size[g], dtype=torch.float32)
        self.g_type = torch.tensor(m.geom_type[g])

    def floor_lift(self, pos, rot, q):
        """(k,) poses -> (k,) m to raise them so that no collision geom is below z = 0 (sim_gpu._floor_lift, copied)"""
        P, R = self.kin.forward(pos, rot, q)[:2]
        Pb, Rb = P[:, self.g_body], R[:, self.g_body]
        c = Pb + (Rb @ self.g_pos.unsqueeze(-1)).squeeze(-1)
        zax = (Rb @ self.g_mat)[..., 2, :]  # world z row: z components of the geom axes
        size, typ = self.g_size, self.g_type
        capsule = c[..., 2] - (zax[..., 2].abs() * size[:, 1]) - size[:, 0]
        sphere = c[..., 2] - size[:, 0]
        box = c[..., 2] - (zax.abs() * size).sum(-1)
        low = torch.where(typ == int(mujoco.mjtGeom.mjGEOM_CAPSULE), capsule,
                          torch.where(typ == int(mujoco.mjtGeom.mjGEOM_BOX), box, sphere))  # fmt: skip
        return torch.relu(-low.min(1).values)

    def lifted(self, fr):
        """reference frames -> their root position raised out of the floor (reset_envs)"""
        pos = fr['pos'].clone()
        pos[:, 2] += self.floor_lift(fr['pos'], fr['rot'], fr['q'])
        return pos

    def finish_reset(self, env_ids, q_ref):
        """pi's side of a reset (self.state set): prev_action = rest_action(q_ref) (reset_envs), the history =
        obs_clean(s, prev_action) repeated, noise-free (_finish_resets in eval_mode)"""
        self.prev_action[env_ids] = self.task.rest_action(q_ref)
        s = {k: v[env_ids] for k, v in self.state.items()}
        self.obs_hist[env_ids] = self.task.obs_clean(s, self.prev_action[env_ids]).unsqueeze(1).expand(
            -1, self.tcfg.history, -1)  # fmt: skip


class CpuTrackingEnv(Ragdoll):
    def __init__(self, num_envs, task_cfg, assets):
        super().__init__(num_envs, task_cfg, assets)
        n, m = num_envs, self.m
        self.datas = [mujoco.MjData(m) for _ in range(n)]
        self.decimation = int(round(1.0 / geno.CTRL_HZ / geno.TIMESTEP))
        self.qpos, self.qvel = np.zeros((n, m.nq)), np.zeros((n, m.nv))  # float64 mirrors of the worlds
        self.n_bad = np.zeros(n, dtype=np.int64)  # MuJoCo's bad-state warning counts per world (reset zeroes them)

    # ---- state IO (sim_gpu's, on the numpy mirrors)
    def read_state(self):
        qpos, qvel = torch.from_numpy(self.qpos).float(), torch.from_numpy(self.qvel).float()
        ra, va = self.root_qadr, self.root_vadr
        rot = quat_to_mat(quat_normalize(qpos[:, ra + 3 : ra + 7]))
        w = (rot @ qvel[:, va + 3 : va + 6].unsqueeze(-1)).squeeze(-1)  # free joint: local -> world
        return {'pos': qpos[:, ra : ra + 3], 'rot': rot, 'q': qpos[:, self.q_adr], 'v': qvel[:, va : va + 3], 'w': w,
                'qd': qvel[:, self.qd_adr]}  # fmt: skip

    def write_state(self, env_ids, pos, quat, q, v, w_world, qd):
        ra, va = self.root_qadr, self.root_vadr
        w_loc = (quat_to_mat(quat).transpose(-1, -2) @ w_world.unsqueeze(-1)).squeeze(-1)
        e = env_ids.numpy()
        qpos, qvel = torch.from_numpy(self.qpos[e]), torch.from_numpy(self.qvel[e])
        qpos[:, ra : ra + 3], qpos[:, ra + 3 : ra + 7], qpos[:, self.q_adr] = pos.double(), quat.double(), q.double()
        qvel[:, va : va + 3], qvel[:, va + 3 : va + 6], qvel[:, self.qd_adr] = v.double(), w_loc.double(), qd.double()
        self.qpos[e], self.qvel[e] = qpos.numpy(), qvel.numpy()
        for i in e.tolist():
            self.datas[i].qpos[:], self.datas[i].qvel[:] = self.qpos[i], self.qvel[i]

    # ---- reset / step
    def reset(self, env_ids, fr):
        """env ids (k,) onto reference frames fr (dict of (k,..) PhysLibrary.frame fields): reset_envs' eval path, then
        _finish_resets (state of every world, fresh history of the reset ones)"""
        for i in env_ids.tolist():
            mujoco.mj_resetData(self.m, self.datas[i])
        self.n_bad[env_ids.numpy()] = 0  # mj_resetData zeroes the warning counters
        self.write_state(env_ids, self.lifted(fr), fr['quat'], fr['q'], fr['v'], fr['w'], fr['qd'])
        self.state = self.read_state()
        self.finish_reset(env_ids, fr['q'])

    def step(self, a_sp):
        """(B,NJ) absolute setpoint actions -> ctrl = action_scale * a_sp + q0, `decimation` physics steps per world ->
        next state (sanitized), (B,) bool: worlds MuJoCo flagged unstable or non-finite"""
        c = (self.action_scale * a_sp + self.task.q0).double().numpy()
        bad = np.zeros(self.num_envs, dtype=bool)
        for i, d in enumerate(self.datas):
            d.ctrl[:] = c[i]
            mujoco.mj_step(self.m, d, nstep=self.decimation)
            self.qpos[i], self.qvel[i] = d.qpos, d.qvel
            nb = sum(d.warning[k].number for k in BAD)
            bad[i], self.n_bad[i] = nb != self.n_bad[i], nb
        s1, finite = sanitize(self.read_state())
        return s1, torch.from_numpy(bad) | ~finite


def state_qpos(s):
    return torch.cat([s['pos'], mat_to_quat(s['rot']), s['q']], -1)


@torch.no_grad()
def track(env, pol, ref, T, fall_reset=True):
    """pi (pol(obs, goal) -> action) tracks ref (reference()'s dict, (B,T+F,..)) from its step 0 through T - 1 ->
    qpos (B,T,7+NJ) executed (step 0 = the reset state; a fall step logs the fallen state, the reset state follows),
    fall (B,T) bool (with fall_reset: fall events; without: every fallen step), diverged (B,T) bool. env: a Ragdoll
    with reset(ids, frames) and step(a_sp) -> (next state, (B,) bad)"""
    B, F, task, u = env.num_envs, env.tcfg.future, env.task, env.up_axis
    dn = ref_down(ref['pos'][:, :T, 2], ref['rot'][:, :T, 2, u])
    ids = torch.arange(B)
    at = lambda t, i: {k: v[i, t] for k, v in ref.items()}  # noqa: E731
    env.reset(ids, at(0, ids))
    qpos = torch.zeros(B, T, 7 + NJ)
    fall, div = torch.zeros(B, T, dtype=torch.bool), torch.zeros(B, T, dtype=torch.bool)
    qpos[:, 0] = state_qpos(env.state)
    for t in range(T - 1):
        s = env.state
        fut = {k: v[:, t + 1 : t + 1 + F] for k, v in ref.items()}
        a = pol(env.obs_hist.flatten(1), task.goal(s, fut))
        s1, bad = env.step(task.setpoint_action(a, ref['q'][:, t + 1]))
        env.obs_hist = torch.cat([env.obs_hist[:, 1:], task.obs_clean(s1, a).unsqueeze(1)], 1)
        env.state = s1
        qpos[:, t + 1] = state_qpos(s1)
        down = (s1['pos'][:, 2] < LYING_Z) | (s1['rot'][:, 2, u] < TILT_COS)
        fall[:, t + 1], div[:, t + 1] = (down & ~dn[:, t + 1]) | bad, bad
        r = (fall[:, t + 1] if fall_reset else bad).nonzero()[:, 0]
        if len(r):
            env.reset(r, at(t + 1, r))
    return {'qpos': qpos, 'fall': fall, 'diverged': div}
