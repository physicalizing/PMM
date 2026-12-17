"""The PMM locomotion loop at run time: numpy + three injected networks, the same code as the browser demo's
demo/loco/core.mjs (G's block, the stitch, pi's step in MuJoCo or through the world model, spawn / reset; the bridge
between the ragdoll and G's frame, the task's observation / goal / setpoint, the kinematic tree for the world model's
features).

  infer.sample(role, past, traj_pose, traj_trans, noise) -> x (J*6*T,) float32   G's whole 4-step sampler ('ours' | 'base')
  infer.policy(obs, goal) -> a (57,) float32                                       the tracker pi
  infer.wm(x) -> d float32                                                         the world model's MLP
  noise: init() -> 4 x (J_BANK*6, K+F) float32, next(hop) -> 4 x (J_BANK*6, hop)  the noise bank's draws

Frames: ragdoll state in MuJoCo (x forward, y left, z up); G frame = BVH (Y up, +Z forward, root = world rotation),
p_mj = C p_bvh. State after control step j of a block <-> reference step j + 1 <-> plan frame (j + 1) / 2 at 30 fps.
A state is a dict {pos (3), rot (3,3), quat (4), q (69), v (3), w (3, world), qd (69)} of float64 arrays.
"""

import math

import numpy as np

from .rot import (axis_angle_to_mat, axis_rot, heading_mat, mat_to_quat, quat_normalize, quat_to_mat, repr6d_to_mat,
                  rot6d_cols, slerp_mat)  # fmt: skip

CHAR_MODES = ('physics', 'kinematic', 'wm', 'base')
KIN_MODES = ('kinematic', 'base')  # the character is its G's stitched plan: no pi, no simulator
AX = {'X': 0, 'Y': 1, 'Z': 2}
EVEN = {(0, 1, 2), (1, 2, 0), (2, 0, 1)}
STATE_KEYS = ('pos', 'rot', 'quat', 'q', 'v', 'w', 'qd')


def read_bundle(data, layout):
    """little-endian bundle {name: [offset, dtype, shape]} over bytes -> {name: array}"""
    T = {'f32': '<f4', 'f64': '<f8', 'i32': '<i4'}
    return {
        k: np.frombuffer(data, T[dt], int(np.prod(shape)), off).reshape(shape).copy()
        for k, (off, dt, shape) in layout.items()
    }


def copy_state(s):
    return {k: np.array(v, np.float64) for k, v in s.items()}


def euler_from_mat(R, order):
    """intrinsic Tait-Bryan angles of order (i, j, k)"""
    i, j, k = order
    e = 1 if (i, j, k) in EVEN else -1
    q1 = math.asin(min(max(e * R[i, k], -1 + 1e-6), 1 - 1e-6))
    q0 = math.atan2(-e * R[j, k], R[k, k])
    q2 = math.atan2(-e * R[i, j], R[i, i])
    return q0, q1, q2


class Loco:
    """the model's tables (meta.json of the export) and the analytic parts of the task"""

    def __init__(self, meta, mj_model=None):
        self.meta, self.m = meta, mj_model
        md, t, k = meta['model'], meta['task'], meta['kin']
        self.K, self.F, self.stride = meta['K'], meta['F'], meta['stride']
        self.T = self.K + self.F
        self.NJ, self.NA, self.OBS, self.GOALF = t['NJ'], t['NA'], t['OBS_DIM'], t['GOAL_FRAME_DIM']
        self.history, self.future = t['history'], t['future']
        self.q_adr, self.qd_adr = np.array(md['q_adr']), np.array(md['qd_adr'])
        self.ra, self.va, self.decimation = md['root_qadr'], md['root_vadr'], md['decimation']
        self.hips_lr = md['hips_lr']
        self.body_names = list(md['body_names'])
        self.C = np.array(meta['bridge']['C'], np.float64)
        self.refs = np.array(meta['bridge']['refs'], np.float64).reshape(-1, 3, 3)
        self.orders = [tuple(AX[c] for c in o) for o in meta['bridge']['orders']]
        A = lambda x: np.array(x, np.float64)  # noqa: E731
        self.q0, self.scale = A(t['q0']), A(t['action_scale'])
        self.act_src, self.act_gain = np.array(t['act_src']), A(t['act_gain'])
        self.res_w, self.res_ref, self.sp_lo, self.sp_hi = A(t['res_w']), A(t['res_ref']), A(t['sp_lo']), A(t['sp_hi'])
        self.act_legs, self.act_joint = np.array(t['act_legs'], bool), np.array(t['act_joint'])
        self.k_parent, self.k_off = list(k['parent']), A(k['off']).reshape(-1, 3)
        self.k_O, self.k_hinges = A(k['O']).reshape(-1, 3, 3), k['hinges']
        self.nb = len(k['parent'])
        self.fall = meta['fall']

    # ---- bridge: MuJoCo state <-> G frame
    def state_to_g(self, pos, rot, q):
        """state -> G's local rotations (24,3,3) (BVH frame, root = world) and root (3,) (BVH)"""
        C = self.C
        R = np.empty((24, 3, 3))
        R[0] = C.T @ rot @ C
        for b in range(23):
            L = self.refs[b]
            for a in range(3):
                L = L @ axis_rot(self.orders[b][a], q[3 * b + a])
            R[b + 1] = C.T @ L @ C
        return R, np.array([pos[1], pos[2], pos[0]])

    def g_to_state(self, R, r):
        """G frame (24 rotations, root) -> MuJoCo root pos, root rot, hinge angles q"""
        C = self.C
        Mj = C @ R @ C.T
        q = np.empty(self.NJ)
        for b in range(23):
            q[3 * b : 3 * b + 3] = euler_from_mat(self.refs[b].T @ Mj[b + 1], self.orders[b])
        return np.array([r[2], r[0], r[1]]), Mj[0], q

    def plan_reference(self, R, root, n, n_steps):
        """30 fps plan (n frames, frame 0 = the pivot) -> 60 Hz reference of steps 0 .. n_steps"""
        NJ = self.NJ
        P, Rt, Qp = np.empty((n, 3)), np.empty((n, 3, 3)), np.empty((n, NJ))
        for f in range(n):
            P[f], Rt[f], Qp[f] = self.g_to_state(R[f], root[f])
        ns = n_steps + 2
        Ps, Qs, Rs = np.empty((ns, 3)), np.empty((ns, NJ)), np.empty((ns, 3, 3))
        for s in range(ns):
            a = s / 2
            i0 = min(math.floor(a), n - 2)
            f = a - i0
            Ps[s] = P[i0] + f * (P[i0 + 1] - P[i0])
            Qs[s] = Qp[i0] + f * (Qp[i0 + 1] - Qp[i0])
            Rs[s] = slerp_mat(Rt[i0], Rt[i0 + 1], f)
        N, dt = n_steps + 1, 1 / 60
        ref = {'n': N, 'pos': Ps[:N].copy(), 'rot': Rs[:N].copy(), 'quat': np.empty((N, 4)), 'q': Qs[:N].copy(),
               'v': np.empty((N, 3)), 'w': np.empty((N, 3)), 'qd': np.empty((N, NJ))}  # fmt: skip
        from .rot import mat_to_axis_angle

        for s in range(N):
            lo, hi, h = (0, 1, dt) if s == 0 else (s - 1, s + 1, 2 * dt)
            ref['v'][s] = (Ps[hi] - Ps[lo]) / h
            ref['qd'][s] = (Qs[hi] - Qs[lo]) / h
            ref['w'][s] = mat_to_axis_angle(Rs[hi] @ Rs[lo].T) / h
            ref['quat'][s] = mat_to_quat(ref['rot'][s])
        return ref

    def ref_state(self, ref, k):
        return {key: np.array(ref[key][k], np.float64) for key in STATE_KEYS}

    # ---- task
    def obs_clean(self, s, a):
        """q - q0 | qd | gyro (root frame) | gravity (root frame) | previous action (201)"""
        R = s['rot']
        return np.concatenate([s['q'] - self.q0, s['qd'], R.T @ s['w'], -R[2], np.asarray(a, np.float64)]).astype(
            np.float32
        )

    def goal(self, s, ref, j):
        """reference steps j+1 .. j+future: per frame dp | 6D (columns) | q | qd | v local | w local (153 each)"""
        R, out = s['rot'], []
        for f in range(self.future):
            k = j + 1 + f
            Rk = ref['rot'][k]
            out += [R.T @ (ref['pos'][k] - s['pos']), rot6d_cols(R.T @ Rk), ref['q'][k], ref['qd'][k], Rk.T @ ref['v'][k],
                    Rk.T @ ref['w'][k]]  # fmt: skip
        return np.concatenate(out).astype(np.float32)

    def setpoint(self, a, ref, k):
        """policy output (57) + next reference hinges -> absolute action (69), clamped to the joint ranges"""
        a = np.asarray(a, np.float64)
        raw = self.res_w * (a[self.act_src] * self.act_gain) + self.res_ref * ((ref['q'][k] - self.q0) / self.scale)
        return np.minimum(np.maximum(raw, self.sp_lo), self.sp_hi)

    def rest_action(self, q):
        """the legs' absolute value, 0 residual elsewhere (57)"""
        a = np.zeros(self.NA, np.float32)
        j = self.act_joint[self.act_legs]
        a[self.act_legs] = (q[j] - self.q0[j]) / self.scale[j]
        return a

    # ---- kinematic tree and the world model
    def fk(self, s):
        """body positions / rotations / velocities of a state (24 bodies, MuJoCo world; = MuJoCo's xpos / xmat)"""
        nb = self.nb
        P, R, V, W = np.zeros((nb, 3)), np.zeros((nb, 3, 3)), np.zeros((nb, 3)), np.zeros((nb, 3))
        P[0], R[0], V[0], W[0] = s['pos'], s['rot'], s['v'], s['w']
        PERM = ((1, 2), (2, 0), (0, 1))
        q, qd = s['q'], s['qd']
        for b in range(1, nb):
            p = self.k_parent[b]
            cols = self.k_O[b].T.copy()  # cols[i] = column i of O_b
            wadd = np.zeros(3)
            for j, k in self.k_hinges[b]:
                c, sn = math.cos(q[j]), math.sin(q[j])
                i1, i2 = PERM[k]
                x1, x2 = cols[i1].copy(), cols[i2].copy()
                cols[i1] = c * x1 + sn * x2
                cols[i2] = -sn * x1 + c * x2
                wadd += (R[p] @ cols[k]) * qd[j]
            R[b] = R[p] @ cols.T
            d = R[p] @ self.k_off[b]
            P[b] = P[p] + d
            V[b] = V[p] + np.cross(W[p], d)
            W[b] = W[p] + wadd
        return P, R, V, W

    def features(self, s):
        """the world model's state features (heading frame): z | 6D | v | w local | q | qd | body pos | body vel"""
        P, _, V, _ = self.fk(s)
        H = heading_mat(s['rot'])
        return np.concatenate([[s['pos'][2]], rot6d_cols(H.T @ s['rot']), H.T @ s['v'], s['rot'].T @ s['w'], s['q'] - self.q0,
                               s['qd'], ((P[1:] - s['pos']) @ H).reshape(-1), (V[1:] @ H).reshape(-1)])  # fmt: skip

    def apply_delta(self, s, d):
        """the world model's predicted delta -> next state (quaternion re-orthonormalised)"""
        NJ, d = self.NJ, np.asarray(d, np.float64)
        H = heading_mat(s['rot'])
        R1 = s['rot'] @ axis_angle_to_mat(d[3:6])
        wl = s['rot'].T @ s['w'] + d[9:12]
        quat = mat_to_quat(R1)
        return {'pos': s['pos'] + H @ d[0:3], 'rot': quat_to_mat(quat), 'quat': quat, 'q': s['q'] + d[12 : 12 + NJ],
                'v': s['v'] + H @ d[6:9], 'w': R1 @ wl, 'qd': s['qd'] + d[12 + NJ : 12 + 2 * NJ]}  # fmt: skip

    # ---- MuJoCo state IO
    def read(self, d):
        ra, va = self.ra, self.va
        quat = quat_normalize(d.qpos[ra + 3 : ra + 7])
        rot = quat_to_mat(quat)
        return {'pos': d.qpos[ra : ra + 3].copy(), 'rot': rot, 'quat': quat, 'q': d.qpos[self.q_adr].copy(),
                'v': d.qvel[va : va + 3].copy(), 'w': rot @ d.qvel[va + 3 : va + 6], 'qd': d.qvel[self.qd_adr].copy()}  # fmt: skip

    def write(self, d, s):
        ra, va = self.ra, self.va
        d.qpos[ra : ra + 3] = s['pos']
        d.qpos[ra + 3 : ra + 7] = s['quat']
        d.qvel[va : va + 3] = s['v']
        d.qvel[va + 3 : va + 6] = quat_to_mat(s['quat']).T @ s['w']
        d.qpos[self.q_adr] = s['q']
        d.qvel[self.qd_adr] = s['qd']

    def qpos(self, s):
        """pos | quat | q (76)"""
        quat = s['quat'] if s.get('quat') is not None else mat_to_quat(s['rot'])
        return np.concatenate([s['pos'], quat, s['q']])

    def hip_facing(self, s):
        """the hips' line turned forward, BVH (the facing leash)"""
        P = self.fk({**s, 'v': np.zeros(3), 'w': np.zeros(3), 'qd': np.zeros(self.NJ)})[0]
        lft, rgt = (b - 1 for b in self.hips_lr)  # MuJoCo body id -> tree index
        ax, ay = P[lft, 0] - P[rgt, 0], P[lft, 1] - P[rgt, 1]
        return [-ax, 0.0, ay]


def place(s, yaw_from, xz_from, yaw_to, xz_to):
    """a state (or K history frames) rotated about z by yaw_to - yaw_from around its BVH point xz_from, moved to xz_to"""
    a = yaw_to - yaw_from
    c, sn = math.cos(a), math.sin(a)
    Rz = np.array([[c, -sn, 0.0], [sn, c, 0.0], [0.0, 0.0, 1.0]])
    pos, rot = np.asarray(s['pos']).reshape(-1, 3), np.asarray(s['rot']).reshape(-1, 3, 3)
    t = np.stack([pos[:, 0] - xz_from[1], pos[:, 1] - xz_from[0], pos[:, 2]], -1)
    p = t @ Rz.T
    p[:, 0] += xz_to[1]
    p[:, 1] += xz_to[0]
    R = Rz @ rot
    out = dict(s)
    out['pos'], out['rot'], out['quat'] = p, R, np.stack([mat_to_quat(x) for x in R])
    if pos.shape[0] == 1 and np.ndim(s['pos']) == 1:
        out['pos'], out['rot'], out['quat'] = p[0], R[0], out['quat'][0]
    for k in ('v', 'w'):
        if s.get(k) is not None:
            out[k] = Rz @ s[k]
    return out


class Character:
    def __init__(self, mode):
        if mode not in CHAR_MODES:
            raise ValueError(f'unknown character {mode}')
        self.mode = mode
        self.hist_R = self.hist_root = self.prev = self.state = self.ref = None
        self.data = self.obs_hist = self.action = None
        self.fell = False


class LocoLoop:
    """characters driven by one input stream: plan() every 2 hop control steps (G -> stitched plan -> 60 Hz reference),
    step(j) every control step; all characters share the time-aligned noise bank, rolled by hop after every block"""

    def __init__(self, L, infer, modes, hop=3, blend=2, stitch='continue', noise=None, mujoco=None):
        self.L, self.infer, self.hop, self.blend, self.stitch, self.noise_src = L, infer, hop, blend, stitch, noise
        self.mujoco = mujoco
        self.prev_hop = hop
        self.chars = [Character(md) for md in modes]
        self.Jbank = L.meta['g']['J_bank']
        self.noise = noise.init()
        self.t = 0
        self.history = True
        self.blend_max = L.meta['blend_max']

    @property
    def B(self):
        return len(self.chars)

    def root_xz(self, i):
        p = self.chars[i].state['pos']
        return [float(p[1]), float(p[0])]

    def spawn(self, i, state, hist_R, hist_root, prev=None, lift=0.0):
        L, ch = self.L, self.chars[i]
        ch.hist_R, ch.hist_root, ch.prev, ch.fell = np.array(hist_R), np.array(hist_root), prev, False
        s = copy_state(state)
        if s.get('quat') is None:
            s['quat'] = mat_to_quat(s['rot'])
        s['pos'][2] += lift
        if ch.mode in KIN_MODES:
            ch.data = ch.obs_hist = ch.action = None
            ch.state = s
            return
        if ch.mode == 'physics':
            mj = self.mujoco
            if ch.data is None:
                ch.data = mj.MjData(L.m)
            mj.mj_resetData(L.m, ch.data)
            L.write(ch.data, s)
            ch.state = L.read(ch.data)
        else:
            ch.data = None
            quat = quat_normalize(s['quat'])
            ch.state = {
                'pos': s['pos'],
                'rot': quat_to_mat(quat),
                'quat': quat,
                'q': s['q'],
                'v': s['v'],
                'w': s['w'],
                'qd': s['qd'],
            }
        a0 = L.rest_action(s['q'])
        o0 = L.obs_clean(ch.state, a0)
        ch.obs_hist = np.tile(o0, L.history)
        ch.action = a0

    def reset(self, start, places, i=None):
        """the start snippet placed at places[k] = (BVH xz, BVH yaw) for every character (or only i)"""
        L = self.L
        sxz = [start['state']['pos'][1], start['state']['pos'][0]]
        for k in range(self.B) if i is None else [i]:
            xz, yaw = places[k]
            st = place(start['state'], start['yaw'], sxz, yaw, xz)
            h = place(start['hist'], start['yaw'], sxz, yaw, xz)
            R, root = np.empty((L.K, 24, 3, 3)), np.empty((L.K, 3))
            for f in range(L.K):
                R[f], root[f] = L.state_to_g(h['pos'][f], h['rot'][f], start['hist']['q'][f])
            self.spawn(k, st, R, root, None, start['lift'])
        if i is None:
            self.t = 0

    # ---- one block
    def plan(self, conds):
        """conds[i] = (traj_xz (45,2) relative to the plan's own pivot, traj_q (45,4) wxyz) -> G -> stitched plan -> ref"""
        L, hop = self.L, self.hop
        res = [self.sample_one(c, conds[i]) for i, c in enumerate(self.chars)]
        add = self.noise_src.next(hop)  # roll the bank: plan c reads window columns [c hop, c hop + K + F)
        self.noise = [np.concatenate([old[:, hop:], add[s].reshape(-1, hop)], 1) for s, old in enumerate(self.noise)]
        hp, n_ref = self.prev_hop, hop + L.future // L.stride + 3
        for i, c in enumerate(self.chars):
            R, root = res[i]['R'], res[i]['root']
            if c.prev is not None and self.blend:  # cross-fade: frame k of the new plan = frame hp + k of the old
                Rp, rp = c.prev['R'], c.prev['root']
                if self.stitch == 'continue':
                    R[0], root[0] = Rp[hp], rp[hp]
                for k in range(1, self.blend + 1):
                    wk = k / (self.blend + 1)
                    for jn in range(24):
                        R[k, jn] = slerp_mat(Rp[hp + k, jn], R[k, jn], wk)
                    root[k] = (1 - wk) * rp[hp + k] + wk * root[k]
            c.prev = res[i]
            c.ref = L.plan_reference(R, root, n_ref, L.stride * hop + L.future)
        self.prev_hop = hop

    def sample_one(self, c, cond):
        """the window featurised (G's past: its own history, 6D rows + root; the path condition), G's sampler, decoded:
        plan frames 0 .. hop + max(future / 2 + 2, blend_max) (R (n,24,3,3), root (n,3); G frame, world)"""
        L, g = self.L, self.L.meta['g']
        txz, tq = cond
        base = c.mode == 'base'
        J = g['J_base'] if base else g['J']
        mean = np.array(g['base_root_mean'] if base else g['root_mean'])
        std = np.array(g['base_root_std'] if base else g['root_std'])
        K, F, T = L.K, L.F, L.T
        hR, hr = c.hist_R, c.hist_root
        px, pz = hr[K - 1, 0], hr[K - 1, 2]
        past = np.zeros((J, 6, K), np.float32)
        past[:24] = hR.reshape(K, 24, 9)[:, :, :6].transpose(1, 2, 0)  # first two rows
        r = hr - np.array([px, 0.0, pz])
        past[24, :3] = ((r - mean) / std).T
        tq = np.asarray(tq, np.float64)
        n = np.sqrt((tq * tq).sum(-1))
        w, y = tq[:, 0] / n, tq[:, 2] / n
        tp = np.zeros((6, F), np.float32)
        tp[0], tp[2], tp[4] = 1 - 2 * y * y, 2 * y * w, 1  # rows [1-2y^2, 0, 2yw], [0, 1, 0]
        tt = np.ascontiguousarray(np.asarray(txz, np.float32).T)
        noise = np.stack([b[: J * 6].reshape(J, 6, T) for b in self.noise])
        x = self.infer.sample('base' if base else 'ours', past, tp, tt, noise).reshape(J, 6, T).astype(np.float64)
        n = self.hop + max(L.future // L.stride + 3, self.blend_max + 1)
        t = np.arange(K - 1, K - 1 + n)
        R = repr6d_to_mat(x[:24, :, t].transpose(2, 0, 1))  # (n,24,3,3)
        root = x[24, :3, t] * std + mean
        root[:, 0] += px
        root[:, 2] += pz
        return {'R': R, 'root': root, 'n': n}

    def step(self, j):
        """control step j of the block: physics -> pi tracks reference steps j+1 .. in MuJoCo; wm -> the same pi, the
        world model's next state; kinematic / base -> the reference at j+1. Every second step appends the 30 fps frame
        to G's history."""
        L = self.L
        for c in self.chars:
            if c.mode in KIN_MODES:
                continue
            goal = L.goal(c.state, c.ref, j)
            a = self.infer.policy(c.obs_hist, goal)
            a_sp = L.setpoint(a, c.ref, j + 1)
            if c.mode == 'physics':
                c.data.ctrl[: L.NJ] = L.scale * a_sp + L.q0
                for _ in range(L.decimation):
                    self.mujoco.mj_step(L.m, c.data)
                s1 = L.read(c.data)
            else:
                s1 = self.wm_step(c.state, a_sp)
            o1 = L.obs_clean(s1, a)
            c.obs_hist = np.concatenate([c.obs_hist[L.OBS :], o1])
            c.state, c.action = s1, a
            c.fell = c.fell or s1['pos'][2] < L.fall['lying_z'] or s1['rot'][2, 2] < L.fall['tilt_cos']
        for c in self.chars:
            if c.mode in KIN_MODES:
                c.state = L.ref_state(c.ref, j + 1)
        if j % L.stride == L.stride - 1 and self.history:
            for c in self.chars:
                c.hist_R = np.concatenate([c.hist_R[1:], c.hist_R[-1:]])
                c.hist_root = np.concatenate([c.hist_root[1:], c.hist_root[-1:]])
                if c.mode not in KIN_MODES:
                    c.hist_R[-1], c.hist_root[-1] = L.state_to_g(c.state['pos'], c.state['rot'], c.state['q'])
                else:
                    f = (j + 1) // L.stride
                    c.hist_R[-1], c.hist_root[-1] = c.prev['R'][f], c.prev['root'][f]
        self.t += 1

    def wm_step(self, s, a_sp):
        """features -> MLP -> apply_delta; xi = the nominal foot friction 1"""
        L = self.L
        x = np.concatenate([L.features(s), a_sp, [L.meta['wm']['xi']]]).astype(np.float32)
        return L.apply_delta(s, self.infer.wm(x))


# ---------------------------------------------------------------------------------------------------- noise
class NormalSource:
    """seeded standard normals (xoshiro128** + Box-Muller): the same stream as the browser demo's normalSource(seed)"""

    M = 0xFFFFFFFF

    def __init__(self, seed=0, J=26, T=55):
        self.J, self.T = J, T
        M = self.M
        self.s = [(0x9E3779B9 ^ seed) & M, 0x243F6A88, 0xB7E15162, (0x12345678 + seed) & M]
        for _ in range(16):
            self._u32()
        self.spare = None

    @staticmethod
    def _rotl(x, k):
        return ((x << k) | (x >> (32 - k))) & 0xFFFFFFFF

    def _u32(self):
        a, b, c, d = self.s
        M = self.M
        t = (b << 9) & M
        r = (self._rotl((b * 5) & M, 7) * 9) & M
        c ^= a
        d ^= b
        b ^= c
        a ^= d
        c ^= t
        d = self._rotl(d, 11)
        self.s = [a, b, c, d]
        return r

    def randn(self):
        if self.spare is not None:
            s, self.spare = self.spare, None
            return s
        u = (self._u32() + 1) / 4294967297
        v = self._u32() / 4294967296
        r = math.sqrt(-2 * math.log(u))
        self.spare = r * math.sin(2 * math.pi * v)
        return r * math.cos(2 * math.pi * v)

    def fill(self, n):
        return np.array([self.randn() for _ in range(n)], np.float32)

    def init(self):
        return [self.fill(self.J * 6 * self.T).reshape(self.J * 6, self.T) for _ in range(4)]

    def next(self, hop):
        return [self.fill(self.J * 6 * hop) for _ in range(4)]


class RecordedSource:
    """recorded draws (parity tests): noise0 (4, J*6, T), then per block (4, J*6*hop)"""

    def __init__(self, noise0, draws):
        self.noise0, self.draws, self.b = noise0, draws, 0

    def init(self):
        return [np.array(x, np.float32).reshape(-1, self.noise0.shape[-1]) for x in self.noise0]

    def next(self, hop):
        d = self.draws[self.b]
        self.b += 1
        return [np.array(x, np.float32).reshape(-1) for x in d]
