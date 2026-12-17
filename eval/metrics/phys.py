"""Physical plausibility of 60 Hz motion on the Geno ragdoll (MuJoCo, CPU; numpy / scipy / mujoco only).

  python -m eval.metrics.phys <cell dir with closed_loop.npz>... [--xml assets/geno.xml --stand assets/stand_geno.npz]
  -> <cell dir>/phys_metrics.json (per-character means, then the mean over characters)

Velocities by central differences of qpos (mj_differentiatePos):
  F_res / M_res  inverse-dynamics residual wrench: momentum rates (mj_subtreeVel, central differences) minus gravity minus
                 the NNLS contact wrench at the collision points within TOUCH = 3 cm of the ground (box corners, capsule
                 end caps, sphere bottoms), 4-edge pyramid, mu = 1. |f| / (m g) and |n| / (m g l), % of body weight;
                 l = the collision model's vertical extent in the captured standing frame (assets/stand_geno.npz).
                 Frames whose differences reach a boundary or an invalid frame (after a fall) are not scored
  Float          share of frames in a flight phase (no collision point within TOUCH) longer than the ballistic time
                 2 v_z / g of the centre of mass at take-off
  Energy         translational + rotational kinetic energy of every body over the total mass, J/kg
  Sliding        horizontal speed of the toe joints (the ball of the foot) on frames where the joint is below 4.3 cm
                 (its height above a flat sole + 1.5 cm), cm/s
  Pen            share of frames whose lowest collision point is more than 1 cm / 2 cm below the ground (the table
                 reports the 2 cm share, pen2_frac)
"""

import argparse
import json
import os
import sys

import mujoco
import numpy as np
from scipy.optimize import nnls

FPS = 60.0
PEN_H = (0.01, 0.02)  # m: depths below the ground counted as penetration (Pen at 1 and 2 cm)
GEO_FEET, GEO_FOOT_H = ('LeftToeBase', 'RightToeBase'), 0.043  # the toe joint 2.8 cm above the flat sole + 1.5 cm

# ---------------------------------------------------------------------------------------------------------------------
# residual wrench (the primary judge)
MU = 1.0  # friction coefficient of the simulation (geom friction 1)
TOUCH = 0.03  # m: a collision point within this height of the ground can push
G = 9.81
_SIGNS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
_EDGES = np.array([[MU, 0, 1], [-MU, 0, 1], [0, MU, 1], [0, -MU, 1]]) / np.sqrt(1 + MU * MU)


def contact_points(m, d):
    """world points (N, 3) of the collision shapes that can touch a flat floor"""
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        p, R, s = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3), m.geom_size[g]
        t = m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            pts.append(p - [0, 0, s[0]])
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            pts += [p + e * s[1] * R[:, 2] - [0, 0, s[0]] for e in (-1, 1)]
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            pts += list(p + (_SIGNS * s) @ R.T)
    return np.array(pts)


def residual_wrench(m, qpos, fps, height):
    """qpos (T, nq) -> dict(force (T,3) in body weights, torque (T,3) in body weight x height, com (T,3) m,
    n_contact (T,)); the residual is the momentum change that gravity and the contact forces cannot supply"""
    T, dt = len(qpos), 1.0 / fps
    d = mujoco.MjData(m)
    qvel = np.zeros((T, m.nv))
    for t in range(T):
        a, b = qpos[max(t - 1, 0)], qpos[min(t + 1, T - 1)]
        mujoco.mj_differentiatePos(m, qvel[t], (min(t + 1, T - 1) - max(t - 1, 0)) * dt, a, b)
    mass = m.body_subtreemass[1]
    p, k, com, pts = np.zeros((T, 3)), np.zeros((T, 3)), np.zeros((T, 3)), []
    for t in range(T):
        d.qpos[:], d.qvel[:] = qpos[t], qvel[t]
        mujoco.mj_kinematics(m, d)
        mujoco.mj_comPos(m, d)
        mujoco.mj_comVel(m, d)
        mujoco.mj_subtreeVel(m, d)
        p[t], k[t], com[t] = mass * d.subtree_linvel[1], d.subtree_angmom[1], d.subtree_com[1]
        c = contact_points(m, d)
        pts.append(c[c[:, 2] < TOUCH])
    idx = np.clip(np.arange(T)[:, None] + [-1, 1], 0, T - 1)
    span = ((idx[:, 1] - idx[:, 0]) * dt)[:, None]
    dp, dk = (p[idx[:, 1]] - p[idx[:, 0]]) / span, (k[idx[:, 1]] - k[idx[:, 0]]) / span
    W = mass * G
    force, torque, nc = np.zeros((T, 3)), np.zeros((T, 3)), np.zeros(T, int)
    for t in range(T):
        w = np.concatenate([(dp[t] - mass * np.array([0, 0, -G])) / W, dk[t] / (W * height)])
        c = pts[t]
        nc[t] = len(c)
        if len(c):
            r = c - com[t]
            cols = [np.concatenate([e, np.cross(ri, e) / height]) for ri in r for e in _EDGES]
            A = np.stack(cols, 1)
            lam, _ = nnls(A, w)
            w = w - A @ lam
        force[t], torque[t] = w[:3], w[3:]
    return dict(force=force, torque=torque, com=com, n_contact=nc)


def standing_height(m, qpos):
    """the collision model's vertical extent (m) at qpos: the highest point of any collision shape minus the lowest"""
    d = mujoco.MjData(m)
    d.qpos[:] = qpos
    mujoco.mj_kinematics(m, d)
    top = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == 0 or not (m.geom_contype[g] or m.geom_conaffinity[g]):
            continue
        z, R, s, t = d.geom_xpos[g, 2], d.geom_xmat[g].reshape(3, 3), m.geom_size[g], m.geom_type[g]
        if t == mujoco.mjtGeom.mjGEOM_SPHERE:
            top.append(z + s[0])
        elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
            top.append(z + abs(R[2, 2]) * s[1] + s[0])
        elif t == mujoco.mjtGeom.mjGEOM_BOX:
            top.append(z + np.abs(R[2]) @ s)
    return float(max(top) - contact_points(m, d)[:, 2].min())


class PhysBody:
    """a MuJoCo character (free root = body 1) and the per-frame metrics of its 60 Hz motion. l (M_res) from the captured
    standing frame stand_qpos, or given as height; stand_src is recorded with the results"""

    def __init__(self, xml, feet=GEO_FEET, foot_h=GEO_FOOT_H, stand_qpos=None, height=None, stand_src=''):
        self.m = m = mujoco.MjModel.from_xml_path(xml)
        self.d = mujoco.MjData(m)
        self.mass = float(m.body_subtreemass[1])
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in feet]
        assert min(self.feet) > 0, f'feet {feet} not all in {xml}'
        self.foot_h = foot_h
        assert (stand_qpos is None) != (height is None), 'give the standing frame (stand_qpos) or the height, not both'
        self.height = float(height) if height is not None else standing_height(m, np.asarray(stand_qpos, np.float64))
        self.stand_src = stand_src if stand_qpos is not None else 'given'
        assert self.height > 1.0, f'standing height {self.height:.2f} m: not a standing frame'

    def metrics(self, qpos, valid=None):
        """qpos (T,nq) at 60 Hz, valid (T,) frames to score (e.g. before a fall) -> per-frame arrays over the scored
        frames: f_res, m_res (fractions of body weight), stance (a contact point within TOUCH), energy (J/kg), float_,
        pen1 / pen2 (bool), skate (m/s, one entry per planted foot joint and frame), root_speed (m/s, horizontal speed of
        the free root); res_t / frame_t: the frame indices of f_res, m_res, stance / of energy, float_, pen1, pen2,
        root_speed"""
        m, d, T = self.m, self.d, len(qpos)
        valid = np.ones(T, bool) if valid is None else valid.astype(bool)
        r = residual_wrench(m, qpos, FPS, self.height)
        rows = np.arange(2, T - 2)
        rows = rows[np.all([valid[rows + o] for o in range(-2, 3)], 0)]  # momentum rate needs frames t-2 .. t+2
        f_res, m_res = np.linalg.norm(r['force'][rows], axis=1), np.linalg.norm(r['torque'][rows], axis=1)
        # energy, floor, feet: the same central-difference velocities
        qvel = np.zeros((T, m.nv))
        for t in range(1, T - 1):
            mujoco.mj_differentiatePos(m, qvel[t], 2.0 / FPS, qpos[t - 1], qpos[t + 1])
        vz, energy, low = np.zeros(T), np.zeros(T), np.zeros(T)
        near_foot, foot_v = np.zeros((T, len(self.feet)), bool), np.zeros((T, len(self.feet)))
        mass_b, inertia_b = m.body_mass[1:], m.body_inertia[1:]
        for t in range(1, T - 1):
            d.qpos[:], d.qvel[:] = qpos[t], qvel[t]
            mujoco.mj_kinematics(m, d)
            mujoco.mj_comPos(m, d)
            mujoco.mj_comVel(m, d)
            mujoco.mj_subtreeVel(m, d)
            vz[t] = d.subtree_linvel[1, 2]
            # cvel = (angular, linear) of each body at its tree's centre of mass, world frame
            w, v0 = d.cvel[1:, :3], d.cvel[1:, 3:]
            v = v0 + np.cross(w, d.xipos[1:] - d.subtree_com[m.body_rootid[1:]])  # at each body's centre of mass
            wl = np.einsum('bji,bj->bi', d.ximat[1:].reshape(-1, 3, 3), w)  # in the principal frame
            energy[t] = 0.5 * ((mass_b * (v * v).sum(1)).sum() + (inertia_b * wl * wl).sum()) / self.mass
            low[t] = contact_points(m, d)[:, 2].min()
            for j, fb in enumerate(self.feet):  # the foot joint (body origin), as a point of its body
                near_foot[t, j] = d.xpos[fb, 2] < self.foot_h
                foot_v[t, j] = np.linalg.norm((v[fb - 1] + np.cross(w[fb - 1], d.xpos[fb] - d.xipos[fb]))[:2])
        fl = np.zeros(T, bool)  # flight phases longer than ballistic
        air = low > TOUCH  # the same tolerance as the contact points of F_res
        air[[0, T - 1]] = False
        t = 1
        while t < T - 1:
            if air[t]:
                e = t
                while e < T - 1 and air[e]:
                    e += 1
                fl[t:e] = np.arange(e - t) / FPS > max(0.0, 2 * vz[t] / G)
                t = e
            else:
                t += 1
        frames = np.arange(1, T - 1)[valid[1 : T - 1]]
        return dict(
            f_res=f_res,
            m_res=m_res,
            stance=r['n_contact'][rows] > 0,
            energy=energy[frames],
            float_=fl[frames],
            pen1=low[frames] < -PEN_H[0],
            pen2=low[frames] < -PEN_H[1],
            skate=foot_v[frames][near_foot[frames]],
            root_speed=np.linalg.norm(qvel[frames, :2], axis=1),
            res_t=rows,
            frame_t=frames,
        )  # fmt: skip  (a free root's qvel[:3] is its world linear velocity)


def summarize(per_char):
    """per-character metric dicts -> means over characters of their frame means, and pooled frame percentiles"""
    out = {}
    pool = {k: np.concatenate([c[k] for c in per_char]) for k in per_char[0]}
    for k in ('f_res', 'm_res'):
        out[k + '_pct'] = float(np.mean([100 * c[k].mean() for c in per_char if len(c[k])]))
        out[k + '_p90'], out[k + '_p99'] = (float(100 * np.percentile(pool[k], q)) for q in (90, 99))
        st = pool['stance']
        out[k + '_stance_pct'] = float(100 * pool[k][st].mean()) if st.any() else None
        out[k + '_flight_pct'] = float(100 * pool[k][~st].mean()) if (~st).any() else None
    out['float_frac'] = float(np.mean([c['float_'].mean() for c in per_char]))
    out['energy_jkg'] = float(np.mean([c['energy'].mean() for c in per_char]))
    out['pen1_frac'] = float(np.mean([c['pen1'].mean() for c in per_char]))
    out['pen2_frac'] = float(np.mean([c['pen2'].mean() for c in per_char]))
    out['skate_cms'] = float(np.mean([100 * c['skate'].mean() for c in per_char if len(c['skate'])]))
    out['frames'] = int(sum(len(c['energy']) for c in per_char))
    return out


def main(argv=None):
    here = os.path.dirname(os.path.abspath(__file__))
    assets = os.path.join(here, '..', '..', 'assets')
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('dirs', nargs='+', help='cell dirs with closed_loop.npz (qpos at 60 Hz, fell_row in 30 fps rows)')
    ap.add_argument('--xml', default=os.path.join(assets, 'geno.xml'))
    ap.add_argument('--feet', default=','.join(GEO_FEET), help='foot joints (bodies) for Sliding')
    ap.add_argument('--foot-h', type=float, default=GEO_FOOT_H, help='m: a foot joint below this height is planted')
    ap.add_argument(
        '--stand',
        default=os.path.join(assets, 'stand_geno.npz'),
        help='npz with qpos (nq,) of the captured standing frame and src (where it comes from)',
    )
    args = ap.parse_args(argv)
    st = np.load(args.stand)
    body = PhysBody(args.xml, args.feet.split(','), args.foot_h, stand_qpos=st['qpos'], stand_src=str(st['src']))
    for d in args.dirs:
        z = np.load(os.path.join(d, 'closed_loop.npz'))
        qpos, fell = z['qpos'].astype(np.float64), z['fell_row'] if 'fell_row' in z else None
        length = z['length'] if 'length' in z else np.full(len(qpos), qpos.shape[1])
        per_char = []
        for e in range(len(qpos)):
            n = int(length[e])
            valid = np.ones(n, bool)
            if fell is not None and fell[e] >= 0:
                valid[2 * int(fell[e]) :] = False  # fell_row: 30 fps rows of the route; qpos: 60 Hz control steps
            per_char.append(body.metrics(qpos[e, :n], valid))
        res = dict(
            summarize(per_char),
            xml=os.path.basename(args.xml),
            mass_kg=body.mass,
            height_m=body.height,
            stand_src=body.stand_src,
            touch_m=TOUCH,
            feet=args.feet,
            foot_h=args.foot_h,
            characters=len(qpos),
        )
        with open(os.path.join(d, 'phys_metrics.json'), 'w') as fh:
            json.dump(res, fh, indent=1)
        print(d, json.dumps(res))
    return 0


if __name__ == '__main__':
    sys.exit(main())
