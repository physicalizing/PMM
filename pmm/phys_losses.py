"""Differentiable physics terms on G's output, for the paper's control rows "G_kin + artifact losses" and "G_kin + inverse-
dynamics residual loss". Not used by the method or by train.py.

G's frames (rotations, root) -> the 60 Hz reference the decoder would get (Bridge.plan_reference, as the round trip) -> Kinematics.forward: body poses and velocities in the simulator's frame (+z up), differentiable. On them:
  artifact terms (the physics metrics turned into losses, contact masks from the CAPTURED future)
    pen    sum over collision points of relu(-z)^2 (depth below the ground)
    skate  |horizontal velocity|^2 of the foot joints on frames where the captured joint is below FOOT_H
    float  relu(lowest point - TOUCH)^2 on frames where a captured foot joint is below FOOT_H
  residual term: the inverse-dynamics residual (momentum rates minus gravity minus the best contact wrench at the
    collision points within TOUCH, 4-edge pyramid mu = 1, normalised by m g and m g l) squared; the contact forces are
    solved without gradient (batched projected FISTA in place of NNLS) and held constant, the residual's gradient flows
    through the momenta and the contact geometry
"""

import mujoco
import torch

from pmm.rotations import quat_to_mat

TOUCH, FOOT_H, MU, G = 0.03, 0.043, 1.0, 9.81  # as the physics metrics (TOUCH, GEO_FOOT_H)
FEET = ('LeftToeBase', 'RightToeBase')


class BodyGeometry:
    """collision points (box corners, capsule end-cap bottoms, sphere bottoms) and inertia of a MuJoCo character, in torch,
    for bodies from Kinematics.forward (body 0 = the root = MuJoCo body root_body)"""

    def __init__(self, m, device, root_body=1, feet=FEET):
        body, local, rad = [], [], []
        for g in range(m.ngeom):
            if m.geom_bodyid[g] < root_body or not (m.geom_contype[g] or m.geom_conaffinity[g]):
                continue
            Rg = quat_to_mat(torch.tensor(m.geom_quat[g], dtype=torch.float64))
            pg, s, t = torch.tensor(m.geom_pos[g], dtype=torch.float64), m.geom_size[g], m.geom_type[g]
            if t == mujoco.mjtGeom.mjGEOM_BOX:
                pts = [[a * s[0], b * s[1], c * s[2]] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]
                r = 0.0
            elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
                pts, r = [[0.0, 0.0, -s[1]], [0.0, 0.0, s[1]]], s[0]
            elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
                pts, r = [[0.0, 0.0, 0.0]], s[0]
            else:
                raise NotImplementedError(f'geom type {t}')
            for p in pts:
                body.append(m.geom_bodyid[g] - root_body)
                local.append(pg + Rg @ torch.tensor(p, dtype=torch.float64))  # in the body frame
                rad.append(r)
        f32 = dict(dtype=torch.float32, device=device)
        self.pt_body = torch.tensor(body, device=device)
        self.pt_local = torch.stack(local).to(**f32)
        self.pt_down = torch.tensor(rad, **f32)  # a capsule / sphere point is the centre: its bottom is r lower
        nb = m.nbody - root_body
        bodies = range(root_body, root_body + nb)
        self.mass = torch.tensor(m.body_mass[root_body:], **f32)
        self.ipos = torch.tensor(m.body_ipos[root_body:], **f32)
        Ri = quat_to_mat(torch.tensor(m.body_iquat[root_body:], **f32))
        self.inertia = Ri @ torch.diag_embed(torch.tensor(m.body_inertia[root_body:], **f32)) @ Ri.transpose(-1, -2)
        self.feet = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) - root_body for n in feet]
        assert len(self.mass) == nb and min(self.feet) >= 0 and list(bodies)[-1] == m.nbody - 1
        s = 1.0 / (1 + MU * MU) ** 0.5
        self.edges = torch.tensor([[MU, 0, 1], [-MU, 0, 1], [0, MU, 1], [0, -MU, 1]], **f32) * s

    def points(self, P, R):
        """bodies (...,nb,3), (...,nb,3,3) -> collision points (...,NP,3)"""
        Pb, Rb = P[..., self.pt_body, :], R[..., self.pt_body, :, :]
        x = Pb + (Rb @ self.pt_local.unsqueeze(-1)).squeeze(-1)
        return torch.cat([x[..., :2], x[..., 2:] - self.pt_down.unsqueeze(-1)], -1)

    def momentum(self, P, R, V, W):
        """bodies' poses and origin velocities -> centre of mass c, linear momentum p, angular momentum k about c (...,3)"""
        r = (R @ self.ipos.unsqueeze(-1)).squeeze(-1)  # body origin -> its centre of mass, world
        x, v = P + r, V + torch.cross(W, r, dim=-1)
        M = self.mass.sum()
        c = (self.mass.unsqueeze(-1) * x).sum(-2) / M
        p = (self.mass.unsqueeze(-1) * v).sum(-2)
        Iw = R @ self.inertia @ R.transpose(-1, -2)
        k = (self.mass.unsqueeze(-1) * torch.cross(x - c.unsqueeze(-2), v, dim=-1)).sum(-2) + (
            Iw @ W.unsqueeze(-1)
        ).squeeze(-1).sum(-2)
        return c, p, k


def decode(bridge, kin, R_bvh, root_bvh):
    """G frames (B,T,24,3,3), (B,T,3) at 30 fps -> bodies at 60 Hz (B,2T-1,nb,...): P, R, V, W (simulator frame)"""
    n = 2 * (R_bvh.shape[1] - 1)
    ref = bridge.plan_reference(R_bvh, root_bvh, n - 1)
    return kin.forward(ref['pos'], ref['rot'], ref['q'], ref['v'][:, :n], ref['w'][:, :n], ref['qd'][:, :n])


def artifact_terms(geo, gen, gt):
    """gen / gt: (P, R, V, W) of G's frames and of the captured ones -> dict pen, skate, float (means)"""
    P, R, V, _ = gen
    pts = geo.points(P, R)
    z = pts[..., 2]
    pen = torch.relu(-z).square().sum(-1).mean()
    planted = gt[0][..., geo.feet, 2] < FOOT_H  # (B,T,feet) from the captured motion
    vf = V[..., geo.feet, :2].square().sum(-1)
    skate = (vf * planted).sum() / planted.sum().clamp_min(1)
    any_c = planted.any(-1)
    flo = (torch.relu(z.min(-1).values - TOUCH).square() * any_c).sum() / any_c.sum().clamp_min(1)
    return dict(pen=pen, skate=skate, float=flo)


def artifact_sums(geo, gen, planted):
    """artifact_terms' numerators on a chunk of windows, planted (B,T,feet) the captured feet below FOOT_H: the terms are
    their sums over the chunks / artifact_counts of all windows' planted"""
    P, R, V, _ = gen
    z = geo.points(P, R)[..., 2]
    vf = V[..., geo.feet, :2].square().sum(-1)
    any_c = planted.any(-1)
    return dict(pen=torch.relu(-z).square().sum(), skate=(vf * planted).sum(),
                float=(torch.relu(z.min(-1).values - TOUCH).square() * any_c).sum())  # fmt: skip


def artifact_counts(planted):
    """artifact_terms' denominators: (window, frame) pairs, planted feet, frames with a planted foot"""
    return dict(pen=planted.shape[0] * planted.shape[1], skate=planted.sum().clamp_min(1),
                float=planted.any(-1).sum().clamp_min(1))  # fmt: skip


@torch.no_grad()
def nnls_fista(A, b, iters=150):
    """min |A x - b|^2, x >= 0, batched: A (N,6,n), b (N,6) -> x (N,n); projected FISTA with the step 1 / |A A^T|"""
    At = A.transpose(-1, -2)
    L = torch.linalg.eigvalsh(A @ At)[..., -1].clamp_min(1e-9).unsqueeze(-1)
    x = torch.zeros(A.shape[0], A.shape[2], device=A.device, dtype=A.dtype)
    y, t = x, 1.0
    for _ in range(iters):
        g = (At @ ((A @ y.unsqueeze(-1)).squeeze(-1) - b).unsqueeze(-1)).squeeze(-1)
        xn = (y - g / L).clamp_min(0.0)
        tn = (1 + (1 + 4 * t * t) ** 0.5) / 2
        y, x, t = xn + ((t - 1) / tn) * (xn - x), xn, tn
    return x


def residual_term(geo, gen, height, fps=60.0, reduce=torch.mean):
    """the squared inverse-dynamics residual wrench (body weights), mean over frames 1 .. T-2 (reduce=torch.sum: the
    numerator of that mean, B (T-2) the denominator)"""
    P, R, V, W = gen
    c, p, k = geo.momentum(P, R, V, W)
    M = geo.mass.sum()
    Wt = M * G
    dp = (p[:, 2:] - p[:, :-2]) * (fps / 2)
    dk = (k[:, 2:] - k[:, :-2]) * (fps / 2)
    up = torch.tensor([0.0, 0.0, 1.0], device=P.device)
    want = torch.cat([(dp + Wt * up) / Wt, dk / (Wt * height)], -1).flatten(0, 1)  # (N,6)
    pts = geo.points(P[:, 1:-1], R[:, 1:-1]).flatten(0, 1)  # (N,NP,3)
    on = (pts[..., 2] < TOUCH).to(pts.dtype)
    r = (pts - c[:, 1:-1].flatten(0, 1).unsqueeze(-2)).unsqueeze(-2)  # (N,NP,1,3)
    e = geo.edges.expand(r.shape[:-2] + geo.edges.shape)  # (N,NP,4,3)
    cols = torch.cat([e, torch.cross(r.expand_as(e), e, dim=-1) / height], -1) * on[..., None, None]
    A = cols.flatten(1, 2).transpose(-1, -2)  # (N,6,4NP)
    lam = nnls_fista(A.detach().float(), want.detach().float())
    res = want - (A @ lam.unsqueeze(-1)).squeeze(-1)
    return reduce(res.square().sum(-1))
