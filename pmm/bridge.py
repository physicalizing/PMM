"""Differentiable map between the generator's pose space and the ragdoll's state space (torch).

  br = Bridge(geno.load_spec('assets/geno_build.json'), 'cuda')
  R_bvh, root_bvh = br.state_to_g(pos, rot, q)            # physical state -> G frame (history)
  pos, rot, q = br.g_to_state(R_bvh, root_bvh)            # G frame -> ragdoll root + hinge angles
  ref = br.plan_reference(R_bvh, root_bvh, n_steps)       # 30 fps plan (frame 0 = pivot) -> 60 Hz reference with
                                                          # velocities, the dict PhysLibrary.frame returns

G frame: BVH world, Y-up, +Z forward; local rotations (B,..,24,3,3), root = world rotation; root position m.
Ragdoll (MuJoCo): x forward, y left, z up, q = 69 hinge angles: R_local = ref_k Rot_a1(q1) Rot_a2(q2) Rot_a3(q3) in the
per-joint intrinsic Euler order of geno_build.json (geno.py), R_mj = C R_bvh C^T, p_mj = C p_bvh (C = geno.C_YUP).
Euler angles of an intrinsic Tait-Bryan sequence (i, j, k), e = +1 for an even permutation of (x, y, z), else -1:
  b = asin(e R_ik), a = atan2(-e R_jk, R_kk), c = atan2(-e R_ij, R_ii)       (e.g. XYZ: asin(R02), atan2(-R12, R22) ..)
The build keeps every middle angle at P99.9 <= 56 deg, far from the asin singularity at 90 deg.
Velocities of a plan: q and the root are interpolated to 60 Hz (linear; root rotation by half the relative rotation),
then v, qd = forward differences and w = log(R_{t+1} R_t^T) / dt (world), last step repeated.
"""

import torch

from pmm.character import geno
from pmm.physics.rotations import axis_angle_to_mat, mat_to_axis_angle, mat_to_quat

AX = {'X': 0, 'Y': 1, 'Z': 2}


def euler_from_mat(R, order):
    """(...,3,3), intrinsic order 'XYZ'-like -> (...,3) angles in that order"""
    i, j, k = (AX[c] for c in order)
    e = 1.0 if (i, j, k) in ((0, 1, 2), (1, 2, 0), (2, 0, 1)) else -1.0
    b = torch.asin((e * R[..., i, k]).clamp(-1 + 1e-6, 1 - 1e-6))
    a = torch.atan2(-e * R[..., j, k], R[..., k, k])
    c = torch.atan2(-e * R[..., i, j], R[..., i, i])
    return torch.stack([a, b, c], -1)


def axis_rot(k, angle):
    """principal-axis rotation matrices (...,3,3) about axis k by angle (...)"""
    c, s = torch.cos(angle), torch.sin(angle)
    o, z = torch.ones_like(c), torch.zeros_like(c)
    rows = {
        0: [[o, z, z], [z, c, -s], [z, s, c]],
        1: [[c, z, s], [z, o, z], [-s, z, c]],
        2: [[c, -s, z], [s, c, z], [z, z, o]],
    }[k]
    return torch.stack([torch.stack(r, -1) for r in rows], -2)


class Bridge:
    def __init__(self, spec, device):
        self.C = torch.tensor(geno.C_YUP, dtype=torch.float32, device=device)
        self.refs = torch.stack([torch.tensor(spec['joints'][n]['ref'], dtype=torch.float32, device=device)
                                 for n in geno.HINGED])  # (23,3,3) MuJoCo frame  # fmt: skip
        self.orders = [spec['joints'][n]['order'] for n in geno.HINGED]

    def _to_mj(self, R):
        return self.C @ R @ self.C.T

    def _to_bvh(self, R):
        return self.C.T @ R @ self.C

    def state_to_g(self, pos, rot, q):
        """(...,3) m, (...,3,3), (...,69) MuJoCo -> local rotations (...,24,3,3) and root (...,3) in the G frame"""
        loc = [rot]
        for b, order in enumerate(self.orders):
            R = self.refs[b]
            for a, ax in enumerate(order):
                R = R @ axis_rot(AX[ax], q[..., 3 * b + a])
            loc.append(R)
        return self._to_bvh(torch.stack(loc, -3)), torch.einsum('ab,...a->...b', self.C, pos)  # C^T pos

    def g_to_state(self, R_bvh, root_bvh):
        """local rotations (...,24,3,3), root (...,3) in the G frame -> MuJoCo root pos, root rot, q (...,69)"""
        R = self._to_mj(R_bvh)
        D = self.refs.transpose(-1, -2) @ R[..., 1:, :, :]
        q = torch.cat([euler_from_mat(D[..., b, :, :], o) for b, o in enumerate(self.orders)], -1)
        return torch.einsum('ab,...b->...a', self.C, root_bvh), R[..., 0, :, :], q

    def plan_reference(self, R_bvh, root_bvh, n_steps, fps=30.0, rate=geno.CTRL_HZ):
        """30 fps plan (B,T,24,3,3), (B,T,3) with frame 0 = the pivot -> 60 Hz reference dict, steps 0..n_steps"""
        pos, rot, q = self.g_to_state(R_bvh, root_bvh)
        up = int(round(rate / fps))
        a = torch.arange(n_steps + 2, device=pos.device) / up  # plan-frame coordinate of every 60 Hz step (+1 for diff)
        i0 = a.floor().long().clamp(max=pos.shape[1] - 2)
        f = (a - i0).view(1, -1)
        lerp = lambda x: x[:, i0] + f.view(1, -1, *([1] * (x.dim() - 2))) * (x[:, i0 + 1] - x[:, i0])  # noqa: E731
        P, Q = lerp(pos), lerp(q)
        R0, R1 = rot[:, i0], rot[:, i0 + 1]
        Rr = R0 @ axis_angle_to_mat(f[..., None] * mat_to_axis_angle(R0.transpose(-1, -2) @ R1))
        dt = 1.0 / rate
        # central differences (forward at step 0), as ref_library's library velocities that pi is trained on: forward
        # differences held the velocity piecewise constant over each plan frame (qd error 2.0 vs 0.77 rad/s)
        cd = lambda x: torch.cat([(x[:, 1:2] - x[:, :1]) / dt, (x[:, 2:] - x[:, :-2]) / (2 * dt)], 1)  # noqa: E731
        v, qd = cd(P), cd(Q)
        w = torch.cat([mat_to_axis_angle(Rr[:, 1:2] @ Rr[:, :1].transpose(-1, -2)) / dt,
                       mat_to_axis_angle(Rr[:, 2:] @ Rr[:, :-2].transpose(-1, -2)) / (2 * dt)], 1)  # fmt: skip
        n = n_steps + 1
        return {
            'pos': P[:, :n],
            'rot': Rr[:, :n],
            'quat': mat_to_quat(Rr[:, :n]),
            'q': Q[:, :n],
            'v': v,
            'w': w,
            'qd': qd,
        }
