"""Batched, differentiable forward kinematics of the Geno ragdoll: a floating base with several hinges per body.

  kin = Kinematics(mj_model, 'cuda')               # robot subtree of the root free joint
  P, R, V, W = kin.forward(pos, rot, q, v, w, qd)   # (...,nb,3) (...,nb,3,3) (...,nb,3) (...,nb,3), world frame

A tree kinematics with several hinges per body (Geno has three). MuJoCo applies a body's joints in order, each about its axis in the frame already rotated by the
previous ones: R_body = R_parent O_body Rot_a1(q1) Rot_a2(q2) Rot_a3(q3), and the world axis of hinge h is column a_h
of R_parent O_body Rot_a1 .. Rot_ah. Angular velocity W = W_parent + sum_h axis_h qd_h; hinges sit at the body origin,
so V = V_parent + W_parent x (P - P_parent) (velocity of the body frame origin, mjlab's body_link_*_vel_w).
Unrolled per body with closed-form rotations about principal axes, so torch.compile fuses it.
"""

import mujoco
import numpy as np
import torch

from pmm.physics.rotations import quat_to_mat


class Kinematics:
    def __init__(self, m, device, root_body=1):
        assert m.jnt_type[m.body_jntadr[root_body]] == mujoco.mjtJoint.mjJNT_FREE
        bodies = [root_body] + [b for b in range(root_body + 1, m.nbody) if m.body_rootid[b] == root_body]
        assert bodies == list(range(root_body, root_body + len(bodies)))
        self.nb = len(bodies)
        self.body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b).split('/')[-1] for b in bodies]
        j_root = m.body_jntadr[root_body]
        self.parent = [0] + [int(m.body_parentid[b] - root_body) for b in bodies[1:]]
        self.hinges = [[]]  # per body: [(joint index among the hinges, principal axis k)]
        for b in bodies[1:]:
            hs = []
            for j in range(m.body_jntadr[b], m.body_jntadr[b] + m.body_jntnum[b]):
                assert m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and np.allclose(m.jnt_pos[j], 0.0)
                ax = m.jnt_axis[j]
                k = int(np.abs(ax).argmax())
                assert np.isclose(ax[k], 1.0) and np.isclose(np.abs(ax).sum(), 1.0), f'joint {j}: axis {ax}'
                hs.append((int(j - j_root - 1), k))
            self.hinges.append(hs)
        self.joint_names = [
            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j).split('/')[-1]
            for j in range(j_root + 1, j_root + 1 + sum(len(h) for h in self.hinges))
        ]
        self.off = [torch.tensor(m.body_pos[b], dtype=torch.float32, device=device) for b in bodies]
        self.O = [quat_to_mat(torch.tensor(m.body_quat[b], dtype=torch.float32, device=device)) for b in bodies]

    def body_index(self, names):
        return [self.body_names.index(n) for n in names]

    @staticmethod
    def _mv(R, x):
        return (R * x.unsqueeze(-2)).sum(-1)

    @staticmethod
    def _mm(A, B):
        return (A.unsqueeze(-1) * B.unsqueeze(-3)).sum(-2)

    def forward(self, root_pos, root_rot, q, root_lin_vel=None, root_ang_vel=None, qd=None):
        """root (...,3) / (...,3,3), q (...,NJ) [, root velocities (...,3), qd (...,NJ)] -> P, R [, V, W]"""
        with_vel = root_lin_vel is not None
        P, R = [root_pos] + [None] * (self.nb - 1), [root_rot] + [None] * (self.nb - 1)
        if with_vel:
            V, W = [root_lin_vel] + [None] * (self.nb - 1), [root_ang_vel] + [None] * (self.nb - 1)
        for b in range(1, self.nb):
            p = self.parent[b]
            Rp = R[p]
            cols = [self.O[b][:, i].expand(q.shape[:-1] + (3,)) for i in range(3)]  # columns of O Rot..Rot
            w_add = 0.0
            for j, k in self.hinges[b]:
                c, s = torch.cos(q[..., j : j + 1]), torch.sin(q[..., j : j + 1])
                i1, i2 = [(1, 2), (2, 0), (0, 1)][k]
                cols[i1], cols[i2] = c * cols[i1] + s * cols[i2], -s * cols[i1] + c * cols[i2]
                if with_vel:
                    w_add = w_add + self._mv(Rp, cols[k]) * qd[..., j : j + 1]
            Rc = self._mm(Rp, torch.stack(cols, -1))
            Pc = P[p] + self._mv(Rp, self.off[b])
            P[b], R[b] = Pc, Rc
            if with_vel:
                V[b] = V[p] + torch.cross(W[p], Pc - P[p], dim=-1)
                W[b] = W[p] + w_add
        out = (torch.stack(P, -2), torch.stack(R, -3))
        if with_vel:
            out = out + (torch.stack(V, -2), torch.stack(W, -2))
        return out
