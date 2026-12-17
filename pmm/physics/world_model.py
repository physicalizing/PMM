"""World model W: learned dynamics f(s, a, xi) -> s' of the Geno ragdoll (sizes from SuperMimic's Table A.3, state
delta 150), and the state-delta algebra it integrates with."""

from __future__ import annotations

import torch
import torch.nn as nn

from pmm.physics.layers import Normalizer, mlp, run_mlp
from pmm.physics.rotations import axis_angle_to_mat, heading_mat, mat_to_axis_angle, mm, mtm, mtv, mv
from pmm.physics.task import NJ, Task

STATE_DELTA_DIM = 3 + 3 + 3 + 3 + NJ + NJ  # 150


class WorldModel(nn.Module):
    """Deterministic dynamics f(s, a, xi) -> s' with an MLP on heading-frame features.

    The network predicts the normalized state change; integration back to the world
    frame is analytic. Reward, observation and termination heads are analytic
    (pmm.task), so only the dynamics is learned.
    """

    def __init__(self, task: Task, feat_dim: int, xi_dim: int, hidden=(2048, 2048, 2048), norm_eps=1e-3):
        super().__init__()
        self.task = task
        in_dim = feat_dim + NJ + xi_dim
        self.net = mlp(in_dim, hidden, STATE_DELTA_DIM, act=nn.SiLU, out_gain=0.01)
        self.in_norm = Normalizer(in_dim, eps=norm_eps)
        self.out_norm = Normalizer(STATE_DELTA_DIM, eps=1e-4)
        self.xi_dim = xi_dim

    @property
    def err_std(self):
        return self.out_norm.std

    def inputs(self, s, a, xi, feats=None):
        if feats is None:
            feats = self.task.features_fast(s)
        return torch.cat([feats, a, xi], dim=-1)

    def step(self, s, a, xi, feats=None):
        x = self.inputs(s, a, xi, feats)
        d = run_mlp(self.net, self.in_norm(x)) * self.out_norm.std + self.out_norm.mean
        return apply_delta_c(s, d)


def state_delta(s, s1):
    """Change from s to s1 in the parameterization the world model predicts."""
    H = heading_mat(s['rot'])
    return torch.cat(
        [
            mtv(H, s1['pos'] - s['pos']),
            mat_to_axis_angle(mtm(s['rot'], s1['rot'])),
            mtv(H, s1['v'] - s['v']),
            mtv(s1['rot'], s1['w']) - mtv(s['rot'], s['w']),
            s1['q'] - s['q'],
            s1['qd'] - s['qd'],
        ],
        dim=-1,
    )


def apply_delta(s, d):
    H = heading_mat(s['rot'])
    R1 = mm(s['rot'], axis_angle_to_mat(d[..., 3:6]))
    w_loc = mtv(s['rot'], s['w']) + d[..., 9:12]
    return {
        'pos': s['pos'] + mv(H, d[..., 0:3]),
        'rot': R1,
        'v': s['v'] + mv(H, d[..., 6:9]),
        'w': mv(R1, w_loc),
        'q': s['q'] + d[..., 12 : 12 + NJ],
        'qd': s['qd'] + d[..., 12 + NJ :],
    }


def state_error(pred, true):
    """Error of a predicted state, in the true state's heading frame (150 dims)."""
    H = heading_mat(true['rot'])
    return torch.cat(
        [
            mtv(H, pred['pos'] - true['pos']),
            mat_to_axis_angle(mtm(true['rot'], pred['rot'])),
            mtv(H, pred['v'] - true['v']),
            mtv(pred['rot'], pred['w']) - mtv(true['rot'], true['w']),
            pred['q'] - true['q'],
            pred['qd'] - true['qd'],
        ],
        dim=-1,
    )


apply_delta_c = torch.compile(apply_delta, dynamic=False)
state_error_c = torch.compile(state_error, dynamic=False)
state_delta_c = torch.compile(state_delta, dynamic=False)
