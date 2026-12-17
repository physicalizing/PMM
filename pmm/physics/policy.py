"""Tracking policy pi (motion encoder -> tanh latent -> decoder with proprioception) and its critic (sizes from
SuperMimic's Table A.3; Geno: 69 hinges)."""

from __future__ import annotations

import torch
import torch.nn as nn

from pmm.physics.layers import Normalizer, mlp, run_mlp
from pmm.physics.task import NA


class Policy(nn.Module):
    """Motion encoder -> tanh latent -> shared decoder with proprioception."""

    def __init__(
        self, obs_dim, goal_dim, latent=32, enc_hidden=(2048, 1024, 512, 256), dec_hidden=(2048, 1024, 512, 256)
    ):
        super().__init__()
        self.obs_norm = Normalizer(obs_dim)
        self.goal_norm = Normalizer(goal_dim)
        self.encoder = mlp(goal_dim, enc_hidden, latent)
        self.decoder = mlp(latent + obs_dim, dec_hidden, NA, out_gain=0.01)  # tied hinges: task.TIED

    def encode(self, goal):
        return torch.tanh(run_mlp(self.encoder, self.goal_norm(goal)))

    def forward(self, obs, goal):
        z = self.encode(goal)
        return run_mlp(self.decoder, torch.cat([z, self.obs_norm(obs)], dim=-1))


class Critic(nn.Module):
    """heads > 1: independent value MLPs on one input normalizer (unused: heads = 1)"""

    def __init__(self, in_dim, hidden=(256, 128), heads=1):
        super().__init__()
        self.norm = Normalizer(in_dim)
        self.heads = heads
        self.net = mlp(in_dim, hidden, 1) if heads == 1 else nn.ModuleList(mlp(in_dim, hidden, 1) for _ in range(heads))

    def forward(self, x):
        """(..., in_dim) -> (...) for one head, (..., heads) for an ensemble"""
        y = self.norm(x)
        if self.heads == 1:
            return run_mlp(self.net, y).squeeze(-1)
        return torch.cat([run_mlp(n, y) for n in self.net], dim=-1)
