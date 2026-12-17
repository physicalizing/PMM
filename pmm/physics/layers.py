"""Shared building blocks of the policy, critic and world model: MLPs, running normalisers, and the
mixed-precision switch for their matmuls (set by the trainer)."""

from __future__ import annotations

import contextlib

import torch
import torch.nn as nn

# Mixed precision for the MLP matmuls only (set by the trainer). Integration,
# kinematics, rewards and losses stay in fp32.
AMP = {'enabled': False}
# Data-parallel world size (set by the trainer); normalizer statistics are all-reduced.
DIST = {'world': 1}


def amp_ctx():
    if AMP['enabled']:
        return torch.autocast(device_type='cuda', dtype=torch.bfloat16)
    return contextlib.nullcontext()


def run_mlp(net, x):
    with amp_ctx():
        y = net(x)
    return y.float()


def mlp(inp, hidden, out, act=nn.ELU, out_gain=1.0):
    layers = []
    d = inp
    for h in hidden:
        layers += [nn.Linear(d, h), act()]
        d = h
    last = nn.Linear(d, out)
    if out_gain != 1.0:
        nn.init.orthogonal_(last.weight, gain=out_gain)
        nn.init.zeros_(last.bias)
    layers.append(last)
    return nn.Sequential(*layers)


class Normalizer(nn.Module):
    """Running mean/std. Statistics are buffers, so gradients pass through unchanged."""

    def __init__(self, dim, eps=1e-2, until=None, clip=10.0):
        super().__init__()
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.zeros((), dtype=torch.float64))
        self.eps = eps
        self.until = until
        self.clip = clip

    @torch.no_grad()
    def update(self, x):
        x = x.reshape(-1, x.shape[-1]).float()
        if self.until is not None and self.count >= self.until:
            return
        if DIST['world'] > 1:
            # Identical statistics on every rank: global mean, then global centered variance.
            import torch.distributed as dist

            nt = torch.tensor([float(x.shape[0])], device=x.device, dtype=torch.float64)
            sm = x.sum(0).double()
            dist.all_reduce(nt)
            dist.all_reduce(sm)
            m = (sm / nt).float()
            ss = ((x - m) ** 2).sum(0).double()
            dist.all_reduce(ss)
            v = (ss / nt).float()
            n = float(nt.item())
        else:
            n = x.shape[0]
            m = x.mean(0)
            v = x.var(0, unbiased=False)
        tot = self.count + n
        w = n / tot
        delta = m - self.mean
        self.mean += (w * delta).float()
        # in place, so the buffers keep their storage (CUDA graphs capture addresses); same values as rebinding
        self.var.copy_(self.var * (1 - w) + v * w + delta**2 * (w * (1 - w)))
        self.count.copy_(tot)

    @property
    def std(self):
        return torch.sqrt(self.var + self.eps**2)

    def forward(self, x):
        y = (x - self.mean) / self.std
        if self.clip is not None:
            y = y.clamp(-self.clip, self.clip)
        return y
