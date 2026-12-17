"""Generator data: the Geno library on the GPU, history + future windows, canonicalisation and augmentation.

  lib = GLibrary('data/library.npz', 'cuda', K=10, F=45)
  batch = lib.batch(1024, gen)                    # dict(data (B,J+1,6,T), cond {...}) in G's model layout

Library (scripts/build_library.py): 60 fps, every clip and its mirror; a window is K + F = 55 frames at 30 fps taken
with stride 2 from either frame phase (no interpolation). Per window, BVH frame (Y-up, +Z forward):
  root xz relative to the pivot frame K-1 (y absolute); traj_xz = the root path smoothed with sigma 0 / 3 / 6 frames
  @ 30 fps (p = .5 / .25 / .25, smoothed over the whole clip so window edges are not boundaries) relative to the
  pivot; traj_quat = one of the two traj_pose smoothings; random yaw theta ~ U[0, 2pi) on the root rotation, the traj
  quaternions and all xz; the last F frames of traj are the condition. 6D = first two matrix rows; root normalised by
  root_mean / root_std; contact_row=True appends a foot-contact row (zeroed in the past), an older layout
  (off in the paper model).
"""

import numpy as np
import torch
from scipy.ndimage import gaussian_filter1d

from pmm import nn_transforms

STRIDE = 2  # 60 fps library -> 30 fps windows
TRAJ_SIGMAS = (0, 3, 6)  # frames @ 30 fps for traj_xz smoothing
TRAJ_P = (0.5, 0.25, 0.25)


class GLibrary:
    def __init__(self, path, device, K, F, contact_row=False):
        z = np.load(path)
        self.K, self.F, self.T, self.device = K, F, K + F, device
        self.contact_row = contact_row  # G's layout: a contact row after the root row (unused)
        self.names = [str(n) for n in z['names']]
        starts, lengths = z['starts'], z['lengths']
        self.clip_starts, self.clip_lengths = starts, lengths
        t = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=device)  # noqa: E731
        self.rot, self.root = t(z['rot']), t(z['root'])  # (N,24,4) wxyz, (N,3) m
        self.contact = t(z['contact'])  # (N,2)
        self.traj_pose = t(z['traj_pose'])  # (N,2,4)
        self.offsets, self.parents = t(z['offsets']), torch.as_tensor(z['parents'], device=device)
        self.bodies = [str(b) for b in z['bodies']]
        xz = np.zeros((len(TRAJ_SIGMAS),) + z['root'].shape[:1] + (2,), np.float32)
        for s0, n in zip(starts, lengths):
            seg = z['root'][s0 : s0 + n][:, [0, 2]].astype(np.float64)
            for i, sigma in enumerate(TRAJ_SIGMAS):
                xz[i, s0 : s0 + n] = gaussian_filter1d(seg, sigma * STRIDE, axis=0, mode='nearest') if sigma else seg
        self.traj_xz = t(xz)  # (3,N,2)
        span = (self.T - 1) * STRIDE
        self.starts = t(
            np.concatenate([s0 + np.arange(n - span) for s0, n in zip(starts, lengths) if n > span]), torch.long
        )
        self.toes = [self.bodies.index('LeftToeBase'), self.bodies.index('RightToeBase')]
        self.root_mean = torch.zeros(3, device=device)
        self.root_std = torch.ones(3, device=device)

    def restrict(self, tag):
        """keep only windows whose frames all lie inside a datasets.py tag's ranges (mirror copies included), e.g.
        'locomotion': G trains on ControlOperators' trajectory-control ranges while the physics keeps every clip"""
        from pmm import datasets

        mask = np.zeros(len(self.rot), bool)
        for clip, a, b in datasets.ranges(tag):
            for name in (clip, clip + '_mirror'):
                if name in self.names:
                    i = self.names.index(name)
                    s0 = int(self.clip_starts[i])
                    mask[s0 + a : s0 + min(b, int(self.clip_lengths[i]))] = True
        cs = np.concatenate([[0], np.cumsum(mask)])
        span = (self.T - 1) * STRIDE
        s = self.starts.cpu().numpy()
        self.starts = self.starts[torch.as_tensor((cs[s + span + 1] - cs[s]) == span + 1, device=self.device)]
        self.frame_cum = torch.as_tensor(cs, device=self.device)  # (N+1,) count of in-tag frames before each index
        self.tag = tag

    def window_ok(self, first, last):
        """(B,) first and last 60 fps frame of windows -> (B,) bool: every frame inside the restricted tag"""
        if getattr(self, 'frame_cum', None) is None:
            return torch.ones_like(first, dtype=torch.bool)
        first = first.clamp(0, len(self.rot) - 1)
        last = last.clamp(0, len(self.rot) - 1)
        return (self.frame_cum[last + 1] - self.frame_cum[first]) == (last - first + 1)

    def fit_root_stats(self, n=65536, seed=0):
        """root_mean / root_std over n random augmented windows (all frames)"""
        g = torch.Generator(device=self.device).manual_seed(seed)
        root = self._raw(n, g)['root_pos']
        self.root_mean, self.root_std = root.mean((0, 1)), root.std((0, 1))

    def skel(self):
        return dict(
            offsets=self.offsets,
            parents=self.parents.tolist(),
            toes=self.toes,
            root_mean=self.root_mean,
            root_std=self.root_std,
        )

    def _raw(self, B, g):
        """B random augmented windows in the dataset layout (time second)"""
        s = self.starts[torch.randint(len(self.starts), (B,), device=self.device, generator=g)]
        idx = s[:, None] + STRIDE * torch.arange(self.T, device=self.device)  # (B,T)
        theta = 2 * np.pi * torch.rand(B, device=self.device, generator=g)
        return self.canon(self.gather(idx, g), theta)

    def gather(self, idx, g=None):
        """(B,T) 60 fps library indices -> world-frame window: rot (B,T,24,4) wxyz, root (B,T,3), contact (B,T,2),
        traj_q (B,T,4) of a random traj_pose smoothing, traj_xz (B,T,2) of a random sigma"""
        B, dev = idx.shape[0], self.device
        variant = torch.randint(2, (B,), device=dev, generator=g)
        sig = torch.multinomial(torch.tensor(TRAJ_P, device=dev).expand(B, -1), 1, generator=g)[:, 0]
        return dict(rot=self.rot[idx], root=self.root[idx], contact=self.contact[idx],
                    traj_q=self.traj_pose[idx, variant[:, None]], traj_xz=self.traj_xz[sig[:, None], idx])  # fmt: skip

    def canon(self, w, theta):
        """world-frame window, (B,) yaw theta -> raw window: root xz and traj xz relative to the pivot frame K-1, yaw
        theta about +Y on the root rotation, traj quaternions and all xz; the last F frames of traj"""
        K = self.K
        rot, root, traj_q, traj_xz = w['rot'].clone(), w['root'].clone(), w['traj_q'], w['traj_xz']
        root[..., [0, 2]] -= root[:, K - 1 : K, [0, 2]]
        traj_xz = traj_xz - traj_xz[:, K - 1 : K]
        c2, s2, c, s_ = torch.cos(theta / 2), torch.sin(theta / 2), torch.cos(theta)[:, None], torch.sin(theta)[:, None]
        zero = torch.zeros_like(c2)
        q_aug = torch.stack([c2, zero, s2, zero], -1)[:, None]  # (B,1,4) yaw about +Y
        rot[:, :, 0] = nn_transforms.quat_mul(q_aug, rot[:, :, 0])
        traj_q = nn_transforms.quat_mul(q_aug, traj_q)
        rx, rz = root[..., 0].clone(), root[..., 2].clone()
        root[..., 0], root[..., 2] = c * rx + s_ * rz, -s_ * rx + c * rz
        tx, tz = traj_xz[..., 0], traj_xz[..., 1]
        traj_xz = torch.stack([c * tx + s_ * tz, -s_ * tx + c * tz], -1)
        return dict(rot=rot, root_pos=root, contact=w['contact'], traj_quat=traj_q[:, K:], traj_xz=traj_xz[:, K:])

    def featurize(self, raw):
        """dataset-layout raw window -> dict(data (B,J+1[+1],6,T), cond) in G's model layout"""
        B, T = raw['rot'].shape[:2]
        rot6 = nn_transforms.quat2repr6d(raw['rot'])  # (B,T,24,6)
        root = (raw['root_pos'] - self.root_mean) / self.root_std
        pad = lambda x: torch.nn.functional.pad(x, (0, 6 - x.shape[-1]))[:, :, None]  # noqa: E731
        data = torch.cat([rot6, pad(root)] + [pad(raw['contact'])] * self.contact_row, 2)  # (B,T,J+1[+1],6)
        past = data[:, : self.K].clone()
        if self.contact_row:
            past[:, :, -1] = 0
        cond = dict(
            past_motion=past.permute(0, 2, 3, 1),
            traj_pose=nn_transforms.quat2repr6d(raw['traj_quat']).permute(0, 2, 1),
            traj_trans=raw['traj_xz'].permute(0, 2, 1),
        )
        return dict(data=data.permute(0, 2, 3, 1), cond=cond)

    def batch(self, B, g=None):
        return self.featurize(self._raw(B, g))
