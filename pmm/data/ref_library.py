"""Reference motions for the ragdoll: the Geno library's qpos at 60 Hz on the GPU, with velocities, indexed by frame.

  lib = PhysLibrary('data/library.npz', 'cuda')
  ref = lib.frame(idx)        # dict pos (..,3) rot (..,3,3) quat (..,4) q (..,69) v (..,3) w (..,3) qd (..,69), world

Interface: frame, clamp_to_clip, remaining, 1 s bins for the return-based reset sampling. Velocities are central differences inside each clip (one-sided at the ends): v and qd
of pos and q, w (world) from the rotation change log(R_{t+1} R_{t-1}^T) / 2dt. fps = the library's (60 = CTRL_HZ).
"""

import numpy as np
import torch

from pmm.physics.rotations import mat_to_axis_angle, quat_normalize, quat_to_mat


def _velocities(qpos, starts, lengths, fps):
    """(N,76) qpos -> v (N,3), w (N,3) world, qd (N,69), central differences per clip"""
    pos, quat, q = qpos[:, :3], qpos[:, 3:7], qpos[:, 7:]
    R = quat_to_mat(quat_normalize(quat))
    v, w, qd = torch.zeros_like(pos), torch.zeros_like(pos), torch.zeros_like(q)
    for s0, n in zip(starts.tolist(), lengths.tolist()):
        i = torch.arange(s0, s0 + n, device=qpos.device)
        a, b = (i - 1).clamp(min=s0), (i + 1).clamp(max=s0 + n - 1)
        dt = (b - a).float()[:, None] / fps
        v[i] = (pos[b] - pos[a]) / dt
        qd[i] = (q[b] - q[a]) / dt
        w[i] = mat_to_axis_angle(R[b] @ R[a].transpose(-1, -2)) / dt
    return v, w, qd


class PhysLibrary:
    def __init__(self, path, device, bin_seconds=1.0):
        z = np.load(path)
        starts, lengths = z['starts'].astype(np.int64), z['lengths'].astype(np.int64)
        self.fps = float(z['fps'])
        self.dt = 1.0 / self.fps
        self.device = device
        self.names = [str(n) for n in z['names']]
        self.num_clips, self.num_frames = len(lengths), int(lengths.sum())
        qpos = torch.tensor(z['qpos'], dtype=torch.float32, device=device)
        self.root_pos, self.root_quat, self.q = (
            qpos[:, :3].contiguous(),
            quat_normalize(qpos[:, 3:7]),
            qpos[:, 7:].contiguous(),
        )
        self.root_lin_vel, self.root_ang_vel, self.qd = _velocities(qpos, starts, lengths, self.fps)
        self.starts = torch.tensor(starts, device=device)
        self.lengths = torch.tensor(lengths, device=device)
        self.ends = self.starts + self.lengths
        self.bin_len = int(round(bin_seconds * self.fps))
        nb = (lengths + self.bin_len - 1) // self.bin_len
        bin_clip = np.repeat(np.arange(self.num_clips), nb)
        bin_start = starts[bin_clip] + np.concatenate([np.arange(n) for n in nb]) * self.bin_len
        self.num_bins = len(bin_clip)
        self.bin_clip = torch.tensor(bin_clip, device=device)
        self.bin_start = torch.tensor(bin_start, device=device)
        self.bin_end = torch.tensor(
            np.minimum(bin_start + self.bin_len, starts[bin_clip] + lengths[bin_clip]), device=device
        )
        self.clip_bin0 = torch.tensor(np.concatenate([[0], np.cumsum(nb)[:-1]]), device=device)

    def clip_of(self, idx):
        return torch.searchsorted(self.starts, idx.contiguous(), right=True) - 1

    def bin_of(self, idx):
        clip = self.clip_of(idx)
        return self.clip_bin0[clip] + torch.div(idx - self.starts[clip], self.bin_len, rounding_mode='floor')

    def frame(self, idx):
        quat = self.root_quat[idx]
        return {'pos': self.root_pos[idx], 'rot': quat_to_mat(quat), 'quat': quat, 'q': self.q[idx],
                'v': self.root_lin_vel[idx], 'w': self.root_ang_vel[idx], 'qd': self.qd[idx]}  # fmt: skip

    def clamp_to_clip(self, idx, ref_idx):
        """clamp frame indices to the clip of ref_idx (holds the last frame)"""
        end = self.ends[self.clip_of(ref_idx)] - 1
        while end.dim() < idx.dim():
            end = end.unsqueeze(-1)
        return torch.minimum(idx, end)

    def remaining(self, idx):
        """frames after idx in its clip (0 on the last frame)"""
        return self.ends[self.clip_of(idx)] - 1 - idx
