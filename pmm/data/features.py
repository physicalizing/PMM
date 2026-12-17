"""Per-frame motion features (foot contact, trajectory heading) for Geno at any frame rate.

  from pmm.data import features
  c = features.foot_contact(toe_pos_cm, fps=60)        # (T,2) [left, right] 0/1
  q = features.traj_pose(hip_l_cm, hip_r_cm, fps=60)   # (T,2,4) wxyz, smoothing sigma 3 / 6 frames @ 30 fps

BVH frame: Y-up, +Z forward at rest, cm.
  foot_contact = adaptive contact labels: toe speed on a
                 gaussian-smoothed path under vel_threshold and height above a rolling minimum under height_threshold,
                 relaxed when a foot labels < 15 % of frames. Calibrated at 30 fps on cm data; the frame-
                 based constants scale with fps (same m/s speed, same seconds of smoothing and reference window).
  traj_pose    = hip-across x up = forward, gaussian-smoothed with sigma 3 and 6 frames
                 at 30 fps, as the quaternion rotating +Z onto it.
"""

import numpy as np
from scipy.ndimage import gaussian_filter1d, minimum_filter1d

REF_FPS = 30  # Hz the constants below were calibrated at
VEL_THR = 0.2  # cm / frame @ 30 fps (6 cm/s)
HEIGHT_THR = 5.0  # cm above the rolling minimum
SMOOTH_SIGMA = 1.5  # frames @ 30 fps
REF_WINDOW = 121  # frames @ 30 fps (~4 s)
MIN_DENSITY = 0.15
RELAX = (1.5, 2.25)
TRAJ_SIGMAS = (3, 6)  # frames @ 30 fps


def foot_contact(toe_pos, fps):
    """(T,2,3) left / right toe positions, cm, Y-up -> (T,2) float 0/1 [left, right]"""
    k = fps / REF_FPS
    out = np.zeros(toe_pos.shape[:2])
    for col in range(2):
        pos = gaussian_filter1d(toe_pos[:, col].astype(np.float64), SMOOTH_SIGMA * k, axis=0, mode='nearest')
        vel = np.sqrt((np.diff(pos, axis=0) ** 2).sum(-1)) * k  # cm per 30 fps frame
        vel = np.append(vel, vel[-1])
        h = pos[:, 1] - minimum_filter1d(pos[:, 1], size=int(round(REF_WINDOW * k)) | 1, mode='nearest')
        c = (vel <= VEL_THR) & (h <= HEIGHT_THR)
        for r in RELAX:
            if c.mean() >= MIN_DENSITY:
                break
            c = (vel <= VEL_THR * r) & (h <= HEIGHT_THR)
        out[:, col] = c
    return out


def traj_pose(hip_l, hip_r, fps):
    """(T,3) left / right hip positions, Y-up -> (T,len(TRAJ_SIGMAS),4) wxyz heading quaternions (+Z -> forward)"""
    across = hip_l - hip_r
    across /= np.linalg.norm(across, axis=-1, keepdims=True)
    fwd = np.cross(across, np.array([0.0, 1.0, 0.0]))
    out = []
    for sigma in TRAJ_SIGMAS:
        f = gaussian_filter1d(fwd, sigma * fps / REF_FPS, axis=0, mode='nearest')
        f /= np.linalg.norm(f, axis=-1, keepdims=True)
        # between(+Z, f): w = 1 + z.f, xyz = z x f = (-f_y, f_x, 0) = (0, f_x, 0) since f is horizontal
        q = np.stack([1.0 + f[:, 2], np.zeros(len(f)), f[:, 0], np.zeros(len(f))], -1)
        n = np.linalg.norm(q, axis=-1, keepdims=True)
        q = np.where(n > 1e-8, q / np.maximum(n, 1e-12), np.array([0.0, 0.0, 1.0, 0.0]))  # f = -Z: 180 deg about Y
        out.append(q)
    return np.stack(out, 1)
