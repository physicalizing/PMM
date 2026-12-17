"""Random user-command routes for deploy-loop training (train.py, the deploy loop).

Same layout as the evaluation routes (30 fps rows, row 0 = origin, heading yaw about +Y
with +Z = 0, facing = heading, keyed speed profile with smoothstep blends, raised-cosine yaw-rate bumps), but in metres
and random -- not the evaluation routes: segments of 2-6 s at a stop / walk / jog / run / sprint level (Geno's walk and
the fast route's levels), 0.5-3 s blends between levels, a turn of up to 180 deg over 1-3 s in 60 % of the segments.

stick_routes (half of the deploy-loop commands: sharp stick turns at speed, which smooth routes never ask for): the
realtime demo's input path -- a trajectory controller (vectorised here:
velocity LerpDt at the move sensitivity, facing ramp at the turn rate, facing = movement) driven by random stick changes
-- with, per G block, the controller's own prediction at that moment, which is what G sees in the demo.
"""

import numpy as np
import torch

FPS = 30
LEVELS = ((0.0, 0.0, 0.10), (0.8, 1.5, 0.30), (2.0, 3.0, 0.25), (3.0, 4.0, 0.20), (4.5, 5.5, 0.15))  # m/s lo, hi, p


def smoothstep(x):
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3.0 - 2.0 * x)


def keyed_profile(t, keys):
    out = np.full_like(t, float(keys[0][1]))
    for (t0, v0), (t1, v1) in zip(keys[:-1], keys[1:]):
        m = (t >= t0) & (t < t1)
        if t1 > t0:
            out[m] = v0 + (v1 - v0) * smoothstep((t[m] - t0) / (t1 - t0))
    out[t >= keys[-1][0]] = float(keys[-1][1])
    return out


def bump(t, t0, dur, total):
    u = (t - t0) / dur
    return np.where((u >= 0) & (u < 1), (total / dur) * (1.0 - np.cos(2.0 * np.pi * u)), 0.0)


def yaw_quat(yaw):
    """yaw about +Y (+Z = 0) -> wxyz"""
    return torch.stack([torch.cos(yaw / 2), torch.zeros_like(yaw), torch.sin(yaw / 2), torch.zeros_like(yaw)], -1)


def random_routes(n, seconds, seed=0):
    """-> xz (n, rows, 2) metres, facing (n, rows) rad, speed (n, rows) m/s; rows = seconds * 30 + 1"""
    rng = np.random.default_rng(seed)
    rows = int(round(seconds * FPS)) + 1
    t = np.arange(rows, dtype=np.float64) / FPS
    p = np.array([lv[2] for lv in LEVELS])

    def level():
        lo, hi, _ = LEVELS[rng.choice(len(LEVELS), p=p / p.sum())]
        return rng.uniform(lo, hi)

    xz, facing, speed = np.zeros((n, rows, 2)), np.zeros((n, rows)), np.zeros((n, rows))
    for i in range(n):
        keys, rate, t0 = [(0.0, level())], np.zeros(rows), 0.0
        while t0 < seconds:
            dur, blend = rng.uniform(2.0, 6.0), rng.uniform(0.5, 3.0)
            if rng.random() < 0.6:
                d = rng.uniform(1.0, 3.0)
                rate += bump(t, t0 + rng.uniform(0.0, dur), d, np.radians(rng.uniform(-180.0, 180.0)))
            keys += [(t0 + dur, keys[-1][1]), (t0 + dur + blend, level())]
            t0 += dur + blend
        v = keyed_profile(t, keys)
        heading = np.concatenate([[0.0], np.cumsum(rate[:-1]) / FPS])
        step = v[:-1] / FPS
        xz[i, 1:] = np.cumsum(np.stack([np.sin(heading[:-1]), np.cos(heading[:-1])], -1) * step[:, None], 0)
        facing[i], speed[i] = heading, v
    return xz.astype(np.float32), facing.astype(np.float32), speed.astype(np.float32)


STICK_GAITS = ((1.02, 0.30), (2.5, 0.35), (3.5, 0.35))  # the demo's walk / run / sprint setpoints m/s, p


def _ramp(yaw0, yaw1, t, rate):
    """ramp on yaws: from yaw0 towards yaw1 the short way at `rate` rad/s, t (..., k) s"""
    d = (yaw1 - yaw0 + np.pi) % (2 * np.pi) - np.pi
    return yaw0 + np.sign(d) * np.minimum(np.abs(d), rate * t)


def stick_routes(n, seconds, hop=3, F=45, seed=0):
    """-> xz (n, rows, 2) m, facing (n, rows), speed (n, rows), cond_xz (n, blocks, F, 2) m relative to the pivot row,
    cond_facing (n, blocks, F): per block (every hop rows) the controller's prediction. Segments
    of 0.8-4 s with a random stick direction (10 % idle), gait and pace 0.8-1.3; per route a turn rate of 90-200 deg/s
    and a move sensitivity of 6-10 (the demo's sliders: 120 / 8). Rows at 30 fps, the controller at 60 Hz; the start
    moves forward (+Z) at the first segment's speed."""
    rng = np.random.default_rng(seed)
    rows = int(round(seconds * FPS)) + 1
    dt = 1.0 / (2 * FPS)
    sp_g, p_g = np.array([g[0] for g in STICK_GAITS]), np.array([g[1] for g in STICK_GAITS])
    tgt = np.zeros((n, 2 * rows, 2))  # the stick's velocity setpoint (x, z) m/s at every controller step
    for i in range(n):
        t0 = 0.0
        while t0 < 2 * rows * dt:
            dur = rng.uniform(0.8, 4.0)
            a = 0.0 if t0 == 0.0 else rng.uniform(-np.pi, np.pi)
            sp = 0.0 if t0 > 0.0 and rng.random() < 0.1 else sp_g[rng.choice(3, p=p_g)] * rng.uniform(0.8, 1.3)
            k0, k1 = int(t0 / dt), int((t0 + dur) / dt)
            tgt[i, k0:k1] = sp * np.array([np.sin(a), np.cos(a)])
            t0 += dur
    rate = np.radians(rng.uniform(90.0, 200.0, n))
    move = rng.uniform(6.0, 10.0, n)
    return controller_rollout(tgt, rate, move, rows, hop, F)


def controller_rollout(tgt, rate, move, rows, hop=3, F=45):
    """The trajectory controller (synchronization 1, the character on the plan, facing = movement) on stick
    setpoints tgt (n, steps, 2) m/s at 60 Hz, turn rate (n,) rad/s, move sensitivity (n,) -> as stick_routes"""
    n, dt, step = len(tgt), 1.0 / (2 * FPS), 1.0 / FPS
    rate, move = rate[:, None], move[:, None]
    ratio = np.minimum(np.arange(1, F + 1) / F, 1.0)
    decay = np.exp(-step * move[..., None] * np.cumsum(ratio))  # (n,1,F) the prediction's velocity gap decay
    pos, vel, yaw = np.zeros((n, 2)), tgt[:, 0].copy(), np.zeros(n)
    xz, facing, speed = np.zeros((n, rows, 2)), np.zeros((n, rows)), np.zeros((n, rows))
    blocks = (rows - 1) // hop + 1
    cxz, cface = np.zeros((n, blocks, F, 2)), np.zeros((n, blocks, F))
    for k in range(2 * rows):
        v1 = tgt[:, k]
        moving = np.linalg.norm(v1, axis=-1) > 0
        goal = np.where(moving, np.arctan2(v1[:, 0], v1[:, 1]), yaw)  # face the movement, hold when idle
        flip = np.cos(goal - yaw) < -0.9995  # exactly-opposite nudge: 2 degrees
        goal = np.where(flip, goal + np.radians(2.0), goal)
        vel = vel + (v1 - vel) * (1.0 - np.exp(-dt * move))
        vel = np.where(np.linalg.norm(vel - v1, axis=-1, keepdims=True) < 0.01, v1, vel)
        pos = pos + vel * dt
        yaw = _ramp(yaw, goal, dt, rate[:, 0])
        if k % 2:
            continue
        r = k // 2
        xz[:, r], facing[:, r], speed[:, r] = pos, yaw, np.linalg.norm(vel, axis=-1)
        if r % hop == 0:
            gap = (vel - v1)[:, None, :] * decay[:, 0, :, None]
            gap = np.where(np.linalg.norm(gap, axis=-1, keepdims=True) < 0.01, 0.0, gap)
            cxz[:, r // hop] = step * np.cumsum(v1[:, None, :] + gap, axis=1)
            cface[:, r // hop] = _ramp(yaw[:, None], goal[:, None], step * np.arange(1, F + 1)[None], rate)
    facing = np.unwrap(facing, axis=1)
    cface = np.unwrap(cface, axis=-1)
    return (xz.astype(np.float32), facing.astype(np.float32), speed.astype(np.float32), cxz.astype(np.float32),
            cface.astype(np.float32))  # fmt: skip


def route_predictions(xz, facing, hop=3, F=45):
    """smooth routes' conditions in stick_routes' layout: block b sees rows b hop + 1 .. b hop + F (the route's own
    future) -> cond_xz (n, blocks, F, 2) relative to the pivot row, cond_facing (n, blocks, F)"""
    rows = xz.shape[1]
    piv = np.arange(0, rows, hop)
    idx = np.minimum(piv[:, None] + np.arange(1, F + 1)[None], rows - 1)
    return (xz[:, idx] - xz[:, piv][:, :, None]).astype(np.float32), facing[:, idx].astype(np.float32)
