"""Geno's 75-bone skeleton posed from the 24 simulated bodies (the web demo's rig, demo/shared/assets/geno/), and a BVH
writer for it.

  driven bone b = drive_bones[i]:  world(b) = body_pose[i] * drive[i]      (the bone's pose in the body frame)
  other bones b (fingers, *End):   world(b) = world(parent(b)) * rest[b]   (local pose under the parent)

Poses are (x y z, qw qx qy qz) in MuJoCo's world (z up, metres). The BVH is in Geno's own convention: Y up, centimetres,
every joint ZYX Euler (R = Rz Ry Rx), the root with 6 channels; bone offsets = the rig's rest translations.
"""

import gzip
import json
import os

import numpy as np

from .rot import mats_to_quats

C_YUP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # p_mj = C p_bvh


def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(a, -1, 0)
    bw, bx, by, bz = np.moveaxis(b, -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)  # fmt: skip


def qrot(q, v):
    w, u = q[..., :1], q[..., 1:]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qinv(q):
    return q * np.array([1.0, -1.0, -1.0, -1.0])


def qmat(q):
    w, x, y, z = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
                     np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
                     np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1)], -2)  # fmt: skip


def compose(a, b):
    return np.concatenate([a[..., :3] + qrot(a[..., 3:], b[..., :3]), qmul(a[..., 3:], b[..., 3:])], -1)


def load_rig(path):
    js = json.load(open(path))
    with open(os.path.join(os.path.dirname(path), js['bin']), 'rb') as f:
        blob = gzip.decompress(f.read())
    T = {'f32': '<f4', 'u16': '<u2', 'u32': '<u4'}
    for k, (off, dt, shape) in js['arrays'].items():
        js[k] = (
            np.frombuffer(blob, T[dt], int(np.prod(shape)), off)
            .reshape(shape)
            .astype(np.float64 if dt == 'f32' else np.int64)
        )
    return js


def pose_bones(rig, body_pos, body_quat):
    """body poses (T, 24, 3) + (T, 24, 4) (rig drive_bodies order = MuJoCo bodies 1..24) -> bone world poses (T, B, 7)"""
    Tn, B = body_pos.shape[0], len(rig['bones'])
    world = np.zeros((Tn, B, 7))
    driven = {b: i for i, b in enumerate(rig['drive_bones'])}
    body_of = [int(x) - 1 for x in rig['drive_bodies']]  # MuJoCo body id -> our body index
    for b, p in enumerate(rig['parents']):
        if b in driven:
            i = driven[b]
            pose = np.concatenate([body_pos[:, body_of[i]], body_quat[:, body_of[i]]], -1)
            world[:, b] = compose(pose, np.broadcast_to(rig['drive'][i], (Tn, 7)))
        else:
            rest = np.broadcast_to(rig['rest'][b], (Tn, 7))
            world[:, b] = rest if p < 0 else compose(world[:, p], rest)
    return world


def euler_zyx(R):
    """R = Rz(a) Ry(b) Rx(c) -> degrees (a, b, c), unwrapped over time"""
    b = -np.arcsin(np.clip(R[..., 2, 0], -1, 1))
    a = np.arctan2(R[..., 1, 0], R[..., 0, 0])
    c = np.arctan2(R[..., 2, 1], R[..., 2, 2])
    e = np.stack([a, b, c], -1)
    return np.degrees(np.unwrap(e, axis=0))


def write_bvh(path, rig, body_pos, body_quat, fps=60):
    """a BVH of the posed rig (75 joints, cm, Y up); returns (bones world positions in BVH cm (T,B,3)) for checks"""
    world = pose_bones(rig, body_pos, body_quat)
    parents, names = rig['parents'], rig['bones']
    Tn, B = world.shape[:2]
    Rw = qmat(world[..., 3:])  # (T,B,3,3) MuJoCo world
    local = np.empty_like(Rw)
    for b, p in enumerate(parents):
        local[:, b] = C_YUP.T @ Rw[:, b] if p < 0 else np.swapaxes(Rw[:, p], -1, -2) @ Rw[:, b]
    root_pos = 100 * world[:, 0, :3] @ C_YUP  # C^T p, cm
    offsets = 100 * rig['rest'][:, :3]
    # the root's position channels are absolute (BVH importers subtract the OFFSET); its OFFSET is the bind position
    children = [[] for _ in range(B)]
    for b, p in enumerate(parents):
        if p >= 0:
            children[p].append(b)
    lines, order = ['HIERARCHY'], []

    def joint(b, depth):
        ind = '\t' * depth
        o = offsets[b]
        lines.append(f'{ind}{"ROOT" if parents[b] < 0 else "JOINT"} {names[b]}')
        lines.append(f'{ind}{{')
        lines.append(f'{ind}\tOFFSET {o[0]:.6f} {o[1]:.6f} {o[2]:.6f}')
        ch = (
            'Xposition Yposition Zposition Zrotation Yrotation Xrotation'
            if parents[b] < 0
            else 'Zrotation Yrotation Xrotation'
        )
        lines.append(f'{ind}\tCHANNELS {6 if parents[b] < 0 else 3} {ch}')
        order.append(b)
        for c in children[b]:
            joint(c, depth + 1)
        if not children[b]:
            lines.extend([f'{ind}\tEnd Site', f'{ind}\t{{', f'{ind}\t\tOFFSET 0 0 0', f'{ind}\t}}'])
        lines.append(f'{ind}}}')

    joint(0, 0)
    eul = euler_zyx(local)  # (T,B,3)
    cols = [root_pos] + [eul[:, b] for b in order]
    data = np.concatenate(cols, -1)
    lines += ['MOTION', f'Frames: {Tn}', f'Frame Time: {1 / fps:.8f}']
    lines += [' '.join(f'{x:.4f}' for x in row) for row in data]
    with open(path, 'w') as f:
        f.write('\n'.join(lines) + '\n')
    return 100 * world[..., :3] @ C_YUP


def body_quats(R):
    return mats_to_quats(R)
