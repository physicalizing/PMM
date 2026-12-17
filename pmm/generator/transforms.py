"""Torch rotation helpers for the generator G and its losses.

Quaternions wxyz; 6D = the first two ROWS of the rotation matrix (as pytorch3d). pmm/physics/rotations.py's 6D takes the
first two columns: never mix the two. neural_FK takes local rotations whose root row is the world rotation.
mat2quat is a branch-free Shepperd variant (no boolean-index writes); neural_FK has no in-place writes, so autograd
through it is safe.
"""

import torch


def quat2mat(q):
    """(...,4) wxyz -> (...,3,3)"""
    q = q / q.norm(dim=-1, keepdim=True)
    w, x, y, z = q.unbind(-1)
    return torch.stack(
        [
            torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
            torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
            torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
        ],
        -2,
    )


def quat2repr6d(q):
    """(...,4) wxyz -> (...,6) first two matrix rows"""
    return quat2mat(q)[..., :2, :].reshape(q.shape[:-1] + (6,))


def repr6d2mat(r):
    """(...,6) first two rows -> (...,3,3), Gram-Schmidt"""
    x = r[..., :3]
    y = r[..., 3:]
    x = x / x.norm(dim=-1, keepdim=True)
    z = torch.linalg.cross(x, y)
    z = z / z.norm(dim=-1, keepdim=True)
    y = torch.linalg.cross(z, x)
    return torch.stack([x, y, z], -2)


def mat2quat(R):
    """(...,3,3) -> (...,4) wxyz, w >= 0 (largest-component Shepperd, branch-free)"""
    m00, m11, m22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    cand = torch.stack(
        [
            torch.stack(
                [
                    1 + m00 + m11 + m22,
                    R[..., 2, 1] - R[..., 1, 2],
                    R[..., 0, 2] - R[..., 2, 0],
                    R[..., 1, 0] - R[..., 0, 1],
                ],
                -1,
            ),
            torch.stack(
                [
                    R[..., 2, 1] - R[..., 1, 2],
                    1 + m00 - m11 - m22,
                    R[..., 0, 1] + R[..., 1, 0],
                    R[..., 0, 2] + R[..., 2, 0],
                ],
                -1,
            ),
            torch.stack(
                [
                    R[..., 0, 2] - R[..., 2, 0],
                    R[..., 0, 1] + R[..., 1, 0],
                    1 - m00 + m11 - m22,
                    R[..., 1, 2] + R[..., 2, 1],
                ],
                -1,
            ),
            torch.stack(
                [
                    R[..., 1, 0] - R[..., 0, 1],
                    R[..., 0, 2] + R[..., 2, 0],
                    R[..., 1, 2] + R[..., 2, 1],
                    1 - m00 - m11 + m22,
                ],
                -1,
            ),
        ],
        -2,
    )  # (...,4 candidates,4): candidate k has its k-th component = 4 q_k^2
    k = torch.stack([1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22], -1).argmax(-1)
    q = torch.gather(cand, -2, k[..., None, None].expand(k.shape + (1, 4))).squeeze(-2)
    q = q / q.norm(dim=-1, keepdim=True)
    return q * torch.where(q[..., :1] < 0, -1.0, 1.0)


def repr6d2quat(r):
    return mat2quat(repr6d2mat(r))


def quat_mul(a, b):
    """Hamilton product, (...,4) wxyz each"""
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        -1,
    )


def neural_FK(rot6d, offsets, root_pos, parents):
    """(B,T,J,6) local rotations (root = world), offsets (J,3) or (B,J,3), (B,T,3) root, parents (J,) -> (B,T,J,3)"""
    R = repr6d2mat(rot6d)
    if offsets.dim() == 2:
        offsets = offsets[None].expand(rot6d.shape[0], -1, -1)
    off = offsets[:, None]  # (B,1,J,3)
    glob_R, glob_p = [R[..., 0, :, :]], [root_pos]
    for i in range(1, len(parents)):
        p = int(parents[i])
        glob_p.append(glob_p[p] + (glob_R[p] @ off[..., i, :, None])[..., 0])
        glob_R.append(glob_R[p] @ R[..., i, :, :])
    return torch.stack(glob_p, -2)
