"""Rotation helpers (numpy, float64), the same formulas as the browser demo's demo/loco/math.mjs.

Conventions: quaternions wxyz; matrices 3x3 (rows); MuJoCo frame = z up. Two 6D conventions: the task's (first two
COLUMNS, rot6d_cols) and G's (first two ROWS, repr6d_to_mat).
"""

import math

import numpy as np


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])  # fmt: skip


def quat_normalize(q):
    n = max(math.sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]), 1e-9)
    return np.asarray(q, np.float64) / n


def mat_to_quat(R):
    """w >= 0, the sqrt / copysign form"""
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = np.asarray(R, np.float64).reshape(9)
    q = np.array([math.sqrt(max(1 + m00 + m11 + m22, 1e-12)) / 2,
                  math.copysign(math.sqrt(max(1 + m00 - m11 - m22, 1e-12)) / 2, m21 - m12),
                  math.copysign(math.sqrt(max(1 - m00 + m11 - m22, 1e-12)) / 2, m02 - m20),
                  math.copysign(math.sqrt(max(1 - m00 - m11 + m22, 1e-12)) / 2, m10 - m01)])  # fmt: skip
    return quat_normalize(q)


def mats_to_quats(R):
    """(..., 3, 3) -> (..., 4) wxyz, vectorised mat_to_quat"""
    R = np.asarray(R, np.float64)
    m = R.reshape(-1, 9).T
    m00, m01, m02, m10, m11, m12, m20, m21, m22 = m
    q = np.stack([np.sqrt(np.maximum(1 + m00 + m11 + m22, 1e-12)) / 2,
                  np.copysign(np.sqrt(np.maximum(1 + m00 - m11 - m22, 1e-12)) / 2, m21 - m12),
                  np.copysign(np.sqrt(np.maximum(1 - m00 + m11 - m22, 1e-12)) / 2, m02 - m20),
                  np.copysign(np.sqrt(np.maximum(1 - m00 - m11 + m22, 1e-12)) / 2, m10 - m01)], -1)  # fmt: skip
    q /= np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-9)
    return q.reshape(*R.shape[:-2], 4)


def axis_angle_to_mat(v):
    x, y, z = v
    t2 = x * x + y * y + z * z
    t = math.sqrt(t2 + 1e-12)
    small = t2 < 1e-8
    a = 1 - t2 / 6 if small else math.sin(t) / t
    b = 0.5 - t2 / 24 if small else (1 - math.cos(t)) / (t2 + 1e-12)
    return np.array([[1 + b * (-y * y - z * z), -a * z + b * x * y, a * y + b * x * z],
                     [a * z + b * x * y, 1 + b * (-x * x - z * z), -a * x + b * y * z],
                     [-a * y + b * x * z, a * x + b * y * z, 1 + b * (-x * x - y * y)]])  # fmt: skip


def mat_to_axis_angle(R):
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    c = min(max((tr - 1) / 2, -1 + 1e-6), 1 - 1e-6)
    th = math.acos(c)
    s = math.sin(th)
    k = 0.5 + th * th / 12 if th < 1e-3 else th / (2 * max(s, 1e-6))
    return np.array([(R[2, 1] - R[1, 2]) * k, (R[0, 2] - R[2, 0]) * k, (R[1, 0] - R[0, 1]) * k])


def yaw_mat(yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def heading_mat(R):
    """the task's 'twist' heading: yaw = atan2(R10 - R01, R00 + R11)"""
    return yaw_mat(math.atan2(R[1, 0] - R[0, 1], R[0, 0] + R[1, 1]))


def rot6d_cols(R):
    """first two columns [R00 R10 R20 R01 R11 R21]"""
    return np.array([R[0, 0], R[1, 0], R[2, 0], R[0, 1], R[1, 1], R[2, 1]])


def repr6d_to_mat(six):
    """G's 6D (first two rows) -> rotation by Gram-Schmidt, (..., 6) -> (..., 3, 3)"""
    six = np.asarray(six, np.float64)
    x = six[..., :3] / np.linalg.norm(six[..., :3], axis=-1, keepdims=True)
    z = np.cross(x, six[..., 3:])
    z /= np.linalg.norm(z, axis=-1, keepdims=True)
    u = np.cross(z, x)
    return np.stack([x, u, z], -2)


def axis_rot(k, ang):
    c, s = math.cos(ang), math.sin(ang)
    if k == 0:
        return np.array([[1.0, 0, 0], [0, c, -s], [0, s, c]])
    if k == 1:
        return np.array([[c, 0, s], [0, 1.0, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])


def slerp_mat(R0, R1, f):
    """geodesic step R0 exp(f log(R0^T R1))"""
    return R0 @ axis_angle_to_mat(f * mat_to_axis_angle(R0.T @ R1))
