// Rotation helpers in double precision: quaternion / matrix / axis-angle maps, 6D (the first two ROWS), intrinsic
// Tait-Bryan angles of any order, yaw (about +Y, the G frame's up), slerp.
// Matrices are row-major 3x3 in a Float64Array(9) (or 9 numbers at an offset of a bigger array); quaternions wxyz.

export const I3 = () => new Float64Array([1, 0, 0, 0, 1, 0, 0, 0, 1]);

/** out = A B (3x3; out may alias neither) */
export function mul(A, B, out = new Float64Array(9), ao = 0, bo = 0, oo = 0) {
  for (let i = 0; i < 3; i++) {
    const a0 = A[ao + 3 * i], a1 = A[ao + 3 * i + 1], a2 = A[ao + 3 * i + 2];
    out[oo + 3 * i] = a0 * B[bo] + a1 * B[bo + 3] + a2 * B[bo + 6];
    out[oo + 3 * i + 1] = a0 * B[bo + 1] + a1 * B[bo + 4] + a2 * B[bo + 7];
    out[oo + 3 * i + 2] = a0 * B[bo + 2] + a1 * B[bo + 5] + a2 * B[bo + 8];
  }
  return out;
}

/** out = A^T B */
export function mulT(A, B, out = new Float64Array(9), ao = 0, bo = 0, oo = 0) {
  for (let i = 0; i < 3; i++) {
    const a0 = A[ao + i], a1 = A[ao + 3 + i], a2 = A[ao + 6 + i];
    out[oo + 3 * i] = a0 * B[bo] + a1 * B[bo + 3] + a2 * B[bo + 6];
    out[oo + 3 * i + 1] = a0 * B[bo + 1] + a1 * B[bo + 4] + a2 * B[bo + 7];
    out[oo + 3 * i + 2] = a0 * B[bo + 2] + a1 * B[bo + 5] + a2 * B[bo + 8];
  }
  return out;
}

/** out = A B^T */
export function mulBT(A, B, out = new Float64Array(9), ao = 0, bo = 0, oo = 0) {
  for (let i = 0; i < 3; i++) {
    const a0 = A[ao + 3 * i], a1 = A[ao + 3 * i + 1], a2 = A[ao + 3 * i + 2];
    for (let j = 0; j < 3; j++) out[oo + 3 * i + j] = a0 * B[bo + 3 * j] + a1 * B[bo + 3 * j + 1] + a2 * B[bo + 3 * j + 2];
  }
  return out;
}

/** R v (v: 3 numbers at vo), into out[oo..] */
export function mv(R, v, out = new Float64Array(3), ro = 0, vo = 0, oo = 0) {
  const x = v[vo], y = v[vo + 1], z = v[vo + 2];
  out[oo] = R[ro] * x + R[ro + 1] * y + R[ro + 2] * z;
  out[oo + 1] = R[ro + 3] * x + R[ro + 4] * y + R[ro + 5] * z;
  out[oo + 2] = R[ro + 6] * x + R[ro + 7] * y + R[ro + 8] * z;
  return out;
}

/** R^T v */
export function mtv(R, v, out = new Float64Array(3), ro = 0, vo = 0, oo = 0) {
  const x = v[vo], y = v[vo + 1], z = v[vo + 2];
  out[oo] = R[ro] * x + R[ro + 3] * y + R[ro + 6] * z;
  out[oo + 1] = R[ro + 1] * x + R[ro + 4] * y + R[ro + 7] * z;
  out[oo + 2] = R[ro + 2] * x + R[ro + 5] * y + R[ro + 8] * z;
  return out;
}

export function quatToMat(q, out = new Float64Array(9), qo = 0, oo = 0) {
  const w = q[qo], x = q[qo + 1], y = q[qo + 2], z = q[qo + 3];
  const xx = x * x, yy = y * y, zz = z * z, xy = x * y, xz = x * z, yz = y * z, wx = w * x, wy = w * y, wz = w * z;
  out[oo] = 1 - 2 * (yy + zz); out[oo + 1] = 2 * (xy - wz); out[oo + 2] = 2 * (xz + wy);
  out[oo + 3] = 2 * (xy + wz); out[oo + 4] = 1 - 2 * (xx + zz); out[oo + 5] = 2 * (yz - wx);
  out[oo + 6] = 2 * (xz - wy); out[oo + 7] = 2 * (yz + wx); out[oo + 8] = 1 - 2 * (xx + yy);
  return out;
}

const sgn = (x, s) => (s < 0 || Object.is(s, -0) ? -Math.abs(x) : Math.abs(x)); // torch.copysign

/** rotations.mat_to_quat: w >= 0, normalized */
export function matToQuat(R, out = new Float64Array(4), ro = 0, oo = 0) {
  const m00 = R[ro], m01 = R[ro + 1], m02 = R[ro + 2], m10 = R[ro + 3], m11 = R[ro + 4], m12 = R[ro + 5], m20 = R[ro + 6], m21 = R[ro + 7], m22 = R[ro + 8];
  const qw = Math.sqrt(Math.max(1 + m00 + m11 + m22, 1e-12)) / 2;
  const qx = sgn(Math.sqrt(Math.max(1 + m00 - m11 - m22, 1e-12)) / 2, m21 - m12);
  const qy = sgn(Math.sqrt(Math.max(1 - m00 + m11 - m22, 1e-12)) / 2, m02 - m20);
  const qz = sgn(Math.sqrt(Math.max(1 - m00 - m11 + m22, 1e-12)) / 2, m10 - m01);
  const n = Math.max(Math.hypot(qw, qx, qy, qz), 1e-9);
  out[oo] = qw / n; out[oo + 1] = qx / n; out[oo + 2] = qy / n; out[oo + 3] = qz / n;
  return out;
}

export function quatNormalize(q, out = q, qo = 0, oo = 0) {
  const n = Math.max(Math.hypot(q[qo], q[qo + 1], q[qo + 2], q[qo + 3]), 1e-9);
  for (let k = 0; k < 4; k++) out[oo + k] = q[qo + k] / n;
  return out;
}

/** Rodrigues, smooth at zero (rotations.axis_angle_to_mat) */
export function axisAngleToMat(v, out = new Float64Array(9), vo = 0, oo = 0) {
  const x = v[vo], y = v[vo + 1], z = v[vo + 2];
  const t2 = x * x + y * y + z * z, t = Math.sqrt(t2 + 1e-12);
  const small = t2 < 1e-8;
  const a = small ? 1 - t2 / 6 : Math.sin(t) / t, b = small ? 0.5 - t2 / 24 : (1 - Math.cos(t)) / (t2 + 1e-12);
  // I + a K + b K^2 with K = [v]x
  out[oo] = 1 + b * (-y * y - z * z); out[oo + 1] = -a * z + b * x * y; out[oo + 2] = a * y + b * x * z;
  out[oo + 3] = a * z + b * x * y; out[oo + 4] = 1 + b * (-x * x - z * z); out[oo + 5] = -a * x + b * y * z;
  out[oo + 6] = -a * y + b * x * z; out[oo + 7] = a * x + b * y * z; out[oo + 8] = 1 + b * (-x * x - y * y);
  return out;
}

/** log map SO(3) -> R^3 (rotations.mat_to_axis_angle) */
export function matToAxisAngle(R, out = new Float64Array(3), ro = 0, oo = 0) {
  const tr = R[ro] + R[ro + 4] + R[ro + 8];
  const c = Math.min(Math.max((tr - 1) / 2, -1 + 1e-6), 1 - 1e-6);
  const th = Math.acos(c), s = Math.sin(th);
  const scale = th < 1e-3 ? 0.5 + (th * th) / 12 : th / (2 * Math.max(s, 1e-6));
  out[oo] = (R[ro + 7] - R[ro + 5]) * scale;
  out[oo + 1] = (R[ro + 2] - R[ro + 6]) * scale;
  out[oo + 2] = (R[ro + 3] - R[ro + 1]) * scale;
  return out;
}

const _a = new Float64Array(9), _v = new Float64Array(3), _e = new Float64Array(9);

/** R0 exp(s log(R0^T R1)) */
export function slerpMat(R0, R1, s, out = new Float64Array(9), o0 = 0, o1 = 0, oo = 0) {
  mulT(R0, R1, _a, o0, o1, 0);
  matToAxisAngle(_a, _v);
  _v[0] *= s; _v[1] *= s; _v[2] *= s;
  axisAngleToMat(_v, _e);
  return mul(R0, _e, out, o0, 0, oo);
}

/** principal-axis rotation about axis k (0 x, 1 y, 2 z) */
export function axisRot(k, ang, out = new Float64Array(9)) {
  const c = Math.cos(ang), s = Math.sin(ang);
  if (k === 0) out.set([1, 0, 0, 0, c, -s, 0, s, c]);
  else if (k === 1) out.set([c, 0, s, 0, 1, 0, -s, 0, c]);
  else out.set([c, -s, 0, s, c, 0, 0, 0, 1]);
  return out;
}

const AX = { X: 0, Y: 1, Z: 2 };
const EVEN = new Set(['0,1,2', '1,2,0', '2,0,1']);

/** bridge.euler_from_mat: angles (a, b, c) of the intrinsic order, R = Rot_i(a) Rot_j(b) Rot_k(c) */
export function eulerFromMat(R, order, out = new Float64Array(3), ro = 0, oo = 0) {
  const i = AX[order[0]], j = AX[order[1]], k = AX[order[2]];
  const e = EVEN.has(`${i},${j},${k}`) ? 1 : -1;
  out[oo + 1] = Math.asin(Math.min(Math.max(e * R[ro + 3 * i + k], -1 + 1e-6), 1 - 1e-6));
  out[oo] = Math.atan2(-e * R[ro + 3 * j + k], R[ro + 3 * k + k]);
  out[oo + 2] = Math.atan2(-e * R[ro + 3 * i + j], R[ro + 3 * i + i]);
  return out;
}

/** first two rows -> rotation (transforms.repr6d2mat) */
export function repr6dToMat(r, out = new Float64Array(9), ro = 0, oo = 0) {
  let x0 = r[ro], x1 = r[ro + 1], x2 = r[ro + 2];
  const y0 = r[ro + 3], y1 = r[ro + 4], y2 = r[ro + 5];
  const nx = Math.hypot(x0, x1, x2);
  x0 /= nx; x1 /= nx; x2 /= nx;
  let z0 = x1 * y2 - x2 * y1, z1 = x2 * y0 - x0 * y2, z2 = x0 * y1 - x1 * y0;
  const nz = Math.hypot(z0, z1, z2);
  z0 /= nz; z1 /= nz; z2 /= nz;
  out[oo] = x0; out[oo + 1] = x1; out[oo + 2] = x2;
  out[oo + 3] = z1 * x2 - z2 * x1; out[oo + 4] = z2 * x0 - z0 * x2; out[oo + 5] = z0 * x1 - z1 * x0;
  out[oo + 6] = z0; out[oo + 7] = z1; out[oo + 8] = z2;
  return out;
}

/** rotation by theta about +Y */
export function yawRot(th, out = new Float64Array(9)) {
  const c = Math.cos(th), s = Math.sin(th);
  out.set([c, 0, s, 0, 1, 0, -s, 0, c]);
  return out;
}

/** rotation by a about +z (MuJoCo's up) */
export function rotZ(a, out = new Float64Array(9)) {
  const c = Math.cos(a), s = Math.sin(a);
  out.set([c, -s, 0, s, c, 0, 0, 0, 1]);
  return out;
}

/** wxyz quaternion product */
export function quatMul(a, b, out = new Float64Array(4), ao = 0, bo = 0, oo = 0) {
  const aw = a[ao], ax = a[ao + 1], ay = a[ao + 2], az = a[ao + 3], bw = b[bo], bx = b[bo + 1], by = b[bo + 2], bz = b[bo + 3];
  out[oo] = aw * bw - ax * bx - ay * by - az * bz;
  out[oo + 1] = aw * bx + ax * bw + ay * bz - az * by;
  out[oo + 2] = aw * by - ax * bz + ay * bw + az * bx;
  out[oo + 3] = aw * bz + ax * by - ay * bx + az * bw;
  return out;
}

/** rotate v by the wxyz quaternion q */
export function quatRot(q, v, out = new Float64Array(3), qo = 0, vo = 0, oo = 0) {
  const w = q[qo], x = q[qo + 1], y = q[qo + 2], z = q[qo + 3], vx = v[vo], vy = v[vo + 1], vz = v[vo + 2];
  const tx = 2 * (y * vz - z * vy), ty = 2 * (z * vx - x * vz), tz = 2 * (x * vy - y * vx);
  out[oo] = vx + w * tx + (y * tz - z * ty);
  out[oo + 1] = vy + w * ty + (z * tx - x * tz);
  out[oo + 2] = vz + w * tz + (x * ty - y * tx);
  return out;
}

export const wrap = (a) => a - 2 * Math.PI * Math.floor((a + Math.PI) / (2 * Math.PI));

/** round to the nearest float16 value (torch .half().float(): round half to even), as a number */
export function fp16Round(x) {
  if (!Number.isFinite(x) || x === 0) return x;
  const a = Math.abs(x);
  if (a >= 65520) return Math.sign(x) * Infinity;
  const e = Math.max(Math.floor(Math.log2(a)), -14); // subnormals below 2^-14
  const ulp = 2 ** (e - 10);
  let q = a / ulp;
  const f = Math.floor(q), r = q - f;
  q = r > 0.5 || (r === 0.5 && f % 2 === 1) ? f + 1 : f;
  return Math.sign(x) * q * ulp;
}
