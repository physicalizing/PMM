// Rotation helpers of the LocoLoop port, line by line from pmm/rotations.py (conventions:
// quaternions wxyz, MuJoCo frame, 6D = the first two COLUMNS) and nn_transforms.py (for G: 6D = the first two
// ROWS). Matrices are row-major 3x3 in Float64Arrays; every function takes (array, offset) pairs so the callers can work
// inside big buffers (a plan's 24 joints x n frames) without copies. Plain float64 arithmetic: torch runs these in
// float32, so the port agrees to ~1e-6, not bit for bit.

export const mat3 = () => new Float64Array(9);
export const vec3 = () => new Float64Array(3);
export const EYE = Float64Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1);

/** O = A B */
export function mm(A, a, B, b, O, o = 0) {
  for (let r = 0; r < 3; r++) {
    const x = A[a + 3 * r], y = A[a + 3 * r + 1], z = A[a + 3 * r + 2];
    O[o + 3 * r] = x * B[b] + y * B[b + 3] + z * B[b + 6];
    O[o + 3 * r + 1] = x * B[b + 1] + y * B[b + 4] + z * B[b + 7];
    O[o + 3 * r + 2] = x * B[b + 2] + y * B[b + 5] + z * B[b + 8];
  }
  return O;
}

/** O = A^T B */
export function mtm(A, a, B, b, O, o = 0) {
  for (let r = 0; r < 3; r++) {
    const x = A[a + r], y = A[a + 3 + r], z = A[a + 6 + r];
    O[o + 3 * r] = x * B[b] + y * B[b + 3] + z * B[b + 6];
    O[o + 3 * r + 1] = x * B[b + 1] + y * B[b + 4] + z * B[b + 7];
    O[o + 3 * r + 2] = x * B[b + 2] + y * B[b + 5] + z * B[b + 8];
  }
  return O;
}

/** O = A B^T */
export function mmt(A, a, B, b, O, o = 0) {
  for (let r = 0; r < 3; r++) {
    const x = A[a + 3 * r], y = A[a + 3 * r + 1], z = A[a + 3 * r + 2];
    for (let c = 0; c < 3; c++) O[o + 3 * r + c] = x * B[b + 3 * c] + y * B[b + 3 * c + 1] + z * B[b + 3 * c + 2];
  }
  return O;
}

/** out = A x */
export function mv(A, a, x, xo, out, oo = 0) {
  const x0 = x[xo], x1 = x[xo + 1], x2 = x[xo + 2];
  out[oo] = A[a] * x0 + A[a + 1] * x1 + A[a + 2] * x2;
  out[oo + 1] = A[a + 3] * x0 + A[a + 4] * x1 + A[a + 5] * x2;
  out[oo + 2] = A[a + 6] * x0 + A[a + 7] * x1 + A[a + 8] * x2;
  return out;
}

/** out = A^T x */
export function mtv(A, a, x, xo, out, oo = 0) {
  const x0 = x[xo], x1 = x[xo + 1], x2 = x[xo + 2];
  out[oo] = A[a] * x0 + A[a + 3] * x1 + A[a + 6] * x2;
  out[oo + 1] = A[a + 1] * x0 + A[a + 4] * x1 + A[a + 7] * x2;
  out[oo + 2] = A[a + 2] * x0 + A[a + 5] * x1 + A[a + 8] * x2;
  return out;
}

/** rotations.quat_to_mat (no normalisation) */
export function quatToMat(q, qo, R, ro = 0) {
  const w = q[qo], x = q[qo + 1], y = q[qo + 2], z = q[qo + 3];
  R[ro] = 1 - 2 * (y * y + z * z); R[ro + 1] = 2 * (x * y - w * z); R[ro + 2] = 2 * (x * z + w * y);
  R[ro + 3] = 2 * (x * y + w * z); R[ro + 4] = 1 - 2 * (x * x + z * z); R[ro + 5] = 2 * (y * z - w * x);
  R[ro + 6] = 2 * (x * z - w * y); R[ro + 7] = 2 * (y * z + w * x); R[ro + 8] = 1 - 2 * (x * x + y * y);
  return R;
}

/** rotations.quat_normalize, in place */
export function quatNormalize(q, qo = 0) {
  const n = Math.max(Math.hypot(q[qo], q[qo + 1], q[qo + 2], q[qo + 3]), 1e-9);
  for (let k = 0; k < 4; k++) q[qo + k] /= n;
  return q;
}

const copysign = (x, s) => (s < 0 || Object.is(s, -0) ? -Math.abs(x) : Math.abs(x));

/** rotations.mat_to_quat: w >= 0, the sqrt / copysign form */
export function matToQuat(R, ro, q, qo = 0) {
  const m00 = R[ro], m01 = R[ro + 1], m02 = R[ro + 2], m10 = R[ro + 3], m11 = R[ro + 4], m12 = R[ro + 5];
  const m20 = R[ro + 6], m21 = R[ro + 7], m22 = R[ro + 8];
  q[qo] = Math.sqrt(Math.max(1 + m00 + m11 + m22, 1e-12)) / 2;
  q[qo + 1] = copysign(Math.sqrt(Math.max(1 + m00 - m11 - m22, 1e-12)) / 2, m21 - m12);
  q[qo + 2] = copysign(Math.sqrt(Math.max(1 - m00 + m11 - m22, 1e-12)) / 2, m02 - m20);
  q[qo + 3] = copysign(Math.sqrt(Math.max(1 - m00 - m11 + m22, 1e-12)) / 2, m10 - m01);
  return quatNormalize(q, qo);
}

/** rotations.axis_angle_to_mat: Rodrigues, smooth at zero */
export function axisAngleToMat(v, vo, R, ro = 0) {
  const x = v[vo], y = v[vo + 1], z = v[vo + 2];
  const t2 = x * x + y * y + z * z, t = Math.sqrt(t2 + 1e-12), small = t2 < 1e-8;
  const a = small ? 1 - t2 / 6 : Math.sin(t) / t, b = small ? 0.5 - t2 / 24 : (1 - Math.cos(t)) / (t2 + 1e-12);
  // I + a K + b K^2, K = [[0,-z,y],[z,0,-x],[-y,x,0]]
  R[ro] = 1 + b * (-y * y - z * z); R[ro + 1] = -a * z + b * x * y; R[ro + 2] = a * y + b * x * z;
  R[ro + 3] = a * z + b * x * y; R[ro + 4] = 1 + b * (-x * x - z * z); R[ro + 5] = -a * x + b * y * z;
  R[ro + 6] = -a * y + b * x * z; R[ro + 7] = a * x + b * y * z; R[ro + 8] = 1 + b * (-x * x - y * y);
  return R;
}

/** rotations.mat_to_axis_angle: log map, clamped like torch */
export function matToAxisAngle(R, ro, v, vo = 0) {
  const tr = R[ro] + R[ro + 4] + R[ro + 8];
  const c = Math.min(Math.max((tr - 1) / 2, -1 + 1e-6), 1 - 1e-6);
  const th = Math.acos(c), s = Math.sin(th);
  const k = th < 1e-3 ? 0.5 + (th * th) / 12 : th / (2 * Math.max(s, 1e-6));
  v[vo] = (R[ro + 7] - R[ro + 5]) * k;
  v[vo + 1] = (R[ro + 2] - R[ro + 6]) * k;
  v[vo + 2] = (R[ro + 3] - R[ro + 1]) * k;
  return v;
}

/** rotations.yaw_mat */
export function yawMat(yaw, R, ro = 0) {
  const c = Math.cos(yaw), s = Math.sin(yaw);
  R[ro] = c; R[ro + 1] = -s; R[ro + 2] = 0; R[ro + 3] = s; R[ro + 4] = c; R[ro + 5] = 0; R[ro + 6] = 0; R[ro + 7] = 0; R[ro + 8] = 1;
  return R;
}

/** rotations.heading_mat in the task's 'twist' mode: yaw = atan2(R10 - R01, R00 + R11) */
export const headingMat = (R, ro, H, ho = 0) => yawMat(Math.atan2(R[ro + 3] - R[ro + 1], R[ro] + R[ro + 4]), H, ho);

/** rotations.rot6d: first two columns, [R00 R10 R20 R01 R11 R21] */
export function rot6dCols(R, ro, out, oo) {
  out[oo] = R[ro]; out[oo + 1] = R[ro + 3]; out[oo + 2] = R[ro + 6];
  out[oo + 3] = R[ro + 1]; out[oo + 4] = R[ro + 4]; out[oo + 5] = R[ro + 7];
  return out;
}

/** nn_transforms.repr6d2mat: 6D (first two rows) -> rotation by Gram-Schmidt, rows [x, y, z] */
export function repr6dToMat(get, R, ro = 0) {
  // get(k): component k of the 6D vector (G's output is strided)
  let x0 = get(0), x1 = get(1), x2 = get(2);
  const y0 = get(3), y1 = get(4), y2 = get(5);
  let n = Math.hypot(x0, x1, x2);
  x0 /= n; x1 /= n; x2 /= n;
  let z0 = x1 * y2 - x2 * y1, z1 = x2 * y0 - x0 * y2, z2 = x0 * y1 - x1 * y0;
  n = Math.hypot(z0, z1, z2);
  z0 /= n; z1 /= n; z2 /= n;
  const u0 = z1 * x2 - z2 * x1, u1 = z2 * x0 - z0 * x2, u2 = z0 * x1 - z1 * x0;
  R[ro] = x0; R[ro + 1] = x1; R[ro + 2] = x2; R[ro + 3] = u0; R[ro + 4] = u1; R[ro + 5] = u2; R[ro + 6] = z0; R[ro + 7] = z1; R[ro + 8] = z2;
  return R;
}

/** bridge.axis_rot: rotation about principal axis k */
export function axisRot(k, ang, R, ro = 0) {
  const c = Math.cos(ang), s = Math.sin(ang);
  R.fill(0, ro, ro + 9);
  if (k === 0) { R[ro] = 1; R[ro + 4] = c; R[ro + 5] = -s; R[ro + 7] = s; R[ro + 8] = c; }
  else if (k === 1) { R[ro] = c; R[ro + 2] = s; R[ro + 4] = 1; R[ro + 6] = -s; R[ro + 8] = c; }
  else { R[ro] = c; R[ro + 1] = -s; R[ro + 3] = s; R[ro + 4] = c; R[ro + 8] = 1; }
  return R;
}

/** geodesic step: O = R0 exp(f log(R0^T R1)) (bridge.plan_reference's root, core.plan's cross-fade) */
const _t = new Float64Array(9), _u = new Float64Array(9), _v = new Float64Array(3);
export function slerpMat(R0, a, R1, b, f, O, o = 0) {
  mtm(R0, a, R1, b, _t, 0);
  matToAxisAngle(_t, 0, _v, 0);
  _v[0] *= f; _v[1] *= f; _v[2] *= f;
  axisAngleToMat(_v, 0, _u, 0);
  return mm(R0, a, _u, 0, O, o);
}

/** a wxyz yaw quaternion about BVH +Y (control.yaw_quat) */
export const yawQuat = (yaw) => [Math.cos(yaw / 2), 0, Math.sin(yaw / 2), 0];
