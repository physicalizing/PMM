// The PFNN runtime in JavaScript: a port of the official demo (demo/pfnn.cpp of Holden et al. 2017, through a
// bit-faithful numpy port) -- the phase-functioned network in MODE_CONSTANT (the demo's mode: the 50 precomputed
// phases), the demo's trajectory / gait / joystick blending, the phase update, the heightmap sampling, and the 31-joint
// foot IK of the release skeleton (optional, as in the demo).
//
//   const net = new Net(meta, cpBytes, statsBytes);            // control points -> the 50 phase tables (save_network)
//   const hm = Heightmap.tiled(raw, w, h, tile, offset);       // the demo's sample() on the mirror-tiled map
//   const sim = new PFNNDemo(net, hm, { parents, ik, tune });
//   sim.reset([x, z], yaw);  sim.cam.yaw = ...;  sim.step(axes);  sim.jointsWorld()   // PFNN world: Y up, cm, faces +Z
//
// tune (control.mjs RUNTIMES): {gaitSmooth, faceAssist}; the default is the demo's runtime (0.1, 0) bit for bit.
// gaitSmooth replaces extra_gait_smooth; faceAssist > 0 slerps the root's facing that fraction per frame toward
// targetDir after the network's own turn (post_render, while |targetVel| > 0.1 cm per frame). sim.tune can change live.
//
// Numerics: all state is float32 (Float32Array) as in the C++ / numpy port, and the elementwise expressions round after
// every operation (Math.fround) in numpy's order, so they are the numpy float32 results bit for bit. Not bit-exact:
// matrix products (numpy calls BLAS; here a double accumulation rounded once), np.linalg.inv (LAPACK; here an LU with
// partial pivoting) and float32 exp (numpy's SIMD exp): each within an ulp or so.
// Kept from the C++: the extra heightmap column (in the exported raw data), the
// one-past-the-block read of the future trajectory (i / 10 = 11), the left toe's side1 sample at (side0.x, side1.z), the
// MODE_CONSTANT index clamped to 49. Not ported: the demo's areas (walls / jump / crouch zones).

const f = Math.fround;
export const LENGTH = 120, HALF = 60, HDIM = 512, JOINT_NUM = 31;
export const STICK_L_H = 0, STICK_L_V = 1, STICK_R_H = 2, STICK_R_V = 3, TRIGGER_L = 4, TRIGGER_R = 5;
const J_ROOT_L = 1, J_HIP_L = 2, J_KNEE_L = 3, J_HEEL_L = 4, J_TOE_L = 5;
const J_ROOT_R = 6, J_HIP_R = 7, J_KNEE_R = 8, J_HEEL_R = 9, J_TOE_R = 10;
const HL = 0, HR = 1, TL = 2, TR = 3;
const PI = Math.PI;
const EPS32 = 1.1920928955078125e-7;
const GAITS = ['stand', 'walk', 'jog', 'crouch', 'jump', 'bump'];
const OPT = { extra_direction_smooth: 0.9, extra_velocity_smooth: 0.9, extra_strafe_smooth: 0.9, extra_crouched_smooth: 0.9,
  extra_gait_smooth: 0.1, extra_joint_smooth: 0.5 };

// ---------------------------------------------------------------------------------------------------------- float32 helpers
// vectors: arrays / Float32Array of 3 (or 4); 3x3 matrices: Float32Array(9) row-major, M[3 r + c] = math M[r, c]
const sub3 = (a, b) => [f(a[0] - b[0]), f(a[1] - b[1]), f(a[2] - b[2])];
const add3 = (a, b) => [f(a[0] + b[0]), f(a[1] + b[1]), f(a[2] + b[2])];
const scale3 = (s, a) => [f(s * a[0]), f(s * a[1]), f(s * a[2])];
const neg3 = (a) => [-a[0], -a[1], -a[2]];
/** numpy (a * b).sum() on float32: products rounded, summed left to right in float32 */
const dot3 = (a, b) => f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2]));
const length = (v) => f(Math.sqrt(dot3(v, v)));
function normalize(v) { const s = f(Math.sqrt(dot3(v, v))); return [f(v[0] / s), f(v[1] / s), f(v[2] / s)]; }
const cross = (a, b) => [f(f(a[1] * b[2]) - f(a[2] * b[1])), f(f(a[2] * b[0]) - f(a[0] * b[2])), f(f(a[0] * b[1]) - f(a[1] * b[0]))];
/** glm::mix on vectors: x + a (y - x) */
function mixV(x, y, a) { const fa = f(a), o = new Array(x.length); for (let i = 0; i < x.length; i++) o[i] = f(x[i] + f(fa * f(y[i] - x[i]))); return o; }
/** glm::mix on scalars (the port's float32 scalar branch) */
const mixS = (x, y, a) => { const fx = f(x); return f(fx + f(f(a) * f(f(y) - fx))); };
const clamp = (x, lo, hi) => f(Math.min(Math.max(f(x), f(lo)), f(hi)));
/** float32 matrix @ vector (BLAS-like: double accumulation, one rounding) */
const mv3 = (M, v) => [f(M[0] * v[0] + M[1] * v[1] + M[2] * v[2]), f(M[3] * v[0] + M[4] * v[1] + M[5] * v[2]), f(M[6] * v[0] + M[7] * v[1] + M[8] * v[2])];
function mm3(A, B) {
  const o = new Float32Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
  return o;
}
function mm4(A, B, o = new Float32Array(16)) {
  for (let r = 0; r < 4; r++) for (let c = 0; c < 4; c++) o[4 * r + c] = A[4 * r] * B[c] + A[4 * r + 1] * B[4 + c] + A[4 * r + 2] * B[8 + c] + A[4 * r + 3] * B[12 + c];
  return o;
}
const mv4 = (M, v) => [0, 1, 2, 3].map((r) => f(M[4 * r] * v[0] + M[4 * r + 1] * v[1] + M[4 * r + 2] * v[2] + M[4 * r + 3] * v[3]));

/** np.linalg.inv on float32 (n x n row-major): LU with partial pivoting (reciprocal scaling, as LAPACK's getf2), then the
 * two triangular solves per column of I, all rounded to float32 */
function inv(A, n) {
  const a = Float32Array.from(A), piv = new Int32Array(n);
  for (let j = 0; j < n; j++) {
    let p = j, best = Math.abs(a[n * j + j]);
    for (let i = j + 1; i < n; i++) if (Math.abs(a[n * i + j]) > best) { best = Math.abs(a[n * i + j]); p = i; }
    piv[j] = p;
    if (p !== j) for (let c = 0; c < n; c++) { const t = a[n * j + c]; a[n * j + c] = a[n * p + c]; a[n * p + c] = t; }
    const r = f(1 / a[n * j + j]);
    for (let i = j + 1; i < n; i++) a[n * i + j] = f(a[n * i + j] * r);
    for (let i = j + 1; i < n; i++) for (let c = j + 1; c < n; c++) a[n * i + c] = f(a[n * i + c] - f(a[n * i + j] * a[n * j + c]));
  }
  const out = new Float32Array(n * n);
  for (let col = 0; col < n; col++) {
    const b = new Float32Array(n);
    b[col] = 1;
    for (let j = 0; j < n; j++) if (piv[j] !== j) { const t = b[j]; b[j] = b[piv[j]]; b[piv[j]] = t; }
    for (let k = 0; k < n; k++) if (b[k] !== 0) for (let i = k + 1; i < n; i++) b[i] = f(b[i] - f(b[k] * a[n * i + k]));
    for (let k = n - 1; k >= 0; k--) if (b[k] !== 0) { b[k] = f(b[k] / a[n * k + k]); for (let i = 0; i < k; i++) b[i] = f(b[i] - f(b[k] * a[n * i + k])); }
    for (let i = 0; i < n; i++) out[n * i + col] = b[i];
  }
  return out;
}
const inv3 = (A) => inv(A, 3);
const inv4 = (A) => inv(A, 4);

/** glm::rotate(angle, axis) from the identity -> 3x3 */
export function rotate(angle, axis) {
  const a = f(angle), c = f(Math.cos(a)), s = f(Math.sin(a)), ax = normalize(axis), omc = f(1 - c);
  const t = [f(omc * ax[0]), f(omc * ax[1]), f(omc * ax[2])], R = new Float32Array(9);
  R[0] = f(c + f(t[0] * ax[0])); R[3] = f(f(t[0] * ax[1]) + f(s * ax[2])); R[6] = f(f(t[0] * ax[2]) - f(s * ax[1]));
  R[1] = f(f(t[1] * ax[0]) - f(s * ax[2])); R[4] = f(c + f(t[1] * ax[1])); R[7] = f(f(t[1] * ax[2]) + f(s * ax[0]));
  R[2] = f(f(t[2] * ax[0]) + f(s * ax[1])); R[5] = f(f(t[2] * ax[1]) - f(s * ax[0])); R[8] = f(c + f(t[2] * ax[2]));
  return R;
}
const Y_AXIS = [0, 1, 0];
export const rotY = (angle) => rotate(angle, Y_AXIS);

/** glm::angleAxis about +Y -> quaternion (w, x, y, z) */
function angleAxisY(angle) {
  const h = f(f(angle) * f(0.5)), s = f(Math.sin(h));
  return [f(Math.cos(h)), 0, s, 0];
}
const qdot = (a, b) => f(f(f(f(a[0] * b[0]) + f(a[1] * b[1])) + f(a[2] * b[2])) + f(a[3] * b[3]));
function slerp(x, y, a) {
  a = f(a);
  let z = y, cosT = qdot(x, y);
  if (cosT < 0) { z = y.map((v) => -v); cosT = -cosT; }
  if (cosT > f(1 - EPS32)) return x.map((v, i) => f(v + f(a * f(z[i] - v))));
  const ang = f(Math.acos(cosT)), s1 = f(Math.sin(f(f(1 - a) * ang))), s2 = f(Math.sin(f(a * ang))), s3 = f(Math.sin(ang));
  return x.map((v, i) => f(f(f(s1 * v) + f(s2 * z[i])) / s3));
}
function quatRotate(q, v) {
  const qv = [q[1], q[2], q[3]], uv = cross(qv, v), uuv = cross(qv, uv);
  return [0, 1, 2].map((i) => f(v[i] + f(f(f(uv[i] * q[0]) + uuv[i]) * 2)));
}
function mat3Cast(q) {
  const [w, x, y, z] = q;
  const qxx = f(x * x), qyy = f(y * y), qzz = f(z * z), qxz = f(x * z), qxy = f(x * y), qyz = f(y * z), qwx = f(w * x), qwy = f(w * y), qwz = f(w * z);
  const R = new Float32Array(9);
  R[0] = f(1 - f(2 * f(qyy + qzz))); R[3] = f(2 * f(qxy + qwz)); R[6] = f(2 * f(qxz - qwy));
  R[1] = f(2 * f(qxy - qwz)); R[4] = f(1 - f(2 * f(qxx + qzz))); R[7] = f(2 * f(qyz + qwx));
  R[2] = f(2 * f(qxz + qwy)); R[5] = f(2 * f(qyz - qwx)); R[8] = f(1 - f(2 * f(qxx + qyy)));
  return R;
}
/** glm::quat_cast(mat3); M row-major math convention (glm m[c][r] = M[r, c]) */
function quatCast(M) {
  const m = (c, r) => M[3 * r + c];
  const fx = f(f(m(0, 0) - m(1, 1)) - m(2, 2)), fy = f(f(m(1, 1) - m(0, 0)) - m(2, 2)), fz = f(f(m(2, 2) - m(0, 0)) - m(1, 1)), fw = f(f(m(0, 0) + m(1, 1)) + m(2, 2));
  let bi = 0, fb = fw;
  if (fx > fb) { fb = fx; bi = 1; }
  if (fy > fb) { fb = fy; bi = 2; }
  if (fz > fb) { fb = fz; bi = 3; }
  const bv = f(f(Math.sqrt(f(fb + 1))) * f(0.5)), mult = f(f(0.25) / bv);
  const d = (a, b) => f(f(a - b) * mult), s = (a, b) => f(f(a + b) * mult);
  if (bi === 0) return [bv, d(m(1, 2), m(2, 1)), d(m(2, 0), m(0, 2)), d(m(0, 1), m(1, 0))];
  if (bi === 1) return [d(m(1, 2), m(2, 1)), bv, s(m(0, 1), m(1, 0)), s(m(2, 0), m(0, 2))];
  if (bi === 2) return [d(m(2, 0), m(0, 2)), s(m(0, 1), m(1, 0)), bv, s(m(1, 2), m(2, 1))];
  return [d(m(0, 1), m(1, 0)), s(m(2, 0), m(0, 2)), s(m(1, 2), m(2, 1)), bv];
}
const Z_AXIS = [0, 0, 1];
function mixDirections(x, y, a) {
  return quatRotate(slerp(angleAxisY(Math.atan2(x[0], x[2])), angleAxisY(Math.atan2(y[0], y[2])), a), Z_AXIS);
}
/** 4x4 (row-major): slerp of the rotations, lerp of the translation column */
function mixTransforms(x, y, a) {
  const r3 = (M) => Float32Array.of(M[0], M[1], M[2], M[4], M[5], M[6], M[8], M[9], M[10]);
  const R = mat3Cast(slerp(quatCast(r3(x)), quatCast(r3(y)), a)), t = mixV([x[3], x[7], x[11], x[15]], [y[3], y[7], y[11], y[15]], a);
  return Float32Array.of(R[0], R[1], R[2], t[0], R[3], R[4], R[5], t[1], R[6], R[7], R[8], t[2], 0, 0, 0, t[3]);
}
function quatExp(l) {
  const w = length(l);
  let q;
  if (w < 0.01) q = [1, 0, 0, 0];
  else { const sw = f(f(Math.sin(w)) / w); q = [f(Math.cos(w)), f(l[0] * sw), f(l[1] * sw), f(l[2] * sw)]; }
  const n = f(Math.sqrt(qdot(q, q)));
  return q.map((v) => f(v / n));
}
const xform = (R, p) => Float32Array.of(R[0], R[1], R[2], p[0], R[3], R[4], R[5], p[1], R[6], R[7], R[8], p[2], 0, 0, 0, 1);
const rot3of = (M) => Float32Array.of(M[0], M[1], M[2], M[4], M[5], M[6], M[8], M[9], M[10]);
const posOf = (M) => [M[3], M[7], M[11]];

// ---------------------------------------------------------------------------------------------------------- network
/** the phase tables of save_network (PFNN's training code), from the 4 control points: the same float32 expression in the
 * same order, so the tables are the shipped W*_0nn.bin bit for bit */
export function phaseTable(cp, i) {
  const pscale = 4 * (i / 50), mu = f(pscale % 1.0), p1 = Math.trunc(pscale) % 4, p0 = (p1 + 3) % 4, p2 = (p1 + 1) % 4, p3 = (p1 + 2) % 4;
  const n = cp.length / 4, y0 = cp.subarray(p0 * n, p0 * n + n), y1 = cp.subarray(p1 * n, p1 * n + n), y2 = cp.subarray(p2 * n, p2 * n + n), y3 = cp.subarray(p3 * n, p3 * n + n);
  const out = new Float32Array(n), h = f(-0.5), a15 = f(1.5), a05 = f(0.5), a25 = f(2.5), a2 = f(2.0);
  for (let k = 0; k < n; k++) {
    const v0 = y0[k], v1 = y1[k], v2 = y2[k], v3 = y3[k];
    // ((-0.5 y0 + 1.5 y1 - 1.5 y2 + 0.5 y3) mu mu mu + (y0 - 2.5 y1 + 2.0 y2 - 0.5 y3) mu mu + (-0.5 y0 + 0.5 y2) mu + y1)
    const A = f(f(f(f(h * v0) + f(a15 * v1)) - f(a15 * v2)) + f(a05 * v3));
    const B = f(f(f(v0 - f(a25 * v1)) + f(a2 * v2)) - f(a05 * v3));
    const C = f(f(h * v0) + f(a05 * v2));
    out[k] = f(f(f(f(f(f(A * mu) * mu) * mu) + f(f(B * mu) * mu)) + f(C * mu)) + v1);
  }
  return out;
}

export class Net {
  /** meta: an entry of data/networks.json; cp: control-point bytes (W0, W1, W2, b0, b1, b2 of network.npz, float32); stats:
   * Xmean, Xstd, Ymean, Ystd (float32). onTable(i) reports the table build */
  constructor(meta, cp, stats, onTable = () => {}) {
    const X = meta.xdim, Y = meta.ydim, H = meta.hdim || HDIM;
    Object.assign(this, { xdim: X, ydim: Y, hdim: H, njoints: meta.njoints, meta });
    const fl = new Float32Array(cp.buffer, cp.byteOffset, cp.byteLength / 4);
    const sizes = [4 * H * X, 4 * H * H, 4 * Y * H, 4 * H, 4 * H, 4 * Y];
    let o = 0;
    this.cp = sizes.map((n) => { const a = fl.subarray(o, o + n); o += n; return a; });
    if (o !== fl.length) throw new Error(`control points: ${fl.length} floats, expected ${o}`);
    const st = new Float32Array(stats.buffer, stats.byteOffset, stats.byteLength / 4);
    this.Xmean = st.subarray(0, X); this.Xstd = st.subarray(X, 2 * X); this.Ymean = st.subarray(2 * X, 2 * X + Y); this.Ystd = st.subarray(2 * X + Y, 2 * X + 2 * Y);
    this.tables = [];
    for (let i = 0; i < 50; i++) { this.tables.push(this.cp.map((c) => phaseTable(c, i))); onTable(i); }
    this.x = new Float32Array(X); this.h0 = new Float32Array(H); this.h1 = new Float32Array(H); this.y = new Float32Array(Y);
  }

  /** MODE_CONSTANT's table index of a phase (radians): (int)(P / 2pi * 50) in double, clamped to 49 as the port */
  static index(P) { const i = Math.min(Math.trunc((P / (2 * PI)) * 50), 49); return i < 0 ? i + 50 : i; } // numpy wraps a negative index

  /** Xp (xdim) raw input, P phase (radians) -> Yp (ydim) raw output (a view reused by the next call) */
  predict(Xp, P) {
    const [W0, W1, W2, b0, b1, b2] = this.tables[Net.index(P)], { xdim: X, ydim: Y, hdim: H, x, h0, h1, y } = this;
    for (let i = 0; i < X; i++) x[i] = f(f(Xp[i] - this.Xmean[i]) / this.Xstd[i]);
    layer(W0, b0, x, h0, H, X, true);
    layer(W1, b1, h0, h1, H, H, true);
    layer(W2, b2, h1, y, Y, H, false);
    const out = new Float32Array(Y);
    for (let i = 0; i < Y; i++) out[i] = f(f(y[i] * this.Ystd[i]) + this.Ymean[i]);
    return out;
  }
}

function layer(W, b, x, out, rows, cols, elu) {
  for (let r = 0, k = 0; r < rows; r++) {
    let s = 0;
    for (let c = 0; c < cols; c++, k++) s += W[k] * x[c];
    const v = f(f(s) + b[r]);
    out[r] = elu ? f(f(Math.max(v, 0) + f(Math.exp(Math.min(v, 0)))) - 1) : v;
  }
}

// ---------------------------------------------------------------------------------------------------------- heightmap
/** struct Heightmap: data[x][y] (x = line), hscale 3.937 cm per cell, vscale 3 cm per unit, offset = the map's mean
 * (given), world (x, z) cm -> height cm by the demo's bilinear sample() */
export class Heightmap {
  constructor(data, w, h, offset, multiplier = 1.0) {
    Object.assign(this, { data, w, h, offset: f(offset) });
    this.hscale = f(3.937007874);
    this.vscale = f(f(multiplier) * f(3.0));
    this.cx = Math.trunc(w / 2); this.cz = Math.trunc(h / 2);
  }

  /** mirror tiling: np.pad(data, ((0, (n-1) w), (0, (n-1) h)), 'symmetric') = [a, reversed a, a, ...] per axis */
  static tiled(raw, w, h, tile, offset) {
    if (tile === 1) return new Heightmap(raw, w, h, offset);
    const W = w * tile, H = h * tile, d = new Float32Array(W * H);
    for (let X = 0; X < W; X++) {
      const tx = Math.trunc(X / w), x = tx % 2 ? w - 1 - (X % w) : X % w;
      for (let Y = 0; Y < H; Y++) {
        const ty = Math.trunc(Y / h), y = ty % 2 ? h - 1 - (Y % h) : Y % h;
        d[X * H + Y] = raw[x * h + y];
      }
    }
    return new Heightmap(d, W, H, offset);
  }

  sample(x, z) {
    const px = f(f(f(x) / this.hscale) + this.cx), pz = f(f(f(z) / this.hscale) + this.cz);
    const a0 = f(px % 1), a1 = f(pz % 1), W = this.w, H = this.h;
    const x0 = Math.min(Math.max(Math.floor(px), 0), W - 1), x1 = Math.min(Math.max(Math.ceil(px), 0), W - 1);
    const y0 = Math.min(Math.max(Math.floor(pz), 0), H - 1), y1 = Math.min(Math.max(Math.ceil(pz), 0), H - 1);
    const d = this.data, o = this.offset, vs = this.vscale;
    const s0 = f(vs * f(d[x0 * H + y0] - o)), s1 = f(vs * f(d[x1 * H + y0] - o)), s2 = f(vs * f(d[x0 * H + y1] - o)), s3 = f(vs * f(d[x1 * H + y1] - o));
    const u = f(1 - a0), v = f(1 - a1);
    return f(f(f(f(s0 * u) + f(s1 * a0)) * v) + f(f(f(s2 * u) + f(s3 * a0)) * a1));
  }

  /** the map's extent in PFNN world (cm): [xmin, xmax, zmin, zmax] of the lattice */
  get extent() { const hs = this.hscale; return [-this.cx * hs, (this.w - 1 - this.cx) * hs, -this.cz * hs, (this.h - 1 - this.cz) * hs]; }
}

// ---------------------------------------------------------------------------------------------------------- demo
class Camera {
  constructor() { this.target = new Float32Array(3); this.pitch = f(PI / 6); this.yaw = 0; this.distance = f(300); }
  position() {
    const posn = mv3(rotY(this.yaw), [this.distance, 0, 0]), axis = normalize(cross(posn, Y_AXIS));
    return add3(mv3(rotate(this.pitch, axis), posn), this.target);
  }
  direction() { return normalize(sub3(this.target, this.position())); }
}

/** a joystick frame: axes (6) as SDL reads them (sticks -32768..32767, triggers -32768 = released) */
export const restAxes = () => [0, 0, 0, 0, -32768, -32768];

export class PFNNDemo {
  /** net: Net; hm: Heightmap; parents (njoints) ints; ik: the release skeleton's foot IK (31 joints only) */
  constructor(net, hm, { parents, ik = false, tune = {} } = {}) {
    this.tune = { gaitSmooth: OPT.extra_gait_smooth, faceAssist: 0, ...tune };
    const J = (this.J = net.njoints);
    if (ik && J !== JOINT_NUM) throw new Error('the IK block is written for the release skeleton (31 joints)');
    Object.assign(this, { net, hm, parents: Int32Array.from(parents), enableIk: ik });
    const Wd = HALF / 10;
    this.opos = 8 + Wd * 4; this.ovel = this.opos + J * 3; this.orot = this.opos + J * 6;
    this.cam = new Camera();
    this.phase = 0;
    this.strafeAmount = this.strafeTarget = this.crouchedAmount = this.crouchedTarget = 0;
    this.jpos = new Float32Array(J * 3); this.jvel = new Float32Array(J * 3);
    this.anim = Array.from({ length: J }, () => eye4()); this.glob = Array.from({ length: J }, () => eye4());
    this.tpos = new Float32Array(LENGTH * 3); this.tdir = new Float32Array(LENGTH * 3);
    this.trot = Array.from({ length: LENGTH }, () => eye3()); this.theight = new Float32Array(LENGTH);
    this.gait = Object.fromEntries(GAITS.map((k) => [k, new Float32Array(LENGTH)]));
    this.width = f(25);
    this.targetDir = [0, 0, 1]; this.targetVel = [0, 0, 0];
    this.ikLock = new Float32Array(4); this.ikPos = Array.from({ length: 4 }, () => [0, 0, 0]); this.ikHeight = new Float32Array(4);
    this.ikFade = f(0.075); this.ikThreshold = f(0.8); this.ikSmoothness = f(0.5); this.heelHeight = f(5); this.toeHeight = f(4);
    this.Xp = new Float32Array(net.xdim);
    this.Yp = Float32Array.from(net.Ymean);
    this.jointsNoIk = new Float32Array(J * 3);
    this.frame = 0;
  }

  /** reset(), l. 1035-1077, with the port's yaw (rotates the pose, trajectory and facing about +Y) */
  reset(position, yaw = 0) {
    const Yp = this.net.Ymean, rp = [f(position[0]), this.hm.sample(position[0], position[1]), f(position[1])];
    const R = yaw === 0 ? eye3() : rotY(yaw), d0 = mv3(R, Z_AXIS);
    for (let i = 0; i < LENGTH; i++) {
      this.tpos.set(rp, 3 * i); this.trot[i] = Float32Array.from(R); this.tdir.set(d0, 3 * i); this.theight[i] = rp[1];
      for (const k of GAITS) this.gait[k][i] = 0;
    }
    if (yaw !== 0) this.targetDir = d0.slice();
    for (let i = 0; i < this.J; i++) {
      this.jpos.set(add3(mv3(R, Yp.subarray(this.opos + 3 * i, this.opos + 3 * i + 3)), rp), 3 * i);
      this.jvel.set(mv3(R, Yp.subarray(this.ovel + 3 * i, this.ovel + 3 * i + 3)), 3 * i);
    }
    this.phase = 0;
    for (let k = 0; k < 4; k++) { this.ikPos[k] = [0, 0, 0]; this.ikLock[k] = 0; this.ikHeight[k] = rp[1]; }
  }

  forwardKinematics() {
    const { anim, glob, parents } = this, t = new Float32Array(16);
    for (let i = 0; i < this.J; i++) {
      let g = Float32Array.from(anim[i]);
      for (let j = parents[i]; j !== -1; j = parents[j]) { mm4(anim[j], g, t); g.set(t); }
      glob[i] = g;
    }
  }

  /** pre_render (l. 1423-1929): axes (6) of the frame */
  preRender(axes) {
    const o = OPT, cam = this.cam, H = HALF, g = this.gait, hm = this.hm;
    // camera (the right stick: the page sets cam.yaw directly, the stick stays at rest)
    let xm = axes[STICK_R_H], ym = axes[STICK_R_V];
    if (Math.abs(xm) + Math.abs(ym) < 10000) xm = ym = 0;
    cam.pitch = f(Math.min(Math.max(cam.pitch + (ym / 32768) * 0.03, PI / 16), (2 * PI) / 5));
    cam.yaw = f(cam.yaw + (xm / 32768) * 0.03);
    // target direction / velocity (l. 1445-1466)
    let xv = -axes[STICK_L_H], yv = -axes[STICK_L_V];
    if (Math.abs(xv) + Math.abs(yv) < 10000) xv = yv = 0;
    const cd = cam.direction();
    let tdn = normalize([cd[0], 0, cd[2]]);
    const ttr = rotY(Math.atan2(tdn[0], tdn[2]));
    const speed = f(2.5 + 2.5 * (axes[TRIGGER_R] / 32768 + 1));
    const tvn = scale3(speed, mv3(ttr, [f(xv / 32768), 0, f(yv / 32768)]));
    this.targetVel = mixV(this.targetVel, tvn, o.extra_velocity_smooth);
    this.strafeTarget = f((axes[TRIGGER_L] / 32768 + 1) / 2);
    this.strafeAmount = mixS(this.strafeAmount, this.strafeTarget, o.extra_strafe_smooth);
    const tvd = length(this.targetVel) < 1e-5 ? this.targetDir : normalize(this.targetVel);
    tdn = mixDirections(tvd, tdn, this.strafeAmount);
    this.targetDir = mixDirections(this.targetDir, tdn, o.extra_direction_smooth);
    this.crouchedAmount = mixS(this.crouchedAmount, this.crouchedTarget, o.extra_crouched_smooth);
    // gait (l. 1470-1499)
    const tv = length(this.targetVel), tgt = { stand: 0, walk: 0, jog: 0, crouch: 0, jump: 0, bump: 0 };
    if (tv < 0.1) tgt.stand = f(1 - clamp(f(tv / f(0.1)), 0, 1));
    else if (this.crouchedAmount > 0.1) tgt.crouch = this.crouchedAmount;
    else if (axes[TRIGGER_R] / 32768 + 1) tgt.jog = 1;
    else tgt.walk = 1;
    for (const k of GAITS) g[k][H] = mixS(g[k][H], tgt[k], this.tune.gaitSmooth);
    // predict the future trajectory (l. 1503-1549); no walls
    const tp = this.tpos, td = this.tdir, blend = new Float32Array(LENGTH * 3);
    blend.set(tp.subarray(3 * H, 3 * H + 3), 3 * H);
    const s = this.strafeAmount, biasPos = mixS(0.5, 1.0, s), biasDir = mixS(2.0, 0.5, s);
    for (let i = H + 1; i < LENGTH; i++) {
      const fr = f(1 - f(f(i - H) / f(H))), scalePos = f(1 - f(Math.pow(fr, biasPos))), scaleDir = f(1 - f(Math.pow(fr, biasDir)));
      const dv = mixV(sub3(tp.subarray(3 * i, 3 * i + 3), tp.subarray(3 * i - 3, 3 * i)), this.targetVel, scalePos);
      blend.set(add3(blend.subarray(3 * i - 3, 3 * i), dv), 3 * i);
      td.set(mixDirections(td.subarray(3 * i, 3 * i + 3), this.targetDir, scaleDir), 3 * i);
      this.theight[i] = this.theight[H];
      for (const k of GAITS) g[k][i] = g[k][H];
    }
    tp.set(blend.subarray(3 * (H + 1)), 3 * (H + 1));
    for (let i = H; i < LENGTH; i++) g.jump[i] = 0; // no jump areas; no crouch areas
    for (let i = 0; i < LENGTH; i++) g.bump[i] = 0; // no walls
    for (let i = 0; i < LENGTH; i++) this.trot[i] = rotY(Math.atan2(td[3 * i], td[3 * i + 2]));
    // trajectory heights (l. 1593-1600)
    for (let i = H; i < LENGTH; i++) tp[3 * i + 1] = hm.sample(tp[3 * i], tp[3 * i + 2]);
    let acc = 0;
    for (let i = 0; i < LENGTH; i += 10) acc = f(acc + f(tp[3 * i + 1] / f(LENGTH / 10)));
    this.theight[H] = acc;
    const rootPos = [tp[3 * H], this.theight[H], tp[3 * H + 2]], rootRot = Float32Array.from(this.trot[H]), Rinv = inv3(rootRot);
    const Xp = this.Xp, w = LENGTH / 10, J = this.J;
    for (let i = 0; i < LENGTH; i += 10) { // input trajectory positions / directions
      const p = mv3(Rinv, sub3(tp.subarray(3 * i, 3 * i + 3), rootPos)), d = mv3(Rinv, td.subarray(3 * i, 3 * i + 3)), k = i / 10;
      Xp[k] = p[0]; Xp[w + k] = p[2]; Xp[2 * w + k] = d[0]; Xp[3 * w + k] = d[2];
    }
    for (let i = 0; i < LENGTH; i += 10) { // gaits
      const k = i / 10;
      Xp[4 * w + k] = g.stand[i]; Xp[5 * w + k] = g.walk[i]; Xp[6 * w + k] = g.jog[i]; Xp[7 * w + k] = g.crouch[i]; Xp[8 * w + k] = g.jump[i]; Xp[9 * w + k] = 0;
    }
    const prevRoot = [tp[3 * (H - 1)], this.theight[H - 1], tp[3 * (H - 1) + 2]], Pinv = inv3(this.trot[H - 1]), o0 = w * 10;
    for (let i = 0; i < J; i++) {
      const p = mv3(Pinv, sub3(this.jpos.subarray(3 * i, 3 * i + 3), prevRoot)), v = mv3(Pinv, this.jvel.subarray(3 * i, 3 * i + 3));
      Xp.set(p, o0 + 3 * i); Xp.set(v, o0 + J * 3 + 3 * i);
    }
    const o1 = w * 10 + J * 6, wr = [this.width, 0, 0], wl = [-this.width, 0, 0];
    for (let i = 0; i < LENGTH; i += 10) { // trajectory heights
      const k = i / 10, P = tp.subarray(3 * i, 3 * i + 3), pr = add3(P, mv3(this.trot[i], wr)), pl = add3(P, mv3(this.trot[i], wl));
      Xp[o1 + k] = f(hm.sample(pr[0], pr[2]) - rootPos[1]);
      Xp[o1 + w + k] = f(P[1] - rootPos[1]);
      Xp[o1 + 2 * w + k] = f(hm.sample(pl[0], pl[2]) - rootPos[1]);
    }
    // regression (l. 1664)
    const Yp = (this.Yp = this.net.predict(Xp, this.phase));
    // build the local transforms (l. 1687-1724)
    const sm = o.extra_joint_smooth;
    for (let i = 0; i < J; i++) {
      const pos = add3(mv3(rootRot, Yp.subarray(this.opos + 3 * i, this.opos + 3 * i + 3)), rootPos);
      const vel = mv3(rootRot, Yp.subarray(this.ovel + 3 * i, this.ovel + 3 * i + 3));
      const rot = mm3(rootRot, mat3Cast(quatExp(Yp.subarray(this.orot + 3 * i, this.orot + 3 * i + 3))));
      this.jpos.set(mixV(add3(this.jpos.subarray(3 * i, 3 * i + 3), vel), pos, sm), 3 * i);
      this.jvel.set(vel, 3 * i);
      this.glob[i] = xform(rot, pos);
    }
    for (let i = 0; i < J; i++) this.anim[i] = i === 0 ? Float32Array.from(this.glob[0]) : mm4(inv4(this.glob[this.parents[i]]), this.glob[i]);
    this.forwardKinematics();
    for (let i = 0; i < J; i++) this.jointsNoIk.set(posOf(this.glob[i]), 3 * i);
    if (this.enableIk) this.ik(Yp);
  }

  /** IK::two_joint (l. 907-943) */
  twoJoint(a, b, c, t, eps, aPR, bPR, aGR, bGR, ia, ib) {
    const lc = length(sub3(b, a)), la = length(sub3(b, c)), lt = clamp(length(sub3(t, a)), eps, f(f(lc + la) - eps));
    if (length(sub3(c, t)) < eps) return;
    const acos = (x) => f(Math.acos(clamp(x, -1, 1)));
    const acAb0 = acos(dot3(normalize(sub3(c, a)), normalize(sub3(b, a))));
    const baBc0 = acos(dot3(normalize(sub3(a, b)), normalize(sub3(c, b))));
    const acAt0 = acos(dot3(normalize(sub3(c, a)), normalize(sub3(t, a))));
    const acAb1 = acos(f(f(f(f(la * la) - f(lc * lc)) - f(lt * lt)) / f(f(-2 * lc) * lt)));
    const baBc1 = acos(f(f(f(f(lt * lt) - f(lc * lc)) - f(la * la)) / f(f(-2 * lc) * la)));
    const a0 = normalize(cross(sub3(b, a), sub3(c, a))), a1 = normalize(cross(sub3(t, a), sub3(c, a)));
    const r0 = rotate(f(acAb1 - acAb0), neg3(a0)), r1 = rotate(f(baBc1 - baBc0), neg3(a0)), r2 = rotate(acAt0, neg3(a1));
    const al = mm3(inv3(rot3of(aPR)), mm3(mm3(r2, r0), rot3of(aGR))), bl = mm3(inv3(rot3of(bPR)), mm3(r1, rot3of(bGR)));
    setRot(this.anim[ia], al);
    setRot(this.anim[ib], bl);
  }

  /** the demo's IK (l. 1728-1927) on the release skeleton */
  ik(Yp) {
    const hm = this.hm, w = [Yp[4], Yp[5], Yp[6], Yp[7]];
    let G = this.glob;
    const key = { [HL]: posOf(G[J_HEEL_L]), [TL]: posOf(G[J_TOE_L]), [HR]: posOf(G[J_HEEL_R]), [TR]: posOf(G[J_TOE_R]) };
    for (const k of [HL, TL, HR, TR]) key[k] = mixV(key[k], this.ikPos[k], this.ikLock[k]);
    for (const [k, hh] of [[HL, this.heelHeight], [TL, this.toeHeight], [HR, this.heelHeight], [TR, this.toeHeight]]) {
      this.ikHeight[k] = mixS(this.ikHeight[k], f(hm.sample(key[k][0], key[k][2]) + hh), this.ikSmoothness);
    }
    for (const k of [HL, TL, HR, TR]) key[k][1] = Math.max(key[k][1], this.ikHeight[k]);
    this.twoJoint(posOf(G[J_HIP_L]), posOf(G[J_KNEE_L]), posOf(G[J_HEEL_L]), key[HL], f(1), G[J_ROOT_L], G[J_HIP_L], G[J_HIP_L], G[J_KNEE_L], J_HIP_L, J_KNEE_L);
    this.twoJoint(posOf(G[J_HIP_R]), posOf(G[J_KNEE_R]), posOf(G[J_HEEL_R]), key[HR], f(1), G[J_ROOT_R], G[J_HIP_R], G[J_HIP_R], G[J_KNEE_R], J_HIP_R, J_KNEE_R);
    this.forwardKinematics();
    G = this.glob;
    // rotate the heels (l. 1786-1842)
    const hb = f(4), blend = w.map((x) => Math.min(Math.max(f(x * f(2.5)), 0), 1)), th = this.toeHeight;
    const side = (M, dx) => { const s = mv4(M, [dx, 0, 0, 1]); return [f(s[0] / s[3]), f(s[1] / s[3]), f(s[2] / s[3])]; };
    {
      const heel = posOf(G[J_HEEL_L]), s0 = side(G[J_HEEL_L], 10), s1 = side(G[J_HEEL_L], -10), floor = key[TL].slice();
      s0[1] = clamp(f(hm.sample(s0[0], s0[2]) + th), f(heel[1] - hb), f(heel[1] + hb));
      s1[1] = clamp(f(hm.sample(s1[0], s1[2]) + th), f(heel[1] - hb), f(heel[1] + hb));
      floor[1] = clamp(floor[1], f(heel[1] - hb), f(heel[1] + hb));
      const tz = normalize(sub3(floor, heel)), tx0 = normalize(sub3(s0, s1)), ty = normalize(cross(tx0, tz)), tx = cross(tz, ty);
      const tgt = cols4(tx, neg3(ty), tz, heel);
      this.anim[J_HEEL_L] = mixTransforms(this.anim[J_HEEL_L], mm4(inv4(G[J_KNEE_L]), tgt), blend[1]);
    }
    {
      const heel = posOf(G[J_HEEL_R]), s0 = side(G[J_HEEL_R], 10), s1 = side(G[J_HEEL_R], -10), floor = key[TR].slice();
      s0[1] = clamp(f(hm.sample(s0[0], s0[2]) + th), f(heel[1] - hb), f(heel[1] + hb));
      s1[1] = clamp(f(hm.sample(s1[0], s1[2]) + th), f(heel[1] - hb), f(heel[1] + hb));
      floor[1] = clamp(floor[1], f(heel[1] - hb), f(heel[1] + hb));
      const tz = normalize(sub3(floor, heel)), tx0 = normalize(sub3(s0, s1)), ty = normalize(cross(tz, tx0)), tx = cross(tz, ty);
      const tgt = cols4(neg3(tx), ty, tz, heel);
      this.anim[J_HEEL_R] = mixTransforms(this.anim[J_HEEL_R], mm4(inv4(G[J_KNEE_R]), tgt), blend[3]);
    }
    this.forwardKinematics();
    G = this.glob;
    // rotate the toes (l. 1846-1903)
    const tdn = f(0), tup = f(10);
    for (const [sd, JT, JH, kk] of [['l', J_TOE_L, J_HEEL_L, 1], ['r', J_TOE_R, J_HEEL_R, 3]]) {
      const toe = posOf(G[JT]);
      const pt = (v) => { const s = mv4(G[JT], v); return [f(s[0] / s[3]), f(s[1] / s[3]), f(s[2] / s[3])]; };
      const fwrd = pt([0, 0, 10, 1]), s0 = pt([10, 0, 0, 1]), s1 = pt([-10, 0, 0, 1]);
      fwrd[1] = clamp(f(hm.sample(fwrd[0], fwrd[2]) + th), f(toe[1] - tdn), f(toe[1] + tup));
      s0[1] = clamp(f(hm.sample(s0[0], s0[2]) + th), f(toe[1] - tdn), f(toe[1] + tup));
      s1[1] = clamp(f(hm.sample(sd === 'l' ? s0[0] : s1[0], s1[2]) + th), f(toe[1] - tdn), f(toe[1] + tup)); // l. 1862 (kept)
      const side0 = normalize(sub3(s0, s1)), fw = normalize(sub3(fwrd, toe)), up = normalize(cross(side0, fw)), side1 = cross(fw, up);
      this.anim[JT] = mixTransforms(this.anim[JT], mm4(inv4(G[JH]), cols4(side1, neg3(up), fw, toe)), blend[kk]);
    }
    this.forwardKinematics();
    G = this.glob;
    // update the locks (l. 1907-1925)
    if (this.ikLock[HL] === 0 && w[1] >= this.ikThreshold) { this.ikLock[HL] = 1; this.ikPos[HL] = posOf(G[J_HEEL_L]); this.ikLock[TL] = 1; this.ikPos[TL] = posOf(G[J_TOE_L]); }
    if (this.ikLock[HR] === 0 && w[3] >= this.ikThreshold) { this.ikLock[HR] = 1; this.ikPos[HR] = posOf(G[J_HEEL_R]); this.ikLock[TR] = 1; this.ikPos[TR] = posOf(G[J_TOE_R]); }
    if (this.ikLock[HL] > 0 && w[1] < this.ikThreshold) { this.ikLock[HL] = clamp(f(this.ikLock[HL] - this.ikFade), 0, 1); this.ikLock[TL] = clamp(f(this.ikLock[TL] - this.ikFade), 0, 1); }
    if (this.ikLock[HR] > 0 && w[3] < this.ikThreshold) { this.ikLock[HR] = clamp(f(this.ikLock[HR] - this.ikFade), 0, 1); this.ikLock[TR] = clamp(f(this.ikLock[TR] - this.ikFade), 0, 1); }
  }

  /** post_render (l. 1931-1999) */
  postRender() {
    const H = HALF, Yp = this.Yp, g = this.gait, tp = this.tpos, td = this.tdir;
    tp.copyWithin(0, 3, 3 * (H + 1)); td.copyWithin(0, 3, 3 * (H + 1)); this.theight.copyWithin(0, 1, H + 1);
    for (let i = 0; i < H; i++) this.trot[i] = this.trot[i + 1];
    for (const k of GAITS) g[k].copyWithin(0, 1, H + 1);
    const stand = f(Math.pow(f(1 - g.stand[H]), 0.25));
    const upd = mv3(this.trot[H], [Yp[0], 0, Yp[1]]);
    tp.set(add3(tp.subarray(3 * H, 3 * H + 3), scale3(stand, upd)), 3 * H);
    td.set(mv3(rotY(f(stand * -Yp[2])), td.subarray(3 * H, 3 * H + 3)), 3 * H);
    // responsive turning (tune.faceAssist, off in the demo's runtime): the facing a fraction of the way to targetDir
    const fa = this.tune.faceAssist;
    if (fa > 0 && length(this.targetVel) > 0.1) td.set(mixDirections(td.subarray(3 * H, 3 * H + 3), this.targetDir, fa), 3 * H);
    this.trot[H] = rotY(Math.atan2(td[3 * H], td[3 * H + 2]));
    const w = H / 10, R = this.trot[H], P = tp.slice(3 * H, 3 * H + 3);
    for (let i = H + 1; i < LENGTH; i++) { // l. 1976-1986 (i / 10 = 11 reads one past each block, kept)
      const m = f(((i - H) / 10) % 1.0), b = 8 + Math.trunc(i / 10) - w, um = f(1 - m);
      tp[3 * i] = f(f(um * Yp[b]) + f(m * Yp[b + 1]));
      tp[3 * i + 2] = f(f(um * Yp[b + w]) + f(m * Yp[b + w + 1]));
      td[3 * i] = f(f(um * Yp[b + 2 * w]) + f(m * Yp[b + 2 * w + 1]));
      td[3 * i + 2] = f(f(um * Yp[b + 3 * w]) + f(m * Yp[b + 3 * w + 1]));
      tp.set(add3(mv3(R, tp.subarray(3 * i, 3 * i + 3)), P), 3 * i);
      td.set(normalize(mv3(R, td.subarray(3 * i, 3 * i + 3))), 3 * i);
      this.trot[i] = rotY(Math.atan2(td[3 * i], td[3 * i + 2]));
    }
    // l. 1990: (float) * 2 pi (double) * Yp(3) in double, fmod in double, stored as float
    this.phase = f((this.phase + f(f(stand * f(0.9)) + f(0.1)) * (2 * PI) * Yp[3]) % (2 * PI));
    const cam = this.cam, tgt = [tp[3 * H], f(this.theight[H] + 100), tp[3 * H + 2]];
    for (let k = 0; k < 3; k++) cam.target[k] = f(cam.target[k] + 0.1 * f(tgt[k] - cam.target[k]));
    this.frame++;
  }

  step(axes) { this.preRender(axes); this.postRender(); }

  /** set_camera_yaw: the orbit camera's yaw (its horizontal view faces atan2(-cos yaw, sin yaw) = yaw - pi/2) */
  setCameraYaw(yaw) { this.cam.yaw = f(yaw); }

  /** (J*3) cm: the displayed skeleton (the global transforms' translations, after the IK when it is on) */
  jointsWorld(out = new Float32Array(this.J * 3)) { for (let i = 0; i < this.J; i++) out.set(posOf(this.glob[i]), 3 * i); return out; }

  /** (J*9) row-major: the global rotations (the predicted joint rotations before the IK) */
  rotations(out = new Float32Array(this.J * 9)) { for (let i = 0; i < this.J; i++) out.set(rot3of(this.glob[i]), 9 * i); return out; }

  /** the trajectory's 12 samples (every 10th of 120): positions and directions, PFNN world */
  samples() {
    const p = new Float32Array(36), d = new Float32Array(36);
    for (let k = 0; k < 12; k++) { p.set(this.tpos.subarray(30 * k, 30 * k + 3), 3 * k); d.set(this.tdir.subarray(30 * k, 30 * k + 3), 3 * k); }
    return { p, d };
  }

  /** the facing at the current frame (trajectory direction at the centre), PFNN world */
  facing() { return [this.tdir[3 * HALF], this.tdir[3 * HALF + 2]]; }
}

function eye3() { return Float32Array.of(1, 0, 0, 0, 1, 0, 0, 0, 1); }
function eye4() { return Float32Array.of(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1); }
function setRot(M, R) { M[0] = R[0]; M[1] = R[1]; M[2] = R[2]; M[4] = R[3]; M[5] = R[4]; M[6] = R[5]; M[8] = R[6]; M[9] = R[7]; M[10] = R[8]; }
const cols4 = (c0, c1, c2, c3) => Float32Array.of(c0[0], c1[0], c2[0], c3[0], c0[1], c1[1], c2[1], c3[1], c0[2], c1[2], c2[2], c3[2], 0, 0, 0, 1);
