// The speech-to-gesture closed loop, as in the paper's evaluation: G plans from the history and the speech and pi tracks
// the plan in MuJoCo ('phys'), or G alone, its own plan frames being the history ('kin'); hop 3, blend 2, each plan
// continues the previous one, time-aligned noise shared by consecutive plans, no guidance.
//
// No DOM: the networks come in as async functions
//   sample(past (1,54,6,10), audio (1,65,770), noise (4,54,6,55)) -> x (1,54,6,55)    the 4-step DDPM of one window
//   policy(obs (1,1950), goal (1,1410)) -> action (1,63)
//
// Frames: G frame = SMPL-X (y up, +z forward, root = world rotation); MuJoCo: x forward, y left, z up;
// R_mj = C R_g C^T, p_mj = C p_g (body.C_YUP). Matrices are row-major Float64Array(9); quaternions wxyz.
// Two 6D conventions: G's rows use the first two ROWS of a matrix (transforms.quat2repr6d), pi's goal the first two
// COLUMNS (rotations.rot6d).

// ------------------------------------------------------------------------------------------------ numbers
const F16 = (() => {
  const t = new Float32Array(65536);
  for (let h = 0; h < 65536; h++) {
    const s = h >> 15, e = (h >> 10) & 31, f = h & 1023;
    const v = e === 0 ? f * 2 ** -24 : e === 31 ? (f ? NaN : Infinity) : (1 + f / 1024) * 2 ** (e - 15);
    t[h] = s ? -v : v;
  }
  return t;
})();
export function f16ToF32(u16, out = new Float32Array(u16.length)) {
  for (let i = 0; i < u16.length; i++) out[i] = F16[u16[i]];
  return out;
}

/** 32-bit integer hash (lowbias32): the counter-based noise */
export function lowbias32(x) {
  x ^= x >>> 16;
  x = Math.imul(x, 0x7feb352d);
  x ^= x >>> 15;
  x = Math.imul(x, 0x846ca68b);
  x ^= x >>> 16;
  return x >>> 0;
}

/** n standard normals (float32), a function of (seed, n) */
export function normals(seed, n, out = new Float32Array(n)) {
  const key = lowbias32((seed + 0x9e3779b9) >>> 0);
  for (let k = 0; 2 * k < n; k++) {
    const u1 = ((lowbias32((2 * k) ^ key) >>> 8) + 0.5) / 16777216;
    const u2 = ((lowbias32((2 * k + 1) ^ key) >>> 8) + 0.5) / 16777216;
    const r = Math.sqrt(-2 * Math.log(u1)), a = 2 * Math.PI * u2;
    out[2 * k] = r * Math.cos(a);
    if (2 * k + 1 < n) out[2 * k + 1] = r * Math.sin(a);
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ 3x3 algebra
const M3 = () => new Float64Array(9);
export function mm(A, B, o = M3()) {
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[3 * i + j] = A[3 * i] * B[j] + A[3 * i + 1] * B[3 + j] + A[3 * i + 2] * B[6 + j];
  return o;
}
export function mtm(A, B, o = M3()) { // A^T B
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[3 * i + j] = A[i] * B[j] + A[3 + i] * B[3 + j] + A[6 + i] * B[6 + j];
  return o;
}
export function mmt(A, B, o = M3()) { // A B^T
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) o[3 * i + j] = A[3 * i] * B[3 * j] + A[3 * i + 1] * B[3 * j + 1] + A[3 * i + 2] * B[3 * j + 2];
  return o;
}
const mv = (R, x, o = new Float64Array(3)) => { const a = x[0], b = x[1], c = x[2]; o[0] = R[0] * a + R[1] * b + R[2] * c; o[1] = R[3] * a + R[4] * b + R[5] * c; o[2] = R[6] * a + R[7] * b + R[8] * c; return o; };
const mtv = (R, x, o = new Float64Array(3)) => { const a = x[0], b = x[1], c = x[2]; o[0] = R[0] * a + R[3] * b + R[6] * c; o[1] = R[1] * a + R[4] * b + R[7] * c; o[2] = R[2] * a + R[5] * b + R[8] * c; return o; };

/** principal-axis rotation (bridge.axis_rot) */
export function axisRot(k, ang, o = M3()) {
  const c = Math.cos(ang), s = Math.sin(ang);
  o.fill(0);
  if (k === 0) { o[0] = 1; o[4] = c; o[5] = -s; o[7] = s; o[8] = c; }
  else if (k === 1) { o[0] = c; o[2] = s; o[4] = 1; o[6] = -s; o[8] = c; }
  else { o[0] = c; o[1] = -s; o[3] = s; o[4] = c; o[8] = 1; }
  return o;
}

/** Rodrigues, smooth at zero (rotations.axis_angle_to_mat) */
export function expAA(v, o = M3()) {
  const x = v[0], y = v[1], z = v[2], t2 = x * x + y * y + z * z, th = Math.sqrt(t2 + 1e-12);
  const small = t2 < 1e-8;
  const a = small ? 1 - t2 / 6 : Math.sin(th) / th, b = small ? 0.5 - t2 / 24 : (1 - Math.cos(th)) / (t2 + 1e-12);
  // I + a K + b K^2, K = [[0,-z,y],[z,0,-x],[-y,x,0]]
  o[0] = 1 + b * (-y * y - z * z); o[1] = -a * z + b * x * y; o[2] = a * y + b * x * z;
  o[3] = a * z + b * x * y; o[4] = 1 + b * (-x * x - z * z); o[5] = -a * x + b * y * z;
  o[6] = -a * y + b * x * z; o[7] = a * x + b * y * z; o[8] = 1 + b * (-x * x - y * y);
  return o;
}

/** log map (rotations.mat_to_axis_angle, same clamps) */
export function logR(R, o = new Float64Array(3)) {
  const tr = R[0] + R[4] + R[8];
  const cos = Math.min(1 - 1e-6, Math.max(-1 + 1e-6, (tr - 1) / 2)), th = Math.acos(cos);
  const sc = th < 1e-3 ? 0.5 + (th * th) / 12 : th / (2 * Math.max(Math.sin(th), 1e-6));
  o[0] = (R[7] - R[5]) * sc; o[1] = (R[2] - R[6]) * sc; o[2] = (R[3] - R[1]) * sc;
  return o;
}

/** wxyz (normalised first, as transforms.quat2mat / rotations.quat_to_mat after quat_normalize) -> matrix */
export function quatToMat(q, k = 0, o = M3()) {
  let w = q[k], x = q[k + 1], y = q[k + 2], z = q[k + 3];
  const n = Math.hypot(w, x, y, z);
  w /= n; x /= n; y /= n; z /= n;
  o[0] = 1 - 2 * (y * y + z * z); o[1] = 2 * (x * y - z * w); o[2] = 2 * (x * z + y * w);
  o[3] = 2 * (x * y + z * w); o[4] = 1 - 2 * (x * x + z * z); o[5] = 2 * (y * z - x * w);
  o[6] = 2 * (x * z - y * w); o[7] = 2 * (y * z + x * w); o[8] = 1 - 2 * (x * x + y * y);
  return o;
}

/** matrix -> wxyz, w >= 0 (transforms.mat2quat: largest-component Shepperd) */
export function matToQuat(R, o = new Float64Array(4), k = 0) {
  const m00 = R[0], m11 = R[4], m22 = R[8];
  const d = [1 + m00 + m11 + m22, 1 + m00 - m11 - m22, 1 - m00 + m11 - m22, 1 - m00 - m11 + m22];
  let i = 0;
  for (let j = 1; j < 4; j++) if (d[j] > d[i]) i = j;
  let q;
  if (i === 0) q = [d[0], R[7] - R[5], R[2] - R[6], R[3] - R[1]];
  else if (i === 1) q = [R[7] - R[5], d[1], R[1] + R[3], R[2] + R[6]];
  else if (i === 2) q = [R[2] - R[6], R[1] + R[3], d[2], R[5] + R[7]];
  else q = [R[3] - R[1], R[2] + R[6], R[5] + R[7], d[3]];
  const n = Math.hypot(q[0], q[1], q[2], q[3]) * (q[0] < 0 ? -1 : 1);
  o[k] = q[0] / n; o[k + 1] = q[1] / n; o[k + 2] = q[2] / n; o[k + 3] = q[3] / n;
  return o;
}

/** 6D (first two rows) -> matrix, Gram-Schmidt as transforms.repr6d2mat; r6 read from a with stride s */
export function r6ToMat(a, k, s, o = M3()) {
  let x0 = a[k], x1 = a[k + s], x2 = a[k + 2 * s];
  const y0 = a[k + 3 * s], y1 = a[k + 4 * s], y2 = a[k + 5 * s];
  let n = Math.hypot(x0, x1, x2);
  x0 /= n; x1 /= n; x2 /= n;
  let z0 = x1 * y2 - x2 * y1, z1 = x2 * y0 - x0 * y2, z2 = x0 * y1 - x1 * y0;
  n = Math.hypot(z0, z1, z2);
  z0 /= n; z1 /= n; z2 /= n;
  o[0] = x0; o[1] = x1; o[2] = x2;
  o[3] = z1 * x2 - z2 * x1; o[4] = z2 * x0 - z0 * x2; o[5] = z0 * x1 - z1 * x0;
  o[6] = z0; o[7] = z1; o[8] = z2;
  return o;
}

const AX = { X: 0, Y: 1, Z: 2 };
/** angles of an intrinsic Tait-Bryan order (bridge.euler_from_mat): [a, b, c] */
export function eulerFromMat(R, order, o, k) {
  const i = AX[order[0]], j = AX[order[1]], l = AX[order[2]];
  const e = (i === 0 && j === 1) || (i === 1 && j === 2) || (i === 2 && j === 0) ? 1 : -1;
  o[k + 1] = Math.asin(Math.min(1 - 1e-6, Math.max(-1 + 1e-6, e * R[3 * i + l])));
  o[k] = Math.atan2(-e * R[3 * j + l], R[3 * l + l]);
  o[k + 2] = Math.atan2(-e * R[3 * i + j], R[3 * i + i]);
}

// ------------------------------------------------------------------------------------------------ Bridge
export class Bridge {
  constructor(meta) {
    this.C = Float64Array.from(meta.C);
    this.refs = meta.refs.map((r) => Float64Array.from(r));
    this.orders = meta.orders;
    this.axes = meta.orders.map((o) => [...o].map((c) => AX[c]));
    this.nh = this.refs.length; // 21 hinged bodies
    this._a = M3(); this._b = M3(); this._c = M3();
  }

  toMj(R, o = M3()) { return mmt(mm(this.C, R, this._a), this.C, o); }
  toG(R, o = M3()) { return mm(mtm(this.C, R, this._a), this.C, o); }

  /** G frame locals (22 mats, root = world) + root (3) -> MuJoCo {pos, rot, q (63)} (bridge.g_to_state) */
  gToState(Rs, root) {
    const C = this.C, q = new Float64Array(3 * this.nh), Rm = M3();
    for (let b = 0; b < this.nh; b++) {
      this.toMj(Rs[b + 1], Rm);
      eulerFromMat(mtm(this.refs[b], Rm, this._b), this.orders[b], q, 3 * b);
    }
    return { pos: mv(C, root), rot: this.toMj(Rs[0]), q };
  }

  /** MuJoCo pos, rot, q -> G frame locals (22 mats) and root (bridge.state_to_g) */
  stateToG(pos, rot, q) {
    const Rs = [this.toG(rot)];
    for (let b = 0; b < this.nh; b++) {
      let R = Float64Array.from(this.refs[b]);
      for (let a = 0; a < 3; a++) R = mm(R, axisRot(this.axes[b][a], q[3 * b + a], this._c));
      Rs.push(this.toG(R));
    }
    return { R: Rs, root: mtv(this.C, pos) };
  }

  /** 30 fps plan (T frames, frame 0 = pivot) -> 60 Hz reference, steps 0..n (bridge.plan_reference) */
  planReference(Rk, rootk, n, dt = 1 / 60) {
    const T = Rk.length, nj = 3 * this.nh, S = n + 2;
    const st = Rk.map((R, k) => this.gToState(R, rootk[k]));
    const P = [], Q = [], Rr = [];
    for (let s = 0; s < S; s++) {
      const a = s / 2, i0 = Math.min(Math.floor(a), T - 2), f = a - i0, A = st[i0], B = st[i0 + 1];
      P.push(Float64Array.from({ length: 3 }, (_, d) => A.pos[d] + f * (B.pos[d] - A.pos[d])));
      const q = new Float64Array(nj);
      for (let d = 0; d < nj; d++) q[d] = A.q[d] + f * (B.q[d] - A.q[d]);
      Q.push(q);
      const v = logR(mtm(A.rot, B.rot, this._a));
      Rr.push(mm(A.rot, expAA([f * v[0], f * v[1], f * v[2]])));
    }
    const out = { pos: P.slice(0, n + 1), rot: Rr.slice(0, n + 1), q: Q.slice(0, n + 1), v: [], w: [], qd: [] };
    for (let s = 0; s <= n; s++) {
      const lo = s === 0 ? 0 : s - 1, hi = s + 1, h = (hi - lo) * dt;
      out.v.push(Float64Array.from({ length: 3 }, (_, d) => (P[hi][d] - P[lo][d]) / h));
      const qd = new Float64Array(nj);
      for (let d = 0; d < nj; d++) qd[d] = (Q[hi][d] - Q[lo][d]) / h;
      out.qd.push(qd);
      const w = logR(mmt(Rr[hi], Rr[lo], this._a));
      out.w.push(Float64Array.from(w, (x) => x / h));
    }
    return out;
  }
}

// ------------------------------------------------------------------------------------------------ the task
export class Task {
  constructor(meta) {
    this.scale = Float64Array.from(meta.action_scale);
    this.qlo = Float64Array.from(meta.qlo);
    this.qhi = Float64Array.from(meta.qhi);
    this.legs = Uint8Array.from(meta.legs);
    this.nj = this.scale.length;
    this.nf = meta.n_fut;
    this.frameDim = meta.goal_frame_dim;
    this.obsDim = meta.obs_dim;
  }

  /** goal of the reference steps j+1 .. j+n_fut, root pose relative to the robot root (task.goal) */
  goal(s, ref, j, out = new Float32Array(this.nf * this.frameDim)) {
    const R = s.rot, nj = this.nj, M = M3(), d = new Float64Array(3), t = new Float64Array(3);
    for (let i = 0; i < this.nf; i++) {
      const k = j + 1 + i, o = i * this.frameDim, rp = ref.pos[k], rR = ref.rot[k];
      mtv(R, [rp[0] - s.pos[0], rp[1] - s.pos[1], rp[2] - s.pos[2]], d);
      out[o] = d[0]; out[o + 1] = d[1]; out[o + 2] = d[2];
      mtm(R, rR, M);
      out[o + 3] = M[0]; out[o + 4] = M[3]; out[o + 5] = M[6]; out[o + 6] = M[1]; out[o + 7] = M[4]; out[o + 8] = M[7];
      out.set(ref.q[k], o + 9);
      out.set(ref.qd[k], o + 9 + nj);
      mtv(rR, ref.v[k], t);
      out[o + 9 + 2 * nj] = t[0]; out[o + 10 + 2 * nj] = t[1]; out[o + 11 + 2 * nj] = t[2];
      mtv(rR, ref.w[k], t);
      out[o + 12 + 2 * nj] = t[0]; out[o + 13 + 2 * nj] = t[1]; out[o + 14 + 2 * nj] = t[2];
    }
    return out;
  }

  /** q - q0 | qd | gyro | gravity | previous action (task.obs_clean; q0 = 0) */
  obs(s, a, out = new Float32Array(this.obsDim), o = 0) {
    const nj = this.nj, g = mtv(s.rot, s.w), gr = mtv(s.rot, [0, 0, -1]);
    out.set(s.q, o);
    out.set(s.qd, o + nj);
    out[o + 2 * nj] = g[0]; out[o + 2 * nj + 1] = g[1]; out[o + 2 * nj + 2] = g[2];
    out[o + 2 * nj + 3] = gr[0]; out[o + 2 * nj + 4] = gr[1]; out[o + 2 * nj + 5] = gr[2];
    out.set(a, o + 2 * nj + 6);
    return out;
  }

  /** absolute action, clamped to the joint ranges: legs absolute, the rest residual on q_ref(t+1) (task.setpoint_action) */
  setpoint(a, qNext, out = new Float64Array(this.nj)) {
    for (let i = 0; i < this.nj; i++) {
      const raw = this.legs[i] ? a[i] : a[i] + qNext[i] / this.scale[i];
      out[i] = Math.min(Math.max(raw, this.qlo[i] / this.scale[i]), this.qhi[i] / this.scale[i]);
    }
    return out;
  }

  /** the action holding q: the legs' absolute value, 0 residual elsewhere (task.rest_action) */
  rest(q) {
    const a = new Float32Array(this.nj);
    for (let i = 0; i < this.nj; i++) if (this.legs[i]) a[i] = q[i] / this.scale[i];
    return a;
  }
}

// ------------------------------------------------------------------------------------------------ examples
/** an example file -> typed arrays; the audio rows inflated from f16 */
export function decodeExample(bytes, layout) {
  const out = {};
  for (const [k, [off, dt, shape]] of Object.entries(layout)) {
    const n = shape.reduce((a, b) => a * b, 1), T = { f64: Float64Array, f32: Float32Array, u16: Uint16Array }[dt];
    const buf = bytes.buffer.slice(bytes.byteOffset + off, bytes.byteOffset + off + n * T.BYTES_PER_ELEMENT);
    out[k] = new T(buf);
  }
  out.audio = f16ToF32(out.audio);
  return out;
}

/** G-frame (SMPL-X) local quaternion -> the same rotation in MuJoCo's frame: (w, C v) = (w, z, x, y) */
export function handToMj(H, out, o = 0) {
  for (let j = 0; j < H.length / 4; j++) {
    const k = 4 * j;
    out[o + k] = H[k]; out[o + k + 1] = H[k + 3]; out[o + k + 2] = H[k + 1]; out[o + k + 3] = H[k + 2];
  }
  return out;
}

function nlerpHands(A, B, a, out) {
  for (let j = 0; j < A.length; j += 4) {
    const sg = A[j] * B[j] + A[j + 1] * B[j + 1] + A[j + 2] * B[j + 2] + A[j + 3] * B[j + 3] + 1e-12 >= 0 ? 1 : -1;
    let n = 0;
    for (let c = 0; c < 4; c++) { out[j + c] = (1 - a) * A[j + c] + a * sg * B[j + c]; n += out[j + c] ** 2; }
    n = Math.sqrt(n);
    for (let c = 0; c < 4; c++) out[j + c] /= n;
  }
  return out;
}

// ------------------------------------------------------------------------------------------------ one character
/**
 * One generated character over a 20 s segment.
 *   mode 'phys': G plans, pi tracks the plan in MuJoCo, G's history = the simulated body (+ the plan's fingers);
 *   mode 'kin':  G alone, its stitched plan frames are the motion and the history.
 * plan() runs one G call (and for 'phys' its 2 hop control steps) and returns the new frames:
 *   {qpos: Float64Array(nq) per frame, hand: Float32Array(30 * 4) MuJoCo-frame finger locals per frame, fell}
 * at 60 Hz ('phys') or 30 fps ('kin'). seedFrames() returns the ground-truth history in the same format.
 */
export class Gesture {
  constructor({ meta, mj = null, m = null, sample, policy = null, mode, which = 'ours', metrics = false }) {
    Object.assign(this, { meta, mj, m, sample, policy, mode, metrics });
    this.br = new Bridge(meta);
    this.task = new Task(meta);
    this.K = meta.K; this.T = meta.K + meta.F; this.R = meta.n_rows; this.nb = meta.nb; this.nh = meta.n_hand;
    this.hop = meta.hop; this.blend = meta.blend; this.nSeq = meta.n_seq;
    this.rootMean = meta.root_mean[which]; this.rootStd = meta.root_std[which];
    this.past = new Float32Array(this.R * 6 * this.K);
    this.audioWin = new Float32Array((this.T + meta.look) * meta.audio_dim);
    this.noise = new Float32Array(4 * this.R * 6 * this.T);
    this.qAdr = Int32Array.from(meta.q_adr); this.qdAdr = Int32Array.from(meta.qd_adr);
    this.bodyIds = Int32Array.from(meta.body_ids);
    if (mode === 'phys') {
      this.d = new mj.MjData(m);
      this.dk = metrics ? new mj.MjData(m) : null; // forward kinematics for RT / plan gap
    }
  }

  /** a new segment: ex = decodeExample(...), bank = {data, L} from makeBank(seed) */
  reset(ex, bank) {
    const { K, nb, nh, meta } = this;
    this.ex = ex; this.bank = bank; this.c = 0; this.prev = null; this.alive = true; this.fellAt = -1;
    this.histR = []; this.histRoot = []; this.histHand = [];
    for (let k = 0; k < K; k++) {
      this.histR.push(Array.from({ length: nb }, (_, j) => quatToMat(ex.hist_rot, 4 * (k * nb + j))));
      this.histRoot.push(Float64Array.from(ex.hist_root.subarray(3 * k, 3 * k + 3)));
      this.histHand.push(Float64Array.from(ex.hist_hand.subarray(4 * nh * k, 4 * nh * (k + 1))));
    }
    this.log = { rt: [], gap: [], ok: [], gMs: 0, piMs: 0, simMs: 0, plans: 0, steps: 0 };
    if (this.mode !== 'phys') return;
    const { mj, m, d } = this;
    mj.mj_resetData(m, d);
    d.qpos.set(ex.qpos0);
    d.qvel.set(ex.qvel0);
    this.state = this.readState();
    this.obsHist = new Float32Array(meta.history * meta.obs_dim);
    const a0 = this.task.rest(this.state.q);
    const o0 = this.task.obs(this.state, a0);
    for (let h = 0; h < meta.history; h++) this.obsHist.set(o0, h * meta.obs_dim);
  }

  /** the ground-truth history as frames: 60 Hz (phys: lifted onto the start state's height) or 30 fps (kin) */
  seedFrames() {
    const ex = this.ex, nq = this.meta.nq, nh4 = 4 * this.nh, out = [];
    const lift = this.mode === 'phys' ? ex.qpos0[2] - ex.seed_qpos60[(ex.seed_qpos60.length / nq - 1) * nq + 2] : 0;
    const n60 = ex.seed_qpos60.length / nq, H = (k) => this.histHand[k];
    for (let i = 0; i < n60; i += this.mode === 'phys' ? 1 : 2) {
      const qpos = Float64Array.from(ex.seed_qpos60.subarray(i * nq, (i + 1) * nq));
      qpos[2] += lift;
      const h = i % 2 ? nlerpHands(H((i - 1) / 2), H((i + 1) / 2), 0.5, new Float64Array(nh4)) : H(i / 2);
      out.push({ qpos, hand: handToMj(h, new Float32Array(nh4)), fell: false });
    }
    return out;
  }

  readState() {
    const d = this.d, qpos = d.qpos, qvel = d.qvel, nj = this.qAdr.length;
    const rot = quatToMat(qpos, 3);
    const q = new Float64Array(nj), qd = new Float64Array(nj);
    for (let i = 0; i < nj; i++) { q[i] = qpos[this.qAdr[i]]; qd[i] = qvel[this.qdAdr[i]]; }
    return { pos: Float64Array.of(qpos[0], qpos[1], qpos[2]), rot, q, qd, v: Float64Array.of(qvel[0], qvel[1], qvel[2]), w: mv(rot, [qvel[3], qvel[4], qvel[5]]) };
  }

  /** G's condition: the history in G's layout (rows 6D, root xz relative to the pivot, normalised) + the window's speech */
  buildCond(c) {
    const { K, nb, nh, R, past, meta } = this;
    past.fill(0);
    const piv = this.histRoot[K - 1];
    for (let k = 0; k < K; k++) {
      for (let j = 0; j < nb; j++) { const M = this.histR[k][j]; for (let f = 0; f < 6; f++) past[(j * 6 + f) * K + k] = M[f]; }
      const Hm = M3();
      for (let j = 0; j < nh; j++) { quatToMat(this.histHand[k], 4 * j, Hm); for (let f = 0; f < 6; f++) past[((nb + j) * 6 + f) * K + k] = Hm[f]; }
      const r = this.histRoot[k], rr = R - 2;
      past[(rr * 6 + 0) * K + k] = (r[0] - piv[0] - this.rootMean[0]) / this.rootStd[0];
      past[(rr * 6 + 1) * K + k] = (r[1] - this.rootMean[1]) / this.rootStd[1];
      past[(rr * 6 + 2) * K + k] = (r[2] - piv[2] - this.rootMean[2]) / this.rootStd[2];
    }
    const A = meta.audio_dim, n = this.T + meta.look;
    this.audioWin.set(this.ex.audio.subarray(this.hop * c * A, (this.hop * c + n) * A));
    const { data, L } = this.bank, T = this.T;
    for (let i = 0; i < 4; i++) for (let r = 0; r < R; r++) for (let f = 0; f < 6; f++) {
      const src = ((i * R + r) * 6 + f) * L + c * this.hop, dst = ((i * R + r) * 6 + f) * T;
      this.noise.set(data.subarray(src, src + T), dst);
    }
  }

  /** G's window -> the plan frames K-1 .. K-1+n_seq: body mats (G frame), fingers (wxyz, G frame), root (+ pivot xz) */
  decode(x) {
    const { K, T, nb, nh, R, nSeq } = this;
    const piv = this.histRoot[K - 1], out = { R: [], H: [], root: [] }, Hm = M3();
    for (let k = 0; k < nSeq; k++) {
      const t = K - 1 + k;
      out.R.push(Array.from({ length: nb }, (_, j) => r6ToMat(x, (j * 6) * T + t, T)));
      const H = new Float64Array(4 * nh);
      for (let j = 0; j < nh; j++) matToQuat(r6ToMat(x, ((nb + j) * 6) * T + t, T, Hm), H, 4 * j);
      out.H.push(H);
      const rr = R - 2, root = new Float64Array(3);
      for (let f = 0; f < 3; f++) root[f] = x[(rr * 6 + f) * T + t] * this.rootStd[f] + this.rootMean[f];
      root[0] += piv[0]; root[2] += piv[2];
      out.root.push(root);
    }
    return out;
  }

  /** --stitch continue: frame 0 = the previous plan's frame hop, frames 1..blend cross-faded into the new plan */
  stitch(p) {
    const prev = this.prev, hop = this.hop;
    if (prev) {
      p.R[0] = prev.R[hop].map((M) => Float64Array.from(M)); p.root[0] = Float64Array.from(prev.root[hop]); p.H[0] = Float64Array.from(prev.H[hop]);
      for (let k = 1; k <= this.blend; k++) {
        const a = k / (this.blend + 1);
        p.R[k] = p.R[k].map((Rn, j) => { const Ro = prev.R[hop + k][j], v = logR(mtm(Ro, Rn)); return mm(Ro, expAA([a * v[0], a * v[1], a * v[2]])); });
        p.root[k] = Float64Array.from(p.root[k], (x, d) => (1 - a) * prev.root[hop + k][d] + a * x);
        p.H[k] = nlerpHands(prev.H[hop + k], p.H[k], a, new Float64Array(p.H[k].length));
      }
    }
    this.prev = p;
    return p;
  }

  pushHist(R, root, H) {
    this.histR.shift(); this.histRoot.shift(); this.histHand.shift();
    this.histR.push(R); this.histRoot.push(root); this.histHand.push(H);
  }

  async plan() {
    const c = this.c, { meta, hop } = this, nh4 = 4 * this.nh;
    this.buildCond(c);
    let t0 = performance.now();
    const x = await this.sample(this.past, this.audioWin, this.noise, c);
    this.log.gMs += performance.now() - t0;
    const p = this.stitch(this.decode(x));
    this.c++;
    this.log.plans++;
    const frames = [];
    if (this.mode === 'kin') {
      for (let k = 1; k <= hop; k++) {
        this.pushHist(p.R[k], p.root[k], p.H[k]);
        const st = this.br.gToState(p.R[k], p.root[k]);
        const qpos = new Float64Array(meta.nq);
        qpos.set(st.pos, 0); matToQuat(st.rot, qpos, 3); qpos.set(st.q, 7);
        frames.push({ qpos, hand: handToMj(p.H[k], new Float32Array(nh4)), fell: false });
      }
      return frames;
    }
    const ref = this.br.planReference(p.R, p.root, meta.stride * hop + meta.n_fut);
    const { mj, m, d, task } = this, nj = task.nj, od = meta.obs_dim;
    const ctrl = d.ctrl, sp = new Float64Array(nj);
    for (let j = 0; j < meta.stride * hop; j++) {
      const s = this.state, goal = task.goal(s, ref, j);
      t0 = performance.now();
      const a = await this.policy(this.obsHist, goal, c, j);
      this.log.piMs += performance.now() - t0;
      if (this.onStep) this.onStep({ c, j, obs: this.obsHist, goal, a });
      task.setpoint(a, ref.q[j + 1], sp);
      for (let i = 0; i < nj; i++) ctrl[i] = task.scale[i] * sp[i];
      t0 = performance.now();
      for (let k = 0; k < meta.decimation; k++) mj.mj_step(m, d);
      this.log.simMs += performance.now() - t0;
      const s1 = this.readState();
      this.state = s1;
      this.obsHist.copyWithin(0, od);
      task.obs(s1, a, this.obsHist, (meta.history - 1) * od);
      const ok = s1.pos[2] > meta.fall_z && s1.rot[8] > meta.tilt_cos;
      if (!ok && this.alive) { this.alive = false; this.fellAt = this.log.steps; }
      if (this.metrics) this.measure(s1, ref, j + 1);
      this.log.steps++;
      const qpos = Float64Array.from(d.qpos);
      let hand;
      if (j % 2 === 1) {
        const k30 = (j >> 1) + 1;
        const g = this.br.stateToG(s1.pos, s1.rot, s1.q);
        this.pushHist(g.R, g.root, p.H[k30]);
        hand = p.H[k30];
      } else hand = nlerpHands(p.H[j >> 1], p.H[(j >> 1) + 1], 0.5, new Float64Array(nh4));
      frames.push({ qpos, hand: handToMj(hand, new Float32Array(nh4)), fell: !this.alive });
    }
    return frames;
  }

  /** the evaluation's RT (root-relative, bodies other than the root, cm) and plan gap (world, m) at reference step k */
  measure(s1, ref, k) {
    const { mj, m, dk, bodyIds } = this, nb = bodyIds.length;
    const P = (qpos) => { dk.qpos.set(qpos); mj.mj_kinematics(m, dk); const x = dk.xpos; return Array.from(bodyIds, (b) => [x[3 * b], x[3 * b + 1], x[3 * b + 2]]); };
    const Ps = P(this.d.qpos);
    const rq = new Float64Array(this.meta.nq);
    rq.set(ref.pos[k], 0); matToQuat(ref.rot[k], rq, 3); rq.set(ref.q[k], 7);
    const Pr = P(rq);
    let rt = 0, gap = 0;
    const a = new Float64Array(3), b = new Float64Array(3);
    for (let i = 0; i < nb; i++) {
      gap += Math.hypot(Ps[i][0] - Pr[i][0], Ps[i][1] - Pr[i][1], Ps[i][2] - Pr[i][2]);
      if (i === 0) continue;
      mtv(s1.rot, [Ps[i][0] - s1.pos[0], Ps[i][1] - s1.pos[1], Ps[i][2] - s1.pos[2]], a);
      mtv(ref.rot[k], [Pr[i][0] - ref.pos[k][0], Pr[i][1] - ref.pos[k][1], Pr[i][2] - ref.pos[k][2]], b);
      rt += Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    }
    this.log.rt.push(rt / (nb - 1));
    this.log.gap.push(gap / nb);
    this.log.ok.push(this.alive);
  }
}

/** the demo's noise bank for n_plan plans: 4 x (54, 6, L) standard normals, L = n_plan * hop + K + F */
export function makeBank(meta, seed, nPlan = meta.n_plan) {
  const L = nPlan * meta.hop + meta.K + meta.F;
  return { data: normals(seed, 4 * meta.n_rows * 6 * L), L };
}

/**
 * A user's clip as an example: the recorded history and start state of `seed` (a decoded example; a calm neutral take,
 * meta.upload.seed_example) with the clip's rows (features.extract, row 0 = the clip's start = the first history frame).
 * nPlan = the plans that fit the clip; the last plans' windows read past its end, edge-padded as at a take's end in the evaluation.
 */
export function userExample(seed, rows, nFrames, meta) {
  const A = meta.audio_dim, nPlan = Math.floor((nFrames - meta.K) / meta.hop);
  if (nPlan < 1) throw new Error('clip too short');
  const need = meta.hop * (nPlan - 1) + meta.K + meta.F + meta.look, audio = new Float32Array(need * A);
  for (let i = 0; i < need; i++) { const r = Math.min(i, nFrames - 1); audio.set(rows.subarray(r * A, (r + 1) * A), i * A); }
  return { ...seed, audio, nPlan };
}
