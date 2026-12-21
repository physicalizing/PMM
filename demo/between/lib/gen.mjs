// The generator G around its ONNX denoiser: the in-betweening window, the flow space, the 25-step Euler sampler and the
// decode back to a 60 Hz qpos plan, in double precision.
//
// Frames: the ragdoll's qpos is MuJoCo's (x forward, y left, z up); G works in the BVH frame (Y up, +Z forward, +X left)
// on local rotations (row 0 = the root's world rotation): R_bvh = C^T R_mj C, p_bvh = C^T p_mj.
// Window: S = 101 slots, 0..9 the history (9 = the pivot), 10..99 the 90 in-between frames, 100 the target; canonical
// frame = yaw so that the pivot's hip line faces +Z, xz relative to the pivot. Features per slot: 23 rows
// of 6D (first two rows of each local rotation) + the root row ((root - root_mean) / root_std, 3 zeros): D = 144.
// The denoiser runs BATCH rows at once (a static batch): row 0 reads the executed history, row 1
// the clip's.
//
// Placement of a target relative to the start keyframe: in MuJoCo's frame,
// the facing yaw of a root rotation is atan2(-a_x, a_y) with a = R (C off_lr) the hip line.

import {
  I3, axisAngleToMat, axisRot, eulerFromMat, matToAxisAngle, matToQuat, mul, mulT, quatToMat, repr6dToMat, rotZ, slerpMat, wrap, yawRot,
} from './rot.mjs';

const J = 23, NJ = 66, NQ = 73;

/** seeded normal noise (xorshift128+ / Box-Muller) */
export function gaussian(seed, n) {
  let s0 = (seed ^ 0x9e3779b9) >>> 0 || 1, s1 = (seed * 2654435761) >>> 0 || 2, s2 = 0x6a09e667, s3 = 0xbb67ae85;
  const u32 = () => { const t = s0 ^ (s0 << 11); s0 = s1; s1 = s2; s2 = s3; s3 = (s3 ^ (s3 >>> 19) ^ t ^ (t >>> 8)) >>> 0; return s3; };
  for (let i = 0; i < 16; i++) u32();
  const out = new Float32Array(n);
  for (let i = 0; i < n; i += 2) {
    const u = (u32() + 1) / 4294967297, v = u32() / 4294967296;
    const r = Math.sqrt(-2 * Math.log(u));
    out[i] = r * Math.cos(2 * Math.PI * v);
    if (i + 1 < n) out[i + 1] = r * Math.sin(2 * Math.PI * v);
  }
  return out;
}

export class Gen {
  /** meta: meta.json; ttok: Float32Array(steps * d) (ttok.bin; the page, which only places targets, passes none) */
  constructor(meta, ttok = null) {
    const w = meta.window, g = meta.g;
    Object.assign(this, { K: w.K, GAP: w.G_MAX, S: w.S, D: w.D, rows: w.rows, B: w.batch, iPiv: w.i_piv, iTgt: w.i_tgt });
    this.steps = g.steps;
    this.sig = g.sigmas;
    this.ttok = ttok;
    this.dModel = ttok ? ttok.length / g.steps : 0;
    this.C = Float64Array.from(g.C.flat());
    this.refs = g.refs.map((r) => Float64Array.from(r.flat()));
    this.orders = g.orders;
    this.rootMean = g.root_mean;
    this.rootStd = g.root_std;
    this.fmean = Float64Array.from(g.fmean.flat());
    this.fstd = Float64Array.from(g.fstd.flat());
    this.rstd = Float64Array.from(g.rstd.flat());
    const off = g.offsets, [li, ri] = g.legs;
    this.offLR = [off[li][0] - off[ri][0], off[li][1] - off[ri][1], off[li][2] - off[ri][2]]; // BVH frame
    const C = this.C, o = this.offLR;
    this.offLRmj = [C[0] * o[0] + C[1] * o[1] + C[2] * o[2], C[3] * o[0] + C[4] * o[1] + C[5] * o[2], C[6] * o[0] + C[7] * o[1] + C[8] * o[2]];
    this.hinge = g.hinge && { joints: g.hinge.joints, m: g.hinge.m, n: g.hinge.n };
    // channel mask: every 6D channel and the root's xyz (the root row's 3 pads carry nothing)
    this.chan = new Float32Array(this.D).fill(1);
    for (let c = 3; c < 6; c++) this.chan[J * 6 + c] = 0;
    this.known = (k) => k < this.K || k === this.S - 1;
    this._t = [new Float64Array(9), new Float64Array(9), new Float64Array(9)];
  }

  // ---------------------------------------------------------------- bridge
  /** MuJoCo qpos (73 numbers at o) -> {R: Float64Array(23*9) local rotations, root: Float64Array(3)} in the G frame */
  stateToG(qpos, o = 0) {
    const R = new Float64Array(J * 9), [A, B] = this._t, C = this.C;
    const loc = new Float64Array(J * 9);
    quatToMat(qpos, loc, o + 3, 0);
    for (let b = 0; b < J - 1; b++) {
      A.set(this.refs[b]);
      for (let a = 0; a < 3; a++) {
        axisRot('XYZ'.indexOf(this.orders[b][a]), qpos[o + 7 + 3 * b + a], B);
        mul(A, B, this._t[2]);
        A.set(this._t[2]);
      }
      loc.set(A, 9 * (b + 1));
    }
    for (let j = 0; j < J; j++) { // C^T R C
      mulT(C, loc, A, 0, 9 * j);
      mul(A, C, R, 0, 0, 9 * j);
    }
    const p = qpos;
    const root = new Float64Array([C[0] * p[o] + C[3] * p[o + 1] + C[6] * p[o + 2], C[1] * p[o] + C[4] * p[o + 1] + C[7] * p[o + 2], C[2] * p[o] + C[5] * p[o + 1] + C[8] * p[o + 2]]);
    return { R, root };
  }

  /** G frame (R 23*9, root 3) -> MuJoCo qpos (73 numbers into out at o): bridge.g_to_state, quaternion by mat_to_quat */
  gToState(R, root, out = new Float64Array(NQ), o = 0, ro = 0, po = 0) {
    const [A, B] = this._t, C = this.C;
    const e = new Float64Array(3);
    for (let j = 0; j < J; j++) {
      mul(C, R, A, 0, ro + 9 * j); // C R C^T
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) B[3 * r + c] = A[3 * r] * C[3 * c] + A[3 * r + 1] * C[3 * c + 1] + A[3 * r + 2] * C[3 * c + 2];
      if (j === 0) {
        matToQuat(B, out, 0, o + 3);
        this._rootMj = this._rootMj || new Float64Array(9);
        this._rootMj.set(B);
      } else {
        mulT(this.refs[j - 1], B, A);
        eulerFromMat(A, this.orders[j - 1], e);
        out[o + 7 + 3 * (j - 1)] = e[0]; out[o + 8 + 3 * (j - 1)] = e[1]; out[o + 9 + 3 * (j - 1)] = e[2];
      }
    }
    for (let r = 0; r < 3; r++) out[o + r] = C[3 * r] * root[po] + C[3 * r + 1] * root[po + 1] + C[3 * r + 2] * root[po + 2];
    return out;
  }

  /** hinge projection of G-frame local rotations (in place) */
  projectHinges(R) {
    if (!this.hinge) return R;
    const { joints, m, n } = this.hinge, A = this._t[0], E = this._t[1];
    for (let h = 0; h < joints.length; h++) {
      const o = 9 * joints[h], M = m[h], N = n[h];
      const a0 = R[o] * M[0] + R[o + 1] * M[1] + R[o + 2] * M[2];
      const a1 = R[o + 3] * M[0] + R[o + 4] * M[1] + R[o + 5] * M[2];
      const a2 = R[o + 6] * M[0] + R[o + 7] * M[1] + R[o + 8] * M[2];
      const v = [a1 * N[2] - a2 * N[1], a2 * N[0] - a0 * N[2], a0 * N[1] - a1 * N[0]];
      const s = Math.hypot(v[0], v[1], v[2]), c = a0 * N[0] + a1 * N[1] + a2 * N[2];
      const k = s > 1e-9 ? Math.atan2(s, c) / Math.max(s, 1e-9) : 1;
      axisAngleToMat([v[0] * k, v[1] * k, v[2] * k], E);
      mul(E, R, A, 0, o);
      R.set(A, o);
    }
    return R;
  }

  /** heading: yaw about +Y of the hip line's forward (0 = facing +Z), G frame root rotation */
  headingG(R, o = 0) {
    const L = this.offLR;
    const ax = R[o] * L[0] + R[o + 1] * L[1] + R[o + 2] * L[2], az = R[o + 6] * L[0] + R[o + 7] * L[1] + R[o + 8] * L[2];
    return Math.atan2(-az, ax);
  }

  /** the facing yaw of a MuJoCo qpos (its root quaternion at o + 3), about +z */
  yawOf(qpos, o = 0) {
    const R = quatToMat(qpos, new Float64Array(9), o + 3), L = this.offLRmj;
    const ax = R[0] * L[0] + R[1] * L[1] + R[2] * L[2], ay = R[3] * L[0] + R[4] * L[1] + R[5] * L[2];
    return Math.atan2(-ax, ay);
  }

  // ---------------------------------------------------------------- placement
  /** (forward, left, dyaw) of qpos q1 relative to qpos q0 (each 73 numbers) in q0's heading frame */
  relative(q0, q1) {
    const h0 = this.yawOf(q0), h1 = this.yawOf(q1), dx = q1[0] - q0[0], dy = q1[1] - q0[1];
    return [Math.cos(h0) * dx + Math.sin(h0) * dy, -Math.sin(h0) * dx + Math.cos(h0) * dy, wrap(h1 - h0)];
  }

  /** frames (n * 73, the target first) moved rigidly so that the target sits at `placement` from the pivot qpos */
  place(pivot, frames, placement) {
    const [fwd, left, dyaw] = placement, n = frames.length / NQ;
    const hp = this.yawOf(pivot), ht = this.yawOf(frames);
    const Rd = rotZ(hp + dyaw - ht), dst = [pivot[0] + Math.cos(hp) * fwd - Math.sin(hp) * left, pivot[1] + Math.sin(hp) * fwd + Math.cos(hp) * left];
    const out = Float64Array.from(frames), R = new Float64Array(9), R2 = new Float64Array(9);
    const tx = frames[0], ty = frames[1];
    for (let t = 0; t < n; t++) {
      const o = t * NQ, x = frames[o] - tx, y = frames[o + 1] - ty;
      out[o] = Rd[0] * x + Rd[1] * y + dst[0];
      out[o + 1] = Rd[3] * x + Rd[4] * y + dst[1];
      quatToMat(frames, R, o + 3);
      mul(Rd, R, R2);
      matToQuat(R2, out, 0, o + 3);
    }
    return out;
  }

  // ---------------------------------------------------------------- window
  /**
   * rows: [{hist: [K x {R, root}], target: {R, root}}] (G frame, world) -> the batch: cond (B*S*D, Float32), the base and
   * known features (Float64), theta / piv per row.
   */
  window(rows) {
    const { K, S, D, B } = this;
    if (rows.length !== B) throw new Error(`G runs ${B} rows at once, got ${rows.length}`);
    const cond = new Float32Array(B * S * D), base = new Float64Array(B * S * D), gt = new Float64Array(B * S * D);
    const theta = new Float64Array(B), piv = new Float64Array(2 * B);
    const Rs = new Float64Array(S * J * 9), roots = new Float64Array(S * 3);
    const Y = new Float64Array(9), A = new Float64Array(9), Rb = new Float64Array(J * 9), pb = new Float64Array(3);
    for (let b = 0; b < B; b++) {
      const { hist, target } = rows[b];
      for (let k = 0; k < S; k++) {
        const src = k < K ? hist[k] : target;
        Rs.set(src.R, k * J * 9);
        roots.set(src.root, 3 * k);
      }
      // canonical frame: yaw by -heading(pivot), xz relative to the pivot
      const th = this.headingG(Rs, (K - 1) * J * 9);
      const px = roots[3 * (K - 1)], pz = roots[3 * (K - 1) + 2];
      theta[b] = th; piv[2 * b] = px; piv[2 * b + 1] = pz;
      yawRot(-th, Y);
      for (let k = 0; k < S; k++) {
        mul(Y, Rs, A, 0, k * J * 9);
        Rs.set(A, k * J * 9);
        const x = roots[3 * k] - px, y = roots[3 * k + 1], z = roots[3 * k + 2] - pz;
        roots[3 * k] = Y[0] * x + Y[1] * y + Y[2] * z;
        roots[3 * k + 1] = Y[3] * x + Y[4] * y + Y[5] * z;
        roots[3 * k + 2] = Y[6] * x + Y[7] * y + Y[8] * z;
      }
      // features of the window itself (gt) and of the interpolation baseline (history = itself)
      const p0 = (K - 1), p1 = S - 1;
      for (let k = 0; k < S; k++) {
        const o = (b * S + k) * D;
        this.features(Rs, k * J * 9, roots, 3 * k, gt, o);
        if (k < K) base.set(gt.subarray(o, o + D), o);
        else {
          const s = Math.min(Math.max((k - (K - 1)) / (this.GAP + 1), 0), 1);
          for (let j = 0; j < J; j++) slerpMat(Rs, Rs, s, Rb, (p0 * J + j) * 9, (p1 * J + j) * 9, 9 * j);
          for (let c = 0; c < 3; c++) pb[c] = roots[3 * p0 + c] + s * (roots[3 * p1 + c] - roots[3 * p0 + c]);
          this.features(Rb, 0, pb, 0, base, o);
        }
        for (let i = 0; i < D; i++) cond[o + i] = (base[o + i] - this.fmean[i]) / this.fstd[i];
      }
    }
    return { cond, base, gt, theta, piv };
  }

  /** local rotations (23*9 at ro) + canonical root (3 at po) -> D features at fo (rows of 6D, then the root row) */
  features(R, ro, root, po, out, fo) {
    for (let j = 0; j < J; j++) for (let c = 0; c < 6; c++) out[fo + 6 * j + c] = R[ro + 9 * j + c];
    for (let c = 0; c < 3; c++) out[fo + 6 * J + c] = (root[po + c] - this.rootMean[c]) / this.rootStd[c];
    for (let c = 3; c < 6; c++) out[fo + 6 * J + c] = 0;
  }

  // ---------------------------------------------------------------- sampler
  /**
   * flow_g.flow_sample: x_1 = noise (unknown slots, masked channels), 25 uniform Euler steps sigma 1 -> 0, the known
   * slots pinned to 0. step(x, cond, i) -> Promise<Float32Array r0_hat> runs the ONNX denoiser (ttok row i);
   * onStep(i) after each. noise: Float32Array(S*D), the same for every row (the demo compares the rows), or (B*S*D).
   */
  async sample(win, noise, step, onStep = () => {}) {
    const { S, D, B } = this, n = S * D;
    const x = new Float32Array(B * n);
    for (let b = 0; b < B; b++) for (let k = 0; k < S; k++) {
      if (this.known(k)) continue;
      for (let i = 0; i < D; i++) x[b * n + k * D + i] = noise[(noise.length === n ? 0 : b * n) + k * D + i] * this.chan[i];
    }
    for (let i = 0; i < this.steps; i++) {
      const s = this.sig[i], s1 = this.sig[i + 1], a = s1 / s, c = 1 - s1 / s;
      const pred = await step(x, win.cond, i);
      for (let b = 0; b < B; b++) for (let k = 0; k < S; k++) {
        const o = b * n + k * D;
        if (this.known(k)) { x.fill(0, o, o + D); continue; }
        for (let j = 0; j < D; j++) x[o + j] = a * x[o + j] + c * pred[o + j] * this.chan[j];
      }
      onStep(i);
    }
    return x;
  }

  /** the time token of Euler step i (ttok.bin row), as the ONNX input (1,1,d) */
  ttokRow(i) { return this.ttok.subarray(i * this.dModel, (i + 1) * this.dModel); }

  // ---------------------------------------------------------------- decode
  /**
   * residual x (B*S*D) -> per row the plan as G-frame world frames of slots K-1..S-1 (the pivot .. the target):
   * compose (base + x * rstd in the unknown slots, the window's own features elsewhere), decode, uncanon.
   * Returns [{R: Float64Array(n*23*9), root: Float64Array(n*3)}] with n = S - K + 1 = 92.
   */
  decode(win, x) {
    const { K, S, D, B } = this, n = S - K + 1;
    const out = [];
    const f = new Float64Array(D), Y = new Float64Array(9), A = new Float64Array(9);
    for (let b = 0; b < B; b++) {
      const R = new Float64Array(n * J * 9), root = new Float64Array(n * 3);
      yawRot(win.theta[b], Y);
      for (let k = K - 1; k < S; k++) {
        const o = (b * S + k) * D, t = k - (K - 1);
        if (this.known(k)) f.set(win.gt.subarray(o, o + D));
        else for (let i = 0; i < D; i++) f[i] = win.base[o + i] + x[o + i] * this.chan[i] * this.rstd[i];
        for (let j = 0; j < J; j++) repr6dToMat(f, R, 6 * j, (t * J + j) * 9);
        const r = [0, 1, 2].map((c) => f[6 * J + c] * this.rootStd[c] + this.rootMean[c]);
        mul(Y, R, A, 0, t * J * 9);
        R.set(A, t * J * 9);
        root[3 * t] = Y[0] * r[0] + Y[1] * r[1] + Y[2] * r[2] + win.piv[2 * b];
        root[3 * t + 1] = Y[3] * r[0] + Y[4] * r[1] + Y[5] * r[2];
        root[3 * t + 2] = Y[6] * r[0] + Y[7] * r[1] + Y[8] * r[2] + win.piv[2 * b + 1];
      }
      out.push({ R, root });
    }
    return out;
  }

  /**
   * bridge.plan_reference without velocities: 30 fps plan frames (pivot .. target, G frame) -> qpos at 60 Hz, steps
   * 0 .. 2 (n - 1) (183 numbers of 73): root position and hinges lerped, root rotation slerped, quaternion mat_to_quat.
   */
  planQpos(plan) {
    const n = plan.root.length / 3, steps = 2 * (n - 1) + 1;
    const fr = new Float64Array(n * NQ), rot = new Float64Array(n * 9);
    for (let t = 0; t < n; t++) {
      this.gToState(plan.R, plan.root, fr, t * NQ, t * J * 9, 3 * t);
      rot.set(this._rootMj, 9 * t);
    }
    const out = new Float64Array(steps * NQ), Rr = new Float64Array(9);
    for (let k = 0; k < steps; k++) {
      const a = k / 2, i0 = Math.min(Math.floor(a), n - 2), w = a - i0, o = k * NQ, o0 = i0 * NQ, o1 = (i0 + 1) * NQ;
      for (let c = 0; c < 3; c++) out[o + c] = fr[o0 + c] + w * (fr[o1 + c] - fr[o0 + c]);
      for (let c = 7; c < NQ; c++) out[o + c] = fr[o0 + c] + w * (fr[o1 + c] - fr[o0 + c]);
      slerpMat(rot, rot, w, Rr, 9 * i0, 9 * (i0 + 1));
      matToQuat(Rr, out, 0, o + 3);
    }
    return out;
  }
}
