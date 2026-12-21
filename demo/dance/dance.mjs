// Music to dance, the math of the worker (no DOM, no fetch):
//   - the LDA sampler: TISA position biases (relf), the noise stream, the 150-step DDPM chain over one ONNX call per step
//   - plan -> 60 Hz reference: decode, the BVH -> MuJoCo bridge, finite-difference velocities
//   - Tracker: pi + MuJoCo closed loop (goal, observation, setpoint, 4 physics steps per control step), one character
// Matrices are row-major Float64Array(9) / slices of bigger arrays; quaternions wxyz.

export const NB = 24;
export const NJ = 69;
export const D = 76;

// ------------------------------------------------------------------ rotations
export function axisAngleToMat(x, y, z, out, o = 0) {
  const t2 = x * x + y * y + z * z, th = Math.sqrt(t2 + 1e-12), small = t2 < 1e-8;
  const a = small ? 1 - t2 / 6 : Math.sin(th) / th;
  const b = small ? 0.5 - t2 / 24 : (1 - Math.cos(th)) / (t2 + 1e-12);
  // I + a K + b K^2, K = [[0,-z,y],[z,0,-x],[-y,x,0]]
  out[o] = 1 + b * (-z * z - y * y); out[o + 1] = -a * z + b * x * y; out[o + 2] = a * y + b * x * z;
  out[o + 3] = a * z + b * x * y; out[o + 4] = 1 + b * (-z * z - x * x); out[o + 5] = -a * x + b * y * z;
  out[o + 6] = -a * y + b * x * z; out[o + 7] = a * x + b * y * z; out[o + 8] = 1 + b * (-y * y - x * x);
  return out;
}

export function matToAxisAngle(R, o, out, k = 0) {
  const tr = R[o] + R[o + 4] + R[o + 8];
  const c = Math.min(1 - 1e-6, Math.max(-1 + 1e-6, (tr - 1) / 2)), th = Math.acos(c);
  const s = th < 1e-3 ? 0.5 + (th * th) / 12 : th / (2 * Math.max(Math.sin(th), 1e-6));
  out[k] = (R[o + 7] - R[o + 5]) * s; out[k + 1] = (R[o + 2] - R[o + 6]) * s; out[k + 2] = (R[o + 3] - R[o + 1]) * s;
  return out;
}

export function quatToMat(w, x, y, z, R, o = 0) {
  R[o] = 1 - 2 * (y * y + z * z); R[o + 1] = 2 * (x * y - w * z); R[o + 2] = 2 * (x * z + w * y);
  R[o + 3] = 2 * (x * y + w * z); R[o + 4] = 1 - 2 * (x * x + z * z); R[o + 5] = 2 * (y * z - w * x);
  R[o + 6] = 2 * (x * z - w * y); R[o + 7] = 2 * (y * z + w * x); R[o + 8] = 1 - 2 * (x * x + y * y);
  return R;
}

/** rotations.mat_to_quat: per-component square roots with copysign, normalised (w >= 0) */
export function matToQuat(R, o, out, k = 0) {
  const m00 = R[o], m01 = R[o + 1], m02 = R[o + 2], m10 = R[o + 3], m11 = R[o + 4], m12 = R[o + 5], m20 = R[o + 6], m21 = R[o + 7], m22 = R[o + 8];
  const qw = Math.sqrt(Math.max(1 + m00 + m11 + m22, 1e-12)) / 2;
  let qx = Math.sqrt(Math.max(1 + m00 - m11 - m22, 1e-12)) / 2, qy = Math.sqrt(Math.max(1 - m00 + m11 - m22, 1e-12)) / 2;
  let qz = Math.sqrt(Math.max(1 - m00 - m11 + m22, 1e-12)) / 2;
  qx = sign(m21 - m12) * qx; qy = sign(m02 - m20) * qy; qz = sign(m10 - m01) * qz;
  const n = Math.max(Math.hypot(qw, qx, qy, qz), 1e-9);
  out[k] = qw / n; out[k + 1] = qx / n; out[k + 2] = qy / n; out[k + 3] = qz / n;
  return out;
}
const sign = (v) => (v < 0 || Object.is(v, -0) ? -1 : 1); // torch.copysign

/** C = A B (3x3 row-major, offsets); A^T B with ta */
function mm(A, a, B, b, C, c, ta = false) {
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += (ta ? A[a + 3 * k + i] : A[a + 3 * i + k]) * B[b + 3 * k + j];
      C[c + 3 * i + j] = s;
    }
  return C;
}
/** C = A B^T */
function mmt(A, a, B, b, C, c) {
  for (let i = 0; i < 3; i++)
    for (let j = 0; j < 3; j++) C[c + 3 * i + j] = A[a + 3 * i] * B[b + 3 * j] + A[a + 3 * i + 1] * B[b + 3 * j + 1] + A[a + 3 * i + 2] * B[b + 3 * j + 2];
  return C;
}

// ------------------------------------------------------------------ the LDA sampler
/** relf (40, 8, 2T) from tisa.bin rows (40 x 520: offsets, amplitudes, sharpness [k * 8 + h], bias (8), slopes (8)):
 * relf[l,h,k] = f_lh(T - 1 - k), f(d) = log(sum_k |a| sigmoid(sign(a) (d - o) / s) + 1e-8 + |b|) - |d| slope; last = 0 */
export function tisaRelf(tisa, T, nAtt = 40, H = 8, K = 21) {
  const out = new Float32Array(nAtt * H * 2 * T), row = 3 * K * H + 2 * H;
  for (let l = 0; l < nAtt; l++) {
    const p = l * row;
    for (let h = 0; h < H; h++) {
      const b = Math.abs(tisa[p + 3 * K * H + h]), slope = tisa[p + 3 * K * H + H + h], base = (l * H + h) * 2 * T;
      for (let k = 0; k < 2 * T - 1; k++) {
        const d = T - 1 - k;
        let s = 0;
        for (let j = 0; j < K; j++) {
          const o = tisa[p + j * H + h], a = tisa[p + K * H + j * H + h], sh = tisa[p + 2 * K * H + j * H + h];
          const sg = a > 0 ? 1 : a < 0 ? -1 : 0;
          s += Math.abs(a) / (1 + Math.exp(-(sg * (d - o)) / sh));
        }
        out[base + k] = Math.log(s + 1e-8 + b) - Math.abs(d) * slope;
      }
    }
  }
  return out;
}

/** randn: mulberry32 uniforms from (seed * 2654435761) mod 2^32, pairs -> Box-Muller (cos branch) */
export class Randn {
  constructor(seed) { this.a = Math.imul(seed >>> 0, 2654435761) >>> 0; }
  u() {
    this.a = (this.a + 0x6d2b79f5) | 0;
    let t = Math.imul(this.a ^ (this.a >>> 15), 1 | this.a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  }
  fill(out) {
    for (let i = 0; i < out.length; i++) {
      const u1 = this.u(), u2 = this.u();
      out[i] = Math.sqrt(-2 * Math.log(1 - u1)) * Math.cos(2 * Math.PI * u2);
    }
    return out;
  }
}

/** cond (T, 11): the music standardised with LDA's in_scaler + the one-hot style */
export function makeCond(meta, music, style) {
  const T = meta.T, c = new Float32Array(T * 11), si = meta.styles.indexOf(style);
  for (let t = 0; t < T; t++) {
    for (let j = 0; j < 3; j++) c[11 * t + j] = (music[3 * t + j] - meta.in_mean[j]) / meta.in_scale[j];
    c[11 * t + 3 + si] = 1;
  }
  return c;
}

/**
 * The 150-step chain (synthesize.sample_mixmodels, one model, no guidance) with one denoiser call per step:
 * run(x, n) -> eps (Float32Array T*76). Returns raw (destandardised) features (T*76). onStep(i, ms) after each step;
 * shouldStop() aborts (returns null).
 */
export async function sample(meta, run, seed, { onStep = () => {}, shouldStop = () => false } = {}) {
  const n76 = meta.T * D, rng = new Randn(seed), z = new Float32Array(n76), x = rng.fill(new Float32Array(n76));
  const { c1, c2, sigma } = meta.sampler, f = Math.fround;
  for (let i = 0; i < meta.n_noise; i++) {
    const n = meta.n_noise - 1 - i, t0 = performance.now();
    const eps = await run(x, n);
    if (shouldStop()) return null;
    const a = f(c1[n]), b = f(c2[n]);
    for (let j = 0; j < n76; j++) x[j] = f(a * f(x[j] - f(b * eps[j])));
    if (n > 0) {
      rng.fill(z);
      const s = f(sigma[n]);
      for (let j = 0; j < n76; j++) x[j] = f(x[j] + f(s * z[j]));
    }
    onStep(i, performance.now() - t0);
  }
  const raw = new Float32Array(n76);
  for (let j = 0; j < n76; j++) raw[j] = f(f(x[j] * meta.out_scale[j % D]) + meta.out_mean[j % D]);
  return raw;
}

// ------------------------------------------------------------------ plan -> 60 Hz reference
/** decode of raw features (T*76) from a pivot (heading yaw0 about +Y, ground xz0): local rotations (T*24*9, BVH
 * frame, the Hips' world) and the root (T*3) */
export function decode(feats, T, yaw0 = 0, xz0 = [0, 0]) {
  const R = new Float64Array(T * NB * 9), root = new Float64Array(T * 3);
  let yaw = yaw0, x = xz0[0], z = xz0[1];
  const Rh = new Float64Array(9);
  for (let t = 0; t < T; t++) {
    const f = t * D;
    if (t > 0) yaw += feats[f + 75];
    const c = Math.cos(yaw), s = Math.sin(yaw);
    if (t > 0) { const dx = feats[f + 73], dz = feats[f + 74]; x += c * dx + s * dz; z += -s * dx + c * dz; }
    root[3 * t] = x; root[3 * t + 1] = feats[f + 72]; root[3 * t + 2] = z;
    for (let b = 0; b < NB; b++) axisAngleToMat(feats[f + 3 * b], feats[f + 3 * b + 1], feats[f + 3 * b + 2], R, (t * NB + b) * 9);
    const o = t * NB * 9; // Hips: yaw_mat(yaw) @ R_hips, yaw_mat = [[c,0,s],[0,1,0],[-s,0,c]]
    for (let j = 0; j < 3; j++) {
      const r0 = R[o + j], r1 = R[o + 3 + j], r2 = R[o + 6 + j];
      Rh[j] = c * r0 + s * r2; Rh[3 + j] = r1; Rh[6 + j] = -s * r0 + c * r2;
    }
    R.set(Rh, o);
  }
  return { R, root };
}

const AX = { X: 0, Y: 1, Z: 2 };
function eulerFromMat(R, o, order, out, k) {
  const i = AX[order[0]], j = AX[order[1]], kk = AX[order[2]];
  const e = (i === 0 && j === 1 && kk === 2) || (i === 1 && j === 2 && kk === 0) || (i === 2 && j === 0 && kk === 1) ? 1 : -1;
  out[k + 1] = Math.asin(Math.min(1 - 1e-6, Math.max(-1 + 1e-6, e * R[o + 3 * i + kk])));
  out[k] = Math.atan2(-e * R[o + 3 * j + kk], R[o + 3 * kk + kk]);
  out[k + 2] = Math.atan2(-e * R[o + 3 * i + j], R[o + 3 * i + i]);
}

/** bridge.g_to_state: G frame (T*24*9, T*3) -> MuJoCo root pos (T*3), root rot (T*9), hinge angles (T*69) */
export function gToState(meta, R, root, T) {
  const C = meta.bridge.C.flat(), refs = meta.bridge.refs, orders = meta.bridge.orders;
  const pos = new Float64Array(T * 3), rot = new Float64Array(T * 9), q = new Float64Array(T * NJ);
  const tmp = new Float64Array(9), Rm = new Float64Array(NB * 9), Cm = Float64Array.from(C), Rf = Float64Array.from(refs.flat());
  for (let t = 0; t < T; t++) {
    for (let b = 0; b < NB; b++) { // R_mj = C R C^T
      mm(Cm, 0, R, (t * NB + b) * 9, tmp, 0);
      mmt(tmp, 0, Cm, 0, Rm, b * 9);
    }
    rot.set(Rm.subarray(0, 9), t * 9);
    for (let b = 0; b < NB - 1; b++) {
      mm(Rf, b * 9, Rm, (b + 1) * 9, tmp, 0, true); // ref_b^T R_local
      eulerFromMat(tmp, 0, orders[b], q, t * NJ + 3 * b);
    }
    const x = root[3 * t], y = root[3 * t + 1], z = root[3 * t + 2]; // C p: (z, x, y)
    pos[3 * t] = C[0] * x + C[1] * y + C[2] * z; pos[3 * t + 1] = C[3] * x + C[4] * y + C[5] * z; pos[3 * t + 2] = C[6] * x + C[7] * y + C[8] * z;
  }
  return { pos, rot, q };
}

/**
 * bridge.plan_reference over a whole plan : 30 fps (pos, rot, q) ->
 * 60 Hz steps 0..nSteps: pos, rot (9), quat, q, v, w (world), qd. Linear in pos / q, rotation by the fractional
 * relative rotation; central differences (forward at step 0).
 */
export function planReference({ pos, rot, q }, T, nSteps, rate = 60, fps = 30) {
  const up = Math.round(rate / fps), n2 = nSteps + 2, dt = 1 / rate;
  const P = new Float64Array(n2 * 3), Q = new Float64Array(n2 * NJ), Rr = new Float64Array(n2 * 9);
  const rel = new Float64Array(9), aa = new Float64Array(3), E = new Float64Array(9);
  for (let k = 0; k < n2; k++) {
    const a = k / up, i0 = Math.min(Math.floor(a), T - 2), f = a - i0;
    for (let j = 0; j < 3; j++) P[3 * k + j] = pos[3 * i0 + j] + f * (pos[3 * (i0 + 1) + j] - pos[3 * i0 + j]);
    for (let j = 0; j < NJ; j++) Q[NJ * k + j] = q[NJ * i0 + j] + f * (q[NJ * (i0 + 1) + j] - q[NJ * i0 + j]);
    mm(rot, 9 * i0, rot, 9 * (i0 + 1), rel, 0, true);
    matToAxisAngle(rel, 0, aa);
    axisAngleToMat(f * aa[0], f * aa[1], f * aa[2], E);
    mm(rot, 9 * i0, E, 0, Rr, 9 * k);
  }
  const n = nSteps + 1, v = new Float64Array(n * 3), qd = new Float64Array(n * NJ), w = new Float64Array(n * 3), quat = new Float64Array(n * 4);
  const cd = (X, dim, out) => {
    for (let k = 0; k < n; k++) {
      const a = k === 0 ? 0 : k - 1, b = k === 0 ? 1 : k + 1, h = k === 0 ? dt : 2 * dt;
      for (let j = 0; j < dim; j++) out[dim * k + j] = (X[dim * b + j] - X[dim * a + j]) / h;
    }
  };
  cd(P, 3, v);
  cd(Q, NJ, qd);
  for (let k = 0; k < n; k++) {
    const a = k === 0 ? 0 : k - 1, b = k === 0 ? 1 : k + 1, h = k === 0 ? dt : 2 * dt;
    mmt(Rr, 9 * b, Rr, 9 * a, rel, 0);
    matToAxisAngle(rel, 0, w, 3 * k);
    for (let j = 0; j < 3; j++) w[3 * k + j] /= h;
    matToQuat(Rr, 9 * k, quat, 4 * k);
  }
  return { n, pos: P.subarray(0, 3 * n), rot: Rr.subarray(0, 9 * n), quat, q: Q.subarray(0, NJ * n), v, w, qd };
}

/** a plan's raw features -> its 60 Hz reference (pivot at the origin, facing +x in MuJoCo) */
export function planToReference(meta, feats, nSteps = meta.steps + 11) {
  const { R, root } = decode(feats, meta.T);
  return planReference(gToState(meta, R, root, meta.T), meta.T, nSteps);
}

/** reference step k as a MuJoCo qpos (pos, quat, q) */
export function refQpos(ref, k, out = new Float64Array(7 + NJ)) {
  for (let j = 0; j < 3; j++) out[j] = ref.pos[3 * k + j];
  for (let j = 0; j < 4; j++) out[3 + j] = ref.quat[4 * k + j];
  for (let j = 0; j < NJ; j++) out[7 + j] = ref.q[NJ * k + j];
  return out;
}

// ------------------------------------------------------------------ pi in MuJoCo
const GEOM_CAPSULE = 3, GEOM_BOX = 6; // mjtGeom

/** sim_env._floor_lift of a qpos: how far to raise it so no collision geom is below z = 0 */
export function floorLift(mj, m, d, qpos) {
  d.qpos.set(qpos);
  mj.mj_kinematics(m, d);
  const bid = m.geom_bodyid, type = m.geom_type, size = m.geom_size, gp = d.geom_xpos, gm = d.geom_xmat;
  let low = Infinity;
  for (let g = 0; g < m.ngeom; g++) {
    if (bid[g] <= 0) continue;
    const zx = Math.abs(gm[9 * g + 6]), zy = Math.abs(gm[9 * g + 7]), zz = Math.abs(gm[9 * g + 8]), c = gp[3 * g + 2];
    const s0 = size[3 * g], s1 = size[3 * g + 1], s2 = size[3 * g + 2];
    const l = type[g] === GEOM_CAPSULE ? c - zz * s1 - s0 : type[g] === GEOM_BOX ? c - (zx * s0 + zy * s1 + zz * s2) : c - s0; // else sphere
    low = Math.min(low, l);
  }
  return Math.max(0, -low);
}

export class Tracker {
  /** run(obs Float32Array(2040), goal Float32Array(1530)) -> Promise<Float32Array(60)> : the policy */
  constructor(mj, m, meta, run) {
    Object.assign(this, { mj, m, meta, run });
    this.d = new mj.MjData(m);
    this.H = meta.history;
    this.K = meta.future;
    this.NA = meta.na;
    this.OBS = meta.obs_dim;
    this.obs = new Float32Array(this.H * this.OBS);
    this.goal = new Float32Array(this.K * meta.goal_dim);
    this.prev = new Float32Array(this.NA);
    this.ctrl = new Float64Array(NJ);
    this.s = { pos: new Float64Array(3), rot: new Float64Array(9), q: new Float64Array(NJ), v: new Float64Array(3), w: new Float64Array(3), qd: new Float64Array(NJ) };
    this.legs = meta.act_legs.map((x, i) => (x ? i : -1)).filter((i) => i >= 0);
  }

  /** task.rest_action(q): legs absolute (their angle / scale), 0 residual elsewhere */
  restAction(q) {
    const a = new Float32Array(this.NA), { act_joint, action_scale } = this.meta;
    for (const i of this.legs) a[i] = q[act_joint[i]] / action_scale[act_joint[i]];
    return a;
  }

  /** reset: the reference's step 0 lifted by `lift`, previous action =
   * rest_action(qRest), observation history = obs_clean repeated */
  reset(ref, lift, qRest) {
    const { mj, m, d } = this;
    mj.mj_resetData(m, d);
    const qpos = d.qpos, qvel = d.qvel, quat = ref.quat.subarray(0, 4), R = quatToMat(quat[0], quat[1], quat[2], quat[3], new Float64Array(9));
    for (let j = 0; j < 3; j++) qpos[j] = ref.pos[j];
    qpos[2] += lift;
    for (let j = 0; j < 4; j++) qpos[3 + j] = quat[j];
    for (let j = 0; j < NJ; j++) { qpos[7 + j] = ref.q[j]; qvel[6 + j] = ref.qd[j]; }
    for (let j = 0; j < 3; j++) { qvel[j] = ref.v[j]; qvel[3 + j] = R[j] * ref.w[0] + R[3 + j] * ref.w[1] + R[6 + j] * ref.w[2]; }
    mj.mj_kinematics(m, d); // body poses for frame 0; mj_forward is not needed
    this.ref = ref;
    this.prev = this.restAction(qRest);
    this.read();
    this.obsRow(this.obs, 0, this.prev);
    for (let h = 1; h < this.H; h++) this.obs.copyWithin(h * this.OBS, 0, this.OBS);
    this.t = 0;
    this.fellAt = -1;
  }

  /** sim_env.read_state: normalised quaternion, world angular velocity */
  read() {
    const qpos = this.d.qpos, qvel = this.d.qvel, s = this.s;
    const n = Math.max(Math.hypot(qpos[3], qpos[4], qpos[5], qpos[6]), 1e-9);
    quatToMat(qpos[3] / n, qpos[4] / n, qpos[5] / n, qpos[6] / n, s.rot);
    const R = s.rot;
    for (let j = 0; j < 3; j++) { s.pos[j] = qpos[j]; s.v[j] = qvel[j]; }
    for (let j = 0; j < 3; j++) s.w[j] = R[3 * j] * qvel[3] + R[3 * j + 1] * qvel[4] + R[3 * j + 2] * qvel[5];
    for (let j = 0; j < NJ; j++) { s.q[j] = qpos[7 + j]; s.qd[j] = qvel[6 + j]; }
    return s;
  }

  /** task.obs_clean(s, a) into out[o ..]: q - q0 | qd | R^T w | R^T (0,0,-1) | a */
  obsRow(out, o, a) {
    const s = this.s, R = s.rot;
    out.set(s.q, o);
    out.set(s.qd, o + NJ);
    for (let j = 0; j < 3; j++) out[o + 2 * NJ + j] = R[j] * s.w[0] + R[3 + j] * s.w[1] + R[6 + j] * s.w[2];
    for (let j = 0; j < 3; j++) out[o + 2 * NJ + 3 + j] = -R[6 + j];
    out.set(a, o + 2 * NJ + 6);
  }

  /** task.goal: per future step k (t+1 .. t+10): R^T (p_ref - p), rot6d(R^T R_ref), q_ref, qd_ref, R_ref^T v, R_ref^T w */
  goalAt(t) {
    const s = this.s, R = s.rot, ref = this.ref, g = this.goal, M = new Float64Array(9), GD = this.meta.goal_dim;
    for (let k = 0; k < this.K; k++) {
      const r = t + 1 + k, o = k * GD;
      for (let j = 0; j < 3; j++) {
        let acc = 0;
        for (let i = 0; i < 3; i++) acc += R[3 * i + j] * (ref.pos[3 * r + i] - s.pos[i]);
        g[o + j] = acc;
      }
      mm(R, 0, ref.rot, 9 * r, M, 0, true);
      g[o + 3] = M[0]; g[o + 4] = M[3]; g[o + 5] = M[6]; g[o + 6] = M[1]; g[o + 7] = M[4]; g[o + 8] = M[7];
      g.set(ref.q.subarray(NJ * r, NJ * (r + 1)), o + 9);
      g.set(ref.qd.subarray(NJ * r, NJ * (r + 1)), o + 9 + NJ);
      const Rr = ref.rot, b = 9 * r;
      for (let j = 0; j < 3; j++) {
        g[o + 9 + 2 * NJ + j] = Rr[b + j] * ref.v[3 * r] + Rr[b + 3 + j] * ref.v[3 * r + 1] + Rr[b + 6 + j] * ref.v[3 * r + 2];
        g[o + 12 + 2 * NJ + j] = Rr[b + j] * ref.w[3 * r] + Rr[b + 3 + j] * ref.w[3 * r + 1] + Rr[b + 6 + j] * ref.w[3 * r + 2];
      }
    }
    return g;
  }

  /** task.setpoint_action + sim_env: ctrl_i = scale_i clamp(a[src_i] gain_i + res_ref_i q_ref_i / scale_i, lo_i, hi_i) */
  setpoint(a, t) {
    const { act_src, act_gain, res_ref, action_scale, sp_lo, sp_hi } = this.meta, qr = this.ref.q, o = NJ * (t + 1);
    for (let i = 0; i < NJ; i++) {
      const raw = a[act_src[i]] * act_gain[i] + (res_ref[i] * qr[o + i]) / action_scale[i];
      this.ctrl[i] = action_scale[i] * Math.min(Math.max(raw, sp_lo[i]), sp_hi[i]);
    }
    return this.ctrl;
  }

  /** one control step t (reference steps t+1 ..): pi, setpoint, `decimation` MuJoCo steps, observation; returns alive */
  async step() {
    const { mj, m, d, t } = this;
    const a = await this.run(this.obs, this.goalAt(t));
    d.ctrl.set(this.setpoint(a, t));
    for (let k = 0; k < this.meta.decimation; k++) mj.mj_step(m, d);
    this.read();
    this.obs.copyWithin(0, this.OBS);
    this.obsRow(this.obs, (this.H - 1) * this.OBS, a);
    this.prev = a;
    this.t = t + 1;
    const ok = this.s.pos[2] > this.meta.lying_z && this.s.rot[8] > this.meta.tilt_cos;
    if (!ok && this.fellAt < 0) this.fellAt = t;
    return ok;
  }
}
