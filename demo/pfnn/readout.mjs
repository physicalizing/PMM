// How a Geno pose is read out of the Geno PFNN's outputs (24 joints in Geno's BODIES order, PFNN world = Geno's BVH
// frame, cm).
//
//   fk   root = the predicted Hips position, local rotations = parent^T child of the predicted global
//        rotations, hinge angles by Bridge.g_to_state (R_mj = C R C^T, D = ref^T R_mj, intrinsic Euler angles), root
//        quaternion by rotations.mat_to_quat; float32 (Math.fround).
//   kp   the 'disp' keypoints 0-8 (Hips, Left / Right UpLeg, Leg, Foot, ToeBase): the predicted positions, MuJoCo frame m.
//   ik   damped least squares on the root (6 dofs) and the 24 leg hinges to
//        the 9 keypoints plus the fk orientations of both Foot / ToeBase (W_ROT 0.1 m/rad), from the fk qpos clipped
//        to geno.xml's ranges, N_ITER 10, LAM 0.01; MuJoCo (WASM 3.17.0) kinematics, mj_jacBody, mj_integratePos.
//        Deterministic; float64 (the 30 x 30 solve: Gaussian elimination with partial pivoting).
//
//   const ro = new GenoReadout(mj, model, bridge);
//   const qfk = ro.fkQpos(J, R), kp = ro.keypoints(J), q = ro.ik.solve(qfk, kp);
//   ro.pose(q, bodies, frame, 0)   // rig body poses (7 per body) + feet / keypoints for the meters

const f = Math.fround;
const POS_BODIES = ['Hips', 'LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase'];
const ROT_BODIES = ['LeftFoot', 'LeftToeBase', 'RightFoot', 'RightToeBase'];
const LEG_BODIES = ['LeftUpLeg', 'LeftLeg', 'LeftFoot', 'LeftToeBase', 'RightUpLeg', 'RightLeg', 'RightFoot', 'RightToeBase'];
export const N_ITER = 10, LAM = 0.01, W_ROT = 0.1;
const OBJ_BODY = 1, OBJ_GEOM = 5, JNT_FREE = 0, JNT_HINGE = 3;
const AX = { X: 0, Y: 1, Z: 2 };
const P = [2, 0, 1]; // C_YUP = [[0,0,1],[1,0,0],[0,1,0]]: (C v)_a = v_P[a], (C R C^T)_ab = R_P[a] P[b]

export class GenoReadout {
  /** mj: the MuJoCo module; m: Geno's MjModel ; bridge: data/readout.json */
  constructor(mj, m, bridge, opts = {}) {
    Object.assign(this, { mj, m, bridge });
    this.d = new mj.MjData(m);
    this.parents = bridge.parents;
    this.refs = bridge.refs.map((r) => Float32Array.from(r));
    this.orders = bridge.orders;
    const bodyIndex = (n) => bridge.bodies.indexOf(n);
    this.kpJoints = POS_BODIES.map(bodyIndex); // network joint indices (= BODIES order) of keypoints 0-8
    this.ik = new IK(mj, m, opts);
    const gid = (n) => mj.mj_name2id(m, OBJ_GEOM, n);
    // the 8 corners of each foot box in its body's frame 
    this.feet = bridge.feet.map((n) => {
      const g = gid(n), size = m.geom_size.slice(3 * g, 3 * g + 3), pos = m.geom_pos.slice(3 * g, 3 * g + 3), qt = m.geom_quat.slice(4 * g, 4 * g + 4);
      const R = quatMat(qt), corners = [];
      for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
        const l = [sx * size[0], sy * size[1], sz * size[2]];
        corners.push([0, 1, 2].map((a) => pos[a] + R[3 * a] * l[0] + R[3 * a + 1] * l[1] + R[3 * a + 2] * l[2]));
      }
      return { body: m.geom_bodyid[g], corners };
    });
    this.kpBodies = POS_BODIES.map((n) => mj.mj_name2id(m, OBJ_BODY, n));
  }

  /** fk for one frame: J (24*3) cm and R (24*9, row-major) global rotations, PFNN world -> qpos (76) */
  fkQpos(J, R, out = new Float64Array(this.m.nq)) {
    const n = this.parents.length, loc = [R.subarray(0, 9)];
    for (let j = 1; j < n; j++) loc.push(mmT(R.subarray(9 * this.parents[j], 9 * this.parents[j] + 9), R.subarray(9 * j, 9 * j + 9)));
    const toMj = (A) => { const o = new Float32Array(9); for (let a = 0; a < 3; a++) for (let b = 0; b < 3; b++) o[3 * a + b] = A[3 * P[a] + P[b]]; return o; };
    const root = [f(J[0] / 100), f(J[1] / 100), f(J[2] / 100)];
    out[0] = root[P[0]]; out[1] = root[P[1]]; out[2] = root[P[2]];
    const q = matToQuat(toMj(loc[0]));
    out.set(q, 3);
    for (let b = 0; b < n - 1; b++) out.set(eulerFromMat(mmT(this.refs[b], toMj(loc[b + 1])), this.orders[b]), 7 + 3 * b);
    return out;
  }

  /** the ik targets: keypoints 0-8 at the predicted positions, MuJoCo frame m (to_mj in float64) */
  keypoints(J, out = new Float64Array(27)) {
    this.kpJoints.forEach((j, k) => { out[3 * k] = J[3 * j + 2] / 100; out[3 * k + 1] = J[3 * j] / 100; out[3 * k + 2] = J[3 * j + 1] / 100; });
    return out;
  }

  /** kinematics of a qpos: body poses of `bodies` into frame[o ..] (7 floats per body, as shared/runtime.mjs bodyPoses),
   * and for the meters: the 32 sole corners (4 boxes x 8, m) and the 9 leg keypoints (m), MuJoCo frame */
  pose(qpos, bodies, frame, o = 0, meter = null) {
    const { mj, m, d } = this;
    d.qpos.set(qpos);
    mj.mj_kinematics(m, d);
    const xp = d.xpos, xq = d.xquat, xm = d.xmat;
    for (let i = 0; i < bodies.length; i++) {
      const b = bodies[i], k = o + 7 * i;
      frame[k] = xp[3 * b]; frame[k + 1] = xp[3 * b + 1]; frame[k + 2] = xp[3 * b + 2];
      frame[k + 3] = xq[4 * b]; frame[k + 4] = xq[4 * b + 1]; frame[k + 5] = xq[4 * b + 2]; frame[k + 6] = xq[4 * b + 3];
    }
    if (!meter) return null;
    let s = 0;
    for (const { body: b, corners } of this.feet) {
      for (const c of corners) {
        for (let a = 0; a < 3; a++) meter.soles[3 * s + a] = xp[3 * b + a] + xm[9 * b + 3 * a] * c[0] + xm[9 * b + 3 * a + 1] * c[1] + xm[9 * b + 3 * a + 2] * c[2];
        s++;
      }
    }
    this.kpBodies.forEach((b, k) => { meter.kp[3 * k] = xp[3 * b]; meter.kp[3 * k + 1] = xp[3 * b + 1]; meter.kp[3 * k + 2] = xp[3 * b + 2]; });
    return meter;
  }
}

export class IK {
  constructor(mj, m, { nIter = N_ITER, lam = LAM, wRot = W_ROT } = {}) {
    Object.assign(this, { mj, m, nIter, lam, wRot });
    this.d = new mj.MjData(m);
    const bid = (n) => mj.mj_name2id(m, OBJ_BODY, n);
    this.posB = POS_BODIES.map(bid);
    this.rotB = ROT_BODIES.map(bid);
    if (Math.min(...this.posB, ...this.rotB) < 0) throw new Error('ik: body missing');
    const root = bid('Hips'), j0 = m.body_jntadr[root];
    if (m.jnt_type[j0] !== JNT_FREE) throw new Error('ik: the root is not a free joint');
    const dofs = [0, 1, 2, 3, 4, 5].map((k) => m.jnt_dofadr[j0] + k), hq = [], lo = [], hi = [];
    const adr = m.body_jntadr, num = m.body_jntnum, typ = m.jnt_type, lim = m.jnt_limited, rng = m.jnt_range, da = m.jnt_dofadr, qa = m.jnt_qposadr;
    for (const n of LEG_BODIES) {
      const b = bid(n);
      for (let j = adr[b]; j < adr[b] + num[b]; j++) {
        if (typ[j] !== JNT_HINGE) throw new Error('ik: a leg joint is not a hinge');
        dofs.push(da[j]); hq.push(qa[j]);
        lo.push(lim[j] ? rng[2 * j] : -Infinity); hi.push(lim[j] ? rng[2 * j + 1] : Infinity);
      }
    }
    if (dofs.length !== 30) throw new Error(`ik: ${dofs.length} unknowns`);
    Object.assign(this, { dofs: Int32Array.from(dofs), hingeQ: Int32Array.from(hq), lo: Float64Array.from(lo), hi: Float64Array.from(hi) });
    this.nv = m.nv; this.nq = m.nq;
    this.jp = new mj.DoubleBuffer(3 * m.nv);
    this.jr = new mj.DoubleBuffer(3 * m.nv);
    this.qb = new mj.DoubleBuffer(m.nq);
    this.J = new Float64Array(55 * 30); this.e = new Float64Array(55); // 39 ik rows + at most 4 x (3 hold + 1 floor)
    this.dq = new Array(m.nv).fill(0);
  }

  clip(q) { for (let k = 0; k < this.hingeQ.length; k++) q[this.hingeQ[k]] = Math.min(Math.max(q[this.hingeQ[k]], this.lo[k]), this.hi[k]); }

  /** one frame: the fk qpos (76) and the keypoints 0-8 (27, m) -> the ik qpos (Float64Array 76). extra: more position
   * rows of the same solve, [{body, axes: [0..2], target [3], w}] (ContactIK) */
  solve(qposFk, kp, extra = null) {
    const { mj, m, d, dofs, nv, wRot } = this, n = dofs.length, J = this.J, e = this.e;
    const rows = 39 + (extra ? extra.reduce((s, x) => s + x.axes.length, 0) : 0);
    const q = Float64Array.from(qposFk);
    this.clip(q);
    d.qpos.set(q);
    mj.mj_kinematics(m, d);
    const xm0 = d.xmat, Rt = this.rotB.map((b) => xm0.slice(9 * b, 9 * b + 9));
    for (let it = 0; it < this.nIter; it++) {
      d.qpos.set(q);
      mj.mj_kinematics(m, d);
      mj.mj_comPos(m, d);
      const xp = d.xpos, xm = d.xmat;
      let r = 0;
      for (let k = 0; k < 9; k++, r += 3) {
        const b = this.posB[k];
        mj.mj_jacBody(m, d, this.jp, null, b);
        const jp = this.jp.GetView();
        for (let a = 0; a < 3; a++) { for (let c = 0; c < n; c++) J[(r + a) * n + c] = jp[a * nv + dofs[c]]; e[r + a] = kp[3 * k + a] - xp[3 * b + a]; }
      }
      for (let k = 0; k < 4; k++, r += 3) {
        const b = this.rotB[k];
        mj.mj_jacBody(m, d, null, this.jr, b);
        const jr = this.jr.GetView(), v = rotvec(mulT(Rt[k], xm.subarray(9 * b, 9 * b + 9)));
        for (let a = 0; a < 3; a++) { for (let c = 0; c < n; c++) J[(r + a) * n + c] = wRot * jr[a * nv + dofs[c]]; e[r + a] = wRot * v[a]; }
      }
      if (extra) for (const { body: b, axes, target, w } of extra) {
        mj.mj_jacBody(m, d, this.jp, null, b);
        const jp = this.jp.GetView();
        for (const a of axes) { for (let c = 0; c < n; c++) J[r * n + c] = w * jp[a * nv + dofs[c]]; e[r] = w * (target[a] - xp[3 * b + a]); r++; }
      }
      const step = solveNormal(J, e, rows, n, this.lam * this.lam);
      const dq = this.dq;
      dq.fill(0);
      for (let c = 0; c < n; c++) dq[dofs[c]] = step[c];
      this.qb.GetView().set(q);
      mj.mj_integratePos(m, this.qb, dq, 1.0);
      q.set(this.qb.GetView());
      this.clip(q);
    }
    return q;
  }
}

/**
 * The page's foot contact for the Geno character : the ik
 * solve plus rows from the network's contact labels Y[4:8] (LeftFoot, LeftToeBase, RightFoot, RightToeBase) with PFNN's
 * demo lock rule per body (lock at >= 0.8 where the body is, fade by 0.075 per frame below). Hold rows: x, y, z ->
 * (lock xy, mix(max(predicted z, floor), floor, settle)), weight W_C lock; floor rows: z -> floor, weight W_C (1 - lock)
 * clamp(depth / 1 cm); floor = the heightmap under the body + its height above the bottom of its level foot box;
 * settle ramps 0 -> 1 over 6 frames while locked. Continuous weights; no rows -> the plain ik.
 */
export const W_C = 5, THRESH = 0.8, FADE = 0.075, SETTLE = 6, FLOOR_RAMP = 0.01;
const KP_OF = [3, 4, 7, 8];
export class ContactIK extends IK {
  constructor(mj, m, ground, opts = {}) {
    super(mj, m, opts);
    this.ground = ground;
    this.wC = opts.wC ?? W_C;
    this.h = ROT_BODIES.map((nm) => {
      const g = mj.mj_name2id(m, OBJ_GEOM, nm), p = m.geom_pos.slice(3 * g, 3 * g + 3), R = quatMat(m.geom_quat.slice(4 * g, 4 * g + 4));
      return -(R[2] * p[0] + R[5] * p[1] + R[8] * p[2]) + m.geom_size[3 * g + 2];
    });
    this.reset();
  }

  reset() { this.lock = new Float64Array(4); this.lockPos = [0, 1, 2, 3].map(() => new Float64Array(3)); this.settle = new Float64Array(4); }

  rows(kp) {
    const out = [];
    this.rotB.forEach((b, i) => {
      const k = KP_OF[i], px = kp[3 * k], py = kp[3 * k + 1], pz = kp[3 * k + 2], lk = this.lock[i];
      if (lk > 0) {
        const x = this.lockPos[i][0], y = this.lockPos[i][1], fl = this.ground(x, y) + this.h[i], z0 = Math.max(pz, fl);
        out.push({ body: b, axes: [0, 1, 2], target: [x, y, z0 + this.settle[i] * (fl - z0)], w: this.wC * lk });
      }
      const fl = this.ground(px, py) + this.h[i], wf = Math.min(1, Math.max(0, (fl - pz) / FLOOR_RAMP)) * (1 - lk);
      if (wf > 0) out.push({ body: b, axes: [2], target: [px, py, fl], w: this.wC * wf });
    });
    return out;
  }

  /** one frame: fk qpos, keypoints (27, m), the network's contact outputs (4) -> qpos; updates the locks */
  solve(qposFk, kp, contact) {
    const q = super.solve(qposFk, kp, this.rows(kp)), { mj, m, d } = this;
    d.qpos.set(q);
    mj.mj_kinematics(m, d);
    const xp = d.xpos;
    this.rotB.forEach((b, i) => {
      const c = contact[i];
      if (this.lock[i] === 0 && c >= THRESH) { this.lock[i] = 1; this.lockPos[i].set([xp[3 * b], xp[3 * b + 1], xp[3 * b + 2]]); }
      if (this.lock[i] > 0 && c < THRESH) this.lock[i] = Math.min(Math.max(this.lock[i] - FADE, 0), 1);
      this.settle[i] = this.lock[i] > 0 ? Math.min(1, this.settle[i] + 1 / SETTLE) : 0;
    });
    return q;
  }
}

/** (J'J + lam2 I) x = J'e, float64; Gaussian elimination with partial pivoting (LAPACK's dgesv up to rounding) */
function solveNormal(J, e, rows, n, lam2) {
  const A = new Float64Array(n * n), b = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    for (let j = i; j < n; j++) { let s = 0; for (let r = 0; r < rows; r++) s += J[r * n + i] * J[r * n + j]; A[i * n + j] = A[j * n + i] = s; }
    A[i * n + i] += lam2;
    let s = 0;
    for (let r = 0; r < rows; r++) s += J[r * n + i] * e[r];
    b[i] = s;
  }
  for (let k = 0; k < n; k++) {
    let p = k, best = Math.abs(A[k * n + k]);
    for (let i = k + 1; i < n; i++) if (Math.abs(A[i * n + k]) > best) { best = Math.abs(A[i * n + k]); p = i; }
    if (p !== k) { for (let c = 0; c < n; c++) { const t = A[k * n + c]; A[k * n + c] = A[p * n + c]; A[p * n + c] = t; } const t = b[k]; b[k] = b[p]; b[p] = t; }
    const piv = A[k * n + k];
    for (let i = k + 1; i < n; i++) {
      const l = A[i * n + k] / piv;
      if (l === 0) continue;
      for (let c = k; c < n; c++) A[i * n + c] -= l * A[k * n + c];
      b[i] -= l * b[k];
    }
  }
  const x = new Float64Array(n);
  for (let i = n - 1; i >= 0; i--) { let s = b[i]; for (let c = i + 1; c < n; c++) s -= A[i * n + c] * x[c]; x[i] = s / A[i * n + i]; }
  return x;
}

/** R1 R2^T (3x3 row-major, float64) */
function mulT(A, B) {
  const o = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[3 * r + c] = A[3 * r] * B[3 * c] + A[3 * r + 1] * B[3 * c + 1] + A[3 * r + 2] * B[3 * c + 2];
  return o;
}

/** ik_readout.rotvec: rotation matrix -> axis * angle (log map), float64 */
export function rotvec(R) {
  const c = Math.min(Math.max((R[0] + R[4] + R[8] - 1) / 2, -1), 1), a = Math.acos(c);
  const v = [R[7] - R[5], R[2] - R[6], R[3] - R[1]], s = Math.sin(a);
  if (s < 1e-6) {
    if (a < 1e-3) return v.map((x) => 0.5 * x);
    // near pi: the axis is the +1 eigenvector of R, the dominant direction of R + R^T + 2 I = 4 n n^T
    let best = -1, ax = [1, 0, 0];
    for (let k = 0; k < 3; k++) {
      const col = [0, 1, 2].map((i) => R[3 * i + k] + R[3 * k + i] + (i === k ? 2 : 0)), nn = Math.hypot(...col);
      if (nn > best) { best = nn; ax = col.map((x) => x / nn); }
    }
    return ax.map((x) => x * a);
  }
  return v.map((x) => x * (a / (2 * s)));
}

/** A^T B for float32 3x3 (torch's float32 matmul up to the summation order) */
function mmT(A, B) {
  const o = new Float32Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) o[3 * r + c] = A[r] * B[c] + A[3 + r] * B[3 + c] + A[6 + r] * B[6 + c];
  return o;
}

/** Bridge.euler_from_mat (float32): intrinsic order 'XYZ'-like -> (a, b, c) */
function eulerFromMat(R, order) {
  const i = AX[order[0]], j = AX[order[1]], k = AX[order[2]];
  const e = (i === 0 && j === 1 && k === 2) || (i === 1 && j === 2 && k === 0) || (i === 2 && j === 0 && k === 1) ? 1 : -1;
  const lo = f(-1 + 1e-6), hi = f(1 - 1e-6);
  const b = f(Math.asin(Math.min(Math.max(f(e * R[3 * i + k]), lo), hi)));
  const a = f(Math.atan2(f(-e * R[3 * j + k]), R[3 * k + k]));
  const c = f(Math.atan2(f(-e * R[3 * i + j]), R[3 * i + i]));
  return [a, b, c];
}

/** rotations.mat_to_quat (float32, w >= 0) and quat_normalize */
function matToQuat(m) {
  const [m00, m01, m02, m10, m11, m12, m20, m21, m22] = m, eps = f(1e-12);
  const sq = (x) => f(f(Math.sqrt(Math.max(x, eps))) / 2);
  const qw = sq(f(f(f(1 + m00) + m11) + m22));
  let qx = sq(f(f(f(1 + m00) - m11) - m22)), qy = sq(f(f(f(1 - m00) + m11) - m22)), qz = sq(f(f(f(1 - m00) - m11) + m22));
  const sgn = (x) => (x < 0 || Object.is(x, -0) ? -1 : 1);
  qx *= sgn(f(m21 - m12)); qy *= sgn(f(m02 - m20)); qz *= sgn(f(m10 - m01));
  const n = Math.max(f(Math.sqrt(f(f(f(f(qw * qw) + f(qx * qx)) + f(qy * qy)) + f(qz * qz)))), f(1e-9));
  return [f(qw / n), f(qx / n), f(qy / n), f(qz / n)];
}

function quatMat(q) {
  const [w, x, y, z] = q;
  return [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w), 2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w),
    2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)];
}
