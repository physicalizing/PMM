// The PMM locomotion loop at run time (the Python twin is inference/pmm_infer/core.py): the model tables, G's block,
// the stitch, pi's step in MuJoCo or through the world model, spawn / reset, and the pmm modules it needs (bridge.Bridge,
// task.Task, kinematics.Kinematics, world_model.apply_delta, gen_library.canon / featurize). Pure JavaScript plus three injected
// services, so the same code runs in the page's worker and in the Node parity tests:
//
//   infer.sample(role, {past, traj_pose, traj_trans, noise}) -> Promise<Float32Array x>    G's 4-step sampler (role
//        'ours' | 'base'), one character per call (batch 1); the page runs the calls of a block in parallel workers
//   infer.policy(obs, goal) -> Promise<Float32Array a>                                      the tracker pi
//   infer.wm(x) -> Promise<Float32Array d>                                                  the world model's MLP
//   noise: {init() -> 4 Float32Arrays (J_BANK,6,K+F), next(hop) -> 4 Float32Arrays (J_BANK,6,hop)}   the bank's draws
//
// Frames (core.py): ragdoll state in MuJoCo (x forward, y left, z up); G frame = BVH (Y-up, +Z forward, root = world
// rotation), p_mj = C p_bvh with C = geno.C_YUP. State after control step j of a block <-> reference step j + 1 <-> plan
// frame (j + 1) / 2 at 30 fps. States are {pos, rot, quat, q, v, w, qd} of Float64Arrays (rot row-major 3x3, w world).

import { mm, mtm, mv, mtv, quatToMat, quatNormalize, matToQuat, axisAngleToMat, matToAxisAngle, headingMat, rot6dCols,
  repr6dToMat, axisRot, slerpMat } from './math.mjs';

export const CHAR_MODES = ['physics', 'kinematic', 'wm', 'base'];
export const KIN_MODES = new Set(['kinematic', 'base']); // the character is its G's stitched plan: no pi, no simulator
const AX = { X: 0, Y: 1, Z: 2 };
const EVEN = new Set(['012', '120', '201']);

/** a little-endian bundle {name: [offset, dtype, shape]} over bytes -> {name: typed array} */
export function readBundle(bytes, layout) {
  const T = { f32: Float32Array, f64: Float64Array, i32: Int32Array }, out = {};
  for (const [k, [off, dt, shape]] of Object.entries(layout)) {
    const n = shape.reduce((a, b) => a * b, 1), C = T[dt], s = bytes.byteOffset + off;
    out[k] = s % C.BYTES_PER_ELEMENT === 0 ? new C(bytes.buffer, s, n) : new C(bytes.slice(off, off + n * C.BYTES_PER_ELEMENT).buffer);
  }
  return out;
}

export const newState = (nj = 69) => ({ pos: new Float64Array(3), rot: new Float64Array(9), quat: new Float64Array(4), q: new Float64Array(nj),
  v: new Float64Array(3), w: new Float64Array(3), qd: new Float64Array(nj) });
export const copyState = (s) => Object.fromEntries(Object.entries(s).map(([k, v]) => [k, Float64Array.from(v)]));

/**
 * The checkpoint-independent tables and the analytic parts of the task (core.Models' role): built from meta.json, the
 * MuJoCo module and the model loaded from the export's .mjb.
 */
export class Loco {
  constructor(meta, mj, m) {
    Object.assign(this, { meta, mj, m });
    const md = meta.model, t = meta.task;
    this.K = meta.K; this.F = meta.F; this.T = meta.K + meta.F; this.stride = meta.stride;
    this.NJ = t.NJ; this.NA = t.NA; this.OBS = t.OBS_DIM; this.GOALF = t.GOAL_FRAME_DIM; this.history = t.history; this.future = t.future;
    this.qAdr = Int32Array.from(md.q_adr); this.qdAdr = Int32Array.from(md.qd_adr);
    this.ra = md.root_qadr; this.va = md.root_vadr; this.decimation = md.decimation;
    this.bodies = Int32Array.from(md.bodies);
    this.geomIds = Int32Array.from(md.geom_ids); this.geomType = Int32Array.from(md.geom_type); this.geomSize = md.geom_size.flat();
    this.toes = md.toes; this.hipsLR = md.hips_lr;
    // Bridge
    this.C = Float64Array.from(meta.bridge.C.flat());
    this.refs = Float64Array.from(meta.bridge.refs.flat());
    this.orders = meta.bridge.orders.map((o) => [...o].map((c) => AX[c]));
    // Task
    const F = (a) => Float64Array.from(a);
    this.q0 = F(t.q0); this.scale = F(t.action_scale); this.actSrc = Int32Array.from(t.act_src); this.actGain = F(t.act_gain);
    this.resW = F(t.res_w); this.resRef = F(t.res_ref); this.spLo = F(t.sp_lo); this.spHi = F(t.sp_hi);
    this.actLegs = t.act_legs; this.actJoint = Int32Array.from(t.act_joint);
    // Kinematics
    const k = meta.kin;
    this.kParent = Int32Array.from(k.parent); this.kOff = F(k.off.flat()); this.kO = F(k.O.flat()); this.kHinges = k.hinges;
    this.nb = k.parent.length;
    this.fall = meta.fall;
    this.dk = new mj.MjData(m); // kinematics of poses that are not simulated (floor lift, the leash's hip facing)
  }

  // ---- Bridge (bridge.py): MuJoCo state <-> G frame
  /** state -> G's local rotations (24 x 3x3, BVH frame, root = world) into R at ro, root (BVH) into r at oo */
  stateToG(pos, rot, q, R, ro, r, oo) {
    const C = this.C, L = new Float64Array(9), A = new Float64Array(9), B = new Float64Array(9);
    const toBvh = (M, o) => { mtm(C, 0, M, 0, A, 0); mm(A, 0, C, 0, R, o); }; // C^T M C
    toBvh(rot, ro);
    for (let b = 0; b < 23; b++) {
      L.set(this.refs.subarray(9 * b, 9 * b + 9));
      const ord = this.orders[b];
      for (let a = 0; a < 3; a++) { axisRot(ord[a], q[3 * b + a], B, 0); mm(L, 0, B, 0, A, 0); L.set(A); }
      toBvh(L, ro + 9 * (b + 1));
    }
    r[oo] = pos[1]; r[oo + 1] = pos[2]; r[oo + 2] = pos[0]; // C^T pos
    return R;
  }

  /** G frame (24 rotations at R[ro], root at r[oo]) -> MuJoCo root pos, root rot, hinge angles q (bridge.g_to_state) */
  gToState(R, ro, r, oo, pos, rot, q) {
    const C = this.C, A = new Float64Array(9), Mj = new Float64Array(9), D = new Float64Array(9);
    const toMj = (o) => { mm(C, 0, R, o, A, 0); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) Mj[3 * i + j] = A[3 * i] * C[3 * j] + A[3 * i + 1] * C[3 * j + 1] + A[3 * i + 2] * C[3 * j + 2]; };
    toMj(ro);
    rot.set(Mj);
    for (let b = 0; b < 23; b++) {
      toMj(ro + 9 * (b + 1));
      mtm(this.refs, 9 * b, Mj, 0, D, 0);
      eulerFromMat(D, this.orders[b], q, 3 * b);
    }
    pos[0] = r[oo + 2]; pos[1] = r[oo]; pos[2] = r[oo + 1]; // C root
  }

  /** bridge.plan_reference: 30 fps plan (n frames, frame 0 = the pivot) -> 60 Hz reference of steps 0 .. nSteps */
  planReference(R, root, n, nSteps) {
    const NJ = this.NJ, P = new Float64Array(3 * n), Rt = new Float64Array(9 * n), Qp = new Float64Array(NJ * n);
    for (let f = 0; f < n; f++) this.gToState(R, 216 * f, root, 3 * f, P.subarray(3 * f), Rt.subarray(9 * f), Qp.subarray(NJ * f));
    const ns = nSteps + 2, Ps = new Float64Array(3 * ns), Qs = new Float64Array(NJ * ns), Rs = new Float64Array(9 * ns);
    for (let s = 0; s < ns; s++) {
      const a = s / 2, i0 = Math.min(Math.floor(a), n - 2), f = a - i0;
      for (let k = 0; k < 3; k++) Ps[3 * s + k] = P[3 * i0 + k] + f * (P[3 * i0 + 3 + k] - P[3 * i0 + k]);
      for (let k = 0; k < NJ; k++) Qs[NJ * s + k] = Qp[NJ * i0 + k] + f * (Qp[NJ * (i0 + 1) + k] - Qp[NJ * i0 + k]);
      slerpMat(Rt, 9 * i0, Rt, 9 * (i0 + 1), f, Rs, 9 * s);
    }
    const N = nSteps + 1, dt = 1 / 60, ref = { n: N, pos: Ps.slice(0, 3 * N), rot: Rs.slice(0, 9 * N), quat: new Float64Array(4 * N), q: Qs.slice(0, NJ * N),
      v: new Float64Array(3 * N), w: new Float64Array(3 * N), qd: new Float64Array(NJ * N) };
    const D = new Float64Array(9);
    for (let s = 0; s < N; s++) {
      const [lo, hi, h] = s === 0 ? [0, 1, dt] : [s - 1, s + 1, 2 * dt];
      for (let k = 0; k < 3; k++) ref.v[3 * s + k] = (Ps[3 * hi + k] - Ps[3 * lo + k]) / h;
      for (let k = 0; k < NJ; k++) ref.qd[NJ * s + k] = (Qs[NJ * hi + k] - Qs[NJ * lo + k]) / h;
      // w = log(R_hi R_lo^T) / h (world)
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) D[3 * i + j] = Rs[9 * hi + 3 * i] * Rs[9 * lo + 3 * j] + Rs[9 * hi + 3 * i + 1] * Rs[9 * lo + 3 * j + 1] + Rs[9 * hi + 3 * i + 2] * Rs[9 * lo + 3 * j + 2];
      matToAxisAngle(D, 0, ref.w, 3 * s);
      for (let k = 0; k < 3; k++) ref.w[3 * s + k] /= h;
      matToQuat(ref.rot, 9 * s, ref.quat, 4 * s);
    }
    return ref;
  }

  /** the reference at step k as a state */
  refState(ref, k, out = newState(this.NJ)) {
    const NJ = this.NJ;
    out.pos.set(ref.pos.subarray(3 * k, 3 * k + 3)); out.rot.set(ref.rot.subarray(9 * k, 9 * k + 9)); out.quat.set(ref.quat.subarray(4 * k, 4 * k + 4));
    out.q.set(ref.q.subarray(NJ * k, NJ * k + NJ)); out.v.set(ref.v.subarray(3 * k, 3 * k + 3)); out.w.set(ref.w.subarray(3 * k, 3 * k + 3));
    out.qd.set(ref.qd.subarray(NJ * k, NJ * k + NJ));
    return out;
  }

  // ---- Task (task.py)
  /** obs_clean: q - q0 | qd | gyro (root frame) | gravity (root frame) | previous action -> out[o ..] (201) */
  obsClean(s, a, out, o = 0) {
    const NJ = this.NJ, R = s.rot;
    for (let k = 0; k < NJ; k++) { out[o + k] = s.q[k] - this.q0[k]; out[o + NJ + k] = s.qd[k]; }
    mtv(R, 0, s.w, 0, out, o + 2 * NJ);
    out[o + 2 * NJ + 3] = -R[6]; out[o + 2 * NJ + 4] = -R[7]; out[o + 2 * NJ + 5] = -R[8]; // R^T (0, 0, -1)
    out.set(a, o + 2 * NJ + 6);
    return out;
  }

  /** task.goal on reference steps j+1 .. j+future: per frame dp | 6D (columns) | q | qd | v local | w local (153) */
  goal(s, ref, j, out = new Float32Array(this.GOALF * this.future)) {
    const NJ = this.NJ, R = s.rot, d = new Float64Array(3), M = new Float64Array(9), six = new Float64Array(6), loc = new Float64Array(3);
    for (let f = 0; f < this.future; f++) {
      const k = j + 1 + f, o = this.GOALF * f;
      for (let i = 0; i < 3; i++) d[i] = ref.pos[3 * k + i] - s.pos[i];
      mtv(R, 0, d, 0, out, o);
      mtm(R, 0, ref.rot, 9 * k, M, 0);
      rot6dCols(M, 0, six, 0);
      out.set(six, o + 3);
      out.set(ref.q.subarray(NJ * k, NJ * k + NJ), o + 9);
      out.set(ref.qd.subarray(NJ * k, NJ * k + NJ), o + 9 + NJ);
      mtv(ref.rot, 9 * k, ref.v, 3 * k, loc, 0); out.set(loc, o + 9 + 2 * NJ);
      mtv(ref.rot, 9 * k, ref.w, 3 * k, loc, 0); out.set(loc, o + 12 + 2 * NJ);
    }
    return out;
  }

  /** setpoint_action: policy output (57) + next reference hinges -> absolute action (69), clamped to the joint ranges */
  setpoint(a, ref, k, out = new Float64Array(this.NJ)) {
    const NJ = this.NJ;
    for (let i = 0; i < NJ; i++) {
      const raw = this.resW[i] * (a[this.actSrc[i]] * this.actGain[i]) + this.resRef[i] * ((ref.q[NJ * k + i] - this.q0[i]) / this.scale[i]);
      out[i] = Math.min(Math.max(raw, this.spLo[i]), this.spHi[i]);
    }
    return out;
  }

  /** rest_action: the legs' absolute value, 0 residual elsewhere (57) */
  restAction(q) {
    const a = new Float32Array(this.NA);
    for (let m = 0; m < this.NA; m++) if (this.actLegs[m]) { const j = this.actJoint[m]; a[m] = (q[j] - this.q0[j]) / this.scale[j]; }
    return a;
  }

  // ---- Kinematics (kinematics.py) and the world model (world_model.WorldModel, task.state_features)
  /** body positions / rotations / velocities of a state (24 bodies, world) */
  fk(s) {
    const nb = this.nb, P = new Float64Array(3 * nb), R = new Float64Array(9 * nb), V = new Float64Array(3 * nb), W = new Float64Array(3 * nb);
    P.set(s.pos); R.set(s.rot); V.set(s.v); W.set(s.w);
    const cols = new Float64Array(9), ax = new Float64Array(3), M = new Float64Array(9), tmp = new Float64Array(3), d = new Float64Array(3);
    const O = this.kO, PERM = [[1, 2], [2, 0], [0, 1]];
    for (let b = 1; b < nb; b++) {
      const p = this.kParent[b];
      // cols[i] = column i of O_b, as 3 consecutive numbers
      for (let i = 0; i < 3; i++) for (let r = 0; r < 3; r++) cols[3 * i + r] = O[9 * b + 3 * r + i];
      const wadd = [0, 0, 0];
      for (const [j, k] of this.kHinges[b]) {
        const c = Math.cos(s.q[j]), sn = Math.sin(s.q[j]), [i1, i2] = PERM[k];
        for (let r = 0; r < 3; r++) {
          const x1 = cols[3 * i1 + r], x2 = cols[3 * i2 + r];
          cols[3 * i1 + r] = c * x1 + sn * x2;
          cols[3 * i2 + r] = -sn * x1 + c * x2;
        }
        mv(R, 9 * p, cols, 3 * k, ax, 0);
        for (let r = 0; r < 3; r++) wadd[r] += ax[r] * s.qd[j];
      }
      for (let r = 0; r < 3; r++) for (let i = 0; i < 3; i++) M[3 * r + i] = cols[3 * i + r];
      mm(R, 9 * p, M, 0, R, 9 * b);
      mv(R, 9 * p, this.kOff, 3 * b, tmp, 0);
      for (let r = 0; r < 3; r++) { P[3 * b + r] = P[3 * p + r] + tmp[r]; d[r] = tmp[r]; }
      const wx = W[3 * p], wy = W[3 * p + 1], wz = W[3 * p + 2];
      V[3 * b] = V[3 * p] + wy * d[2] - wz * d[1];
      V[3 * b + 1] = V[3 * p + 1] + wz * d[0] - wx * d[2];
      V[3 * b + 2] = V[3 * p + 2] + wx * d[1] - wy * d[0];
      for (let r = 0; r < 3; r++) W[3 * b + r] = W[3 * p + r] + wadd[r];
    }
    return { P, R, V, W };
  }

  /** task.state_features (heading frame): z | 6D | v | w local | q | qd | body positions | body velocities -> out[0 ..] */
  features(s, out) {
    const NJ = this.NJ, { P, V } = this.fk(s), H = new Float64Array(9), M = new Float64Array(9), d = new Float64Array(3);
    headingMat(s.rot, 0, H, 0);
    out[0] = s.pos[2];
    mtm(H, 0, s.rot, 0, M, 0);
    rot6dCols(M, 0, out, 1);
    mtv(H, 0, s.v, 0, out, 7);
    mtv(s.rot, 0, s.w, 0, out, 10);
    let o = 13;
    for (let k = 0; k < NJ; k++) out[o + k] = s.q[k] - this.q0[k];
    o += NJ;
    out.set(s.qd, o);
    o += NJ;
    for (let b = 1; b < this.nb; b++, o += 3) { for (let r = 0; r < 3; r++) d[r] = P[3 * b + r] - s.pos[r]; mtv(H, 0, d, 0, out, o); }
    for (let b = 1; b < this.nb; b++, o += 3) mtv(H, 0, V, 3 * b, out, o);
    return o;
  }

  /** world_model.apply_delta, then the quaternion re-orthonormalisation of core.Models.wm_step */
  applyDelta(s, d) {
    const NJ = this.NJ, H = new Float64Array(9), E = new Float64Array(9), t = new Float64Array(3), s1 = newState(NJ);
    headingMat(s.rot, 0, H, 0);
    mv(H, 0, d, 0, t, 0);
    for (let k = 0; k < 3; k++) s1.pos[k] = s.pos[k] + t[k];
    axisAngleToMat(d, 3, E, 0);
    const R1 = mm(s.rot, 0, E, 0, new Float64Array(9), 0);
    mv(H, 0, d, 6, t, 0);
    for (let k = 0; k < 3; k++) s1.v[k] = s.v[k] + t[k];
    const wl = mtv(s.rot, 0, s.w, 0, new Float64Array(3), 0);
    for (let k = 0; k < 3; k++) wl[k] += d[9 + k];
    mv(R1, 0, wl, 0, s1.w, 0);
    for (let k = 0; k < NJ; k++) { s1.q[k] = s.q[k] + d[12 + k]; s1.qd[k] = s.qd[k] + d[12 + NJ + k]; }
    matToQuat(R1, 0, s1.quat, 0);
    quatToMat(s1.quat, 0, s1.rot, 0);
    return s1;
  }

  // ---- MuJoCo state IO (core.LocoLoop._read / _write) and the floor lift
  read(d, s = newState(this.NJ)) {
    const qpos = d.qpos, qvel = d.qvel, ra = this.ra, va = this.va;
    for (let k = 0; k < 3; k++) { s.pos[k] = qpos[ra + k]; s.v[k] = qvel[va + k]; }
    for (let k = 0; k < 4; k++) s.quat[k] = qpos[ra + 3 + k];
    quatNormalize(s.quat, 0);
    quatToMat(s.quat, 0, s.rot, 0);
    const wl = [qvel[va + 3], qvel[va + 4], qvel[va + 5]];
    mv(s.rot, 0, wl, 0, s.w, 0);
    for (let k = 0; k < this.NJ; k++) { s.q[k] = qpos[this.qAdr[k]]; s.qd[k] = qvel[this.qdAdr[k]]; }
    return s;
  }

  write(d, s) {
    const qpos = d.qpos, qvel = d.qvel, ra = this.ra, va = this.va, Rq = quatToMat(s.quat, 0, new Float64Array(9), 0);
    const wl = mtv(Rq, 0, s.w, 0, new Float64Array(3), 0);
    for (let k = 0; k < 3; k++) { qpos[ra + k] = s.pos[k]; qvel[va + k] = s.v[k]; qvel[va + 3 + k] = wl[k]; }
    for (let k = 0; k < 4; k++) qpos[ra + 3 + k] = s.quat[k];
    for (let k = 0; k < this.NJ; k++) { qpos[this.qAdr[k]] = s.q[k]; qvel[this.qdAdr[k]] = s.qd[k]; }
  }

  /** core.Models.qpos: pos | quat | q (76) */
  qpos(s, out = new Float64Array(this.m.nq)) {
    out.set(s.pos, 0);
    if (s.quat) out.set(s.quat, 3); else matToQuat(s.rot, 0, out, 3);
    out.set(s.q, 7);
    return out;
  }

  /** mj_kinematics of a qpos on the scratch data */
  kinematics(qpos) {
    this.dk.qpos.set(qpos);
    this.mj.mj_kinematics(this.m, this.dk);
    return this.dk;
  }

  /** sim_gpu._floor_lift's rule: lowest point of the collision geoms (capsule / sphere / box) of the scratch data */
  lowest(d = this.dk) {
    const gx = d.geom_xpos, gm = d.geom_xmat, size = this.geomSize;
    let low = Infinity;
    for (let i = 0; i < this.geomIds.length; i++) {
      const g = this.geomIds[i], z = gx[3 * g + 2], r0 = gm[9 * g + 6], r1 = gm[9 * g + 7], r2 = gm[9 * g + 8], t = this.geomType[i];
      const sz = [size[3 * i], size[3 * i + 1], size[3 * i + 2]];
      const v = t === 3 ? z - Math.abs(r2) * sz[1] - sz[0] : t === 6 ? z - (Math.abs(r0) * sz[0] + Math.abs(r1) * sz[1] + Math.abs(r2) * sz[2]) : z - sz[0];
      low = Math.min(low, v);
    }
    return low;
  }

  floorLift(s) {
    this.kinematics(this.qpos(s));
    return Math.max(0, -this.lowest());
  }

  /** the hips' line turned forward, BVH (Session._facing; the leash) */
  hipFacing(s) {
    const d = this.kinematics(this.qpos(s)), x = d.xpos, [l, r] = this.hipsLR;
    const ax = x[3 * l] - x[3 * r], ay = x[3 * l + 1] - x[3 * r + 1];
    const f0 = ay, f1 = -ax; // (a x z) for z = (0, 0, 1)
    return [f1, 0, f0];
  }
}

/** bridge.euler_from_mat: intrinsic Tait-Bryan angles of order (i, j, k) into q[o ..] */
function eulerFromMat(R, [i, j, k], q, o) {
  const e = EVEN.has(`${i}${j}${k}`) ? 1 : -1;
  q[o + 1] = Math.asin(Math.min(Math.max(e * R[3 * i + k], -1 + 1e-6), 1 - 1e-6));
  q[o] = Math.atan2(-e * R[3 * j + k], R[3 * k + k]);
  q[o + 2] = Math.atan2(-e * R[3 * i + j], R[3 * i + i]);
}

/** core.place: a state (or K history frames) rotated about z by yawTo - yawFrom around its BVH point xzFrom, then moved to xzTo */
export function place(s, yawFrom, xzFrom, yawTo, xzTo) {
  const a = yawTo - yawFrom, c = Math.cos(a), sn = Math.sin(a);
  const Rz = Float64Array.of(c, -sn, 0, sn, c, 0, 0, 0, 1);
  const n = s.pos.length / 3, out = { ...s, pos: new Float64Array(3 * n), rot: new Float64Array(9 * n), quat: new Float64Array(4 * n) };
  const t = new Float64Array(3);
  for (let f = 0; f < n; f++) {
    t[0] = s.pos[3 * f] - xzFrom[1]; t[1] = s.pos[3 * f + 1] - xzFrom[0]; t[2] = s.pos[3 * f + 2];
    mv(Rz, 0, t, 0, out.pos, 3 * f);
    out.pos[3 * f] += xzTo[1]; out.pos[3 * f + 1] += xzTo[0];
    mm(Rz, 0, s.rot, 9 * f, out.rot, 9 * f);
    matToQuat(out.rot, 9 * f, out.quat, 4 * f);
  }
  for (const k of ['v', 'w']) if (s[k]) out[k] = mv(Rz, 0, s[k], 0, new Float64Array(3), 0);
  return out;
}

// ---------------------------------------------------------------------------------------------------------- runtime
/** one character (core.Character) */
export class Character {
  constructor(mode) {
    if (!CHAR_MODES.includes(mode)) throw new Error(`unknown character ${mode}`);
    this.mode = mode;
    this.histR = this.histRoot = this.prev = this.state = this.ref = null;
    this.data = this.obsHist = this.action = null;
    this.fell = false;
  }
}

/**
 * core.LocoLoop: characters driven by one input stream. plan() every 2 hop control steps (G -> stitched plan -> 60 Hz
 * reference), step(j) every control step. G runs once per character per block (batch 1, the calls in parallel); all
 * characters share the time-aligned noise bank, rolled by hop after every block.
 */
export class LocoLoop {
  constructor(L, infer, modes, { hop = 3, blend = 2, stitch = 'continue', noise, bank = null }) {
    Object.assign(this, { L, infer, hop, blend, stitch, noiseSrc: noise });
    this.prevHop = hop;
    this.chars = modes.map((md) => new Character(md));
    const g = L.meta.g;
    this.Jbank = g.J_bank;
    this.noise = bank ?? noise.init(); // 4 x (J_BANK, 6, K + F); a hand-over keeps the old runtime's bank
    this.t = 0;
    this.timing = { g_ms: 0, plan_ms: 0, step_ms: 0, g_char_ms: [] };
    this.history = true;
    this.blendMax = L.meta.blend_max;
  }

  get B() { return this.chars.length; }

  /** BVH (x, z) of character i's root */
  rootXZ(i) { const p = this.chars[i].state.pos; return [p[1], p[0]]; }

  spawn(i, state, histR, histRoot, prev = null, lift = null) {
    const { L } = this, ch = this.chars[i];
    ch.histR = Float64Array.from(histR); ch.histRoot = Float64Array.from(histRoot); ch.prev = prev; ch.fell = false;
    const s = copyState(state);
    if (!s.quat) s.quat = matToQuat(s.rot, 0, new Float64Array(4), 0);
    s.pos[2] += lift == null ? L.floorLift(s) : lift;
    if (KIN_MODES.has(ch.mode)) {
      ch.data = ch.obsHist = ch.action = null;
      ch.state = s;
      return;
    }
    if (ch.mode === 'physics') {
      if (!ch.data) ch.data = new L.mj.MjData(L.m);
      L.mj.mj_resetData(L.m, ch.data);
      L.write(ch.data, s);
      ch.state = L.read(ch.data);
    } else {
      ch.data = null;
      const quat = quatNormalize(Float64Array.from(s.quat), 0);
      ch.state = { pos: s.pos, rot: quatToMat(quat, 0, new Float64Array(9), 0), quat, q: s.q, v: s.v, w: s.w, qd: s.qd };
    }
    const a0 = L.restAction(s.q), o0 = L.obsClean(ch.state, a0, new Float32Array(L.OBS));
    ch.obsHist = new Float32Array(L.OBS * L.history);
    for (let k = 0; k < L.history; k++) ch.obsHist.set(o0, L.OBS * k);
    ch.action = a0;
  }

  /** the start snippet placed at places[i] = [BVH xz, BVH yaw] for every character (or only i) */
  reset(start, places, i = null) {
    const { L } = this, sxz = [start.state.pos[1], start.state.pos[0]];
    for (const k of i == null ? this.chars.keys() : [i]) {
      const [xz, yaw] = places[k];
      const st = place(start.state, start.yaw, sxz, yaw, xz);
      const h = place(start.hist, start.yaw, sxz, yaw, xz);
      const R = new Float64Array(L.K * 216), root = new Float64Array(L.K * 3), NJ = L.NJ;
      for (let f = 0; f < L.K; f++) L.stateToG(h.pos.subarray(3 * f), h.rot.subarray(9 * f), start.hist.q.subarray(NJ * f), R, 216 * f, root, 3 * f);
      this.spawn(k, st, R, root, null, start.lift);
    }
    if (i == null) this.t = 0;
  }

  // ---- one block
  /** conds[i] = [traj_xz (45,2) relative to the plan's own pivot, traj_q (45,4) wxyz] -> G -> stitched plan -> c.ref */
  async plan(conds) {
    const { L, hop } = this, t0 = performance.now();
    const res = await Promise.all(this.chars.map((c, i) => this.sampleOne(c, conds[i])));
    const tg = performance.now() - t0;
    // roll the bank: plan c reads window columns [c hop, c hop + K + F) of each draw
    const T = L.T, add = this.noiseSrc.next(hop), Jb = this.Jbank;
    this.noise = this.noise.map((old, s) => {
      const nw = new Float32Array(old.length);
      for (let r = 0; r < Jb * 6; r++) {
        nw.set(old.subarray(r * T + hop, (r + 1) * T), r * T);
        nw.set(add[s].subarray(r * hop, (r + 1) * hop), r * T + T - hop);
      }
      return nw;
    });
    const hp = this.prevHop, nRef = hop + Math.floor(L.future / L.stride) + 3;
    for (let i = 0; i < this.B; i++) {
      const c = this.chars[i], { R, root } = res[i].plan;
      if (c.prev && this.blend) { // cross-fade: frame k of the new plan = frame hp + k of the old
        const { R: Rp, root: rp } = c.prev;
        if (this.stitch === 'continue') { R.set(Rp.subarray(216 * hp, 216 * hp + 216), 0); root.set(rp.subarray(3 * hp, 3 * hp + 3), 0); }
        for (let k = 1; k <= this.blend; k++) {
          const wk = k / (this.blend + 1);
          for (let jn = 0; jn < 24; jn++) slerpMat(Rp, 216 * (hp + k) + 9 * jn, R, 216 * k + 9 * jn, wk, R, 216 * k + 9 * jn);
          for (let d = 0; d < 3; d++) root[3 * k + d] = (1 - wk) * rp[3 * (hp + k) + d] + wk * root[3 * k + d];
        }
      }
      c.prev = res[i].plan;
      c.ref = L.planReference(R, root, nRef, L.stride * hop + L.future);
    }
    this.prevHop = hop;
    this.timing.g_ms = tg;
    this.timing.g_char_ms = res.map((r) => r.ms);
    this.timing.plan_ms = performance.now() - t0;
  }

  /** the window as eval_route builds it, featurised (gen_library.canon with theta 0 + featurize), G's sampler, decoded:
   * plan frames 0 .. hop + max(future / 2 + 2, blend_max) (R (n,24,3,3), root (n,3); G frame, world) */
  async sampleOne(c, [txz, tq]) {
    const { L } = this, g = L.meta.g, base = c.mode === 'base', J = base ? g.J_base : g.J;
    const mean = base ? g.base_root_mean : g.root_mean, std = base ? g.base_root_std : g.root_std;
    const K = L.K, F = L.F, T = L.T, hR = c.histR, hr = c.histRoot, px = hr[3 * (K - 1)], pz = hr[3 * (K - 1) + 2];
    const past = new Float32Array(J * 6 * K);
    for (let k = 0; k < K; k++) {
      for (let j = 0; j < 24; j++) for (let f = 0; f < 6; f++) past[(6 * j + f) * K + k] = hR[216 * k + 9 * j + f]; // first two rows
      const r = [hr[3 * k] - px, hr[3 * k + 1], hr[3 * k + 2] - pz];
      for (let d = 0; d < 3; d++) past[(6 * 24 + d) * K + k] = (r[d] - mean[d]) / std[d];
    }
    const tp = new Float32Array(6 * F), tt = new Float32Array(2 * F);
    for (let f = 0; f < F; f++) {
      const qw = tq[4 * f], qy = tq[4 * f + 2], n = Math.hypot(qw, tq[4 * f + 1], qy, tq[4 * f + 3]), w = qw / n, y = qy / n;
      tp[f] = 1 - 2 * y * y; tp[2 * F + f] = 2 * y * w; tp[4 * F + f] = 1; // rows [1-2y^2, 0, 2yw], [0, 1, 0]
      tt[f] = txz[2 * f]; tt[F + f] = txz[2 * f + 1];
    }
    const noise = new Float32Array(4 * J * 6 * T);
    for (let s = 0; s < 4; s++) noise.set(this.noise[s].subarray(0, J * 6 * T), s * J * 6 * T);
    const t0 = performance.now();
    const x = await this.infer.sample(base ? 'base' : 'ours', { past, traj_pose: tp, traj_trans: tt, noise });
    const ms = performance.now() - t0;
    const n = this.hop + Math.max(Math.floor(L.future / L.stride) + 3, this.blendMax + 1);
    const R = new Float64Array(216 * n), root = new Float64Array(3 * n);
    for (let fr = 0; fr < n; fr++) {
      const t = K - 1 + fr;
      for (let j = 0; j < 24; j++) repr6dToMat((k) => x[(6 * j + k) * T + t], R, 216 * fr + 9 * j);
      for (let d = 0; d < 3; d++) root[3 * fr + d] = x[(6 * 24 + d) * T + t] * std[d] + mean[d];
      root[3 * fr] += px; root[3 * fr + 2] += pz;
    }
    return { plan: { R, root, n }, ms, x, cond: { past, traj_pose: tp, traj_trans: tt } };
  }

  /** control step j of the block: physics -> pi tracks reference steps j+1 .. in MuJoCo; world model -> the same pi,
   * the world model's next state; kinematic / base -> the reference at j+1. Every second step appends the 30 fps frame
   * to G's history. */
  async step(j) {
    const { L } = this, t0 = performance.now(), NJ = L.NJ;
    for (const c of this.chars) {
      if (KIN_MODES.has(c.mode)) continue;
      const goal = L.goal(c.state, c.ref, j);
      const a = await this.infer.policy(c.obsHist, goal);
      const aSp = L.setpoint(a, c.ref, j + 1);
      let s1;
      if (c.mode === 'physics') {
        const ctrl = c.data.ctrl;
        for (let i = 0; i < NJ; i++) ctrl[i] = L.scale[i] * aSp[i] + L.q0[i];
        for (let k = 0; k < L.decimation; k++) L.mj.mj_step(L.m, c.data);
        s1 = L.read(c.data);
      } else s1 = await this.wmStep(c.state, aSp);
      const o1 = L.obsClean(s1, a, new Float32Array(L.OBS));
      c.obsHist.copyWithin(0, L.OBS);
      c.obsHist.set(o1, L.OBS * (L.history - 1));
      c.state = s1;
      c.action = a;
      c.lastA = a; c.lastSp = aSp; c.lastGoal = goal;
      c.fell = c.fell || s1.pos[2] < L.fall.lying_z || s1.rot[8] < L.fall.tilt_cos;
    }
    for (const c of this.chars) if (KIN_MODES.has(c.mode)) c.state = L.refState(c.ref, j + 1);
    if (j % L.stride === L.stride - 1 && this.history) {
      for (const c of this.chars) {
        c.histR.copyWithin(0, 216);
        c.histRoot.copyWithin(0, 3);
        const o = 216 * (L.K - 1), oo = 3 * (L.K - 1);
        if (!KIN_MODES.has(c.mode)) L.stateToG(c.state.pos, c.state.rot, c.state.q, c.histR, o, c.histRoot, oo);
        else {
          const f = (j + 1) / L.stride;
          c.histR.set(c.prev.R.subarray(216 * f, 216 * f + 216), o);
          c.histRoot.set(c.prev.root.subarray(3 * f, 3 * f + 3), oo);
        }
      }
    }
    this.t += 1;
    this.timing.step_ms = performance.now() - t0;
  }

  /** core.Models.wm_step: features -> MLP -> apply_delta, quat re-orthonormalised; xi = the nominal foot friction 1 */
  async wmStep(s, aSp) {
    const { L } = this, x = new Float32Array(L.meta.wm.feat + L.NJ + 1);
    const o = L.features(s, x);
    x.set(aSp, o);
    x[o + L.NJ] = L.meta.wm.xi;
    const d = await this.infer.wm(x);
    return L.applyDelta(s, d);
  }
}

// ---------------------------------------------------------------------------------------------------------- noise
/** seeded standard normals (xoshiro128** + Box-Muller): the page's bank draws */
export function normalSource(seed = 0, J = 26, T = 55) {
  let a = 0x9e3779b9 ^ seed, b = 0x243f6a88, c = 0xb7e15162, d = 0x12345678 + seed;
  const u32 = () => {
    const t = b << 9, r = Math.imul(rotl(Math.imul(b, 5), 7), 9) >>> 0;
    c ^= a; d ^= b; b ^= c; a ^= d; c ^= t; d = rotl(d, 11);
    return r;
  };
  for (let k = 0; k < 16; k++) u32();
  let spare = null;
  const randn = () => {
    if (spare !== null) { const s = spare; spare = null; return s; }
    const u = (u32() + 1) / 4294967297, v = u32() / 4294967296, r = Math.sqrt(-2 * Math.log(u));
    spare = r * Math.sin(2 * Math.PI * v);
    return r * Math.cos(2 * Math.PI * v);
  };
  const fill = (n) => { const o = new Float32Array(n); for (let i = 0; i < n; i++) o[i] = randn(); return o; };
  return { init: () => [0, 1, 2, 3].map(() => fill(J * 6 * T)), next: (hop) => [0, 1, 2, 3].map(() => fill(J * 6 * hop)) };
}
const rotl = (x, k) => ((x << k) | (x >>> (32 - k))) >>> 0;

/** the recorded draws of a Python run (test/vectors): noise0 (4,J,6,T), then per block (4,J,6,hop) */
export function recordedSource(noise0, draws, J, T, hop) {
  let b = 0;
  const per = 4 * J * 6 * hop;
  return {
    init: () => [0, 1, 2, 3].map((s) => noise0.slice(s * J * 6 * T, (s + 1) * J * 6 * T)),
    next: (h) => {
      if (h !== hop) throw new Error('recorded noise: hop changed');
      const o = per * b++;
      return [0, 1, 2, 3].map((s) => draws.slice(o + s * J * 6 * h, o + (s + 1) * J * 6 * h));
    },
  };
}
