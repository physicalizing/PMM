// The tracker pi in MuJoCo, one character: reset, step, state IO and the pieces of the tracking MDP (observation, goal,
// setpoint, rest action); the policy network runs in onnxruntime-web (policy.onnx: normalizers inside).
//
//   ref = tracker.reference(timeline)        // 60 Hz qpos timeline (T * 73) -> the reference with velocities
//   tracker.reset(ref, 0)                     // onto step 0: lifted out of the floor, rest action, a fresh history
//   await tracker.step(ref, t)                // pi toward ref[t+1 .. t+10], 4 physics steps -> {fall, bad}
//
// The model (soma.mjb) carries the simulation options (timestep 1/240, Newton, ...).
// pi's inputs are built in double precision and handed over as float32 (torch builds them in float32: the two agree to
// ~1e-7 relative). Falls (pelvis below 0.25 m or its up axis tipped under 0.4, while the reference is
// neither within +-15 steps) are reported; the demo keeps the fallen character running (no reset). A world MuJoCo flags
// as unstable or a non-finite state is reset onto the reference. MuJoCo resets an unstable world itself
// (mjWARN_BADQPOS / BADQVEL / BADQACC: mj_resetData, so d.time goes back to 0); that is detected from d.time, which
// avoids reading d.warning (an embind vector of handles) every step.

import { matToQuat, mtv, quatNormalize, quatToMat, fp16Round, mulT } from './rot.mjs';

const NQ = 73, NJ = 66;

export class Tracker {
  constructor(mj, ort, m, session, meta) {
    const t = meta.task;
    Object.assign(this, { mj, ort, m, session });
    this.d = new mj.MjData(m);
    this.dk = new mj.MjData(m); // scratch: kinematics of reference frames (floor lift)
    this.H = t.history; this.F = t.future; this.dt = t.dt; this.dec = t.decimation;
    this.obsDim = t.obs_dim; this.goalDim = t.goal_dim; this.na = t.na;
    this.scale = Float64Array.from(t.action_scale);
    this.legs = t.legs;
    this.spLo = Float64Array.from(t.jnt_range, (r, i) => r[0] / this.scale[i]);
    this.spHi = Float64Array.from(t.jnt_range, (r, i) => r[1] / this.scale[i]);
    this.lyingZ = t.lying_z; this.tiltCos = t.tilt_cos; this.pad = t.fall_pad; this.up = t.up_axis;
    // collision geoms of the ragdoll (every geom on a body > 0), for the floor lift
    const gb = m.geom_bodyid, gt = m.geom_type, gs = m.geom_size;
    this.geoms = [];
    for (let g = 0; g < m.ngeom; g++) if (gb[g] > 0) this.geoms.push({ g, type: gt[g], size: [gs[3 * g], gs[3 * g + 1], gs[3 * g + 2]] });
    this.obsHist = new Float32Array(this.H * this.obsDim);
    this.goal = new Float32Array(this.goalDim);
    this.prevAction = new Float64Array(this.na);
    this.s = null; // the current state {pos, rot, q, v, w, qd} (doubles)
    this.feeds = { obs: new ort.Tensor('float32', this.obsHist, [1, this.H * this.obsDim]), goal: new ort.Tensor('float32', this.goal, [1, this.goalDim]) };
  }

  /** (T * 73) timeline -> pos, rot, quat, q, v, w, qd over T + F steps (central differences,
   * one-sided at the ends; past the end the last frame is held with its velocities) */
  reference(tl) {
    const T = tl.length / NQ, F = this.F, n = T + F, dt = this.dt;
    const r = { T, pos: new Float64Array(n * 3), rot: new Float64Array(n * 9), quat: new Float64Array(n * 4), q: new Float64Array(n * NJ),
      v: new Float64Array(n * 3), w: new Float64Array(n * 3), qd: new Float64Array(n * NJ) };
    for (let t = 0; t < T; t++) {
      const o = t * NQ;
      for (let c = 0; c < 3; c++) r.pos[3 * t + c] = tl[o + c];
      quatNormalize(tl, r.quat, o + 3, 4 * t);
      quatToMat(r.quat, r.rot, 4 * t, 9 * t);
      for (let c = 0; c < NJ; c++) r.q[NJ * t + c] = tl[o + 7 + c];
    }
    const M = new Float64Array(9), wv = new Float64Array(3), Rt = new Float64Array(9);
    for (let t = 0; t < T; t++) {
      const a = Math.max(t - 1, 0), b = Math.min(t + 1, T - 1), k = 1 / ((b - a) * dt);
      for (let c = 0; c < 3; c++) r.v[3 * t + c] = (r.pos[3 * b + c] - r.pos[3 * a + c]) * k;
      for (let c = 0; c < NJ; c++) r.qd[NJ * t + c] = (r.q[NJ * b + c] - r.q[NJ * a + c]) * k;
      // log(R_b R_a^T)
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) Rt[3 * i + j] = r.rot[9 * a + 3 * j + i];
      mulRot(r.rot, 9 * b, Rt, M);
      axisAngle(M, wv);
      for (let c = 0; c < 3; c++) r.w[3 * t + c] = wv[c] * k;
    }
    for (let t = T; t < n; t++) for (const [key, w] of [['pos', 3], ['rot', 9], ['quat', 4], ['q', NJ], ['v', 3], ['w', 3], ['qd', NJ]]) r[key].copyWithin(w * t, w * (T - 1), w * T);
    // the reference lying / tipped within +-pad steps 
    const down = new Uint8Array(T), dn = new Uint8Array(T);
    for (let t = 0; t < T; t++) down[t] = r.pos[3 * t + 2] < this.lyingZ || r.rot[9 * t + 6 + this.up] < this.tiltCos ? 1 : 0;
    for (let t = 0; t < T; t++) for (let u = Math.max(0, t - this.pad); u <= Math.min(T - 1, t + this.pad); u++) if (down[u]) { dn[t] = 1; break; }
    r.down = dn;
    return r;
  }

  /** Ragdoll.floor_lift: m to raise a pose so that no collision geom is below z = 0 (rounded to float16 as there) */
  floorLift(qpos, o = 0) {
    const { mj, m, dk } = this;
    dk.qpos.set(qpos.subarray(o, o + NQ));
    mj.mj_kinematics(m, dk);
    const xp = dk.geom_xpos, xm = dk.geom_xmat;
    let low = Infinity;
    for (const { g, type, size } of this.geoms) {
      const cz = xp[3 * g + 2], z0 = xm[9 * g + 6], z1 = xm[9 * g + 7], z2 = xm[9 * g + 8];
      const l = type === 3 ? cz - Math.abs(z2) * size[1] - size[0] : type === 6 ? cz - (Math.abs(z0) * size[0] + Math.abs(z1) * size[1] + Math.abs(z2) * size[2]) : cz - size[0];
      low = Math.min(low, l);
    }
    return fp16Round(Math.fround(Math.max(0, -low)));
  }

  /** onto reference step t */
  reset(ref, t) {
    const { mj, m, d } = this;
    mj.mj_resetData(m, d);
    const qpos = new Float64Array(NQ), qvel = new Float64Array(m.nv), R = ref.rot.subarray(9 * t, 9 * t + 9);
    for (let c = 0; c < 3; c++) qpos[c] = ref.pos[3 * t + c];
    for (let c = 0; c < 4; c++) qpos[3 + c] = ref.quat[4 * t + c];
    for (let c = 0; c < NJ; c++) qpos[7 + c] = ref.q[NJ * t + c];
    qpos[2] += this.floorLift(qpos);
    for (let c = 0; c < 3; c++) qvel[c] = ref.v[3 * t + c];
    mtv(R, ref.w, qvel, 0, 3 * t, 3); // free joint: angular velocity in the body frame
    for (let c = 0; c < NJ; c++) qvel[6 + c] = ref.qd[NJ * t + c];
    d.qpos.set(qpos);
    d.qvel.set(qvel);
    this.s = this.readState();
    // the rest action: the legs' absolute value, 0 residual elsewhere; the history = obs_clean(s, prev) repeated
    for (let j = 0; j < NJ; j++) this.prevAction[j] = this.legs[j] ? ref.q[NJ * t + j] / this.scale[j] : 0;
    const ob = this.obs(this.s, this.prevAction);
    for (let h = 0; h < this.H; h++) this.obsHist.set(ob, h * this.obsDim);
  }

  /** state of d (rot from the normalized quaternion, w in the world frame) */
  readState() {
    const qp = this.d.qpos, qv = this.d.qvel;
    const pos = Float64Array.of(qp[0], qp[1], qp[2]), quat = quatNormalize(Float64Array.of(qp[3], qp[4], qp[5], qp[6]));
    const rot = quatToMat(quat), w = new Float64Array(3);
    const wl = Float64Array.of(qv[3], qv[4], qv[5]);
    w[0] = rot[0] * wl[0] + rot[1] * wl[1] + rot[2] * wl[2];
    w[1] = rot[3] * wl[0] + rot[4] * wl[1] + rot[5] * wl[2];
    w[2] = rot[6] * wl[0] + rot[7] * wl[1] + rot[8] * wl[2];
    return { pos, quat, rot, q: Float64Array.from(qp.subarray(7, NQ)), v: Float64Array.of(qv[0], qv[1], qv[2]), w, qd: Float64Array.from(qv.subarray(6, 6 + NJ)), wl };
  }

  /** task.obs_clean: q - q0 | qd | gyro (R^T w) | gravity (R^T (0,0,-1)) | the previous action */
  obs(s, a) {
    const o = new Float32Array(this.obsDim), R = s.rot;
    o.set(s.q, 0);
    o.set(s.qd, NJ);
    const g = mtv(R, s.w);
    o[2 * NJ] = g[0]; o[2 * NJ + 1] = g[1]; o[2 * NJ + 2] = g[2];
    o[2 * NJ + 3] = -R[6]; o[2 * NJ + 4] = -R[7]; o[2 * NJ + 5] = -R[8];
    o.set(a, 2 * NJ + 6);
    return o;
  }

  /** task.goal on ref[t0 .. t0 + F): per frame R^T dp | 6D of R^T R_ref (first two columns) | q | qd | R_ref^T v | R_ref^T w */
  goalAt(s, ref, t0) {
    const g = this.goal, R = s.rot, M = new Float64Array(9), tmp = new Float64Array(3), d = new Float64Array(3);
    let o = 0;
    for (let f = 0; f < this.F; f++) {
      const t = t0 + f;
      for (let c = 0; c < 3; c++) d[c] = ref.pos[3 * t + c] - s.pos[c];
      mtv(R, d, tmp);
      g[o++] = tmp[0]; g[o++] = tmp[1]; g[o++] = tmp[2];
      mulT(R, ref.rot, M, 0, 9 * t);
      g[o++] = M[0]; g[o++] = M[3]; g[o++] = M[6]; g[o++] = M[1]; g[o++] = M[4]; g[o++] = M[7];
      for (let c = 0; c < NJ; c++) g[o++] = ref.q[NJ * t + c];
      for (let c = 0; c < NJ; c++) g[o++] = ref.qd[NJ * t + c];
      mtv(ref.rot, ref.v, tmp, 9 * t, 3 * t);
      g[o++] = tmp[0]; g[o++] = tmp[1]; g[o++] = tmp[2];
      mtv(ref.rot, ref.w, tmp, 9 * t, 3 * t);
      g[o++] = tmp[0]; g[o++] = tmp[1]; g[o++] = tmp[2];
    }
    return g;
  }

  /** one 60 Hz control step toward ref[t+1 ..]: -> {fall, bad, action} */
  async step(ref, t) {
    const { mj, m, d } = this, s = this.s;
    this.goalAt(s, ref, t + 1);
    const out = await this.session.run(this.feeds);
    const a = out.action.data;
    const ctrl = d.ctrl;
    for (let j = 0; j < NJ; j++) {
      const raw = a[j] + (this.legs[j] ? 0 : ref.q[NJ * (t + 1) + j] / this.scale[j]);
      ctrl[j] = this.scale[j] * Math.min(Math.max(raw, this.spLo[j]), this.spHi[j]);
    }
    const t0 = d.time;
    for (let k = 0; k < this.dec; k++) mj.mj_step(m, d);
    const s1 = this.readState();
    const finite = [s1.pos, s1.quat, s1.q, s1.v, s1.wl, s1.qd].every((x) => x.every(Number.isFinite));
    const bad = d.time < t0 + 0.5 * this.dt || !finite;
    this.obsHist.copyWithin(0, this.obsDim);
    this.obsHist.set(this.obs(s1, a), (this.H - 1) * this.obsDim);
    this.s = s1;
    const down = s1.pos[2] < this.lyingZ || s1.rot[6 + this.up] < this.tiltCos;
    const fall = (down && !ref.down[t + 1]) || bad;
    if (bad) this.reset(ref, t + 1);
    return { fall, bad, action: a };
  }

  /** the current qpos (pos, mat_to_quat(rot), q) */
  qpos(out = new Float64Array(NQ), o = 0) {
    const s = this.s;
    out.set(s.pos, o);
    matToQuat(s.rot, out, 0, o + 3);
    out.set(s.q, o + 7);
    return out;
  }
}

function mulRot(A, ao, B, out) {
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) out[3 * i + j] = A[ao + 3 * i] * B[j] + A[ao + 3 * i + 1] * B[3 + j] + A[ao + 3 * i + 2] * B[6 + j];
}

function axisAngle(R, out) {
  const tr = R[0] + R[4] + R[8];
  const c = Math.min(Math.max((tr - 1) / 2, -1 + 1e-6), 1 - 1e-6), th = Math.acos(c), s = Math.sin(th);
  const k = th < 1e-3 ? 0.5 + (th * th) / 12 : th / (2 * Math.max(s, 1e-6));
  out[0] = (R[7] - R[5]) * k; out[1] = (R[2] - R[6]) * k; out[2] = (R[3] - R[1]) * k;
}
