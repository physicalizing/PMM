// Ours in physics: G (a Geno PFNN, run as the PFNN runtime of rt.mjs) plans, the tracker pi trained with it executes in
// MuJoCo on the map's hfield, composed as in the paper's evaluation, for one character:
//
//   start / respawn  library frame f0 (start.bin: the first walking start of the evaluation's rule, seed 0) rotated to
//                    the yaw and moved to the point, lowered / lifted onto MuJoCo's surface (a signed lift),
//                    a fresh observation history (rest action); the runtime from f0's PFNN labels (start_state: the
//                    clip's trajectory window, gaits, phase, velocity, facing) and the simulated body as its joints
//   every 6 steps    the runtime state kept from the last plan is translated so its current root sits on the
//                    simulated Hips (heights re-read), takes the simulated body (cm, BVH) as joints and the body one
//                    step earlier for their velocity, and rolls out 6 + 10 + 1 frames under the joystick; the state after
//                    6 frames is kept; 'fk' readout (local rotations, root = predicted Hips); frame 0 = the simulated
//                    state, or after the first plan the previous plan's frame 6 with 4 frames cross-faded; Bridge's 60 Hz
//                    reference (plan_reference at fps 60)
//   every step       pi(observation history, goal of reference steps j+1 .. j+10, 13 x 7 scan of the lattice), the
//                    setpoint around reference step j+1, 4 physics steps (1/240 s); fall: root < 0.25 m above the
//                    hfield grid's bilinear ground, pelvis tilted past cos 0.4, or a non-finite state (the evaluation's
//                    rule, the default); the page passes fallRule = PAGE_FALL (../../terrain/core.mjs):
//                    root < 0.15 m or past cos 0.2, held 0.5 s before it counts (non-finite at once)
//
// The evaluation commands the runtime from its route (the route's next rows for each rollout frame); the page holds the
// live joystick over a block's rollout (`cmd(k)` = the same command for every k). pi runs through `policy(obs, goal,
// scan) -> Promise<a>` (ONNX).
//
//   const ph = new PhysOurs({ L, lat, net, policy, start });
//   ph.spawn([x, y], yaw);              // MuJoCo xy, BVH yaw (0 = +Z)
//   await ph.step(cmd);                 // one 60 Hz control step (plans first at a block boundary)

import { TerrainLoco } from '../../terrain/core.mjs';
import { slerpMat, matToQuat, mv, mm } from '../../loco/math.mjs';
import { newState, cloneState, commandJoystick, networkStep, postRender, readoutLocal, rotyApply, HALF, LENGTH, W } from './rt.mjs';

const f = Math.fround;
export const NSTEP = 6, FUTURE = 10, NSEQ = NSTEP + FUTURE + 1, BLEND = 4; // 60 Hz frames: hop 3 x STRIDE 2, blend 2 x 2
const H = HALF;

/** core.Loco on the hfield with Bridge's 60 Hz plan_reference (the evaluation's fps=60: plan frame = control step) */
export class PhysLoco extends TerrainLoco {
  planReference60(R, root, n, nSteps) {
    const NJ = this.NJ, P = new Float64Array(3 * n), Rt = new Float64Array(9 * n), Qp = new Float64Array(NJ * n);
    for (let k = 0; k < n; k++) this.gToState(R, 216 * k, root, 3 * k, P.subarray(3 * k), Rt.subarray(9 * k), Qp.subarray(NJ * k));
    const ns = nSteps + 2, Ps = new Float64Array(3 * ns), Qs = new Float64Array(NJ * ns), Rs = new Float64Array(9 * ns);
    for (let s = 0; s < ns; s++) {
      const i0 = Math.min(s, n - 2), a = s - i0;
      for (let k = 0; k < 3; k++) Ps[3 * s + k] = P[3 * i0 + k] + a * (P[3 * i0 + 3 + k] - P[3 * i0 + k]);
      for (let k = 0; k < NJ; k++) Qs[NJ * s + k] = Qp[NJ * i0 + k] + a * (Qp[NJ * (i0 + 1) + k] - Qp[NJ * i0 + k]);
      slerpMat(Rt, 9 * i0, Rt, 9 * (i0 + 1), a, Rs, 9 * s);
    }
    return this.velocities(Ps, Qs, Rs, nSteps + 1);
  }

  /** the reference dict of steps 0 .. N-1 from positions / hinges / rotations of N + 1 steps (plan_reference's tail) */
  velocities(Ps, Qs, Rs, N) {
    const NJ = this.NJ, dt = 1 / 60, ref = { n: N, pos: Ps.slice(0, 3 * N), rot: Rs.slice(0, 9 * N), quat: new Float64Array(4 * N), q: Qs.slice(0, NJ * N),
      v: new Float64Array(3 * N), w: new Float64Array(3 * N), qd: new Float64Array(NJ * N) };
    const D = new Float64Array(9), aa = new Float64Array(3);
    for (let s = 0; s < N; s++) {
      const [lo, hi, h] = s === 0 ? [0, 1, dt] : [s - 1, s + 1, 2 * dt];
      for (let k = 0; k < 3; k++) ref.v[3 * s + k] = (Ps[3 * hi + k] - Ps[3 * lo + k]) / h;
      for (let k = 0; k < NJ; k++) ref.qd[NJ * s + k] = (Qs[NJ * hi + k] - Qs[NJ * lo + k]) / h;
      for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) D[3 * i + j] = Rs[9 * hi + 3 * i] * Rs[9 * lo + 3 * j] + Rs[9 * hi + 3 * i + 1] * Rs[9 * lo + 3 * j + 1] + Rs[9 * hi + 3 * i + 2] * Rs[9 * lo + 3 * j + 2];
      logMap(D, aa);
      for (let k = 0; k < 3; k++) ref.w[3 * s + k] = aa[k] / h;
      matToQuat(ref.rot, 9 * s, ref.quat, 4 * s);
    }
    return ref;
  }
}

/** rotations.mat_to_axis_angle (loco/math.mjs's, local copy for the hot loop) */
function logMap(R, v) {
  const tr = R[0] + R[4] + R[8], c = Math.min(Math.max((tr - 1) / 2, -1 + 1e-6), 1 - 1e-6), th = Math.acos(c), s = Math.sin(th);
  const k = th < 1e-3 ? 0.5 + (th * th) / 12 : th / (2 * Math.max(s, 1e-6));
  v[0] = (R[7] - R[5]) * k; v[1] = (R[2] - R[6]) * k; v[2] = (R[3] - R[1]) * k;
}

/** the start bundle (start.bin, read with core.readBundle) -> per-start objects */
export function startsOf(b) {
  const n = b.f0.length, out = [], sub = (k, i) => { const a = b[k], m = a.length / n; return a.subarray(i * m, (i + 1) * m); };
  for (let i = 0; i < n; i++) {
    const fr = (p) => ({ pos: sub(`${p}_pos`, i), rot: sub(`${p}_rot`, i), quat: sub(`${p}_quat`, i), q: sub(`${p}_q`, i), v: sub(`${p}_v`, i), w: sub(`${p}_w`, i), qd: sub(`${p}_qd`, i) });
    out.push({ f0: b.f0[i], yaw_f: sub('yaw_f', i)[0], phase: sub('phase', i)[0], vel: sub('vel', i), fwd0: sub('fwd0', i), disp: sub('win_disp', i),
      fwd: sub('win_fwd', i), gait: sub('win_gait', i), ref0: fr('ref0'), prev: fr('prev'), cont: fr('cont'), offsets: b.offsets, parents: b.parents });
  }
  return out;
}

export class PhysOurs {
  /**
   * L: PhysLoco (the map's model, its physics HeightGrid as L.grid); lat: the lattice HeightGrid (G's heights, pi's
   * scan; its lookup box = the physics grid's); net: pfnn.mjs Net; policy(obs, goal, scan) -> Promise<Float32Array>;
   * start: one entry of startsOf(); tune: the runtime parameters of G's rollouts (../control.mjs runtimeOf; null = the
   * evaluation's, bit for bit; settable live, applies from the next plan)
   */
  constructor({ L, lat, net, policy, start, tune = null, fallRule = null }) {
    Object.assign(this, { L, lat, net, policy, start, tune });
    this.J = net.njoints;
    this.parents = Array.from(start.parents);
    this.data = new L.mj.MjData(L.m);
    this.obsHist = new Float32Array(L.OBS * L.history);
    this.j = 0; // control step inside the block (0 = plan first)
    this.falls = 0;
    this.fell = false;
    this.fallRule = fallRule;
    this.downFor = 0; // the page rule: control steps the looser condition has held
    this.downSteps = 0; // control steps under the evaluation's condition (the page's statistics)
    this.timing = { g: 0, plan: 0, pi: 0, sim: 0 };
    this.hfn = (x, z) => f(lat.height(f(z / 100.0), f(x / 100.0)) * 100.0); // PFNN-world cm -> the lattice (MuJoCo x = z)
    this._R = new Float64Array(216); this._root = new Float64Array(3);
  }

  /** body_cm: the state's 24 joints through Bridge + Geno's FK with the library offsets, cm, BVH (PFNN world) */
  bodyCm(s, out = new Float32Array(3 * this.J)) {
    const R = this._R, r = this._root, off = this.start.offsets, par = this.parents, J = this.J;
    this.L.stateToG(s.pos, s.rot, s.q, R, 0, r, 0);
    const G = new Float64Array(9 * J), P = new Float64Array(3 * J), t = new Float64Array(3);
    G.set(R.subarray(0, 9)); P[0] = r[0]; P[1] = r[1]; P[2] = r[2];
    for (let j = 1; j < J; j++) {
      const q = par[j];
      mv(G, 9 * q, off, 3 * j, t, 0);
      for (let k = 0; k < 3; k++) P[3 * j + k] = P[3 * q + k] + t[k];
      mm(G, 9 * q, R, 9 * j, G, 9 * j);
    }
    for (let i = 0; i < 3 * J; i++) out[i] = f(P[i] * 100.0);
    return out;
  }

  /** moved(): a library frame rotated by yaw dy about z around p0, then moved to p1 (float32 like the evaluation) */
  moved(fr, dy, p0, p1, k = 0) {
    const c = f(Math.cos(dy)), s = f(Math.sin(dy)), Rz = [c, f(-s), 0, s, c, 0, 0, 0, 1];
    const g3 = (a) => [a[3 * k], a[3 * k + 1], a[3 * k + 2]], rot9 = fr.rot.subarray(9 * k, 9 * k + 9);
    const d = g3(fr.pos).map((x, i) => f(x - p0[i]));
    const pos = [0, 1, 2].map((i) => f(f(Rz[3 * i] * d[0] + Rz[3 * i + 1] * d[1] + Rz[3 * i + 2] * d[2]) + p1[i]));
    const rot = new Float64Array(9);
    for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) rot[3 * i + j] = f(Rz[3 * i] * rot9[j] + Rz[3 * i + 1] * rot9[3 + j] + Rz[3 * i + 2] * rot9[6 + j]);
    const turn = (a) => { const x = g3(a); return Float64Array.from([0, 1, 2], (i) => f(Rz[3 * i] * x[0] + Rz[3 * i + 1] * x[1] + Rz[3 * i + 2] * x[2])); };
    const NJ = this.L.NJ, out = { pos: Float64Array.from(pos), rot, quat: matToQuat(rot, 0, new Float64Array(4), 0), q: Float64Array.from(fr.q.subarray(NJ * k, NJ * k + NJ)) };
    if (fr.v) { out.v = turn(fr.v); out.w = turn(fr.w); out.qd = Float64Array.from(fr.qd.subarray(NJ * k, NJ * k + NJ)); }
    return out;
  }

  /**
   * the evaluation's start (j null) / respawn (mid-block at control step j: the rest of the block tracks the library
   * clip's continuation): f0 at MuJoCo xy, facing BVH yaw `yaw`
   */
  spawn(xy, yaw, j = null) {
    const { L, start } = this, NJ = L.NJ, dy = f(f(yaw) - start.yaw_f);
    const p0 = Array.from(start.ref0.pos), p1 = [f(xy[0]), f(xy[1]), p0[2]];
    const fr = this.moved(start.ref0, dy, p0, p1);
    // reset: mj_resetData, the pose moved vertically onto MuJoCo's surface (signed), state, the rest action's history
    L.mj.mj_resetData(L.m, this.data);
    const s = { ...fr };
    s.pos = Float64Array.from(fr.pos);
    s.pos[2] += L.surfaceShift(s);
    L.write(this.data, s);
    this.state = L.read(this.data);
    const a0 = L.restAction(fr.q), o0 = L.obsClean(this.state, a0, new Float32Array(L.OBS));
    for (let k = 0; k < L.history; k++) this.obsHist.set(o0, L.OBS * k);
    this.action = a0;
    const dz = f(f(this.state.pos[2]) - fr.pos[2]);
    // the runtime from f0's labels, the simulated body as its joints
    const jp = this.bodyCm(this.state), pv = this.moved(start.prev, dy, p0, p1);
    pv.pos[2] = f(pv.pos[2] + dz);
    const jpp = this.bodyCm(pv);
    this.pst = this.startState(dy, jp, jpp);
    this.sPrev = jpp;
    this.fresh = true;
    this.fell = false;
    this.downFor = 0;
    if (j == null) { this.j = 0; this.ref = null; this.prev = null; return; }
    // the rest of the current block: the clip's continuation (moved, lifted) as the reference
    for (let k = 0; k < this.ref.n - (j + 1); k++) {
      const c = this.moved(start.cont, dy, p0, p1, k), t = j + 1 + k;
      c.pos[2] = f(c.pos[2] + dz);
      this.ref.pos.set(c.pos, 3 * t); this.ref.rot.set(c.rot, 9 * t); this.ref.quat.set(c.quat, 4 * t); this.ref.q.set(c.q, NJ * t);
      this.ref.v.set(c.v, 3 * t); this.ref.w.set(c.w, 3 * t); this.ref.qd.set(c.qd, NJ * t);
    }
  }

  /** start_state: the runtime of f0 rotated by dy, root at the body's Hips (jp cm), joints jp, velocities jp - jpPrev */
  startState(dy, jp, jpPrev) {
    const { start, J, hfn } = this, st = newState(J), v = new Float32Array(3);
    let th = 0;
    for (let i = 0; i < LENGTH; i++) {
      rotyApply(dy, start.disp[3 * i], start.disp[3 * i + 1], start.disp[3 * i + 2], v);
      const x = f(jp[0] + v[0]), z = f(jp[2] + v[2]), y = hfn(x, z);
      st.tpos[3 * i] = x; st.tpos[3 * i + 1] = y; st.tpos[3 * i + 2] = z;
      rotyApply(dy, start.fwd[3 * i], start.fwd[3 * i + 1], start.fwd[3 * i + 2], st.tdir, 3 * i);
      for (let c = 0; c < 6; c++) st.gait[6 * i + c] = start.gait[6 * i + c];
    }
    for (let k = 0; k < W; k++) th = f(th + st.tpos[30 * k + 1]);
    st.theight.fill(f(th / W));
    st.phase = start.phase;
    rotyApply(dy, start.vel[0], start.vel[1], start.vel[2], v);
    st.target_vel.set([v[0], 0, v[2]]);
    rotyApply(dy, start.fwd0[0], start.fwd0[1], start.fwd0[2], st.target_dir);
    st.jpos.set(jp);
    for (let i = 0; i < 3 * J; i++) st.jvel[i] = f(jp[i] - jpPrev[i]);
    return st;
  }

  /** the block's plan: re-anchor, roll out NSEQ frames under cmd(k) -> {axes, cam}, stitch, the 60 Hz reference */
  plan(cmd) {
    const { L, J } = this, t0 = performance.now(), n = NSEQ + 1;
    const R = new Float64Array(216 * n), root = new Float64Array(3 * n);
    L.stateToG(this.state.pos, this.state.rot, this.state.q, R, 0, root, 0);
    for (let k = 0; k < 216; k++) R[k] = f(R[k]);
    for (let k = 0; k < 3; k++) root[k] = f(root[k]);
    const st = cloneState(this.pst);
    // translated onto the simulated Hips, heights re-read; joints = the simulated body, velocities from one step back
    const jp = this.bodyCm(this.state), dx = f(jp[0] - st.tpos[3 * (H - 1)]), dz = f(jp[2] - st.tpos[3 * (H - 1) + 2]);
    for (let i = 0; i < LENGTH; i++) {
      const x = f(st.tpos[3 * i] + dx), z = f(st.tpos[3 * i + 2] + dz);
      st.tpos[3 * i] = x; st.tpos[3 * i + 1] = this.hfn(x, z); st.tpos[3 * i + 2] = z;
    }
    let th = 0;
    for (let k = 0; k < W; k++) th = f(th + st.tpos[30 * k + 1]);
    st.theight[H - 1] = f(th / W);
    st.jpos.set(jp);
    for (let i = 0; i < 3 * J; i++) st.jvel[i] = f(jp[i] - this.sPrev[i]);
    this.anchored = cloneState(st);
    let hop = null;
    const tg = performance.now();
    this.trace = this.record ? [] : null;
    for (let k = 0; k < NSEQ; k++) {
      const { axes, cam } = cmd(k);
      commandJoystick(st, axes, cam, this.tune);
      const { X, Yp, rot, pos } = networkStep(st, this.net, this.hfn);
      postRender(st, Yp, this.tune);
      const r = readoutLocal(rot, pos, this.parents);
      for (let i = 0; i < 216; i++) R[216 * (k + 1) + i] = r.R[i];
      root.set(r.root, 3 * (k + 1));
      if (this.trace) this.trace.push({ X, Yp, R: r.R, root: r.root });
      if (k === NSTEP - 1) hop = cloneState(st);
    }
    this.timing.g = performance.now() - tg;
    this.pst = hop;
    this.rollout = { R: R.slice(), root: root.slice() };
    if (this.prev && !this.fresh) { // P4's stitch: frame 0 = the previous plan at the hop, BLEND frames cross-faded
      const { R: Rp, root: rp } = this.prev;
      R.set(Rp.subarray(216 * NSTEP, 216 * NSTEP + 216), 0);
      root.set(rp.subarray(3 * NSTEP, 3 * NSTEP + 3), 0);
      for (let k = 1; k <= BLEND; k++) {
        const wk = k / (BLEND + 1);
        for (let jn = 0; jn < 24; jn++) slerpMat(Rp, 216 * (NSTEP + k) + 9 * jn, R, 216 * k + 9 * jn, wk, R, 216 * k + 9 * jn);
        for (let d = 0; d < 3; d++) root[3 * k + d] = (1 - wk) * rp[3 * (NSTEP + k) + d] + wk * root[3 * k + d];
      }
    }
    this.prev = { R, root };
    this.fresh = false;
    this.ref = L.planReference60(R, root, n, NSTEP + FUTURE);
    this.timing.plan = performance.now() - t0;
  }

  /** one control step: plan at the block's start, then pi and 4 physics steps; returns true on a fall */
  async step(cmd) {
    const { L } = this, j = this.j;
    if (j === 0) this.plan(cmd);
    this.sPrev = this.bodyCm(this.state);
    const s = this.state, t0 = performance.now();
    const { scan } = this.lat.scan(s.pos, s.rot);
    const goal = L.goal(s, this.ref, j);
    const a = await this.policy(this.obsHist, goal, scan);
    const t1 = performance.now();
    const aSp = L.setpoint(a, this.ref, j + 1), ctrl = this.data.ctrl;
    for (let i = 0; i < L.NJ; i++) ctrl[i] = L.scale[i] * aSp[i] + L.q0[i];
    for (let k = 0; k < L.decimation; k++) L.mj.mj_step(L.m, this.data);
    const s1 = L.read(this.data);
    this.obsHist.copyWithin(0, L.OBS);
    L.obsClean(s1, a, this.obsHist.subarray(L.OBS * (L.history - 1)));
    this.last = this.record ? { scan, goal, obs: null, a, aSp } : null;
    this.state = s1;
    this.action = a;
    this.timing.pi = t1 - t0;
    this.timing.sim = performance.now() - t1;
    const bad = !(Number.isFinite(s1.pos[0]) && Number.isFinite(s1.pos[1]) && Number.isFinite(s1.pos[2]) && Number.isFinite(s1.rot[8]) && Number.isFinite(s1.q[0]));
    const hz = s1.pos[2] - L.grid.height(s1.pos[0], s1.pos[1]);
    const down = bad || hz < L.fall.lying_z || s1.rot[8] < L.fall.tilt_cos; // the evaluation's rule
    this.downSteps += down ? 1 : 0;
    let fell = down;
    if (this.fallRule && !bad) { // the page rule: looser, debounced
      const r = this.fallRule;
      this.downFor = hz < r.lying_z || s1.rot[8] < r.tilt_cos ? this.downFor + 1 : 0;
      fell = this.downFor >= Math.round(r.hold * 60);
    }
    this.j = (j + 1) % NSTEP;
    if (fell && !this.fell) this.falls++;
    this.fell = this.fell || fell;
    return fell;
  }

  /** MuJoCo qpos of the simulated state (pos | quat | q) */
  qpos(out) { return this.L.qpos(this.state, out); }

  /** the runtime's 12 trajectory samples (every 10th of 120) of the state kept for the next plan, PFNN world */
  samples() {
    const p = new Float32Array(36), d = new Float32Array(36), s = this.pst;
    for (let k = 0; k < 12; k++) { p.set(s.tpos.subarray(30 * k, 30 * k + 3), 3 * k); d.set(s.tdir.subarray(30 * k, 30 * k + 3), 3 * k); }
    return { p, d };
  }

  /** BVH xz of the simulated root and the runtime's commanded facing (BVH yaw): where a respawn goes */
  here() {
    const p = this.state.pos, td = this.pst.target_dir;
    return { xy: [p[0], p[1]], yaw: Math.atan2(td[0], td[2]) };
  }
}
