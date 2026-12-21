// The swimming demo's closed loop: the tracker of the land demo (tracker.mjs: the decoder observation, recomputed from
// MuJoCo quantities) driven by an online reference instead of a clip. Each control step the reference generator
// (refgen.mjs) looks 0.8 s ahead under the user's current stroke rate and yaw rate; the encoder's goal is evaluated on
// those frames with MuJoCo's kinematics (a third MjData), the encoder maps it to the latent, the decoder maps latent
// and observation to excitations, and the water (water.mjs) acts on every flesh body before each physics substep.
//
// The files are passed in inflated.
//
// The physics panel (setPhysics, shove) changes the simulated world, never the controller: water density, gravity, the
// peak force of the left and right muscles, a current, weights on the ankles, muscles cut off from their excitations.
// Every default leaves the arithmetic of the loop unchanged. apply() also keeps a ledger of the step:
// the water's force along the heading next to the mass times the measured acceleration of the center of mass.

import { Tracker, matToQuat } from './tracker.mjs';
import { Loops, RefGen } from './refgen.mjs';
import { GenRef } from './genref.mjs';
import { Water, heading } from './water.mjs';

export class SwimTracker extends Tracker {
  static async create(mj, ort, files) {
    mj.FS.writeFile('/model.mjb', files.model);
    const vfs = new mj.MjVFS();
    const m = mj.MjModel.from_binary_path('/model.mjb', vfs);
    vfs.delete();
    mj.FS.unlink('/model.mjb');
    const opts = { executionProviders: ['wasm'] };
    const [session, encoder, gen] = await Promise.all([ort.InferenceSession.create(files.policy, opts), ort.InferenceSession.create(files.encoder, opts),
      files.gen ? ort.InferenceSession.create(files.gen, opts) : null]);
    return new SwimTracker(mj, ort, m, session, encoder, files, gen);
  }

  constructor(mj, ort, m, session, encoder, files, gen = null) {
    super(mj, ort, m, session, files);
    const meta = files.meta;
    this.encoder = encoder;
    // generator mode (files.gen): the reference is the generator's motion, planned from the body's
    // executed frames (genref.mjs), instead of the looped captured strokes
    this.genSession = gen;
    this.genRef = gen ? new GenRef(ort, gen, meta.gen, meta.step_dt, () => this.bodyFrame(), files.seed ?? 1) : null;
    this.bodyBuf = { p: new Float64Array(3), R: new Float64Array(9), q: new Float64Array(meta.q_adr.length), Rb: new Float64Array(9) };
    this.dr = new mj.MjData(m); // the reference pose, for its kinematics
    this.loops = new Loops(files.loops, meta.loops);
    this.water = new Water(files.water, meta.water);
    this.gen = null;
    this.rate = 1; // commanded stroke rate
    this.yaw = 0; // commanded yaw rate (rad/s)
    this.goalBuf = new Float32Array(meta.ngoal);
    this.feedsEnc = { goal: new ort.Tensor('float32', this.goalBuf, [1, meta.ngoal]) };
    this.prev = null; // the reference's previous frame {p, R}: velocities at the current frame are central differences
    this.prevBuf = [0, 1].map(() => ({ p: new Float64Array(3), R: new Float64Array(9), q: new Float64Array(this.loops.J) })); // alternately the frame behind
    this.ghostOffset = [0, 0]; // the ghost's horizontal offset onto the body (display only)
    this.lastZ = null;
    // ---- the physics panel ----
    const name = (type, i) => mj.mj_id2name(m, mj.mjtObj[type].value, i), ids = meta.ctrl_ids;
    this.phys = { rho: 1, g: 1, left: 1, right: 1, current: [0, 0], ankle: 0, relax: false };
    this.rootBody = m.body_rootid[meta.water.pelvis_id];
    this.g0 = m.opt.gravity[2];
    this.f0 = Float64Array.from(ids, (a) => m.actuator_gainprm[10 * a + 2]); // peak isometric forces
    this.isLeft = ids.map((a) => /_l$/i.test(name('mjOBJ_ACTUATOR', a))); // MS-Human-700 names its left muscles ..._l or ..._L
    this.ankles = [];
    for (let b = 0; b < m.nbody; b++) if (/calcn_[lr]$/.test(name('mjOBJ_BODY', b))) this.ankles.push(b);
    this.mass0 = Float64Array.from(m.body_mass);
    this.sub0 = Float64Array.from(m.body_subtreemass);
    this.zero = new Float32Array(meta.nu);
    this.wet = new Set(meta.water.body_ids);
    this.pushed = null; // {F: [3], steps}: a shove on the pelvis for that many substeps
    this.comPrev = null; // the center of mass one substep before the current state
    // thrust, drag, other (grab, shove, the floor's friction on the skin) along the heading [N], mass x acceleration along it [N], buoyancy, vertical panel
    // force, weight [N], muscle power, power lost to the water [W], vertical mass x acceleration [N], touching the floor (0/1)
    this.ledger = new Float32Array(11);
    this.fr = null; // the lookahead frames of the last policy() call (frame 0: the current reference)
    this.full2 = new Float64Array(this.nIndep + this.ncoupled); // scratch of poseReference
    this.P = new Float64Array(9); // scratch of pelvisR
    // goal() reads 14 frames and 5 velocities of the lookahead (0, 1 and k - 1 .. k + 1 at k = stride, 2 stride, ...)
    const L = meta.lookahead, S = meta.stride, ks = Array.from({ length: L - 1 }, (_, i) => (i + 1) * S);
    this.keep = { frames: new Set([0, 1, ...ks.flatMap((k) => [k - 1, k, k + 1])]), vel: new Set([0, ...ks]) };
  }

  /** Start swimming `stroke` from the env's reset state of its straight clip (which swims along +x), the reference at the
   * same loop phase; `at` {xy, psi} turns that state about the vertical by psi and moves it to xy. */
  resetStroke(stroke, at = null) {
    const k = this.meta.clips.findIndex((c) => c.name === stroke);
    if (k < 0) throw new Error(`no reset state for ${stroke}`);
    super.reset(k, new Float32Array(0));
    const s = this.loops.get(stroke), { mj, m, d, meta } = this, fq = meta.free_q, fv = meta.free_v;
    let psi = 0;
    if (at) {
      psi = at.psi;
      const c = Math.cos(psi / 2), sn = Math.sin(psi / 2), q = [3, 4, 5, 6].map((i) => d.qpos[fq[i]]);
      d.qpos[fq[3]] = c * q[0] - sn * q[3]; d.qpos[fq[4]] = c * q[1] - sn * q[2];
      d.qpos[fq[5]] = c * q[2] + sn * q[1]; d.qpos[fq[6]] = c * q[3] + sn * q[0];
      d.qpos[fq[0]] = at.xy[0]; d.qpos[fq[1]] = at.xy[1];
      const vx = d.qvel[fv[0]], vy = d.qvel[fv[1]], cs = Math.cos(psi), ss = Math.sin(psi);
      d.qvel[fv[0]] = cs * vx - ss * vy; d.qvel[fv[1]] = ss * vx + cs * vy;
      mj.mj_forward(m, d);
    }
    this.gen = new RefGen(this.loops, stroke, meta.step_dt, s.phase0, psi, [d.qpos[fq[0]], d.qpos[fq[1]]]);
    if (this.genRef) {
      // the generator's first history: the loop's frames over the last 0.36 s at stroke rate 1, ending on the body
      const H = this.genRef.HIST, back = new RefGen(this.loops, stroke, meta.step_dt, s.phase0 - H * this.loops.fps * meta.step_dt, psi, [0, 0]);
      const hist = Array.from({ length: H + 1 }, (_, k) => {
        const f = { p: new Float64Array(3), R: new Float64Array(9), q: new Float64Array(this.loops.J) };
        back.frame(f.p, f.R, f.q);
        if (k < H) back.advance(1, 0);
        return f;
      });
      const now = this.bodyFrame(), last = hist[H];
      for (const f of hist) { f.p[0] += now.p[0] - last.p[0]; f.p[1] += now.p[1] - last.p[1]; }
      hist[H] = { p: Float64Array.from(now.p), R: Float64Array.from(now.R), q: Float64Array.from(now.q) };
      this.genRef.yawCmd = this.yaw;
      this.genRef.reset(stroke, hist);
      this.gen = this.genRef;
    }
    this.stroke = stroke;
    this.prev = null;
    this.fr = null;
    this.lastZ = null;
    this.water.reset();
    this.ghostOffset = [0, 0];
    this.pushed = null;
    this.comPrev = null;
  }

  /** The simulated world: any of rho, g (multiples of fresh water and Earth), left, right (muscle peak force, multiples),
   * current ([x, y] m/s), ankle (kg added at each heel), relax (the muscles get no excitation). */
  setPhysics(p) {
    const { m, meta } = this, q = Object.assign(this.phys, p);
    this.water.setMedium(q.rho, q.g);
    this.water.current[0] = q.current[0]; this.water.current[1] = q.current[1];
    m.opt.gravity[2] = this.g0 * q.g;
    const gp = m.actuator_gainprm, bp = m.actuator_biasprm, ids = meta.ctrl_ids;
    for (let i = 0; i < ids.length; i++) gp[10 * ids[i] + 2] = bp[10 * ids[i] + 2] = this.f0[i] * (this.isLeft[i] ? q.left : q.right);
    // a point mass at each heel's center of mass: the body's mass and the subtree masses above it (its inertia about its own
    // center is unchanged)
    const mass = m.body_mass, sub = m.body_subtreemass, parent = m.body_parentid;
    mass.set(this.mass0); sub.set(this.sub0);
    for (const b of this.ankles) {
      mass[b] += q.ankle;
      for (let k = b; k > 0; k = parent[k]) sub[k] += q.ankle;
    }
  }

  get offNominal() {
    const q = this.phys;
    return q.rho !== 1 || q.g !== 1 || q.left !== 1 || q.right !== 1 || q.current[0] !== 0 || q.current[1] !== 0 || q.ankle !== 0 || q.relax;
  }

  /** A force on the pelvis for a while (world frame, N, s). */
  shove(F, seconds) {
    this.pushed = { F: [...F], steps: Math.max(1, Math.round(seconds / this.m.opt.timestep)) };
  }

  /** Where the shove acts and its force, for the page's arrow (null: none). */
  shoveArrow() {
    if (!this.pushed) return null;
    const b = this.meta.water.pelvis_id, x = this.d.xipos;
    return [x[3 * b], x[3 * b + 1], x[3 * b + 2], ...this.pushed.F];
  }

  /** Switch the reference to another stroke without resetting the body (the policy has to cope); the current stroke: no change. */
  switchStroke(stroke) {
    if (!this.gen) return this.resetStroke(stroke);
    if (stroke === this.stroke) return;
    if (this.gen.isGen) { // the generator changes stroke from the body's current motion
      this.gen.setStroke(stroke);
      this.stroke = stroke;
      return;
    }
    const s = this.loops.get(stroke);
    this.gen.setStroke(stroke);
    this.gen.phase = s.phase0;
    this.stroke = stroke;
    this.prev = null;
  }

  setCommand(rate, yaw) {
    this.rate = rate;
    this.yaw = yaw;
  }

  /** The pelvis' swimming heading angle and the reference's, for the leash on the turn. */
  headings() {
    const h = heading(this.d, this.meta.water);
    return { body: Math.atan2(h[1], h[0]), ref: this.gen.psi };
  }

  /** Reference frames f .. f + 1 + (lookahead - 1) * stride under the current commands (the generator itself unchanged). */
  lookahead() {
    const L = this.meta.lookahead, S = this.meta.stride, n = (L - 1) * S + 2;
    if (this.gen.isGen) return this.gen.rollout(n);
    const st = this.gen.state();
    const yaw = this.leashedYaw();
    const fr = this.gen.rollout(n, () => [this.rate, yaw], this.keep);
    this.gen.restore(st);
    return fr;
  }

  /** The commanded yaw rate, faded out while the body lags the reference's heading by more than 0.3 rad in the turn's
   * direction (gone at 0.6 rad), so a swimmer that turns slower than asked is not left behind. */
  leashedYaw() {
    if (this.yaw === 0 || this.gen.isGen) return this.yaw; // the generator plans from the body: no lag to leash
    const { body, ref } = this.headings();
    let e = ref - body;
    e -= 2 * Math.PI * Math.round(e / (2 * Math.PI));
    const ahead = Math.sign(this.yaw) * e;
    return this.yaw * Math.min(1, Math.max(0, 1 - (ahead - 0.3) / 0.3));
  }

  /** The encoder's goal at the current frame: root-relative tracked bodies at f and its lookahead frames, the lookahead's root
   * displacement and qvel change, the constant phase. */
  goal(fr) {
    const { meta, goalBuf: g } = this, L = meta.lookahead, S = meta.stride, dt = meta.step_dt;
    const prev = this.prev || { p: fr.p[0].map((x, i) => x - fr.v[0][i] * dt), R: fr.R[0] };
    // velocities at frame 0 by central differences with the previous frame (the rollout's own are one-sided there)
    const v0 = Float64Array.from([0, 1, 2], (i) => (fr.p[1][i] - prev.p[i]) / (2 * dt));
    const w0 = so3LogMT(fr.R[1], prev.R, 2 * dt);
    const vel = (k) => (k === 0 ? [v0, w0] : [fr.v[k], fr.w[k]]);
    const qvel = (k) => {
      const [v, w] = vel(k), Rp = this.pelvisR(fr.R[k]);
      return [v[0], v[1], v[2], Rp[0] * w[0] + Rp[3] * w[1] + Rp[6] * w[2], Rp[1] * w[0] + Rp[4] * w[1] + Rp[7] * w[2], Rp[2] * w[0] + Rp[5] * w[1] + Rp[8] * w[2]];
    };
    let o = 0;
    o = this.rpos(fr, 0, g, o);
    const q0 = qvel(0);
    for (let i = 1; i < L; i++) {
      const k = i * S, qk = qvel(k);
      for (let a = 0; a < 3; a++) g[o++] = fr.p[k][a] - fr.p[0][a];
      for (let a = 0; a < 6; a++) g[o++] = qk[a] - q0[a];
      o = this.rpos(fr, k, g, o);
    }
    g[o++] = 0.5;
    if (o !== meta.ngoal) throw new Error(`goal has ${o} entries, not ${meta.ngoal}`);
    return g;
  }

  /** The body's executed frame: root position, canonical root rotation (the pelvis' R_off), independent joint angles. */
  bodyFrame() {
    const { d, meta } = this, fq = meta.free_q, b = this.bodyBuf, qp = d.qpos, O = meta.R_off, Rb = b.Rb;
    const w = qp[fq[3]], x = qp[fq[4]], y = qp[fq[5]], z = qp[fq[6]], n = Math.hypot(w, x, y, z);
    const qw = w / n, qx = x / n, qy = y / n, qz = z / n;
    Rb[0] = 1 - 2 * (qy * qy + qz * qz); Rb[1] = 2 * (qx * qy - qw * qz); Rb[2] = 2 * (qx * qz + qw * qy);
    Rb[3] = 2 * (qx * qy + qw * qz); Rb[4] = 1 - 2 * (qx * qx + qz * qz); Rb[5] = 2 * (qy * qz - qw * qx);
    Rb[6] = 2 * (qx * qz - qw * qy); Rb[7] = 2 * (qy * qz + qw * qx); Rb[8] = 1 - 2 * (qx * qx + qy * qy);
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) b.R[3 * r + c] = Rb[3 * r] * O[c] + Rb[3 * r + 1] * O[3 + c] + Rb[3 * r + 2] * O[6 + c];
    for (let a = 0; a < 3; a++) b.p[a] = qp[fq[a]];
    for (let i = 0; i < b.q.length; i++) b.q[i] = qp[meta.q_adr[i]];
    return b;
  }

  /** the pelvis rotation of a canonical root rotation: R R_off^T */
  pelvisR(R) {
    const O = this.meta.R_off, P = this.P;
    for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) P[3 * r + c] = R[3 * r] * O[3 * c] + R[3 * r + 1] * O[3 * c + 1] + R[3 * r + 2] * O[3 * c + 2];
    return P;
  }

  /** The reference pose of frame k into dr (root, independent joints, coupled joints on their polynomials). */
  poseReference(fr, k, data = this.dr) {
    const { meta } = this, fq = meta.free_q, nq = this.nIndep, cp = meta.coupled, full = this.full2, qpos = data.qpos;
    qpos.set(this.m.qpos0);
    for (let a = 0; a < 3; a++) qpos[fq[a]] = fr.p[k][a];
    matToQuat(this.pelvisR(fr.R[k]), 0, qpos, fq[3]);
    for (let i = 0; i < nq; i++) full[i] = fr.q[k][i];
    for (let j = 0; j < this.ncoupled; j++) {
      const s = cp.src[j], c = cp.coef[j], x = full[s] - cp.src_q0[j];
      full[nq + j] = cp.q0[j] + c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4])));
    }
    const fi = meta.full_index, ja = meta.joint_q_adr;
    for (let j = 0; j < fi.length; j++) qpos[ja[j]] = full[fi[j]];
    this.mj.mj_kinematics(this.m, data);
  }

  rpos(fr, k, out, o) {
    this.poseReference(fr, k);
    const ids = this.meta.tracked_body_ids, x = this.dr.xpos, b0 = ids[0];
    for (let i = 1; i < ids.length; i++) for (let a = 0; a < 3; a++) out[o++] = x[3 * ids[i] + a] - x[3 * b0 + a];
    return o;
  }

  /** The encoder's latent of a goal (this.goalBuf itself needs no copy: the feed is backed by it). */
  async latent(goal) {
    if (goal !== this.goalBuf) this.goalBuf.set(goal);
    const out = await this.encoder.run(this.feedsEnc);
    return out.z.data;
  }

  /** The policy's excitations for the current state and the reference under the current commands. */
  async policy() {
    if (this.gen.isGen && this.gen.due) await this.gen.plan();
    this.fr = this.lookahead();
    const z = await this.latent(this.goal(this.fr));
    this.lastZ = z;
    this.zBuf.set(z);
    this.observe();
    return this.decode();
  }

  /** One control step under the excitations e, with the water before each substep; the reference advances one frame. */
  apply(e) {
    const { mj, m, d, meta, water } = this, q = this.phys, n = meta.decimation, dt = m.opt.timestep, r = 3 * this.rootBody;
    const led = water.led, pelvis = 6 * meta.water.pelvis_id, ids = meta.ctrl_ids;
    this.setCtrl(q.relax ? this.zero : e);
    // the ledger: forces as applied in each substep; the center of mass before the step (valid: the last step and reset()
    // end on mj_forward) and one substep earlier give the velocity the step starts from
    let thrust = 0, drag = 0, other = 0, lift = 0, buoy = 0, pWater = 0, pMuscle = 0, hx = 0, hy = 0, onFloor = 0;
    let c = d.subtree_com;
    const c0 = [c[r], c[r + 1], c[r + 2]], cm = this.comPrev, c4 = [0, 0, 0];
    for (let k = 0; k < n; k++) {
      const h = heading(d, meta.water);
      hx += h[0]; hy += h[1];
      water.compute(m, d, h, dt); // without water too: the pool floor is in there
      water.write(d);
      thrust += led.thrust; drag += led.drag; lift += led.lift; buoy += led.buoy; pWater += led.power;
      other += led.floorH; onFloor += led.floor;
      const g = this.pull();
      if (g) other += g[0] * h[0] + g[1] * h[1];
      if (this.pushed) {
        const F = this.pushed.F, xf = d.xfrc_applied;
        for (let a = 0; a < 3; a++) xf[pelvis + a] += F[a];
        other += F[0] * h[0] + F[1] * h[1];
        if (--this.pushed.steps <= 0) this.pushed = null;
      }
      mj.mj_step(m, d);
      const f = d.actuator_force, v = d.actuator_velocity; // of the state the substep started from
      let p = 0;
      for (let i = 0; i < ids.length; i++) p += f[ids[i]] * v[ids[i]];
      pMuscle += p;
      if (k === n - 1) { c = d.subtree_com; c4[0] = c[r]; c4[1] = c[r + 1]; c4[2] = c[r + 2]; }
    }
    mj.mj_forward(m, d);
    c = d.subtree_com;
    const M = m.body_subtreemass[this.rootBody], L = this.ledger, hn = Math.hypot(hx, hy) || 1;
    // mean acceleration of the center of mass over the step: (velocity after - velocity before) / (n dt), each velocity
    // the difference of two centers one substep apart
    const acc = (a) => (cm ? ((c[r + a] - c4[a]) - (c0[a] - cm[a])) / (n * dt * dt) : NaN);
    L[0] = thrust / n; L[1] = drag / n; L[2] = other / n;
    L[3] = M * (acc(0) * hx + acc(1) * hy) / hn;
    L[4] = buoy / n; L[5] = lift / n; L[6] = -M * m.opt.gravity[2];
    L[7] = pMuscle / n; L[8] = pWater / n; L[9] = M * acc(2); L[10] = d.ncon > 0 || onFloor > 0 ? 1 : 0;
    this.comPrev = c4;
    this.action.set(e);
    this.f += 1;
    const prev = this.prevBuf[this.f & 1];
    this.gen.frame(prev.p, prev.R, prev.q);
    this.prev = prev;
    this.gen.advance(this.rate, this.leashedYaw());
    // the ghost follows the body horizontally (the task tracks no horizontal position)
    const fq = meta.free_q, tau = 1.0, a = meta.step_dt / tau, qpos = d.qpos;
    for (let i = 0; i < 2; i++) this.ghostOffset[i] += a * (qpos[fq[i]] - (this.gen.xy[i] + this.ghostOffset[i]));
  }

  /** The reference's current pose as qpos (root + joints), shifted onto the body: for the ghost and the camera. */
  referenceQpos() {
    if (!this.fr) return this.d.qpos;
    this.poseReference(this.fr, 0, this.dr);
    const q = Float64Array.from(this.dr.qpos), fq = this.meta.free_q;
    q[fq[0]] += this.ghostOffset[0];
    q[fq[1]] += this.ghostOffset[1];
    return q;
  }

  /** The grab spring adds to the water's xfrc_applied instead of replacing it; returns the spring's force (null: no grab). */
  pull() {
    if (!this.grabbed) return null;
    const d = this.d, b = this.grabbed.body, saved = d.xfrc_applied.slice(6 * b, 6 * b + 6);
    super.pull();
    const xf = d.xfrc_applied, F = [xf[6 * b], xf[6 * b + 1], xf[6 * b + 2]];
    // only a body the water just wrote holds the water's wrench; any other holds the spring's own last force
    if (this.wet.has(b)) for (let k = 0; k < 6; k++) xf[6 * b + k] += saved[k];
    return F;
  }

  delete() {
    this.encoder.release();
    if (this.genSession) this.genSession.release();
    this.dr.delete();
    super.delete();
  }
}

/** so3_log(A B^T) / h */
function so3LogMT(A, B, h) {
  const C = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[3 * r + c] = A[3 * r] * B[3 * c] + A[3 * r + 1] * B[3 * c + 1] + A[3 * r + 2] * B[3 * c + 2];
  const cs = Math.min(1, Math.max(-1, (C[0] + C[4] + C[8] - 1) / 2)), th = Math.acos(cs), s = th < 1e-6 ? 0.5 : th / (2 * Math.sin(th));
  return Float64Array.from([(C[7] - C[5]) * s / h, (C[2] - C[6]) * s / h, (C[3] - C[1]) * s / h]);
}
