// The generator's reference. Every HOP generator frames (STRIDE control steps each) the generator plans the next F
// frames from the last K executed frames of the body and the current command (stroke, stroke rate, yaw rate and, if it
// was trained with it, the heading gap); the plan becomes a control-rate reference by Catmull-Rom interpolation, and
// from the current frame on the reference cross-fades from the previous plan into the new one over BLEND control steps.
// Consecutive plans share time-aligned noise.
//
// The tracker uses it as it uses refgen.mjs's RefGen: frame(), advance(), rollout(); advance() also takes the executed
// frame of the body, and plan() (async: the generator runs in onnxruntime) runs before the policy whenever one is due.

const wrap = (a) => a - 2 * Math.PI * Math.round(a / (2 * Math.PI));
const heading = (R) => Math.atan2(R[5], R[2]); // the head-ward axis (canonical z column) on the horizontal

/** Catmull-Rom weights (stride m + 1) x (m + 2): knots -1, 0 .. m -> every step 0 .. stride m. */
function crMatrix(m, stride) {
  const W = Array.from({ length: stride * m + 1 }, () => new Float64Array(m + 2));
  for (let s = 0; s <= stride * m; s++) {
    const i = Math.min(Math.floor(s / stride), m - 1), u = (s - i * stride) / stride;
    const c = [0.5 * (-u * u * u + 2 * u * u - u), 0.5 * (3 * u * u * u - 5 * u * u + 2), 0.5 * (-3 * u * u * u + 4 * u * u + u), 0.5 * (u * u * u - u * u)];
    for (let j = i - 1, k = 0; j <= i + 2; j++, k++) {
      if (j <= m) W[s][j + 1] += c[k];
      else { W[s][m + 1] += 2 * c[k]; W[s][m] -= c[k]; }
    }
  }
  return W;
}

/** 6D (first two columns) -> row-major rotation by Gram-Schmidt */
function fromR6(x, o, R) {
  let a0 = x[o], a1 = x[o + 1], a2 = x[o + 2], b0 = x[o + 3], b1 = x[o + 4], b2 = x[o + 5];
  const na = Math.max(Math.hypot(a0, a1, a2), 1e-8);
  a0 /= na; a1 /= na; a2 /= na;
  const d = a0 * b0 + a1 * b1 + a2 * b2;
  b0 -= d * a0; b1 -= d * a1; b2 -= d * a2;
  const nb = Math.max(Math.hypot(b0, b1, b2), 1e-8);
  b0 /= nb; b1 /= nb; b2 /= nb;
  const c0 = a1 * b2 - a2 * b1, c1 = a2 * b0 - a0 * b2, c2 = a0 * b1 - a1 * b0;
  R[0] = a0; R[1] = b0; R[2] = c0; R[3] = a1; R[4] = b1; R[5] = c1; R[6] = a2; R[7] = b2; R[8] = c2;
  return R;
}

/** rotation vector of a row-major rotation (via the angle; stable away from pi, as the blend needs) */
function so3Log(R) {
  const c = Math.min(1, Math.max(-1, (R[0] + R[4] + R[8] - 1) / 2)), th = Math.acos(c), s = th < 1e-6 ? 0.5 : th / (2 * Math.sin(th));
  return [(R[7] - R[5]) * s, (R[2] - R[6]) * s, (R[3] - R[1]) * s];
}

function so3Exp(v, R) {
  const th2 = v[0] * v[0] + v[1] * v[1] + v[2] * v[2], th = Math.sqrt(th2 + 1e-12);
  const a = th2 < 1e-8 ? 1 - th2 / 6 : Math.sin(th) / th, b = th2 < 1e-8 ? 0.5 - th2 / 24 : (1 - Math.cos(th)) / (th2 + 1e-12);
  const [x, y, z] = v;
  R[0] = 1 - b * (y * y + z * z); R[1] = -a * z + b * x * y; R[2] = a * y + b * x * z;
  R[3] = a * z + b * x * y; R[4] = 1 - b * (x * x + z * z); R[5] = -a * x + b * y * z;
  R[6] = -a * y + b * x * z; R[7] = a * x + b * y * z; R[8] = 1 - b * (x * x + y * y);
  return R;
}

const mm = (A, B, C = new Float64Array(9)) => {
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[3 * r + c] = A[3 * r] * B[c] + A[3 * r + 1] * B[3 + c] + A[3 * r + 2] * B[6 + c];
  return C;
};
const mtm = (A, B, C = new Float64Array(9)) => { // A^T B
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[3 * r + c] = A[r] * B[c] + A[3 + r] * B[3 + c] + A[6 + r] * B[6 + c];
  return C;
};

/** seeded normal draws (mulberry32 + Box-Muller) */
function normals(seed) {
  let s = seed >>> 0, spare = null;
  const u = () => { s = (s + 0x6d2b79f5) >>> 0; let t = s; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  return () => {
    if (spare !== null) { const x = spare; spare = null; return x; }
    const a = Math.max(u(), 1e-12), b = u(), r = Math.sqrt(-2 * Math.log(a));
    spare = r * Math.sin(2 * Math.PI * b);
    return r * Math.cos(2 * Math.PI * b);
  };
}

export class GenRef {
  /** session: the sampler; g: meta.gen; dt: the control step; body(): the body's executed frame {p, R, q} */
  constructor(ort, session, g, dt, body, seed = 1) {
    Object.assign(this, { ort, session, g, dt, body, isGen: true });
    const { K, F, STRIDE, D } = g;
    this.T = K + F; this.M = STRIDE * F; this.HIST = STRIDE * (K - 1); this.nq = D - 9;
    this.mean = Float64Array.from(g.mean); this.std = Float64Array.from(g.std);
    this.W = crMatrix(F, STRIDE);
    this.randn = normals(seed);
    this.past = new Float32Array(K * D); this.cond = new Float32Array(g.COND); this.noise = new Float32Array(4 * this.T * D);
    this.feeds = { past: new ort.Tensor('float32', this.past, [1, K, D]), cond: new ort.Tensor('float32', this.cond, [1, g.COND]),
      noise: new ort.Tensor('float32', this.noise, [4, 1, this.T, D]) };
    this.stroke = 0; this.r = 1; this.yawCmd = 0; this.w = 0; this.psi = 0; this.gap = 0;
    this.buf = []; this.hist = []; this.since = 0; this.due = false; this.first = true;
    this.asked = [0, 0]; // the last plan's speed and yaw rate over its first second (display)
  }

  setStroke(name) {
    const i = this.g.strokes.indexOf(name);
    if (i < 0) throw new Error(`no stroke ${name}`);
    this.stroke = i;
  }

  /** Start from the executed frames of the last HIST control steps (oldest first; the last one is the body now), with the
   * reference at the current frame equal to the body's. */
  reset(stroke, hist) {
    if (hist.length !== this.HIST + 1) throw new Error(`GenRef.reset: ${hist.length} history frames, not ${this.HIST + 1}`);
    this.setStroke(stroke);
    this.hist = hist.map((f) => ({ p: Float64Array.from(f.p), R: Float64Array.from(f.R), q: Float64Array.from(f.q) }));
    const now = this.hist[this.HIST];
    this.buf = [{ p: Float64Array.from(now.p), R: Float64Array.from(now.R), q: Float64Array.from(now.q) }];
    this.psi = heading(now.R); this.w = this.yawCmd;
    for (let i = 0; i < this.noise.length; i++) this.noise[i] = this.randn();
    this.since = 0; this.due = true; this.first = true;
  }

  get xy() { return this.buf[0].p; }

  frame(p, R, q) {
    const f = this.buf[0];
    p.set(f.p); R.set(f.R); q.set(f.q);
  }

  /** One control step: the reference moves on a frame, the executed frame joins the history, the commanded heading turns. */
  advance(rate, yaw) {
    const g = this.g, dt = this.dt;
    this.r = rate; this.yawCmd = yaw;
    if (this.buf.length > 1) this.buf.shift();
    this.hist.shift();
    const b = this.body();
    this.hist.push({ p: Float64Array.from(b.p), R: Float64Array.from(b.R), q: Float64Array.from(b.q) });
    this.w += Math.min(g.yaw_slope * dt, Math.max(-g.yaw_slope * dt, yaw - this.w));
    const hb = heading(b.R);
    this.psi = hb + Math.min(g.gap_max, Math.max(-g.gap_max, wrap(this.psi + this.w * dt - hb)));
    if (++this.since >= g.HOP * g.STRIDE) this.due = true;
  }

  state() { return null; }
  restore() {}

  /** The generator's plan from the history and the commands, written into the reference. */
  async plan() {
    const { K, F, STRIDE, D, HOP, BLEND } = this.g, nq = this.nq, T = this.T, M = this.M;
    // the history in the pivot's frame, normalized
    const piv = this.hist[this.HIST], hp = heading(piv.R), c = Math.cos(-hp), s = Math.sin(-hp);
    const Rz = Float64Array.from([c, -s, 0, s, c, 0, 0, 0, 1]), Rc = new Float64Array(9);
    for (let k = 0; k < K; k++) {
      const f = this.hist[STRIDE * k], o = k * D, dx = f.p[0] - piv.p[0], dy = f.p[1] - piv.p[1];
      const v = [c * dx - s * dy, s * dx + c * dy, f.p[2]];
      mm(Rz, f.R, Rc);
      const x = [...v, Rc[0], Rc[3], Rc[6], Rc[1], Rc[4], Rc[7]];
      for (let i = 0; i < 9; i++) this.past[o + i] = (x[i] - this.mean[i]) / this.std[i];
      for (let i = 0; i < nq; i++) this.past[o + 9 + i] = (f.q[i] - this.mean[9 + i]) / this.std[9 + i];
    }
    // the condition
    const ns = this.g.strokes.length;
    this.cond.fill(0);
    this.cond[this.stroke] = 1;
    this.cond[ns] = (this.r - 1) / (0.5 * (this.g.rate[1] - this.g.rate[0]));
    this.cond[ns + 1] = this.yawCmd / this.g.yaw;
    this.gap = Math.min(this.g.gap_max, Math.max(-this.g.gap_max, wrap(this.psi - hp)));
    if (this.g.use_gap) this.cond[ns + 2] = this.gap / this.g.gap;
    // the noise moves with time: the frames that stay keep their draws
    if (!this.first) {
      for (let i = 0; i < 4; i++) {
        const base = i * T * D;
        this.noise.copyWithin(base, base + HOP * D, base + T * D);
        for (let j = base + (T - HOP) * D; j < base + T * D; j++) this.noise[j] = this.randn();
      }
    }
    const x = (await this.session.run(this.feeds)).x.data;
    // decode: knots K - 2 .. K + F - 1 -> steps 0 .. M in the pivot's frame -> world
    const nk = F + 2, kn = new Float64Array(nk * D);
    const Rk = new Float64Array(9);
    for (let k = 0; k < nk; k++) {
      for (let i = 0; i < D; i++) kn[k * D + i] = x[(K - 2 + k) * D + i] * this.std[i] + this.mean[i];
      fromR6(kn, k * D + 3, Rk); // each knot's rotation orthonormalized before the interpolation (gen.decode)
      kn[k * D + 3] = Rk[0]; kn[k * D + 4] = Rk[3]; kn[k * D + 5] = Rk[6]; kn[k * D + 6] = Rk[1]; kn[k * D + 7] = Rk[4]; kn[k * D + 8] = Rk[7];
    }
    const ch = Math.cos(hp), sh = Math.sin(hp), Rw = Float64Array.from([ch, -sh, 0, sh, ch, 0, 0, 0, 1]);
    const plan = [], y = new Float64Array(D), Rl = new Float64Array(9);
    for (let st = 0; st <= M; st++) {
      const wr = this.W[st];
      y.fill(0);
      for (let k = 0; k < nk; k++) { const wk = wr[k]; if (wk !== 0) for (let i = 0; i < D; i++) y[i] += wk * kn[k * D + i]; }
      fromR6(y, 3, Rl);
      plan.push({ p: Float64Array.from([ch * y[0] - sh * y[1] + piv.p[0], sh * y[0] + ch * y[1] + piv.p[1], y[2]]), R: mm(Rw, Rl), q: y.slice(9) });
    }
    const n1 = Math.round(1 / this.dt);
    this.asked = [Math.hypot(plan[n1].p[0] - plan[0].p[0], plan[n1].p[1] - plan[0].p[1]), wrap(heading(plan[n1].R) - heading(plan[0].R))];
    // into the reference: the current frame stays, the next ones cross-fade from the previous plan
    const out = [this.buf[0]], tmp = new Float64Array(9), E = new Float64Array(9);
    for (let k = 1; k <= M; k++) {
      const wk = this.first ? 1 : Math.min(k / (BLEND + 1), 1), o = this.buf[k], n = plan[k];
      if (!o || wk === 1) { out.push(n); continue; }
      const p = Float64Array.from([0, 1, 2], (a) => o.p[a] + wk * (n.p[a] - o.p[a]));
      const q = Float64Array.from(o.q, (v, a) => v + wk * (n.q[a] - v));
      const v = so3Log(mtm(o.R, n.R, tmp));
      out.push({ p, R: mm(o.R, so3Exp([wk * v[0], wk * v[1], wk * v[2]], E)), q });
    }
    this.buf = out;
    this.since = 0; this.due = false; this.first = false;
  }

  /** Reference frames 0 .. n - 1 with central-difference velocities (one-sided at the ends), as RefGen.rollout returns them. */
  rollout(n) {
    if (this.buf.length < n) throw new Error(`GenRef: ${this.buf.length} reference frames, ${n} needed`);
    const fr = { p: [], R: [], v: [], w: [], q: [] }, dt = this.dt, tmp = new Float64Array(9);
    for (let k = 0; k < n; k++) { const f = this.buf[k]; fr.p.push(f.p); fr.R.push(f.R); fr.q.push(f.q); }
    for (let k = 0; k < n; k++) {
      const a = Math.max(k - 1, 0), b = Math.min(k + 1, n - 1), h = (b - a) * dt;
      fr.v.push(Float64Array.from([0, 1, 2], (i) => (fr.p[b][i] - fr.p[a][i]) / h));
      // so3_log(R_b R_a^T) / h, the motion library's world angular velocity
      const C = tmp, A = fr.R[b], B = fr.R[a];
      for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[3 * r + c] = A[3 * r] * B[3 * c] + A[3 * r + 1] * B[3 * c + 1] + A[3 * r + 2] * B[3 * c + 2];
      const v = so3Log(C);
      fr.w.push(Float64Array.from(v, (x) => x / h));
    }
    return fr;
  }
}

export { crMatrix, fromR6, heading as genHeading };
