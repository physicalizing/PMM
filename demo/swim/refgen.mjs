// The online command reference : a stroke loop sampled at a phase that
// advances r * fps * dt loop frames per control step; the heading advances w * dt and the root xy by the loop's displacement
// over those frames, turned to the heading. Stroke rate r and yaw rate w move toward their commands at bounded slopes.

export const RATE_SLOPE = 0.6, YAW_SLOPE = 0.8; // per second

/** The stroke loops (loops.bin + meta.loops): per stroke, P + 1 rows of [z, quat (4), dp (3), q (J)]. */
export class Loops {
  constructor(buf, meta) {
    const all = new Float32Array(buf), W = meta.width;
    this.fps = meta.fps;
    this.strokes = meta.strokes.map((s) => ({ name: s.name, P: s.P, speed: s.speed, phase0: s.phase0, rows: all.subarray(s.offset, s.offset + (s.P + 1) * W) }));
    this.W = W;
    this.J = W - 8;
  }

  get(name) {
    const s = this.strokes.find((x) => x.name === name);
    if (!s) throw new Error(`no stroke ${name}`);
    return s;
  }
}

export class RefGen {
  constructor(loops, stroke, dt, phase, psi = 0, xy = [0, 0]) {
    if (!Number.isFinite(phase)) throw new Error(`RefGen: phase ${phase}`);
    Object.assign(this, { lp: loops, dt, L: loops.get(stroke), phase, psi, xy: [...xy], r: 1, w: 0 });
    this.qt = new Float64Array(4); this.z1 = new Float64Array(1); this.Q = new Float64Array(9); this.dp = new Float64Array(3); // scratch
  }

  setStroke(name) {
    this.L = this.lp.get(name);
  }

  /** column c of the loop at the current phase (linear in the phase; `wrap`: dp, defined on P rows) */
  _at(c, n, out, wrap = false) {
    const { P, rows } = this.L, W = this.lp.W;
    const ph = this.phase - P * Math.floor(this.phase / P), i = Math.floor(ph), f = ph - i, j = wrap ? (i + 1) % P : i + 1;
    for (let k = 0; k < n; k++) out[k] = (1 - f) * rows[i * W + c + k] + f * rows[j * W + c + k];
    return out;
  }

  /** The current frame: canonical root position p (3), rotation R (row-major 3x3), independent joint angles q (J). */
  frame(p, R, q) {
    const qt = this._at(1, 4, this.qt), z = this._at(0, 1, this.z1)[0];
    this._at(8, this.lp.J, q);
    const Q = this.Q;
    quatMat(qt, Q);
    const c = Math.cos(this.psi), s = Math.sin(this.psi);
    for (let k = 0; k < 3; k++) {
      R[k] = c * Q[k] - s * Q[3 + k];
      R[3 + k] = s * Q[k] + c * Q[3 + k];
      R[6 + k] = Q[6 + k];
    }
    p[0] = this.xy[0]; p[1] = this.xy[1]; p[2] = z;
  }

  /** One control step under the commanded stroke rate and yaw rate. */
  advance(rate, yaw) {
    const dt = this.dt, clip = (x, a) => Math.min(a, Math.max(-a, x));
    this.r += clip(rate - this.r, RATE_SLOPE * dt);
    this.w += clip(yaw - this.w, YAW_SLOPE * dt);
    const n = this.r * this.lp.fps * dt, dp = this._at(5, 3, this.dp, true), c = Math.cos(this.psi), s = Math.sin(this.psi);
    this.xy[0] += (c * dp[0] - s * dp[1]) * n;
    this.xy[1] += (s * dp[0] + c * dp[1]) * n;
    this.phase += n;
    this.psi += this.w * dt;
  }

  state() {
    return { phase: this.phase, psi: this.psi, xy: [...this.xy], r: this.r, w: this.w };
  }

  restore(s) {
    Object.assign(this, { phase: s.phase, psi: s.psi, xy: [...s.xy], r: s.r, w: s.w });
  }

  /** n frames under per-step commands cmd(k) -> [rate, yaw], with central-difference velocities. The
   * generator ends where the last frame left it. Returns {p, R, v, w, q} as arrays of typed arrays. With `keep`
   * ({frames, vel}: sets of frame indices), only those frames and velocities are evaluated (the others stay
   * undefined); a kept velocity needs its neighbours kept. */
  rollout(n, cmd, keep = null) {
    const fr = { p: [], R: [], v: [], w: [], q: [] }, J = this.lp.J;
    for (let k = 0; k < n; k++) {
      if (!keep || keep.frames.has(k)) {
        const p = new Float64Array(3), R = new Float64Array(9), q = new Float64Array(J);
        this.frame(p, R, q);
        fr.p.push(p); fr.R.push(R); fr.q.push(q);
      } else { fr.p.push(undefined); fr.R.push(undefined); fr.q.push(undefined); }
      if (k < n - 1) this.advance(...cmd(k));
    }
    const dt = this.dt;
    for (let k = 0; k < n; k++) {
      if (keep && !keep.vel.has(k)) { fr.v.push(undefined); fr.w.push(undefined); continue; }
      const a = Math.max(k - 1, 0), b = Math.min(k + 1, n - 1), h = (b - a) * dt;
      fr.v.push(Float64Array.from([0, 1, 2], (i) => (fr.p[b][i] - fr.p[a][i]) / h));
      fr.w.push(so3Log(matMulT(fr.R[b], fr.R[a]), h));
    }
    return fr;
  }
}

export function quatMat(q, R) {
  const n = Math.hypot(q[0], q[1], q[2], q[3]), w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
  R[0] = 1 - 2 * (y * y + z * z); R[1] = 2 * (x * y - w * z); R[2] = 2 * (x * z + w * y);
  R[3] = 2 * (x * y + w * z); R[4] = 1 - 2 * (x * x + z * z); R[5] = 2 * (y * z - w * x);
  R[6] = 2 * (x * z - w * y); R[7] = 2 * (y * z + w * x); R[8] = 1 - 2 * (x * x + y * y);
}

/** A B^T (row-major 3x3) */
export function matMulT(A, B) {
  const C = new Float64Array(9);
  for (let r = 0; r < 3; r++) for (let c = 0; c < 3; c++) C[3 * r + c] = A[3 * r] * B[3 * c] + A[3 * r + 1] * B[3 * c + 1] + A[3 * r + 2] * B[3 * c + 2];
  return C;
}

/** so3_log(R) / h */
export function so3Log(R, h) {
  const c = Math.min(1, Math.max(-1, (R[0] + R[4] + R[8] - 1) / 2)), th = Math.acos(c);
  const s = th < 1e-6 ? 0.5 : th / (2 * Math.sin(th));
  return Float64Array.from([(R[7] - R[5]) * s / h, (R[2] - R[6]) * s / h, (R[3] - R[1]) * s / h]);
}
