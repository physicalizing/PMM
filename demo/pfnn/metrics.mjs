// Live foot meters of the PFNN page: the paper's per-character kinematic metrics computed frame by frame on what is
// drawn, over a sliding window and per second.
//   clearance   the lowest sole point above the ground (Geno: the 8 corners of its 4 foot boxes; PFNN: heel - 5 cm,
//               toe - 4 cm); depth = max(0, -clearance); pen2 = share of frames deeper than 2 cm
//   skate       the horizontal speed of a planted toe (toe keypoint < 1.5 cm above its sole: toe offset Geno 2.8 cm,
//               PFNN 4 cm), central differences at 60 Hz, cm/s
//   float       share of stance frames (a toe slower than 0.3 m/s) whose lowest sole point is more than 5 cm up
//   jerk        mean |third difference| of the 18 keypoints, m/s^3
// Lengths of the PFNN body are scaled to Geno's leg (leg_geno / leg_pfnn), so both are scored on one body.
// The ground is the networks' own: the demo's bilinear sample() of the heightmap.

const PEN_H = 0.02, FLOAT_H = 0.05, STANCE_V = 0.3, PLANT_SOLE_H = 0.015, FPS = 60;
export const KP_TOES = [4, 8];

export class FootMeter {
  /** ground(x, y) MuJoCo m -> height m; nSoles sole points; toeOffset m; scale = leg_geno / leg_this */
  constructor(ground, { nSoles, toeOffset, scale = 1, window = 120 }) {
    Object.assign(this, { ground, nSoles, toeOffset, scale, window });
    this.soles = new Float64Array(3 * nSoles);
    this.kp = new Float64Array(18 * 3);
    this.reset();
  }

  reset() {
    this.hist = []; // the last 4 frames: {kp, clear, toeSole}
    this.rows = []; // scored frames: {depth, stance, skate (cm/s or null), plantedN, float (bool|null), jerk}
    this.sec = blank();
    this.perSecond = [];
  }

  /** after this.soles / this.kp were filled for the frame (t in frames since the page started) */
  push(t) {
    const g = this.ground, sc = this.scale;
    let clear = Infinity;
    for (let s = 0; s < this.nSoles; s++) clear = Math.min(clear, this.soles[3 * s + 2] - g(this.soles[3 * s], this.soles[3 * s + 1]));
    const kp = Float64Array.from(this.kp);
    const toeSole = KP_TOES.map((k) => kp[3 * k + 2] - g(kp[3 * k], kp[3 * k + 1]) - this.toeOffset);
    const h = this.hist;
    h.push({ kp, clear, toeSole });
    if (h.length > 4) h.shift();
    if (h.length < 3) return;
    // score the middle frame of the last three (central differences), jerk over the last four
    const a = h[h.length - 3], b = h[h.length - 2], c = h[h.length - 1];
    const v = KP_TOES.map((k) => Math.hypot(c.kp[3 * k] - a.kp[3 * k], c.kp[3 * k + 1] - a.kp[3 * k + 1]) * FPS / 2);
    const depth = Math.max(0, -b.clear), stance = v.some((x) => x < STANCE_V);
    let skate = 0, nPl = 0;
    KP_TOES.forEach((k, i) => { if (b.toeSole[i] < PLANT_SOLE_H) { skate += v[i] * sc; nPl++; } });
    let jerk = null, jerkLeg = null;
    if (h.length === 4) {
      let s = 0, sl = 0;
      for (let k = 0; k < 18; k++) {
        let q = 0;
        for (let x = 0; x < 3; x++) { const d3 = h[3].kp[3 * k + x] - 3 * h[2].kp[3 * k + x] + 3 * h[1].kp[3 * k + x] - h[0].kp[3 * k + x]; q += d3 * d3; }
        s += Math.sqrt(q);
        if (k < 9) sl += Math.sqrt(q);
      }
      jerk = (s / 18) * FPS ** 3 * sc;
      jerkLeg = (sl / 9) * FPS ** 3 * sc; // keypoints 0-8: hips and legs; 9-17: chest, neck, head, arms
    }
    const row = { depth, pen2: depth > PEN_H, stance, skate: 100 * skate, nPl, float: stance ? b.clear > FLOAT_H : null, jerk, jerkLeg };
    this.rows.push(row);
    if (this.rows.length > this.window) this.rows.shift();
    const S = this.sec;
    S.n++; S.depth += depth; S.pen2 += row.pen2 ? 1 : 0; S.skate += row.skate; S.skateN += nPl; S.stance += stance ? 1 : 0; S.float += row.float ? 1 : 0;
    if (jerk != null) { S.jerk += jerk; S.jerkLeg += jerkLeg; S.jerkN++; }
    if (S.n >= 60) { this.perSecond.push({ t: Math.round(t / 60), ...summary(S) }); if (this.perSecond.length > 600) this.perSecond.shift(); this.sec = blank(); }
  }

  /** the sliding window's means: pen2 (share), depth (cm), skate (cm/s over planted toes), float (share of stance), jerk */
  stats() {
    const S = blank();
    for (const r of this.rows) {
      S.n++; S.depth += r.depth; S.pen2 += r.pen2 ? 1 : 0; S.skate += r.skate; S.skateN += r.nPl; S.stance += r.stance ? 1 : 0; S.float += r.float ? 1 : 0;
      if (r.jerk != null) { S.jerk += r.jerk; S.jerkLeg += r.jerkLeg; S.jerkN++; }
    }
    return summary(S);
  }
}

const blank = () => ({ n: 0, depth: 0, pen2: 0, skate: 0, skateN: 0, stance: 0, float: 0, jerk: 0, jerkLeg: 0, jerkN: 0 });
function summary(S) {
  return { n: S.n, pen2: S.n ? S.pen2 / S.n : 0, depth: S.n ? (100 * S.depth) / S.n : 0, skate: S.skateN ? S.skate / S.skateN : null,
    float: S.stance ? S.float / S.stance : null, jerk: S.jerkN ? S.jerk / S.jerkN : null, jerkLeg: S.jerkN ? S.jerkLeg / S.jerkN : null };
}
