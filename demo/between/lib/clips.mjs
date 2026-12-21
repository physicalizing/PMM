// The example clips (clips.bin, a compact layout): 30 fps samples (root position f32, root quaternion int16 / 32767, 66
// hinge angles int16 * pi / 32767), 60 Hz virtual frames (odd frames = the midpoints: position and hinges lerped, root
// rotation slerped). A clip of n samples has 2n - 1 frames; frames here are local to the clip.

import { matToQuat, quatNormalize, quatToMat, slerpMat } from './rot.mjs';

const NQ = 73, NJ = 66;

export class ClipLibrary {
  /** bytes: the inflated clips.bin; meta: meta.json's `clips` */
  constructor(bytes, meta) {
    const L = meta.layout, buf = bytes.buffer, off = bytes.byteOffset;
    const n = L.root_pos[1][0];
    this.rootPos = new Float32Array(buf, off + L.root_pos[0], n * 3);
    this.rootQuat = new Int16Array(buf, off + L.root_quat[0], n * 4);
    this.q = new Int16Array(buf, off + L.q[0], n * NJ);
    this.table = meta.table;
    this.qScale = meta.q_scale;
    this.quatScale = meta.quat_scale;
    this.num = meta.table.length;
    this._s = [new Float64Array(NQ), new Float64Array(NQ)];
    this._R = [new Float64Array(9), new Float64Array(9), new Float64Array(9)];
  }

  samples(c) { return this.table[c].n; }
  frames(c) { return 2 * this.table[c].n - 1; }
  duration(c) { return (this.table[c].n - 1) / 30; }

  /** sample i of clip c (local) as float32-rounded pos, quat (normalized), q, like PhysLibrary._sample */
  sample(c, i, out) {
    const g = this.table[c].start + i;
    for (let k = 0; k < 3; k++) out[k] = this.rootPos[3 * g + k];
    for (let k = 0; k < 4; k++) out[3 + k] = Math.fround(this.rootQuat[4 * g + k] / this.quatScale);
    quatNormalize(out, out, 3, 3);
    for (let k = 0; k < NJ; k++) out[7 + k] = Math.fround(this.q[NJ * g + k] / this.qScale);
    return out;
  }

  /** the 60 Hz frame l (local, clamped to the clip) as qpos (pos, mat_to_quat(rot), q) */
  qpos(c, l, out = new Float64Array(NQ), o = 0) {
    l = Math.max(0, Math.min(this.frames(c) - 1, l));
    const i = l >> 1, f = (l & 1) * 0.5;
    const [s0, s1] = this._s, [R0, R1, R] = this._R;
    this.sample(c, i, s0);
    quatToMat(s0, R0, 3);
    if (f > 0) {
      this.sample(c, i + 1, s1);
      quatToMat(s1, R1, 3);
      slerpMat(R0, R1, f, R);
      for (let k = 0; k < 3; k++) out[o + k] = s0[k] + f * (s1[k] - s0[k]);
      for (let k = 7; k < NQ; k++) out[o + k] = s0[k] + f * (s1[k] - s0[k]);
    } else {
      R.set(R0);
      for (let k = 0; k < 3; k++) out[o + k] = s0[k];
      for (let k = 7; k < NQ; k++) out[o + k] = s0[k];
    }
    const qq = matToQuat(R);
    for (let k = 0; k < 4; k++) out[o + 3 + k] = qq[k];
    return out;
  }

  /** frames l0, l0 + 1, .. (n of them, clamped at the clip's end) -> Float64Array(n * 73) */
  timeline(c, l0, n) {
    const out = new Float64Array(n * NQ);
    for (let t = 0; t < n; t++) this.qpos(c, l0 + t, out, t * NQ);
    return out;
  }
}
