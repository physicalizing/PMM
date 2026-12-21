// Forward kinematics of a SOMA ragdoll qpos in the page (thumbnails, the keyframe preview, the start / target ghosts),
// without MuJoCo: the MJCF's body offsets and orientations (meta.json mjcf) and each body's three hinges about its own
// principal axes, applied in order (R_body = R_parent O_body Rot_a1(q1) Rot_a2(q2) Rot_a3(q3)). Output:
// the drive bodies' world poses, 7 floats each (x y z qw qx qy qz), the frame format of shared/rig.mjs.

import { quatMul, quatRot } from './rot.mjs';

export class Kin {
  constructor(mjcf) {
    this.parents = mjcf.parents;
    this.pos = mjcf.body_pos.map((p) => Float64Array.from(p));
    this.quat = mjcf.body_quat.map((q) => Float64Array.from(q));
    this.axes = mjcf.axes;
    this.nb = this.parents.length;
    this._q = new Float64Array(this.nb * 4);
    this._p = new Float64Array(this.nb * 3);
    this._h = new Float64Array(4);
    this._t = new Float64Array(4);
    this._v = new Float64Array(3);
  }

  /** qpos (73 numbers at o) -> body poses (nb * 7) into out at oo */
  poses(qpos, out = new Float32Array(this.nb * 7), o = 0, oo = 0) {
    const Q = this._q, P = this._p, h = this._h, t = this._t, v = this._v;
    P[0] = qpos[o]; P[1] = qpos[o + 1]; P[2] = qpos[o + 2];
    const n = Math.hypot(qpos[o + 3], qpos[o + 4], qpos[o + 5], qpos[o + 6]);
    for (let k = 0; k < 4; k++) Q[k] = qpos[o + 3 + k] / n;
    for (let b = 1; b < this.nb; b++) {
      const p = this.parents[b];
      quatRot(Q, this.pos[b], v, 4 * p);
      for (let c = 0; c < 3; c++) P[3 * b + c] = P[3 * p + c] + v[c];
      quatMul(Q, this.quat[b], t, 4 * p);
      for (let j = 0; j < 3; j++) {
        const ang = qpos[o + 7 + 3 * (b - 1) + j], ax = this.axes[b - 1][j], s = Math.sin(ang / 2);
        h[0] = Math.cos(ang / 2); h[1] = ax === 0 ? s : 0; h[2] = ax === 1 ? s : 0; h[3] = ax === 2 ? s : 0;
        quatMul(t, h, Q, 0, 0, 4 * b);
        t.set(Q.subarray(4 * b, 4 * b + 4));
      }
    }
    for (let b = 0; b < this.nb; b++) {
      const k = oo + 7 * b;
      out[k] = P[3 * b]; out[k + 1] = P[3 * b + 1]; out[k + 2] = P[3 * b + 2];
      out[k + 3] = Q[4 * b]; out[k + 4] = Q[4 * b + 1]; out[k + 5] = Q[4 * b + 2]; out[k + 6] = Q[4 * b + 3];
    }
    return out;
  }
}
