// The terrain task at run time: the locomotion loop (../loco/core.mjs) with terrain inputs, on one heightfield:
//   G    gets the left / centre / right heights at its 45 trajectory samples (terrain.mjs trajHeights) and its root
//        height relative to the ground under the pivot root, g0: subtracted from the window's root height before the
//        normalisation , added back to every decoded root
//   pi   gets the 13 x 7 height scan around the root (terrain.mjs scan) as its third input
//   fall the root below LYING_Z above the ground under it (bilinear), or tipped over, or a non-finite state (the
//        evaluation's rule, at once: the default); the pages pass fallRule = PAGE_FALL: looser
//        thresholds, and a fall only once the condition has held PAGE_FALL.hold s (non-finite still at once)
//   spawn a library pose placed on the map keeps its height, then moves vertically so that its lowest collision point
//        touches MuJoCo's surface (none below it); its G history moves with it
// The world model and the baseline are not part of this demo: characters are 'physics' (G + pi in MuJoCo) and
// 'kinematic' (G alone).
//
//   infer.sample(role, {past, traj_pose, traj_trans, traj_height, noise}) -> Promise<x>
//   infer.policy(obs, goal, scan) -> Promise<a>

import { Loco, LocoLoop, KIN_MODES, place } from '../loco/core.mjs';
import { repr6dToMat } from '../loco/math.mjs';

export { KIN_MODES, readBundle, newState, copyState, normalSource, recordedSource } from '../loco/core.mjs';
export const TERRAIN_MODES = ['physics', 'kinematic'];
const f = Math.fround;
/** the pages' fall rule: root below 0.15 m above the ground or the pelvis past cos 0.2, held 0.5 s */
export const PAGE_FALL = { lying_z: 0.15, tilt_cos: 0.2, hold: 0.5 };

/** core.Loco + the height grid of the map the model was built with (terrain.mjs HeightGrid) */
export class TerrainLoco extends Loco {
  constructor(meta, mj, m, grid, map) {
    super(meta, mj, m);
    this.grid = grid;
    this.map = map;
  }

  /** the lowest collision points of the scratch data's geoms (box corners, capsule
   * end-sphere bottoms, sphere bottoms) -> max over them of surface height - point height (m) */
  surfaceGap(d = this.dk) {
    const gx = d.geom_xpos, gm = d.geom_xmat, size = this.geomSize, g = this.grid;
    let gap = -Infinity;
    const test = (x, y, z) => { const v = g.surface(x, y) - z; if (v > gap) gap = v; };
    for (let i = 0; i < this.geomIds.length; i++) {
      const id = this.geomIds[i], t = this.geomType[i], o = 3 * id, R = gm.subarray(9 * id, 9 * id + 9);
      const cx = gx[o], cy = gx[o + 1], cz = gx[o + 2], s0 = size[3 * i], s1 = size[3 * i + 1], s2 = size[3 * i + 2];
      if (t === 6) { // box: the 8 corners
        for (const a of [-1, 1]) for (const b of [-1, 1]) for (const c of [-1, 1]) {
          const lx = a * s0, ly = b * s1, lz = c * s2;
          test(cx + R[0] * lx + R[1] * ly + R[2] * lz, cy + R[3] * lx + R[4] * ly + R[5] * lz, cz + R[6] * lx + R[7] * ly + R[8] * lz);
        }
      } else if (t === 3) { // capsule: the bottoms of the two end spheres (axis = the geom's z column)
        for (const e of [-1, 1]) test(cx + e * R[2] * s1, cy + e * R[5] * s1, cz + e * R[8] * s1 - s0);
      } else test(cx, cy, cz - s0); // sphere
    }
    return gap;
  }

  /** the vertical shift putting a state's lowest collision point on the surface (may be negative: down onto it) */
  surfaceShift(s) {
    this.kinematics(this.qpos(s));
    return this.surfaceGap();
  }

  /** loco's floor lift (hand-overs between runtimes): only out of the ground, never down */
  floorLift(s) { return Math.max(0, this.surfaceShift(s)); }

  /** the root's height above the ground under it (the fall test's) */
  heightAbove(pos) { return pos[2] - this.grid.ground(pos[0], pos[1]); }
}

/**
 * LocoLoop on the terrain: G's call with the trajectory heights and the relative root height, pi with the scan,
 * the fall test above the ground, spawns onto the surface.
 */
export class TerrainLoop extends LocoLoop {
  /** spawn as LocoLoop's; the page rule's count of steps down starts again */
  spawn(i, ...rest) {
    const r = super.spawn(i, ...rest);
    this.chars[i].downFor = 0;
    return r;
  }

  /** the start snippet placed at places[i] = [BVH xz, BVH yaw], moved onto the surface, history with it */
  reset(start, places, i = null) {
    const { L } = this, sxz = [start.state.pos[1], start.state.pos[0]], NJ = L.NJ;
    for (const k of i == null ? this.chars.keys() : [i]) {
      const [xz, yaw] = places[k];
      const st = place(start.state, start.yaw, sxz, yaw, xz);
      const h = place(start.hist, start.yaw, sxz, yaw, xz);
      const dz = L.surfaceShift(st);
      st.pos[2] += dz;
      for (let fr = 0; fr < L.K; fr++) h.pos[3 * fr + 2] += dz;
      const R = new Float64Array(L.K * 216), root = new Float64Array(L.K * 3);
      for (let fr = 0; fr < L.K; fr++) L.stateToG(h.pos.subarray(3 * fr), h.rot.subarray(9 * fr), start.hist.q.subarray(NJ * fr), R, 216 * fr, root, 3 * fr);
      this.spawn(k, st, R, root, null, 0);
      this.chars[k].shift = dz;
    }
    if (i == null) this.t = 0;
  }

  /** the window as the evaluation builds it (canonical, heights relative to g0, normalised), G's sampler, decoded
   * with the pivot's xz and g0 added back: plan frames 0 .. hop + max(future / 2 + 2, blend_max) */
  async sampleOne(c, [txz, tq]) {
    const { L } = this, g = L.meta.g, J = g.J, mean = g.root_mean.map(f), std = g.root_std.map(f);
    const K = L.K, F = L.F, T = L.T, hR = c.histR, hr = c.histRoot;
    const piv = [f(hr[3 * (K - 1)]), f(hr[3 * (K - 1) + 1]), f(hr[3 * (K - 1) + 2])];
    const traj_height = new Float32Array(3 * F), { g0 } = L.grid.trajHeights(piv, txz, tq, F, traj_height);
    const past = new Float32Array(J * 6 * K);
    for (let k = 0; k < K; k++) {
      for (let j = 0; j < 24; j++) for (let e = 0; e < 6; e++) past[(6 * j + e) * K + k] = hR[216 * k + 9 * j + e]; // first two rows
      const r = [f(f(hr[3 * k]) - piv[0]), f(f(hr[3 * k + 1]) - g0), f(f(hr[3 * k + 2]) - piv[2])];
      for (let d = 0; d < 3; d++) past[(6 * 24 + d) * K + k] = f(f(r[d] - mean[d]) / std[d]);
    }
    const tp = new Float32Array(6 * F), tt = new Float32Array(2 * F);
    for (let k = 0; k < F; k++) {
      const qw = tq[4 * k], qy = tq[4 * k + 2], n = Math.hypot(qw, tq[4 * k + 1], qy, tq[4 * k + 3]), w = qw / n, y = qy / n;
      tp[k] = 1 - 2 * y * y; tp[2 * F + k] = 2 * y * w; tp[4 * F + k] = 1; // rows [1-2y^2, 0, 2yw], [0, 1, 0]
      tt[k] = txz[2 * k]; tt[F + k] = txz[2 * k + 1];
    }
    const noise = new Float32Array(4 * J * 6 * T);
    for (let s = 0; s < 4; s++) noise.set(this.noise[s].subarray(0, J * 6 * T), s * J * 6 * T);
    const t0 = performance.now();
    const x = await this.infer.sample('ours', { past, traj_pose: tp, traj_trans: tt, traj_height, noise });
    const ms = performance.now() - t0;
    const n = this.hop + Math.max(Math.floor(L.future / L.stride) + 3, this.blendMax + 1);
    const R = new Float64Array(216 * n), root = new Float64Array(3 * n);
    for (let fr = 0; fr < n; fr++) {
      const t = K - 1 + fr;
      for (let j = 0; j < 24; j++) repr6dToMat((k) => x[(6 * j + k) * T + t], R, 216 * fr + 9 * j);
      for (let d = 0; d < 3; d++) root[3 * fr + d] = f(f(x[(6 * 24 + d) * T + t] * std[d]) + mean[d]);
      root[3 * fr] = f(root[3 * fr] + piv[0]); root[3 * fr + 1] = f(root[3 * fr + 1] + g0); root[3 * fr + 2] = f(root[3 * fr + 2] + piv[2]);
    }
    c.g0 = g0;
    return { plan: { R, root, n }, ms, x, cond: { past, traj_pose: tp, traj_trans: tt, traj_height, g0 } };
  }

  /** control step j: physics characters -> pi (with the scan) tracks reference steps j+1 .. in MuJoCo; kinematic ->
   * the reference at j+1. Every second step appends the 30 fps frame to G's history. */
  async step(j) {
    const { L } = this, t0 = performance.now(), NJ = L.NJ, fl = L.fall;
    for (const c of this.chars) {
      if (KIN_MODES.has(c.mode)) continue;
      const goal = L.goal(c.state, c.ref, j);
      const { scan } = L.grid.scan(c.state.pos, c.state.rot);
      const a = await this.infer.policy(c.obsHist, goal, scan);
      const aSp = L.setpoint(a, c.ref, j + 1);
      const ctrl = c.data.ctrl;
      for (let i = 0; i < NJ; i++) ctrl[i] = L.scale[i] * aSp[i] + L.q0[i];
      for (let k = 0; k < L.decimation; k++) L.mj.mj_step(L.m, c.data);
      const s1 = L.read(c.data);
      const o1 = L.obsClean(s1, a, new Float32Array(L.OBS));
      c.obsHist.copyWithin(0, L.OBS);
      c.obsHist.set(o1, L.OBS * (L.history - 1));
      c.state = s1;
      c.action = a;
      c.lastA = a; c.lastSp = aSp; c.lastGoal = goal; c.lastScan = scan;
      const bad = !(Number.isFinite(s1.pos[0]) && Number.isFinite(s1.pos[1]) && Number.isFinite(s1.pos[2]) && Number.isFinite(s1.rot[8]));
      const hz = L.heightAbove(s1.pos), down = hz < fl.lying_z || s1.rot[8] < fl.tilt_cos; // the evaluation's rule
      c.downSteps = (c.downSteps ?? 0) + (down ? 1 : 0);
      if (!this.fallRule || bad) c.fell = c.fell || bad || down;
      else { // the page rule: looser, debounced
        const r = this.fallRule, low = hz < r.lying_z || s1.rot[8] < r.tilt_cos;
        c.downFor = low ? (c.downFor ?? 0) + 1 : 0;
        c.fell = c.fell || c.downFor >= Math.round(r.hold * 60);
      }
    }
    for (const c of this.chars) if (KIN_MODES.has(c.mode)) c.state = L.refState(c.ref, j + 1);
    if (j % L.stride === L.stride - 1 && this.history) {
      for (const c of this.chars) {
        c.histR.copyWithin(0, 216);
        c.histRoot.copyWithin(0, 3);
        const o = 216 * (L.K - 1), oo = 3 * (L.K - 1);
        if (!KIN_MODES.has(c.mode)) L.stateToG(c.state.pos, c.state.rot, c.state.q, c.histR, o, c.histRoot, oo);
        else {
          const fr = (j + 1) / L.stride;
          c.histR.set(c.prev.R.subarray(216 * fr, 216 * fr + 216), o);
          c.histRoot.set(c.prev.root.subarray(3 * fr, 3 * fr + 3), oo);
        }
      }
    }
    this.t += 1;
    this.timing.step_ms = performance.now() - t0;
  }
}
