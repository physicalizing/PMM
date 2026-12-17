// Footprints: the paper video's foot-skate marks (fig:skate,
// results/figure/skate/), the last switch of the shared display row (shared/page.mjs DISPLAY.footprints, on by default).
// A foot is planted while its skate joint (the joint the task's paper skate metric uses: SKATE below) is less than the
// task's threshold above the ground under it. On every planted simulation frame (not per display tick: the playback
// speed and the display's rate do not change the density; paused, nothing new is stamped) the sole outline is stamped
// flat on the ground at OPACITY and kept LIFE s of simulated time: a foot that stays put builds a solid print, a sliding
// foot leaves a smear. The outline = the foot's mesh vertices within BAND of their lowest point (clearance above the
// ground under each), their convex hull (the support points in SIDES directions), LIFT above the ground. One ink for
// every column (--ink: dark on the light floor, light on the dark one), drawn under the characters.
//
// The sole candidates are precomputed once per rig and foot (rigFeet): the mesh vertices whose strongest bone is in the
// foot (the skate joint's parent bone and everything under it) and within CAND of the sole in the bind pose (the rigs'
// bind poses stand on flat feet), thinned to one per VOXEL, each in the local frame of the drive body it moves with, so
// a stamp is a transform + flatten. A Footprints keeps a ring of `cap` stamps in one merged mesh (a fan of SIDES
// triangles each, a birth time per vertex; the vertex shader drops the dead ones) and uploads only the slots it wrote.
//
//   actor.setFootprints(SKATE.loco, { ground })   // shared/rig.mjs, one per character; ground(x, y) m (default flat)
//   actor.prints.stamp(frame, offset, t)          // one simulation frame (drive body poses, as Actor.pose), t in sim s
//   actor.prints.play(P, i, stride, fps)          // offline playback: the frames the playhead passed, up to frame i
//   actor.prints.at(t)                            // every display frame: the clock that ages the stamps
//   actor.prints.clear()                          // reset, a new generation / example (switching it off clears too)
// Characters without a rig (pfnn's capsule PFNN) build their own points and call stampPoints(n, xs, ys, cs, t).

import * as THREE from 'three';
import { cssVar } from './page.mjs';

export const OPACITY = 0.07; // per stamp (the video's 7 %)
export const LIFE = 3; // s of simulated time a stamp stays
export const BAND = 0.025; // m: vertices this close to the lowest one make the outline
export const SIDES = 24; // directions of the outline's support points
const CAND = 0.05; // m above the sole in the bind pose: the candidates
const VOXEL = 0.008; // m: one candidate per cell
const LIFT = 0.002; // m above the ground (plus a polygon offset)
const CAP = 400; // stamps per character: 2 feet x 60 Hz x LIFE, with room
const DEAD = -1e9;

/**
 * Each task's paper skate rule: the planted joint (drive body names, one per foot) and the height (m) of that joint
 * above the ground below which the foot is planted; `lift` (m) on heightfields, whose cells bend under a flat stamp.
 */
export const SKATE = {
  // the paper's skate metric (GEO_FEET / GEO_FOOT_H): Geno's toe joints (ball of the foot), 2.8 cm flat + 1.5
  loco: { joints: ['LeftToeBase', 'RightToeBase'], h: 0.043 },
  // in-betweening: SOMA's toe joints, 2.9 cm flat + 1.5
  between: { joints: ['LeftToeBase', 'RightToeBase'], h: 0.044 },
  // dance: Geno, as in loco
  dance: { joints: ['LeftToeBase', 'RightToeBase'], h: 0.043 },
  // gesture: SMPL-X's ball-of-foot joints, 2.6 cm flat + 1.5
  gesture: { joints: ['left_foot', 'right_foot'], h: 0.04 },
  // terrain: the loco rule, above the ground under the toe (pfnn's Geno too)
  terrain: { joints: ['LeftToeBase', 'RightToeBase'], h: 0.043, lift: 0.008 },
};

const DX = Float64Array.from({ length: SIDES }, (_, k) => Math.cos((2 * Math.PI * k) / SIDES));
const DY = Float64Array.from({ length: SIDES }, (_, k) => Math.sin((2 * Math.PI * k) / SIDES));
const MATERIALS = new Set(); // every print material: the ink follows the colour scheme
const ink = () => new THREE.Color(cssVar('--ink') || '#111111');
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => { for (const m of MATERIALS) m.color.copy(ink()); });

const FEET = new WeakMap(); // rig -> {key: feet}
/**
 * The sole candidates of a webrig-1 rig (shared/rig.mjs Rig), one entry per skate joint: {joint (its drive index), n,
 * bodies (the drive bodies the foot's points move with), slot (per point: its body in `bodies`), local (3 floats per
 * point, in that body's frame)}. Cached per rig.
 */
export function rigFeet(rig, joints) {
  const key = joints.join();
  let cache = FEET.get(rig);
  if (!cache) FEET.set(rig, (cache = {}));
  if (cache[key]) return cache[key];
  const js = rig.js, a = rig.a, nb = rig.nbones, par = rig.parents;
  const names = js.meta?.drive_body_names ?? js.drive_bones.map((b) => js.bones[b]);
  // every bone's matrix relative to the drive body it moves with: driven = the drive offset, the others parent * rest
  const chain = new Array(nb).fill(null), body = new Int32Array(nb).fill(-1);
  const link = (b) => {
    if (chain[b] || body[b] === -2) return;
    const i = rig.driveOf[b];
    if (i >= 0) { chain[b] = rig.drive[i].clone(); body[b] = i; return; }
    body[b] = -2; // no driven ancestor (yet): stays unusable
    if (par[b] < 0) return;
    link(par[b]);
    if (chain[par[b]]) { chain[b] = chain[par[b]].clone().multiply(rig.rest[b]); body[b] = body[par[b]]; }
  };
  for (let b = 0; b < nb; b++) link(b);
  const pos = a.position, nv = pos.length / 3, si = a.skin_index, sw = a.skin_weight;
  const strongest = new Int32Array(nv);
  for (let v = 0; v < nv; v++) {
    let best = 0;
    for (let k = 1; k < 4; k++) if (sw[4 * v + k] > sw[4 * v + best]) best = k;
    strongest[v] = si[4 * v + best];
  }
  const out = joints.map((name) => {
    const j = names.indexOf(name);
    if (j < 0) throw new Error(`footprints: no drive body ${name}`);
    const b = js.drive_bones[j], root = par[b] >= 0 ? par[b] : b;
    const inFoot = (c) => { for (; c >= 0; c = par[c]) if (c === root) return true; return false; };
    const verts = [];
    let lo = Infinity;
    for (let v = 0; v < nv; v++) if (inFoot(strongest[v]) && chain[strongest[v]]) { verts.push(v); lo = Math.min(lo, pos[3 * v + 2]); }
    const seen = new Set(), bodyOf = [], local = [], p = new THREE.Vector3(), M = new THREE.Matrix4();
    for (const v of verts) {
      const x = pos[3 * v], y = pos[3 * v + 1], z = pos[3 * v + 2];
      if (z > lo + CAND) continue;
      const cell = `${Math.floor(x / VOXEL)},${Math.floor(y / VOXEL)},${Math.floor(z / VOXEL)}`;
      if (seen.has(cell)) continue;
      seen.add(cell);
      const c = strongest[v];
      p.set(x, y, z).applyMatrix4(M.multiplyMatrices(chain[c], rig.bindInv[c]));
      bodyOf.push(body[c]);
      local.push(p.x, p.y, p.z);
    }
    const bodies = [...new Set(bodyOf)];
    return { joint: j, n: bodyOf.length, bodies: Int32Array.from(bodies), slot: Int32Array.from(bodyOf.map((x) => bodies.indexOf(x))), local: Float32Array.from(local) };
  });
  cache[key] = out;
  return out;
}

/** the prints' material: flat ink at OPACITY, no depth writes, pulled toward the camera (no fight with the floor);
 * a stamp older than uLife (or born after uNow: a clock that went back) is moved out of the clip volume */
function printMaterial() {
  const m = new THREE.MeshBasicMaterial({ color: ink(), transparent: true, opacity: OPACITY, depthWrite: false, side: THREE.DoubleSide,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -4 });
  const u = { uNow: { value: 0 }, uLife: { value: LIFE } };
  m.userData.uniforms = u;
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nattribute float birth;\nuniform float uNow, uLife;')
      .replace('#include <project_vertex>', '#include <project_vertex>\n{ float age = uNow - birth; if (age < 0.0 || age > uLife) gl_Position = vec4(2.0, 2.0, 2.0, 1.0); }');
  };
  MATERIALS.add(m);
  return m;
}

export class Footprints {
  /** feet: rigFeet(..) (or [] for stampPoints only); h: the skate threshold (m); ground(x, y): m (null = flat z = 0) */
  constructor(feet, { h, ground = null, lift = LIFT, cap = CAP } = {}) {
    Object.assign(this, { feet, h, ground, lift, cap });
    const per = SIDES + 1, nv = cap * per;
    this.pos = new Float32Array(3 * nv);
    this.birth = new Float32Array(nv).fill(DEAD);
    const idx = new Uint16Array(3 * SIDES * cap);
    for (let s = 0, k = 0; s < cap; s++) for (let j = 0; j < SIDES; j++) { idx[k++] = s * per; idx[k++] = s * per + 1 + j; idx[k++] = s * per + 1 + ((j + 1) % SIDES); }
    const geo = new THREE.BufferGeometry();
    this.posAttr = new THREE.BufferAttribute(this.pos, 3).setUsage(THREE.DynamicDrawUsage);
    this.birthAttr = new THREE.BufferAttribute(this.birth, 1).setUsage(THREE.DynamicDrawUsage);
    geo.setAttribute('position', this.posAttr);
    geo.setAttribute('birth', this.birthAttr);
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    this.material = printMaterial();
    const mesh = new THREE.Mesh(geo, this.material);
    mesh.frustumCulled = false;
    mesh.castShadow = mesh.receiveShadow = false;
    mesh.renderOrder = 1; // before the translucent overlays (ghosts, ragdolls), after the opaque floor and bodies
    mesh.visible = false;
    this.object = mesh;
    this.on = false;
    this.next = 0; // the ring's next slot
    this.lo = -1; // slots written since the last upload: [lo, hi], or the whole ring (lo = -2)
    this.hi = -1;
    this.last = -1; // play(): the last frame stamped
    const nmax = Math.max(64, ...feet.map((f) => f.n));
    this.wx = new Float32Array(nmax); this.wy = new Float32Array(nmax); this.wc = new Float32Array(nmax);
    this.R = new Float64Array(12 * Math.max(1, ...feet.map((f) => f.bodies.length))); // per body of a foot: rotation + position
    this.hx = new Float32Array(SIDES); this.hy = new Float32Array(SIDES);
  }

  /** the switch: off hides and clears */
  show(on) {
    this.on = !!on;
    this.object.visible = this.on;
    if (!this.on) this.clear();
  }

  /** every stamp gone (reset, a new generation or example, a jump back in time) */
  clear() {
    this.birth.fill(DEAD);
    this.lo = -2;
    this.last = -1;
    this.flush();
  }

  /** the clock (sim s) that ages the stamps; uploads what was stamped since the last call */
  at(t) {
    this.material.userData.uniforms.uNow.value = t;
    this.flush();
  }

  flush() {
    if (this.lo === -1) return;
    this.upload(this.posAttr, 3);
    this.upload(this.birthAttr, 1);
    this.lo = this.hi = -1;
  }

  /** the written slots of one attribute (w floats per vertex) to the GPU, or all of it */
  upload(attr, w) {
    const per = SIDES + 1;
    attr.clearUpdateRanges();
    if (this.lo >= 0) attr.addUpdateRange(this.lo * per * w, (this.hi - this.lo + 1) * per * w);
    attr.needsUpdate = true;
  }

  groundAt(x, y) { return this.ground ? this.ground(x, y) : 0; }

  /**
   * one simulation frame: frame[offset ..] = the drive bodies' world poses (7 floats each: x y z qw qx qy qz); every
   * foot whose skate joint is below h above the ground leaves its sole outline, born at t
   */
  stamp(frame, offset, t) {
    if (!this.on) return;
    const R = this.R, X = this.wx, Y = this.wy, C = this.wc;
    for (let fi = 0; fi < this.feet.length; fi++) {
      const f = this.feet[fi], k = offset + 7 * f.joint, jx = frame[k], jy = frame[k + 1];
      if (frame[k + 2] - this.groundAt(jx, jy) >= this.h) continue;
      for (let j = 0; j < f.bodies.length; j++) { // the foot's bodies: rotation (row-major 3 x 3) and position
        const o = offset + 7 * f.bodies[j], w = frame[o + 3], x = frame[o + 4], y = frame[o + 5], z = frame[o + 6], r = 12 * j;
        R[r] = 1 - 2 * (y * y + z * z); R[r + 1] = 2 * (x * y - w * z); R[r + 2] = 2 * (x * z + w * y);
        R[r + 3] = 2 * (x * y + w * z); R[r + 4] = 1 - 2 * (x * x + z * z); R[r + 5] = 2 * (y * z - w * x);
        R[r + 6] = 2 * (x * z - w * y); R[r + 7] = 2 * (y * z + w * x); R[r + 8] = 1 - 2 * (x * x + y * y);
        R[r + 9] = frame[o]; R[r + 10] = frame[o + 1]; R[r + 11] = frame[o + 2];
      }
      for (let i = 0; i < f.n; i++) {
        const r = 12 * f.slot[i], lx = f.local[3 * i], ly = f.local[3 * i + 1], lz = f.local[3 * i + 2];
        const x = R[r] * lx + R[r + 1] * ly + R[r + 2] * lz + R[r + 9], y = R[r + 3] * lx + R[r + 4] * ly + R[r + 5] * lz + R[r + 10];
        X[i] = x; Y[i] = y; C[i] = R[r + 6] * lx + R[r + 7] * ly + R[r + 8] * lz + R[r + 11] - this.groundAt(x, y);
      }
      this.stampPoints(f.n, X, Y, C, t);
    }
  }

  /**
   * one stamp from world points: xs / ys (m) and their clearance above the ground cs (m); the points within BAND of the
   * lowest make the outline (the support points in SIDES directions, in order around it), flattened LIFT above the ground
   */
  stampPoints(n, xs, ys, cs, t) {
    if (!this.on || !n) return;
    let lo = Infinity;
    for (let i = 0; i < n; i++) if (cs[i] < lo) lo = cs[i];
    const top = lo + BAND, hx = this.hx, hy = this.hy;
    for (let k = 0; k < SIDES; k++) {
      const c = DX[k], s = DY[k];
      let best = -Infinity;
      for (let i = 0; i < n; i++) {
        if (cs[i] > top) continue;
        const d = xs[i] * c + ys[i] * s;
        if (d > best) { best = d; hx[k] = xs[i]; hy[k] = ys[i]; }
      }
    }
    const s = this.next, per = SIDES + 1, v0 = s * per, P = this.pos;
    this.next = (s + 1) % this.cap;
    let cx = 0, cy = 0;
    for (let k = 0; k < SIDES; k++) {
      const v = 3 * (v0 + 1 + k);
      P[v] = hx[k]; P[v + 1] = hy[k]; P[v + 2] = this.groundAt(hx[k], hy[k]) + this.lift;
      cx += hx[k]; cy += hy[k];
    }
    cx /= SIDES; cy /= SIDES;
    P[3 * v0] = cx; P[3 * v0 + 1] = cy; P[3 * v0 + 2] = this.groundAt(cx, cy) + this.lift;
    this.birth.fill(t, v0, v0 + per);
    if (this.lo === -2) return;
    if (this.lo === -1) { this.lo = this.hi = s; return; }
    if (s === this.hi + 1) this.hi = s;
    else this.lo = -2; // the ring wrapped: upload all of it
  }

  /**
   * offline playback (between, dance, gesture): the playhead is at frame i of P (stride floats per frame, fps): stamps
   * every frame it passed since the last call (a jump forward of more than a second starts afresh at i), clears on a
   * jump back (a seek, the loop). Frame k is born at k / fps.
   */
  play(P, i, stride, fps, offset = 0) {
    if (!this.on) return;
    if (i < this.last) this.clear();
    if (this.last < 0 || i - this.last > fps) this.last = i - 1;
    for (let k = this.last + 1; k <= i; k++) this.stamp(P, k * stride + offset, k / fps);
    this.last = i;
  }
}
