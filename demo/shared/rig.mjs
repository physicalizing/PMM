// webrig-1 characters (tools/webrig.py writes them): a skinned mesh whose bones are posed from MuJoCo body world poses.
//
//   const rig = await loadRig('../shared/assets/geno/geno.json');      // once per character type
//   const actor = rig.actor({ color: '#c2410c' });                      // one per character on screen
//   stage.add(actor.object, column);
//   actor.pose(frame, offset);   // frame: Float32Array of the drive bodies' poses, 7 per body (x y z qw qx qy qz), MuJoCo world
//
// Bones (THREE.Bone) are not in the scene graph: pose() writes each bone's matrixWorld directly (driven bones = body pose
// * drive offset, the others = parent * rest) and the Skeleton turns them into skinning matrices (bone * bind^-1).
// The mesh sits at the origin with an identity bind matrix, so the skinned vertices are world positions.
//
// Display (every page, shared/page.mjs displayOptions): actor.object is a Group holding
//   the skinned mesh         actor.mesh
//   the skeleton             bone lines (every parent -> child) + joint spheres on the driven bones (the simulated
//                            joints; fingers and *End bones only get lines), the role colour darkened, drawn over the
//                            mesh (x-ray: no depth test, rendered after it)
//   the ragdoll (optional)   actor.setRagdoll(desc): the MuJoCo collision geoms of the drive bodies, desc = the worker's
//                            shared/runtime.mjs geomDescription(m, bodies), posed from the same frames
//   the footprints (optional) actor.setFootprints(rule, { ground }): shared/prints.mjs, the sole outline stamped on the
//                            ground on planted simulation frames (the page calls actor.prints.stamp / play / at)
//   actor.setDisplay({ mesh, skeleton, ragdoll, footprints })   which of them show; with the mesh and the ragdoll both
//                            on, the ragdoll is a second figure beside the character (BESIDE: shared/stage.mjs moves
//                            it BESIDE_M along each column camera's right before that column renders, and the column's
//                            camera centres between the two); the ragdoll alone stands in place of the mesh
// A standalone Ragdoll (new Ragdoll(desc, {color}); .object; .pose(frame, offset)) is there for pages without a rig.

import * as THREE from 'three';
import { fetchBytes, fetchJSON, f32, u16, u32 } from './fetch.mjs';
import { Footprints, rigFeet } from './prints.mjs';

const T = { f32, u16, u32 };
const CLAY = new THREE.Color('#d9d5cc');
const XRAY = 10; // renderOrder of the skeleton: after the mesh
/** actor -> its ragdoll while it shows beside the actor (mesh and ragdoll both on); shared/stage.mjs places them */
export const BESIDE = new Map();
export const BESIDE_M = 0.95; // m between a character and its ragdoll, along the camera's right
const _q = new THREE.Quaternion(), _p = new THREE.Vector3(), _one = new THREE.Vector3(1, 1, 1), _m = new THREE.Matrix4();

const poseMatrix = (a, k, out) => out.compose(_p.set(a[k], a[k + 1], a[k + 2]), _q.set(a[k + 4], a[k + 5], a[k + 6], a[k + 3]), _one);

/**
 * Display-rate interpolation between two frames of body poses (7 floats per body: x y z qw qx qy qz): positions lerp,
 * rotations nlerp along the shorter arc. Pages draw at the display rate (often 120 Hz) while frames come at 60 Hz or
 * in bursts; showing the latest frame as is makes the character step while the follow camera glides (a double image).
 * out[oo ..] = (1 - alpha) * a[oa ..] + alpha * b[ob ..] for nb bodies; returns out.
 */
export function lerpFrame(out, a, oa, b, ob, nb, alpha, oo = 0) {
  const u = 1 - alpha;
  for (let i = 0; i < nb; i++) {
    const ka = oa + 7 * i, kb = ob + 7 * i, ko = oo + 7 * i;
    out[ko] = u * a[ka] + alpha * b[kb];
    out[ko + 1] = u * a[ka + 1] + alpha * b[kb + 1];
    out[ko + 2] = u * a[ka + 2] + alpha * b[kb + 2];
    const s = a[ka + 3] * b[kb + 3] + a[ka + 4] * b[kb + 4] + a[ka + 5] * b[kb + 5] + a[ka + 6] * b[kb + 6] < 0 ? -alpha : alpha;
    let w = u * a[ka + 3] + s * b[kb + 3], x = u * a[ka + 4] + s * b[kb + 4], y = u * a[ka + 5] + s * b[kb + 5], z = u * a[ka + 6] + s * b[kb + 6];
    const n = 1 / Math.hypot(w, x, y, z);
    out[ko + 3] = w * n; out[ko + 4] = x * n; out[ko + 5] = y * n; out[ko + 6] = z * n;
  }
  return out;
}

export async function loadRig(url, onProgress) {
  const js = await fetchJSON(url);
  if (js.format !== 'webrig-1') throw new Error(`${url}: not a webrig-1 file`);
  const bytes = await fetchBytes(new URL(js.bin, new URL(url, location.href)).href, onProgress);
  const a = {};
  for (const [k, [off, dt, shape]] of Object.entries(js.arrays)) a[k] = T[dt](bytes, off, shape.reduce((x, y) => x * y, 1));
  return new Rig(js, a);
}

export class Rig {
  constructor(js, a) {
    this.js = js;
    this.a = a;
    this.nbones = js.bones.length;
    this.parents = Int32Array.from(js.parents);
    this.driveBodies = Int32Array.from(js.drive_bodies); // the worker's bodyPoses() order
    this.driveOf = new Int32Array(this.nbones).fill(-1);
    js.drive_bones.forEach((b, i) => { this.driveOf[b] = i; });
    this.localBones = Int32Array.from(js.local_bones || []); // bones that may take per-frame local rotations (pose(.., locals))
    this.localOf = new Int32Array(this.nbones).fill(-1);
    this.localBones.forEach((b, i) => { this.localOf[b] = i; });
    this.drive = Array.from({ length: js.drive_bones.length }, (_, i) => poseMatrix(a.drive, 7 * i, new THREE.Matrix4()));
    this.rest = Array.from({ length: this.nbones }, (_, b) => poseMatrix(a.rest, 7 * b, new THREE.Matrix4()));
    this.bindInv = Array.from({ length: this.nbones }, (_, b) => poseMatrix(a.bind, 7 * b, new THREE.Matrix4()).invert());
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(a.position, 3));
    g.setAttribute('normal', new THREE.BufferAttribute(a.normal, 3));
    g.setAttribute('skinIndex', new THREE.BufferAttribute(a.skin_index, 4));
    g.setAttribute('skinWeight', new THREE.BufferAttribute(a.skin_weight, 4));
    g.setIndex(new THREE.BufferAttribute(a.index, 1));
    this.geometry = g;
  }

  /** A posable character sharing this rig's geometry. opts: {color (a role colour, softened toward clay unless
   * soften = 0), roughness, opacity, castShadow (false for ghosts)} */
  actor({ color = '#888888', soften = 0.38, roughness = 0.7, metalness = 0, opacity = 1, castShadow = true } = {}) {
    const c = new THREE.Color(color).lerp(CLAY, soften);
    const a = new Actor(this, new THREE.MeshStandardMaterial({ color: c, roughness, metalness, transparent: opacity < 1, opacity, depthWrite: opacity >= 1 }),
      { color, soften, castShadow });
    a.mesh.castShadow = castShadow;
    return a;
  }

  /** the rig's height (bind pose extent along z), for sizing the skeleton's joints */
  get height() {
    if (this._h == null) {
      const b = this.a.bind;
      let lo = Infinity, hi = -Infinity;
      for (let i = 0; i < this.nbones; i++) { lo = Math.min(lo, b[7 * i + 2]); hi = Math.max(hi, b[7 * i + 2]); }
      this._h = this.js.meta?.height ?? Math.max(hi - lo, 0.5);
    }
    return this._h;
  }
}

export class Actor {
  constructor(rig, material, { color = '#888888', soften = 0.38, castShadow = true } = {}) {
    this.rig = rig;
    this.bones = Array.from({ length: rig.nbones }, () => {
      const b = new THREE.Bone();
      b.matrixAutoUpdate = false;
      b.matrixWorldAutoUpdate = false;
      return b;
    });
    const skeleton = new THREE.Skeleton(this.bones, rig.bindInv);
    const mesh = new THREE.SkinnedMesh(rig.geometry, material);
    mesh.bind(skeleton, new THREE.Matrix4());
    mesh.frustumCulled = false;
    mesh.castShadow = true;
    mesh.receiveShadow = false;
    this.mesh = mesh;
    this.material = material;
    this.base = { opacity: material.opacity, transparent: material.transparent, depthWrite: material.depthWrite, castShadow };
    this.display = { mesh: true, skeleton: false, ragdoll: false, footprints: false };
    this.prints = null;
    this.color = new THREE.Color(color);
    this.soften = soften;
    this.skel = new SkeletonLines(rig, this.color);
    this.object = new THREE.Group();
    this.object.add(mesh, this.skel.object);
    this.ragdoll = null;
    this.root = new THREE.Vector3(); // the first drive body's position (cameras follow it)
    this._frame = null;
    this._offset = 0;
  }

  /** the role colour (a fall turns it red): the mesh softened toward clay, the skeleton darkened, the ragdoll clay-tinted */
  setColor(c, soften = this.soften) {
    this.color.set(c);
    this.soften = soften;
    this.material.color.copy(this.color).lerp(CLAY, soften);
    this.skel.setColor(this.color);
    this.ragdoll?.setColor(this.color);
  }

  /** builds the ragdoll from a geomDescription (shared/runtime.mjs, posted by the worker); its layers follow the actor's
   * (stage.add may have run already) */
  setRagdoll(desc) {
    if (this.ragdoll) this.object.remove(this.ragdoll.object);
    this.ragdoll = new Ragdoll(desc, { color: this.color, castShadow: this.base.castShadow });
    const mask = this.mesh.layers.mask;
    this.ragdoll.object.traverse((o) => { o.layers.mask = mask; });
    this.object.add(this.ragdoll.object);
    if (this._frame) this.ragdoll.pose(this._frame, this._offset);
    this.setDisplay({});
    return this.ragdoll;
  }

  /** footprints (shared/prints.mjs) under this character: rule = a SKATE entry ({joints, h, lift}), opts.ground(x, y)
   * for heightfields; the sole outline comes from the rig, once; layers follow the actor's (as setRagdoll) */
  setFootprints(rule, { ground = null } = {}) {
    if (this.prints) this.object.remove(this.prints.object);
    this.prints = new Footprints(rigFeet(this.rig, rule.joints), { h: rule.h, lift: rule.lift, ground });
    this.prints.object.layers.mask = this.mesh.layers.mask;
    this.object.add(this.prints.object);
    this.setDisplay({});
    return this.prints;
  }

  /** which parts show: { mesh, skeleton, ragdoll, footprints } (missing keys keep their value); mesh + ragdoll = the
   * ragdoll beside the character (BESIDE), ragdoll alone = the ragdoll in its place; the skeleton is drawn over the
   * mesh; footprints off clears them */
  setDisplay(d) {
    Object.assign(this.display, d);
    const { mesh, skeleton, ragdoll, footprints } = this.display, rd = ragdoll && !!this.ragdoll;
    this.mesh.visible = !!mesh;
    this.skel.object.visible = !!skeleton;
    if (this.prints && this.prints.on !== !!footprints) this.prints.show(footprints);
    if (this.ragdoll) {
      this.ragdoll.object.visible = rd;
      if (mesh && rd) BESIDE.set(this, this.ragdoll);
      else { BESIDE.delete(this); this.ragdoll.object.position.set(0, 0, 0); }
    }
    if (skeleton) this.skel.update(this.bones);
    if (rd && this._frame) this.ragdoll.pose(this._frame, this._offset);
  }

  /**
   * frame: drive bodies' world poses, 7 floats each, starting at frame[offset].
   * locals (optional): per-frame local rotations of the rig's `local_bones` (e.g. fingers that are generated but not
   * simulated), 4 floats (qw qx qy qz) each from locals[localOffset]; they replace the rest rotation, the rest
   * translation stays.
   */
  pose(frame, offset = 0, locals = null, localOffset = 0) {
    const { rig, bones } = this;
    for (let b = 0; b < rig.nbones; b++) {
      const i = rig.driveOf[b], M = bones[b].matrixWorld;
      if (i >= 0) M.multiplyMatrices(poseMatrix(frame, offset + 7 * i, _m), rig.drive[i]);
      else {
        const p = rig.parents[b], l = locals ? rig.localOf[b] : -1;
        let L = rig.rest[b];
        if (l >= 0) {
          const k = localOffset + 4 * l, r = rig.a.rest, t = 7 * b;
          L = _m.compose(_p.set(r[t], r[t + 1], r[t + 2]), _q.set(locals[k + 1], locals[k + 2], locals[k + 3], locals[k]), _one);
        }
        if (p < 0) M.copy(L);
        else M.multiplyMatrices(bones[p].matrixWorld, L);
      }
    }
    this.root.set(frame[offset], frame[offset + 1], frame[offset + 2]);
    this._frame = frame;
    this._offset = offset;
    if (this.display.skeleton) this.skel.update(bones);
    if (this.ragdoll && this.display.ragdoll) this.ragdoll.pose(frame, offset);
  }
}

/** the skeleton of an actor: one line per bone (parent -> child) and a sphere per driven bone, over the mesh (x-ray) */
class SkeletonLines {
  constructor(rig, color) {
    this.parents = rig.parents;
    this.seg = [];
    for (let b = 0; b < rig.nbones; b++) if (rig.parents[b] >= 0) this.seg.push(b);
    this.joints = Int32Array.from(rig.js.drive_bones);
    const lineMat = new THREE.LineBasicMaterial({ depthTest: false, depthWrite: false, transparent: true });
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(this.seg.length * 6), 3));
    this.lines = new THREE.LineSegments(geo, lineMat);
    const r = 0.009 * rig.height; // ~1.5 cm on a 1.7 m rig
    this.spheres = new THREE.InstancedMesh(new THREE.SphereGeometry(r, 12, 8), new THREE.MeshBasicMaterial({ depthTest: false, depthWrite: false, transparent: true }),
      this.joints.length);
    for (const o of [this.lines, this.spheres]) { o.frustumCulled = false; o.renderOrder = XRAY; o.castShadow = false; }
    this.spheres.renderOrder = XRAY + 1;
    this.object = new THREE.Group();
    this.object.add(this.lines, this.spheres);
    this.object.visible = false;
    this.setColor(color);
  }

  /** the role colour, darkened so the lines read against a mesh of the same hue */
  setColor(c) { this.lines.material.color.copy(c).multiplyScalar(0.55); this.spheres.material.color.copy(c).multiplyScalar(0.45); }

  update(bones) {
    const pos = this.lines.geometry.attributes.position.array, e = (b) => bones[b].matrixWorld.elements;
    this.seg.forEach((b, k) => {
      const a = e(this.parents[b]), c = e(b), o = 6 * k;
      pos[o] = a[12]; pos[o + 1] = a[13]; pos[o + 2] = a[14]; pos[o + 3] = c[12]; pos[o + 4] = c[13]; pos[o + 5] = c[14];
    });
    this.lines.geometry.attributes.position.needsUpdate = true;
    this.joints.forEach((b, k) => { const c = e(b); _m.makeTranslation(c[12], c[13], c[14]); this.spheres.setMatrixAt(k, _m); });
    this.spheres.instanceMatrix.needsUpdate = true;
  }
}

/**
 * The ragdoll: one mesh per MuJoCo collision geom of a geomDescription (shared/runtime.mjs: {geoms: [{type, size, body,
 * pos, quat}]}, body = index into the frame's drive bodies, pos / quat in the body frame), posed from the same body-pose
 * frames as the actor: world = body pose * local. Capsules, spheres, boxes, cylinders and ellipsoids (MuJoCo types 3,
 * 2, 6, 5, 4); planes, height fields and meshes are skipped. Flat clay-tinted role colour.
 */
export class Ragdoll {
  constructor(desc, { color = '#888888', tint = 0.4, castShadow = true } = {}) {
    this.tint = tint;
    this.material = new THREE.MeshStandardMaterial({ color: new THREE.Color(color).lerp(CLAY, tint), roughness: 0.85, metalness: 0 });
    this.object = new THREE.Group();
    this.parts = [];
    for (const g of desc.geoms) {
      const geo = geomGeometry(g.type, g.size);
      if (!geo) continue;
      const m = new THREE.Mesh(geo, this.material);
      m.matrixAutoUpdate = false;
      m.castShadow = castShadow;
      m.frustumCulled = false;
      this.object.add(m);
      const local = new THREE.Matrix4().compose(new THREE.Vector3(...g.pos), new THREE.Quaternion(g.quat[1], g.quat[2], g.quat[3], g.quat[0]), _one);
      this.parts.push({ mesh: m, body: g.body, local });
    }
  }

  setColor(c) { this.material.color.set(c).lerp(CLAY, this.tint); }

  /** frame: the drive bodies' world poses (7 floats each) from frame[offset], as Actor.pose */
  pose(frame, offset = 0) {
    for (const { mesh, body, local } of this.parts) {
      mesh.matrix.multiplyMatrices(poseMatrix(frame, offset + 7 * body, _m), local);
      mesh.matrixWorldNeedsUpdate = true;
    }
  }
}

/** a MuJoCo geom's shape, in its own frame (z = the capsule / cylinder axis); size as mjModel.geom_size */
function geomGeometry(type, [a, b, c]) {
  let g = null;
  if (type === 3) g = new THREE.CapsuleGeometry(a, 2 * b, 6, 14).rotateX(Math.PI / 2);
  else if (type === 2) g = new THREE.SphereGeometry(a, 18, 12);
  else if (type === 6) g = new THREE.BoxGeometry(2 * a, 2 * b, 2 * c);
  else if (type === 5) g = new THREE.CylinderGeometry(a, a, 2 * b, 18).rotateX(Math.PI / 2);
  else if (type === 4) g = new THREE.SphereGeometry(1, 18, 12).scale(a, b, c);
  return g;
}
