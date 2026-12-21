// The PFNN page: the official PFNN next to PFNN's procedure on Geno, same joystick, same heightmap. Keyboard / gamepad
// / touch stick -> the worker (worker.mjs: two pfnn.mjs runtimes, the Geno readout) -> two columns (shared/stage.mjs
// split screen), left to right: PFNN (official), the release network drawn as a capsule figure at its predicted joints;
// Ours (PFNN procedure on Geno), the Geno network read out to a Geno qpos (ik by default) on the skinned Geno (in
// physics by default, below). Footprints (the display row's last switch, shared/prints.mjs): the loco skate rule above
// the ground under the toe on both; PFNN's capsule feet stamp the hull of their heel and toe spheres. The heightmap is
// drawn from the very lattice both networks sample (PFNN's 3.94 cm cells, mirror-tiled), hillshaded with 0.25 m / 1 m
// contours as on the terrain page. Layout as the locomotion / terrain pages: adjustable things in the left column, the
// input HUD and the display row in the viewer.
// Keys: WASD move (away from the camera), Shift run (jog, 3 m/s), Space sprint (jog, 4.5 m/s), F strafe (face the
// camera), C crouch, Q / E turn the camera, 1 / 2 characters (PFNN, ours: the on-screen order), M next map, R / O home,
// P pause, K foot contact (both: PFNN's demo IK / ours' contact locks; off by default), X ours: ik / fk readout, T
// trajectory, U overlays, H HUD.
//
// URL: ?map=hmap_004|hmap_007|hmap_013|hmap_000, ?show=pfnn,ours, ?contact=1 (foot IK on),
// ?readout=fk, ?script=<name> (scripted input, for tests), ?touch.
//
// Ours: G only / G + physics (key G, ?ours=g|phys, default physics): in physics the
// network's G plans as the physics evaluation runs it and the pi trained with it executes in MuJoCo on the same
// map (worker.mjs, phys/); the skinned Geno is the simulated state (no readout, no foot IK); the HUD counts falls.
// ?fallwait=<s> (default 1; 0 = get up at once, as the evaluation). Falls on the page: the looser,
// debounced rule (terrain/core.mjs PAGE_FALL: root < 0.15 m or pelvis past cos 0.2, held 0.5 s); ?fall=evaluation = the
// paper's (0.25 m / cos 0.4, at once). ?edge=<m>: how close to the map's border before both go home.
//
// Runtime (control.mjs RUNTIMES; both characters, G only and G in physics alike): the page's default gait blend
// 0.3 per frame; ?runtime=original (left panel: "PFNN original parameters") = the demo's runtime bit for bit (gait 0.1,
// no assist); responsive turning (key V, ?responsive=1, off by default): the facing assist 2.5 % per frame. The HUD's
// speeds are measured (each root over the last 0.5 s). Input goes to the worker on every key event and every frame.

import * as THREE from 'three';
import { chrome, $, el, loadingPanel, cssVar, roleSwitch, displayOptions, list, paperLink } from '../shared/page.mjs';
import { MOBILE } from '../shared/runtime.mjs';
import { prefetch } from '../shared/prefetch.mjs';
import { Stage } from '../shared/stage.mjs';
import { BESIDE, BESIDE_M, loadRig, lerpFrame } from '../shared/rig.mjs';
import { Footprints, SKATE } from '../shared/prints.mjs';
import { InputScript } from '../loco/control.mjs';
import { Heightmap } from './pfnn.mjs';
import { SCRIPTS, DEFAULT_AZIMUTH } from './control.mjs';

const DELAY = 2 / 60; // s: the render time trails the newest frame by this much
const RING = 12;
const CAM_CLEAR = 0.6; // m: the camera stays this far above the ground under it
const CHUNK = 255; // cells per terrain mesh chunk (256^2 vertices: 16-bit indices)
const VIEW = ['pfnn', 'ours']; // on screen left to right (keys 1, 2): the official PFNN, then ours
// PFNN's capsule feet (metrics.mjs): [foot (heel) joint, toe joint] per side, the sole 5 cm below
// the heel joint and 4 cm below the toe joint; planted while the toe joint is less than its flat-sole height + 1.5 cm
// (the loco rule on PFNN's body: 5.5 cm) above the ground; a print = the hull of the heel and toe spheres' discs
const PFNN_FEET = [[4, 5], [9, 10]], PFNN_SOLE = [0.05, 0.04], PFNN_PLANT = 0.055, PFNN_R = 0.03, DISC = 12;
const TITLE = { ours: 'Ours (PFNN procedure on Geno)', pfnn: 'PFNN (official)' };
const ROLE = { ours: '--role-kin', pfnn: '--role-base' };
const ORANGE = new THREE.Color('#ffa100');
const ARROW = new THREE.ConeGeometry(0.02, 0.22, 10).translate(0, 0.11, 0).rotateZ(-Math.PI / 2);
const DOT = new THREE.SphereGeometry(0.025, 10, 8);

// ---------------------------------------------------------------------------------------------------------- stage
/** shared Stage whose cameras also follow the ground's height (smoothed) and stay above the terrain (terrain page) */
class TerrainStage extends Stage {
  constructor(view, opts) { super(view, opts); this.floor.visible = false; this.groundAt = () => 0; }

  frame() {
    const now = performance.now(), dt = Math.min(0.1, (now - this.lastT) / 1000);
    this.lastT = now;
    this.onFrame?.(dt);
    const H = this.view.clientHeight, o = this.orbit;
    const k = this.mode === 'follow' ? 1 - Math.exp(-dt * 6) : 0, kz = this.mode === 'follow' ? 1 - Math.exp(-dt * 3) : 0;
    const off = new THREE.Vector3(Math.cos(o.elevation) * Math.cos(o.azimuth), Math.cos(o.elevation) * Math.sin(o.azimuth), Math.sin(o.elevation)).multiplyScalar(o.distance);
    const right = new THREE.Vector3(-off.y, off.x, 0).normalize();
    for (const c of this.columns) {
      let sx = 0, sy = 0;
      for (const a of BESIDE.keys()) if (a.root === c.target) { sx = (right.x * BESIDE_M) / 2; sy = (right.y * BESIDE_M) / 2; break; }
      c.look.x += (c.target.x + sx - c.look.x) * k;
      c.look.y += (c.target.y + sy - c.look.y) * k;
      const gz = this.groundAt(c.look.x, c.look.y);
      if (c.lookZ == null || this.snapZ) c.lookZ = gz;
      c.lookZ += (gz - c.lookZ) * kz;
      const cam = c.camera;
      this.setupCamera(c, H);
      const at = new THREE.Vector3(c.look.x, c.look.y, c.lookZ + o.height);
      cam.position.copy(at).add(off);
      const floor = this.groundAt(cam.position.x, cam.position.y) + CAM_CLEAR;
      if (cam.position.z < floor) cam.position.z = floor;
      cam.lookAt(at);
      for (const r of BESIDE.values()) r.object.position.copy(right).multiplyScalar(BESIDE_M);
      this.sun.position.copy(at).addScaledVector(this.sunDir, 8);
      this.sun.target.position.copy(at);
      this.sun.target.updateMatrixWorld();
      this.renderer.setViewport(c.x, 0, c.w, H);
      this.renderer.setScissor(c.x, 0, c.w, H);
      this.renderer.render(this.scene, cam);
    }
    this.snapZ = false;
    if (!this.columns.length) { this.renderer.setScissor(0, 0, this.view.clientWidth, H); this.renderer.clear(); }
  }

  snap() { super.snap(); this.snapZ = true; }
}

/** the heightmap as meshes: one vertex per lattice point of the (tiled) map, MuJoCo frame (x = PFNN z, y = PFNN x, m),
 * in chunks of CHUNK cells (frustum-culled, 16-bit indices), normals from central differences (no seams) */
function terrainMeshes(g, material) {
  const { data, w, h, offset, hscale, vscale } = g, cx = Math.trunc(w / 2), cz = Math.trunc(h / 2), s = hscale / 100;
  const Z = (X, Y) => (vscale * (data[Math.min(Math.max(X, 0), w - 1) * h + Math.min(Math.max(Y, 0), h - 1)] - offset)) / 100;
  const group = new THREE.Group();
  for (let X0 = 0; X0 < w - 1; X0 += CHUNK) for (let Y0 = 0; Y0 < h - 1; Y0 += CHUNK) {
    const nr = Math.min(CHUNK, w - 1 - X0) + 1, nc = Math.min(CHUNK, h - 1 - Y0) + 1; // rows = X (MuJoCo y), columns = Y (MuJoCo x)
    const pos = new Float32Array(3 * nr * nc), nrm = new Float32Array(3 * nr * nc);
    for (let r = 0, i = 0; r < nr; r++) for (let c = 0; c < nc; c++, i++) {
      const X = X0 + r, Y = Y0 + c;
      pos[3 * i] = (Y - cz) * s; pos[3 * i + 1] = (X - cx) * s; pos[3 * i + 2] = Z(X, Y);
      const dzx = (Z(X, Y + 1) - Z(X, Y - 1)) / (2 * s), dzy = (Z(X + 1, Y) - Z(X - 1, Y)) / (2 * s), n = Math.hypot(dzx, dzy, 1);
      nrm[3 * i] = -dzx / n; nrm[3 * i + 1] = -dzy / n; nrm[3 * i + 2] = 1 / n;
    }
    const idx = new Uint16Array(6 * (nr - 1) * (nc - 1));
    let k = 0;
    for (let r = 0; r < nr - 1; r++) for (let c = 0; c < nc - 1; c++) {
      const a = r * nc + c, b = a + 1, d = a + nc, e = d + 1;
      idx[k++] = a; idx[k++] = b; idx[k++] = e;
      idx[k++] = a; idx[k++] = e; idx[k++] = d;
    }
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
    geo.setAttribute('normal', new THREE.BufferAttribute(nrm, 3));
    geo.setIndex(new THREE.BufferAttribute(idx, 1));
    geo.computeBoundingSphere();
    const mesh = new THREE.Mesh(geo, material);
    mesh.receiveShadow = true;
    group.add(mesh);
  }
  return group;
}

/** the terrain page's material: the floor's 1 m checker darkened with the slope, a fixed north-west hillshade, height
 * contours every 0.25 m and 1 m and the 1 m grid, antialiased by screen-space derivatives */
function terrainMaterial() {
  const m = new THREE.MeshStandardMaterial({ roughness: 0.95, metalness: 0 });
  const u = { uA: { value: new THREE.Color() }, uB: { value: new THREE.Color() }, uSteep: { value: new THREE.Color() },
    uMajor: { value: new THREE.Color() }, uMinor: { value: new THREE.Color() }, uGrid: { value: new THREE.Color() } };
  m.userData.theme = () => {
    const col = (name, fb) => new THREE.Color(cssVar(name) || fb);
    u.uA.value.copy(col('--scene-floor', '#d9d7d0')); u.uB.value.copy(col('--scene-floor-2', '#d2d0c8'));
    u.uSteep.value.copy(col('--terrain-steep', '#b9b2a3'));
    u.uMajor.value.copy(col('--terrain-contour', '#a9a69c')); u.uMinor.value.copy(col('--terrain-contour-minor', '#c4c1b8'));
    u.uGrid.value.copy(col('--scene-grid-minor', '#cbc9c1'));
  };
  m.userData.theme();
  m.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, u);
    sh.vertexShader = sh.vertexShader
      .replace('#include <common>', '#include <common>\nvarying vec3 vW;\nvarying vec3 vNw;')
      .replace('#include <begin_vertex>', '#include <begin_vertex>\nvW = (modelMatrix * vec4(position, 1.0)).xyz;\nvNw = normalize(mat3(modelMatrix) * normal);');
    sh.fragmentShader = sh.fragmentShader
      .replace('#include <common>', `#include <common>
varying vec3 vW;
varying vec3 vNw;
uniform vec3 uA, uB, uSteep, uMajor, uMinor, uGrid;
float iso(float x, float halfWidth) {
  float w = max(fwidth(x), 1e-5);
  float g = abs(fract(x - 0.5) - 0.5) / w;
  return (1.0 - smoothstep(halfWidth - 0.5, halfWidth + 0.5, g)) * (1.0 - smoothstep(0.15, 0.5, w));
}
float gridLine(vec2 p, float halfWidth) {
  vec2 w = max(fwidth(p), vec2(1e-5));
  vec2 g = abs(fract(p - 0.5) - 0.5) / w;
  float line = 1.0 - smoothstep(halfWidth - 0.5, halfWidth + 0.5, min(g.x, g.y));
  return line * (1.0 - smoothstep(0.12, 0.4, max(w.x, w.y)));
}`)
      .replace('#include <color_fragment>', `#include <color_fragment>
{
  vec2 w = fwidth(vW.xy);
  float checker = mod(floor(vW.x) + floor(vW.y), 2.0);
  vec3 c = mix(mix(uA, uB, checker), 0.5 * (uA + uB), smoothstep(0.05, 0.25, max(w.x, w.y)));
  vec3 n = normalize(vNw);
  float slope = 1.0 - clamp(n.z, 0.0, 1.0);
  c = mix(c, uSteep, 0.85 * smoothstep(0.02, 0.4, slope));
  float hs = dot(n, normalize(vec3(-0.542, 0.542, 0.643)));
  c *= clamp(1.0 + 1.25 * (hs - 0.643), 0.5, 1.18);
  c = mix(c, uGrid, 0.45 * gridLine(vW.xy, 0.6));
  // contours 1.3 mm off the round heights: a perfectly flat map at z = 0 (hmap_000) is not one big contour line
  float zc = vW.z + 0.0013;
  c = mix(c, uMinor, 0.85 * iso(zc * 4.0, 0.65));
  c = mix(c, uMajor, iso(zc, 1.0));
  diffuseColor.rgb = c;
}`);
  };
  return m;
}

/** PFNN's own skeleton as a clean capsule figure: a sphere per joint, a capsule per bone (parent -> child), drawn at
 * the joint positions the worker sends (MuJoCo frame m) */
class CapsuleFigure {
  constructor(parents, color, { joint = 0.03, bone = 0.024 } = {}) {
    this.parents = Int32Array.from(parents);
    this.n = parents.length;
    this.bones = [];
    for (let i = 0; i < this.n; i++) if (this.parents[i] >= 0) this.bones.push(i);
    this.material = new THREE.MeshStandardMaterial({ roughness: 0.7, metalness: 0 });
    this.setColor(color);
    this.jointMesh = new THREE.InstancedMesh(new THREE.SphereGeometry(joint, 16, 12), this.material, this.n);
    this.boneMesh = new THREE.InstancedMesh(new THREE.CylinderGeometry(bone, bone, 1, 14, 1, true).rotateX(Math.PI / 2), this.material, this.bones.length);
    this.object = new THREE.Group();
    for (const o of [this.jointMesh, this.boneMesh]) { o.castShadow = true; o.frustumCulled = false; this.object.add(o); }
    this.root = new THREE.Vector3();
    this._m = new THREE.Matrix4(); this._q = new THREE.Quaternion(); this._a = new THREE.Vector3(); this._b = new THREE.Vector3(); this._s = new THREE.Vector3(); this._z = new THREE.Vector3(0, 0, 1);
  }

  setColor(c) { this.material.color.set(c).lerp(new THREE.Color('#d9d5cc'), 0.3); }

  pose(p) {
    const { _m: M, _q: Q, _a: A, _b: B, _s: S } = this;
    for (let i = 0; i < this.n; i++) this.jointMesh.setMatrixAt(i, M.makeTranslation(p[3 * i], p[3 * i + 1], p[3 * i + 2]));
    this.bones.forEach((i, k) => {
      const j = this.parents[i];
      A.set(p[3 * j], p[3 * j + 1], p[3 * j + 2]); B.set(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
      const len = A.distanceTo(B);
      if (len < 1e-4) { this.boneMesh.setMatrixAt(k, M.makeScale(0, 0, 0)); return; }
      Q.setFromUnitVectors(this._z, B.clone().sub(A).divideScalar(len));
      this.boneMesh.setMatrixAt(k, M.compose(A.add(B).multiplyScalar(0.5), Q, S.set(1, 1, len)));
    });
    this.jointMesh.instanceMatrix.needsUpdate = this.boneMesh.instanceMatrix.needsUpdate = true;
    this.root.set(p[0], p[1], p[2]);
  }
}

/** a trajectory drawing: the runtime's 12 samples (every 10th of 120: 1 s past, 1 s future) on the ground, a dot and a
 * facing arrow each, the future ones in the character's colour */
function trajObject(color) {
  const group = new THREE.Group(), ink = new THREE.Color(cssVar('--ink') || '#111'), col = new THREE.Color(color);
  const line = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(36), 3)), new THREE.LineBasicMaterial({ color: ink }));
  const dots = new THREE.InstancedMesh(DOT, new THREE.MeshBasicMaterial(), 12), arrows = new THREE.InstancedMesh(ARROW, new THREE.MeshBasicMaterial(), 12);
  for (let k = 0; k < 12; k++) { dots.setColorAt(k, k < 6 ? ink : col); arrows.setColorAt(k, k < 6 ? ink : ORANGE); }
  for (const o of [line, dots, arrows]) { o.frustumCulled = false; o.castShadow = false; group.add(o); }
  return { group, line, dots, arrows };
}
const _mx = new THREE.Matrix4(), _qa = new THREE.Quaternion(), _va = new THREE.Vector3(), _one = new THREE.Vector3(1, 1, 1), _ez = new THREE.Vector3(0, 0, 1);
function drawTraj(tr, a) {
  const pos = tr.line.geometry.attributes.position.array, lift = 0.03;
  for (let k = 0; k < 12; k++) {
    pos[3 * k] = a[5 * k]; pos[3 * k + 1] = a[5 * k + 1]; pos[3 * k + 2] = a[5 * k + 2] + lift;
    _va.set(a[5 * k], a[5 * k + 1], a[5 * k + 2] + lift);
    tr.dots.setMatrixAt(k, _mx.makeTranslation(_va.x, _va.y, _va.z));
    _qa.setFromAxisAngle(_ez, Math.atan2(a[5 * k + 4], a[5 * k + 3]));
    tr.arrows.setMatrixAt(k, _mx.compose(_va, _qa, _one));
  }
  tr.line.geometry.attributes.position.needsUpdate = true;
  tr.dots.instanceMatrix.needsUpdate = tr.arrows.instanceMatrix.needsUpdate = true;
}

// ---------------------------------------------------------------------------------------------------------- page
chrome({ task: 'pfnn' });
await prefetch(); // this tab's files, once
const q = new URLSearchParams(location.search);
const view = $('#view');
const stage = new TerrainStage(view, { azimuth: DEFAULT_AZIMUTH, elevation: 0.36 });
const panel = loadingPanel(view, 'Loading the PFNN comparison', [['rig', 'Character'], ['runtime', 'Kinematics (MuJoCo)'], ['models', 'Networks'], ['tables', 'Phase tables'], ['physics', 'Tracker (π)'], ['map', 'Heightmap']]);
const colors = Object.fromEntries(Object.entries(ROLE).map(([k, v]) => [k, cssVar(v)]));
const rig = await loadRig('../shared/assets/geno/geno.json', (r, t) => panel.set('rig', t ? r / t : 0, `${(r / 1e6).toFixed(2)} MB`));
panel.done('rig');
const nb = rig.driveBodies.length;
const genoActor = rig.actor({ color: colors.ours });
let pfnnFig = null, pfnnPrints = null;
const objects = { ours: genoActor.object, pfnn: null }, roots = { ours: genoActor.root, pfnn: null };
const trajs = { ours: trajObject(colors.ours), pfnn: trajObject(colors.pfnn) };
const terrainMat = terrainMaterial();
let hm = null, terrain = null;
stage.groundAt = (x, y) => (hm ? hm.sample(100 * y, 100 * x) / 100 : 0);
genoActor.setFootprints(SKATE.terrain, { ground: stage.groundAt });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => terrainMat.userData.theme());

// ---------------------------------------------------------------------------------------------------------- worker
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
let info = null, last = null, frames = 0, renderT = null;
const ring = [], perSecond = { ours: [], pfnn: [] };
const state = { paused: false, show: VIEW.filter((x) => (q.get('show') || (MOBILE ? 'ours' : 'pfnn,ours')).split(',').includes(x)), // phones: only ours with physics at first, the baseline a switch
  readout: q.get('readout') === 'fk' ? 'fk' : 'ik', contact: q.get('contact') === '1',
  ours: q.get('ours') === 'g' ? 'g' : 'phys', runtime: q.get('runtime') === 'original' ? 'original' : 'page', responsive: q.get('responsive') === '1' };
const fallColor = cssVar('--role-fall');
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') panel.set(m.key, m.frac, m.text);
  else if (m.type === 'error') { panel.fail(m.message); console.error(m.message); }
  else if (m.type === 'ready') {
    info = m;
    state.ours = m.ours;
    pfnnFig = new CapsuleFigure(m.meta.pfnn.parents ?? [], colors.pfnn);
    pfnnPrints = new Footprints([], { h: PFNN_PLANT, ground: stage.groundAt, lift: SKATE.terrain.lift });
    pfnnFig.object.add(pfnnPrints.object);
    pfnnPrints.show(disp.values.footprints);
    objects.pfnn = pfnnFig.object; roots.pfnn = pfnnFig.root;
    for (const k of ['runtime', 'models', 'tables', 'map', 'physics']) panel.done(k);
    panel.close();
    ui.ready(m);
    onMap(m);
    worker.postMessage({ type: 'set', set: { readout: state.readout, contact: state.contact } });
  } else if (m.type === 'switching') ui.note(`loading ${m.map}`);
  else if (m.type === 'map') { onMap(m); ring.length = 0; renderT = null; clearPrints(); ui.note(''); }
  else if (m.type === 'frame') {
    last = m;
    frames++;
    if (ring.length && m.k <= ring[ring.length - 1].k) { ring.length = 0; clearPrints(); }
    ring.push(m);
    if (ring.length > RING) ring.shift();
    if (m.meters) ui.meters(m.meters);
  } else if (m.type === 'second') { for (const r of VIEW) if (m[r]) perSecond[r].push({ ...m[r], map: last?.map }); }
};
worker.onerror = (e) => { panel.fail(`worker: ${e.message || 'failed to start'}`); console.error('worker', e.message, e.filename, e.lineno); };
worker.postMessage({ type: 'load', base: new URL('./', location.href).href, map: q.get('map'), bodies: Array.from(rig.driveBodies),
  ours: state.ours, fallWait: q.has('fallwait') ? Number(q.get('fallwait')) : undefined, runtime: state.runtime, responsive: state.responsive,
  fall: q.get('fall'), edge: q.get('edge') ? Number(q.get('edge')) : undefined });

function onMap(m) {
  const g = m.grid;
  hm = new Heightmap(g.data, g.w, g.h, g.offset);
  if (terrain) { stage.remove(terrain); terrain.traverse((o) => o.geometry?.dispose()); }
  terrain = terrainMeshes(g, terrainMat);
  stage.add(terrain, -1);
  ui.setMap(m.map);
  stage.snap();
}

// ---------------------------------------------------------------------------------------------------------- panels
const disp = displayOptions('pfnn', { items: ['mesh', 'skeleton', 'trajectory', 'follow'], keys: { trajectory: 'T' }, onChange: (v) => applyDisplay(v) });
view.append(disp);
function applyDisplay(v) {
  genoActor.setDisplay({ mesh: v.mesh, skeleton: v.skeleton, ragdoll: false, footprints: v.footprints });
  pfnnPrints?.show(v.footprints);
  stage.mode = v.follow ? 'follow' : 'fixed';
  worker.postMessage({ type: 'set', set: { traj: v.trajectory } });
}
applyDisplay(disp.values);
const ui = buildPanels();

function buildPanels() {
  const keys = {};
  const kb = (code, text, wide) => (keys[code] = el('kbd', { class: wide ? 'wide' : null, text }));
  const hudInfo = el('dl');
  view.append(el('div', { class: 'ov tl hud' }, el('div', { class: 'label', text: 'Input' }),
    el('div', { class: 'hudrow' },
      el('div', { class: 'kbs' },
        el('div', { class: 'kbrow', style: { paddingLeft: '24px' } }, kb('w', 'W')),
        el('div', { class: 'kbrow' }, kb('a', 'A'), kb('s', 'S'), kb('d', 'D'), kb('q', 'Q'), kb('e', 'E')),
        el('div', { class: 'kbrow' }, kb('shift', 'Shift', true), kb('space', 'Space', true), kb('f', 'F'), kb('c', 'C'))),
      hudInfo)));
  const left = $('#left'), section = (label, aside, ...kids) => el('div', { class: 'section' }, el('div', { class: 'label' }, label, aside ? el('span', { class: 'aside', text: aside }) : null), ...kids);
  const toggles = {};
  const swList = el('div', { class: 'sw-list' }, VIEW.map((r, k) => {
    const sw = roleSwitch(r === 'pfnn' ? paperLink('PFNN', TITLE.pfnn) : TITLE[r], colors[r], state.show.includes(r), (on) => setShow(r, on));
    sw.append(el('kbd', { text: String(k + 1) }));
    toggles[r] = sw;
    return sw;
  }));
  const bHome = el('button', { class: 'btn sm', text: 'Home', title: 'R / O: both characters back to the map\'s start', onclick: () => reset() });
  const bPause = el('button', { class: 'btn sm', text: 'Pause', title: 'P', onclick: () => setPause(!state.paused) });
  const bStrafe = el('button', { class: 'btn sm', text: 'Strafe', title: 'F: face the camera (left trigger)', onclick: () => toggleHeld('strafe') });
  const bCrouch = el('button', { class: 'btn sm', text: 'Crouch', title: 'C (gamepad B)', onclick: () => toggleHeld('crouch') });
  const readoutList = list([{ id: 'ik', text: 'ik', sub: 'Geno qpos solved to the predicted joints' }, { id: 'fk', text: 'fk', sub: 'predicted rotations through Geno\'s rigid FK (no foot contact)' }],
    state.readout, (id) => { state.readout = id; worker.postMessage({ type: 'set', set: { readout: id } }); });
  const oursList = list([{ id: 'g', text: 'G only', sub: 'kinematic: the network\'s pose read out to Geno (readout below)' },
    { id: 'phys', text: 'G + π (physics)', sub: 'G plans, the tracker π trained with it executes in physics' }], state.ours, (id) => setOurs(id));
  const oursNote = el('p', { class: 'note' });
  const runtimeList = list([{ id: 'page', text: 'Page default', sub: 'gait blend 0.3 per frame: starts, stops and run on / off settle in about 0.1 s' },
    { id: 'original', text: 'PFNN original parameters', sub: 'the demo\'s runtime bit for bit (gait blend 0.1, no assist), as in the paper\'s evaluation' }],
  state.runtime, (id) => setRuntime(id));
  const bTurn = el('button', { class: 'btn sm', text: 'Responsive turning', title: 'V: the facing follows the stick 2.5 % per frame beyond the network\'s own turn (planted feet slide a little)', onclick: () => setResponsive(!state.responsive) });
  const runtimeNote = el('p', { class: 'note' });
  const contactList = list([{ id: 'on', text: 'On: each its own program', sub: 'PFNN: its demo\'s foot IK · ours: ik + locks from the network\'s contact labels' },
    { id: 'off', text: 'Off', sub: 'PFNN: the raw network\'s joints · ours: the plain ik readout' }],
    state.contact ? 'on' : 'off', (id) => setContact(id === 'on'));
  const mapList = el('div', { class: 'list' }), status = el('p', { class: 'msg' });
  const meterTable = el('table', { class: 'meters' }), timeInfo = el('dl'), msg = el('p', { class: 'msg' }), netInfo = el('p', { class: 'note' });
  left.append(
    el('div', { class: 'section flush' }, el('div', { class: 'label' }, 'Characters', el('span', { class: 'aside', text: 'side by side, one joystick' })), swList,
      el('div', { class: 'actions' }, bHome, bPause, bStrafe, bCrouch)),
    section('Ours: G only / G + physics', 'G', oursList, oursNote),
    section('Runtime', 'both characters', runtimeList, el('div', { class: 'actions' }, bTurn), runtimeNote),
    section('Foot contact', 'both characters · K', contactList),
    section('Ours: readout', 'Geno pose', readoutList),
    section('Feet', 'last 2 s', meterTable,
      el('p', { class: 'note', text: 'Measured on what is drawn: depth / pen2 of the lowest sole point (Geno: foot-box corners; PFNN: heel − 5 cm, toe − 4 cm), skate of planted toes, float of stance, keypoint jerk. PFNN lengths scaled to Geno\'s leg.' })),
    section('Terrain', 'PFNN demo maps', mapList, status,
      el('p', { class: 'note', text: 'The release heightmaps at their own 3.94 cm cells, as both networks sample them. Hills, Rocks, Flat: mirror-tiled 3 × 3; Cliffs: the map alone. Near the edge both return home.' })),
    section('Networks', null, netInfo),
    section('Timing', 'per 60 Hz frame', timeInfo, msg),
    section('Keys', null, el('p', { class: 'keys', html: '<b>WASD</b> move (away from the camera) · <b>Shift</b> run · <b>Space</b> sprint · <b>F</b> strafe · <b>C</b> crouch (G only) · '
      + '<b>Q / E</b> turn the camera · <b>1 / 2</b> characters · <b>G</b> Ours: G only / G + physics · <b>V</b> responsive turning · <b>M</b> next map · <b>R</b> home · <b>P</b> pause · <b>K</b> foot contact · <b>X</b> ik / fk · '
      + '<b>T</b> trajectory · <b>U</b> overlays · <b>H</b> HUD · drag to orbit, wheel to zoom · gamepad: left stick, right trigger = speed, left trigger = strafe, B crouch, Y G only / physics, right stick = camera' })));
  let noteTimer = 0, homes = 0;

  function setPause(on) { state.paused = on; bPause.setAttribute('aria-pressed', String(on)); worker.postMessage({ type: 'pause', on }); }
  const fmtM = (x, d = 1, s = '') => (x == null ? '–' : `${x.toFixed(d)}${s}`);
  function showRuntime() {
    runtimeList.select(state.runtime);
    const orig = state.runtime === 'original';
    bTurn.disabled = orig;
    bTurn.setAttribute('aria-pressed', String(state.responsive && !orig));
    runtimeNote.textContent = orig ? 'The demo\'s runtime: responsive turning is off with it.'
      : 'Applies to both characters and to G inside the physics loop. Responsive turning: 90° turns settle in about 0.45 s instead of 0.8 s; the feet slide a little more in sharp turns.';
  }
  showRuntime();
  return {
    keys, toggles, setPause, readoutList, contactList, oursList, bStrafe, bCrouch, showRuntime,
    ready(m) {
      const pb = [...oursList.children].find((x) => x.dataset.id === 'phys');
      pb.firstChild.textContent = m.phys.label;
      pb.querySelector('.sub').textContent = m.phys.note;
      oursNote.textContent = 'Physics: the skinned Geno is the simulated state (no readout, no foot IK; crouch is G only). G re-plans every 6 frames from the simulated body, as in the paper\'s evaluation. A fall is counted; the character gets up where it fell.';
      oursList.select(m.ours);
      mapList.replaceChildren(...m.maps.map((x) => el('button', { 'data-id': x.name, onclick: () => worker.postMessage({ type: 'map', name: x.name }) },
        x.label, el('span', { class: 'sub', text: `${x.name} · ${x.lo.toFixed(1)}…${x.hi.toFixed(1)} m · ${x.extent[0].toFixed(0)} × ${x.extent[1].toFixed(0)} m` }))));
      netInfo.replaceChildren(`Ours: ${m.meta.ours.label}. `, paperLink('PFNN'), ': the release network (demo/network/pfnn).');
    },
    setMap(name) { for (const b of mapList.children) b.setAttribute('aria-pressed', String(b.dataset.id === name)); },
    note(text, ms = 0) { clearTimeout(noteTimer); status.textContent = text; if (text && ms) noteTimer = setTimeout(() => { status.textContent = ''; }, ms); },
    meters(mt) {
      const rows = [['pen2', (x) => fmtM(x?.pen2 * 100, 1, ' %')], ['depth', (x) => fmtM(x?.depth, 2, ' cm')], ['skate', (x) => fmtM(x?.skate, 1, ' cm/s')],
        ['float', (x) => fmtM(x?.float == null ? null : x.float * 100, 1, ' %')], ['jerk', (x) => fmtM(x?.jerk, 0)]];
      meterTable.replaceChildren(el('tr', {}, el('th'), el('th', { style: { color: colors.pfnn }, text: 'PFNN' }), el('th', { style: { color: colors.ours }, text: 'Ours' })),
        ...rows.map(([k, fm]) => el('tr', {}, el('td', { text: k }), el('td', { text: fm(mt.pfnn) }), el('td', { text: fm(mt.ours) }))));
    },
    update(m, held) {
      for (const [k, kbd] of Object.entries(keys)) kbd.classList.toggle('on', !!held[k] || (k === 'f' && inputState.strafe) || (k === 'c' && inputState.crouch));
      bStrafe.setAttribute('aria-pressed', String(!!inputState.strafe)); bCrouch.setAttribute('aria-pressed', String(!!inputState.crouch));
      const h = m.hud, t = m.timing;
      oursList.select(h.ours);
      const spd = ['speed PFNN / ours', `${h.speed.pfnn.toFixed(2)} / ${h.speed.ours.toFixed(2)} m/s`];
      const rt = ['runtime', (h.runtime === 'original' ? 'PFNN original' : 'page default') + (h.responsive ? ' · responsive turning' : '')];
      hudInfo.replaceChildren(...dl(h.phys ? [['gait', h.gait], spd, ['strafe', h.strafe > 0.5 ? 'on' : 'off'], ['ours', 'G + π physics'],
        ['falls', String(h.phys.falls)], ['PFNN foot IK', h.contact ? 'on' : 'off'], rt]
        : [['gait', h.gait], spd, ['strafe', h.strafe > 0.5 ? 'on' : 'off'], ['ours readout', h.readout], ['foot contact', h.contact ? 'on' : 'off'], rt]));
      timeInfo.replaceChildren(...dl(t.phys ? [['ours G (17 frames)', `${t.phys.g.toFixed(1)} ms / 6 steps`], ['ours π', `${t.phys.pi.toFixed(2)} ms`], ['ours physics', `${t.phys.sim.toFixed(2)} ms`],
        ['PFNN network', `${t.pfnn.toFixed(2)} ms`], ['frame', `${t.step.toFixed(2)} / 16.7 ms`], ['real time', `x${t.rate.toFixed(2)}`]]
        : [['ours network', `${t.ours.toFixed(2)} ms`], ['PFNN network', `${t.pfnn.toFixed(2)} ms`], [`ours ${h.readout}`, `${t.readout.toFixed(2)} ms`],
          ['frame', `${t.step.toFixed(2)} / 16.7 ms`], ['real time', `x${t.rate.toFixed(2)}`]]));
      msg.textContent = t.rate < 0.97 ? `below real time: slow motion x${t.rate.toFixed(2)}` : '';
      if (h.homes > homes) { homes = h.homes; this.note('the edge of the map: back home', 2500); }
    },
  };
}
function dl(rows) { return rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]); }

function setContact(on) { state.contact = on; worker.postMessage({ type: 'set', set: { contact: on } }); }

/** the runtime parameters of both characters: 'page' (default) or 'original' (the demo's, bit for bit) */
function setRuntime(id) {
  state.runtime = id === 'original' ? 'original' : 'page';
  ui.showRuntime();
  worker.postMessage({ type: 'set', set: { runtime: state.runtime } });
}

/** responsive turning (the facing assist; not with the original parameters) */
function setResponsive(on) {
  if (state.runtime === 'original') return;
  state.responsive = on;
  ui.showRuntime();
  worker.postMessage({ type: 'set', set: { responsive: on } });
}

/** Ours: G only ('g') or G + pi in physics ('phys') */
function setOurs(id) {
  state.ours = id;
  ui.oursList.select(id);
  worker.postMessage({ type: 'set', set: { ours: id } });
}

function setShow(r, on) {
  const s = new Set(state.show);
  if (on) s.add(r); else s.delete(r);
  if (!s.size) { ui.toggles[r].input.checked = true; return; } // keep one column
  state.show = VIEW.filter((x) => s.has(x));
  for (const x of VIEW) ui.toggles[x].input.checked = state.show.includes(x);
}

// ---------------------------------------------------------------------------------------------------------- input
const held = {}, inputState = { strafe: false, crouch: false };
const CODES = { KeyW: 'w', KeyA: 'a', KeyS: 's', KeyD: 'd', KeyQ: 'q', KeyE: 'e', ShiftLeft: 'shift', ShiftRight: 'shift', Space: 'space' };
function toggleHeld(k) { inputState[k] = !inputState[k]; }
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = CODES[e.code];
  if (k) { held[k] = true; if (k === 'space') e.preventDefault(); sendInput(); return; }
  if (e.repeat) return;
  const d = { Digit1: 0, Digit2: 1 }[e.code];
  if (d !== undefined && info) setShow(VIEW[d], !state.show.includes(VIEW[d]));
  else if (e.code === 'KeyG' && info) setOurs(state.ours === 'phys' ? 'g' : 'phys');
  else if (e.code === 'KeyV') setResponsive(!state.responsive);
  else if (e.code === 'KeyF') { toggleHeld('strafe'); sendInput(); }
  else if (e.code === 'KeyC') { toggleHeld('crouch'); sendInput(); }
  else if (e.code === 'KeyR' || e.code === 'KeyO') reset();
  else if (e.code === 'KeyM' && info) { const i = info.maps.findIndex((x) => x.name === last?.map); worker.postMessage({ type: 'map', name: info.maps[(i + 1) % info.maps.length].name }); }
  else if (e.code === 'KeyP') ui.setPause(!state.paused);
  else if (e.code === 'KeyK' || e.code === 'KeyI') { setContact(!state.contact); ui.contactList.select(state.contact ? 'on' : 'off'); }
  else if (e.code === 'KeyX') { state.readout = state.readout === 'ik' ? 'fk' : 'ik'; ui.readoutList.select(state.readout); worker.postMessage({ type: 'set', set: { readout: state.readout } }); }
  else if (e.code === 'KeyT') disp.toggle('trajectory');
  else if (e.code === 'KeyU') view.classList.toggle('nopanels');
  else if (e.code === 'KeyH') view.classList.toggle('nohud');
});
addEventListener('keyup', (e) => { const k = CODES[e.code]; if (k) { held[k] = false; sendInput(); } });
addEventListener('blur', () => { for (const k in held) held[k] = false; sendInput(); });

// touch screens: a virtual stick (bottom left) and run / sprint buttons
const touch = { on: false, stick: [0, 0], run: false, sprint: false };
if (matchMedia('(pointer: coarse)').matches || q.has('touch')) buildTouch();
function buildTouch() {
  touch.on = true;
  const R = 46, knob = el('i'), pad = el('div', { class: 'tpad', 'aria-label': 'Move' }, knob);
  const run = el('button', { class: 'btn sm', text: 'Run' }), sprint = el('button', { class: 'btn sm', text: 'Sprint' });
  view.append(el('div', { class: 'touch' }, pad, el('div', { class: 'tbtns' }, run, sprint)));
  let id = null, c = null;
  const move = (e) => {
    let x = (e.clientX - c[0]) / R, y = (e.clientY - c[1]) / R;
    const n = Math.hypot(x, y);
    if (n > 1) { x /= n; y /= n; }
    touch.stick = [x, -y];
    knob.style.transform = `translate(${x * R}px, ${y * R}px)`;
  };
  pad.addEventListener('pointerdown', (e) => { e.preventDefault(); id = e.pointerId; pad.setPointerCapture(id); const r = pad.getBoundingClientRect(); c = [r.left + r.width / 2, r.top + r.height / 2]; move(e); });
  pad.addEventListener('pointermove', (e) => { if (e.pointerId === id) move(e); });
  const end = (e) => { if (e.pointerId !== id) return; id = null; touch.stick = [0, 0]; knob.style.transform = ''; };
  pad.addEventListener('pointerup', end);
  pad.addEventListener('pointercancel', end);
  const hold = (b, key) => {
    b.addEventListener('pointerdown', (e) => { e.preventDefault(); touch[key] = true; b.setAttribute('aria-pressed', 'true'); });
    for (const ev of ['pointerup', 'pointercancel', 'pointerleave']) b.addEventListener(ev, () => { touch[key] = false; b.setAttribute('aria-pressed', 'false'); });
  };
  hold(run, 'run');
  hold(sprint, 'sprint');
}

const script = q.get('script') && SCRIPTS[q.get('script')] ? new InputScript(SCRIPTS[q.get('script')], q.get('script')) : null;
let scriptT0 = null, padPrev = {};

/** the orbit camera turned by the held Q / E and the gamepad's right stick over dt (once per display frame) */
function steer(dt) {
  const o = stage.orbit;
  if (held.q) o.azimuth += 1.6 * dt;
  if (held.e) o.azimuth -= 1.6 * dt;
  const gp = navigator.getGamepads?.()[0];
  if (gp) { const rx = gp.axes[2] ?? 0, ry = gp.axes[3] ?? 0; if (Math.hypot(rx, ry) >= 0.2) o.azimuth -= rx * 1.8 * dt; }
}

/** the input now (keys, gamepad, touch, script); no time step: also sent on key events (sendInput) */
function readInput() {
  const o = stage.orbit;
  if (script && info) {
    scriptT0 ??= last?.t ?? 0;
    script.due((last?.t ?? 0) - scriptT0);
    return { stick: script.stick, gait: script.gait, strafe: inputState.strafe ? 1 : 0, crouch: inputState.crouch, camYaw: o.azimuth, trigger: null };
  }
  const gp = navigator.getGamepads?.()[0];
  if (gp) {
    const dz = (x, y) => (Math.hypot(x, y) < 0.2 ? [0, 0] : [x, y]);
    const [lx, ly] = dz(gp.axes[0] ?? 0, gp.axes[1] ?? 0);
    const b = (i) => !!gp.buttons[i]?.pressed, v = (i) => gp.buttons[i]?.value ?? 0;
    if (b(1) && !padPrev.b) toggleHeld('crouch');
    if (b(9) && !padPrev.start) reset();
    if (b(3) && !padPrev.y) setOurs(state.ours === 'phys' ? 'g' : 'phys');
    padPrev = { b: b(1), start: b(9), y: b(3) };
    if (lx || ly || v(7) > 0.05 || v(6) > 0.05) {
      return { stick: [lx, -ly], gait: 'walk', strafe: Math.max(v(6), inputState.strafe ? 1 : 0), crouch: inputState.crouch, camYaw: o.azimuth,
        trigger: v(7) > 0.05 ? -32768 + 65535 * v(7) : null };
    }
  }
  if (touch.on && (touch.stick[0] || touch.stick[1])) return { stick: touch.stick, gait: touch.sprint ? 'sprint' : touch.run ? 'run' : 'walk', strafe: inputState.strafe ? 1 : 0, crouch: inputState.crouch, camYaw: o.azimuth, trigger: null };
  const stick = [(held.d ? 1 : 0) - (held.a ? 1 : 0), (held.w ? 1 : 0) - (held.s ? 1 : 0)];
  return { stick, gait: held.space ? 'sprint' : held.shift ? 'run' : 'walk', strafe: inputState.strafe ? 1 : 0, crouch: inputState.crouch, camYaw: o.azimuth, trigger: null };
}
/** the input to the worker at once (key events, as the locomotion page): it is applied to the next 60 Hz frame */
function sendInput() { if (info) worker.postMessage({ type: 'input', input: readInput() }); }

// ---------------------------------------------------------------------------------------------------------- drawing
let columnsOf = '';
function setColumns() {
  const cols = state.show;
  if (cols.join() === columnsOf || !objects.pfnn) return;
  const first = !columnsOf;
  columnsOf = cols.join();
  for (const r of VIEW) { stage.remove(objects[r]); stage.remove(trajs[r].group); }
  const physTitle = shownOurs === 'phys' && info ? `Ours: ${info.phys.label}` : null;
  stage.setColumns(cols.map((r) => (r === 'pfnn' ? { title: TITLE.pfnn, paper: 'PFNN', suffix: state.contact ? ' · demo foot IK' : ' · raw', color: colors.pfnn }
    : { title: physTitle ?? TITLE.ours + (state.contact ? ' · foot contact' : ' · raw'), color: colors.ours })));
  cols.forEach((r, i) => { stage.add(objects[r], i); stage.add(trajs[r].group, i); stage.follow(i, roots[r]); });
  if (first) stage.snap();
}

let bufG = null, bufP = null;
/** the frame to draw now: the render time follows the display clock, a frame and a half behind the newest; Geno's body
 * poses and PFNN's joints interpolated between the two frames around it */
function drawable(dt) {
  if (!ring.length) return null;
  const newest = ring[ring.length - 1], tNew = newest.k / 60, target = tNew - DELAY;
  if (renderT == null || Math.abs(target - renderT) > 0.25) renderT = target;
  else renderT += dt + (target - renderT) * Math.min(1, 3 * dt);
  renderT = Math.min(renderT, tNew);
  let b = ring.findIndex((fr) => fr.k / 60 >= renderT);
  if (b < 0) b = ring.length - 1;
  const fb = ring[b], fa = ring[Math.max(0, b - 1)];
  if (fa === fb) return { m: fb, geno: fb.geno, pfnn: fb.pfnn };
  const al = Math.min(1, Math.max(0, (renderT - fa.k / 60) / ((fb.k - fa.k) / 60)));
  bufG = bufG?.length === fb.geno.length ? bufG : new Float32Array(fb.geno.length);
  bufP = bufP?.length === fb.pfnn.length ? bufP : new Float32Array(fb.pfnn.length);
  for (let i = 0; i < bufP.length; i++) bufP[i] = (1 - al) * fa.pfnn[i] + al * fb.pfnn[i];
  return { m: fb, geno: lerpFrame(bufG, fa.geno, 0, fb.geno, 0, nb, al), pfnn: bufP };
}

// footprints (../loco/main.mjs): each frame from the worker stamps once the render time has passed it; a new map, a
// restart of the clock or Home clears them. PFNN: its capsule feet (PFNN_FEET) as discs of the joint spheres.
let printK = -1;
const px = new Float32Array(2 * DISC), py = new Float32Array(2 * DISC), pc = new Float32Array(2 * DISC);
function stampPfnn(P, t) {
  const g = stage.groundAt;
  for (const [heel, toe] of PFNN_FEET) {
    if (P[3 * toe + 2] - g(P[3 * toe], P[3 * toe + 1]) >= PFNN_PLANT) continue;
    for (let s = 0; s < 2; s++) {
      const j = s ? toe : heel, x = P[3 * j], y = P[3 * j + 1], sole = P[3 * j + 2] - PFNN_SOLE[s];
      for (let k = 0; k < DISC; k++) {
        const i = s * DISC + k, a = (2 * Math.PI * k) / DISC;
        px[i] = x + PFNN_R * Math.cos(a); py[i] = y + PFNN_R * Math.sin(a); pc[i] = sole - g(px[i], py[i]);
      }
    }
    pfnnPrints.stampPoints(2 * DISC, px, py, pc, t);
  }
}
function stampPrints() {
  const t = renderT ?? 0;
  if (disp.values.footprints && pfnnPrints) {
    for (let r = 0; r < ring.length; r++) {
      const f = ring[r];
      if (f.k <= printK) continue;
      if (f.k / 60 > t + 1e-9) break;
      genoActor.prints.stamp(f.geno, 0, f.k / 60);
      stampPfnn(f.pfnn, f.k / 60);
      printK = f.k;
    }
  }
  genoActor.prints.at(t);
  pfnnPrints?.at(t);
}
function clearPrints() { printK = -1; genoActor.prints.clear(); pfnnPrints?.clear(); }
function reset() { worker.postMessage({ type: 'reset' }); clearPrints(); }

let contactShown = state.contact, shownOurs = state.ours, fellShown = false;
const renderMs = []; // display frame intervals (ms), for the smoke test
let lastRaf = null;
stage.onFrame = (dt) => {
  const now = performance.now();
  if (lastRaf != null) { renderMs.push(now - lastRaf); if (renderMs.length > 600) renderMs.shift(); }
  lastRaf = now;
  steer(dt);
  sendInput();
  if (contactShown !== state.contact) { contactShown = state.contact; columnsOf = ''; }
  const oursNow = last?.hud.ours ?? state.ours;
  if (shownOurs !== oursNow) { shownOurs = oursNow; columnsOf = ''; }
  setColumns();
  const d = drawable(dt);
  if (!d) return;
  genoActor.pose(d.geno, 0);
  const fell = !!d.m.hud.phys?.fell;
  if (fell !== fellShown) { fellShown = fell; genoActor.setColor(fell ? fallColor : colors.ours); }
  pfnnFig.pose(d.pfnn);
  stampPrints();
  const show = disp.values.trajectory && !!d.m.traj;
  for (const r of VIEW) { trajs[r].group.visible = show; if (show) drawTraj(trajs[r], d.m.traj[r]); }
  ui.update(last, held);
};

// for the smoke test
window.__pfnnOrbit = (o) => Object.assign(stage.orbit, o);
window.__pfnn = () => ({ ready: !!info, frames, t: last?.t, map: last?.map, show: state.show, timing: last?.timing, hud: last?.hud,
  // the planted tests behind the footprints: toe joints above the ground (m), PFNN's [left, right] and ours' [left, right]
  toes: last && { pfnn: PFNN_FEET.map(([, j]) => +(last.pfnn[3 * j + 2] - stage.groundAt(last.pfnn[3 * j], last.pfnn[3 * j + 1])).toFixed(4)),
    ours: [23, 19].map((b) => +(last.geno[7 * b + 2] - stage.groundAt(last.geno[7 * b], last.geno[7 * b + 1])).toFixed(4)) },
  prints: { pfnn: pfnnPrints ? pfnnPrints.birth.filter((b) => b > (renderT ?? 0) - 3).length / 25 : 0, ours: genoActor.prints.birth.filter((b) => b > (renderT ?? 0) - 3).length / 25 },
  roots: last ? { ours: Array.from(last.geno.subarray(0, 3)).map((x) => +x.toFixed(3)), pfnn: Array.from(last.pfnn.subarray(0, 3)).map((x) => +x.toFixed(3)) } : null,
  perSecond, render: renderStats(), ours: last?.hud.ours, phys: last?.hud.phys ?? null, physInfo: info?.phys ?? null,
  runtime: last?.hud.runtime, responsive: last?.hud.responsive, speed: last?.hud.speed });
function renderStats() {
  if (!renderMs.length) return null;
  const a = renderMs.slice().sort((x, y) => x - y), at = (p) => a[Math.min(a.length - 1, Math.floor(p * a.length))];
  return { n: a.length, median: at(0.5), p95: at(0.95), max: a[a.length - 1], fps: 1000 / at(0.5) };
}
