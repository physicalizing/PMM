// The swimming page (ours only, one character): a real-time swimmer. MS-Human-700's 694 muscles are excited by the
// tracker's decoder, its reference is planned by the generator from the body's own last strokes (the two trained
// together), and the water's force comes from the swimming task's hydrodynamic model at 500 Hz physics. The worker
// (worker.mjs) runs that closed loop at real time and posts bone poses, muscle paths coloured by activation, the
// generator's plan as a translucent blue body, the hands' and feet's motion for the splashes, and the force ledger of
// every step; this page draws them with a pool and water (water_fx.mjs: the swimmer's own waves on a heightfield,
// refraction, reflection, foam, caustics, spray).
//
// Layout as on the other tabs: the left column holds what can be changed (stroke, turning and stroke rate, the physics
// panel with its force chart, the render quality) and what is only read (timing, keys); the viewer keeps the column
// title, the HUD (top left) and the shared display row (bottom left: Reference, Splashes, Follow). Phones
// (shared/runtime.mjs MOBILE, the user-agent test): the viewer first with a steering stick and Slower / Faster buttons
// on it, the 'fast' render preset, onnxruntime on one thread (worker.mjs).
//
// Keys: ← → (A D) turn while held, ↑ ↓ (W S) stroke rate, 1-4 stroke, R restart, Space pause,
// G reference, P shove, M relax; drag the body to pull it, drag elsewhere to orbit, wheel to zoom.
//
// URL (developer options): ?q=fast|balanced|full and single overrides (below),
// ?ref=loops (the looped captured strokes instead of the generator), ?physics=0 (the physics panel folded), ?touch (the
// touch controls on a desktop), ?debug (window.__dbg).

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { chrome, $, el, slider, tabs, displayOptions, loadingPanel, cssVar } from '../shared/page.mjs';
import { prefetch } from '../shared/prefetch.mjs';
import { MOBILE } from '../shared/runtime.mjs';
import { WaterFX } from './water_fx.mjs';

chrome({ task: 'swim' });
await prefetch(); // this tab's files, once

THREE.Object3D.DEFAULT_UP.set(0, 0, 1);
const params = new URLSearchParams(location.search);
const DATA = new URL('data/', location.href).href;
const STROKES = { front_crawl: 'Crawl', butterfly: 'Butterfly', breaststroke: 'Breaststroke', backstroke: 'Backstroke' };
const RATE = [0.7, 1.3], YAW = 0.35; // stroke rate range, yaw rate while a turn key is held (rad/s)
let LEVEL = 1.25;
const view = $('#view');

// Render quality: a preset (?q=fast|balanced|full, the left column's Rendering tabs; phones start on fast) and single
// overrides (?dpr=2&shadow=2048&joints=1&splash=6000&hf=512&mask=256&refr=1&refl=0.5&cres=1024&cseg=384&wseg=256). hf/mask:
// heightfield and immersion-mask resolution, refr/refl: refraction and reflection pass size relative to the canvas (refl 0:
// the body is not mirrored, the sky still is), cres/cseg: caustic map size and grid, wseg: surface grid over the
// heightfield (divides hf). The GPU cost of the water passes, the shadows and the multisampling scales with the pixel
// count (dpr^2).
const PRESETS = {
  fast: { dpr: 1, shadow: 0, joints: 0, splash: 3000, soft: 0, hf: 256, mask: 128, refr: 0.6, refl: 0, cres: 512, cseg: 192, wseg: 128 },
  balanced: { dpr: 1.5, shadow: 1024, joints: 1, splash: 4500, soft: 0, hf: 512, mask: 512, refr: 1, refl: 0.5, cres: 1024, cseg: 384, wseg: 256 },
  full: { dpr: 2, shadow: 2048, joints: 1, splash: 9000, soft: 1, hf: 512, mask: 512, refr: 1, refl: 1, cres: 2048, cseg: 512, wseg: 256 },
};
const QUALITY = PRESETS[params.get('q')] ? params.get('q') : MOBILE ? 'fast' : 'balanced';
const Q = Object.fromEntries(Object.entries(PRESETS[QUALITY]).map(([k, v]) => [k, params.has(k) ? Number(params.get(k)) : v]));

// ---------------- renderer, sky, light, camera ----------------
const renderer = new THREE.WebGLRenderer({ antialias: true });
view.append(renderer.domElement);
renderer.domElement.setAttribute('aria-label', 'A musculoskeletal swimmer driven by a learned muscle controller');
renderer.setPixelRatio(Math.min(devicePixelRatio, Q.dpr));
renderer.shadowMap.enabled = Q.shadow > 0;
renderer.shadowMap.type = Q.soft ? THREE.PCFSoftShadowMap : THREE.PCFShadowMap;
renderer.outputColorSpace = THREE.SRGBColorSpace;
renderer.toneMapping = THREE.ACESFilmicToneMapping;
renderer.toneMappingExposure = 0.95;
renderer.shadowMap.autoUpdate = false; // rendered once per frame, before the main pass (the water passes reuse it)
renderer.setClearColor(0xcfe3f2);
const scene = new THREE.Scene();
scene.fog = new THREE.Fog(0xcfe3f2, 20, 90); // the sky dome replaces the background colour
const camera = new THREE.PerspectiveCamera(42, 1, 0.05, 200);
camera.position.set(-3.2, -3.0, 2.9);
const controls = new OrbitControls(camera, renderer.domElement);
controls.target.set(0, 0, 1.15);
controls.enableDamping = true;
controls.minDistance = 1.2;
controls.maxDistance = 14;
// OrbitControls sets touch-action none on the canvas: back to the shared stylesheet's (pan-y on phones: a vertical swipe
// scrolls the page past the viewer, a sideways drag orbits)
renderer.domElement.style.touchAction = '';

scene.add(new THREE.HemisphereLight(0xeaf6ff, 0x2f6f86, 1.25));
const sun = new THREE.DirectionalLight(0xfff4e0, 2.2);
sun.castShadow = Q.shadow > 0;
sun.shadow.mapSize.set(Q.shadow || 1024, Q.shadow || 1024);
Object.assign(sun.shadow.camera, { left: -2.5, right: 2.5, top: 2.5, bottom: -2.5, near: 0.5, far: 14 });
sun.shadow.bias = -0.0006;
scene.add(sun, sun.target);
const SUN_DIR = new THREE.Vector3(0.45, 0.6, 1).normalize();
const fx = new WaterFX(renderer, scene, camera, { level: LEVEL, sunDir: SUN_DIR, res: Q.hf, maskRes: Q.mask, refr: Q.refr, refl: Q.refl, cres: Q.cres, cseg: Q.cseg, wseg: Q.wseg });

function resize() {
  const w = Math.max(1, view.clientWidth), h = Math.max(1, view.clientHeight);
  renderer.setSize(w, h, false);
  camera.aspect = w / h;
  camera.fov = w < h ? 60 : 42;
  camera.updateProjectionMatrix();
}
new ResizeObserver(resize).observe(view);
resize();

// ---------------- under water: light from above is attenuated by the depth and modulated by the caustic map ----------------
const uniforms = fx.shared;
function underwater(mat, { caustics = false } = {}) {
  mat.onBeforeCompile = (sh) => {
    Object.assign(sh.uniforms, uniforms);
    sh.vertexShader = sh.vertexShader.replace('#include <common>', `#include <common>\nvarying vec3 vWorld; ${WaterFX.apparentDecl}`)
      .replace('#include <project_vertex>', `#include <project_vertex>
        vec4 wq = vec4(transformed, 1.0);
        #ifdef USE_INSTANCING
          wq = instanceMatrix * wq;
        #endif
        vWorld = (modelMatrix * wq).xyz;${WaterFX.apparentChunk}`);
    sh.fragmentShader = sh.fragmentShader.replace('#include <common>', `#include <common>
        varying vec3 vWorld; ${WaterFX.underwaterDecl}`)
      .replace('#include <opaque_fragment>', `#include <opaque_fragment>${WaterFX.underwaterChunk(caustics)}`);
  };
  return mat;
}

// ---------------- pool floor: tiles and lane lines ----------------
function tileTexture() {
  const c = document.createElement('canvas'), N = 512, g = c.getContext('2d');
  c.width = c.height = N;
  g.fillStyle = '#9fcfe0';
  g.fillRect(0, 0, N, N);
  g.strokeStyle = '#74a9bd';
  g.lineWidth = 3;
  const n = 10;
  for (let k = 0; k <= n; k++) {
    const s = (k * N) / n;
    g.beginPath(); g.moveTo(s, 0); g.lineTo(s, N); g.stroke();
    g.beginPath(); g.moveTo(0, s); g.lineTo(N, s); g.stroke();
  }
  const t = new THREE.CanvasTexture(c);
  t.wrapS = t.wrapT = THREE.RepeatWrapping;
  t.colorSpace = THREE.SRGBColorSpace;
  t.anisotropy = 8;
  return t;
}
const tiles = tileTexture();
tiles.repeat.set(100, 100); // 2.5 m per texture tile, 25 cm per tile
const floor = new THREE.Mesh(new THREE.PlaneGeometry(250, 250), underwater(new THREE.MeshStandardMaterial({ map: tiles, roughness: 0.9 }), { caustics: true }));
floor.receiveShadow = true;
scene.add(floor);
const laneMat = underwater(new THREE.MeshStandardMaterial({ color: 0x1d4f7a, roughness: 0.9 }), { caustics: true });
for (let k = -20; k <= 20; k++) {
  const lane = new THREE.Mesh(new THREE.PlaneGeometry(250, 0.25), laneMat);
  lane.position.set(0, k * 2.5 + 1.25, 0.002);
  lane.receiveShadow = true;
  scene.add(lane);
}

// ---------------- the water surface (material, passes and heightfield in water_fx.mjs) ----------------
const water = fx.makeSurface(); // follows the heightfield window (fx.update)
water.renderOrder = 2;
scene.add(water);

// ---------------- body, ghost, muscles ----------------
let body = [], ghost = [], muscles, joints, ghostGroup;
const m4 = new THREE.Matrix4();

function buildScene(msg) {
  const geometries = {};
  for (const [k, mesh] of Object.entries(msg.meshes)) {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(mesh.vert, 3));
    g.setIndex(new THREE.BufferAttribute(mesh.face, 1));
    g.computeVertexNormals();
    geometries[k] = g;
  }
  const count = {};
  for (const g of msg.geoms) if (g.mesh !== undefined) count[g.rgba] = (count[g.rgba] || 0) + 1;
  const rgba = Object.keys(count).reduce((a, b) => (count[b] > count[a] ? b : a)).split(',').map(Number);
  const boneMat = underwater(new THREE.MeshStandardMaterial({ color: new THREE.Color().setRGB(rgba[0], rgba[1], rgba[2], THREE.SRGBColorSpace), roughness: 0.55, metalness: 0 }), { caustics: 1 });
  const ghostMat = underwater(new THREE.MeshStandardMaterial({ color: 0x2563eb, transparent: true, opacity: 0.3, depthWrite: false, roughness: 0.8 }));
  ghostGroup = new THREE.Group();
  scene.add(ghostGroup);
  for (const g of msg.geoms) {
    if (g.mesh === undefined) continue;
    const b = new THREE.Mesh(geometries[g.mesh], boneMat);
    b.matrixAutoUpdate = false;
    b.userData.geom = g.id;
    b.castShadow = true;
    fx.addBody(b);
    scene.add(b);
    body.push(b);
    const h = new THREE.Mesh(geometries[g.mesh], ghostMat);
    h.matrixAutoUpdate = false;
    h.renderOrder = 1; // before the surface: seen through the water via the refraction pass, directly above it
    fx.addBody(h, false);
    ghostGroup.add(h);
    ghost.push(h);
  }
  const muscleMat = underwater(new THREE.MeshStandardMaterial({ roughness: 0.5 }), { caustics: 1 });
  muscles = new THREE.InstancedMesh(new THREE.CylinderGeometry(1, 1, 1, 8, 1, true), muscleMat, msg.maxSegments);
  // a small sphere at each segment's end rounds the bends of the paths; the cheapest tessellation reads the same
  joints = Q.joints ? new THREE.InstancedMesh(new THREE.SphereGeometry(1, 6, 4), muscleMat, msg.maxSegments) : null;
  for (const im of [muscles, joints]) {
    if (!im) continue;
    im.castShadow = im === muscles;
    fx.addBody(im, im === muscles); // the joint spheres are refracted too, but displace no water
    im.frustumCulled = false;
    im.instanceMatrix.setUsage(THREE.DynamicDrawUsage);
    im.setColorAt(0, new THREE.Color());
    im.instanceColor.setUsage(THREE.DynamicDrawUsage);
    scene.add(im);
  }
}

function placeGeoms(meshes, pose) {
  for (let i = 0; i < meshes.length; i++) {
    const p = pose.xpos, r = pose.xmat, a = 9 * i, b = 3 * i;
    meshes[i].matrix.set(r[a], r[a + 1], r[a + 2], p[b], r[a + 3], r[a + 4], r[a + 5], p[b + 1], r[a + 6], r[a + 7], r[a + 8], p[b + 2], 0, 0, 0, 1);
  }
}

const upY = new THREE.Vector3(0, 1, 0), p0 = new THREE.Vector3(), p1 = new THREE.Vector3(), dir = new THREE.Vector3(), mid = new THREE.Vector3();
const quat = new THREE.Quaternion(), scl = new THREE.Vector3(), color = new THREE.Color(), one = new THREE.Quaternion();
function placeMuscles(seg) {
  const n = seg.length / 10;
  for (let i = 0; i < n; i++) {
    const s = 10 * i, r = seg[s + 9];
    p0.set(seg[s], seg[s + 1], seg[s + 2]);
    p1.set(seg[s + 3], seg[s + 4], seg[s + 5]);
    dir.subVectors(p1, p0);
    const len = dir.length();
    quat.setFromUnitVectors(upY, len > 1e-9 ? dir.divideScalar(len) : upY);
    m4.compose(mid.addVectors(p0, p1).multiplyScalar(0.5), quat, scl.set(r, len, r));
    muscles.setMatrixAt(i, m4);
    color.setRGB(seg[s + 6], seg[s + 7], seg[s + 8], THREE.SRGBColorSpace);
    muscles.setColorAt(i, color);
    if (joints) {
      m4.compose(p1, one, scl.set(r, r, r));
      joints.setMatrixAt(i, m4);
      joints.setColorAt(i, color);
    }
  }
  for (const im of [muscles, joints]) {
    if (!im) continue;
    im.count = n;
    for (const [attr, w] of [[im.instanceMatrix, 16], [im.instanceColor, 3]]) { // upload the used part only
      attr.clearUpdateRanges();
      attr.addUpdateRange(0, w * n);
      attr.needsUpdate = true;
    }
  }
}

// ---------------- splashes: spray thrown where a hand, foot or the head crosses the surface fast; where it lands it whitens the
// heightfield's foam (the foam itself is drawn by the water shader) ----------------
const MAXP = Q.splash;
const sp = { pos: new Float32Array(3 * MAXP), vel: new Float32Array(3 * MAXP), life: new Float32Array(MAXP), age: new Float32Array(MAXP), n: 0 };
const spGeo = new THREE.BufferGeometry();
spGeo.setAttribute('position', new THREE.BufferAttribute(sp.pos, 3).setUsage(THREE.DynamicDrawUsage));
const spAlpha = new Float32Array(MAXP), spSize = new Float32Array(MAXP);
spGeo.setAttribute('alpha', new THREE.BufferAttribute(spAlpha, 1).setUsage(THREE.DynamicDrawUsage));
spGeo.setAttribute('size', new THREE.BufferAttribute(spSize, 1).setUsage(THREE.DynamicDrawUsage));
const spMat = new THREE.ShaderMaterial({
  transparent: true, depthWrite: false,
  uniforms: { uScale: { value: 1 }, uCol: { value: new THREE.Vector3(0.97, 0.99, 1.0) } },
  vertexShader: `attribute float alpha, size; varying float vA; uniform float uScale;
    void main() { vA = alpha; vec4 mv = modelViewMatrix * vec4(position, 1.0); gl_Position = projectionMatrix * mv;
      gl_PointSize = size * uScale / -mv.z; }`,
  fragmentShader: `varying float vA; uniform vec3 uCol; void main() { vec2 d = gl_PointCoord - 0.5; float r = dot(d, d) * 4.0;
    if (r > 1.0) discard; gl_FragColor = vec4(uCol, vA * (1.0 - r * r)); }`,
});
const spray = new THREE.Points(spGeo, spMat);
spray.frustumCulled = false;
spray.renderOrder = 3;
scene.add(spray);
let prevEnds = null, splashOn = true;

function emit(x, y, vx, vy, vz, speed, n) {
  for (let k = 0; k < n && sp.n < MAXP; k++) {
    const i = sp.n++, a = Math.random() * 2 * Math.PI, s = 0.15 + 0.3 * Math.random() * Math.min(speed, 4);
    sp.pos.set([x + 0.08 * (Math.random() - 0.5), y + 0.08 * (Math.random() - 0.5), LEVEL + 0.01], 3 * i);
    sp.vel.set([0.35 * vx + s * Math.cos(a), 0.35 * vy + s * Math.sin(a), (0.3 + Math.random() * (0.3 + 0.35 * Math.min(speed, 4))) + 0.15 * Math.max(vz, 0)], 3 * i);
    sp.age[i] = 0;
    sp.life[i] = 2.5;
    spSize[i] = 0.008 + 0.008 * Math.random();
  }
}

function splashFrom(ends) {
  if (prevEnds && splashOn && !fx.dry) {
    for (let i = 0; i < ends.length / 6; i++) {
      const o = 6 * i, z0 = prevEnds[o + 2], z1 = ends[o + 2], v = Math.hypot(ends[o + 3], ends[o + 4], ends[o + 5]);
      const near = Math.abs(z1 - LEVEL) < 0.08, crossed = (z0 - LEVEL) * (z1 - LEVEL) < 0;
      if ((crossed || near) && v > 0.7) emit(ends[o], ends[o + 1], ends[o + 3], ends[o + 4], ends[o + 5], v, Math.round((crossed ? 45 : 6) * Math.min(v - 0.6, 2.5)));
      if (crossed) { // a hand or foot breaking the surface: the surface dips there and whitens
        const k = Math.min(v, 3);
        fx.stampA(ends[o], ends[o + 1], (z1 < z0 ? -0.006 : -0.003) * k, 0.12 + 0.08 * k);
      }
    }
  }
  prevEnds = ends;
}

function stepSplashes(dt) {
  let j = 0;
  for (let i = 0; i < sp.n; i++) {
    sp.age[i] += dt;
    if (sp.age[i] > sp.life[i]) continue;
    const o = 3 * i;
    sp.vel[o + 2] -= 9.81 * dt; // ballistic
    for (let k = 0; k < 3; k++) sp.pos[o + k] += sp.vel[o + k] * dt;
    if (sp.pos[o + 2] < LEVEL && sp.vel[o + 2] < 0) { // landed: a speck of foam on the surface, a tiny dip
      if (splashOn && !fx.dry) fx.stampB(sp.pos[o], sp.pos[o + 1], -0.0004, 0.03);
      continue;
    }
    if (j !== i) {
      sp.pos.copyWithin(3 * j, o, o + 3); sp.vel.copyWithin(3 * j, o, o + 3);
      sp.age[j] = sp.age[i]; sp.life[j] = sp.life[i]; spSize[j] = spSize[i];
    }
    spAlpha[j] = 0.75;
    j++;
  }
  sp.n = j;
  spGeo.setDrawRange(0, j);
  for (const k of ['position', 'alpha', 'size']) spGeo.attributes[k].needsUpdate = true;
  spMat.uniforms.uScale.value = renderer.domElement.height / (2 * Math.tan((camera.fov * Math.PI) / 360));
}

// ---------------- camera: chases the swimmer, turning with its heading ----------------
const look = new THREE.Vector3(0, 0, LEVEL);
let follow = true, lookInit = false, episode = -1, camHeading = null;
function chase(root, headingAngle, dt) {
  const target = new THREE.Vector3(root[0], root[1], Math.min(LEVEL - 0.1, root[2] + 0.3)); // lower with a body that sinks
  if (!lookInit) {
    look.copy(target);
    controls.target.copy(target);
    const a = headingAngle - 2.3; // behind and to the right of the swimmer, above the water
    camera.position.set(target.x + 3.4 * Math.cos(a), target.y + 3.4 * Math.sin(a), LEVEL + 1.15);
    camHeading = headingAngle;
    lookInit = true;
  }
  look.lerp(target, 1 - Math.exp(-6 * dt)); // time constant 0.17 s, whatever the frame rate
  if (follow) {
    const delta = look.clone().sub(controls.target);
    controls.target.add(delta);
    camera.position.add(delta);
    // turn the orbit with the swimmer (smoothed), so a turn keeps the view behind it
    let dh = headingAngle - camHeading;
    dh -= 2 * Math.PI * Math.round(dh / (2 * Math.PI));
    const turn = (1 - Math.exp(-1.8 * dt)) * dh;
    camHeading += turn;
    const off = camera.position.clone().sub(controls.target), c = Math.cos(turn), s = Math.sin(turn);
    camera.position.set(controls.target.x + c * off.x - s * off.y, controls.target.y + s * off.x + c * off.y, camera.position.z);
  }
  sun.position.set(look.x + 2.5, look.y + 3.3, LEVEL + 5.5);
  sun.target.position.set(look.x, look.y, 0);
}

// ---------------- the viewer's overlays: column title, HUD, display row, loading, lost stroke ----------------
const ROLE = cssVar('--role-phys');
view.append(el('div', { class: 'coltitle', style: { left: '50%', '--c': ROLE } }, el('i'), 'Ours (G + π, physics)'));
const kbd = {};
const kb = (code, text) => (kbd[code] = el('kbd', { text }));
const hudDd = {};
const hudRow = (key, label) => [el('dt', { text: label }), (hudDd[key] = el('dd', { text: '–' }))];
view.append(el('div', { class: 'ov tl hud' },
  el('div', { class: 'label', text: 'Input' }),
  el('div', { class: 'hudrow' },
    el('div', { class: 'kbs' },
      el('div', { class: 'kbrow', style: { paddingLeft: '24px' } }, kb('up', '↑')),
      el('div', { class: 'kbrow' }, kb('left', '←'), kb('down', '↓'), kb('right', '→'))),
    el('dl', {}, hudRow('stroke', 'stroke'), hudRow('rate', 'stroke rate'), hudRow('yaw', 'turn'), hudRow('speed', 'speed'), hudRow('heading', 'heading')))));
const lost = el('div', { class: 'lost', hidden: true, text: 'Lost the stroke, starting again here' });
view.append(lost);
const disp = displayOptions('swim', { items: ['reference', 'splashes', 'follow'], prints: false, keys: { reference: 'G' },
  titles: { reference: 'the generator\'s plan the controller follows, as a translucent blue body', follow: 'the camera chases the swimmer and turns with its heading' },
  onChange: (v) => applyDisplay(v) });
view.append(disp);
function applyDisplay(v) {
  send({ ghost: v.reference });
  splashOn = v.splashes;
  follow = v.follow;
}
const panel = loadingPanel(view, 'Loading the swimmer', [['files', 'Files'], ['runtime', 'Physics + ORT'], ['start', 'Swimmer']]);

// ---------------- worker, commands ----------------
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
const cmd = { rate: 1.0, left: false, right: false, stick: 0, stroke: 'front_crawl', playing: true };
const send = (state) => worker.postMessage({ type: 'set', state });
// held keys / buttons turn at the full rate; the touch stick in proportion to its sideways throw
const yawCmd = () => (cmd.stick ? -cmd.stick * YAW : (cmd.left ? YAW : 0) - (cmd.right ? YAW : 0));
const pushCommand = () => send({ rate: cmd.rate, yaw: yawCmd() });

function setStroke(name, restart = false) {
  cmd.stroke = name;
  worker.postMessage({ type: 'stroke', name, restart });
  for (const b of strokeBox.children) b.setAttribute('aria-pressed', String(b.dataset.stroke === name));
}

const deg = (a) => `${Math.round((((a * 180) / Math.PI) % 360 + 360) % 360)}°`;
let info = null, latest = null, frames = 0, lastFrame = null;
const arrivals = []; // [wall ms, sim s, episode] of recent frames: the real-time factor
worker.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'progress') {
    panel.set(msg.key, msg.frac, msg.text);
    if (msg.done) panel.done(msg.key, msg.text);
  } else if (msg.type === 'error') {
    panel.fail(msg.text);
    console.error(msg.text);
  } else if (msg.type === 'scene') {
    info = msg;
    LEVEL = msg.level;
    fx.setLevel(LEVEL);
    buildScene(msg);
    ui.ready(msg);
    applyDisplay(disp.values);
    panel.done('start');
    panel.close();
  } else if (msg.type === 'frame') {
    latest = msg; // applied by the render loop: one frame per drawn frame, whatever arrives in between is skipped
    lastFrame = msg;
    frames++;
    arrivals.push([performance.now(), msg.simT, msg.episode]);
    while (arrivals.length > 2 && arrivals[arrivals.length - 1][0] - arrivals[0][0] > 3000) arrivals.shift();
    record(msg.ledger, msg.episode); // every step's forces, also those of skipped frames
    if (dbg) { dbg.frames++; dbg.lag = msg.lag; dbg.simT = msg.simT; }
  }
};
worker.onerror = (e) => { panel.fail(`worker: ${e.message || 'failed to start'}`); console.error('worker', e.message, e.filename, e.lineno); };
const dbg = params.has('debug') ? { frames: 0, drawn: 0, loopMs: 0 } : null; // ?debug: frames, main-thread ms per drawn frame
if (dbg) Object.assign(window, { __dbg: dbg, THREE, scene, camera });
let frameDt = 1 / 60;

/** simulated seconds per wall second over the last frames of this episode (null: too few, or paused) */
function realTime() {
  const a = arrivals.filter((x) => x[2] === arrivals[arrivals.length - 1]?.[2]);
  if (a.length < 10 || !cmd.playing) return null;
  const [w0, s0] = a[0], [w1, s1] = a[a.length - 1];
  return w1 - w0 > 500 ? (s1 - s0) / ((w1 - w0) / 1000) : null;
}

function applyFrame(msg) {
  placeGeoms(body, msg.body);
  ghostGroup.visible = !!msg.ghost;
  if (msg.ghost) placeGeoms(ghost, msg.ghost);
  placeMuscles(msg.seg);
  if (msg.episode !== episode) { lookInit = msg.episode > 1 && lookInit; prevEnds = null; }
  episode = msg.episode;
  chase(msg.root, msg.heading, frameDt);
  splashFrom(msg.ends);
  drawGrab(msg.grab || shoveLine(msg.shove));
  hudDd.stroke.textContent = STROKES[msg.stroke] || msg.stroke;
  hudDd.rate.textContent = `${msg.rate.toFixed(2)}×`;
  hudDd.yaw.textContent = Math.abs(msg.yaw) < 0.01 ? 'straight' : `${msg.yaw > 0 ? 'left' : 'right'} ${Math.round(Math.abs(msg.yaw) * 57.3)}°/s`;
  hudDd.speed.textContent = `${msg.speed.toFixed(2)} m/s`;
  hudDd.heading.textContent = deg(msg.heading);
  lost.hidden = !msg.failed;
}
worker.postMessage({ type: 'load', url: DATA, mode: params.get('ref') || 'gen' }); // ?ref=loops: the looped strokes
document.addEventListener('visibilitychange', () => send({ visible: !document.hidden })); // a hidden tab stops simulating

// ---------------- the left column (built below the physics panel's settings, which it shows) ----------------
function buildLeft() {
  const left = $('#left');
  const section = (label, aside, ...kids) => el('div', { class: 'section' }, el('div', { class: 'label' }, label, aside ? el('span', { class: 'aside', text: aside }) : null), ...kids);
  const muscles = el('span', { text: '694' });
  const blue = el('span', { text: 'Blue: the generator\'s plan, renewed every 0.12 s from the body\'s own last strokes.' });
  const strokeBox = el('div', { class: 'strokes' });
  // hold to turn, click to change the stroke rate
  const hold = (b, key) => {
    const on = (v) => (e) => { e.preventDefault(); cmd[key] = v; b.setAttribute('aria-pressed', String(v)); pushCommand(); };
    b.addEventListener('pointerdown', on(true));
    for (const ev of ['pointerup', 'pointerleave', 'pointercancel']) b.addEventListener(ev, on(false));
    return b;
  };
  const bLeft = hold(el('button', { class: 'btn sm', type: 'button', text: '◀ Left', 'aria-label': 'Turn left', title: '← / A (hold)' }), 'left');
  const bRight = hold(el('button', { class: 'btn sm', type: 'button', text: 'Right ▶', 'aria-label': 'Turn right', title: '→ / D (hold)' }), 'right');
  const bSlower = el('button', { class: 'btn sm', type: 'button', text: 'Slower', title: '↓ / S', onclick: () => nudge(-0.1) });
  const bFaster = el('button', { class: 'btn sm', type: 'button', text: 'Faster', title: '↑ / W', onclick: () => nudge(0.1) });
  const bPause = el('button', { class: 'btn sm', type: 'button', text: 'Pause', title: 'Space', onclick: () => setPlaying(!cmd.playing) });
  const bRestart = el('button', { class: 'btn sm', type: 'button', text: 'Restart', title: 'R', onclick: () => worker.postMessage({ type: 'restart', inPlace: true }) });
  const rateOut = el('span', { class: 'aside', text: '1.00×' });
  const timeInfo = el('dl'), bar = el('div', { class: 'bar' }, el('i')), msg = el('p', { class: 'msg' });
  left.append(
    el('div', { class: 'section flush' }, el('div', { class: 'label' }, 'Swimmer', el('span', { class: 'aside', text: 'live, ours only' })),
      el('p', { class: 'note' }, muscles, ' muscles of MS-Human-700, excited by a learned controller and simulated in physics at 500 Hz, with a water model fitted to SPH: buoyancy and drag on 11,432 skin panels. ', blue),
      el('div', { class: 'actlegend' }, el('span', { text: 'activation 0' }), el('i'), el('span', { text: '1' }))),
    section('Stroke', 'restarts in place', strokeBox),
    el('div', { class: 'section' }, el('div', { class: 'label' }, 'Steer', el('span', { class: 'aside' }, 'stroke rate ', rateOut)),
      el('div', { class: 'actions' }, bLeft, bRight), el('div', { class: 'actions' }, bSlower, bFaster), el('div', { class: 'actions' }, bPause, bRestart)),
      physicsSection(section),
    section('Rendering', 'reloads the page', tabs(Object.keys(PRESETS).map((id) => ({ id, text: id })), QUALITY, (id) => { params.set('q', id); location.search = params.toString(); })),
    section('Timing', 'budget 10 ms per step', timeInfo, bar, msg),
    section('Keys', null, el('p', { class: 'keys', html: '<b>← →</b> turn (hold) · <b>↑ ↓</b> stroke rate · <b>1–4</b> stroke · <b>R</b> restart · <b>Space</b> pause · '
      + '<b>G</b> reference · <b>P</b> shove · <b>M</b> relax · drag the body to pull it, elsewhere to orbit, wheel to zoom' })));

  function setPlaying(on) { cmd.playing = on; bPause.setAttribute('aria-pressed', String(!on)); send({ playing: on }); }
  function nudge(d) { cmd.rate = Math.round(Math.min(RATE[1], Math.max(RATE[0], cmd.rate + d)) * 100) / 100; rateOut.textContent = `${cmd.rate.toFixed(2)}×`; pushCommand(); }
  const dl = (rows) => rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]);
  return {
    strokeBox, bLeft, bRight, setPlaying, nudge, restart: () => bRestart.click(), get playing() { return cmd.playing; },
    ready(m) {
      muscles.textContent = m.nmuscles;
      blue.textContent = m.generator ? 'Blue: the generator\'s plan, renewed every 0.12 s from the body\'s own last strokes.' : 'Blue: the reference (the looped captured strokes).';
      strokeBox.replaceChildren(...m.strokes.map((s, i) => {
        const b = el('button', { class: 'btn sm', type: 'button', 'data-stroke': s.name, title: `key ${i + 1}`, onclick: () => setStroke(s.name, true) },
          el('kbd', { text: String(i + 1) }), STROKES[s.name] || s.name);
        return b;
      }));
      setStroke(cmd.stroke, false);
    },
    update(m) {
      const rt = realTime(), f = m.stepMs / 10;
      timeInfo.replaceChildren(...dl([['step', `${m.stepMs.toFixed(1)} ms / 10 ms`], ['real time', rt == null ? '–' : `×${rt.toFixed(2)}`],
        ['networks', info ? `${info.threads} thread${info.threads > 1 ? 's' : ''}` : '–'], ['motion', info?.generator ? 'generator, plan every 0.12 s' : 'looped strokes'],
        ['quality', QUALITY], ['time', `${m.simT.toFixed(1)} s`]]));
      bar.firstChild.style.width = `${Math.min(100, 100 * f)}%`;
      bar.classList.toggle('warn', f > 0.85 && f <= 1);
      bar.classList.toggle('over', f > 1);
      msg.textContent = rt != null && rt < 0.97 ? `below real time: slow motion ×${rt.toFixed(2)}${info?.isolated ? '' : ' (not cross-origin isolated: 1 thread)'}` : '';
    },
  };
}

// ---------------- keys ----------------
const KEYS = { ArrowLeft: 'left', KeyA: 'left', ArrowRight: 'right', KeyD: 'right' };
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'checkbox') return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (KEYS[e.code]) { cmd[KEYS[e.code]] = true; kbd[KEYS[e.code]].classList.add('on'); pushCommand(); e.preventDefault(); return; }
  if (e.code === 'ArrowUp' || e.code === 'KeyW') { ui.nudge(0.1); kbd.up.classList.add('on'); e.preventDefault(); return; }
  if (e.code === 'ArrowDown' || e.code === 'KeyS') { ui.nudge(-0.1); kbd.down.classList.add('on'); e.preventDefault(); return; }
  if (e.repeat) return;
  if (/^Digit[1-4]$/.test(e.code)) { const b = strokeBox.children[Number(e.code[5]) - 1]; if (b) b.click(); }
  else if (e.code === 'KeyR') ui.restart();
  else if (e.code === 'Space') { ui.setPlaying(!ui.playing); e.preventDefault(); }
  else if (e.code === 'KeyG') disp.toggle('reference');
  else if (e.code === 'KeyP') shove();
  else if (e.code === 'KeyM') { phys.relax = !phys.relax; sendPhysics(); }
});
addEventListener('keyup', (e) => {
  if (KEYS[e.code]) { cmd[KEYS[e.code]] = false; kbd[KEYS[e.code]].classList.remove('on'); pushCommand(); }
  if (e.code === 'ArrowUp' || e.code === 'KeyW') kbd.up.classList.remove('on');
  if (e.code === 'ArrowDown' || e.code === 'KeyS') kbd.down.classList.remove('on');
});
addEventListener('blur', () => { cmd.left = cmd.right = false; for (const k of Object.values(kbd)) k.classList.remove('on'); pushCommand(); });

// ---------------- touch screens: a steering stick (bottom left) and Slower / Faster (bottom right) ----------------
if (matchMedia('(pointer: coarse)').matches || params.has('touch')) buildTouch();
function buildTouch() {
  const R = 46, knob = el('i'), pad = el('div', { class: 'tpad', 'aria-label': 'Steer' }, knob);
  const slower = el('button', { class: 'btn sm', type: 'button', text: 'Slower' }), faster = el('button', { class: 'btn sm', type: 'button', text: 'Faster' });
  view.append(el('div', { class: 'touch' }, pad, el('div', { class: 'tbtns' }, slower, faster)));
  let id = null, c = null;
  const move = (e) => { // sideways only: the stick steers; a small dead zone in the middle swims straight
    const x = Math.max(-1, Math.min(1, (e.clientX - c[0]) / R));
    cmd.stick = Math.abs(x) < 0.15 ? 0 : x;
    knob.style.transform = `translate(${x * R}px, 0)`;
    pushCommand();
  };
  pad.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    id = e.pointerId;
    pad.setPointerCapture(id);
    const r = pad.getBoundingClientRect();
    c = [r.left + r.width / 2, r.top + r.height / 2];
    move(e);
  });
  pad.addEventListener('pointermove', (e) => { if (e.pointerId === id) move(e); });
  const end = (e) => { if (e.pointerId !== id) return; id = null; cmd.stick = 0; knob.style.transform = ''; pushCommand(); };
  pad.addEventListener('pointerup', end);
  pad.addEventListener('pointercancel', end);
  const tap = (b, d) => {
    b.addEventListener('pointerdown', (e) => { e.preventDefault(); b.setAttribute('aria-pressed', 'true'); ui.nudge(d); });
    for (const ev of ['pointerup', 'pointercancel', 'pointerleave']) b.addEventListener(ev, () => b.setAttribute('aria-pressed', 'false'));
  };
  tap(slower, -0.1);
  tap(faster, 0.1);
}

// ---------------- dragging the body ----------------
const ray = new THREE.Raycaster(), pointer = new THREE.Vector2(), dragPlane = new THREE.Plane(), hit = new THREE.Vector3();
const grabLine = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]),
  new THREE.LineBasicMaterial({ color: 0x0f2a36, depthTest: false }));
grabLine.renderOrder = 10;
grabLine.frustumCulled = false;
grabLine.visible = false;
const grabDot = new THREE.Mesh(new THREE.SphereGeometry(0.02, 16, 12), new THREE.MeshBasicMaterial({ color: 0x0f2a36, depthTest: false }));
grabDot.renderOrder = 10;
grabDot.visible = false;
scene.add(grabLine, grabDot);
let dragging = false;

function castFrom(ev) {
  const r = renderer.domElement.getBoundingClientRect();
  pointer.set(((ev.clientX - r.left) / r.width) * 2 - 1, -((ev.clientY - r.top) / r.height) * 2 + 1);
  ray.setFromCamera(pointer, camera);
}

function pickBone() {
  const hits = ray.intersectObjects(body, false);
  if (hits.length) return hits[0];
  let best = null, bestDist = 0.08;
  const c = new THREE.Vector3();
  for (const b of body) {
    if (!b.geometry.boundingSphere) b.geometry.computeBoundingSphere();
    c.copy(b.geometry.boundingSphere.center).applyMatrix4(b.matrixWorld);
    const dist = ray.ray.distanceToPoint(c);
    if (dist < bestDist) { bestDist = dist; best = { object: b, point: ray.ray.closestPointToPoint(c, new THREE.Vector3()) }; }
  }
  return best;
}

renderer.domElement.addEventListener('pointerdown', (ev) => {
  if (!body.length || ev.button !== 0) return;
  castFrom(ev);
  for (const b of body) b.updateMatrixWorld(true);
  const pick = pickBone();
  if (!pick) return;
  dragging = true;
  controls.enabled = false;
  renderer.domElement.setPointerCapture(ev.pointerId);
  dragPlane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()).negate(), pick.point);
  worker.postMessage({ type: 'grab', geom: pick.object.userData.geom, point: pick.point.toArray() });
});
renderer.domElement.addEventListener('pointermove', (ev) => {
  if (!dragging) return;
  castFrom(ev);
  if (ray.ray.intersectPlane(dragPlane, hit)) worker.postMessage({ type: 'drag', target: hit.toArray() });
});
const endDrag = () => { if (!dragging) return; dragging = false; controls.enabled = true; worker.postMessage({ type: 'release' }); };
renderer.domElement.addEventListener('pointerup', endDrag);
renderer.domElement.addEventListener('pointercancel', endDrag);

function drawGrab(g) {
  grabLine.visible = grabDot.visible = !!g;
  if (!g) return;
  grabDot.position.set(g[3], g[4], g[5]);
  grabLine.geometry.attributes.position.array.set(g);
  grabLine.geometry.attributes.position.needsUpdate = true;
}

/** A shove drawn like a pull: from where the push comes to the pelvis. */
function shoveLine(sv) {
  if (!sv) return null;
  const n = 0.7 / Math.max(Math.hypot(sv[3], sv[4], sv[5]), 1e-9);
  return [sv[0], sv[1], sv[2], sv[0] - sv[3] * n, sv[1] - sv[4] * n, sv[2] - sv[5] * n];
}

// ---------------- physics panel: the simulated world's settings ----------------
// rho, g, left, right: multiples of the default; current: m/s across the lanes (world +y); ankle: kg at each heel
const PHYS0 = { rho: 1, g: 1, left: 1, right: 1, current: 0, ankle: 0, relax: false };
const phys = { ...PHYS0 };
const near = (v, names, tol) => { const h = names.find(([x]) => Math.abs(x - v) <= tol); return h ? h[1] : ''; };
const KNOBS = [
  { key: 'rho', label: 'Water density', min: 0, max: 1300, step: 5, scale: 1000, text: (v) => near(v, [[0, 'empty pool'], [1000, 'fresh water'], [1025, 'sea water'], [1240, 'Dead Sea']], 2) || `${v.toFixed(0)} kg/m³` },
  { key: 'g', label: 'Gravity', min: 0, max: 2, step: 0.01, scale: 1, text: (v) => `${v.toFixed(2)} g ${near(v, [[0, 'none'], [0.17, 'Moon'], [0.38, 'Mars'], [1, 'Earth']], 0.006)}`.trim() },
  { key: 'left', label: 'Muscles, left', min: 0, max: 150, step: 5, scale: 100, text: (v) => `${v.toFixed(0)} %` },
  { key: 'right', label: 'Muscles, right', min: 0, max: 150, step: 5, scale: 100, text: (v) => `${v.toFixed(0)} %` },
  { key: 'current', label: 'Cross current', min: -0.6, max: 0.6, step: 0.05, scale: 1, text: (v) => (v === 0 ? 'still' : `${Math.abs(v).toFixed(2)} m/s ${v > 0 ? 'left' : 'right'}`) } /* of the lanes' direction */,
  { key: 'ankle', label: 'Ankle weights', min: 0, max: 4, step: 0.25, scale: 1, text: (v) => (v === 0 ? 'none' : `${v.toFixed(2)} kg each`) },
];
const knobRows = {};
let bDrain, bRelax, physBody, physToggle;

function physicsSection(section) {
  bDrain = el('button', { class: 'btn sm', type: 'button', text: 'Drain the pool', title: 'Water density to zero and back', onclick: () => drain() });
  bRelax = el('button', { class: 'btn sm', type: 'button', text: 'Relax muscles', title: 'No excitation reaches the muscles (M)', onclick: () => { phys.relax = !phys.relax; sendPhysics(); } });
  const bShove = el('button', { class: 'btn sm', type: 'button', text: 'Shove', title: 'A sideways force on the pelvis for a quarter of a second (P)', onclick: () => shove() });
  const bReset = el('button', { class: 'btn sm', type: 'button', text: 'Reset', title: 'Default world, start again here', onclick: () => { Object.assign(phys, PHYS0); sendPhysics(); worker.postMessage({ type: 'restart', inPlace: true }); } });
  physToggle = el('button', { class: 'linkish', type: 'button', 'aria-expanded': 'true', text: 'hide', onclick: () => collapsePhys(!physBody.hidden) });
  const sliders = el('div', { class: 'sliders' }, KNOBS.map((k) => (knobRows[k.key] = slider(k.label, { min: k.min, max: k.max, step: k.step, value: phys[k.key] * k.scale, fmt: k.text }, (v) => {
    phys[k.key] = v / k.scale;
    sendPhysics();
  }))));
  for (const row of Object.values(knobRows)) row.input.addEventListener('change', () => row.input.blur()); // the arrow keys go back to steering
  const legend = el('div', { class: 'legendF' },
    el('span', {}, el('i', { style: { background: 'var(--thrust)' } }), 'thrust', el('b', { id: 'lThrust', text: '–' })),
    el('span', {}, el('i', { style: { background: 'var(--drag)' } }), 'drag', el('b', { id: 'lDrag', text: '–' })),
    el('span', {}, el('i', { style: { background: 'var(--sum)' } }), 'sum', el('b', { id: 'lSum', text: '–' })),
    el('span', {}, el('i', { class: 'dots' }), 'mass × acceleration', el('b', { id: 'lMa', text: '–' })));
  const chart = el('canvas', { id: 'ledger', role: 'img', 'aria-label': 'The last eight seconds of the water\'s thrust and drag on the swimmer, their sum, and the swimmer\'s mass times its measured acceleration' });
  const nums = el('dl', { class: 'nums' },
    el('dt', { text: 'buoyancy · weight' }), el('dd', { id: 'nBuoy', text: '–' }),
    el('dt', { text: 'muscle power · into the water' }), el('dd', { id: 'nPower', text: '–' }),
    el('dt', { text: 'sum − mass × acceleration' }), el('dd', { id: 'nRes', text: '–' }));
  // what the body feels from the water and what the panel changes
  const what = el('details', { class: 'what' }, el('summary', { text: 'What is simulated' }),
    el('ul', {},
      el('li', { html: '<b>Changed by this panel:</b> the simulated world only. The controller is never retrained; it meets each change as it was trained, for fresh water on Earth.' }),
      el('li', { html: '<b>Simulated, exactly as in training:</b> the skeleton and its <span class="nm">694</span> muscles (activation dynamics, force-length-velocity) at 500 Hz.' }),
      el('li', { html: '<b>The water\'s force on the body:</b> a hydrodynamic model fitted to a particle (SPH) simulation of the same strokes. Buoyancy of 18,206 volume samples; pressure, suction, friction and added mass on 11,432 skin panels.' }),
      el('li', { html: '<b>Checked live:</b> the chart\'s dotted series is not computed from the forces. It is the body\'s mass times the acceleration measured from the motion of its center of mass, and it follows their sum.' })));
  physBody = el('div', { class: 'physbody' }, el('div', { class: 'actions' }, bDrain, bRelax, bShove), sliders,
    el('div', { class: 'label' }, 'Force along the heading, N', el('span', { class: 'aside', id: 'hoverT' })), legend, chart, nums, el('div', { class: 'actions' }, bReset), what);
  const root = el('div', { class: 'section' }, el('div', { class: 'label' }, 'Physics', el('span', { class: 'aside' }, 'the world, not the controller · ', physToggle)), physBody);
  return root;
}
function collapsePhys(collapsed) {
  physBody.hidden = collapsed;
  physToggle.textContent = collapsed ? 'show' : 'hide';
  physToggle.setAttribute('aria-expanded', String(!collapsed));
}
const ui = buildLeft();
const strokeBox = ui.strokeBox;
collapsePhys(params.get('physics') === '0');

function showPhysics() {
  for (const k of KNOBS) knobRows[k.key].set(phys[k.key] * k.scale);
  bDrain.setAttribute('aria-pressed', String(phys.rho === 0));
  bDrain.textContent = phys.rho === 0 ? 'Refill the pool' : 'Drain the pool';
  bRelax.setAttribute('aria-pressed', String(phys.relax));
  fx.setDry(phys.rho === 0);
}
function sendPhysics() {
  worker.postMessage({ type: 'physics', physics: { rho: phys.rho, g: phys.g, left: phys.left, right: phys.right, current: [0, phys.current], ankle: phys.ankle, relax: phys.relax } });
  showPhysics();
}
let rhoBefore = 1;
function drain() {
  if (phys.rho === 0) phys.rho = rhoBefore || 1;
  else { rhoBefore = phys.rho; phys.rho = 0; }
  sendPhysics();
}
function shove() { worker.postMessage({ type: 'shove', side: Math.random() < 0.5 ? -1 : 1 }); }
showPhysics();

// ---------------- the ledger: forces along the heading over the last seconds ----------------
// One row per control step (worker): time, thrust, drag, other, mass x acceleration, buoyancy, lift, weight, muscle power,
// power into the water, vertical mass x acceleration, floor contact. Kept in a ring; the chart reads the last HIST rows.
const LED = 12, HIST = 800, STEP = 0.01, hist = new Float32Array(LED * HIST);
let histCount = 0;
const mean = { buoy: 0, weight: 0, muscle: 0, water: 0, res2: 0, floor: 0 }; // running means over about two seconds
let histEpisode = -1;
function record(rows, ep) {
  if (!rows) return;
  if (ep !== histEpisode) { // a new start: the chart and the means begin again
    histEpisode = ep; histCount = 0; yTop = 100;
    mean.res2 = mean.floor = 0;
  }
  for (let o = 0; o + LED <= rows.length; o += LED) {
    hist.set(rows.subarray(o, o + LED), LED * (histCount % HIST));
    histCount++;
    const a = STEP / 2, ma = rows[o + 4];
    mean.buoy += a * (rows[o + 5] - mean.buoy); mean.weight += a * (rows[o + 7] - mean.weight);
    mean.muscle += a * (rows[o + 8] - mean.muscle); mean.water += a * (rows[o + 9] - mean.water);
    mean.floor += a * (rows[o + 11] - mean.floor);
    if (!Number.isNaN(ma)) mean.res2 += a * ((rows[o + 1] + rows[o + 2] + rows[o + 3] - ma) ** 2 - mean.res2);
  }
}
const row = (i) => LED * ((histCount - Math.min(histCount, HIST) + i) % HIST); // i-th oldest kept row
const SERIES = [ // value of a row, colour, legend element
  { f: (o) => hist[o + 1], css: '--thrust', el: 'lThrust' },
  { f: (o) => hist[o + 2], css: '--drag', el: 'lDrag' },
  { f: (o) => hist[o + 1] + hist[o + 2] + hist[o + 3], css: '--sum', el: 'lSum' },
];
const ledgerCanvas = $('#ledger');
let ink = {};
const readInk = () => { const css = getComputedStyle(document.documentElement); ink = Object.fromEntries(['--thrust', '--drag', '--sum', '--rule', '--rule-strong', '--ink', '--muted', '--faint', '--page', '--font'].map((k) => [k, css.getPropertyValue(k).trim()])); };
readInk();
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', readInk); // the theme follows the OS unless ?theme= fixes it
let hoverX = null, yTop = 100, textN = 0, ledgerSeen = true;
ledgerCanvas.addEventListener('pointermove', (e) => { hoverX = e.offsetX; });
ledgerCanvas.addEventListener('pointerleave', () => { hoverX = null; });
new IntersectionObserver((es) => { ledgerSeen = es[es.length - 1].isIntersecting; }).observe(ledgerCanvas); // phones: below the viewer
const nice = (x) => { const p = 10 ** Math.floor(Math.log10(x)), m = x / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 5 ? 5 : 10) * p; };

function drawLedger() {
  const c = ledgerCanvas, W = c.clientWidth, H = c.clientHeight, dpr = Math.min(devicePixelRatio, 2);
  if (!W || physBody.hidden || !ledgerSeen) return;
  if (c.width !== Math.round(W * dpr) || c.height !== Math.round(H * dpr)) { c.width = Math.round(W * dpr); c.height = Math.round(H * dpr); }
  const g = c.getContext('2d'), n = Math.min(histCount, HIST), L = 34, R = 4, T = 6, B = 15, pw = W - L - R, ph = H - T - B;
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, W, H);
  let top = 40;
  for (let i = 0; i < n; i++) { const o = row(i); top = Math.max(top, hist[o + 1], -hist[o + 2], Math.abs(hist[o + 4]) || 0); }
  const tick = nice(top / 2);
  top = Math.ceil(top / tick) * tick;
  yTop = top > yTop || top < 0.5 * yTop ? top : yTop; // the scale grows at once and shrinks only when half of it is unused
  const x = (i) => L + pw * (HIST - n + i) / (HIST - 1), y = (v) => T + ph * (1 - (v + yTop) / (2 * yTop));
  // grid: recessive hairlines, the zero line a little stronger; labels in muted ink
  g.font = `10px ${ink['--font']}`;
  g.textBaseline = 'middle';
  g.textAlign = 'right';
  const t2 = nice(yTop / 2);
  for (let v = -Math.floor(yTop / t2) * t2; v <= yTop; v += t2) {
    g.strokeStyle = v === 0 ? ink['--faint'] : ink['--rule'];
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(L, Math.round(y(v)) + 0.5); g.lineTo(W - R, Math.round(y(v)) + 0.5); g.stroke();
    g.fillStyle = ink['--muted'];
    g.fillText(String(Math.round(v)), L - 5, y(v));
  }
  g.textBaseline = 'alphabetic';
  g.textAlign = 'left'; g.fillText(`${(HIST * STEP).toFixed(0)} s ago`, L, H - 2);
  g.textAlign = 'right'; g.fillText('now', W - R, H - 2);
  g.save();
  g.beginPath(); g.rect(L, T - 2, pw, ph + 4); g.clip();
  g.lineJoin = g.lineCap = 'round';
  for (const s of SERIES) {
    g.strokeStyle = ink[s.css];
    g.lineWidth = 2;
    g.beginPath();
    for (let i = n & 1; i < n; i += 2) { const v = s.f(row(i)); g.lineTo(x(i), y(v)); } // every other step: two per pixel are enough
    g.stroke();
  }
  g.fillStyle = ink['--ink']; // mass x acceleration, measured: dots on top of the sum
  for (let i = n % 3; i < n; i += 3) { const v = hist[row(i) + 4]; if (!Number.isNaN(v)) g.fillRect(x(i) - 0.9, y(v) - 0.9, 1.8, 1.8); }
  g.restore();
  // the legend's numbers: the newest step, or the hovered one under a crosshair
  let at = n - 1;
  if (hoverX !== null && n) {
    at = Math.min(n - 1, Math.max(0, Math.round((hoverX - L) / pw * (HIST - 1)) - (HIST - n)));
    g.strokeStyle = ink['--muted'];
    g.lineWidth = 1;
    g.beginPath(); g.moveTo(Math.round(x(at)) + 0.5, T); g.lineTo(Math.round(x(at)) + 0.5, T + ph); g.stroke();
    for (const s of SERIES) { // a ring of the surface around each marker
      g.fillStyle = ink['--page']; g.beginPath(); g.arc(x(at), y(s.f(row(at))), 5, 0, 7); g.fill();
      g.fillStyle = ink[s.css]; g.beginPath(); g.arc(x(at), y(s.f(row(at))), 3.5, 0, 7); g.fill();
    }
  }
  if (hoverX === null && ++textN % 4) return; // the numbers: five times a second unless one is being read off
  $('#hoverT').textContent = hoverX !== null && n ? `${((n - 1 - at) * STEP).toFixed(2)} s ago` : '';
  const N = (v) => (Number.isNaN(v) ? '–' : `${v < 0 ? '−' : ''}${Math.abs(v).toFixed(0)}`);
  if (n) {
    const o = row(at);
    for (const s of SERIES) $(`#${s.el}`).textContent = N(s.f(o));
    $('#lMa').textContent = N(hist[o + 4]);
  }
  $('#nBuoy').textContent = `${mean.buoy.toFixed(0)} · ${mean.weight.toFixed(0)} N`;
  $('#nPower').textContent = `${mean.muscle.toFixed(0)} · ${mean.water.toFixed(0)} W`;
  $('#nRes').textContent = mean.floor > 0.02 ? 'on the floor' : `${Math.sqrt(mean.res2).toFixed(1)} N rms`;
}

// ---------------- render loop ----------------
let last = performance.now(), tickN = 0;
renderer.setAnimationLoop(() => {
  const now = performance.now(), dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  frameDt = dt;
  uniforms.uTime.value = now / 1000;
  if (latest) { applyFrame(latest); latest = null; if (dbg) dbg.drawn++; }
  stepSplashes(dt);
  controls.update();
  camera.updateMatrixWorld();
  fx.update(dt, look); // heightfield: immersion masks, wave equation, stamps
  fx.prepass([spray]); // the frame's shadow map, refraction (+ reflection) targets for this camera
  renderer.render(scene, camera);
  if (++tickN % 3 === 0) drawLedger(); // 20 redraws a second are plenty for a chart
  if (tickN % 15 === 0 && lastFrame) ui.update(lastFrame);
  if (dbg) dbg.loopMs += 0.05 * (performance.now() - now - dbg.loopMs);
});

// the page's state, for tests
window.__swim = () => ({ ready: !!info, frames, simT: lastFrame?.simT, stepMs: lastFrame?.stepMs, realTime: realTime(), speed: lastFrame?.speed, heading: lastFrame?.heading,
  root: lastFrame?.root, stroke: lastFrame?.stroke, rate: lastFrame?.rate, yaw: lastFrame?.yaw, failed: lastFrame?.failed, episode: lastFrame?.episode,
  threads: info?.threads, isolated: info?.isolated, mobile: info?.mobile, generator: !!info?.generator, quality: QUALITY, dpr: renderer.getPixelRatio() });
