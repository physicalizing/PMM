// The rough-terrain page: keyboard / gamepad / touch stick -> the simulation worker (worker.mjs: the locomotion page's
// loop on a heightfield: G with the terrain heights plans, pi with its height scan executes in physics), its frames ->
// the Geno rig. One column per shown character (shared/stage.mjs split screen): Ours (G + π, physics) by default,
// Ours (G only) beside it with key 1. The heightfield is drawn from the very grid the physics and the networks use
// (MuJoCo's two triangles per cell), hillshaded by a fixed low sun, darker with the slope, with height contours every
// 0.25 m / 1 m. Layout as the locomotion page (../loco/): everything adjustable in the left column (characters, terrain,
// locomotion sliders, replanning, timing, keys); the viewer keeps the input HUD and
// the display row (footprints: shared/prints.mjs, the loco skate rule above the ground under the toe).
// Keys: WASD move (away from the camera), Shift run, Space sprint, F lock facing, Q / E turn the facing, 1 / 2 show /
// hide, M next map, R stand up here, O back home, P pause, + / - pace, C ragdoll, T trajectory, U overlays, H HUD.
//
// Falls: the page's looser, debounced rule (core.PAGE_FALL); ?fall=evaluation = the paper's.
// URL: ?map=hmap_004|hmap_007|hmap_013|hmap_000, ?show=phys,kin, ?ep=wasm|webgpu,
// ?lead=<steps>, ?script=<name> (a scripted input from ../loco/control.mjs SCRIPTS, for tests), ?touch.

import * as THREE from 'three';
import { chrome, $, el, loadingPanel, cssVar, slider, roleSwitch, displayOptions } from '../shared/page.mjs';
import { prefetch } from '../shared/prefetch.mjs';
import { Stage } from '../shared/stage.mjs';
import { BESIDE, BESIDE_M, loadRig, lerpFrame } from '../shared/rig.mjs';
import { SKATE } from '../shared/prints.mjs';
import { SPEEDS, SPEED_RANGE, PACE_RANGE, TURN_RANGE, MOVE_RANGE, LEASH_RANGE, HOP_RANGE, MOVE_SENSITIVITY, TURN_RATE, SAMPLES, FUTURE, stickToWorld,
  SCRIPTS, InputScript } from '../loco/control.mjs';
import { VIEW, TITLE } from './session.mjs';
import { HeightGrid } from './terrain.mjs';

const DELAY = 2 / 60; // s: the render time trails the newest frame by this much
const RING = 12;
const ORANGE = new THREE.Color('#ffa100'), ORANGE_PALE = new THREE.Color('#ffc88c'), MARKS = Math.ceil(SAMPLES / 5);
const ARROW = new THREE.ConeGeometry(0.02, 0.25, 10).translate(0, 0.125, 0).rotateZ(-Math.PI / 2);
const DOT = new THREE.SphereGeometry(0.025, 10, 8);
const SHORT = { kin: 'kinematic', phys: 'physics' };
const ROLE = { kinematic: '--role-kin', physics: '--role-phys' };
const CAM_CLEAR = 0.6; // m: the camera stays this far above the ground under it

// ---------------------------------------------------------------------------------------------------------- stage
/** shared Stage whose cameras also follow the ground's height (smoothed) and stay above the terrain */
class TerrainStage extends Stage {
  constructor(view, opts) {
    super(view, opts);
    this.floor.visible = false; // the heightfield replaces the plane
    this.groundAt = () => 0;
  }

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
    if (!this.columns.length) {
      this.renderer.setScissor(0, 0, this.view.clientWidth, H);
      this.renderer.clear();
    }
  }

  snap() { super.snap(); this.snapZ = true; }
}

/** the heightfield as a mesh: one vertex per grid point, two triangles per cell split along MuJoCo's diagonal
 * (r, c) - (r + 1, c + 1), so what is drawn is the surface the feet collide with */
function terrainMesh(g, theme) {
  const n = g.H * g.W, pos = new Float32Array(3 * n);
  for (let r = 0, i = 0; r < g.H; r++) for (let c = 0; c < g.W; c++, i++) { pos[3 * i] = g.x0 + c * g.cell; pos[3 * i + 1] = g.y0 + r * g.cell; pos[3 * i + 2] = g.h[i]; }
  const idx = new Uint32Array(6 * (g.H - 1) * (g.W - 1));
  let k = 0;
  for (let r = 0; r < g.H - 1; r++) for (let c = 0; c < g.W - 1; c++) {
    const a = r * g.W + c, b = a + 1, d = a + g.W, e = d + 1;
    idx[k++] = a; idx[k++] = b; idx[k++] = e; // (r,c) (r,c+1) (r+1,c+1)
    idx[k++] = a; idx[k++] = e; idx[k++] = d; // (r,c) (r+1,c+1) (r+1,c)
  }
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(pos, 3));
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  geo.computeVertexNormals();
  geo.computeBoundingSphere();
  const mesh = new THREE.Mesh(geo, terrainMaterial(theme));
  mesh.receiveShadow = true;
  mesh.layers.enableAll();
  return mesh;
}

/** MeshStandardMaterial whose albedo is the floor's 1 m checker (as on the other pages), darkened with the slope,
 * hillshaded by a fixed low sun (flat ground keeps the floor's tone), with height contours every 0.25 m and 1 m and the
 * 1 m grid, all antialiased by screen-space derivatives */
function terrainMaterial(theme) {
  const m = new THREE.MeshStandardMaterial({ roughness: 0.95, metalness: 0 });
  const u = { uA: { value: new THREE.Color() }, uB: { value: new THREE.Color() }, uSteep: { value: new THREE.Color() },
    uMajor: { value: new THREE.Color() }, uMinor: { value: new THREE.Color() }, uGrid: { value: new THREE.Color() } };
  m.userData.uniforms = u;
  m.userData.theme = () => {
    const col = (name, fb) => new THREE.Color(cssVar(name) || fb);
    u.uA.value.copy(col('--scene-floor', '#d9d7d0')); u.uB.value.copy(col('--scene-floor-2', '#d2d0c8'));
    u.uSteep.value.copy(col('--terrain-steep', '#b9b2a3'));
    u.uMajor.value.copy(col('--terrain-contour', '#a9a69c')); u.uMinor.value.copy(col('--terrain-contour-minor', '#c4c1b8'));
    u.uGrid.value.copy(col('--scene-grid-minor', '#cbc9c1'));
  };
  m.userData.theme();
  void theme;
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
  // hillshade (cartography): a fixed sun in the north-west, 40 deg up; flat ground keeps its floor tone, slopes that
  // face the sun lighten, slopes that face away darken, whatever the scene's lights and the camera do
  float hs = dot(n, normalize(vec3(-0.542, 0.542, 0.643)));
  c *= clamp(1.0 + 1.25 * (hs - 0.643), 0.5, 1.18);
  c = mix(c, uGrid, 0.45 * gridLine(vW.xy, 0.6));
  c = mix(c, uMinor, 0.85 * iso(vW.z * 4.0, 0.65));
  c = mix(c, uMajor, iso(vW.z, 1.0));
  diffuseColor.rgb = c;
}`);
  };
  return m;
}

// ---------------------------------------------------------------------------------------------------------- page
chrome({ task: 'terrain' });
await prefetch(); // this tab's files, once
const q = new URLSearchParams(location.search);
const view = $('#view');
const stage = new TerrainStage(view, { azimuth: 0.35, elevation: 0.36 });
const panel = loadingPanel(view, 'Loading the rough-terrain demo', [['rig', 'Character'], ['runtime', 'Physics + ORT'], ['models', 'Networks + map'], ['start', 'Start']]);
const colors = Object.fromEntries(Object.entries(ROLE).map(([k, v]) => [k, cssVar(v)]));
const fallColor = cssVar('--role-fall');
const rig = await loadRig('../shared/assets/geno/geno.json', (r, t) => panel.set('rig', t ? r / t : 0, `${(r / 1e6).toFixed(2)} MB`));
panel.done('rig');
const nb = rig.driveBodies.length;
const actors = Object.fromEntries(VIEW.map((md) => [md, rig.actor({ color: colors[md] })]));
const plans = Object.fromEntries(VIEW.map((md) => [md, planObject(colors[md])]));
let grid = null, terrain = null;
stage.groundAt = (x, y) => (grid ? grid.ground(x, y) : 0);
for (const a of Object.values(actors)) a.setFootprints(SKATE.terrain, { ground: stage.groundAt });
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => terrain?.material.userData.theme());

// ---------------------------------------------------------------------------------------------------------- worker
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
let info = null, last = null, fell = {}, frames = 0, renderT = null, buf = null;
const ring = [];
const state = { paused: false };
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') { if (m.key === 'map') ui.note(`loading the map ${(100 * m.frac).toFixed(0)} %`); else panel.set(m.key, m.frac, m.text); }
  else if (m.type === 'error') { panel.fail(m.message); console.error(m.message); }
  else if (m.type === 'ready') {
    info = m;
    if (m.geoms) for (const a of Object.values(actors)) a.setRagdoll(m.geoms);
    applyDisplay(disp.values);
    for (const k of ['runtime', 'models', 'start']) panel.done(k);
    panel.close();
    ui.ready(m);
    onMap(m);
    const want = q.get('show');
    if (want) {
      const target = want.split(',').map((s) => SHORT[s] ?? s);
      for (const md of VIEW) if (target.includes(md) !== m.show.includes(md)) worker.postMessage({ type: 'toggle', md });
    }
  } else if (m.type === 'switching') ui.note(`loading ${m.map}`);
  else if (m.type === 'map') { onMap(m); ring.length = 0; renderT = null; clearPrints(); ui.note(''); }
  else if (m.type === 'frame') {
    last = m;
    frames++;
    if (ring.length && m.k <= ring[ring.length - 1].k) { ring.length = 0; clearPrints(); }
    ring.push(m);
    if (ring.length > RING) ring.shift();
  }
};
worker.onerror = (e) => { panel.fail(`worker: ${e.message || 'failed to start'}`); console.error('worker', e.message, e.filename, e.lineno); };
worker.postMessage({ type: 'load', base: new URL('./', location.href).href, map: q.get('map'), bodies: Array.from(rig.driveBodies),
  ep: q.get('ep') || 'auto', lead: q.get('lead') ? Number(q.get('lead')) : undefined, fall: q.get('fall'), edge: q.get('edge') ? Number(q.get('edge')) : undefined });

/** a new map: its grid for the page (mesh, plan lines, camera), the ragdoll geoms */
function onMap(m) {
  grid = new HeightGrid(m.grid.h, m.grid.H, m.grid.W, m.grid.x0, m.grid.y0, m.grid.cell);
  if (terrain) { stage.remove(terrain); terrain.geometry.dispose(); terrain.material.dispose(); }
  terrain = terrainMesh(grid);
  stage.add(terrain, -1);
  if (m.geoms) for (const a of Object.values(actors)) a.setRagdoll(m.geoms);
  applyDisplay(disp.values);
  ui.setMap(m.map);
  stage.snap();
}

// ---------------------------------------------------------------------------------------------------------- panels
const disp = displayOptions('terrain', { items: ['mesh', 'ragdoll', 'skeleton', 'trajectory', 'reference', 'follow'], keys: { ragdoll: 'C', trajectory: 'T' },
  onChange: (v) => applyDisplay(v) });
view.append(disp);
function applyDisplay(v) {
  for (const a of Object.values(actors)) a.setDisplay(v);
  stage.mode = v.follow ? 'follow' : 'fixed';
  worker.postMessage({ type: 'plan', on: v.trajectory || v.reference });
}
const ui = buildPanels();

function buildPanels() {
  // the viewer: the input HUD only (as on the locomotion page)
  const keys = {};
  const kb = (code, text, wide) => (keys[code] = el('kbd', { class: wide ? 'wide' : null, text }));
  const hudInfo = el('dl');
  view.append(el('div', { class: 'ov tl hud' },
    el('div', { class: 'label', text: 'Input' }),
    el('div', { class: 'hudrow' },
      el('div', { class: 'kbs' },
        el('div', { class: 'kbrow', style: { paddingLeft: '24px' } }, kb('w', 'W')),
        el('div', { class: 'kbrow' }, kb('a', 'A'), kb('s', 'S'), kb('d', 'D'), kb('q', 'Q'), kb('e', 'E')),
        el('div', { class: 'kbrow' }, kb('shift', 'Shift', true), kb('space', 'Space', true), kb('f', 'F'))),
      hudInfo)));

  // the left column: what can be changed, then what is only read (../loco/main.mjs's order, plus the terrain)
  const left = $('#left'), section = (label, aside, ...kids) => el('div', { class: 'section' }, el('div', { class: 'label' }, label, aside ? el('span', { class: 'aside', text: aside }) : null), ...kids);
  const toggles = {};
  const swList = el('div', { class: 'sw-list' }, VIEW.map((md, k) => {
    const sw = roleSwitch(TITLE[md], colors[md], false, () => worker.postMessage({ type: 'toggle', md }));
    sw.append(el('kbd', { text: String(k + 1) }));
    sw.input.disabled = true;
    toggles[md] = sw;
    return sw;
  }));
  const bReset = el('button', { class: 'btn sm', text: 'Reset', title: 'R: a fresh start where the character is', onclick: () => reset('here') });
  const bHome = el('button', { class: 'btn sm', text: 'Home', title: 'O: back to the map\'s start', onclick: () => reset('home') });
  const bPause = el('button', { class: 'btn sm', text: 'Pause', title: 'P', onclick: () => setPause(!state.paused) });
  const bLock = el('button', { class: 'btn sm', text: 'Lock facing', title: 'F', onclick: () => worker.postMessage({ type: 'lock' }) });
  const mapList = el('div', { class: 'list' }), status = el('p', { class: 'msg' });
  const set = { pace: 1, walk: SPEEDS.walk, run: SPEEDS.run, sprint: SPEEDS.sprint, rate: TURN_RATE, move: MOVE_SENSITIVITY, leash: 0, hop: 3, blend: 2 };
  const send = () => worker.postMessage({ type: 'set', set: { pace: set.pace, speeds: { walk: set.walk, run: set.run, sprint: set.sprint },
    turn: { rate: set.rate, move: set.move, leash: set.leash }, plan: { hop: set.hop, blend: Math.min(set.blend, set.hop - 1) } } });
  const sl = {};
  const mk = (key, label, range, step, fmt) => (sl[key] = slider(label, { min: range[0], max: range[1], step, value: set[key], fmt }, (v) => {
    set[key] = v;
    if (key === 'hop') { sl.blend.input.max = v - 1; if (set.blend > v - 1) { set.blend = v - 1; sl.blend.set(set.blend); } }
    send();
  }));
  const timeInfo = el('dl'), bar = el('div', { class: 'bar' }, el('i')), msg = el('p', { class: 'msg' });
  left.append(
    el('div', { class: 'section flush' }, el('div', { class: 'label' }, 'Characters', el('span', { class: 'aside', text: 'side by side, one input' })), swList,
      el('div', { class: 'actions' }, bReset, bHome, bPause, bLock)),
    section('Terrain', 'PFNN demo maps', mapList, status,
      el('p', { class: 'note', text: 'Resampled to the training cell (7.9 cm). Hills, Rocks, Flat: mirror-tiled 3 x 3 around the original map; Cliffs: the map alone. Near the edge the character returns home.' })),
    section('Locomotion', 'live',
      el('div', { class: 'sliders' }, mk('pace', 'pace', PACE_RANGE, 0.05, (v) => v.toFixed(2)), mk('walk', 'walk m/s', SPEED_RANGE.walk, 0.01, (v) => v.toFixed(2)),
        mk('run', 'run m/s', SPEED_RANGE.run, 0.05, (v) => v.toFixed(2)), mk('sprint', 'sprint m/s', SPEED_RANGE.sprint, 0.05, (v) => v.toFixed(2)),
        mk('rate', 'turn rate', TURN_RANGE, 5, (v) => `${v}°/s`), mk('move', 'move resp.', MOVE_RANGE, 0.5, (v) => `${v}/s`),
        mk('leash', 'facing leash', LEASH_RANGE, 5, (v) => (v ? `${v}°` : 'off')))),
    section('Replanning', 'next block',
      el('div', { class: 'sliders' }, mk('hop', 'hop', HOP_RANGE, 1, (v) => `${v}`), mk('blend', 'blend', [0, 2], 1, (v) => `${v}`)),
      el('p', { class: 'note', text: 'G replans every hop frames (30 fps) and cross-fades the first blend frames; trained and evaluated with hop 3.' })),
    section('Timing', 'budget 100 ms per block', timeInfo, bar, msg),
    section('Keys', null, el('p', { class: 'keys', html: '<b>WASD</b> move (away from the camera) · <b>Shift</b> run · <b>Space</b> sprint · <b>F</b> lock facing · '
      + '<b>Q / E</b> turn · <b>1 / 2</b> characters · <b>M</b> next map · <b>R</b> reset · <b>O</b> home · <b>P</b> pause · <b>+ / −</b> pace · <b>C</b> ragdoll · '
      + '<b>T</b> trajectory · <b>U</b> overlays · <b>H</b> HUD · drag to orbit, wheel to zoom' })));
  let noteTimer = 0;

  function setPause(on) { state.paused = on; bPause.setAttribute('aria-pressed', String(on)); worker.postMessage({ type: 'pause', on }); }
  let homes = 0;
  return {
    keys, toggles, setPause, bLock,
    ready(m) {
      for (const md of VIEW) toggles[md].input.disabled = !m.available.includes(md);
      mapList.replaceChildren(...m.maps.map((x) => el('button', { 'data-id': x.name, onclick: () => worker.postMessage({ type: 'map', name: x.name }) },
        x.label, el('span', { class: 'sub', text: `${x.name} · ${x.lo.toFixed(1)}…${x.hi.toFixed(1)} m · ${x.extent[0].toFixed(0)} × ${x.extent[1].toFixed(0)} m` }))));
    },
    setMap(name) { for (const b of mapList.children) b.setAttribute('aria-pressed', String(b.dataset.id === name)); },
    paceStep(d) { set.pace = Math.round(Math.min(PACE_RANGE[1], Math.max(PACE_RANGE[0], set.pace + d)) * 100) / 100; sl.pace.set(set.pace); send(); },
    note(text, ms = 0) {
      clearTimeout(noteTimer);
      status.textContent = text;
      if (text && ms) noteTimer = setTimeout(() => { status.textContent = ''; }, ms);
    },
    update(m, held) {
      for (const [k, kbd] of Object.entries(keys)) kbd.classList.toggle('on', !!held[k] || (k === 'f' && m.hud.locked));
      bLock.setAttribute('aria-pressed', String(!!m.hud.locked));
      for (const md of VIEW) toggles[md].input.checked = m.show.includes(md);
      const h = m.hud, t = m.timing;
      hudInfo.replaceChildren(...dl([['gait', h.label ?? '-'], ['facing', h.locked ? 'locked' : 'free'], ['set speed', `${(h.setpoint ?? 0).toFixed(2)} m/s`],
        ['grade', `${h.grade >= 0 ? '+' : ''}${(100 * h.grade).toFixed(0)} %`], ['falls', String(h.falls)]]));
      timeInfo.replaceChildren(...dl([['G (parallel)', `${t.g.toFixed(1)} ms`], ['G median', `${t.gMed.toFixed(1)} ms`], ['pi + physics', `${t.step.toFixed(1)} ms`],
        ['block', `${t.block.toFixed(1)} / ${t.budget.toFixed(0)} ms`], ['hop / blend', `${h.hop} / ${h.blend}`],
        ['G workers', info ? (info.threads.ep === 'webgpu' ? `${info.threads.gWorkers} on GPU` : `${info.threads.gWorkers} x ${info.threads.g} threads`) : '-'],
        ['real time', `x${t.rate.toFixed(2)}`]]));
      const fr = t.block / t.budget;
      bar.firstChild.style.width = `${Math.min(100, 100 * fr)}%`;
      bar.classList.toggle('warn', fr > 0.85 && fr <= 1);
      bar.classList.toggle('over', fr > 1);
      msg.textContent = t.rate < 0.97 ? `below real time: slow motion x${t.rate.toFixed(2)}${info?.threads.isolated ? '' : ' (not cross-origin isolated: 1 thread)'}` : '';
      if (h.homes > homes) { homes = h.homes; this.note('the edge of the map: back home', 2500); }
    },
  };
}

function dl(rows) { return rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]); }

// ---------------------------------------------------------------------------------------------------------- input
const held = {};
const CODES = { KeyW: 'w', KeyA: 'a', KeyS: 's', KeyD: 'd', KeyQ: 'q', KeyE: 'e', ShiftLeft: 'shift', ShiftRight: 'shift', Space: 'space' };
addEventListener('keydown', (e) => {
  if (e.target.tagName === 'INPUT' && e.target.type !== 'range' && e.target.type !== 'checkbox') return;
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const k = CODES[e.code];
  if (k) { held[k] = true; if (k === 'space') e.preventDefault(); sendInput(); return; }
  if (e.repeat) return;
  const d = { Digit1: 0, Digit2: 1 }[e.code];
  if (d !== undefined && info?.available.includes(VIEW[d])) worker.postMessage({ type: 'toggle', md: VIEW[d] });
  else if (e.code === 'KeyF') worker.postMessage({ type: 'lock' });
  else if (e.code === 'KeyR') reset('here');
  else if (e.code === 'KeyO') reset('home');
  else if (e.code === 'KeyM' && info) { const i = info.maps.findIndex((x) => x.name === last?.map); worker.postMessage({ type: 'map', name: info.maps[(i + 1) % info.maps.length].name }); }
  else if (e.code === 'KeyP') ui.setPause(!state.paused);
  else if (e.code === 'Equal' || e.code === 'NumpadAdd') ui.paceStep(0.1);
  else if (e.code === 'Minus' || e.code === 'NumpadSubtract') ui.paceStep(-0.1);
  else if (e.code === 'KeyT') disp.toggle('trajectory');
  else if (e.code === 'KeyC') disp.toggle('ragdoll');
  else if (e.code === 'KeyU') view.classList.toggle('nopanels');
  else if (e.code === 'KeyH') view.classList.toggle('nohud');
});
addEventListener('keyup', (e) => { const k = CODES[e.code]; if (k) { held[k] = false; sendInput(); } });
addEventListener('blur', () => { for (const k in held) held[k] = false; sendInput(); });

// touch screens: a virtual stick (bottom left) and run / sprint buttons, fed to the worker as the gamepad's `pad`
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

// a scripted input (?script=<name>: ../loco/control.mjs SCRIPTS) drives the stick like a gamepad, for tests
const TERRAIN_SCRIPTS = { // 30 s on a map: walk, turn, run, turn back, walk, stop
  hills: [{ t: 0, stick: [0, 0], gait: 'walk' }, { t: 1, stick: [0, 1] }, { t: 7, stick: [1, 0] }, { t: 11, stick: [0, 1], gait: 'run' },
    { t: 16, stick: [-1, 0], gait: 'walk' }, { t: 20, stick: [0, -1] }, { t: 25, stick: [0, 1] }, { t: 28, stick: [0, 0] }, { t: 30, end: true }],
};
// drive60 (60 s; pfnn/control.mjs has the same): hills, then the pfnn page's tour
TERRAIN_SCRIPTS.drive60 = [...TERRAIN_SCRIPTS.hills.filter((e) => !e.end), ...[{ t: 0, stick: [0, 1], gait: 'walk' }, { t: 4, gait: 'run' }, { t: 8, gait: 'sprint' },
  { t: 11, stick: [1, 0], gait: 'walk' }, { t: 15, stick: [0, 1] }, { t: 20, stick: [0, 0] }, { t: 22, stick: [0, -1], gait: 'run' }, { t: 27, stick: [0, 0] },
  { t: 30, end: true }].map((e) => ({ ...e, t: e.t + 30 }))];
const SCR = { ...SCRIPTS, ...TERRAIN_SCRIPTS };
const script = q.get('script') && SCR[q.get('script')] ? new InputScript(SCR[q.get('script')], q.get('script')) : null;
let scriptT0 = null;

const camYaw = () => stage.orbit.azimuth;
let padPrev = {};
function readPad() {
  if (script && info) {
    scriptT0 ??= performance.now();
    script.due((performance.now() - scriptT0) / 1000);
    return { stick: script.stick, run: script.gait === 'run', sprint: script.gait === 'sprint', face: null };
  }
  const gp = navigator.getGamepads?.()[0];
  if (!gp) return touch.on ? { stick: touch.stick, run: touch.run, sprint: touch.sprint, face: null } : null;
  const dz = (x, y) => (Math.hypot(x, y) < 0.2 ? [0, 0] : [x, y]);
  const [lx, ly] = dz(gp.axes[0] ?? 0, gp.axes[1] ?? 0), [rx, ry] = dz(gp.axes[2] ?? 0, gp.axes[3] ?? 0);
  const b = (i) => !!gp.buttons[i]?.pressed;
  const pad = { stick: [lx, -ly], run: b(10) || b(5), sprint: (gp.buttons[7]?.value ?? 0) > 0.3, face: null };
  if (Math.hypot(rx, ry) > 0.5) { const f = stickToWorld([rx, -ry], camYaw()), n = Math.hypot(f[0], f[2]); pad.face = [f[0] / n, 0, f[2] / n]; }
  if (b(9) && !padPrev.start) reset('home');
  if (b(11) && !padPrev.r3 && last?.hud.locked) worker.postMessage({ type: 'lock' });
  padPrev = { start: b(9), r3: b(11) };
  return pad;
}
function sendInput() { worker.postMessage({ type: 'input', input: { keys: { ...held }, pad: readPad(), camYaw: camYaw() } }); }

// ---------------------------------------------------------------------------------------------------------- drawing
let columnsOf = '';
function setColumns(show) {
  const cols = VIEW.filter((md) => show.includes(md));
  if (cols.join() === columnsOf) return;
  const first = !columnsOf;
  columnsOf = cols.join();
  for (const md of VIEW) { stage.remove(actors[md].object); stage.remove(plans[md].group); }
  stage.setColumns(cols.map((md) => ({ title: TITLE[md], color: colors[md] })));
  cols.forEach((md, i) => { stage.add(actors[md].object, i); stage.add(plans[md].group, i); stage.follow(i, actors[md].root); });
  if (first) stage.snap();
}

/** the plan drawing of the loco page, on the ground: the controller's 76 samples (ink for the 45 G sees, grey after),
 * a dot and a facing arrow every 5 samples, and the 60 Hz reference's root path in the character's colour */
function planObject(color) {
  const group = new THREE.Group(), ink = new THREE.Color(cssVar('--ink')), grey = new THREE.Color(cssVar('--faint'));
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(SAMPLES * 3), 3));
  const col = new Float32Array(SAMPLES * 3);
  for (let s = 0; s < SAMPLES; s++) (s <= FUTURE ? ink : grey).toArray(col, 3 * s);
  geo.setAttribute('color', new THREE.BufferAttribute(col, 3));
  const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ vertexColors: true }));
  const dots = new THREE.InstancedMesh(DOT, new THREE.MeshBasicMaterial(), MARKS);
  const arrows = new THREE.InstancedMesh(ARROW, new THREE.MeshBasicMaterial(), MARKS);
  for (let k = 0; k < MARKS; k++) { dots.setColorAt(k, 5 * k > FUTURE ? grey : ink); arrows.setColorAt(k, 5 * k > FUTURE ? ORANGE_PALE : ORANGE); }
  const ref = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(17 * 3), 3)), new THREE.LineBasicMaterial({ color }));
  const traj = new THREE.Group();
  traj.add(line, dots, arrows);
  for (const o of [line, dots, arrows, ref]) { o.frustumCulled = false; o.castShadow = false; }
  group.add(traj, ref);
  group.visible = false;
  return { group, traj, line, dots, arrows, ref };
}

const _mx = new THREE.Matrix4(), _qa = new THREE.Quaternion(), _va = new THREE.Vector3(), _one3 = new THREE.Vector3(1, 1, 1), _ez = new THREE.Vector3(0, 0, 1);
function drawPlan(md, plansArr, i) {
  const p = plans[md], W = SAMPLES * 6 + 17 * 3, o = i * W, lift = 0.04;
  const pos = p.line.geometry.attributes.position.array;
  for (let s = 0; s < SAMPLES; s++) { pos[3 * s] = plansArr[o + 6 * s]; pos[3 * s + 1] = plansArr[o + 6 * s + 1]; pos[3 * s + 2] = plansArr[o + 6 * s + 2] + lift; }
  p.line.geometry.attributes.position.needsUpdate = true;
  for (let k = 0; k < MARKS; k++) {
    const a = o + 6 * 5 * k;
    _va.set(plansArr[a], plansArr[a + 1], plansArr[a + 2] + lift);
    p.dots.setMatrixAt(k, _mx.makeTranslation(_va.x, _va.y, _va.z));
    _qa.setFromAxisAngle(_ez, Math.atan2(plansArr[a + 4], plansArr[a + 3]));
    p.arrows.setMatrixAt(k, _mx.compose(_va, _qa, _one3));
  }
  p.dots.instanceMatrix.needsUpdate = p.arrows.instanceMatrix.needsUpdate = true;
  const rp = p.ref.geometry.attributes.position.array;
  for (let s = 0; s < 17; s++) {
    const x = plansArr[o + SAMPLES * 6 + 3 * s], y = plansArr[o + SAMPLES * 6 + 3 * s + 1];
    rp[3 * s] = x; rp[3 * s + 1] = y; rp[3 * s + 2] = (grid ? grid.ground(x, y) : 0) + lift + 0.01;
  }
  p.ref.geometry.attributes.position.needsUpdate = true;
}

/** the frame to draw now (../loco/main.mjs): the render time follows the display clock, pulled toward a frame and a
 * half behind the newest; poses interpolated between the two frames around it */
function drawable(dt) {
  if (!ring.length) return null;
  const newest = ring[ring.length - 1], tNew = newest.k / 60, target = tNew - DELAY;
  if (renderT == null || Math.abs(target - renderT) > 0.25) renderT = target;
  else renderT += dt + (target - renderT) * Math.min(1, 3 * dt);
  renderT = Math.min(renderT, tNew);
  let b = ring.findIndex((f) => f.k / 60 >= renderT);
  if (b < 0) b = ring.length - 1;
  const fb = ring[b], fa = ring[Math.max(0, b - 1)];
  if (fa === fb || fa.modes.join() !== fb.modes.join()) return { m: fb, frame: fb.frame };
  const alpha = Math.min(1, Math.max(0, (renderT - fa.k / 60) / ((fb.k - fa.k) / 60)));
  if (!buf || buf.length !== fb.frame.length) buf = new Float32Array(fb.frame.length);
  return { m: fb, frame: lerpFrame(buf, fa.frame, 0, fb.frame, 0, fb.frame.length / 7, alpha) };
}

// footprints (../loco/main.mjs): each frame from the worker stamps once the render time has passed it; a new map, a
// restart of the clock or a reset clears them
let printK = -1;
function stampPrints() {
  const t = renderT ?? 0;
  if (disp.values.footprints) {
    for (let r = 0; r < ring.length; r++) {
      const f = ring[r];
      if (f.k <= printK) continue;
      if (f.k / 60 > t + 1e-9) break;
      for (let i = 0; i < f.modes.length; i++) actors[f.modes[i]].prints.stamp(f.frame, 7 * nb * i, f.k / 60);
      printK = f.k;
    }
  }
  for (const md of VIEW) actors[md].prints.at(t);
}
function clearPrints() { printK = -1; for (const md of VIEW) actors[md].prints.clear(); }
function reset(where) { worker.postMessage({ type: 'reset', where }); clearPrints(); }

stage.onFrame = (dt) => {
  sendInput();
  const d = drawable(dt);
  if (!d) return;
  const m = last;
  setColumns(d.m.show);
  d.m.modes.forEach((md, i) => {
    const a = actors[md];
    a.pose(d.frame, 7 * nb * i);
    if (fell[md] !== d.m.fell[i]) { fell[md] = d.m.fell[i]; a.setColor(d.m.fell[i] ? fallColor : colors[md]); }
  });
  stampPrints();
  const v = disp.values;
  for (const md of VIEW) plans[md].group.visible = false;
  m.modes.forEach((md, i) => {
    const p = plans[md];
    p.group.visible = !!m.plans;
    p.traj.visible = v.trajectory;
    p.ref.visible = v.reference;
    if (m.plans) drawPlan(md, m.plans, i);
  });
  ui.update(m, held);
};

// the page's state, for tests
window.__terrain = () => ({ ready: !!info, frames, t: last?.t, map: last?.map, show: last?.show, timing: last?.timing, hud: last?.hud, info: info && { ...info, grid: undefined },
  fell: last?.fell, roots: last ? last.modes.map((md, i) => [md, ...Array.from(last.frame.subarray(7 * nb * i, 7 * nb * i + 3)).map((x) => +x.toFixed(3))]) : null });
