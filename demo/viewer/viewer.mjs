// Offline viewer: plays the npz files of inference/run.py with the web demo's renderer (shared/stage.mjs, the Geno rig,
// ragdoll, footprints), one column per file, side by side. Open demo/viewer/ (python demo/serve.py) and drop the files
// in, or pass ?files=<url>,<url> (paths under demo/). ?clean hides everything but the 3D view (visualize/render.py uses
// it, with window.__viewer for frame-exact capture).

import * as THREE from 'three';
import { chrome, $, el, cssVar, displayOptions, roleSwitch, paperLink } from '../shared/page.mjs';
import { Stage } from '../shared/stage.mjs';
import { loadRig } from '../shared/rig.mjs';
import { SKATE } from '../shared/prints.mjs';
import { Player } from '../shared/player.mjs';
import { readNpz } from './npz.mjs';

const q = new URLSearchParams(location.search);
const CLEAN = q.has('clean');
if (CLEAN) document.documentElement.classList.add('clean');
// columns titled as on the demo page; colours by role
const ROLE = {
  'baseline/kinematic': { title: 'CAMDM', paper: 'CAMDM', color: '--role-base', order: 0 },
  'ours/kinematic': { title: 'Ours (G only)', color: '--role-kin', order: 1 },
  'ours/wm': { title: 'Ours (G + π + WM)', color: '--role-wm', order: 2 },
  'ours/mujoco': { title: 'Ours (G + π, physics)', color: '--role-phys', order: 3 },
};
ROLE['ours/physics'] = ROLE['ours/mujoco'];
ROLE['ours/kin'] = ROLE['ours/kinematic'];
ROLE['baseline/kin'] = ROLE['baseline/kinematic'];

class ViewStage extends Stage {
  frame() {
    if (this.fixedDt) this.lastT = performance.now() - 1000 * this.fixedDt; // capture: every frame advances by fixedDt
    super.frame();
  }
}

chrome({ root: '../' });
const view = $('#view');
const stage = new ViewStage(view, { azimuth: Number(q.get('az') ?? 0.35), elevation: Number(q.get('el') ?? 0.3) });
if (q.get('dist')) stage.orbit.distance = Number(q.get('dist'));
const rig = await loadRig('../shared/assets/geno/geno.json');
const geoms = await (await fetch('geno_geoms.json')).json();
const nb = rig.driveBodies.length;
const fallColor = cssVar('--role-fall');
let runs = [], duration = 0, fps = 60;

const disp = displayOptions('viewer', { items: ['mesh', 'ragdoll', 'skeleton', 'trajectory', 'follow'], titles: { trajectory: 'the route the character was given (route inputs only)' },
  onChange: (v) => applyDisplay(v) });
if (!CLEAN) view.append(disp);
const player = new Player(view, { onTime: (t) => poseAt(t) });
if (CLEAN) player.root.style.display = 'none';

function applyDisplay(v) {
  for (const r of runs) { r.actor.setDisplay(v); if (r.route) r.route.visible = v.trajectory; }
  stage.mode = v.follow ? 'follow' : 'fixed';
}

// ---------------------------------------------------------------------------------------------------- loading
/** files: [{name, bytes}] -> columns */
async function load(files) {
  for (const r of runs) { stage.remove(r.actor.object); if (r.route) stage.remove(r.route); }
  const loaded = [];
  for (const f of files) {
    const z = await readNpz(f.bytes);
    const T = z.body_pos.shape[0], P = new Float32Array(T * nb * 7);
    const bp = z.body_pos.data, bq = z.body_quat.data;
    for (let i = 0; i < T * nb; i++) { P.set(bp.subarray(3 * i, 3 * i + 3), 7 * i); P.set(bq.subarray(4 * i, 4 * i + 4), 7 * i + 3); }
    const key = `${z.model.data[0]}/${z.mode.data[0]}`, role = ROLE[key] ?? { title: f.name, color: '--ink', order: 9 };
    loaded.push({ name: f.name, key, role, T, P, fell: z.fell?.data, fps: z.fps ? z.fps.data[0] : 60, route: z.route_xz_bvh });
  }
  loaded.sort((a, b) => a.role.order - b.role.order);
  runs = loaded.map((r, i) => {
    const color = cssVar(r.role.color) || '#888888';
    const actor = rig.actor({ color });
    actor.setRagdoll(geoms);
    actor.setFootprints(SKATE.loco);
    stage.add(actor.object, -1);
    let route = null;
    if (r.route) { // BVH xz -> MuJoCo (x = BVH z, y = BVH x), a thin line on the floor
      const xz = r.route.data, n = xz.length / 2, pos = new Float32Array(3 * n);
      for (let k = 0; k < n; k++) { pos[3 * k] = xz[2 * k + 1]; pos[3 * k + 1] = xz[2 * k]; pos[3 * k + 2] = 0.01; }
      route = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(pos, 3)), new THREE.LineBasicMaterial({ color }));
      route.frustumCulled = false;
      stage.add(route, -1);
    }
    return { ...r, color, actor, route, fellShown: false, column: i };
  });
  fps = runs[0]?.fps ?? 60;
  duration = Math.max(0, ...runs.map((r) => (r.T - 1) / r.fps));
  stage.setColumns(runs.map((r) => ({ title: r.role.title, color: r.color, paper: CLEAN ? null : r.role.paper ?? null })));
  runs.forEach((r, i) => {
    // each column shows only its own character (layers: column i = layer i + 1)
    r.actor.object.traverse((o) => o.layers.set(i + 1));
    if (r.route) r.route.layers.set(i + 1);
    stage.follow(i, r.actor.root);
  });
  applyDisplay(disp.values);
  poseAt(0);
  stage.snap();
  player.load({ duration });
  player.setBuffered(duration);
  list.replaceChildren(...runs.map((r) => roleSwitch(r.role.paper ? paperLink(r.role.paper, r.role.title) : r.role.title, r.color, true, () => {})));
  for (const s of list.querySelectorAll('input')) s.disabled = true;
  info.textContent = runs.length ? `${runs.length} file${runs.length > 1 ? 's' : ''} · ${duration.toFixed(1)} s` : '';
}

function poseAt(t) {
  for (const r of runs) {
    const i = Math.min(r.T - 1, Math.max(0, Math.round(t * r.fps)));
    r.actor.pose(r.P, 7 * nb * i);
    const f = !!(r.fell && r.fell[i]);
    if (f !== r.fellShown) { r.fellShown = f; r.actor.setColor(f ? fallColor : r.color); }
    if (disp.values.footprints) r.actor.prints.play(r.P, i, 7 * nb, r.fps);
    r.actor.prints.at(i / r.fps);
  }
}

// ---------------------------------------------------------------------------------------------------- the left column
const list = el('div', { class: 'sw-list' });
const info = el('p', { class: 'note' });
const input = el('input', { type: 'file', accept: '.npz', multiple: true, id: 'files' });
input.addEventListener('change', async () => {
  const files = await Promise.all([...input.files].map(async (f) => ({ name: f.name, bytes: new Uint8Array(await f.arrayBuffer()) })));
  if (files.length) await load(files);
});
$('#left').append(
  el('div', { class: 'section flush' }, el('div', { class: 'label' }, 'Files', el('span', { class: 'aside', text: 'inference/run.py outputs' })),
    el('p', { class: 'note', text: 'Choose or drop one or more .npz files: one column each, played in sync.' }), input, info, list),
  el('div', { class: 'section' }, el('div', { class: 'label', text: 'Keys' }), el('p', { class: 'keys', text: 'Space play / pause · drag to orbit, wheel to zoom' })));
view.addEventListener('dragover', (e) => e.preventDefault());
view.addEventListener('drop', async (e) => {
  e.preventDefault();
  const files = await Promise.all([...e.dataTransfer.files].filter((f) => f.name.endsWith('.npz')).map(async (f) => ({ name: f.name, bytes: new Uint8Array(await f.arrayBuffer()) })));
  if (files.length) await load(files);
});
if (q.get('files')) {
  const urls = q.get('files').split(',');
  await load(await Promise.all(urls.map(async (u) => ({ name: u.split('/').pop(), bytes: new Uint8Array(await (await fetch(new URL(u, new URL('../', location.href)))).arrayBuffer()) }))));
}

// ---------------------------------------------------------------------------------------------------- capture (render.py)
window.__viewer = {
  ready: true,
  load: async (files) => { await load(files.map((f) => ({ name: f.name, bytes: Uint8Array.from(atob(f.b64), (c) => c.charCodeAt(0)) }))); return { duration, fps, columns: runs.length }; },
  /** frame-exact capture: stops the animation loop; then frame(t) poses everything at t and renders once */
  capture: (dt) => { stage.renderer.setAnimationLoop(null); player.pause(); stage.fixedDt = dt; for (const r of runs) r.actor.prints.clear(); poseAt(0); stage.snap(); },
  frame: (t) => { poseAt(t); stage.frame(); return true; },
  display: (d) => { for (const [k, v] of Object.entries(d)) disp.set(k, v); return { ...disp.values }; },
  orbit: (o) => Object.assign(stage.orbit, o),
};
