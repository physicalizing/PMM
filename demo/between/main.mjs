// The in-betweening page. Left column, two tabs: Examples (curated start -> target pairs: one
// click fills both slots and generates; the first one runs as soon as the model is ready, so the page opens on a result)
// and Pose library (pick a keyframe in an example clip, drag it onto Start or Target above the viewer, generate). The
// worker (worker.mjs) runs the generator and the tracker; the page draws, left to right (COLS):
//   CAMDM: the baseline (G trained alone, the paper's direct generation), its plan from the clip's
//          own history played kinematically (a switch, on at first; no column when it does not load)
//   Ours (G only): the plan G made from the clip's own history, played kinematically (a switch, off at first: it
//                  comes from the same batched G call, so off only hides it)
//   Ours (G + π, physics): pi executing the plan G made from the executed history, in MuJoCo (always)
// with the start keyframe (grey) and the target (accent) as ghosts. While inputs are edited the target ghost is the
// requested target (shared by the columns): it can be moved and turned by dragging its ring / its arrow's knob on the
// floor, or with the sliders of the placement panel; the default is the target clip's own displacement. Once a result
// exists each column's target ghost is the end pose that column reached (physics: the simulated pose at the target
// step; G only / CAMDM: the plan's last frame). The result ends at the target (no physics past it) and holds that pose
// for HOLD s. Display (shared displayOptions, as on the other pages): Mesh / Skeleton / Ragdoll for the characters and
// every ghost (the reached end poses too), Trajectory (each column's root path from the start keyframe to the target:
// the executed one for physics, the plan's for G only; the part already played darker), Follow, Footprints (the
// in-between skate rule: SOMA's toe joints below 4.4 cm, stamped from the 60 Hz frames as the playhead passes them).

import * as THREE from 'three';
import { $, chrome, cssVar, displayOptions, el, roleSwitch, slider, tabs, paperLink } from '../shared/page.mjs';
import { MOBILE } from '../shared/runtime.mjs';
import { prefetch } from '../shared/prefetch.mjs';
import { Stage } from '../shared/stage.mjs';
import { lerpFrame, loadRig } from '../shared/rig.mjs';
import { SKATE } from '../shared/prints.mjs';

// The other modules one at a time: Python's http.server listens with a backlog of 5
// and resets the connections beyond it, so a page that asks for ten modules at once loses some of them.
const { fetchBytes, fetchJSON } = await import('../shared/fetch.mjs');
const { Player } = await import('../shared/player.mjs');
const { wrap } = await import('./lib/rot.mjs');
const { ClipLibrary } = await import('./lib/clips.mjs');
const { Gen } = await import('./lib/gen.mjs');
const { Kin } = await import('./lib/kin.mjs');
const { defaultPlacement, SPEC } = await import('./lib/pipeline.mjs');

const EXPORT = new URL('data/', location.href).href;
const QS = new URLSearchParams(location.search);
const CATS = [
  { id: 'all', text: 'All' },
  { id: 'loco', text: 'Locomotion', of: ['Basic Locomotion Neutral', 'Basic Locomotion Styles', 'Advanced Locomotion', 'Unusual Locomotion'] },
  { id: 'dance', text: 'Dance', of: ['Dancing'] },
  { id: 'sport', text: 'Sports', of: ['Sports', 'Martial Arts'] },
  { id: 'gesture', text: 'Gesture', of: ['Gestures', 'Communication', 'Looking and Pointing'] },
  { id: 'other', text: 'Other' },
];
const KMIN = SPEC.I_PIV / SPEC.STRIDE; // the start keyframe needs 9 frames before it (10 history frames)
const DUR = (SPEC.T - 1) / 60; // history + the 90 frames: the result ends at the target
const HOLD = 0.5; // s: the landing pose held still before the loop restarts (not simulated)

chrome({ task: 'between' });
await prefetch(); // this tab's files, once
const view = $('#view');
const stage = new Stage(view);
const COL = { phys: cssVar('--role-phys'), kin: cssVar('--role-kin'), base: cssVar('--role-base'), ref: cssVar('--role-ref'), acc: cssVar('--accent'), fall: cssVar('--role-fall') };
// the baseline (G trained alone, titled CAMDM): its own G, sampled in the same worker; ?base=none: without it
const BASELINE = QS.get('base') === 'none' ? null : new URL('data/baseline.json', location.href).href;
// phones: only ours with physics at first, the baseline a switch; its G (126 MB) is loaded only when the switch goes on (worker: loadBase), the iPhone's memory being short
const LAZY_BASE = MOBILE && !!BASELINE;
// the columns, left to right (the baseline first, ours with physics last); switch: a switch in the left
// column (on: its default); needs: the column only when the worker loaded that model
const COLS = [
  { id: 'base', title: 'CAMDM', paper: 'CAMDM', color: COL.base, switch: true, on: !MOBILE, needs: 'base' },
  { id: 'kin', title: 'Ours (G only)', color: COL.kin, switch: true, on: false },
  { id: 'phys', title: 'Ours (G + π, physics)', color: COL.phys, on: true },
];
const empty = el('div', { class: 'empty', text: 'Pick a start and a target keyframe on the left' });
view.append(empty);

const st = {
  cat: 'all', clip: -1, frame: 0, playing: false, start: null, target: null, placement: null, placeAuto: true,
  ready: false, ep: null, loadFrac: 0, generating: false, gstep: 0, result: null, seed: 1 + Math.floor(Math.random() * 1e6), id: 0, err: null,
  ex: -1, nextSeed: null, pending: false,
};
window.__between = () => ({ ready: st.ready, ep: st.ep, generating: st.generating, done: !!st.result, stats: st.result?.stats ?? null,
  start: st.start, target: st.target, placement: st.placement, err: st.err, load: st.loadInfo ?? null, check: st.check ?? null, example: st.ex,
  t: st.player?.t ?? 0, display: st.disp?.values ?? null, columns: st.columns ?? null, base: st.loadInfo?.base ?? null });

const btnGen = $('#generate');

// ---------------------------------------------------------------- page assets: meta, clips, the SOMA rig
empty.textContent = 'Loading…';
const meta = await fetchJSON(new URL('meta.json', EXPORT).href);
const [clipBytes, clipTable, rig] = await Promise.all([fetchBytes(new URL(meta.files.clips, EXPORT).href), fetchJSON(new URL(meta.files.clip_table, EXPORT).href), loadRig(new URL(meta.files.rig, EXPORT).href)]);
const EXAMPLES = (await fetchJSON(new URL('examples.json', EXPORT).href)).examples;
empty.textContent = 'Pick a start and a target keyframe on the left';
const lib = new ClipLibrary(clipBytes, clipTable);
const gen = new Gen(meta);
const kin = new Kin(meta.mjcf);
const NB = rig.driveBodies.length;
// the worker loads the networks and MuJoCo (after the page's own files: see the import note above)
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
worker.onerror = (e) => { console.error('worker:', e.message || e); st.err = String(e.message || 'the worker failed to start'); updateGenerate?.(); };
worker.postMessage({ type: 'load', base: EXPORT, baseline: LAZY_BASE ? null : BASELINE, bodies: Array.from(rig.driveBodies), ep: QS.get('ep') || 'auto' });

// ---------------------------------------------------------------- the 3D scene: actors, ghosts, the target handle
// per column role (COLS): its character, its reached end pose (a ghost) and ring, its trajectory, its camera target
const C = Object.fromEntries(COLS.map((c) => [c.id, { ...c, on: c.on || !!QS.get('show')?.split(',').includes(c.id), ok: !c.needs || (c.id === 'base' && LAZY_BASE), follow: new THREE.Vector3(),
  actor: rig.actor({ color: c.color }), buf: new Float32Array(NB * 7) }]));
const phys = C.phys.actor, actors = Object.values(C).map((c) => c.actor);
for (const a of actors) { a.setFootprints(SKATE.between); a.object.visible = false; }
const shownCols = () => COLS.filter((c) => C[c.id].on && C[c.id].ok);
const ghostStart = rig.actor({ color: COL.ref, opacity: 0.32, soften: 0.2, castShadow: false }), ghostTarget = rig.actor({ color: COL.acc, opacity: 0.36, soften: 0.1, castShadow: false });
for (const g of [ghostStart, ghostTarget]) { g.object.visible = false; stage.add(g.object, -1); g.mesh.renderOrder = 2; }
// the reached end poses, one per column (its own layer), shown once a result exists
for (const c of Object.values(C)) {
  const g = (c.end = rig.actor({ color: COL.acc, opacity: 0.36, soften: 0.1, castShadow: false }));
  g.mesh.renderOrder = 2;
  g.object.visible = false;
}
const flat = (color, opacity = 1) => new THREE.MeshBasicMaterial({ color, transparent: true, opacity, depthWrite: false });
const handle = new THREE.Group();
const ring = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.335, 64), flat(COL.acc, 0.95));
const arrow = new THREE.Mesh(new THREE.PlaneGeometry(0.5, 0.012), flat(COL.acc, 0.95));
arrow.position.x = 0.335 + 0.25;
const knob = new THREE.Mesh(new THREE.CircleGeometry(0.06, 32), flat(COL.acc, 0.95));
knob.position.x = 0.335 + 0.5;
const disc = new THREE.Mesh(new THREE.CircleGeometry(0.3, 48), flat(COL.acc, 0.08));
handle.add(ring, arrow, knob, disc);
handle.position.z = 0.003;
for (const c of Object.values(C)) {
  const r = (c.endRing = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.335, 64), flat(COL.acc, 0.95)));
  r.visible = false;
  r.renderOrder = 3;
}
const startRing = new THREE.Mesh(new THREE.RingGeometry(0.3, 0.32, 64), flat(COL.ref, 0.8));
startRing.position.z = 0.002;
const link = new THREE.Line(new THREE.BufferGeometry().setFromPoints([new THREE.Vector3(), new THREE.Vector3()]), new THREE.LineDashedMaterial({ color: COL.ref, dashSize: 0.08, gapSize: 0.06, transparent: true, opacity: 0.7 }));
link.position.z = 0.002;
for (const o of [handle, startRing, link]) { o.visible = false; o.renderOrder = 3; stage.add(o, -1); }
const ghosts = [ghostStart, ghostTarget, ...Object.values(C).map((c) => c.end)];

// trajectories: each column's root path over the transition (start keyframe -> target), played part in the role colour
// darkened, the rest pale
const TRAJ_N = SPEC.I_TGT - SPEC.I_PIV + 1;
for (const c of Object.values(C)) {
  const geo = new THREE.BufferGeometry();
  geo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(TRAJ_N * 3), 3));
  geo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(TRAJ_N * 3), 3));
  const line = new THREE.Line(geo, new THREE.LineBasicMaterial({ vertexColors: true }));
  line.frustumCulled = false;
  line.visible = false;
  line.renderOrder = 3;
  const base = new THREE.Color(c.color);
  c.traj = { line, played: base.clone().multiplyScalar(0.7), rest: base.clone().lerp(new THREE.Color(cssVar('--scene-bg')), 0.45), upTo: -1 };
}
const trajs = Object.values(C).map((c) => c.traj);
function setTrajectory(id, P) {
  const tr = C[id].traj, pos = tr.line.geometry.attributes.position.array;
  for (let k = 0; k < TRAJ_N; k++) { const o = (SPEC.I_PIV + k) * NB * 7; pos[3 * k] = P[o]; pos[3 * k + 1] = P[o + 1]; pos[3 * k + 2] = 0.006; }
  tr.line.geometry.attributes.position.needsUpdate = true;
  tr.upTo = -2;
}
function playTrajectory(f) {
  for (const tr of trajs) {
    const k0 = Math.max(-1, Math.min(TRAJ_N - 1, f - SPEC.I_PIV));
    if (k0 === tr.upTo) continue;
    const col = tr.line.geometry.attributes.color.array;
    for (let k = 0; k < TRAJ_N; k++) (k <= k0 ? tr.played : tr.rest).toArray(col, 3 * k);
    tr.line.geometry.attributes.color.needsUpdate = true;
    tr.upTo = k0;
  }
}
const mid = new THREE.Vector3();
// framing: the cameras aim halfway between each character and the target, far enough back that the start-target span
// fits a column (both ghosts stay in view while the transition plays)
const tgtXY = new THREE.Vector3();
let hasTarget = false;
// relative to the shared default distance (stage.baseDistance): the page follows the shared character scale
const fitSpan = (span) => { stage.orbit.distance = stage.baseDistance * Math.min(2.15, Math.max(1, (span / 2 + 0.8) / (0.27 * 4.2))); };

/** the columns: the shown roles in COLS' order, each with its objects on its layer; the cameras aim at `mid` until a
 * result exists, then each at its own character (and the target) */
function setColumns() {
  const cols = shownCols();
  st.columns = cols.map((c) => c.id);
  for (const c of Object.values(C)) for (const o of [c.actor.object, c.end.object, c.endRing, c.traj.line]) stage.remove(o);
  stage.setColumns(cols.map((c) => ({ title: c.title, color: c.color, paper: c.paper })));
  cols.forEach((c, i) => { for (const o of [C[c.id].actor.object, C[c.id].end.object, C[c.id].endRing, C[c.id].traj.line]) stage.add(o, i); });
  aim();
}
/** the cameras' targets: `mid` while editing, each column's own (character and target) once a result exists */
function aim() { shownCols().forEach((c, i) => stage.follow(i, st.result ? C[c.id].follow : mid)); }
setColumns();
// the switches (left column, under the examples / library), in the columns' order; the baseline's once its G loaded
function buildSwitches() {
  $('#chars').replaceChildren($('#chars > .label'), ...COLS.filter((c) => c.switch && C[c.id].ok).map((c) => roleSwitch(c.paper ? paperLink(c.paper, c.title) : c.title, c.color, C[c.id].on, (on) => {
    C[c.id].on = on;
    if (!on) C[c.id].actor.prints.clear();
    if (on && c.id === 'base' && LAZY_BASE && !st.baseAsked) { st.baseAsked = true; worker.postMessage({ type: 'loadBase', baseExport: baseUrl() }); btnGen.title = 'loading the baseline G…'; }
    setColumns();
    if (st.result) poseAt(player.t);
    stage.snap();
  })));
}
buildSwitches();

// ---------------------------------------------------------------- thumbnails and the keyframe preview (own renderers)
class Snap {
  constructor(canvas, w, h) {
    this.r = new THREE.WebGLRenderer({ canvas, antialias: true, preserveDrawingBuffer: !canvas.isConnected, alpha: false });
    this.r.setPixelRatio(canvas.isConnected ? Math.min(devicePixelRatio, 2) : 1);
    this.r.outputColorSpace = THREE.SRGBColorSpace;
    this.r.toneMapping = THREE.ACESFilmicToneMapping;
    this.r.setSize(w, h, false);
    this.scene = new THREE.Scene();
    this.scene.background = new THREE.Color(cssVar('--tile'));
    this.scene.add(new THREE.HemisphereLight(0xffffff, 0x8d8a80, 1.7));
    const sun = new THREE.DirectionalLight(0xffffff, 2.0);
    sun.position.set(-1.5, -2.5, 5);
    this.scene.add(sun);
    this.floor = new THREE.Mesh(new THREE.CircleGeometry(1.4, 48), new THREE.MeshStandardMaterial({ color: cssVar('--scene-floor'), roughness: 1 }));
    this.scene.add(this.floor);
    this.actor = rig.actor({ color: '#9a958a', soften: 0.2 });
    this.actor.mesh.castShadow = false;
    this.scene.add(this.actor.object);
    this.cam = new THREE.PerspectiveCamera(30, w / h, 0.05, 50);
    this.frame = new Float32Array(7 * NB);
  }

  resize(w, h) { this.r.setSize(w, h, false); this.cam.aspect = w / h; this.cam.updateProjectionMatrix(); }

  /** draws a qpos (73) seen from the front-left of its facing (color: the actor's, default clay) */
  draw(qpos, dist = 3.3, color = '#9a958a') {
    if (color !== this.color) { this.actor.setColor(color, 0.2); this.color = color; }
    kin.poses(qpos, this.frame);
    this.actor.pose(this.frame, 0);
    const x = qpos[0], y = qpos[1], a = gen.yawOf(qpos) + 0.75;
    this.floor.position.set(x, y, 0);
    this.cam.position.set(x + dist * Math.cos(a), y + dist * Math.sin(a), 1.15);
    this.cam.lookAt(x, y, 0.82);
    this.r.render(this.scene, this.cam);
  }

  url(qpos) { this.draw(qpos); return this.r.domElement.toDataURL('image/png'); }
}
const thumbs = new Snap(document.createElement('canvas'), 160, 160);
const pcan = $('#preview'), kf = $('#keyframe');
const preview = new Snap(pcan, Math.max(1, pcan.clientWidth), Math.max(1, pcan.clientHeight));
new ResizeObserver(() => { preview.resize(Math.max(1, pcan.clientWidth), Math.max(1, pcan.clientHeight)); drawPreview(); }).observe(pcan);

// ---------------------------------------------------------------- left column: Examples | Pose library
const modeTabs = tabs([{ id: 'examples', text: 'Examples' }, { id: 'library', text: 'Pose library' }], 'examples', (id) => setMode(id));
$('#mode').append(modeTabs);
function setMode(id) {
  $('#ex-pane').hidden = id !== 'examples';
  $('#lib-pane').hidden = id !== 'library';
  modeTabs.select(id);
  if (id === 'library') drawPreview();
}

// the curated pairs: a card shows start -> target (the two poses side by side, grey and accent, as in the viewer)
const pairSnap = new Snap(document.createElement('canvas'), 150, 200);
function pairImage(ex) {
  const c = document.createElement('canvas'), g = c.getContext('2d');
  c.width = 300; c.height = 200;
  pairSnap.draw(lib.qpos(ex.a, 2 * ex.sa), 4.1, COL.ref);
  g.drawImage(pairSnap.r.domElement, 0, 0);
  pairSnap.draw(lib.qpos(ex.b, 2 * ex.sb), 4.1, COL.acc);
  g.drawImage(pairSnap.r.domElement, 150, 0);
  g.fillStyle = cssVar('--muted');
  g.font = '500 22px "JetBrains Mono", monospace';
  g.textAlign = 'center';
  g.textBaseline = 'middle';
  g.fillText('→', 150, 100);
  return c.toDataURL('image/png');
}
const exCards = EXAMPLES.map((ex, i) => {
  const img = el('img', { alt: '' });
  const same = ex.a === ex.b;
  const card = el('button', { class: 'card ex', 'aria-pressed': 'false', title: `${lib.table[ex.a].name} @ ${(ex.sa / 30).toFixed(2)} s -> ${lib.table[ex.b].name} @ ${(ex.sb / 30).toFixed(2)} s`, onclick: () => applyExample(i) },
    img, el('span', { class: 'dur', text: same ? 'one clip' : 'two clips' }), el('span', { class: 'cap', text: ex.name }));
  $('#excards').append(card);
  return { card, img };
});

// ---------------------------------------------------------------- pose library: categories, cards, keyframe picker
const catOf = (c) => {
  const cat = lib.table[c].category, hit = CATS.find((k) => k.of?.includes(cat));
  return hit ? hit.id : 'other';
};
const label = (c) => lib.table[c].desc || lib.table[c].name;
$('#cats').append(tabs(CATS.map((c) => ({ id: c.id, text: c.text })), 'all', (id) => { st.cat = id; filterCards(); }));
const cards = [];
for (let c = 0; c < lib.num; c++) {
  const img = el('img', { alt: '', loading: 'lazy' });
  const card = el('button', { class: 'card', draggable: 'true', 'aria-pressed': 'false', title: `${lib.table[c].name}\n${lib.table[c].desc}`, onclick: () => selectClip(c) },
    img, el('span', { class: 'dur', text: `${lib.duration(c).toFixed(1)} s` }), el('span', { class: 'cap', text: label(c) }));
  card.addEventListener('dragstart', (e) => { card.classList.add('dragging'); setDrag(e, c, c === st.clip ? st.frame : defaultFrame(c)); });
  card.addEventListener('dragend', () => card.classList.remove('dragging'));
  cards.push({ card, img, c });
  $('#cards').append(card);
}
function filterCards() { for (const { card, c } of cards) card.hidden = st.cat !== 'all' && catOf(c) !== st.cat; }
const defaultFrame = (c) => Math.min(lib.samples(c) - 1, Math.max(KMIN, Math.round(lib.samples(c) / 3)));
// thumbnails, a few per frame so the page stays responsive
(async () => {
  for (const [i, x] of exCards.entries()) {
    x.img.src = pairImage(EXAMPLES[i]);
    await new Promise((r) => requestAnimationFrame(r));
  }
  for (const x of cards) {
    x.img.src = thumbs.url(lib.qpos(x.c, 2 * defaultFrame(x.c)));
    await new Promise((r) => requestAnimationFrame(r));
  }
})();

const fmtFrame = (v) => (st.clip < 0 ? '—' : `${(v / 30).toFixed(2)} s · ${v}`);
const frameRow = slider('Frame', { min: 0, max: 1, step: 1, value: 0, fmt: fmtFrame }, (v) => { st.frame = v; drawPreview(); });
$('#frame-row').append(frameRow);
const ICON_PLAY = '<svg viewBox="0 0 12 12"><path d="M2 1l9 5-9 5z"/></svg>', ICON_PAUSE = '<svg viewBox="0 0 12 12"><path d="M2 1h3v10H2zM7 1h3v10H7z"/></svg>';
const kplay = $('#kplay');
kplay.innerHTML = ICON_PLAY;
kplay.onclick = (e) => { e.stopPropagation(); st.playing = !st.playing; kplay.innerHTML = st.playing ? ICON_PAUSE : ICON_PLAY; };
kf.setAttribute('aria-disabled', 'true');
kf.addEventListener('dragstart', (e) => { if (st.clip < 0) return e.preventDefault(); kf.classList.add('dragging'); setDrag(e, st.clip, st.frame); });
kf.addEventListener('dragend', () => kf.classList.remove('dragging'));
$('#to-start').onclick = () => setSlot('start', { clip: st.clip, frame: st.frame });
$('#to-target').onclick = () => setSlot('target', { clip: st.clip, frame: st.frame });

function selectClip(c, frame = defaultFrame(c)) {
  st.clip = c;
  st.frame = frame;
  for (const x of cards) x.card.setAttribute('aria-pressed', String(x.c === c));
  frameRow.input.max = lib.samples(c) - 1;
  frameRow.set(frame);
  $('#pick-name').textContent = lib.table[c].name;
  kf.setAttribute('aria-disabled', 'false');
  $('#to-start').disabled = $('#to-target').disabled = false;
  drawPreview();
}
function drawPreview() { if (st.clip >= 0) preview.draw(lib.qpos(st.clip, 2 * st.frame), 3.6); }
let lastPlay = 0;
(function tickPreview(now) {
  if (st.playing && st.clip >= 0 && now - lastPlay > 1000 / 30) {
    lastPlay = now;
    st.frame = (st.frame + 1) % lib.samples(st.clip);
    frameRow.set(st.frame);
    drawPreview();
  }
  requestAnimationFrame(tickPreview);
})(0);

// ---------------------------------------------------------------- drag and drop onto the slots
const MIME = 'application/x-between-keyframe';
let dragged = null; // some browsers hide dataTransfer's data until drop
function setDrag(e, clip, frame) {
  dragged = { clip, frame };
  e.dataTransfer.setData(MIME, JSON.stringify(dragged));
  e.dataTransfer.setData('text/plain', `${lib.table[clip].name} @ ${(frame / 30).toFixed(2)} s`);
  e.dataTransfer.effectAllowed = 'copy';
}
for (const slot of [$('#slot-start'), $('#slot-target')]) {
  slot.addEventListener('dragover', (e) => { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; slot.classList.add('over'); });
  slot.addEventListener('dragleave', () => slot.classList.remove('over'));
  slot.addEventListener('drop', (e) => {
    e.preventDefault();
    slot.classList.remove('over');
    let k = dragged;
    try { k = JSON.parse(e.dataTransfer.getData(MIME)) || k; } catch { /* the remembered one */ }
    if (k) setSlot(slot.dataset.slot, k);
  });
}

function setSlot(which, k) {
  if (k.clip < 0) return;
  fillSlot(which, k);
  st.placeAuto = true;
  st.ex = -1;
  for (const x of exCards) x.card.setAttribute('aria-pressed', 'false');
  inputsChanged();
}
function fillSlot(which, k) {
  let frame = k.frame, note = '';
  if (which === 'start' && frame < KMIN) { frame = KMIN; note = ' · moved: needs 0.3 s of history'; }
  st[which] = { clip: k.clip, frame };
  const slot = $(`#slot-${which}`), q = lib.qpos(k.clip, 2 * frame);
  slot.classList.add('filled');
  slot.replaceChildren(el('img', { alt: '', src: thumbs.url(q) }),
    el('div', { class: 'txt' }, el('b', { text: which === 'start' ? 'Start' : 'Target' }), el('span', { text: label(k.clip), title: lib.table[k.clip].name }),
      el('em', { text: `${(frame / 30).toFixed(2)} s of ${lib.duration(k.clip).toFixed(1)} s${note}` })),
    el('button', { class: 'x', 'aria-label': `Clear ${which}`, text: '×', onclick: () => clearSlot(which) }));
}
function clearSlot(which) {
  st[which] = null;
  const slot = $(`#slot-${which}`);
  slot.classList.remove('filled');
  slot.replaceChildren(el('span', { class: 'ph' }, el('b', { text: which === 'start' ? 'Start' : 'Target' }),
    which === 'start' ? 'drop a keyframe: the 10 frames up to it are the history' : 'drop a keyframe: the pose to land in'));
  inputsChanged();
}

/** a curated pair: both slots, its placement, its screened seed; generates (once the model is ready) */
function applyExample(i, run = true) {
  const ex = EXAMPLES[i];
  st.ex = i;
  exCards.forEach((x, k) => x.card.setAttribute('aria-pressed', String(k === i)));
  fillSlot('start', { clip: ex.a, frame: ex.sa });
  fillSlot('target', { clip: ex.b, frame: ex.sb });
  selectClip(ex.b, ex.sb);
  st.placement = ex.placement.slice();
  st.placeAuto = false;
  sFwd.set(st.placement[0]); sLeft.set(st.placement[1]); sTurn.set(Math.round((st.placement[2] * 180) / Math.PI));
  clearResult();
  refreshScene();
  stage.snap();
  if (run) generate(ex.seed);
}

// ---------------------------------------------------------------- placement panel (viewer, top left)
const stats = meta.target_stats;
const place = el('div', { class: 'ov tl place', hidden: true });
const sFwd = slider('Forward', { min: -4, max: 7, step: 0.01, value: 0, fmt: (v) => `${v.toFixed(2)} m` }, (v) => setPlacement([v, st.placement[1], st.placement[2]]));
const sLeft = slider('Left', { min: -4, max: 4, step: 0.01, value: 0, fmt: (v) => `${v.toFixed(2)} m` }, (v) => setPlacement([st.placement[0], v, st.placement[2]]));
const sTurn = slider('Turn', { min: -180, max: 180, step: 1, value: 0, fmt: (v) => `${v.toFixed(0)}°` }, (v) => setPlacement([st.placement[0], st.placement[1], (v * Math.PI) / 180]));
const ood = el('div', { class: 'ood' });
place.append(el('div', { class: 'label', text: 'Target placement' }), sFwd, sLeft, sTurn, ood,
  el('div', { class: 'row' }, el('span', { class: 'note', html: 'from the start keyframe<br>drag ring: move · knob: turn' }), el('button', { class: 'btn sm', text: 'Reset', onclick: () => { st.placeAuto = true; inputsChanged(); } })));
const result = el('div', { class: 'ov tr result', hidden: true });
view.append(place, result);
const disp = displayOptions('between', { items: ['mesh', 'skeleton', 'ragdoll', 'trajectory', 'follow'], onChange: (v) => applyDisplay(v) });
view.append(disp);
st.disp = disp;
function applyDisplay(v) {
  for (const a of actors) a.setDisplay(v);
  // ghosts: their ragdoll only in place of the mesh (with the mesh on, a second translucent figure 0.95 m beside each
  // ghost would stand among the characters)
  for (const g of ghosts) g.setDisplay({ ...v, ragdoll: v.ragdoll && !v.mesh });
  stage.mode = v.follow ? 'follow' : 'fixed';
  for (const tr of trajs) tr.line.visible = !!v.trajectory && !!st.result;
}
applyDisplay(disp.values);

function setPlacement(p, fromDrag = false) {
  st.placement = p;
  st.placeAuto = false;
  if (fromDrag) { sFwd.set(p[0]); sLeft.set(p[1]); sTurn.set(Math.round((p[2] * 180) / Math.PI)); }
  clearResult();
  refreshScene();
}

/** the placed target (73) or the target's own pose when there is no start yet */
function targetQpos() {
  if (!st.target) return null;
  const q = lib.qpos(st.target.clip, 2 * st.target.frame);
  if (!st.start) return q;
  return gen.place(lib.qpos(st.start.clip, 2 * st.start.frame), q, st.placement);
}

function inputsChanged() {
  if (st.start && st.target && (st.placeAuto || !st.placement)) {
    st.placement = defaultPlacement(lib, gen, st.start.clip, st.start.frame, st.target.clip, st.target.frame);
    st.placeAuto = true;
  }
  if (st.placement) { sFwd.set(st.placement[0]); sLeft.set(st.placement[1]); sTurn.set(Math.round((st.placement[2] * 180) / Math.PI)); }
  clearResult();
  refreshScene();
  stage.snap();
}

function refreshScene() {
  const both = st.start && st.target;
  place.hidden = !both;
  empty.hidden = !!(st.start || st.target);
  ghostStart.object.visible = startRing.visible = !!st.start;
  link.visible = !!both;
  ghostVisibility();
  const fr = new Float32Array(7 * NB);
  let p0 = null, p1 = null;
  if (st.start) {
    const q = lib.qpos(st.start.clip, 2 * st.start.frame);
    ghostStart.pose(kin.poses(q, fr), 0);
    startRing.position.set(q[0], q[1], 0.002);
    p0 = q;
  }
  const qt = targetQpos();
  if (qt) {
    ghostTarget.pose(kin.poses(qt, fr), 0);
    handle.position.set(qt[0], qt[1], 0.003);
    handle.rotation.z = gen.yawOf(qt);
    p1 = qt;
  }
  if (p0 && p1) {
    link.geometry.setFromPoints([new THREE.Vector3(p0[0], p0[1], 0), new THREE.Vector3(p1[0], p1[1], 0)]);
    link.computeLineDistances();
    mid.set((p0[0] + p1[0]) / 2, (p0[1] + p1[1]) / 2, 0);
    tgtXY.set(p1[0], p1[1], 0);
    hasTarget = true;
    fitSpan(Math.hypot(p1[0] - p0[0], p1[1] - p0[1]));
    // out of distribution: how far the target is from the pivot vs the training windows' targets (train split)
    const [f, l] = st.placement, d = Math.hypot(f, l), dz = p1[2] - p0[2];
    const far = d > stats.dist['99'] || f > stats.forward['99'] || f < stats.forward['1'] || Math.abs(l) > stats.left['99'];
    const rare = d > stats.dist['95'];
    const zBad = dz > stats.dz['99'] || dz < stats.dz['1'];
    ood.className = `ood ${far || zBad ? 'err' : rare ? 'warn' : ''}`;
    ood.textContent = far ? `${d.toFixed(2)} m away: beyond 99 % of training targets (out of distribution)`
      : zBad ? `height change ${dz.toFixed(2)} m: beyond 99 % of training targets`
        : rare ? `${d.toFixed(2)} m away: rarer than 95 % of training targets` : `${d.toFixed(2)} m away in 3.0 s · in distribution`;
  } else {
    hasTarget = false;
    if (p0 || p1) mid.set((p0 || p1)[0], (p0 || p1)[1], 0);
  }
  updateGenerate();
}

// ---------------------------------------------------------------- dragging the target on the floor
const ray = new THREE.Raycaster(), ndc = new THREE.Vector2(), floorPlane = new THREE.Plane(new THREE.Vector3(0, 0, 1), 0), hitP = new THREE.Vector3();
function floorPoint(e) {
  const r = stage.canvas.getBoundingClientRect(), px = e.clientX - r.left, py = e.clientY - r.top;
  const col = stage.columns.find((c) => px >= c.x && px < c.x + c.w) ?? stage.columns[0];
  ndc.set(((px - col.x) / col.w) * 2 - 1, -(py / r.height) * 2 + 1);
  ray.setFromCamera(ndc, col.camera);
  return ray.ray.intersectPlane(floorPlane, hitP) ? { x: hitP.x, y: hitP.y } : null;
}
function grabOf(p) {
  if (!handle.visible || !p) return null;
  const hx = handle.position.x, hy = handle.position.y, a = handle.rotation.z;
  const kx = hx + Math.cos(a) * knob.position.x, ky = hy + Math.sin(a) * knob.position.x;
  if (Math.hypot(p.x - kx, p.y - ky) < 0.16) return { mode: 'turn' };
  if (Math.hypot(p.x - hx, p.y - hy) < 0.36) return { mode: 'move', dx: hx - p.x, dy: hy - p.y };
  return null;
}
let grab = null;
const cv = stage.canvas;
cv.addEventListener('pointerdown', (e) => {
  const g = grabOf(floorPoint(e));
  if (!g || st.generating) return;
  e.stopImmediatePropagation(); // not an orbit
  cv.setPointerCapture(e.pointerId);
  grab = { ...g, id: e.pointerId };
  cv.style.cursor = 'grabbing';
}, { capture: true });
cv.addEventListener('pointermove', (e) => {
  const p = floorPoint(e);
  if (!grab) { cv.style.cursor = grabOf(p) ? 'grab' : ''; return; }
  if (!p || e.pointerId !== grab.id) return;
  const pv = lib.qpos(st.start.clip, 2 * st.start.frame), hp = gen.yawOf(pv);
  let [f, l, y] = st.placement;
  if (grab.mode === 'move') {
    const x = p.x + grab.dx - pv[0], yy = p.y + grab.dy - pv[1];
    f = Math.cos(hp) * x + Math.sin(hp) * yy;
    l = -Math.sin(hp) * x + Math.cos(hp) * yy;
  } else y = wrap(Math.atan2(p.y - handle.position.y, p.x - handle.position.x) - hp);
  setPlacement([f, l, y], true);
}, { capture: true });
// for tests (Playwright): the screen position of the target ring and of its knob in column c (default: the last, physics)
window.__betweenHandle = (c = stage.columns.length - 1) => {
  const col = stage.columns[c], r = stage.canvas.getBoundingClientRect(), a = handle.rotation.z;
  const at = (x, y) => { const v = new THREE.Vector3(x, y, 0).project(col.camera); return { x: r.left + col.x + ((v.x + 1) / 2) * col.w, y: r.top + ((1 - v.y) / 2) * r.height }; };
  return { ring: at(handle.position.x, handle.position.y), knob: at(handle.position.x + Math.cos(a) * knob.position.x, handle.position.y + Math.sin(a) * knob.position.x) };
};
const release = (e) => { if (grab && e.pointerId === grab.id) { grab = null; cv.style.cursor = ''; } };
cv.addEventListener('pointerup', release, { capture: true });
cv.addEventListener('pointercancel', release, { capture: true });

// ---------------------------------------------------------------- generate, the result, playback
const player = new Player(view, { onTime: (t) => poseAt(t) });
player.hide();
st.player = player;

function updateGenerate() {
  const ok = st.ready && st.start && st.target && !st.generating;
  btnGen.disabled = !ok;
  btnGen.textContent = st.err ? 'Error (see the viewer)'
    : !st.ready ? `Loading model ${Math.round(100 * st.loadFrac)}%`
      : st.generating ? (st.phase === 'generate' ? `Generating ${st.gstep} / 25` : st.phase === 'physics' ? 'Physics…' : st.phase === 'baseline' ? `CAMDM ${st.gstep} / 25` : 'Warm-up…')
        : st.result ? 'Generate again' : 'Generate';
}

/** the requested target (shared, draggable) while editing; each column's reached end pose once a result exists */
function ghostVisibility() {
  const res = !!st.result, req = !!st.target && !res;
  ghostTarget.object.visible = req;
  handle.visible = req && !!st.start;
  for (const c of Object.values(C)) c.end.object.visible = c.endRing.visible = res;
}

function clearResult() {
  if (st.generating) return;
  st.result = null;
  ghostVisibility();
  for (const tr of trajs) tr.line.visible = false;
  for (const a of actors) { a.object.visible = false; a.prints.clear(); }
  result.hidden = true;
  player.hide();
  aim(); // the cameras back on `mid`
}

btnGen.onclick = () => { if (!btnGen.disabled) generate(); };

/** runs the current slots (seed: an example's screened seed, else a new one); waits for the model or a running request */
function generate(seed = null) {
  st.nextSeed = seed;
  if (!st.ready || st.generating) { st.pending = true; updateGenerate(); return; }
  if (!st.start || !st.target) return;
  st.pending = false;
  clearResult();
  st.generating = true;
  st.phase = 'warm-up';
  st.gstep = 0;
  st.seed = st.nextSeed ?? (st.seed * 1103515245 + 12345) % 2147483647;
  const req = { a: st.start.clip, sa: st.start.frame, b: st.target.clip, sb: st.target.frame, placement: st.placement };
  worker.postMessage({ type: 'generate', id: ++st.id, req, seed: st.seed });
  updateGenerate();
}

// playback at the display's rate: poses interpolated between the 60 Hz steps (shared lerpFrame), the cameras follow the
// interpolated roots (whole steps on a 120 Hz display read as ghosting)
function poseAt(t) {
  const r = st.result;
  if (!r) return;
  const x = Math.max(0, Math.min(r.T - 1, t * 60)), i0 = Math.floor(x), i1 = Math.min(r.T - 1, i0 + 1), al = x - i0, f = i0;
  for (const c of Object.values(C)) {
    const P = r[c.id];
    if (!P) continue;
    c.actor.pose(lerpFrame(c.buf, P, i0 * NB * 7, P, i1 * NB * 7, NB, al), 0);
    // footprints: the 60 Hz frames the playhead passed (none past the target: the hold repeats the last frame)
    if (c.on) c.actor.prints.play(P, i0, NB * 7, 60);
    c.actor.prints.at(t);
    c.follow.copy(c.actor.root);
    if (hasTarget) c.follow.add(tgtXY).multiplyScalar(0.5);
  }
  playTrajectory(f);
  const fallen = r.stats.firstFall >= 0 && f >= r.stats.firstFall;
  if (fallen !== r.fallen) { phys.setColor(fallen ? COL.fall : COL.phys); r.fallen = fallen; }
}

worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') {
    if (m.key === 'models') { st.loadFrac = m.frac; updateGenerate(); }
    btnGen.title = `${m.key}: ${m.text}`;
  } else if (m.type === 'baseReady') {
    // a phone's baseline, loaded on its switch: the current pair again with the same noise, now with its column
    if (!m.base) { st.baseAsked = false; C.base.on = false; buildSwitches(); setColumns(); btnGen.title = `the baseline did not load: ${m.error ?? ''}`; return; }
    if (st.result || st.generating) generate(st.seed); else updateGenerate();
  } else if (m.type === 'ready') {
    st.ready = true;
    st.ep = m.ep;
    st.loadInfo = m;
    btnGen.title = `G on ${m.ep === 'webgpu' ? 'WebGPU' : 'WASM'} · π on WASM (${m.threads} threads)`;
    if (m.base) { C.base.ok = true; buildSwitches(); setColumns(); stage.snap(); } // the baseline's G loaded: its column
    updateGenerate();
    if (m.geoms) {
      for (const a of [...actors, ...ghosts]) a.setRagdoll(m.geoms);
      for (const g of ghosts) Object.assign(g.ragdoll.material, { transparent: true, opacity: 0.35, depthWrite: false }); // ghosts stay ghosts
      applyDisplay(disp.values);
    }
    if (st.pending && !QS.has('check')) generate(st.nextSeed);
    if (QS.has('check')) worker.postMessage({ type: 'check', base: new URL('./', location.href).href });
  } else if (m.type === 'check') {
    st.check = m;
    console.log('parity', JSON.stringify(m));
  } else if (m.type === 'error') {
    st.err = m.message;
    st.generating = false;
    console.error(m.message);
    result.hidden = false;
    result.replaceChildren(el('div', { class: 'label', text: 'Error' }), el('div', { class: 'note err', text: m.message.split('\n')[0] }));
    updateGenerate();
  } else if (m.id !== st.id) {
    // a stale request
  } else if (m.type === 'phase') { st.phase = m.name; updateGenerate(); }
  else if (m.type === 'gstep') { st.gstep = m.i + 1; updateGenerate(); }
  else if (m.type === 'frames') st.pending = m;
  else if (m.type === 'done') {
    st.generating = false;
    st.result = { ...st.pending, stats: m.stats, fallen: false };
    st.pending = null;
    phys.setColor(COL.phys);
    // each column's target ghost: the pose it reached at the target step
    const last = (SPEC.T - 1) * NB * 7;
    for (const c of Object.values(C)) {
      const P = st.result[c.id];
      c.actor.object.visible = !!P;
      if (!P) continue;
      c.end.pose(P, last);
      c.endRing.position.set(P[last], P[last + 1], 0.003);
      setTrajectory(c.id, P);
    }
    ghostVisibility();
    applyDisplay(disp.values);
    aim(); // the cameras on the characters
    poseAt(0);
    stage.snap();
    showResult(m.stats);
    player.load({ duration: DUR + HOLD, spans: [{ from: 0, to: SPEC.I_PIV / 60, color: COL.ref, title: 'history: pi tracks the start clip' }, { from: SPEC.I_PIV / 60, to: SPEC.I_TGT / 60, color: COL.acc, title: 'the 90 generated frames' }],
      marks: [{ t: SPEC.I_PIV / 60, color: COL.ref, title: 'start keyframe' }, { t: SPEC.I_TGT / 60, color: COL.acc, title: 'target' }] });
    player.setBuffered(DUR + HOLD);
    player.play();
    updateGenerate();
    if (st.pending) generate(st.nextSeed); // the user asked for another one meanwhile
  }
};

function showResult(s) {
  const dl = el('dl');
  const row = (k, v, cls) => dl.append(el('dt', { text: k }), el('dd', { text: v, class: cls }));
  row('G', `25 steps · ${s.gEp === 'webgpu' ? 'WebGPU' : 'WASM'}`);
  row('generation', `${(s.gTotalMs / 1000).toFixed(2)} s (${s.gStepMs.toFixed(0)} ms / step)`);
  row('physics', `${(s.physMs / 1000).toFixed(2)} s`);
  if (s.baseMs != null) row('CAMDM', `${(s.baseMs / 1000).toFixed(2)} s (${s.baseStepMs.toFixed(0)} ms / step)`);
  row('at the target', `body ${(100 * s.landBody).toFixed(1)} · root ${(100 * s.landRootXY).toFixed(1)} cm`);
  row('fall', s.firstFall < 0 ? 'none' : `at ${(s.firstFall / 60 - SPEC.I_PIV / 60).toFixed(2)} s`, s.firstFall < 0 ? null : 'fall');
  result.replaceChildren(el('div', { class: 'label' }, 'Result', el('span', { class: 'aside', text: `seed ${s.seed}` })), dl,
    el('p', { class: 'note', text: 'Errors: the physics character vs its plan at the target step. Target ghosts: the pose each column reached.' }));
  result.hidden = false;
}

filterCards();
// the page opens on the first example: its slots now, its result as soon as the model is ready
applyExample(0, !QS.has('check') && !QS.has('noauto'));
