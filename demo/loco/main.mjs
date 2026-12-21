// The locomotion page: keyboard / gamepad -> the simulation worker (worker.mjs: the 60 Hz loop), its frames ->
// the Geno rig, one column per shown character (shared/stage.mjs), left to right CAMDM (the baseline), Ours (G only),
// Ours (G + π + WM), Ours (G + π, physics); CAMDM and physics on at first. Everything adjustable is in the left column
// (the characters, the Locomotion sliders; the timing and the keys to read; one model pair, no chooser); the viewer keeps
// the input HUD (top left: keycaps, gait, facing, speed) and the shared display row (bottom left: mesh, ragdoll,
// skeleton, trajectory, reference, follow; footprints). Keys:
// WASD move (away from the camera), Shift run, Space sprint, F lock facing, Q / E turn the facing, 1-4 show / hide (in
// the on-screen order), R reset, P pause, + / - pace, C ragdoll, T trajectory, U overlays, H HUD.
//
// Drawing: the worker posts one frame per 60 Hz display step; the page keeps the last few and draws at a render time a
// frame and a half behind the newest, advanced by the display's own clock (often 120 Hz) and interpolated between the
// two frames around it (shared/rig.mjs lerpFrame), so the follow cameras and the characters move together. Footprints
// (shared/prints.mjs, the loco skate rule) are stamped from the frames themselves as the render time passes them.
//
// URL (developer options, not in the panel): ?ckpt=<export> (data/<export>/; default pmm, the paper's models),
// ?ep=wasm|webgpu (G's backend; default: the GPU when there is one), ?gw=<G workers of ours, 1-3>, ?lead=<steps>,
// ?show=base,kin,wm,phys; ?smooth=0 (the latest frame as is, the worker posting from its loop: the old drawing, for
// comparison), ?rec=1 (window.__rec: the drawn root and the camera per display frame), ?fps= (draw at most that often:
// a 120 Hz display in a headless Chrome whose rAF is uncapped, test/smooth.py --fast).

import * as THREE from 'three';
import { chrome, $, el, loadingPanel, cssVar, slider, roleSwitch, displayOptions, paperLink } from '../shared/page.mjs';
import { prefetch } from '../shared/prefetch.mjs';
import { Stage } from '../shared/stage.mjs';
import { loadRig, lerpFrame } from '../shared/rig.mjs';
import { SKATE } from '../shared/prints.mjs';
import { SPEEDS, SPEED_RANGE, PACE_RANGE, TURN_RANGE, MOVE_RANGE, LEASH_RANGE, HOP_RANGE, MOVE_SENSITIVITY, TURN_RATE, SAMPLES, FUTURE,
  stickToWorld } from './control.mjs';
import { VIEW, TITLE } from './session.mjs';

// the paper's models (ours + the baseline G trained without physics, titled CAMDM)
const DEFAULT_EXPORT = 'pmm';
const DELAY = 2 / 60; // s: the render time trails the newest frame by this much (the jitter of the worker's posts)
const RING = 12; // frames kept
// the plan drawing (planObject): orange arrows, pale past G's horizon
const ORANGE = new THREE.Color('#ffa100'), ORANGE_PALE = new THREE.Color('#ffc88c'), MARKS = Math.ceil(SAMPLES / 5);
const ARROW = new THREE.ConeGeometry(0.02, 0.25, 10).translate(0, 0.125, 0).rotateZ(-Math.PI / 2); // along +x, base at the sample
const DOT = new THREE.SphereGeometry(0.025, 10, 8);
const SHORT = { base: 'base', kin: 'kinematic', wm: 'wm', phys: 'physics' };
const ROLE = { base: '--role-base', kinematic: '--role-kin', wm: '--role-wm', physics: '--role-phys' };

// ---------------------------------------------------------------------------------------------------------- columns
/**
 * shared Stage + a column layout with the panels shown: with three or more columns,
 * the free space between the left and the right panels is split evenly, the outermost columns run on to the view's
 * edges (under the panels), and each camera is shifted (a view offset) so its character and title sit in the middle of
 * its share; every column keeps the share's field of view, so all characters have one scale.
 */
class LocoStage extends Stage {
  layout() {
    super.layout();
    const n = this.columns.length, W = this.view.clientWidth, ins = this.insets?.();
    for (const c of this.columns) { c.s0 = c.x; c.s1 = c.x + c.w; }
    if (!ins || n < 3) return;
    const a = ins.left, share = (W - ins.right - a) / n;
    this.columns.forEach((c, i) => {
      c.s0 = a + i * share;
      c.s1 = c.s0 + share;
      c.x = i === 0 ? 0 : Math.round(c.s0);
      c.w = (i === n - 1 ? W : Math.round(c.s1)) - c.x;
      if (c.titleEl) c.titleEl.style.left = `${(c.s0 + c.s1) / 2}px`;
      if (c.ruleEl) c.ruleEl.style.left = `${c.x}px`;
    });
  }

  frame() {
    if (this.minMs && performance.now() - this.lastT < this.minMs) return; // ?fps=: a display of that rate (uncapped rAF, tests)
    super.frame();
  }

  /** the share's field of view (every character at one scale) and a view offset that centres the share */
  setupCamera(c, H) {
    const cam = c.camera, sw = c.s1 - c.s0, dx = (c.s0 + c.s1) / 2 - (c.x + c.w / 2);
    cam.aspect = c.w / H;
    cam.fov = this.columnFov(sw, H);
    if (Math.abs(dx) > 0.5) cam.setViewOffset(c.w, H, -dx, 0, c.w, H); else cam.clearViewOffset();
    cam.updateProjectionMatrix();
  }
}

// ---------------------------------------------------------------------------------------------------------- page
chrome({ task: 'loco' });
await prefetch(); // this tab's files, once
const q = new URLSearchParams(location.search);
const exportName = q.get('ckpt') || DEFAULT_EXPORT;
const view = $('#view');
const stage = new LocoStage(view, { azimuth: 0.35, elevation: 0.3 }); // the shared distance: one character size on every page
const smooth = q.get('smooth') !== '0';
if (q.get('fps')) stage.minMs = 1000 / Number(q.get('fps')) - 0.25;
const panel = loadingPanel(view, 'Loading the locomotion demo', [['rig', 'Character'], ['runtime', 'Physics + ORT'], ['models', 'Networks'], ['start', 'Start']]);
const colors = Object.fromEntries(Object.entries(ROLE).map(([k, v]) => [k, cssVar(v)]));
const fallColor = cssVar('--role-fall');

const rig = await loadRig('../shared/assets/geno/geno.json', (r, t) => panel.set('rig', t ? r / t : 0, `${(r / 1e6).toFixed(2)} MB`));
panel.done('rig');
const nb = rig.driveBodies.length;
const actors = Object.fromEntries(VIEW.map((md) => [md, rig.actor({ color: colors[md] })]));
for (const a of Object.values(actors)) a.setFootprints(SKATE.loco);
const plans = Object.fromEntries(VIEW.map((md) => [md, planObject(colors[md])]));

// ---------------------------------------------------------------------------------------------------------- worker
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
let info = null, last = null, fell = {}, frames = 0, renderT = null, buf = null;
const ring = []; // the last frames from the worker, by step k (t = k / 60)
const state = { paused: false, panels: true, hud: true };
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') panel.set(m.key, m.frac, m.text);
  else if (m.type === 'error') { panel.fail(m.message); console.error(m.message); }
  else if (m.type === 'ready') {
    info = m;
    if (m.geoms) for (const a of Object.values(actors)) a.setRagdoll(m.geoms);
    applyDisplay(disp.values);
    for (const k of ['runtime', 'models', 'start']) panel.done(k);
    panel.close();
    ui.ready(m);
    const want = q.get('show');
    if (want) {
      const target = want.split(',').map((s) => SHORT[s] ?? s);
      for (const md of VIEW) if (target.includes(md) !== m.show.includes(md)) worker.postMessage({ type: 'toggle', md });
    }
  } else if (m.type === 'frame') {
    last = m;
    frames++;
    if (ring.length && m.k <= ring[ring.length - 1].k) { ring.length = 0; clearPrints(); } // a restart of the clock
    ring.push(m);
    if (ring.length > RING) ring.shift();
  }
};
worker.onerror = (e) => { panel.fail(`worker: ${e.message || 'failed to start'}`); console.error('worker', e.message, e.filename, e.lineno); };
// phones and tablets (iPadOS reports a Mac with touch): one G worker of ours + the baseline's instead of 3 + 1; four
// onnxruntime instances failed to start on an iPhone, and the default view shows only two characters anyway
const MOBILE = /iPhone|iPad|iPod|Android/i.test(navigator.userAgent) || (navigator.maxTouchPoints > 1 && /Macintosh/.test(navigator.userAgent));
worker.postMessage({ type: 'load', base: new URL('./', location.href).href, name: exportName, bodies: Array.from(rig.driveBodies),
  ep: q.get('ep') || 'auto', lead: q.get('lead') ? Number(q.get('lead')) : undefined, gWorkers: q.get('gw') ? Number(q.get('gw')) : MOBILE ? 1 : undefined, smooth });

// ---------------------------------------------------------------------------------------------------------- panels
// the display row (Mesh / Ragdoll / Skeleton / Trajectory / Reference / Follow), keys C and T
const disp = displayOptions('loco', { items: ['mesh', 'ragdoll', 'skeleton', 'trajectory', 'reference', 'follow'], keys: { ragdoll: 'C', trajectory: 'T' },
  onChange: (v) => applyDisplay(v) });
view.append(disp);
function applyDisplay(v) {
  for (const a of Object.values(actors)) a.setDisplay(v);
  stage.mode = v.follow ? 'follow' : 'fixed';
  worker.postMessage({ type: 'plan', on: v.trajectory || v.reference });
}
const ui = buildPanels();
// the HUD sits above the characters' heads: the columns split the viewer evenly (LocoStage insets unused)
stage.insets = () => null;

function buildPanels() {
  // the viewer: the input HUD only
  const keys = {};
  const kb = (code, text, wide) => (keys[code] = el('kbd', { class: wide ? 'wide' : null, text }));
  const hudInfo = el('dl');
  const hud = el('div', { class: 'ov tl hud' },
    el('div', { class: 'label', text: 'Input' }),
    el('div', { class: 'hudrow' },
      el('div', { class: 'kbs' },
        el('div', { class: 'kbrow', style: { paddingLeft: '24px' } }, kb('w', 'W')),
        el('div', { class: 'kbrow' }, kb('a', 'A'), kb('s', 'S'), kb('d', 'D'), kb('q', 'Q'), kb('e', 'E')),
        el('div', { class: 'kbrow' }, kb('shift', 'Shift', true), kb('space', 'Space', true), kb('f', 'F'))),
      hudInfo));
  view.append(hud);

  // the left column: what can be changed, then what is only read
  const left = $('#left'), section = (label, aside, ...kids) => el('div', { class: 'section' }, el('div', { class: 'label' }, label, aside ? el('span', { class: 'aside', text: aside }) : null), ...kids);
  const toggles = {};
  const list = el('div', { class: 'sw-list' }, VIEW.map((md, k) => {
    const sw = roleSwitch(md === 'base' ? paperLink(TITLE.base) : TITLE[md], colors[md], false, () => { worker.postMessage({ type: 'toggle', md }); });
    sw.append(el('kbd', { text: String(k + 1) }));
    sw.input.disabled = true;
    toggles[md] = sw;
    return sw;
  }));
  const bReset = el('button', { class: 'btn sm', text: 'Reset', title: 'R', onclick: () => reset() });
  const bPause = el('button', { class: 'btn sm', text: 'Pause', title: 'P', onclick: () => setPause(!state.paused) });
  const bLock = el('button', { class: 'btn sm', text: 'Lock facing', title: 'F', onclick: () => worker.postMessage({ type: 'lock' }) });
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
    el('div', { class: 'section flush' }, el('div', { class: 'label' }, 'Characters', el('span', { class: 'aside', text: 'side by side, one input' })), list,
      el('div', { class: 'actions' }, bReset, bPause, bLock)),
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
      + '<b>Q / E</b> turn · <b>1–4</b> characters · <b>R</b> reset · <b>P</b> pause · <b>+ / −</b> pace · <b>C</b> ragdoll · <b>T</b> trajectory · '
      + '<b>U</b> overlays · <b>H</b> HUD · drag to orbit, wheel to zoom' })));

  function setPause(on) { state.paused = on; bPause.setAttribute('aria-pressed', String(on)); worker.postMessage({ type: 'pause', on }); }

  return {
    keys, toggles, sl, set, send, setPause, bLock,
    ready(m) { for (const md of VIEW) toggles[md].input.disabled = !m.available.includes(md); },
    paceStep(d) { set.pace = Math.round(Math.min(PACE_RANGE[1], Math.max(PACE_RANGE[0], set.pace + d)) * 100) / 100; sl.pace.set(set.pace); send(); },
    update(m, held) {
      for (const [k, kbd] of Object.entries(keys)) kbd.classList.toggle('on', !!held[k] || (k === 'f' && m.hud.locked));
      bLock.setAttribute('aria-pressed', String(!!m.hud.locked));
      for (const md of VIEW) toggles[md].input.checked = m.show.includes(md);
      const h = m.hud, t = m.timing;
      hudInfo.replaceChildren(...dl([['gait', h.label ?? '-'], ['facing', h.locked ? 'locked' : 'free'], ['set speed', `${(h.setpoint ?? 0).toFixed(2)} m/s`],
        ['falls', String(h.falls)]]));
      timeInfo.replaceChildren(...dl([['G (parallel)', `${t.g.toFixed(1)} ms`], ['G median', `${t.gMed.toFixed(1)} ms`], ['block', `${t.block.toFixed(1)} / ${t.budget.toFixed(0)} ms`],
        ['hop / blend', `${h.hop} / ${h.blend}`], ['G workers', info ? (!info.threads.gWorkers ? `none (G in the worker, ${info.threads.ep === 'webgpu' ? 'GPU' : 'CPU'})` : info.threads.ep === 'webgpu' ? `${info.threads.gWorkers} on GPU` : `${info.threads.gWorkers} x ${info.threads.g} threads`) : '-'],
        ['real time', `x${t.rate.toFixed(2)}`]]));
      const f = t.block / t.budget;
      bar.firstChild.style.width = `${Math.min(100, 100 * f)}%`;
      bar.classList.toggle('warn', f > 0.85 && f <= 1);
      bar.classList.toggle('over', f > 1);
      msg.textContent = t.rate < 0.97 ? `below real time: slow motion x${t.rate.toFixed(2)}${info?.threads.isolated ? '' : ' (not cross-origin isolated: 1 thread)'}` : '';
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
  const d = { Digit1: 0, Digit2: 1, Digit3: 2, Digit4: 3 }[e.code];
  if (d !== undefined && info?.available.includes(VIEW[d])) worker.postMessage({ type: 'toggle', md: VIEW[d] });
  else if (e.code === 'KeyF') worker.postMessage({ type: 'lock' });
  else if (e.code === 'KeyR') reset();
  else if (e.code === 'KeyP') ui.setPause(!state.paused);
  else if (e.code === 'Equal' || e.code === 'NumpadAdd') ui.paceStep(0.1);
  else if (e.code === 'Minus' || e.code === 'NumpadSubtract') ui.paceStep(-0.1);
  else if (e.code === 'KeyT') disp.toggle('trajectory');
  else if (e.code === 'KeyC') disp.toggle('ragdoll');
  else if (e.code === 'KeyU') { view.classList.toggle('nopanels'); stage.layout(); } // the overlays: HUD + display row
  else if (e.code === 'KeyH') { view.classList.toggle('nohud'); stage.layout(); }
});
addEventListener('keyup', (e) => { const k = CODES[e.code]; if (k) { held[k] = false; sendInput(); } });
addEventListener('blur', () => { for (const k in held) held[k] = false; sendInput(); });

// touch screens: a virtual stick (bottom left) and run / sprint buttons, fed to the worker as the gamepad's `pad`
const touch = { on: false, stick: [0, 0], run: false, sprint: false };
if (matchMedia('(pointer: coarse)').matches || new URLSearchParams(location.search).has('touch')) buildTouch();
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
  pad.addEventListener('pointerdown', (e) => {
    e.preventDefault();
    id = e.pointerId;
    pad.setPointerCapture(id);
    const r = pad.getBoundingClientRect();
    c = [r.left + r.width / 2, r.top + r.height / 2];
    move(e);
  });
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

/** the stick turns with the orbit camera: W = away from the camera (stage azimuth = the BVH yaw of the camera) */
const camYaw = () => stage.orbit.azimuth;
let padPrev = {};
function readPad() {
  const gp = navigator.getGamepads?.()[0];
  if (!gp) return touch.on ? { stick: touch.stick, run: touch.run, sprint: touch.sprint, face: null } : null;
  const dz = (x, y) => (Math.hypot(x, y) < 0.2 ? [0, 0] : [x, y]);
  const [lx, ly] = dz(gp.axes[0] ?? 0, gp.axes[1] ?? 0), [rx, ry] = dz(gp.axes[2] ?? 0, gp.axes[3] ?? 0);
  const b = (i) => !!gp.buttons[i]?.pressed;
  const pad = { stick: [lx, -ly], run: b(10) || b(5), sprint: (gp.buttons[7]?.value ?? 0) > 0.3, face: null };
  if (Math.hypot(rx, ry) > 0.5) { const f = stickToWorld([rx, -ry], camYaw()), n = Math.hypot(f[0], f[2]); pad.face = [f[0] / n, 0, f[2] / n]; }
  if (b(9) && !padPrev.start) reset();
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
  stage.setColumns(cols.map((md) => ({ title: TITLE[md], color: colors[md], paper: md === 'base' ? TITLE.base : null })));
  cols.forEach((md, i) => { stage.add(actors[md].object, i); stage.add(plans[md].group, i); stage.follow(i, actors[md].root); });
  if (first) stage.snap();
}

/**
 * the plan drawing: a line through the controller's 76
 * samples (ink for the 45 G sees, grey after), a dot and a facing arrow every 5 samples (orange, pale past G's
 * horizon); and the 60 Hz reference's root path in the character's colour
 */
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
  const ref = new THREE.Line(new THREE.BufferGeometry().setAttribute('position', new THREE.BufferAttribute(new Float32Array(17 * 3), 3)),
    new THREE.LineBasicMaterial({ color }));
  const traj = new THREE.Group();
  traj.add(line, dots, arrows);
  for (const o of [line, dots, arrows, ref]) { o.frustumCulled = false; o.castShadow = false; }
  group.add(traj, ref);
  group.visible = false;
  return { group, traj, line, dots, arrows, ref };
}

const _mx = new THREE.Matrix4(), _qa = new THREE.Quaternion(), _va = new THREE.Vector3(), _one3 = new THREE.Vector3(1, 1, 1), _ez = new THREE.Vector3(0, 0, 1);
function drawPlan(md, plansArr, i) {
  const p = plans[md], W = SAMPLES * 6 + 17 * 3, o = i * W, z = 0.01;
  const pos = p.line.geometry.attributes.position.array;
  for (let s = 0; s < SAMPLES; s++) { pos[3 * s] = plansArr[o + 6 * s]; pos[3 * s + 1] = plansArr[o + 6 * s + 1]; pos[3 * s + 2] = z; }
  p.line.geometry.attributes.position.needsUpdate = true;
  for (let k = 0; k < MARKS; k++) {
    const a = o + 6 * 5 * k;
    _va.set(plansArr[a], plansArr[a + 1], z);
    p.dots.setMatrixAt(k, _mx.makeTranslation(_va.x, _va.y, _va.z));
    _qa.setFromAxisAngle(_ez, Math.atan2(plansArr[a + 4], plansArr[a + 3]));
    p.arrows.setMatrixAt(k, _mx.compose(_va, _qa, _one3));
  }
  p.dots.instanceMatrix.needsUpdate = p.arrows.instanceMatrix.needsUpdate = true;
  const rp = p.ref.geometry.attributes.position.array;
  for (let s = 0; s < 17; s++) { rp[3 * s] = plansArr[o + SAMPLES * 6 + 3 * s]; rp[3 * s + 1] = plansArr[o + SAMPLES * 6 + 3 * s + 1]; rp[3 * s + 2] = 0.02; }
  p.ref.geometry.attributes.position.needsUpdate = true;
}

/**
 * the frame to draw now: the render time follows the display clock and is pulled softly toward a frame and a half behind
 * the newest frame (snapped after a jump, never past the newest); the poses are interpolated between the two frames
 * around it (only when both show the same characters). ?smooth=0: the newest frame as is.
 */
function drawable(dt) {
  if (!ring.length) return null;
  const newest = ring[ring.length - 1];
  if (!smooth) return { m: newest, frame: newest.frame };
  const tNew = newest.k / 60, target = tNew - DELAY;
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

// footprints: each frame from the worker stamps once the render time has passed it (simulation frames, not display
// ticks: the same density at any display rate; paused, no new frames, no new stamps); a restart of the clock or a
// reset clears them. printMs: the stamping's cost per display frame (moving average, window.__loco().printMs).
let printK = -1, printMs = 0;
function stampPrints() {
  const t = smooth ? renderT ?? 0 : (ring.length ? ring[ring.length - 1].k / 60 : 0);
  if (disp.values.footprints) {
    const a = performance.now();
    for (let r = 0; r < ring.length; r++) {
      const f = ring[r];
      if (f.k <= printK) continue;
      if (f.k / 60 > t + 1e-9) break;
      for (let i = 0; i < f.modes.length; i++) actors[f.modes[i]].prints.stamp(f.frame, 7 * nb * i, f.k / 60);
      printK = f.k;
    }
    printMs += (performance.now() - a - printMs) * 0.05;
  }
  for (const md of VIEW) actors[md].prints.at(t);
}
function clearPrints() { printK = -1; for (const md of VIEW) actors[md].prints.clear(); }
function reset() { worker.postMessage({ type: 'reset' }); clearPrints(); }

const rec = q.has('rec') ? (window.__rec = []) : null;
let recT = 0;
stage.onFrame = (dt) => {
  sendInput();
  if (rec && stage.columns.length) { // the last display frame: its time, the root it drew, the camera that drew it
    const c = stage.columns[0], a = actors[VIEW.filter((md) => last?.show.includes(md))[0]];
    if (a) rec.push([recT, a.root.x, a.root.y, c.look.x, c.look.y, renderT ?? 0]);
    recT = performance.now();
  }
  const d = drawable(dt);
  if (!d) return;
  const m = last; // plans, HUD, show: the newest frame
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

// for tools/browser_check.py
window.__loco = () => ({ ready: !!info, frames, t: last?.t, show: last?.show, timing: last?.timing, hud: last?.hud, info, fell: last?.fell, ahead: last?.ahead, printMs,
  prints: Object.fromEntries(VIEW.map((md) => [md, actors[md].prints.birth.filter((b) => b > (renderT ?? 0) - 3).length / 25])),
  roots: last ? last.modes.map((md, i) => [md, ...Array.from(last.frame.subarray(7 * nb * i, 7 * nb * i + 3)).map((x) => +x.toFixed(3))]) : null });
