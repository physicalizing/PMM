// Physical controller with a customized character: the locomotion demo's simulation (../loco/worker.mjs, unchanged) moves
// another character. The controller keeps its own body, Geno's ragdoll; every 60 Hz frame of it is retargeted onto the
// character (native/ext_motion.c), whose hair, ribbons and skirt then follow by their own spring physics.
//
// The worker's frames are taken in order, one tick of the character each; the picture trails the newest frame by DELAY
// and is interpolated between the last two ticks.
import * as THREE from 'three';
import { chrome, $, el, loadingPanel, slider, list, paperLink, cssVar } from '../shared/page.mjs';
import { loadRig, lerpFrame } from '../shared/rig.mjs';
import { SPEEDS, SPEED_RANGE, PACE_RANGE, TURN_RANGE, MOVE_RANGE, LEASH_RANGE, HOP_RANGE, MOVE_SENSITIVITY, TURN_RATE } from '../loco/control.mjs';
import { VIEW, TITLE } from '../loco/session.mjs';
import { loadRobin } from './robin_view.mjs';

const NB = 24, W = 7 * NB, DELAY = 2 / 60, q = new URLSearchParams(location.search);
chrome();
const view = $('#view'), panel = loadingPanel(view, 'Loading the demo', [['character', 'Character'], ['runtime', 'Physics + ORT'], ['models', 'Networks'], ['start', 'Start']]);
const fail = (err) => { panel.fail(String(err?.message ?? err)); console.error(err); };
addEventListener('unhandledrejection', (e) => fail(e.reason));

// ---------------------------------------------------------------------------------------------------------- Geno
const rig = await loadRig('../shared/assets/geno/geno.json');
const drv = rig.js.drive_bones, quat = (a, k) => new THREE.Quaternion(a[k + 4], a[k + 5], a[k + 6], a[k + 3]);
const drive = drv.map((_, i) => quat(rig.a.drive, 7 * i)); // body -> bone (these offsets are rotations only)

// Geno's soles: the bind-pose vertices at the floor that follow a foot or a toe, in that bone's frame
const soles = [['LeftFoot', 'LeftToeBase'], ['RightFoot', 'RightToeBase']].map((names) => {
  const a = rig.a, bones = names.map((n) => rig.js.bones.indexOf(n)), ends = names.map((n) => rig.js.bones.indexOf(n + 'End')), v = new THREE.Vector3(), pts = [];
  for (let p = 0; p < a.position.length / 3; p++) {
    if (a.position[3 * p + 2] > 0.012) continue;
    let b = -1, w = 0;
    for (let j = 0; j < 4; j++) if (a.skin_weight[4 * p + j] > w) { w = a.skin_weight[4 * p + j]; b = a.skin_index[4 * p + j]; }
    const i = bones.includes(b) ? bones.indexOf(b) : ends.indexOf(b); // an end bone moves with its parent
    if (i < 0) continue;
    const k = 7 * bones[i];
    v.set(a.position[3 * p] - a.bind[k], a.position[3 * p + 1] - a.bind[k + 1], a.position[3 * p + 2] - a.bind[k + 2]).applyQuaternion(quat(a.bind, k).invert());
    pts.push([drv.indexOf(bones[i]), v.x, v.y, v.z]);
  }
  return pts;
});

/** the worker's body poses -> bone poses + the soles' heights */
const bones = new Float32Array(W + 2), _q = new THREE.Quaternion();
function boneFrame(f, o) {
  for (let i = 0; i < NB; i++) {
    const k = o + 7 * i;
    _q.set(f[k + 4], f[k + 5], f[k + 6], f[k + 3]).multiply(drive[i]);
    bones.set([f[k], f[k + 1], f[k + 2], _q.w, _q.x, _q.y, _q.z], 7 * i);
  }
  soles.forEach((pts, s) => {
    let lo = Infinity;
    for (const [i, x, y, z] of pts) { // the z row of the bone's rotation
      const k = 7 * i, w = bones[k + 3], a = bones[k + 4], b = bones[k + 5], c = bones[k + 6];
      lo = Math.min(lo, bones[k + 2] + 2 * (a * c - w * b) * x + 2 * (b * c + w * a) * y + (1 - 2 * (a * a + b * b)) * z);
    }
    bones[W + s] = lo;
  });
  return bones;
}

// ---------------------------------------------------------------------------------------------------------- simulation
let info = null, last = null, md = VIEW.includes(q.get('md')) ? q.get('md') : 'physics';
let renderT = null, tickK = -1, cut = true, root = null;
const ring = [], stats = { ticks: 0, tickMs: 0, cuts: 0 }, state = { paused: false };
const worker = new Worker(new URL('../loco/worker.mjs', import.meta.url), { type: 'module' }), post = (m) => worker.postMessage(m);
worker.onerror = (e) => fail(e.message || 'the simulation failed to start');
worker.onmessage = ({ data: m }) => {
  if (m.type === 'progress') panel.set(m.key, m.frac, m.text);
  else if (m.type === 'error') fail(m.message);
  else if (m.type === 'ready') { info = m; for (const k of ['runtime', 'models', 'start']) panel.done(k); body.setRagdoll(m.geoms); send(); source(md, m.show); opened(); }
  else if (m.type === 'frame') {
    if (ring.length && m.k <= ring.at(-1).k) { ring.length = 0; renderT = null; tickK = -1; cut = true; } // a restart of the clock
    ring.push(m); last = m;
    if (ring.length > 40) ring.shift();
  }
};
post({ type: 'load', base: new URL('../loco/', location.href).href, name: 'pmm', bodies: Array.from(rig.driveBodies), ep: q.get('ep') || 'auto', smooth: true });

/** which of the locomotion demo's characters moves this one; only that one is simulated */
function source(next, show = last?.show ?? []) {
  md = next; cut = true;
  if (!show.includes(md)) post({ type: 'toggle', md });
  for (const s of show) if (s !== md) post({ type: 'toggle', md: s });
  const sim = md === 'physics';
  body.setDisplay({ mesh: !sim, ragdoll: sim });
  body.setColor(cssVar({ base: '--role-base', kinematic: '--role-kin', wm: '--role-wm', physics: '--role-phys' }[md]));
  $('#inset .label').textContent = sim ? 'Simulated body' : 'Generated motion';
  sources.select(md);
}

// ---------------------------------------------------------------------------------------------------------- the inset
const insetGL = new THREE.WebGLRenderer({ canvas: $('#inset canvas'), antialias: true });
const scene = new THREE.Scene(), cam = new THREE.PerspectiveCamera(32, 1, 0.1, 60), body = rig.actor({ color: cssVar('--role-phys') });
{
  insetGL.setPixelRatio(Math.min(2, devicePixelRatio)); insetGL.setSize(220, 220, false);
  cam.up.set(0, 0, 1); cam.layers.enableAll();
  scene.background = new THREE.Color('#f7f7f9');
  const sun = new THREE.DirectionalLight(0xffffff, 1.8); sun.position.set(-2, -3, 6);
  scene.add(body.object, new THREE.HemisphereLight(0xffffff, 0x8d8a80, 2.2), sun, new THREE.GridHelper(200, 200, 0xc8c8d2, 0xd8d8e0).rotateX(Math.PI / 2));
}
const pose = new Float32Array(W);
function drawInset(al) {
  if ($('#inset').hidden) return;
  const b = ring.find((f) => f.k === tickK), a = ring.find((f) => f.k === tickK - 1), ib = b ? b.modes.indexOf(md) : -1, ia = a ? a.modes.indexOf(md) : -1;
  if (ib < 0) return;
  if (ia >= 0) lerpFrame(pose, a.frame, W * ia, b.frame, W * ib, NB, al); else pose.set(b.frame.subarray(W * ib, W * ib + W));
  body.pose(pose);
  const az = robin.azimuth;
  cam.position.set(pose[0] + 4.2 * Math.cos(az), pose[1] + 4.2 * Math.sin(az), 1.2); cam.lookAt(pose[0], pose[1], 0.86);
  insetGL.render(scene, cam);
}

// ---------------------------------------------------------------------------------------------------------- panels
const kbds = {}, kb = (k, text) => (kbds[k] = el('kbd', { text })), hud = el('dl'), timing = el('dl'), inset = $('#inset');
$('#input').append(el('div', { class: 'label', text: 'Input' }),
  el('div', { class: 'hudrow' },
    el('div', { class: 'kbs' }, el('div', { style: { paddingLeft: '24px' } }, kb('w', 'W')), el('div', {}, kb('a', 'A'), kb('s', 'S'), kb('d', 'D'), kb('q', 'Q'), kb('e', 'E')),
      el('div', {}, kb('shift', 'Shift'), kb('space', 'Space'), kb('f', 'F'))), hud));

const act = {
  reset: () => post({ type: 'reset' }),
  pause: () => { state.paused = !state.paused; post({ type: 'pause', on: state.paused }); bPause.setAttribute('aria-pressed', String(state.paused)); },
  lock: () => post({ type: 'lock' }),
  inset: () => { inset.hidden = !inset.hidden; bInset.setAttribute('aria-pressed', String(!inset.hidden)); },
};
const btn = (text, onclick, title) => el('button', { class: 'btn sm', text, title, onclick: (e) => { onclick(); e.currentTarget.blur(); } });
const bPause = btn('Pause', act.pause, 'P'), bLock = btn('Lock facing', act.lock, 'F'), bInset = btn('Simulated body', act.inset, 'B');
bInset.setAttribute('aria-pressed', 'true');
const sources = list(VIEW.toReversed().map((id) => ({ id, text: TITLE[id] })), md, (id) => { if (info) source(id); });
const camdm = sources.querySelector('[data-id=base]');
camdm.replaceChildren(paperLink('CAMDM'), el('span', { class: 'sub', text: 'the baseline generator' }));

// two speeds here: walking, a little faster than the locomotion page's, and one fast gait (its sprint) on Shift or Space
const set = { pace: 1, walk: 1.3, run: SPEEDS.sprint, rate: TURN_RATE, move: MOVE_SENSITIVITY, leash: 0, hop: 3, blend: 2 }, sl = {};
const mk = (key, label, range, step, fmt) => (sl[key] = slider(label, { min: range[0], max: range[1], step, value: set[key], fmt }, (v) => {
  set[key] = v;
  if (key === 'hop') { sl.blend.input.max = v - 1; if (set.blend > v - 1) sl.blend.set((set.blend = v - 1)); }
  send();
}));
function send() {
  post({ type: 'set', set: { pace: set.pace, speeds: { walk: set.walk, run: set.run, sprint: set.run }, turn: { rate: set.rate, move: set.move, leash: set.leash },
    plan: { hop: set.hop, blend: Math.min(set.blend, set.hop - 1) } } });
}
const section = (label, aside, ...kids) => el('div', { class: 'section' }, el('div', { class: 'label' }, label, aside ? el('span', { class: 'aside', text: aside }) : null), ...kids);
const f2 = (v) => v.toFixed(2);
$('#panel').append(
  section('Camera', 'drag, wheel', el('div', { class: 'actions' }, ['Full', 'Waist', 'Face', 'Behind'].map((t, i) => btn(t, () => robin?.preset(i)))), el('div', { class: 'actions' }, bInset)),
  section('Driven by', null, sources, el('div', { class: 'actions' }, btn('Reset', act.reset, 'R'), bPause, bLock)),
  section('Locomotion', 'live', el('div', { class: 'sliders' }, mk('pace', 'pace', PACE_RANGE, 0.05, f2), mk('walk', 'walk m/s', SPEED_RANGE.walk, 0.01, f2),
    mk('run', 'run m/s', SPEED_RANGE.sprint, 0.05, f2), mk('rate', 'turn rate', TURN_RANGE, 5, (v) => `${v}°/s`),
    mk('move', 'move resp.', MOVE_RANGE, 0.5, (v) => `${v}/s`), mk('leash', 'facing leash', LEASH_RANGE, 5, (v) => (v ? `${v}°` : 'off')))),
  section('Replanning', 'next block', el('div', { class: 'sliders' }, mk('hop', 'hop', HOP_RANGE, 1, String), mk('blend', 'blend', [0, 2], 1, String))),
  section('Timing', null, timing),
  section('Keys', null, el('p', { class: 'keys', html: '<b>WASD</b> move (away from the camera) · <b>Shift</b> or <b>Space</b> run · <b>Q / E</b> turn · <b>F</b> lock facing · <b>R</b> reset · <b>P</b> pause · <b>B</b> simulated body' })),
);
const dl = (d, rows) => d.replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]));

// ---------------------------------------------------------------------------------------------------------- input
const held = {}, touch = { stick: [0, 0], run: false, on: false };
const HOLD = { KeyW: 'w', KeyA: 'a', KeyS: 's', KeyD: 'd', KeyQ: 'q', KeyE: 'e', ShiftLeft: 'shift', ShiftRight: 'shift', Space: 'space' }, PRESS = { KeyF: 'lock', KeyR: 'reset', KeyP: 'pause', KeyB: 'inset' };
addEventListener('keydown', (e) => {
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  if (HOLD[e.code]) { held[HOLD[e.code]] = true; e.preventDefault(); } else if (PRESS[e.code] && !e.repeat) act[PRESS[e.code]]();
});
addEventListener('keyup', (e) => { if (HOLD[e.code]) { held[HOLD[e.code]] = false; e.preventDefault(); } });
addEventListener('blur', () => { for (const k in held) held[k] = false; });
if (matchMedia('(pointer: coarse)').matches || q.has('touch')) { // a stick (bottom left), run (bottom right)
  touch.on = true;
  const R = 46, knob = el('i'), pad = el('div', { class: 'tpad', 'aria-label': 'Move' }, knob);
  let c = null;
  const move = (e) => { let x = (e.clientX - c[0]) / R, y = (e.clientY - c[1]) / R; const n = Math.max(1, Math.hypot(x, y)); x /= n; y /= n; touch.stick = [x, -y]; knob.style.transform = `translate(${x * R}px, ${y * R}px)`; };
  pad.addEventListener('pointerdown', (e) => { e.preventDefault(); pad.setPointerCapture(e.pointerId); const r = pad.getBoundingClientRect(); c = [r.left + r.width / 2, r.top + r.height / 2]; move(e); });
  pad.addEventListener('pointermove', (e) => { if (c) move(e); });
  for (const t of ['pointerup', 'pointercancel']) pad.addEventListener(t, () => { c = null; touch.stick = [0, 0]; knob.style.transform = ''; });
  const hold = (text, key) => {
    const b = el('button', { class: 'btn sm', text });
    b.addEventListener('pointerdown', (e) => { e.preventDefault(); touch[key] = true; b.setAttribute('aria-pressed', 'true'); });
    for (const t of ['pointerup', 'pointercancel', 'pointerleave']) b.addEventListener(t, () => { touch[key] = false; b.setAttribute('aria-pressed', 'false'); });
    return b;
  };
  view.append(el('div', { class: 'touch' }, pad, el('div', { class: 'tbtns' }, hold('Run', 'run'))));
  inset.hidden = true; bInset.setAttribute('aria-pressed', 'false');
}
function readPad() {
  const gp = navigator.getGamepads?.()[0];
  if (!gp) return touch.on ? { stick: touch.stick, run: false, sprint: touch.run, face: null } : null;
  const x = gp.axes[0] ?? 0, y = gp.axes[1] ?? 0;
  return { stick: Math.hypot(x, y) < 0.2 ? [0, 0] : [x, -y], run: false, sprint: !!(gp.buttons[10]?.pressed || gp.buttons[5]?.pressed || (gp.buttons[7]?.value ?? 0) > 0.3), face: null };
}

// ---------------------------------------------------------------------------------------------------------- each picture
let bound = false, hudT = 0;
function onFrame(dt) {
  if (!robin) return;
  if (!bound) { const b = new Float32Array(W); drv.forEach((bone, i) => b.set(rig.a.bind.subarray(7 * bone, 7 * bone + 7), 7 * i)); robin.bind(b); bound = true; }
  if (info) post({ type: 'input', input: { keys: { ...held, shift: false, space: !!(held.shift || held.space) }, pad: readPad(), camYaw: robin.azimuth } });
  const at = (f) => f.modes.indexOf(md);
  if (!ring.length || at(ring.at(-1)) < 0) return;
  const tNew = ring.at(-1).k / 60, target = tNew - DELAY;
  if (renderT == null || Math.abs(target - renderT) > 0.25) renderT = target;
  else renderT = Math.min(renderT + dt + (target - renderT) * Math.min(1, 3 * dt), tNew);
  for (const f of ring) { // every simulated frame up to the first one past the render time
    if (f.k <= tickK || at(f) < 0) continue;
    if (tickK >= 0 && !cut && tickK / 60 >= renderT) break;
    if (cut && f.k / 60 < renderT) continue;
    const o = W * at(f), x = f.frame[o], y = f.frame[o + 1], t0 = performance.now();
    if (root && Math.hypot(x - root[0], y - root[1]) > 0.4) cut = true; // a jump, not a step
    robin.tick(boneFrame(f.frame, o), cut);
    stats.tickMs += (performance.now() - t0 - stats.tickMs) * 0.05;
    stats.ticks++; if (cut) stats.cuts++;
    root = [x, y]; tickK = f.k; cut = false;
  }
  const al = 1 - Math.min(1, Math.max(0, tickK - renderT * 60));
  robin.alpha(al);
  drawInset(al);
  for (const [k, e] of Object.entries(kbds)) e.classList.toggle('on', !!held[k] || (k === 'f' && last.hud.locked));
  if (performance.now() - hudT < 100) return;
  hudT = performance.now();
  bLock.setAttribute('aria-pressed', String(!!last.hud.locked));
  const h = last.hud, t = last.timing;
  dl(hud, [['gait', (h.label ?? '-').replace('sprint', 'run')], ['set speed', `${(h.setpoint ?? 0).toFixed(2)} m/s`], ['falls', String(h.falls)]]);
  dl(timing, [['generator', `${t.gMed.toFixed(1)} ms`], ['block', `${t.block.toFixed(1)} / ${t.budget.toFixed(0)} ms`], ['retarget + springs', `${stats.tickMs.toFixed(1)} ms`],
    ['real time', `x${t.rate.toFixed(2)}`], ['display', `${Math.round(robin.fps)} fps`]]);
}
let robin = null;
const opened = () => { if (robin && info) panel.close(); };
robin = await loadRobin($('#canvas'), { onProgress: (f, t) => panel.set('character', f, t), onFrame });
panel.done('character');
opened();

// for tests
window.__character = {
  stats: () => ({ ready: !!info && stats.ticks > 30, ...stats, md, show: last?.show, hud: last?.hud, timing: last?.timing, ep: info?.threads.ep, azimuth: robin?.azimuth }),
  probe: () => ({ low: robin.M._robin_ext_low(), geno: Array.from(pose), ...Object.fromEntries([['hip', 'Bip001'], ['head', 'Bip001 Head'], ['lf', 'Bip001 L Foot'], ['rf', 'Bip001 R Foot'],
    ['lt', 'Bip001 L Toe0'], ['rt', 'Bip001 R Toe0'], ['lh', 'Bip001 L Hand'], ['rh', 'Bip001 R Hand']].map(([k, n]) => [k, robin.bone(n)])) }),
};
