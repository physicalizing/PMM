// Speech-to-gesture page: characters gesture to a held-out BEAT2 speech segment side by side, generated in this
// browser. The first example starts generating as soon as the networks are loaded, and so does every example the user
// picks; "New noise sample" re-rolls the seed. The speech never autoplays (browsers block sound without a gesture): the
// play button is emphasised until the first play, and playback waits at the edge of what is computed. The columns,
// left to right (G only is a switch, off at first):
//   It Takes Two                the baseline (arXiv 2412.02419): the generator trained without physics (worker 'base')
//   Ours (G only)               our generator, its own plans are the motion (worker 'kin': started when switched on)
//   Ours (G + π, physics)       the same generator plans, its tracker executes the plan in MuJoCo (worker 'phys')
// The workers run in parallel and stream their frames plan by plan; the speech is the clock (Player), playback waits
// at the edge of what the shown characters have computed. Footprints (shared/prints.mjs): the gesture skate rule (the
// ball-of-foot joint below 4 cm), stamped from each character's frames as the playhead passes them. Files:
// data/ (meta.json, the examples) and assets/ (networks, character). ?show=kin: G only on from the start.

import { chrome, $, el, loadingPanel, cssVar, displayOptions, paperLink } from '../shared/page.mjs';
import { prefetch } from '../shared/prefetch.mjs';
import { recordButton } from '../shared/record.mjs';
import { Stage } from '../shared/stage.mjs';
import { loadRig, lerpFrame } from '../shared/rig.mjs';
import { SKATE } from '../shared/prints.mjs';
import { Player } from '../shared/player.mjs';
import { fetchAll, fetchBytes, fetchJSON } from '../shared/fetch.mjs';
import { MUJOCO_URL, MOBILE } from '../shared/runtime.mjs';
import { decodeExample, userExample } from './core.mjs';
import { envelope, SR } from './features.mjs';

const QS = new URLSearchParams(location.search);
const THREADS = Number(QS.get('threads')) || 0; // onnxruntime threads per character (default: ortThreads(3))
const DATA = new URL('./data/', location.href).href;
const ROLES = [ // on screen left to right; opt: a switch in the left column, off at first
  { id: 'base', title: 'It Takes Two', color: '--role-base', files: ['g_base'], paper: 'It Takes Two', opt: MOBILE }, // phones: only ours with physics at first, the baseline a switch
  { id: 'kin', title: 'Ours (G only)', color: '--role-kin', files: ['g_ours'], opt: true },
  { id: 'phys', title: 'Ours (G + π, physics)', color: '--role-phys', files: ['g_ours', 'policy'] },
];

chrome({ task: 'gesture' });
await prefetch(); // this tab's files, once
const view = $('#view');
const stage = new Stage(view, { height: 1.0, elevation: 0.1, azimuth: -0.3 }); // the shared distance: one character size on every page
const player = new Player(view, { onTime: () => {} });
const panel = loadingPanel(view, 'Loading', [['files', 'Models + character'], ['workers', 'Physics + networks'], ['example', 'Speech']]);

// ------------------------------------------------------------------------------------------------ frames
/** a character's streamed frames: body poses (7 per drive body), finger locals (4 x 30), fell flags; sampled in time */
class Track {
  constructor(fps, nb, nh) { Object.assign(this, { fps, nb, nh, n: 0, cap: 0 }); this.pose = new Float32Array(7 * nb); this.hand = new Float32Array(4 * nh); }
  /** a new clip: the old frames stay on screen until the new clip's first frames arrive (never an empty character) */
  reset(cap) {
    this.stale = this.n > 0;
    if (!this.stale) this.n = 0;
    if (cap > this.cap) {
      const P = new Float32Array(cap * 7 * this.nb), H = new Float32Array(cap * 4 * this.nh), F = new Uint8Array(cap);
      if (this.n) { P.set(this.P.subarray(0, this.n * 7 * this.nb)); H.set(this.H.subarray(0, this.n * 4 * this.nh)); F.set(this.F.subarray(0, this.n)); }
      Object.assign(this, { cap, P, H, F });
    }
  }
  get frames() { return this.stale ? 0 : this.n; }
  add(m) {
    if (this.stale) { this.stale = false; this.n = 0; }
    this.P.set(m.poses, m.from * 7 * this.nb);
    this.H.set(m.hands, m.from * 4 * this.nh);
    this.F.set(m.fell, m.from);
    this.n = Math.max(this.n, m.from + m.n);
  }
  get seconds() { return this.stale || !this.n ? 0 : (this.n - 1) / this.fps; }
  /** pose at time t (s): positions lerped, quaternions nlerped (same hemisphere); returns the fell flag */
  sample(t) {
    if (!this.n) return null;
    const f = Math.max(0, Math.min(this.n - 1, t * this.fps)), i = Math.min(Math.floor(f), this.n - 1), j = Math.min(i + 1, this.n - 1), a = f - i;
    lerpFrame(this.pose, this.P, 7 * this.nb * i, this.P, 7 * this.nb * j, this.nb, a);
    for (let h = 0; h < this.nh; h++) nlerp(this.H, 4 * this.nh * i + 4 * h, this.H, 4 * this.nh * j + 4 * h, a, this.hand, 4 * h);
    return this.F[i];
  }
}

function nlerp(A, a0, B, b0, t, out, o) {
  const s = A[a0] * B[b0] + A[a0 + 1] * B[b0 + 1] + A[a0 + 2] * B[b0 + 2] + A[a0 + 3] * B[b0 + 3] < 0 ? -1 : 1;
  let n = 0;
  for (let k = 0; k < 4; k++) { out[o + k] = (1 - t) * A[a0 + k] + t * s * B[b0 + k]; n += out[o + k] ** 2; }
  n = Math.sqrt(n) || 1;
  for (let k = 0; k < 4; k++) out[o + k] /= n;
}

// ------------------------------------------------------------------------------------------------ load
const meta = await fetchJSON(new URL('meta.json', DATA).href);
const keys = ['model', 'g_ours', 'g_base', 'policy'];
const [rig, files] = await Promise.all([
  loadRig(new URL(meta.files.rig, DATA).href),
  fetchAll({ mujoco: `${MUJOCO_URL}mujoco.wasm`, ...Object.fromEntries(keys.map((k) => [k, new URL(meta.files[k], DATA).href])) },
    (frac, mb, tot) => panel.set('files', frac, `${mb.toFixed(1)} / ${tot.toFixed(1)} MB`), { ...meta.sizes, mujoco: 10.5e6 }),
]);
panel.done('files');
const nb = rig.driveBodies.length, nh = meta.n_hand;
const roles = ROLES.map((r) => {
  const actor = rig.actor({ color: cssVar(r.color) });
  actor.setFootprints(SKATE.gesture);
  const fps = r.id === 'phys' ? meta.ctrl_hz : 30;
  const x = { ...r, actor, track: new Track(fps, nb, nh), fell: false, ready: false, done: false, stats: null, worker: null,
    on: !r.opt || !!QS.get('show')?.split(',').includes(r.id) };
  // a fixed character: its colour swatch; an optional one: a switch in the swatch's place, its name the switch's label
  const mark = r.opt ? el('input', { type: 'checkbox', id: `show-${r.id}`, class: 'sw', style: { '--c': `var(${r.color})` }, title: 'show / hide' })
    : el('span', { class: 'swatch', style: { '--c': `var(${r.color})` } });
  if (r.opt) { mark.checked = x.on; mark.addEventListener('change', () => setShown(x, mark.checked)); }
  x.tEl = el('span', { class: 't', text: r.opt && !x.on ? 'off' : '—' });
  $('#roles').append(mark, el(r.opt ? 'label' : 'span', { class: 'name', text: r.paper ? null : r.title, for: r.opt ? `show-${r.id}` : null }, r.paper ? paperLink(r.paper, r.title) : null), x.tEl);
  return x;
});
const shown = () => roles.filter((r) => r.on);
/** the columns: the shown characters in ROLES' order */
function setColumns() {
  const cols = shown();
  for (const r of roles) stage.remove(r.actor.object);
  stage.setColumns(cols.map((r) => ({ title: r.title, color: cssVar(r.color), paper: r.paper }))); // before follow(): it binds to a column
  cols.forEach((r, i) => { stage.add(r.actor.object, i); stage.follow(i, r.actor.root); });
}
setColumns();

// display options (shared): mesh / skeleton / ragdoll / follow / footprints, bottom left above the timeline
const disp = displayOptions('gesture', { onChange: (v) => applyDisplay(v) });
view.append(disp);
function applyDisplay(v) {
  for (const r of roles) r.actor.setDisplay(v);
  stage.mode = v.follow ? 'follow' : 'fixed';
}
applyDisplay(disp.values);

let gen = 0, generating = false, current = null, currentBytes = null, seed = 0, played = false;
/** a character's worker (MuJoCo + its networks), once; resolves when it is ready. Threads are shared out as for all three. */
function startWorker(r) {
  r.loaded ??= new Promise((resolve, reject) => {
    const w = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
    r.worker = w;
    w.onmessage = (e) => onWorker(r, e.data, resolve);
    w.onerror = (e) => reject(new Error(e.message));
    const mine = { mujoco: files.mujoco.slice(), model: files.model.slice(), ...Object.fromEntries(r.files.map((k) => [k, files[k].slice()])) };
    w.postMessage({ type: 'load', role: r.id, meta, bodies: Array.from(rig.driveBodies), files: mine, share: ROLES.length, threads: THREADS }, Object.values(mine).map((b) => b.buffer));
  });
  return r.loaded;
}
// the shown characters' workers now; G only's when it is first switched on (a hidden column costs nothing)
const workersReady = Promise.all(shown().map(startWorker));
let nReady = 0;

/** an optional character on / off: its column; on: its worker (started on the first switch-on) generates the current
 * clip with the current seed and playback waits for it as for the others; off: its generation stops */
async function setShown(r, on) {
  r.on = on;
  setColumns();
  stage.snap();
  r.tEl.textContent = on ? '—' : 'off';
  r.tEl.classList.remove('fell');
  if (!on) { r.worker?.postMessage({ type: 'stop' }); r.actor.prints.clear(); updateBuffered(); return; }
  await startWorker(r);
  if (!r.on || !current || (!current.user && !currentBytes)) return;
  r.track.reset(trackCap(r, current.nPlan));
  r.done = false; r.stats = null; r.fellAt = -1;
  r.actor.prints.clear();
  r.worker.postMessage(current.user ? { type: 'generate', gen, example: current.example, seed } : { type: 'generate', gen, bytes: currentBytes.slice(), layout: current.layout, seed });
  generating = true;
  updateBuffered();
}

function onWorker(r, m, resolve) {
  if (m.type === 'ready') {
    r.ready = true;
    if (m.geoms) { r.actor.setRagdoll(m.geoms); r.actor.setDisplay(disp.values); }
    r.threads = m.threads;
    nReady++;
    panel.set?.('workers', nReady / shown().length, `${nReady} / ${shown().length} ready · ${m.threads} thread${m.threads > 1 ? 's' : ''} each`);
    resolve();
  } else if (m.type === 'error') {
    panel.fail(`${r.title}: ${m.message}`);
    console.error(r.id, m.message);
  } else if (m.type === 'frames') {
    if (m.gen !== gen) return;
    const first = r.track.frames === 0;
    r.track.add(m);
    if (first) stage.snap(); // the cameras jump to the new clip's characters
    updateBuffered();
  } else if (m.type === 'stats' || m.type === 'done') {
    if (m.gen !== gen) return;
    r.stats = m;
    if (m.type === 'done') r.done = true;
    if (!r.on) return;
    showStats(r);
    if (shown().every((x) => x.done)) generating = false;
  }
}

function updateBuffered() {
  if (!current) return;
  const s = Math.min(...shown().map((r) => (r.done ? current.seconds : r.track.seconds)));
  player.setBuffered(s);
}

function showStats(r) {
  const s = r.stats, sim = s.plans * meta.hop / 30, rtf = sim / (s.wallMs / 1000);
  const parts = [`G ${s.gMs.toFixed(0)} ms / plan`];
  if (r.id === 'phys') parts.push(`π ${s.piMs.toFixed(1)} ms + physics ${s.simMs.toFixed(1)} ms / step`);
  parts.push(r.done ? `${(s.wallMs / 1000).toFixed(1)} s for ${(current.seconds - meta.seed_sec).toFixed(0)} s (×${rtf.toFixed(1)} real time)` : `${Math.round((100 * s.plans) / current.nPlan)}% · ×${rtf.toFixed(1)} real time`);
  r.tEl.textContent = parts.join(' · ');
  r.fellAt = s.fellAt;
  r.tEl.classList.toggle('fell', s.fellAt >= 0);
  if (s.fellAt >= 0) r.tEl.textContent += ` · fell at ${(meta.seed_sec + (s.fellAt + 1) / meta.ctrl_hz).toFixed(1)} s`;
}

// ------------------------------------------------------------------------------------------------ examples
// a clip: {id, nPlan, seconds (incl. the 0.3 s history), audio URL} + the example file (BEAT2) or the decoded arrays (user)
for (const ex of meta.examples) Object.assign(ex, { nPlan: meta.n_plan, audioUrl: new URL(ex.audio, DATA).href, label: `${ex.take} · ${ex.t_start.toFixed(0)}–${(ex.t_start + ex.seconds).toFixed(0)} s` });
const cards = [];
function makeCard(ex, first = false) {
  const cv = el('canvas');
  const cap = ex.user ? `yours · ${ex.name}` : `${ex.emotion} · take ${ex.take.split('_')[3]}`;
  const dur = ex.user ? `0–${Math.round(ex.seconds)} s` : `${Math.round(ex.t_start)}–${Math.round(ex.t_start + ex.seconds)} s`;
  const b = el('button', { class: `card${ex.user ? ' yours' : ''}`, 'aria-pressed': 'false', title: ex.user ? ex.name : `${ex.take}, ${ex.t_start.toFixed(1)}–${(ex.t_start + ex.seconds).toFixed(1)} s` }, cv,
    el('span', { class: 'cap', text: cap }), el('span', { class: 'dur', text: dur }));
  b.onclick = () => { b.blur(); select(ex); }; // blur: Space then toggles playback instead of re-clicking the card
  if (first) $('#cards').prepend(b); else $('#cards').append(b);
  const c = { ex, b, cv };
  cards.push(c);
  requestAnimationFrame(() => drawCard(c));
  return c;
}
meta.examples.forEach((ex) => makeCard(ex));

function drawCard({ ex, b, cv }) {
  const r = b.getBoundingClientRect(), dpr = Math.min(devicePixelRatio, 2);
  if (!r.width) return;
  cv.width = Math.round(r.width * dpr);
  cv.height = Math.round(r.height * dpr);
  const g = cv.getContext('2d'), env = ex.envelope, W = cv.width, H = cv.height - 18 * dpr, mid = H / 2 + 2 * dpr;
  g.clearRect(0, 0, cv.width, cv.height);
  g.fillStyle = getComputedStyle(cv).color;
  const n = env.length, bw = W / n;
  for (let i = 0; i < n; i++) {
    const h = Math.max(dpr, (env[i] / 255) * H * 0.42);
    g.fillRect(i * bw, mid - h, Math.max(dpr, bw * 0.6), 2 * h);
  }
}
new ResizeObserver(() => cards.forEach(drawCard)).observe($('#cards'));
matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => cards.forEach(drawCard));

const exBytes = new Map();
async function exampleBytes(ex) {
  if (!exBytes.has(ex.id)) exBytes.set(ex.id, await fetchBytes(new URL(ex.file, DATA).href, (r, t) => panel.set?.('example', t ? r / t : 0)));
  return exBytes.get(ex.id);
}

const trackCap = (r, nPlan) => (r.id === 'phys' ? 2 * meta.K - 1 + meta.stride * meta.hop * nPlan : meta.K + meta.hop * nPlan);
function resetTracks(nPlan) {
  for (const r of roles) {
    r.track.reset(trackCap(r, nPlan));
    r.done = false; r.stats = null; r.fellAt = -1;
    r.tEl.textContent = r.on ? '—' : 'off';
    r.tEl.classList.remove('fell');
    r.actor.prints.clear();
  }
}

/** generate `ex` with the current seed in the shown characters' workers; frames stream in (the history first) */
function start(ex, bytes) {
  gen++;
  generating = true;
  currentBytes = bytes;
  resetTracks(ex.nPlan);
  player.setBuffered(0);
  for (const r of shown()) if (r.ready) r.worker.postMessage(ex.user ? { type: 'generate', gen, example: ex.example, seed } : { type: 'generate', gen, bytes: bytes.slice(), layout: ex.layout, seed });
}

/** an example's speech from the cache as a blob URL, so playback requests nothing; the
 * user's own audio is a blob already */
const audioBlobs = new Map();
function audioOf(ex) {
  if (ex.user) return Promise.resolve(ex.audioUrl);
  if (!audioBlobs.has(ex.id)) audioBlobs.set(ex.id, fetchBytes(ex.audioUrl).then((b) => URL.createObjectURL(new Blob([b], { type: 'audio/mpeg' }))));
  return audioBlobs.get(ex.id);
}

/** a new example: its speech in the player (paused at 0: no autoplay) and its generation started at once */
async function select(ex) {
  current = ex;
  for (const c of cards) { c.b.setAttribute('aria-pressed', String(c.ex === ex)); drawCard(c); }
  const [bytes, audio] = await Promise.all([ex.user ? null : exampleBytes(ex), audioOf(ex)]);
  if (current !== ex) return;
  player.load({ duration: ex.seconds, audio, spans: [{ from: 0, to: meta.seed_sec, color: 'var(--role-ref)', title: ex.user ? 'recorded history (a BEAT2 take\'s start)' : 'recorded history' }] });
  $('#clip-info').textContent = ex.label;
  start(ex, bytes);
}

/** another noise sample of the same example: playback keeps its state and restarts from 0 */
async function reroll() {
  if (!current) return;
  seed = (seed + 1) % 1000;
  $('#seed').textContent = String(seed);
  const bytes = current.user ? null : await exampleBytes(current);
  player.seek(0);
  start(current, bytes);
}
$('#reroll').onclick = (e) => { e.currentTarget.blur(); reroll(); };

// ready to play: the play button is emphasised and a hint names the keys until the first play
const hint = el('div', { class: 'ov hint', text: 'Ready: press ▶ or Space to play with sound' });
view.append(hint);
player.btn.classList.add('ready');
function markPlayed() {
  if (played || !player.playing) return;
  played = true;
  hint.hidden = true;
  player.btn.classList.remove('ready');
}

// ------------------------------------------------------------------------------------------------ the user's audio
// Decoded by WebAudio (mono, 16 kHz), HuBERT + prosody in hubert.mjs (lazy: 136 MB, WebGPU else WebAssembly), then
// generated like an example from a calm neutral take's start (meta.upload.seed_example). Nothing leaves the browser.
const drop = $('#drop'), dropText = $('#drop-text'), fileIn = $('#drop input');
let hubert = null, nUser = 0, busy = false;
const setDrop = (text) => { dropText.textContent = text; };
function hubertWorker() {
  if (hubert) return hubert;
  const w = new Worker(new URL('./hubert.mjs', import.meta.url), { type: 'module' });
  const pending = new Map();
  hubert = new Promise((resolve, reject) => {
    w.onmessage = (e) => {
      const m = e.data;
      if (m.type === 'progress' && m.stage === 'download') setDrop(`Loading the speech model (HuBERT): ${(m.got / 1e6).toFixed(0)} / ${((m.total || meta.sizes.hubert) / 1e6).toFixed(0)} MB`);
      else if (m.type === 'progress' && m.stage === 'session') setDrop(`Starting the speech model (${m.ep === 'webgpu' ? 'WebGPU' : 'WebAssembly'})…`);
      else if (m.type === 'progress' && m.stage === 'extract') setDrop(`Listening: chunk ${m.done} / ${m.total}…`);
      else if (m.type === 'ready') resolve({ ep: m.ep, extract: (wav, nFrames) => new Promise((res, rej) => {
        const id = Math.random();
        pending.set(id, { res, rej });
        w.postMessage({ type: 'extract', id, wav, nFrames, mean: Float64Array.from(meta.audio_mean), std: Float64Array.from(meta.audio_std) }, [wav.buffer]);
      }) });
      else if (m.type === 'rows') { pending.get(m.id)?.res(m); pending.delete(m.id); }
      else if (m.type === 'error') { for (const p of pending.values()) p.rej(new Error(m.message)); pending.clear(); reject(new Error(m.message)); }
    };
    w.postMessage({ type: 'load', url: new URL(meta.files.hubert, DATA).href, ep: QS.get('hubert') || 'webgpu' });
  });
  return hubert;
}

/** any audio file -> 16 kHz mono (WebAudio's decoder and resampler), cut to max_sec */
async function decode16k(blob, maxSec = Infinity) {
  const ab = await new OfflineAudioContext(1, 1, SR).decodeAudioData(await blob.arrayBuffer());
  const n = Math.min(ab.length, Math.round(maxSec * SR)), wav = new Float32Array(n);
  for (let c = 0; c < ab.numberOfChannels; c++) { const d = ab.getChannelData(c); for (let i = 0; i < n; i++) wav[i] += d[i] / ab.numberOfChannels; }
  return { wav, cut: ab.length > n, seconds: ab.length / SR };
}

async function addUserClip(file) {
  if (busy) return null;
  busy = true;
  drop.classList.add('busy');
  try {
    setDrop(`Decoding ${file.name}…`);
    const { wav, cut, seconds } = await decode16k(file, meta.upload.max_sec);
    const nFrames = Math.floor((wav.length / SR) * 30);
    if (nFrames < meta.K + 10 * meta.hop) throw new Error('the clip is shorter than 1.5 s');
    const env = envelope(wav);
    const hw = await hubertWorker();
    setDrop('Listening…');
    const r = await hw.extract(wav, nFrames);
    const seedEx = meta.examples.find((e) => e.id === meta.upload.seed_example);
    const example = userExample(decodeExample(await exampleBytes(seedEx), seedEx.layout), r.rows, nFrames, meta);
    const secs = (meta.K + meta.hop * example.nPlan) / 30;
    const ex = { id: `yours-${++nUser}`, user: true, name: file.name, envelope: env, audioUrl: URL.createObjectURL(file), example, nPlan: example.nPlan,
      seconds: secs, label: `yours · ${secs.toFixed(0)} s${cut ? ` (cut from ${seconds.toFixed(0)} s)` : ''}`, featMs: r.ms, netMs: r.netMs, ep: r.ep };
    makeCard(ex, true);
    setDrop(`${file.name}: ${secs.toFixed(1)} s${cut ? ' (cut to 60 s)' : ''}, listened in ${(r.ms / 1000).toFixed(1)} s (${r.ep === 'webgpu' ? 'WebGPU' : 'WebAssembly'}). Add another…`);
    await select(ex);
    return { id: ex.id, nFrames, nPlan: ex.nPlan, seconds: secs, featMs: r.ms, netMs: r.netMs, ep: r.ep, cut };
  } catch (err) {
    console.error(err);
    setDrop(`Could not use ${file.name}: ${err.message}`);
    return null;
  } finally {
    busy = false;
    drop.classList.remove('busy');
  }
}
fileIn.addEventListener('change', () => { if (fileIn.files[0]) addUserClip(fileIn.files[0]); fileIn.value = ''; });
drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
drop.addEventListener('dragleave', () => drop.classList.remove('over'));
drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); const f = e.dataTransfer.files[0]; if (f) addUserClip(f); });
// or record it: the take goes the same way as a dropped file
drop.after(el('div', { class: 'recrow' }, recordButton({ maxSeconds: meta.upload.max_sec, minSeconds: 2, onFile: addUserClip, onState: setDrop })));

// ------------------------------------------------------------------------------------------------ drawing
const FALL = cssVar('--role-fall');
stage.onFrame = () => {
  markPlayed();
  const t = player.t;
  for (const r of roles) {
    const f = r.track.sample(t);
    if (f === null) { r.actor.object.visible = false; continue; }
    r.actor.object.visible = true;
    r.actor.pose(r.track.pose, 0, r.track.hand, 0);
    const fell = !!f;
    if (fell !== r.fell) { r.fell = fell; r.actor.setColor(fell ? FALL : cssVar(r.color)); }
    // footprints: every frame of this character the playhead has passed (at its own rate), born at its own time
    const tr = r.track;
    if (r.on && tr.frames) r.actor.prints.play(tr.P, Math.min(tr.n - 1, Math.floor(t * tr.fps + 1e-6)), 7 * nb, tr.fps);
    r.actor.prints.at(t);
  }
};

await workersReady;
panel.done('workers', `${roles[0].threads} thread${roles[0].threads > 1 ? 's' : ''} per character`);
await select(meta.examples[0]); // generating from here on
panel.done('example');
panel.close();

// the page's state, for tests
window.__gesture = () => ({
  ready: shown().every((r) => r.ready), gen, generating, shown: shown().map((r) => r.id), example: current?.id, t: player.t, playing: player.playing, buffered: player.buffered,
  isolated: self.crossOriginIsolated, threads: roles.map((r) => r.threads),
  roles: Object.fromEntries(roles.map((r) => [r.id, { frames: r.track.frames, seconds: r.track.seconds, done: r.done, fellAt: r.fellAt ?? -1, stats: r.stats }])),
});
