// Music to dance, the page: pick a held-out Motorica take (left: the six whose song the dataset ships), a style and a
// seed; Generate runs G (the LDA network fine-tuned through physics) live on WebGPU or takes a precomputed plan, the
// worker has pi perform it in MuJoCo, and the viewer plays, left to right, LDA (the official network trained without
// physics, precomputed; a switch), Ours (G only) (a switch, off at first) and Ours (G + π, physics) against the music
// (the audio is the clock). Footprints (shared/prints.mjs): the dance skate rule (Geno's toe joints below 4.3 cm, as
// loco), stamped from the 60 Hz frames as the playhead passes them. Your music: a file dropped on the upload zone is
// decoded, resampled and analysed in the browser (upload.mjs, audio.mjs: the three channels LDA reads, as madmom
// computed Motorica's), becomes the "yours" card with a 21.3 s window to choose, and dances live (no precomputed plan,
// no baseline). Query: ?ep=wasm (live G on the CPU, slow: for benchmarks), ?show=kin (G only on),
// ?upload=<url>[&ustart=<s>] (load that file as an upload), ?seed=<n>, ?style=<gXX>, ?tpause=<s> (pause there): for
// tests.

import { chrome, $, el, loadingPanel, tabs, slider, roleSwitch, cssVar, displayOptions, paperLink } from '../shared/page.mjs';
import { prefetch } from '../shared/prefetch.mjs';
import { recordButton } from '../shared/record.mjs';
import { MOBILE } from '../shared/runtime.mjs';
import { Stage } from '../shared/stage.mjs';
import { loadRig, lerpFrame } from '../shared/rig.mjs';
import { SKATE } from '../shared/prints.mjs';
import { Player } from '../shared/player.mjs';
import { fetchBytes, f32 } from '../shared/fetch.mjs';
import { decode, analyse, wavWindow } from './upload.mjs';
import { peaks, livelyStart, FPS } from './audio.mjs';

chrome({ task: 'dance' });
await prefetch(); // this tab's files, once
const Q = new URLSearchParams(location.search);
const DATA = new URL('./data/', location.href).href;
const DEFAULT_SONG = 'lala'; // the page opens on this example (Hip-hop), else the first one
const ROLE = { phys: cssVar('--role-phys'), kin: cssVar('--role-kin'), base: cssVar('--role-base'), fall: cssVar('--role-fall') };
const view = $('#view');
const stage = new Stage(view);
const panel = loadingPanel(view, 'Loading', [['rig', 'Character'], ['runtime', 'MuJoCo + ORT'], ['models', 'π + physics']]);
const player = new Player(view, { onTime: (t) => show(t) });
const ovDl = el('dl');
// top left, under the column titles: the sky is empty, the floor is where the feet are
const ov = el('div', { class: 'ov tl', hidden: true, style: { top: 'calc(var(--s3) + 28px)' } }, el('div', { class: 'label', text: 'Run' }), ovDl);
// browsers allow sound only after a user gesture: the opening dance waits for the play press (button highlighted)
const hint = el('div', { class: 'playhint', hidden: true, text: 'press ▶ or Space to play with the music' });
view.append(ov, hint);

const rig = await loadRig('../shared/assets/geno/geno.json', (r, t) => panel.set('rig', t ? r / t : 0, `${(r / 1e6).toFixed(2)} MB`));
panel.done('rig');
const actors = { phys: rig.actor({ color: ROLE.phys }), kin: rig.actor({ color: ROLE.kin }), base: rig.actor({ color: ROLE.base }) };
for (const a of Object.values(actors)) a.setFootprints(SKATE.dance);
// an actor shows only once it has a pose: unposed bones are identity matrices, which skin the mesh into a heap at the
// origin (the characters "lying on the floor" while the first result is still being computed)
for (const a of Object.values(actors)) a.object.visible = false;
const W = 7 * rig.driveBodies.length;
// display options (shared): mesh / skeleton / ragdoll / follow / footprints, bottom left above the timeline
const disp = displayOptions('dance', { onChange: (v) => applyDisplay(v) });
view.append(disp);
function applyDisplay(v) {
  for (const a of Object.values(actors)) a.setDisplay(v);
  stage.mode = v.follow ? 'follow' : 'fixed';
}
applyDisplay(disp.values);

const S = {
  meta: null, clip: 0, style: null, seed: 0, mode: 'pre', baseline: !MOBILE, /* phones: only ours with physics at first, the baseline a switch */ kin: !!Q.get('show')?.split(',').includes('kin'), webgpu: false, gReady: false, gMs: null, ep: Q.get('ep') || 'auto',
  gen: null, // {id, frames {phys, kin, base}, have, steps, fellAt, source, genMs, simMs, stepMs[]}
  pending: null, clipData: new Map(), ready: false,
  upload: null, // {name, sig48, seconds, music (n, 3) at 60 fps, n, start (60 fps frame), ms, clip}
};
const UP = 'up';
/** phones: ask the worker for G before its first live use (it ignores the request once G is there or on its way) */
const needG = () => { if (MOBILE && S.webgpu) worker.postMessage({ type: 'loadG', ep: 'webgpu' }); };
const clipOf = (id) => (id === UP ? S.upload?.clip : S.meta.clips.find((x) => x.id === id));
const hasBase = () => S.baseline && S.clip !== UP;

// the columns, left to right: LDA (the baseline, when shown and the take has its plans), Ours (G only) (when switched
// on), Ours (G + π, physics)
const TITLE = { base: 'LDA', kin: 'Ours (G only)', phys: 'Ours (G + π, physics)' };
const shownKeys = () => ['base', 'kin', 'phys'].filter((k) => (k === 'base' ? hasBase() : k === 'kin' ? S.kin : true));
function setColumns() {
  const keys = shownKeys();
  for (const a of Object.values(actors)) stage.remove(a.object);
  stage.setColumns(keys.map((k) => ({ title: TITLE[k], color: ROLE[k], paper: k === 'base' ? TITLE.base : null })));
  keys.forEach((k, i) => { stage.add(actors[k].object, i); stage.follow(i, actors[k].root); });
}
setColumns();

// ------------------------------------------------------------------ worker
const worker = new Worker(new URL('./worker.mjs', import.meta.url), { type: 'module' });
worker.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'progress') panel.set(m.key, m.frac, m.text);
  else if (m.type === 'ready') onReady(m);
  else if (m.type === 'gload') { setGBar(m.frac); $('#g-aside').textContent = `G ${m.text}`; }
  else if (m.type === 'gready') onGReady(m);
  else if (m.type === 'gstep') onGStep(m);
  else if (m.type === 'plan') onPlan(m);
  else if (m.type === 'frames') onFrames(m);
  else if (m.type === 'done') onDone(m);
  else if (m.type === 'error') { panel.fail(m.message); $('#status').textContent = m.message; console.error(m.message); }
};
worker.postMessage({ type: 'load', base: DATA, bodies: Array.from(rig.driveBodies), ep: S.ep });

function onReady(m) {
  if (m.geoms) { for (const a of Object.values(actors)) a.setRagdoll(m.geoms); applyDisplay(disp.values); }
  S.meta = m.meta;
  S.webgpu = m.webgpu;
  S.info = m;
  panel.done('runtime');
  panel.done('models');
  panel.close();
  S.ready = true;
  const live = m.webgpu || S.ep === 'wasm';
  // phones open on the precomputed dances and load G (131 MB) only on the first live use (worker: loadG)
  S.mode = live && !MOBILE ? 'live' : 'pre';
  $('#g-aside').textContent = live ? (MOBILE ? 'G loads when you first generate live' : m.webgpu ? 'WebGPU · loading G' : 'WASM · loading G') : 'no WebGPU: precomputed plans';
  buildControls(live);
  selectClip((examples().find((c) => c.song === DEFAULT_SONG) ?? examples()[0]).id, false);
  generate('pre', false); // a dance ready to play at once: the default example's precomputed plan, waiting for the play press
  if (Q.get('upload')) fetch(Q.get('upload')).then((r) => r.blob()).then((b) => onFile(Object.assign(b, { name: decodeURIComponent(Q.get('upload').split('/').pop()) }), Number(Q.get('ustart'))));
}

function onGReady(m) {
  S.gReady = true;
  S.gMs = m.ms;
  setGBar(0);
  $('#g-aside').textContent = `${m.ep === 'webgpu' ? 'WebGPU' : 'WASM'} · ${m.ms.toFixed(0)} ms / step`;
  updateNote();
}

// ------------------------------------------------------------------ controls
// the examples: held-out takes whose song the dataset ships
const examples = () => S.meta.clips;
let styleTabs, modeTabs, seedRow, genCount = 0;
function buildControls(live) {
  const meta = S.meta;
  const grid = $('#cards');
  for (const c of examples()) {
    const cv = el('canvas', { width: 160, height: 160 });
    const card = el('button', { class: 'card', 'data-id': c.id, 'aria-pressed': 'false', title: c.take, onclick: () => { selectClip(c.id, true); } },
      cv, el('span', { class: 'dur', text: '20 s' }),
      el('span', { class: 'cap' }, el('b', { text: c.style_name }), el('span', { text: c.song || c.take.split('_').slice(-2).join(' ') })));
    grid.append(card);
    clipData(c).then((d) => drawCard(cv, d));
  }
  styleTabs = tabs(meta.styles.map((s, i) => ({ id: s, text: meta.style_names[i] })), examples()[0].style, (id) => { S.style = id; updateNote(); });
  $('#styles').append(styleTabs);
  const modes = [{ id: 'live', text: S.ep === 'wasm' ? 'Live (WASM, slow)' : 'Live (WebGPU)', disabled: !live }, { id: 'pre', text: 'Precomputed' }];
  modeTabs = tabs(modes, S.mode, (id) => { S.mode = id; if (id === 'live') needG(); updateNote(); });
  $('#gmode').append(modeTabs);
  S.seed = Number(Q.get('seed')) || 0;
  seedRow = slider('Seed', { min: 0, max: 99, step: 1, value: S.seed }, (v) => { S.seed = v; updateNote(); });
  $('#seed').append(seedRow);
  const sw = roleSwitch(paperLink(TITLE.base), ROLE.base, S.baseline, (on) => { S.baseline = on; setColumns(); show(player.t); });
  const swKin = roleSwitch(TITLE.kin, ROLE.kin, S.kin, (on) => { S.kin = on; if (!on) actors.kin.prints.clear(); setColumns(); show(player.t); stage.snap(); });
  setupUpload(live);
  $('#base-switch').append(sw, swKin);
  $('#generate').disabled = false;
  $('#generate').onclick = () => generate(S.mode, true);
  updateNote();
}

function selectClip(id, user) {
  const was = S.clip;
  S.clip = id;
  const c = clipOf(id);
  for (const b of $('#cards').children) b.setAttribute('aria-pressed', String(b.dataset.id === String(id)));
  $('#window-section').hidden = id !== UP;
  if (id === UP) {
    // your music: G dances to it live (Generate); the style is yours to pick (Hip-hop to start)
    if (was !== UP) S.style = Q.get('style') || (S.style && S.style !== clipOf(was)?.style ? S.style : 'gLH');
    styleTabs?.select(S.style);
    $('#style-aside').textContent = 'pick one';
    if ((was === UP) !== (id === UP)) setColumns();
    updateNote();
    return;
  }
  S.style = c.style;
  styleTabs?.select(c.style);
  $('#style-aside').textContent = `take's own: ${S.meta.style_names[S.meta.styles.indexOf(c.style)]}`;
  if (was === UP) setColumns();
  updateNote();
  // an example card shows its precomputed dance at once and plays it (the click is the gesture sound needs); a live G
  // run with the chosen style and seed is the Generate button's
  if (user) generate('pre', true);
}

function updateNote() {
  if (!S.meta) return;
  const c = clipOf(S.clip), n = S.meta.draw_noise_seeds.length;
  let t;
  if (S.clip === UP) {
    const live = S.webgpu || S.ep === 'wasm';
    t = `Generate: G dances to your window live${live ? (S.gReady ? `, ~${((S.gMs * S.meta.n_noise) / 1000).toFixed(0)} s here` : ' (G is downloading, 131 MB once)') : ' on the CPU (no WebGPU here): about 75 s, plus a 131 MB download once'}. No precomputed plan, no LDA.`;
    for (const b of styleTabs.children) b.disabled = false;
  } else if (S.mode === 'live') {
    t = (S.gReady ? `Generate: G makes a new dance live, ${S.meta.T} frames (21.3 s) in ${S.meta.n_noise} denoising steps, ~${((S.gMs * S.meta.n_noise) / 1000).toFixed(0)} s here.`
      : 'G is downloading (131 MB, once); Generate waits for it.') + ' A card shows its precomputed dance at once.';
    for (const b of styleTabs.children) b.disabled = false;
  } else {
    t = `A plan G made offline for this take (${n} draws; seed ${S.seed} → draw ${S.seed % n}), always in the take's own style.`;
    styleTabs.select(c.style);
    S.style = c.style;
    for (const b of styleTabs.children) b.disabled = b.dataset.id !== c.style;
  }
  $('#g-note').textContent = t;
}

const setGBar = (f) => { $('#gbar > i').style.width = `${Math.round(100 * Math.max(0, Math.min(1, f)))}%`; };

async function clipData(c) {
  if (!S.clipData.has(c.id)) S.clipData.set(c.id, fetchBytes(DATA + c.clip).then((b) => { const a = f32(b), T = S.meta.T; return { music: a.subarray(0, 3 * T), beats: a.subarray(3 * T, 4 * T) }; }));
  return S.clipData.get(c.id);
}

function drawCard(cv, d) {
  const g = cv.getContext('2d'), w = cv.width, h = cv.height, T = S.meta.T, flux = Array.from({ length: T }, (_, t) => d.music[3 * t + 1]);
  const hi = [...flux].sort((a, b) => a - b)[Math.floor(0.99 * T)] || 1;
  g.fillStyle = cssVar('--tile');
  g.fillRect(0, 0, w, h);
  const base = h * 0.72;
  g.fillStyle = cssVar('--rule-strong');
  g.beginPath();
  g.moveTo(0, base);
  for (let t = 0; t < T; t++) g.lineTo((t / (T - 1)) * w, base - Math.min(1, flux[t] / hi) * h * 0.5);
  g.lineTo(w, base);
  g.fill();
  g.fillStyle = cssVar('--ink');
  for (let t = 0; t < T; t++) if (d.beats[t] > 0.5) g.fillRect((t / (T - 1)) * w, base + 6, 1, 8);
}

/** an example's song from the cache as a blob URL, so
 * playback requests nothing */
const songs = new Map();
function audioUrl(c) {
  if (!songs.has(c.id)) songs.set(c.id, fetchBytes(DATA + c.audio).then((b) => URL.createObjectURL(new Blob([b], { type: 'audio/mpeg' }))));
  return songs.get(c.id);
}

// ------------------------------------------------------------------ a generation
function generate(mode, autoplay) {
  if (!S.meta) return;
  const c = clipOf(S.clip), up = S.clip === UP;
  if (up && !S.upload?.music) return;
  if (up) { mode = 'live'; if (!S.webgpu && S.ep !== 'wasm') worker.postMessage({ type: 'loadG', ep: 'wasm' }); }
  if (mode === 'live') needG();
  player.pause();
  attn(false);
  for (const a of Object.values(actors)) a.prints.clear();
  S.gen = { id: ++genCount, running: true, mode, clip: c, have: 0, steps: S.meta.steps, fellAt: -1, stepMs: [], t0: performance.now(), autoplay, frames: null };
  S.pending = S.gen;
  $('#generate').textContent = mode === 'live' ? 'Generating…' : 'Loading plan…';
  setGBar(0);
  const music = up ? uploadWindow() : null;
  if (up) S.gen.window = { start: S.upload.start, beats: music.beats };
  worker.postMessage({ type: 'generate', id: S.gen.id, clip: up ? null : c.id, style: S.style, seed: S.seed, mode, baseline: hasBase(), music: music?.music ?? null });
  renderOv();
}

function onGStep(m) {
  const g = S.gen;
  if (!g || g.id !== m.id) return;
  g.stepMs.push(m.ms);
  const n = S.meta.n_noise, done = m.i + 1, mean = g.stepMs.reduce((a, b) => a + b, 0) / g.stepMs.length;
  setGBar(done / n);
  $('#g-note').textContent = `G · step ${done} / ${n} · ${m.ms.toFixed(0)} ms (mean ${mean.toFixed(0)}) · ${((mean * (n - done)) / 1000).toFixed(0)} s left`;
  renderOv();
}

async function onPlan(m) {
  const g = S.gen;
  if (!g || g.id !== m.id) return;
  g.source = m.source;
  g.genMs = m.ms;
  const N = S.meta.steps + 1;
  g.frames = { phys: new Float32Array(N * W), kin: new Float32Array(N * W), base: m.baseline ? new Float32Array(N * W) : null };
  const d = g.clip.id === UP ? { beats: g.window.beats } : await clipData(g.clip);
  const marks = [];
  for (let t = 0; t < S.meta.T; t++) if (d.beats[t] > 0.5 && t / 30 < S.meta.steps / 60) marks.push({ t: t / 30, color: 'var(--rule-strong)' });
  const url = g.clip.id === UP ? wavWindow(S.upload.sig48, 48000, g.window.start / FPS, S.meta.steps / 60 + 0.5) : await audioUrl(g.clip);
  if (S.gen !== g) return;
  player.load({ duration: S.meta.steps / 60, audio: url, marks });
  if (g.have) { player.setBuffered(g.running ? (g.have - 1) / 60 : player.duration); show(0); if (!g.autoplay) attn(true); }
  setGBar(0);
  $('#generate').textContent = 'Simulating…';
  updateNote();
  renderOv();
}

function onFrames(m) {
  const g = S.gen;
  if (!g || g.id !== m.id || !g.frames) return;
  g.frames.phys.set(m.phys, m.from * W);
  g.frames.kin.set(m.kin, m.from * W);
  if (m.base && g.frames.base) g.frames.base.set(m.base, m.from * W);
  const first = g.have === 0;
  g.have = m.from + m.phys.length / W;
  player.setBuffered((g.have - 1) / 60);
  if (first) {
    show(0);
    stage.snap();
    if (!g.autoplay && player.duration) attn(true);
  }
  if (g.autoplay && !player.playing && player.t === 0 && g.have > 30 && player.duration) player.play();
}

function onDone(m) {
  const g = S.gen;
  if (!g || g.id !== m.id) return;
  g.running = false;
  g.fellAt = m.fellAt;
  g.simMs = m.simMs;
  player.setBuffered(player.duration);
  $('#generate').textContent = 'Generate';
  renderOv();
  show(player.t);
}

function renderOv() {
  const g = S.gen;
  if (!g) return;
  ov.hidden = false;
  const rows = [];
  const src = g.source;
  const song = g.clip.song.length > 16 ? g.clip.song.slice(0, 15) + '…' : g.clip.song;
  rows.push(['take', `${g.clip.style_name}${song ? ' · ' + song : ''}`]);
  if (src) rows.push(['G', src.kind === 'live' ? `live · ${src.ep} · seed ${src.seed}` : `precomputed · draw ${src.draw}`]);
  if (g.window) rows.push(['window', `${fmtS(g.window.start / FPS)} – ${fmtS(g.window.start / FPS + S.meta.T / 30)}`]);
  if (src?.kind === 'live') rows.push(['G style', S.meta.style_names[S.meta.styles.indexOf(src.style)]]);
  if (g.stepMs.length) rows.push(['G steps', `${g.stepMs.length} × ${(g.stepMs.reduce((a, b) => a + b, 0) / g.stepMs.length).toFixed(0)} ms`]);
  if (g.genMs != null && src?.kind === 'live') rows.push(['G time', `${(g.genMs / 1000).toFixed(1)} s`]);
  if (g.simMs != null) rows.push(['physics', `${S.meta.steps} steps · ${(g.simMs / 1000).toFixed(1)} s`]);
  else if (g.frames) rows.push(['physics', `${Math.max(0, g.have - 1)} / ${S.meta.steps}`]);
  if (!g.running) rows.push(['fall', g.fellAt >= 0 ? `at ${(g.fellAt / 60).toFixed(1)} s` : 'none']);
  ovDl.replaceChildren(...rows.flatMap(([k, v]) => [el('dt', { text: k }), el('dd', { text: v })]));
}

// ------------------------------------------------------------------ your music
const fmtS = (x) => `${Math.floor(x / 60)}:${String(Math.floor(x % 60)).padStart(2, '0')}`;
let windowSlider = null;
function setupUpload(live) {
  const drop = $('#drop'), input = $('#file');
  drop.addEventListener('dragover', (e) => { e.preventDefault(); drop.classList.add('over'); });
  drop.addEventListener('dragleave', () => drop.classList.remove('over'));
  drop.addEventListener('drop', (e) => { e.preventDefault(); drop.classList.remove('over'); const f = e.dataTransfer.files?.[0]; if (f) onFile(f); });
  drop.addEventListener('keydown', (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); input.click(); } });
  input.addEventListener('change', () => { if (input.files[0]) onFile(input.files[0]); input.value = ''; });
  // or record it: the take goes the same way as a dropped file
  const minRec = Math.ceil((2 * S.meta.T - 1) / FPS + 0.5);
  drop.after(el('div', { class: 'recrow' }, recordButton({ maxSeconds: 60, minSeconds: minRec, music: true, onFile: (f) => onFile(f), onState: (t) => { $('#drop-text').textContent = t; } })));
  windowSlider = slider('Start', { min: 0, max: 1, step: 0.1, value: 0, fmt: (v) => fmtS(v) }, (v) => { S.upload.start = Math.round(v * FPS); drawTrack(); });
  $('#window-slider').append(windowSlider);
  $('#track').addEventListener('pointerdown', (e) => {
    if (!S.upload) return;
    const r = e.currentTarget.getBoundingClientRect(), len = 2 * S.meta.T - 1, max = S.upload.n - len;
    const s = Math.max(0, Math.min(max, Math.round(((e.clientX - r.left) / r.width) * S.upload.n - len / 2)));
    S.upload.start = s;
    windowSlider.set(s / FPS);
    drawTrack();
  });
}

/** a dropped / chosen file: decode + resample (main thread), features (worker), the "yours" card and its window */
async function onFile(file, ustart) {
  const drop = $('#drop'), text = $('#drop-text'), t0 = performance.now();
  drop.classList.add('busy');
  try {
    text.textContent = `decoding ${file.name}…`;
    const { sig48, sig44, seconds } = await decode(file);
    const len = 2 * S.meta.T - 1;
    if (sig48.length / 48000 < len / FPS + 0.5) throw new Error(`${file.name}: ${seconds.toFixed(1)} s; G needs at least ${(len / FPS + 0.5).toFixed(1)} s`);
    const tDec = performance.now() - t0;
    const f = await analyse(DATA, sig48, sig44, (frac, what) => { text.textContent = `analysing ${file.name}: ${what} ${Math.round(100 * frac)} %`; });
    const start = Number.isFinite(ustart) && ustart > 0 ? Math.min(Math.round(ustart * FPS), f.n - len) : livelyStart(f.music, f.n, len);
    const clip = { id: UP, style: null, style_name: 'Yours', song: file.name.replace(/\.[^.]+$/, ''), take: file.name, audio: true };
    S.upload = { name: file.name, sig48, seconds, music: f.music, n: f.n, start, ms: { decode: tDec, features: f.ms }, clip };
    text.textContent = `${file.name} · ${fmtS(seconds)} · analysed in ${((performance.now() - t0) / 1000).toFixed(1)} s · drop another to replace`;
    yoursCard();
    windowSlider.input.max = String((f.n - len) / FPS);
    windowSlider.set(start / FPS);
    $('#window-aside').textContent = `21.3 s of ${fmtS(seconds)} · click the track or drag`;
    selectClip(UP, true);
    drawTrack();
  } catch (err) {
    text.textContent = String(err.message || err);
    console.warn(err);
  } finally {
    drop.classList.remove('busy');
  }
}

function yoursCard() {
  const grid = $('#cards');
  grid.querySelector('.card.yours')?.remove();
  const cv = el('canvas', { width: 160, height: 160 }), u = S.upload;
  const card = el('button', { class: 'card yours', 'data-id': UP, 'aria-pressed': 'false', title: u.name, onclick: () => selectClip(UP, true) },
    cv, el('span', { class: 'badge', text: 'yours' }), el('span', { class: 'dur', text: fmtS(u.seconds) }),
    el('span', { class: 'cap' }, el('b', { text: 'Yours' }), el('span', { text: u.clip.song })));
  grid.prepend(card);
  const T = S.meta.T, step = Math.max(1, Math.floor(u.n / T)), music = new Float32Array(3 * T), beats = new Float32Array(T);
  for (let k = 0; k < T; k++) { const t = Math.min(u.n - 1, k * step); for (let c = 0; c < 3; c++) music[3 * k + c] = u.music[3 * t + c]; }
  for (const p of peaks(u.music.filter((_, i) => i % 3 === 2), u.n)) beats[Math.min(T - 1, Math.floor(p / step))] = 1;
  drawCard(cv, { music, beats });
}

/** the window's LDA input: 640 frames at 30 fps = every other 60 fps frame from the start; beats for the timeline */
function uploadWindow() {
  const u = S.upload, T = S.meta.T, music = new Float32Array(3 * T), beats = new Float32Array(T);
  const act = new Float32Array(2 * T);
  for (let k = 0; k < 2 * T; k++) act[k] = u.music[3 * Math.min(u.n - 1, u.start + k) + 2];
  for (const p of peaks(act, 2 * T)) beats[Math.floor(p / 2)] = 1;
  for (let k = 0; k < T; k++) for (let c = 0; c < 3; c++) music[3 * k + c] = u.music[3 * Math.min(u.n - 1, u.start + 2 * k) + c];
  return { music, beats };
}

/** the whole track's spectral flux with the chosen window highlighted */
function drawTrack() {
  const cv = $('#track'), u = S.upload;
  if (!u) return;
  const w = (cv.width = Math.round(cv.clientWidth * devicePixelRatio)), h = (cv.height = Math.round(48 * devicePixelRatio)), g = cv.getContext('2d');
  const len = 2 * S.meta.T - 1, cols = w, per = u.n / cols, flux = new Float32Array(cols);
  for (let x = 0; x < cols; x++) { let m = 0; for (let t = Math.floor(x * per); t < Math.min(u.n, Math.floor((x + 1) * per)); t++) m = Math.max(m, u.music[3 * t + 1]); flux[x] = m; }
  const hi = [...flux].sort((a, b) => a - b)[Math.floor(0.98 * cols)] || 1;
  g.fillStyle = cssVar('--tile');
  g.fillRect(0, 0, w, h);
  const x0 = (u.start / u.n) * w, x1 = ((u.start + len) / u.n) * w;
  g.fillStyle = cssVar('--hover');
  g.fillRect(x0, 0, x1 - x0, h);
  for (let x = 0; x < cols; x++) {
    const v = Math.min(1, flux[x] / hi) * (h - 4);
    g.fillStyle = x >= x0 && x <= x1 ? cssVar('--ink') : cssVar('--rule-strong');
    g.fillRect(x, h - 2 - v, 1, v);
  }
  g.strokeStyle = cssVar('--ink');
  g.lineWidth = devicePixelRatio;
  g.strokeRect(x0 + 0.5, 0.5, x1 - x0 - 1, h - 1);
}

// ------------------------------------------------------------------ playback
// every display frame poses the characters at the fractional frame t * 60 (positions lerped, rotations nlerped), so
// a 120 Hz display does not show each 60 Hz frame twice while the follow camera glides
const bufs = { phys: new Float32Array(W), kin: new Float32Array(W), base: new Float32Array(W) };
let ovFrame = -1;
const TPAUSE = Number(Q.get('tpause')) || 0;
function show(t) {
  if (player.playing) attn(false);
  if (TPAUSE && player.playing && t >= TPAUSE && S.gen?.mode === 'live' && !S.gen.running) { player.pause(); player.seek(TPAUSE); t = TPAUSE; }
  const g = S.gen;
  if (!g?.frames || !g.have) return; // a new result is on its way: the actors keep the last one's pose (or stay hidden)
  const f = Math.max(0, Math.min(g.have - 1, t * 60)), i = Math.floor(f), j = Math.min(i + 1, g.have - 1), a = f - i;
  for (const k of ['phys', 'kin', 'base']) {
    const on = !!g.frames[k] && (k !== 'base' || hasBase()) && (k !== 'kin' || S.kin);
    actors[k].object.visible = on; // never an unposed (collapsed) actor: no frames, not shown
    if (on) actors[k].pose(lerpFrame(bufs[k], g.frames[k], i * W, g.frames[k], j * W, W / 7, a), 0);
    if (on) actors[k].prints.play(g.frames[k], i, W, 60); // footprints: the 60 Hz frames the playhead passed
    actors[k].prints.at(t);
  }
  const fell = g.fellAt >= 0 && i > g.fellAt;
  actors.phys.setColor(fell ? ROLE.fall : ROLE.phys);
  if (i !== ovFrame && i % 6 === 0) { ovFrame = i; renderOv(); }
}
stage.onFrame = () => show(player.t);

/** the play button's highlight + the one-line hint, while a ready dance waits for the first play press */
function attn(on) {
  player.btn.classList.toggle('attn', on);
  hint.hidden = !on;
}

window.__dance = () => ({
  ready: S.ready, webgpu: S.webgpu, info: S.info && { ep: S.info.ep, adapter: S.info.adapter, threads: S.info.threads, isolated: S.info.isolated, loadMs: S.info.loadMs },
  gReady: S.gReady, gMs: S.gMs,
  gen: S.gen && { mode: S.gen.mode, source: S.gen.source, running: S.gen.running, have: S.gen.have, fellAt: S.gen.fellAt, genMs: S.gen.genMs, simMs: S.gen.simMs,
    stepMsMean: S.gen.stepMs.length ? S.gen.stepMs.reduce((a, b) => a + b, 0) / S.gen.stepMs.length : null, steps: S.gen.stepMs.length },
  player: { t: player.t, playing: player.playing, buffered: player.buffered, duration: player.duration },
  visible: Object.fromEntries(Object.entries(actors).map(([k, a]) => [k, a.object.visible])), hint: !hint.hidden,
  upload: S.upload && { name: S.upload.name, seconds: S.upload.seconds, n: S.upload.n, start: S.upload.start, ms: S.upload.ms }, clip: S.clip,
});
