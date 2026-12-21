// The simulation worker of the terrain page: loads the networks and one of the maps (the map's MuJoCo
// model with the heightfield + the same heights for the networks' lookups), runs the locomotion page's 60 Hz loop
// (session.mjs: controllers -> G every 2 hop steps -> pi in MuJoCo) and posts one frame per display step. G's calls of
// a block go to a pool of G workers (gworker.mjs, one per character); pi runs here. Timing as ../loco/worker.mjs: the
// loop runs up to `lead` control steps ahead of the display clock, a timer posts the frames when they fall due, a loop
// more than MAX_LAG behind drops the debt (slow motion, reported as the real-time factor).

import { fetchBytes, fetchAll, fetchJSON } from '../shared/fetch.mjs';
import { loadRuntime, modelFromMjb, session, posesOfQpos, geomDescription, MOBILE } from '../shared/runtime.mjs';
import { turnFacing, SAMPLES } from '../loco/control.mjs';
import { buildTerrain, buildStart, sessionInfer } from './infer.mjs';
import { normalSource, PAGE_FALL } from './core.mjs';
import { Session, CHARS } from './session.mjs';

const MAX_LAG = 0.25; // s behind the display clock before the debt is dropped
const RATE_WINDOW = 2000; // ms over which the real-time factor is measured
const post = (m, t) => self.postMessage(m, t || []);
let L, ses, mj, meta, bodies, pool, infer, start, rt0, mapName, dir;
// fall: the page's rule (core.PAGE_FALL) or 'evaluation' (?fall=evaluation: the paper's, for comparison); edge: m from the
// map's border at which a character is brought home (only when it is about to leave the map; the reset applies at the
// next block boundary, <= 0.2 s, so at a 3.5 m/s sprint the root stays > 0.3 m inside)
const EDGE_PAGE = 1.0;
const cfg = { lead: 4, paused: false, plan: false, seed: 0, switching: false, show: ['physics'], fall: 'page', edge: EDGE_PAGE };
const input = { keys: {}, pad: null, camYaw: 0, locked: false, facing: null, pace: 1, speeds: null, turn: null, plan: null };
let t0 = 0, computed = 0, shown = 0, loopIdle = false;
const frames = []; // frames built ahead of the display clock: {k, msg, transfer}
const drops = []; // [time, ms of clock dropped]
const stats = { block: [], g: [], step: [], pi: [] };
let blockAcc = 0;

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'load') return load(m).catch((err) => post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) }));
  if (!ses) return;
  if (m.type === 'input') Object.assign(input, m.input);
  else if (m.type === 'lock') { input.locked = !input.locked; input.facing = input.locked ? ses.ctl[0].facing() : null; }
  else if (m.type === 'toggle') ses.request({ toggle: m.md });
  else if (m.type === 'reset') ses.request({ reset: m.where || 'here' });
  else if (m.type === 'pause') { cfg.paused = m.on; if (!m.on) t0 = performance.now() - (shown / 60) * 1000; }
  else if (m.type === 'set') Object.assign(input, m.set);
  else if (m.type === 'plan') cfg.plan = m.on;
  else if (m.type === 'map') switchMap(m.name).catch((err) => post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) }));
};

async function load({ base, map, bodies: b, ep = 'auto', lead, show, fall, edge }) {
  dir = new URL('data/', base).href;
  meta = await fetchJSON(dir + 'meta.json');
  if (lead) cfg.lead = lead;
  if (fall === 'evaluation') cfg.fall = fall;
  if (Number.isFinite(edge) && edge > 0) cfg.edge = edge;
  if (show) cfg.show = show;
  bodies = Int32Array.from(b);
  if (ep === 'auto') ep = (await navigator.gpu?.requestAdapter?.().catch(() => null)) ? 'webgpu' : 'wasm';
  const cores = navigator.hardwareConcurrency || 4, iso = self.crossOriginIsolated;
  const nG = 2, gThreads = iso && !MOBILE ? Math.max(1, Math.floor((cores - 2) / nG)) : 1, piThreads = 1;
  const rtP = loadRuntime({ threads: piThreads, fetchBytes, onProgress: (f, text) => post({ type: 'progress', key: 'runtime', frac: f, text }) });
  mapName = meta.maps.some((x) => x.name === map) ? map : meta.default_map;
  const mp = meta.maps.find((x) => x.name === mapName);
  const files = await fetchAll({ g: dir + meta.files.g, pi: dir + meta.files.pi, start: dir + meta.files.start, model: dir + mp.files.model, heights: dir + mp.files.heights },
    (f, mb, tot) => post({ type: 'progress', key: 'models', frac: f, text: `${mb.toFixed(1)} / ${tot.toFixed(0)} MB` }),
    { ...meta.sizes, model: mp.sizes.model, heights: mp.sizes.heights });
  post({ type: 'progress', key: 'models', frac: 1, text: 'downloaded' });
  rt0 = await rtP;
  mj = rt0.mj;
  post({ type: 'progress', key: 'runtime', frac: 1, text: 'ready' });
  post({ type: 'progress', key: 'start', frac: 0.2, text: 'sessions' });
  start = buildStart(meta, files.start);
  const pi = await session(rt0.ort, files.pi);
  const roles = ['ours', 'ours'];
  pool = new GPool(roles, files.g, { ep, threads: gThreads, meta });
  try { await pool.ready; } catch (err) {
    if (ep !== 'webgpu') throw err;
    console.warn('G on WebGPU failed, falling back to WASM:', err.message);
    pool.close();
    ep = 'wasm';
    pool = new GPool(roles, files.g, { ep, threads: gThreads, meta });
    await pool.ready;
  }
  post({ type: 'progress', key: 'start', frac: 0.8, text: `G workers ready (${ep})` });
  infer = sessionInfer(rt0.ort, meta, { pi });
  infer.sample = (role, f) => pool.sample(role, f);
  const timedPolicy = infer.policy;
  infer.policy = async (o, g, s) => { const a = performance.now(); const r = await timedPolicy(o, g, s); push(stats.pi, performance.now() - a); return r; };
  setMap(mp, files.model, files.heights);
  post({ type: 'ready', available: CHARS, show: ses.show, geoms: geomDescription(L.m, bodies),
    threads: { g: gThreads, pi: piThreads, gWorkers: nG, cores, isolated: iso, ep }, gLoadMs: pool.loadMs, maps: meta.maps.map(mapInfo), ...mapMessage() });
  frames.push(buildFrame(0));
  t0 = performance.now();
  loop();
  pace();
}

const mapInfo = (x) => ({ name: x.name, label: x.label, lo: x.lo, hi: x.hi, tiles: x.tiles, extent: [(x.W - 1) * x.cell, (x.H - 1) * x.cell] });

/** the map's model and grid -> L, a new session at the map's home */
function setMap(mp, modelBytes, heightBytes) {
  const m = modelFromMjb(mj, modelBytes, mp.name);
  const oldL = L, oldSes = ses;
  L = buildTerrain(meta, mj, m, mp, heightBytes);
  const home = homeOf(L.grid, mp.core);
  ses = new Session(L, infer, start, { show: oldSes?.show ?? cfg.show, home, noise: normalSource(cfg.seed, meta.g.J_bank, meta.K + meta.F),
    fallRule: cfg.fall === 'evaluation' ? null : PAGE_FALL, edge: cfg.edge });
  if (oldSes) ses.falls = []; // the HUD counts this map's falls
  if (oldL) { // the old map's MuJoCo objects (WASM heap)
    for (const c of oldSes?.rt.chars ?? []) try { c.data?.delete(); } catch { /* already gone */ }
    try { oldL.dk.delete(); oldL.m.delete(); } catch { /* already gone */ }
  }
  mapName = mp.name;
}

/** the map's message for the page: the grid (a copy, for the mesh) and where home is */
function mapMessage() {
  const g = L.grid;
  return { map: mapName, grid: { h: g.h.slice(), H: g.H, W: g.W, x0: g.x0, y0: g.y0, cell: g.cell }, home: ses.home, core: L.map.core, mapLabel: L.map.label };
}

/** home: the smoothest point near the middle of the original map (the middle tile): candidates on a 1 m lattice
 * over its central half, scored by the height spread over a 2 m disc, plus a pull toward the centre */
function homeOf(g, core) {
  const [x0, y0, x1, y1] = core, cx = (x0 + x1) / 2, cy = (y0 + y1) / 2, hx = (x1 - x0) / 4, hy = (y1 - y0) / 4;
  let best = null;
  for (let x = cx - hx; x <= cx + hx; x += 1) {
    for (let y = cy - hy; y <= cy + hy; y += 1) {
      let lo = Infinity, hi = -Infinity;
      for (let a = 0; a < 16; a++) for (const r of [0.5, 1.0]) {
        const z = g.height(x + r * Math.cos((a * Math.PI) / 8), y + r * Math.sin((a * Math.PI) / 8));
        lo = Math.min(lo, z); hi = Math.max(hi, z);
      }
      const score = (hi - lo) + 0.01 * Math.hypot(x - cx, y - cy);
      if (!best || score < best[0]) best = [score, x, y];
    }
  }
  return [[best[2], best[1]], Math.PI]; // BVH xz = (MuJoCo y, x); facing -Z (BVH) = -x (MuJoCo)
}

async function switchMap(name) {
  const mp = meta.maps.find((x) => x.name === name);
  if (!mp || name === mapName || cfg.switching) return;
  cfg.switching = true;
  post({ type: 'switching', map: name });
  try {
    const files = await fetchAll({ model: dir + mp.files.model, heights: dir + mp.files.heights }, (f, mb, tot) => post({ type: 'progress', key: 'map', frac: f, text: `${mb.toFixed(1)} / ${tot.toFixed(1)} MB` }),
      { model: mp.sizes.model, heights: mp.sizes.heights });
    while (!loopIdle) await sleep(5);
    setMap(mp, files.model, files.heights);
    frames.length = 0;
    computed = shown = 0;
    frames.push(buildFrame(0));
    t0 = performance.now();
    post({ type: 'map', ...mapMessage(), geoms: geomDescription(L.m, bodies) });
  } finally {
    cfg.switching = false;
  }
}

/** the display clock: posts the frame of every display step when it falls due, also while the loop waits for G */
function pace() {
  if (!cfg.paused && !cfg.switching) flush(due());
  setTimeout(pace, Math.max(1, ((due() + 1) / 60) * 1000 - (performance.now() - t0)));
}

const due = () => Math.floor(((performance.now() - t0) / 1000) * 60);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const chan = new MessageChannel();
let woke = null;
chan.port1.onmessage = () => { const w = woke; woke = null; w?.(); };
const yieldTurn = () => new Promise((r) => { woke = r; chan.port2.postMessage(0); });
const push = (arr, x) => { arr.push(x); if (arr.length > 90) arr.shift(); };
const median = (a) => (a.length ? a.slice().sort((x, y) => x - y)[a.length >> 1] : 0);

function flush(d) {
  let f = null;
  while (frames.length && frames[0].k <= d) f = frames.shift();
  if (f) { shown = f.k; post(f.msg, f.transfer); }
}

async function loop() {
  for (;;) {
    if (cfg.paused || cfg.switching) { loopIdle = true; await sleep(20); continue; }
    loopIdle = false;
    let d = due();
    if (d - computed > MAX_LAG * 60) { // drop the debt: slow motion
      const ms = ((d - computed) / 60 - MAX_LAG / 2) * 1000;
      t0 += ms;
      drops.push([performance.now(), ms]);
      d = due();
    }
    flush(d);
    if (computed < d + cfg.lead) {
      const a = performance.now();
      const planned = await tick();
      const ms = performance.now() - a;
      if (planned) { if (blockAcc) push(stats.block, blockAcc); blockAcc = 0; push(stats.g, ses.rt.timing.g_ms); }
      blockAcc += ms;
      push(stats.step, ms);
      computed++;
      frames.push(buildFrame(computed));
      loopIdle = true;
      await yieldTurn();
    } else {
      loopIdle = true;
      await sleep(Math.max(1, ((d + 1) / 60) * 1000 - (performance.now() - t0)));
    }
  }
}

/** one control step under the held input (keys -> stick / gait; Q / E turn and lock the facing) */
async function tick() {
  const k = input.keys, pad = input.pad;
  const stick = pad && (pad.stick[0] || pad.stick[1]) ? pad.stick : [(k.d ? 1 : 0) - (k.a ? 1 : 0), (k.w ? 1 : 0) - (k.s ? 1 : 0)];
  const run = k.shift || pad?.run, sprint = k.space || pad?.sprint;
  const turn = (k.q ? 1 : 0) - (k.e ? 1 : 0);
  if (turn) { input.facing = turnFacing(input.locked ? input.facing : ses.ctl[0].facing(), turn, 1 / 60); input.locked = true; }
  if (pad?.face) { input.facing = pad.face; input.locked = true; }
  const gait = sprint ? 'sprint' : run ? 'run' : 'walk';
  const r = await ses.tick({ stick, gait, facing: input.locked ? input.facing : null, camYaw: input.camYaw, pace: input.pace,
    speeds: input.speeds, turn: input.turn, plan: input.plan });
  ses.lastCmd = { ...r, gait, stick };
  return r.planned;
}

/** the poses of every character (rig drive bodies, 7 floats each), the plan lines when shown, timings, HUD state */
function buildFrame(k) {
  const rt = ses.rt, n = bodies.length, B = rt.B, frame = new Float32Array(7 * n * B), g = L.grid;
  rt.chars.forEach((c, i) => posesOfQpos(mj, L.m, L.dk, L.qpos(c.state), bodies, frame, 7 * n * i));
  let plans = null;
  if (cfg.plan) { // the controller's samples (BVH -> MuJoCo xy) and the reference's root path, per character
    const W = SAMPLES * 6 + 17 * 3;
    plans = new Float32Array(B * W);
    rt.chars.forEach((c, i) => {
      const ctl = ses.ctl[i];
      for (let s = 0; s < SAMPLES; s++) {
        const p = ctl.pos[s], d = ctl.dir[s];
        plans.set([p[2], p[0], g.ground(p[2], p[0]), d[2], d[0], d[1]], i * W + 6 * s);
      }
      if (c.ref) plans.set(c.ref.pos.subarray(0, 17 * 3), i * W + SAMPLES * 6);
    });
  }
  const now = performance.now();
  while (drops.length && drops[0][0] < now - RATE_WINDOW) drops.shift();
  const lost = drops.reduce((x, y) => x + y[1], 0), cm = ses.lastCmd || {};
  // the ground under the first character and its grade along the facing (for the HUD)
  const c0 = rt.chars[0], p = c0.state.pos, f = ses.ctl[0].facing(), fx = f[2], fy = f[0];
  const grade = (g.ground(p[0] + 0.5 * fx, p[1] + 0.5 * fy) - g.ground(p[0] - 0.5 * fx, p[1] - 0.5 * fy)) / 1.0;
  const msg = { type: 'frame', k, frame, plans, modes: rt.chars.map((x) => x.mode), fell: rt.chars.map((x) => x.fell), show: ses.show,
    t: k / 60, ahead: computed - due(), map: mapName,
    timing: { g: rt.timing.g_ms, gChar: rt.timing.g_char_ms, gMed: median(stats.g), block: median(stats.block), step: median(stats.step), pi: median(stats.pi),
      budget: (1000 * 2 * ses.hop) / 60, rate: Math.max(0, 1 - lost / RATE_WINDOW) },
    hud: { gait: cm.gait, label: cm.label, setpoint: cm.setpoint, locked: input.locked, hop: ses.hop, blend: ses.blend, falls: ses.falls.length,
      respawns: ses.respawns, downS: (c0.downSteps ?? 0) / 60, fall: cfg.fall, homes: ses.homes, height: L.heightAbove(p), ground: g.ground(p[0], p[1]), grade, g0: c0.g0 ?? 0 } };
  return { k, msg, transfer: plans ? [frame.buffer, plans.buffer] : [frame.buffer] };
}

/** G workers: worker k runs roles[k]'s sampler; sample(role, feeds) takes an idle one of that role, else queues */
class GPool {
  constructor(roles, bytes, { ep, threads, meta }) {
    this.workers = roles.map((role) => ({ role, w: new Worker(new URL('./gworker.mjs', import.meta.url), { type: 'module' }), busy: false, job: null }));
    this.queue = { ours: [] };
    this.loadMs = [];
    const dims = { J: meta.g.J, K: meta.K, F: meta.F };
    this.ready = Promise.all(this.workers.map((x) => new Promise((res, rej) => {
      x.w.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') { this.loadMs.push(Math.round(m.ms)); res(); }
        else if (m.type === 'error') { if (x.job) x.job.rej(new Error(m.message)); else rej(new Error(m.message)); }
        else if (m.type === 'x') { const job = x.job; x.job = null; x.busy = false; job.res(m.x); this.next(x.role); }
      };
      x.w.postMessage({ type: 'load', bytes: bytes.slice(), threads, ep, dims });
    })));
  }

  sample(role, f) { return new Promise((res, rej) => { this.queue[role].push({ f, res, rej }); this.next(role); }); }

  close() { for (const x of this.workers) x.w.terminate(); }

  next(role) {
    const x = this.workers.find((w) => w.role === role && !w.busy), job = this.queue[role][0];
    if (!x || !job) return;
    this.queue[role].shift();
    x.busy = true;
    x.job = job;
    const f = job.f;
    x.w.postMessage({ type: 'run', past: f.past, traj_pose: f.traj_pose, traj_trans: f.traj_trans, traj_height: f.traj_height, noise: f.noise });
  }
}
