// The simulation worker of the locomotion page: loads an export (data/<name>/), runs the 60 Hz loop
// (session.mjs: controllers -> G every 2 hop steps -> pi in MuJoCo / through the world model) and posts one frame per
// display step. G's calls of a block go to a pool of G workers (gworker.mjs: ours and the baseline in parallel); pi and
// the world model run here.
//
// Timing: the loop runs up to `lead` control steps ahead of the display
// clock and keeps the frames it built until they fall due (pace(): a timer of its own, so a block's G calls, tens of ms,
// do not stall the picture as long as a whole block keeps within its budget, 2 hop / 60 s). The page interpolates
// between the frames at the display's own rate. A loop more than MAX_LAG behind drops the debt: the
// picture slows down instead of spiralling, and the page shows the real-time factor.

import { fetchBytes, fetchAll, fetchJSON } from '../shared/fetch.mjs';
import { loadRuntime, modelFromMjb, session, posesOfQpos, geomDescription, MOBILE } from '../shared/runtime.mjs';
import { buildLoco, buildStart, sessionInfer } from './infer.mjs';
import { normalSource } from './core.mjs';
import { Session, CHARS } from './session.mjs';
import { turnFacing, SAMPLES } from './control.mjs';

const MAX_LAG = 0.25; // s behind the display clock before the debt is dropped
const RATE_WINDOW = 2000; // ms over which the real-time factor is measured
const post = (m, t) => self.postMessage(m, t || []);
let L, ses, mj, meta, bodies, pool;
const cfg = { lead: 4, paused: false, plan: false, seed: 0, smooth: true };
const input = { keys: {}, pad: null, camYaw: 0, locked: false, facing: null, pace: 1, speeds: null, turn: null, plan: null };
let t0 = 0, computed = 0, shown = 0;
const frames = []; // frames built ahead of the display clock: {k, msg, transfer}
const drops = []; // [time, ms of clock dropped]
const stats = { block: [], g: [], step: [] };
let blockAcc = 0;

self.onmessage = async (e) => {
  const m = e.data;
  if (m.type === 'load') return load(m).catch((err) => post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) }));
  if (!ses) return;
  if (m.type === 'input') Object.assign(input, m.input);
  else if (m.type === 'lock') { input.locked = !input.locked; input.facing = input.locked ? ses.ctl[0].facing() : null; }
  else if (m.type === 'toggle') ses.request({ toggle: m.md });
  else if (m.type === 'reset') ses.request({ reset: 'here' });
  else if (m.type === 'pause') { cfg.paused = m.on; if (!m.on) t0 = performance.now() - (shown / 60) * 1000; }
  else if (m.type === 'set') Object.assign(input, m.set);
  else if (m.type === 'plan') cfg.plan = m.on;
};

async function load({ base, name, bodies: b, ep = 'auto', lead, gWorkers, smooth = true }) {
  cfg.smooth = smooth;
  const dir = new URL(`data/${name}/`, base).href;
  meta = await fetchJSON(dir + 'meta.json');
  if (lead) cfg.lead = lead;
  bodies = Int32Array.from(b);
  const avail = CHARS.filter((md) => md !== 'wm' || meta.files.wm);
  // G on the GPU when there is one (8 ms a call vs 30 on 4 WASM threads, test/gpu.html), else on the CPU
  if (ep === 'auto') ep = (await navigator.gpu?.requestAdapter?.().catch(() => null)) ? 'webgpu' : 'wasm';
  // the G workers: one per character of ours that may be shown (3) + the baseline, all running at a block boundary.
  // Inline (phones, or ?gw=0): no G workers, G runs in this worker's own onnxruntime: an iPhone refused any
  // further onnxruntime instance in the page (RangeError: Out of memory) next to this worker's MuJoCo + onnxruntime
  const inline = MOBILE || gWorkers === 0;
  const nOurs = Math.min(3, Math.max(1, gWorkers || 3)), nG = inline ? 0 : nOurs + 1;
  const cores = navigator.hardwareConcurrency || 4, iso = self.crossOriginIsolated;
  const gThreads = iso && !MOBILE && nG ? Math.max(1, Math.floor((cores - 2) / nG)) : 1, piThreads = 1;
  // inline G on the GPU needs onnxruntime's WebGPU bundle here (it runs pi's and the WM's WASM sessions as well)
  const rtP = loadRuntime({ ep: inline && ep === 'webgpu' ? 'webgpu' : 'wasm', threads: piThreads, fetchBytes, onProgress: (f, text) => post({ type: 'progress', key: 'runtime', frac: f, text }) });
  const names = ['g_ours', 'g_base', 'pi', 'wm', 'model', 'start'];
  const files = await fetchAll(Object.fromEntries(names.map((k) => [k, dir + meta.files[k]])),
    (f, mb, tot) => post({ type: 'progress', key: 'models', frac: f, text: `${mb.toFixed(1)} / ${tot.toFixed(0)} MB` }), meta.sizes);
  post({ type: 'progress', key: 'models', frac: 1, text: 'downloaded' });
  const rt = await rtP;
  mj = rt.mj;
  post({ type: 'progress', key: 'runtime', frac: 1, text: 'ready' });
  post({ type: 'progress', key: 'start', frac: 0.2, text: 'sessions' });
  const m = modelFromMjb(mj, files.model, 'geno');
  L = buildLoco(meta, mj, m);
  const start = buildStart(meta, files.start);
  const [pi, wm] = await Promise.all([session(rt.ort, files.pi), session(rt.ort, files.wm)]);
  const roles = [...Array(nOurs).fill('ours'), 'base'], gBytes = { ours: files.g_ours, base: files.g_base };
  const makePool = () => (inline ? new InlineG(rt.ort, gBytes, { ep, meta }) : new GPool(roles, gBytes, { ep, threads: gThreads, meta }));
  pool = makePool();
  try { await pool.ready; } catch (err) {
    if (ep !== 'webgpu') throw err;
    console.warn('G on WebGPU failed, falling back to WASM:', err.message);
    pool.close();
    ep = 'wasm';
    pool = makePool();
    await pool.ready;
  }
  post({ type: 'progress', key: 'start', frac: 0.8, text: inline ? `G ready (${ep}, in this worker)` : `G workers ready (${ep})` });
  const infer = sessionInfer(rt.ort, meta, { pi, wm });
  infer.sample = (role, f) => pool.sample(role, f);
  // shown at first: the baseline and ours with physics; G only and G + π + WM are switches
  // phones: only ours with physics at first, the baseline a switch
  ses = new Session(L, infer, start, { show: MOBILE ? ['physics'] : ['physics', 'base'], available: avail, noise: normalSource(cfg.seed, meta.g.J_bank, meta.K + meta.F) });
  post({ type: 'ready', label: meta.label, name: meta.name, available: avail, gLoadMs: pool.loadMs, show: ses.show, it: meta.ckpt.it, geoms: geomDescription(m, bodies),
    baseIt: meta.base.it, threads: { g: gThreads, pi: piThreads, gWorkers: nG, cores, isolated: iso, ep } });
  frames.push(buildFrame(0));
  t0 = performance.now();
  loop();
  if (cfg.smooth) pace();
}

/** the display clock: posts the frame of every display step when it falls due, also while the loop waits for G (the
 * frames built ahead are what the lead is for; posting them only from the loop froze the picture for G's 10-70 ms at
 * every block boundary and then sent the steps it owed in a clump: ?smooth=0 keeps that for comparison) */
function pace() {
  if (!cfg.paused) flush(due());
  setTimeout(pace, Math.max(1, ((due() + 1) / 60) * 1000 - (performance.now() - t0)));
}

/** the display step due now (60 Hz wall clock) */
const due = () => Math.floor(((performance.now() - t0) / 1000) * 60);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const chan = new MessageChannel();
let woke = null;
chan.port1.onmessage = () => { const w = woke; woke = null; w?.(); };
/** a macrotask turn without setTimeout's clamping: input messages get in between steps */
const yieldTurn = () => new Promise((r) => { woke = r; chan.port2.postMessage(0); });
const push = (arr, x) => { arr.push(x); if (arr.length > 90) arr.shift(); };
const median = (a) => (a.length ? a.slice().sort((x, y) => x - y)[a.length >> 1] : 0);

/** the latest built frame whose step has fallen due goes to the page */
function flush(d) {
  let f = null;
  while (frames.length && frames[0].k <= d) f = frames.shift();
  if (f) { shown = f.k; post(f.msg, f.transfer); }
}

async function loop() {
  for (;;) {
    if (cfg.paused) { await sleep(30); continue; }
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
      await yieldTurn();
    } else {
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
  const rt = ses.rt, n = bodies.length, B = rt.B, frame = new Float32Array(7 * n * B);
  // every character from its state's qpos (after mj_step, d.xpos is still the last substep's start)
  rt.chars.forEach((c, i) => posesOfQpos(mj, L.m, L.dk, L.qpos(c.state), bodies, frame, 7 * n * i));
  let plans = null;
  if (cfg.plan) { // the controller's samples (BVH -> MuJoCo) and the reference's root path, per character
    const W = SAMPLES * 6 + 17 * 3;
    plans = new Float32Array(B * W);
    rt.chars.forEach((c, i) => {
      const ctl = ses.ctl[i];
      for (let s = 0; s < SAMPLES; s++) {
        const p = ctl.pos[s], d = ctl.dir[s];
        plans.set([p[2], p[0], p[1], d[2], d[0], d[1]], i * W + 6 * s);
      }
      if (c.ref) plans.set(c.ref.pos.subarray(0, 17 * 3), i * W + SAMPLES * 6);
    });
  }
  const now = performance.now();
  while (drops.length && drops[0][0] < now - RATE_WINDOW) drops.shift();
  const lost = drops.reduce((x, y) => x + y[1], 0), c = ses.lastCmd || {};
  const msg = { type: 'frame', k, frame, plans, modes: rt.chars.map((x) => x.mode), fell: rt.chars.map((x) => x.fell), show: ses.show,
    t: k / 60, ahead: computed - due(),
    timing: { g: rt.timing.g_ms, gChar: rt.timing.g_char_ms, gMed: median(stats.g), block: median(stats.block), step: median(stats.step),
      budget: (1000 * 2 * ses.hop) / 60, rate: Math.max(0, 1 - lost / RATE_WINDOW) },
    hud: { gait: c.gait, label: c.label, setpoint: c.setpoint, locked: input.locked, hop: ses.hop, blend: ses.blend, falls: ses.falls.length } };
  return { k, msg, transfer: plans ? [frame.buffer, plans.buffer] : [frame.buffer] };
}

/** G in this worker (the inline mode of load()): GPool's interface over two sessions of this worker's onnxruntime, ours'
 * and the baseline's sampler (gworker.mjs's, warm-up included); the calls run one after another */
class InlineG {
  constructor(ort, bytes, { ep, meta }) {
    Object.assign(this, { ort, sess: {}, loadMs: [], chain: Promise.resolve() });
    this.dims = Object.fromEntries(['ours', 'base'].map((role) => [role, { J: role === 'base' ? meta.g.J_base : meta.g.J, K: meta.K, F: meta.F }]));
    this.ready = (async () => {
      for (const role of ['ours', 'base']) {
        const t0 = performance.now(), { J, K, F } = this.dims[role];
        this.sess[role] = await ort.InferenceSession.create(bytes[role], { executionProviders: [ep], graphOptimizationLevel: 'all',
          ...(ep === 'webgpu' ? { preferredOutputLocation: 'cpu' } : {}) });
        await this.run(role, { past: new Float32Array(J * 6 * K), traj_pose: new Float32Array(6 * F), traj_trans: new Float32Array(2 * F),
          noise: new Float32Array(4 * J * 6 * (K + F)) });
        this.loadMs.push(Math.round(performance.now() - t0));
      }
    })();
  }

  async run(role, f) {
    const { ort } = this, { J, K, F } = this.dims[role], T = K + F;
    const out = await this.sess[role].run({
      past: new ort.Tensor('float32', f.past, [1, J, 6, K]), traj_pose: new ort.Tensor('float32', f.traj_pose, [1, 6, F]),
      traj_trans: new ort.Tensor('float32', f.traj_trans, [1, 2, F]), noise: new ort.Tensor('float32', f.noise, [4, 1, J, 6, T]),
    });
    return Float32Array.from(out.x.data);
  }

  sample(role, f) {
    const p = this.chain.then(() => this.run(role, f));
    this.chain = p.catch(() => {});
    return p;
  }

  close() { for (const s of Object.values(this.sess)) s.release?.(); this.sess = {}; }
}

/** G workers: worker k runs roles[k]'s sampler; sample(role, feeds) takes an idle one of that role, else queues */
class GPool {
  constructor(roles, bytes, { ep, threads, meta }) {
    this.workers = roles.map((role) => ({ role, w: new Worker(new URL('./gworker.mjs', import.meta.url), { type: 'module' }), busy: false, job: null }));
    this.queue = { ours: [], base: [] };
    this.loadMs = [];
    const dims = (role) => ({ J: role === 'base' ? meta.g.J_base : meta.g.J, K: meta.K, F: meta.F });
    this.ready = Promise.all(this.workers.map((x) => new Promise((res, rej) => {
      x.w.onmessage = (e) => {
        const m = e.data;
        if (m.type === 'ready') { this.loadMs.push(Math.round(m.ms)); res(); }
        else if (m.type === 'error') { if (x.job) x.job.rej(new Error(m.message)); else rej(new Error(m.message)); }
        else if (m.type === 'x') { const job = x.job; x.job = null; x.busy = false; job.res(m.x); this.next(x.role); }
      };
      x.w.postMessage({ type: 'load', bytes: bytes[x.role].slice(), threads, ep, dims: dims(x.role) });
    })));
  }

  sample(role, f) {
    return new Promise((res, rej) => { this.queue[role].push({ f, res, rej }); this.next(role); });
  }

  close() { for (const x of this.workers) x.w.terminate(); }

  next(role) {
    const x = this.workers.find((w) => w.role === role && !w.busy), job = this.queue[role][0];
    if (!x || !job) return;
    this.queue[role].shift();
    x.busy = true;
    x.job = job;
    const f = job.f;
    x.w.postMessage({ type: 'run', past: f.past, traj_pose: f.traj_pose, traj_trans: f.traj_trans, noise: f.noise });
  }
}
