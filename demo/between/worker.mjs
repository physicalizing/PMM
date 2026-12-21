// Simulation worker of the in-betweening page: loads data/meta.json and the
// files it names, runs one request at a time through lib/pipeline.mjs (pi's warm-up on the start clip, G's 25 Euler
// steps for the executed-history row and the clip-history row, pi executing the plan in MuJoCo), and posts what the page
// draws: body poses of the physics character, of the G-only plan and of the plan pi tracked, 7 floats per drive body
// (shared/runtime.mjs bodyPoses), all 201 steps up to the target at once (the physics takes ~0.2 s; G reports every
// Euler step).
//
// G runs on WebGPU when the browser has it (the 67.8 M-weight denoiser is the slow part), else on onnxruntime's WASM
// build; ?ep=wasm on the page forces WASM. pi (13 M weights, one call per 60 Hz step) always runs on WASM. The first
// WebGPU call compiles its shaders, so one warm-up call runs at load.
// The baseline (`baseline`: data/baseline.json; G trained alone, titled CAMDM on the page): a second G of the same layout
// (g_step, ttok; no policy) on the same backend, sampled after the physics from the clip's history; its
// poses come as `base` beside `kin` / `phys`. A baseline that does not load only drops that column.

import { fetchBytes, fetchJSON } from '../shared/fetch.mjs';
import { geomDescription, loadRuntime, modelFromMjb, ortThreads, posesOfQpos, session } from '../shared/runtime.mjs';

// modules and files one at a time (main.mjs: Python's http.server resets connections beyond a backlog of 5); the
// handler is installed first, since a module worker drops messages that arrive before its top-level awaits finish
let ClipLibrary, Gen, gaussian, rollout, SPEC, Tracker;
const modules = (async () => {
  ({ ClipLibrary } = await import('./lib/clips.mjs'));
  ({ Gen, gaussian } = await import('./lib/gen.mjs'));
  ({ rollout, SPEC } = await import('./lib/pipeline.mjs'));
  ({ Tracker } = await import('./lib/track.mjs'));
})();

const post = (m, t) => self.postMessage(m, t || []);
let S = null; // the loaded state
let busy = false;

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    await modules;
    if (msg.type === 'load') await load(msg);
    else if (msg.type === 'generate') await generate(msg);
    else if (msg.type === 'loadBase') { // phones: the baseline's G on its first use (main.mjs LAZY_BASE)
      S.base = S.base ?? (await loadBase(S.ort, msg.baseline, S.gEp));
      post({ type: 'baseReady', base: S.base && { ep: S.base.ep, warmMs: S.base.warmMs }, error: S.base ? null : 'see the console' });
    }
  } catch (err) {
    busy = false;
    post({ type: 'error', id: msg.id, message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) });
  }
};

async function webgpuOk() {
  try { return !!(self.navigator?.gpu && (await navigator.gpu.requestAdapter())); } catch { return false; }
}

/** G's denoiser step as a function (x, cond, i) -> r0, batch 2, on `ep` (WebGPU falls back to WASM); warmed up */
async function gStepper(ort, gen, meta, bytes, ep) {
  let gEp = ep, sess;
  try { sess = await session(ort, bytes, { ep: gEp }); } catch (err) {
    if (gEp !== 'webgpu') throw err;
    console.warn('G on WebGPU failed, falling back to WASM:', err);
    gEp = 'wasm';
    sess = await session(ort, bytes, { ep: 'wasm' });
  }
  const { S: nS, D } = meta.window;
  const step = async (x, cond, i) => (await sess.run({ x: new ort.Tensor('float32', x, [2, nS, D]), cond: new ort.Tensor('float32', cond, [2, nS, D]),
    ttok: new ort.Tensor('float32', gen.ttokRow(i), [1, 1, gen.dModel]) })).r0.data;
  const tw = performance.now();
  await step(new Float32Array(2 * nS * D), new Float32Array(2 * nS * D), 0); // warm-up (WebGPU: shader compilation)
  return { step, sess, ep: gEp, warmMs: performance.now() - tw };
}

/** the baseline's G from its descriptor, or null (the page then shows no baseline column) */
async function loadBase(ort, url, ep) {
  if (!url) return null;
  try {
    const meta = await fetchJSON(url);
    const g = await fetchBytes(new URL(meta.files.g_step, url).href, (r) => post({ type: 'progress', key: 'models', frac: r / (meta.sizes?.g_step || r), text: `baseline ${(r / 1e6).toFixed(0)} MB` }));
    const tt = await fetchBytes(new URL(meta.files.ttok, url).href);
    const gen = new Gen(meta, new Float32Array(tt.buffer.slice(tt.byteOffset, tt.byteOffset + tt.byteLength)));
    const st = await gStepper(ort, gen, meta, g, ep);
    return { gen, gStep: st.step, ep: st.ep, warmMs: st.warmMs };
  } catch (err) {
    console.warn('the baseline G did not load (no baseline column):', err?.message || err);
    return null;
  }
}

async function load({ base, baseline = null, bodies, ep: want }) {
  const t0 = performance.now();
  const meta = await fetchJSON(new URL('meta.json', base).href);
  const ep = want === 'wasm' || !(await webgpuOk()) ? 'wasm' : 'webgpu';
  const threads = ortThreads();
  const rt = loadRuntime({ ep, threads, fetchBytes, onProgress: (f, text) => post({ type: 'progress', key: 'runtime', frac: f, text }) }); // MuJoCo's binary through the cache
  const f = meta.files, url = (k) => new URL(f[k], base).href;
  const need = { g: ['g_step', meta.sizes.g_step], policy: ['policy', meta.sizes.policy], mjb: ['mjb', meta.sizes.mjb], clips: ['clips', meta.sizes.clips], ttok: ['ttok', 102400] };
  const total = Object.values(need).reduce((a, [, n]) => a + n, 0), files = {};
  let done = 0;
  for (const [k, [key, n]] of Object.entries(need)) {
    files[k] = await fetchBytes(url(key), (r) => post({ type: 'progress', key: 'models', frac: (done + Math.min(r, n)) / total, text: `${((done + Math.min(r, n)) / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB` }));
    done += n;
  }
  const { mj, ort } = await rt;
  post({ type: 'progress', key: 'runtime', frac: 1, text: `ready (${threads} thread${threads > 1 ? 's' : ''})` });
  post({ type: 'progress', key: 'models', frac: 1, text: 'starting the networks' });
  const m = modelFromMjb(mj, files.mjb, 'soma');
  const lib = new ClipLibrary(files.clips, await fetchJSON(url('clip_table')));
  const gen = new Gen(meta, new Float32Array(files.ttok.buffer.slice(files.ttok.byteOffset, files.ttok.byteOffset + files.ttok.byteLength)));
  const pol = await session(ort, files.policy, { ep: 'wasm' });
  const tg = performance.now();
  const g = await gStepper(ort, gen, meta, files.g, ep);
  files.g = null;
  const gEp = g.ep, gStep = g.step, warmMs = g.warmMs, tw = performance.now() - warmMs;
  const baseG = await loadBase(ort, baseline, gEp);
  S = { mj, ort, m, dk: new mj.MjData(m), meta, lib, gen, tracker: new Tracker(mj, ort, m, pol, meta), gStep, gEp, gSess: g.sess, base: baseG, bodies: Int32Array.from(bodies) };
  post({ type: 'progress', key: 'models', frac: 1, text: `ready (G on ${gEp === 'webgpu' ? 'WebGPU' : 'WASM'})` });
  // geoms: the ragdoll's collision bodies in the drive-body order, for the page's Ragdoll display
  post({ type: 'ready', ep: gEp, threads, isolated: self.crossOriginIsolated, loadMs: performance.now() - t0, gInitMs: tw - tg, warmMs, geoms: geomDescription(m, S.bodies),
    base: baseG && { ep: baseG.ep, warmMs: baseG.warmMs } });
}

/** body poses of qpos frames [from, to) of a timeline (T * 73) */
function poses(q, from, to) {
  const { mj, m, dk, bodies } = S, nb = bodies.length, out = new Float32Array((to - from) * nb * 7);
  for (let t = from; t < to; t++) posesOfQpos(mj, m, dk, q.subarray(73 * t, 73 * t + 73), bodies, out, (t - from) * nb * 7);
  return out;
}

async function generate({ id, req, seed }) {
  if (!S) throw new Error('not loaded');
  if (busy) return post({ type: 'busy', id });
  busy = true;
  const { meta, lib, gen, tracker } = S;
  const noise = gaussian(seed >>> 0, meta.window.S * meta.window.D);
  let physSent = 0, qposRef = null, stepT = performance.now();
  const gMs = [], bMs = [];
  const t0 = performance.now();
  let tG0 = 0, tG1 = 0;
  let tB0 = 0;
  const result = await rollout({
    lib, gen, tracker, req, noise, gStep: S.gStep, base: S.base,
    onPhase: (name) => {
      post({ type: 'phase', id, name });
      if (name === 'generate') { tG0 = performance.now(); stepT = tG0; }
      if (name === 'physics') tG1 = performance.now();
      if (name === 'baseline') { tB0 = performance.now(); stepT = tB0; }
    },
    onStep: (i) => { const now = performance.now(), ms = tB0 ? bMs : gMs; ms.push(now - stepT); stepT = now; post({ type: 'gstep', id, i, steps: gen.steps, ms: ms[ms.length - 1] }); },
    onFrames: () => {},
  });
  const tEnd = performance.now();
  qposRef = result.qpos;
  const T = SPEC.T;
  const kin = poses(result.tlKin, 0, T), phys = poses(qposRef, 0, T), plan = poses(result.tlPhys, 0, T), base = result.tlBase ? poses(result.tlBase, 0, T) : null;
  physSent = T;
  // the landing: mean body position error at the target step vs the target (physics: the executed character)
  const nb = S.bodies.length, it = SPEC.I_TGT, err = (P) => {
    let e = 0;
    for (let b = 0; b < nb; b++) { const o = (it * nb + b) * 7; e += Math.hypot(P[o] - plan[o], P[o + 1] - plan[o + 1], P[o + 2] - plan[o + 2]); }
    return e / nb;
  };
  const firstFall = result.fall.indexOf(1);
  const stats = {
    seed, placement: result.placement, gEp: S.gEp, gTotalMs: tG1 - tG0, gStepMs: gMs.slice(1).reduce((a, b) => a + b, 0) / Math.max(1, gMs.length - 1),
    physMs: (tB0 || tEnd) - tG1 + (tG0 - t0), baseMs: tB0 ? tEnd - tB0 : null, baseStepMs: bMs.length > 1 ? bMs.slice(1).reduce((a, b) => a + b, 0) / (bMs.length - 1) : null, totalMs: tEnd - t0, firstFall: firstFall < 0 ? -1 : firstFall, falls: result.fall.reduce((a, b) => a + b, 0),
    landBody: err(phys), landRootXY: Math.hypot(qposRef[73 * it] - result.tlPhys[73 * it], qposRef[73 * it + 1] - result.tlPhys[73 * it + 1]), physSent,
  };
  post({ type: 'frames', id, kin, phys, plan, base, fall: result.fall, T }, [kin.buffer, phys.buffer, plan.buffer, ...(base ? [base.buffer] : [])]);
  post({ type: 'done', id, stats });
  busy = false;
}
