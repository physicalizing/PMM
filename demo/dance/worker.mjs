// Music to dance, the worker: G (the LDA network, fine-tuned through physics) generates a 21.3 s dance
// in one pass of 150 denoising steps on the WebGPU EP, or a precomputed plan of the same model is used (no WebGPU, or
// the user's choice); pi then performs it in MuJoCo, computed ahead of playback and streamed to the page in chunks.
//
// Messages in:  load {base, bodies, ep: 'auto'|'wasm'}, generate {clip, style, seed, mode: 'live'|'pre', baseline}
// Messages out: progress {key, frac, text}, ready {...}, gload {frac, text}, gready {ms}, gstep {id, i, ms},
//               plan {id, source, ms}, frames {id, from, phys, kin, base}, done {id, fellAt, simMs}, error
// Frames: per 60 Hz step n = 0 .. steps (n = 0: the reset), 7 floats per drive body (shared/runtime.mjs bodyPoses):
// phys = the simulated character after control step n - 1, kin = G's own plan at reference step n (what pi tracks),
// base = the plan of LDA, the baseline G trained without physics, also kinematic.

import { fetchBytes, f32 } from '../shared/fetch.mjs';
import { loadRuntime, modelFromMjb, session, bodyPoses, posesOfQpos, ortThreads, geomDescription, MOBILE } from '../shared/runtime.mjs';
import { tisaRelf, makeCond, sample, planToReference, refQpos, floorLift, Tracker, NJ } from './dance.mjs';

const post = (m, t) => self.postMessage(m, t || []);
const CHUNK = 30; // control steps per frames message
let mj, ort, m, meta, base, bodies, tracker, dk, polRun, lda = null, ldaPromise = null, relf, emb, webgpu = false, genId = 0, queue = Promise.resolve();
const clipCache = new Map();

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'load') await load(msg);
    else if (msg.type === 'loadG') { if (!ldaPromise) ldaPromise = loadLDA(msg.ep || 'wasm'); } // an upload without WebGPU, or a phone's first live use
    else if (msg.type === 'generate') {
      // one generation at a time (the LDA session and the tracker are shared): a newer request makes the running one
      // stale, it returns at its next await, then this one starts
      genId = msg.id;
      const prev = queue;
      queue = (async () => { await prev; await generate(msg); })().catch((err) => post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) }));
      await queue;
    }
  } catch (err) {
    post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) });
  }
};

async function load({ base: b, bodies: bs, ep = 'auto' }) {
  const t0 = performance.now();
  base = b;
  bodies = Int32Array.from(bs);
  let adapter = null;
  if (ep !== 'wasm' && self.navigator?.gpu) {
    try { adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' }); } catch { adapter = null; }
  }
  webgpu = !!adapter;
  ({ mj, ort } = await loadRuntime({ ep: webgpu ? 'webgpu' : 'wasm', threads: ortThreads(), fetchBytes, onProgress: (f, text) => post({ type: 'progress', key: 'runtime', frac: f, text }) }));
  post({ type: 'progress', key: 'runtime', frac: 1, text: 'ready' });
  meta = JSON.parse(new TextDecoder().decode(await fetchBytes(new URL('meta.json', base).href)));
  const files = ['model', 'policy', 'step_emb', 'tisa'];
  const got = {}, tot = {}, sz = (k) => meta.sizes[meta.files[k]] || 0;
  const bufs = await Promise.all(files.map((k) => fetchBytes(new URL(meta.files[k], base).href, (r, t) => {
    got[k] = r; tot[k] = Math.max(t, sz(k));
    const g = Object.values(got).reduce((a, x) => a + x, 0), all = files.reduce((a, x) => a + (tot[x] || sz(x)), 0);
    post({ type: 'progress', key: 'models', frac: g / all, text: `${(g / 1e6).toFixed(1)} MB` });
  })));
  const [mjb, pol, embB, tisaB] = bufs;
  m = modelFromMjb(mj, mjb, 'geno');
  dk = new mj.MjData(m);
  const polSess = await session(ort, pol, { ep: 'wasm' }); // a 13 M MLP at batch 1: WASM beats a GPU round trip
  polRun = async (obs, goal) => (await polSess.run({ obs: new ort.Tensor('float32', obs, [1, obs.length]), goal: new ort.Tensor('float32', goal, [1, goal.length]) })).action.data;
  tracker = new Tracker(mj, m, meta, polRun);
  emb = Float32Array.from(f32(embB));
  relf = tisaRelf(f32(tisaB), meta.T);
  post({ type: 'progress', key: 'models', frac: 1, text: 'ready' });
  post({ type: 'ready', webgpu, ep, adapter: adapter ? await adapterName(adapter) : null, threads: ort.env.wasm.numThreads, isolated: self.crossOriginIsolated,
    loadMs: performance.now() - t0, meta, geoms: geomDescription(m, bodies) });
  // G (LDA, 131 MB) at once where live generation is possible; on phones only when it is first used (loadG): next to
  // MuJoCo and pi it ran an iPhone's onnxruntime out of memory, and the precomputed dances need no G
  if ((webgpu || ep === 'wasm') && !MOBILE) ldaPromise = loadLDA(webgpu ? 'webgpu' : 'wasm');
}

async function adapterName(a) {
  try { const i = a.info || (await a.requestAdapterInfo?.()); return [i?.vendor, i?.architecture, i?.description].filter(Boolean).join(' ') || 'yes'; } catch { return 'yes'; }
}

/** G: download (131 MB, cached after the first visit), session, one timed warm-up call */
async function loadLDA(ep) {
  const bytes = await fetchBytes(new URL(meta.files.lda, base).href, (r, t, cached) => post({ type: 'gload', frac: t ? r / Math.max(t, meta.sizes[meta.files.lda]) : 0, text: cached ? 'cached' : `${(r / 1e6).toFixed(0)} / ${(meta.sizes[meta.files.lda] / 1e6).toFixed(0)} MB` }));
  post({ type: 'gload', frac: 1, text: 'compiling' });
  const sess = await session(ort, bytes, { ep });
  const T = meta.T;
  const feeds = { cond: null, relf: new ort.Tensor('float32', relf, [40, 8, 2 * T]) };
  lda = {
    ep,
    async run(x, n, cond) {
      if (feeds.cond?.data !== cond) feeds.cond = new ort.Tensor('float32', cond, [1, T, 11]);
      const out = await sess.run({ x: new ort.Tensor('float32', x, [1, T, 76]), cond: feeds.cond, t_emb: new ort.Tensor('float32', emb.subarray(512 * n, 512 * (n + 1)), [1, 512]), relf: feeds.relf });
      return out.eps.data;
    },
  };
  // warm-up (shader compilation) + a timed call
  const x = new Float32Array(T * 76), cond = new Float32Array(T * 11);
  await lda.run(x, 75, cond);
  const t0 = performance.now();
  await lda.run(x, 75, cond);
  const ms = performance.now() - t0;
  post({ type: 'gready', ms, ep });
  return lda;
}

async function clipData(clip) {
  if (!clipCache.has(clip.id)) {
    const b = f32(await fetchBytes(new URL(clip.clip, base).href)), T = meta.T;
    clipCache.set(clip.id, { music: b.subarray(0, 3 * T), beats: b.subarray(3 * T, 4 * T), plans: null });
  }
  const c = clipCache.get(clip.id);
  return c;
}

async function plansOf(clip) {
  const c = await clipData(clip);
  if (!c.plans) {
    const h = new Uint16Array((await fetchBytes(new URL(clip.plans, base).href)).slice().buffer); // (10, T, 76) fp16
    c.plans = Float32Array.from(h, halfToFloat);
  }
  return c.plans;
}

function halfToFloat(h) {
  const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 0x1f, f = h & 0x3ff;
  if (e === 0) return s * f * 2 ** -24;
  if (e === 31) return f ? NaN : s * Infinity;
  return s * (1 + f / 1024) * 2 ** (e - 15);
}

async function generate({ id: gid, clip: id, style, seed, mode, baseline, music = null, returnPlan = false }) {
  // music: an uploaded track's window (T, 3) raw features (upload.mjs); no clip, live only, no baseline
  const my = gid, clip = music ? null : meta.clips.find((c) => c.id === id), T = meta.T, n76 = T * 76;
  const stale = () => my !== genId;
  if (stale()) return;
  const cd = music ? { music } : await clipData(clip);
  const draw = ((seed % meta.draw_noise_seeds.length) + meta.draw_noise_seeds.length) % meta.draw_noise_seeds.length;
  let feats, source, t0 = performance.now();
  if (mode === 'live' || music) {
    if (!ldaPromise) throw new Error('live generation needs WebGPU (or ?ep=wasm)');
    await ldaPromise;
    if (stale()) return;
    const cond = makeCond(meta, cd.music, style);
    feats = await sample(meta, (x, n) => lda.run(x, n, cond), seed, { onStep: (i, ms) => post({ type: 'gstep', id: my, i, ms }), shouldStop: stale });
    if (!feats) return;
    source = { kind: 'live', ep: lda.ep, style, seed, upload: !!music };
  } else {
    const plans = await plansOf(clip);
    feats = plans.subarray(draw * n76, (draw + 1) * n76);
    source = { kind: 'pre', style: clip.style, draw, noiseSeed: meta.draw_noise_seeds[draw] };
  }
  const genMs = performance.now() - t0;
  let baseFeats = null;
  if (baseline && clip) {
    const plans = await plansOf(clip);
    baseFeats = plans.subarray((meta.draw_noise_seeds.length + draw) * n76, (meta.draw_noise_seeds.length + draw + 1) * n76);
  }
  if (stale()) return;
  post({ type: 'plan', id: my, source, ms: genMs, baseline: !!baseFeats, feats: returnPlan ? Float32Array.from(feats) : null });
  await simulate(my, feats, baseFeats, stale);
}

/** pi performs the plan in MuJoCo (computed ahead of playback), the G-only and baseline characters replay their references */
async function simulate(my, feats, baseFeats, stale) {
  const t0 = performance.now(), S = meta.steps, nb = bodies.length, W = 7 * nb;
  const ref = planToReference(meta, feats), bref = baseFeats ? planToReference(meta, baseFeats) : null;
  const q0 = new Float64Array(7 + NJ);
  refQpos(ref, 0, q0);
  tracker.reset(ref, floorLift(mj, m, dk, q0), ref.q.subarray(0, NJ));
  const qk = new Float64Array(7 + NJ);
  let from = 0, phys = new Float32Array((CHUNK + 1) * W), kin = new Float32Array((CHUNK + 1) * W), bas = bref ? new Float32Array((CHUNK + 1) * W) : null, k = 0;
  const frame = (n) => {
    bodyPoses(tracker.d, bodies, phys, k * W);
    posesOfQpos(mj, m, dk, refQpos(ref, n, qk), bodies, kin, k * W);
    if (bref) posesOfQpos(mj, m, dk, refQpos(bref, n, qk), bodies, bas, k * W);
    k++;
  };
  const flush = () => {
    const msg = { type: 'frames', id: my, from, phys: phys.slice(0, k * W), kin: kin.slice(0, k * W), base: bas ? bas.slice(0, k * W) : null };
    post(msg, [msg.phys.buffer, msg.kin.buffer, ...(msg.base ? [msg.base.buffer] : [])]);
    from += k;
    k = 0;
  };
  frame(0);
  flush(); // the standing start goes out at once: the page shows it while pi computes the rest
  for (let t = 0; t < S; t++) {
    await tracker.step();
    if (stale()) return;
    mj.mj_kinematics(m, tracker.d); // body poses of the state after the step (mj_step leaves the pre-integration ones)
    frame(t + 1);
    if (k >= CHUNK) flush();
  }
  if (k) flush();
  post({ type: 'done', id: my, fellAt: tracker.fellAt, simMs: performance.now() - t0 });
}
