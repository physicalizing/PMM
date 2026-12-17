// Worker-side runtime shared by the tasks: MuJoCo (WebAssembly) and onnxruntime-web, both from the CDN at pinned
// versions, plus the few MuJoCo / ONNX helpers every closed loop needs. The same functions run in Node for the parity
// tests: pass the npm modules (import loadMujoco from '@mujoco/mujoco'; import * as ort from 'onnxruntime-web').
//
// Versions: @mujoco/mujoco 3.17.0 = the Python mujoco of the exporters and of inference/, so an .mjb saved in
// Python loads here and steps identically (checked on Geno: 100 steps, max |dqpos| 8e-16); onnxruntime-web 1.30.0 runs
// multi-threaded on a static host.
//
// @mujoco/mujoco's field getters (d.qpos, d.xpos, m.body_parentid, ...) build a new typed-array view on every access:
// take each view once per call in hot loops.

export const MUJOCO_URL = 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.17.0/';
export const ORT_URL = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.30.0/dist/';

/** Phones and tablets by their user agent (also inside workers). On an iPhone onnxruntime-web could not create
 * a multi-threaded session nor four instances at once, while one thread worked: there every session runs on one. */
export const MOBILE = /iPhone|iPad|iPod|Android/i.test(globalThis.navigator?.userAgent ?? '');

/** Threads for onnxruntime: they need cross-origin isolation (COOP/COEP headers), else 1; 1 on MOBILE. `share` = how
 * many workers of this page run sessions at once (they split the cores). */
export function ortThreads(share = 1) {
  if (!self.crossOriginIsolated || MOBILE) return 1;
  const cores = navigator.hardwareConcurrency || 4;
  return Math.max(1, Math.min(8, Math.floor((cores - 1) / share)));
}

/**
 * Browser: loads MuJoCo and onnxruntime-web from the CDN. ep: 'wasm' (default) or 'webgpu' (ort.webgpu bundle, which
 * also runs 'wasm' sessions). The MuJoCo binary (≈ 10 MB) comes from `wasmBinary` if given (a page with several
 * workers fetches it once and posts it), else through `fetchBytes` (cached, onProgress(frac, text)), else from the CDN.
 */
export async function loadRuntime({ ep = 'wasm', threads = ortThreads(), onProgress = () => {}, fetchBytes, wasmBinary } = {}) {
  const [{ default: loadMujoco }, ort] = await Promise.all([
    import(`${MUJOCO_URL}mujoco.js`),
    import(`${ORT_URL}${ep === 'webgpu' ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'}`),
  ]);
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.wasmPaths = ORT_URL;
  if (!wasmBinary && fetchBytes) wasmBinary = await fetchBytes(`${MUJOCO_URL}mujoco.wasm`, (r, t) => onProgress(t ? r / t : 0, `${(r / 1e6).toFixed(1)} MB`));
  const mj = await loadMujoco(wasmBinary ? { wasmBinary } : {});
  return { mj, ort, threads };
}

/** onnxruntime-web alone (a worker that runs networks but no physics). */
export async function loadOrt({ ep = 'wasm', threads = ortThreads() } = {}) {
  const ort = await import(`${ORT_URL}${ep === 'webgpu' ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'}`);
  ort.env.wasm.numThreads = threads;
  ort.env.wasm.wasmPaths = ORT_URL;
  return ort;
}

/** An MjModel from .mjb bytes (Emscripten's FS takes the bytes at once; MjVFS.addBuffer copies element by element). */
export function modelFromMjb(mj, bytes, name = 'model') {
  const path = `/${name}.mjb`;
  mj.FS.writeFile(path, bytes);
  const vfs = new mj.MjVFS();
  const m = mj.MjModel.from_binary_path(path, vfs);
  vfs.delete();
  mj.FS.unlink(path);
  return m;
}

/** An inference session from ONNX bytes. opts: {ep: 'wasm'|'webgpu', ...SessionOptions}. */
// Phones: a WebGPU session keeps its fp16-stored weights as they are ('disabled': its Cast nodes are not folded into
// fp32 copies, which doubled the big generators' memory; the in-betweening page 769 -> 429 MB, 12 -> 14 ms a step).
// WASM sessions keep 'all': unfolded, pi's casts ran on every call (a physics task 1.0 -> 7.7 s).
export async function session(ort, bytes, { ep = 'wasm', ...opts } = {}) {
  return ort.InferenceSession.create(bytes, { executionProviders: [ep], graphOptimizationLevel: MOBILE && ep === 'webgpu' ? 'disabled' : 'all', ...opts });
}

/**
 * Writes the world poses of `bodies` (MuJoCo body ids) into out[o ..]: per body x y z qw qx qy qz (MuJoCo world, z up).
 * Needs mj_kinematics (or a step) on d first. This is the frame format stage.mjs / rig.mjs consume.
 */
export function bodyPoses(d, bodies, out, o = 0) {
  const xp = d.xpos, xq = d.xquat;
  for (let i = 0; i < bodies.length; i++) {
    const b = bodies[i], k = o + 7 * i;
    out[k] = xp[3 * b]; out[k + 1] = xp[3 * b + 1]; out[k + 2] = xp[3 * b + 2];
    out[k + 3] = xq[4 * b]; out[k + 4] = xq[4 * b + 1]; out[k + 5] = xq[4 * b + 2]; out[k + 6] = xq[4 * b + 3];
  }
  return out;
}

/** Body poses of a kinematic qpos (a G-only character, a reference): sets d.qpos, runs mj_kinematics, writes as above. */
export function posesOfQpos(mj, m, d, qpos, bodies, out, o = 0) {
  d.qpos.set(qpos);
  mj.mj_kinematics(m, d);
  return bodyPoses(d, bodies, out, o);
}

/**
 * Real-time pacing for a closed loop in a worker : steps are taken when they fall due
 * against the wall clock, at most `burst` per turn so messages (input) get in between; a zero-delay MessageChannel while
 * behind, a timer until the next step otherwise. step() returns nothing; frame() is called at most every frameMs.
 * pace scales simulated time (1 = real time). If the loop falls more than `maxLag` s behind it drops the debt (a slow
 * machine plays slower instead of spiralling).
 */
export class Clock {
  constructor({ dt, step, frame, burst = 4, frameMs = 8, maxLag = 0.25 }) {
    Object.assign(this, { dt, step, frame, burst, frameMs, maxLag });
    this.pace = 1;
    this.running = false;
    this.simT = 0;
    this.lastFrame = -1e9;
    this.chan = new MessageChannel();
    this.chan.port1.onmessage = () => this.turn();
    this.timer = 0;
    this.stepMs = 0; // running mean cost of one step
  }

  start() {
    if (this.running) return;
    this.running = true;
    this.t0 = performance.now() - (this.simT / this.pace) * 1000;
    this.schedule(0);
  }

  stop() { this.running = false; clearTimeout(this.timer); }

  setPace(p) { const now = performance.now(); this.pace = p; this.t0 = now - (this.simT / p) * 1000; }

  schedule(ms) {
    clearTimeout(this.timer);
    if (ms <= 0) this.chan.port2.postMessage(0);
    else this.timer = setTimeout(() => this.turn(), ms);
  }

  turn() {
    if (!this.running) return;
    let n = 0;
    for (; n < this.burst; n++) {
      const due = ((performance.now() - this.t0) / 1000) * this.pace;
      if (due - this.simT > this.maxLag) { this.simT = due - this.dt; } // drop the debt
      if (this.simT + this.dt > due) break;
      const a = performance.now();
      this.step();
      this.stepMs = 0.95 * this.stepMs + 0.05 * (performance.now() - a);
      this.simT += this.dt;
      if (performance.now() - this.lastFrame >= this.frameMs) { this.lastFrame = performance.now(); this.frame?.(); }
    }
    if (!this.running) return;
    const due = ((performance.now() - this.t0) / 1000) * this.pace;
    const wait = ((this.simT + this.dt - due) / this.pace) * 1000;
    this.schedule(n === this.burst ? 0 : Math.max(0, wait));
  }
}

/**
 * The collision geoms of the drive bodies, for the page's Ragdoll (shared/rig.mjs): post it once after loading the model.
 * Returns {format: 'geoms-1', geoms: [{type, size [3], body, pos [3], quat [4] wxyz}]}: body = index into `bodies` (the
 * frame order), pos / quat in the body frame (mjModel.geom_pos / geom_quat); geoms that collide with nothing
 * (contype = conaffinity = 0: visual only) and planes / height fields / meshes are left out.
 */
export function geomDescription(m, bodies) {
  const at = new Map(Array.from(bodies, (b, i) => [b, i]));
  const gb = m.geom_bodyid, gt = m.geom_type, gs = m.geom_size, gp = m.geom_pos, gq = m.geom_quat, ct = m.geom_contype, ca = m.geom_conaffinity;
  const geoms = [];
  for (let g = 0; g < m.ngeom; g++) {
    const i = at.get(gb[g]);
    if (i === undefined || !(ct[g] | ca[g]) || ![2, 3, 4, 5, 6].includes(gt[g])) continue;
    geoms.push({ type: gt[g], size: Array.from(gs.subarray(3 * g, 3 * g + 3)), body: i, pos: Array.from(gp.subarray(3 * g, 3 * g + 3)),
      quat: Array.from(gq.subarray(4 * g, 4 * g + 4)) });
  }
  return { format: 'geoms-1', geoms };
}
