// One character of the speech-to-gesture page per worker (role 'phys' = ours, G + pi in MuJoCo; 'kin' = ours, G only;
// 'base' = the baseline G trained alone). The three run in parallel, each with its own onnxruntime threads
// (ortThreads(3)), and stream their frames to the page plan by plan (every 0.1 s of motion) while they generate.
//
// Messages in:  load {base, role, bodies, files: {key: bytes}}  (the page downloads every file once and hands copies)
//               prepare {gen, bytes, layout, seed}               a new example: reset + the ground-truth history frames
//               generate {gen, bytes, layout, seed}              reset and generate the 20 s segment
//               generate {gen, example, seed}                    a user's clip (core.userExample: decoded arrays + nPlan)
//               stop {}
// Messages out: progress, ready {threads}, frames {gen, from, n, poses (n x bodies x 7), hands (n x 30 x 4), fell (n)},
//               stats {gen, plans, wallMs, gMs, piMs, simMs}, done {gen, ...stats, fellAt}, error
// Frames: 60 Hz for 'phys' (every control step), 30 fps for the G-only characters (G's frames), both with the ground-
// truth history first; poses in the rig's drive-body order (posesOfQpos), fingers as MuJoCo-frame local quaternions.

import { fetchBytes as fetchCached } from '../shared/fetch.mjs';
import { loadRuntime, modelFromMjb, session, ortThreads, posesOfQpos, MUJOCO_URL, geomDescription } from '../shared/runtime.mjs';
import { Gesture, makeBank, decodeExample } from './core.mjs';

let mj, ort, m, dk, meta, role, bodies, sample, policy, threads;
let gen = 0, bank = null, bankSeed = null;
const post = (msg, tr) => self.postMessage(msg, tr || []);

self.onmessage = async (e) => {
  const msg = e.data;
  try {
    if (msg.type === 'load') await load(msg);
    else if (msg.type === 'prepare') run(msg, false);
    else if (msg.type === 'generate') run(msg, true);
    else if (msg.type === 'stop') gen = -1;
  } catch (err) {
    post({ type: 'error', role, message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) });
  }
};

async function load(msg) {
  role = msg.role;
  meta = msg.meta;
  bodies = Int32Array.from(msg.bodies);
  const wasm = msg.files.mujoco;
  // the page already holds the MuJoCo binary: hand it to loadRuntime instead of fetching it again
  const fetchBytes = (url, cb) => (url === `${MUJOCO_URL}mujoco.wasm` && wasm ? Promise.resolve(wasm) : fetchCached(url, cb));
  ({ mj, ort, threads } = await loadRuntime({ fetchBytes, threads: msg.threads || ortThreads(msg.share || 3) }));
  m = modelFromMjb(mj, msg.files.model, 'smplx');
  dk = new mj.MjData(m);
  const T = (a, dims) => new ort.Tensor('float32', a, dims);
  const g = await session(ort, msg.files[role === 'base' ? 'g_base' : 'g_ours']);
  sample = async (past, audio, noise) => (await g.run({ past: T(past, [1, 54, 6, 10]), audio: T(audio, [1, 65, 770]), noise: T(noise, [4, 54, 6, 55]) })).x.data;
  if (role === 'phys') {
    const p = await session(ort, msg.files.policy);
    policy = async (obs, goal) => (await p.run({ obs: T(obs, [1, 1950]), goal: T(goal, [1, 1410]) })).action.data;
  }
  post({ type: 'ready', role, threads, isolated: self.crossOriginIsolated, geoms: geomDescription(m, bodies) });
}

function send(id, from, frames) {
  const nb = bodies.length, n = frames.length, nh = 4 * meta.n_hand;
  const poses = new Float32Array(n * 7 * nb), hands = new Float32Array(n * nh), fell = new Uint8Array(n);
  frames.forEach((f, i) => {
    posesOfQpos(mj, m, dk, f.qpos, bodies, poses, 7 * nb * i);
    hands.set(f.hand, nh * i);
    fell[i] = f.fell ? 1 : 0;
  });
  post({ type: 'frames', role, gen: id, from, n, poses, hands, fell }, [poses.buffer, hands.buffer, fell.buffer]);
}

async function run({ gen: id, bytes, layout, example, seed }, full) {
  gen = id;
  const ex = example ?? decodeExample(bytes, layout), nPlan = ex.nPlan ?? meta.n_plan;
  if (bankSeed !== `${seed}/${nPlan}`) { bank = makeBank(meta, seed, nPlan); bankSeed = `${seed}/${nPlan}`; }
  const g = new Gesture({ meta, mj, m, sample, policy, mode: role === 'phys' ? 'phys' : 'kin', which: role === 'base' ? 'base' : 'ours' });
  g.reset(ex, bank);
  const seedFrames = g.seedFrames();
  send(id, 0, seedFrames);
  if (!full) return;
  let at = seedFrames.length;
  const t0 = performance.now();
  const stats = () => ({ gen: id, role, plans: g.log.plans, wallMs: performance.now() - t0, gMs: g.log.gMs / Math.max(1, g.log.plans),
    piMs: g.log.piMs / Math.max(1, g.log.steps), simMs: g.log.simMs / Math.max(1, g.log.steps), fellAt: g.fellAt });
  for (let c = 0; c < nPlan; c++) {
    if (gen !== id) return; // a newer request (or stop) took over
    const frames = await g.plan();
    send(id, at, frames);
    at += frames.length;
    if (c % 10 === 9) post({ type: 'stats', ...stats() });
  }
  post({ type: 'done', ...stats() });
}
