// Simulation worker of the swimming page: loads data/meta.json and the files it names, runs
// SwimTracker's closed loop at real time under the user's commands (stroke, stroke rate, turn) and posts what the page
// draws: bone meshes, muscle paths colored by activation, the reference (the generator's plan) as a ghost, the hands and
// feet for the splashes, the swimmer's speed and heading, and the ledger of the water's forces per step.
// The files come through shared/fetch.mjs; onnxruntime runs on one thread on phones (shared/runtime.mjs MOBILE: an iPhone
// ran out of memory with multi-threaded sessions).
//
// Versions: MuJoCo 3.11.0 and onnxruntime-web 1.20.1, those the model was exported and checked with (the other
// tabs run 3.17.0 / 1.30.0 from shared/runtime.mjs; an .mjb loads only in the MuJoCo version that wrote it).
//
// Timing: steps are taken when they fall due against the wall clock (a zero-delay message port while behind, a timer
// until the next step otherwise), at most BURST per turn so commands get in; a frame is posted at most every FRAME_MS,
// inside a burst too, so frames reach the page evenly; nothing is posted while nothing changed.

import loadMujoco from 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.11.0/mujoco.js';
import * as ort from 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.wasm.min.mjs';
import { fetchBytes, fetchJSON } from '../shared/fetch.mjs';
import { MOBILE } from '../shared/runtime.mjs';
import { SwimTracker } from './swim.mjs';
import { heading } from './water.mjs';

const MUJOCO = 'https://cdn.jsdelivr.net/npm/@mujoco/mujoco@3.11.0/', ORT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/';
// onnxruntime's threads need cross-origin isolation (serve.py's headers); with threads, 1.20.1 loads its wasm
// relative to a blob URL and fails when the binary is pre-set, so ort fetches its own wasm (the browser caches it).
// Phones: one thread, and the page's only onnxruntime instance is this worker's (policy, encoder, generator).
const THREADS = self.crossOriginIsolated && !MOBILE ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 2) - 2)) : 1;
ort.env.wasm.numThreads = THREADS;
ort.env.wasm.wasmPaths = ORT;

const DRAW_GROUP = 0; // the bone meshes; collision geoms sit in groups 3 and 4
const ACT_REST = [0.82, 0.79, 0.78], ACT_RED = [0.72, 0.03, 0.05];
const FAIL_DEV = 1.0; // the task's body_pos_dev termination: mean distance of the root-relative tracked bodies [m]
const FRAME_MS = 8, BURST = 3; // a frame after every step at real time (10 ms apart); the page draws the latest one per refresh

let tr, mj, geoms, tendons, muscleOf, splash, segBuf;
const state = { playing: true, visible: true, ghost: true, stroke: 'front_crawl', rate: 1, yaw: 0, failed: false, failedAt: 0 };
const LEDGER = 11, ledger = []; // the steps' ledgers (swim.mjs) since the last posted frame, each with its time in front
let current = [0, 0], currentGoal = [0, 0]; // the current follows its slider over about a second: water does not jump
let simT = 0, wallT0 = 0, stepMs = 0, episode = 0, speed = 0, lastPost = -1e9, dirty = false;
const queue = []; // requests the loop applies between steps

const post = (msg, transfer = []) => self.postMessage(msg, transfer);

async function load(url, mode = 'gen') {
  post({ type: 'progress', key: 'files', frac: 0, text: 'starting' });
  const meta = await fetchJSON(new URL('meta.json', url).href);
  // the generator mode, unless the page asks for the looped strokes
  const useGen = mode !== 'loops';
  const keys = ['model', 'policy', 'encoder', 'init', 'loops', 'water', ...(useGen ? ['gen'] : [])];
  const files = Object.fromEntries(keys.map((k) => [k, new URL(meta.files[k], url).href]));
  files.mujoco = `${MUJOCO}mujoco.wasm`;
  const got = {}, tot = {};
  const bufs = Object.fromEntries(await Promise.all(Object.entries(files).map(async ([k, u]) => [k, await fetchBytes(u, (n, total) => {
    got[k] = n;
    tot[k] = Math.max(total, n);
    const mb = Object.values(got).reduce((a, b) => a + b, 0), all = Object.values(tot).reduce((a, b) => a + b, 0);
    post({ type: 'progress', key: 'files', frac: mb / Math.max(all, 1), text: `${(mb / 1e6).toFixed(0)} MB` });
  })])));
  post({ type: 'progress', key: 'files', frac: 1, done: true, text: `${(Object.values(tot).reduce((a, b) => a + b, 0) / 1e6).toFixed(0)} MB` });
  post({ type: 'progress', key: 'runtime', frac: 0.3, text: `${THREADS} thread${THREADS > 1 ? 's' : ''}` });
  mj = await loadMujoco({ wasmBinary: bufs.mujoco });
  // the typed arrays of fetch.mjs own their whole buffer: the small binaries go in as ArrayBuffers
  tr = await SwimTracker.create(mj, ort, {
    meta, model: bufs.model, policy: bufs.policy, encoder: bufs.encoder,
    init: bufs.init.buffer, loops: bufs.loops.buffer, water: bufs.water.buffer, gen: useGen ? bufs.gen : null,
  });
  post({ type: 'progress', key: 'runtime', frac: 1, done: true, text: `${THREADS} thread${THREADS > 1 ? 's' : ''}` });
  splash = meta.splash_body_ids; // hands, forearms, feet, head: where splashes start
  const { transfer, ...scene } = sceneDescription();
  segBuf = new Float32Array(10 * scene.maxSegments);
  post({ type: 'scene', ...scene, nmuscles: meta.nmuscles, level: meta.water.level, strokes: tr.loops.strokes.map((s) => ({ name: s.name, speed: s.speed })),
    threads: THREADS, isolated: !!self.crossOriginIsolated, mobile: MOBILE, generator: useGen }, transfer);
  restart();
}

function sceneDescription() {
  const m = tr.m, meshes = {}, transfer = [];
  geoms = [];
  for (let g = 0; g < m.ngeom; g++) {
    if (m.geom_group[g] !== DRAW_GROUP || m.geom_type[g] === 0) continue;
    const mat = m.geom_matid[g], rgba = mat >= 0 ? m.mat_rgba.slice(4 * mat, 4 * mat + 4) : m.geom_rgba.slice(4 * g, 4 * g + 4);
    const desc = { id: g, body: m.geom_bodyid[g], type: m.geom_type[g], size: Array.from(m.geom_size.slice(3 * g, 3 * g + 3)), rgba: Array.from(rgba) };
    if (desc.type === 7) {
      const k = m.geom_dataid[g];
      desc.mesh = k;
      if (!meshes[k]) {
        const va = m.mesh_vertadr[k], vn = m.mesh_vertnum[k], fa = m.mesh_faceadr[k], fn = m.mesh_facenum[k];
        meshes[k] = { vert: Float32Array.from(m.mesh_vert.subarray(3 * va, 3 * (va + vn))), face: Uint32Array.from(m.mesh_face.subarray(3 * fa, 3 * (fa + fn))) };
        transfer.push(meshes[k].vert.buffer, meshes[k].face.buffer);
      }
    }
    geoms.push(desc);
  }
  muscleOf = new Int32Array(m.ntendon).fill(-1);
  tr.meta.ctrl_ids.forEach((a, i) => { if (m.actuator_trntype[a] === 3) muscleOf[m.actuator_trnid[2 * a]] = i; });
  tendons = [];
  for (let t = 0; t < m.ntendon; t++) {
    if (m.tendon_group[t] > 2) continue;
    tendons.push({ id: t, width: m.tendon_width[t], rgba: Array.from(m.tendon_rgba.slice(4 * t, 4 * t + 4)), muscle: muscleOf[t] });
  }
  return { geoms, meshes, maxSegments: 2 * m.nwrap, transfer };
}

/** Start the stroke again where the swimmer is, facing its heading (the first start: at the origin). */
function restart(stroke = state.stroke, inPlace = false) {
  const q = tr.d.qpos, fq = tr.meta.free_q;
  const at = inPlace && tr.gen ? { xy: [q[fq[0]], q[fq[1]]], psi: tr.headings().body } : null;
  tr.resetStroke(stroke, at);
  tr.setCommand(state.rate, state.yaw);
  state.stroke = stroke;
  state.failed = false;
  episode++;
  simT = 0;
  speed = 0;
  wallT0 = performance.now();
  dirty = true;
}

// The MjData field getters (d.geom_xpos, d.wrap_xpos, ...) build a new typed-array view on every access: one per call here.

function poses(d, dx = 0, dy = 0) {
  const n = geoms.length, xpos = new Float32Array(3 * n), xmat = new Float32Array(9 * n), gx = d.geom_xpos, gm = d.geom_xmat;
  for (let i = 0; i < n; i++) {
    const g = geoms[i].id;
    xpos[3 * i] = gx[3 * g] + dx; xpos[3 * i + 1] = gx[3 * g + 1] + dy; xpos[3 * i + 2] = gx[3 * g + 2];
    for (let k = 0; k < 9; k++) xmat[9 * i + k] = gm[9 * g + k];
  }
  return { xpos, xmat };
}

/** Muscle and ligament paths as segments: [x0 y0 z0 x1 y1 z1 r g b width] each, the color by activation. */
function segments(d) {
  const wadr = d.ten_wrapadr, wnum = d.ten_wrapnum, wobj = d.wrap_obj, wx = d.wrap_xpos, act = d.act, aadr = tr.meta.act_adr, out = segBuf;
  // state.palette: the muscles' colours at rest and at full activation, one colour for the ligaments (unset: the defaults)
  const pal = state.palette, rest = pal ? pal.rest : ACT_REST, full = pal ? pal.act : ACT_RED, other = pal ? pal.other : null;
  let o = 0;
  for (const t of tendons) {
    const adr = wadr[t.id], num = wnum[t.id];
    let r = other ? other[0] : t.rgba[0], g = other ? other[1] : t.rgba[1], b = other ? other[2] : t.rgba[2];
    if (t.muscle >= 0) {
      const w = Math.min(1, Math.max(0, act[aadr[t.muscle]]));
      r = rest[0] + w * (full[0] - rest[0]); g = rest[1] + w * (full[1] - rest[1]); b = rest[2] + w * (full[2] - rest[2]);
    }
    for (let j = adr; j < adr + num - 1; j++) {
      if (wobj[j] === -2 || wobj[j + 1] === -2) continue;
      const a = 3 * j;
      out[o] = wx[a]; out[o + 1] = wx[a + 1]; out[o + 2] = wx[a + 2]; out[o + 3] = wx[a + 3]; out[o + 4] = wx[a + 4]; out[o + 5] = wx[a + 5];
      out[o + 6] = r; out[o + 7] = g; out[o + 8] = b; out[o + 9] = t.width;
      o += 10;
    }
  }
  return out.slice(0, o);
}

/** The reference's pose, shifted onto the body: the kinematics of frame 0 of the last lookahead, moved by the ghost offset. */
function ghostPoses() {
  if (!tr.fr) return null;
  tr.poseReference(tr.fr, 0, tr.dr);
  return poses(tr.dr, tr.ghostOffset[0], tr.ghostOffset[1]);
}

/** Position and velocity of the splash bodies: [x y z vx vy vz] each. */
function ends(d) {
  const out = new Float32Array(6 * splash.length), xpos = d.xpos, c = d.cvel, scom = d.subtree_com, rootid = tr.m.body_rootid;
  for (let i = 0; i < splash.length; i++) {
    const b = splash[i], r = rootid[b];
    // velocity of the body frame: cvel at the subtree com, moved to the frame
    const wx = c[6 * b], wy = c[6 * b + 1], wz = c[6 * b + 2];
    const dx = xpos[3 * b] - scom[3 * r], dy = xpos[3 * b + 1] - scom[3 * r + 1], dz = xpos[3 * b + 2] - scom[3 * r + 2];
    out[6 * i] = xpos[3 * b]; out[6 * i + 1] = xpos[3 * b + 1]; out[6 * i + 2] = xpos[3 * b + 2];
    out[6 * i + 3] = c[6 * b + 3] + wy * dz - wz * dy;
    out[6 * i + 4] = c[6 * b + 4] + wz * dx - wx * dz;
    out[6 * i + 5] = c[6 * b + 5] + wx * dy - wy * dx;
  }
  return out;
}

/** The task's body_pos_dev: mean distance between the swimmer's and the reference's root-relative tracked bodies. */
function deviation() {
  const off = tr.offsets.site_rpos, n = tr.meta.tracked_body_ids.length - 1;
  let s = 0;
  for (let j = 0; j < n; j++) {
    const a = 3 * j;
    s += Math.hypot(tr.obs[off + a] - tr.goalBuf[a], tr.obs[off + a + 1] - tr.goalBuf[a + 1], tr.obs[off + a + 2] - tr.goalBuf[a + 2]);
  }
  return s / n;
}

function postFrame() {
  const d = tr.d, fq = tr.meta.free_q, q = d.qpos, root = [q[fq[0]], q[fq[1]], q[fq[2]]];
  const body = poses(d), seg = segments(d), ghost = state.ghost ? ghostPoses() : null, h = heading(d, tr.meta.water), e = ends(d);
  const led = Float32Array.from(ledger);
  post({ type: 'frame', body, ghost, seg, ends: e, root, heading: Math.atan2(h[1], h[0]), episode, stepMs, speed, simT,
    failed: state.failed, playing: state.playing, stroke: state.stroke, rate: tr.gen.r, yaw: tr.gen.w, lag: (performance.now() - wallT0) / 1000 - simT,
    grab: tr.grabbed ? [...tr.grabPoint(), ...tr.grabbed.target] : null, shove: tr.shoveArrow(), ledger: led },
  [body.xpos.buffer, body.xmat.buffer, seg.buffer, e.buffer, led.buffer, ...(ghost ? [ghost.xpos.buffer, ghost.xmat.buffer] : [])]);
  ledger.length = 0;
  lastPost = performance.now();
  dirty = false;
}

// ---------------- the loop ----------------

const port = new MessageChannel();
port.port1.onmessage = () => tick();
const soon = () => port.port2.postMessage(0);
let timer = null, busy = false, wake = false;

function schedule(ms) {
  if (ms <= 0.5) soon();
  else timer = setTimeout(tick, ms);
}

/** A message arrived: run the loop now rather than when its timer fires. */
function kick() {
  if (busy) { wake = true; return; }
  if (timer !== null) { clearTimeout(timer); timer = null; soon(); }
}

async function tick() {
  if (busy) return;
  busy = true;
  timer = null;
  try {
    while (queue.length) {
      const p = queue.shift();
      if (p.type === 'load') await load(p.url, p.mode);
      else if (p.type === 'stroke' && tr) {
        if (p.restart) restart(p.name, true);
        else { tr.switchStroke(p.name); state.stroke = p.name; dirty = true; }
      } else if (p.type === 'restart' && tr) restart(state.stroke, p.inPlace);
      else if (p.type === 'physics' && tr) {
        const { current: goal, ...rest } = p.physics;
        if (goal) currentGoal = goal;
        tr.setPhysics(rest);
        dirty = true;
      } else if (p.type === 'shove' && tr) { // sideways on the pelvis, 5 N per kg for a quarter of a second
        const h = heading(tr.d, tr.meta.water), F = 5 * tr.m.body_subtreemass[tr.rootBody] * p.side;
        tr.shove([-h[1] * F, h[0] * F, 0], 0.25);
      }
    }
    if (tr && tr.gen) await step();
    else schedule(50);
  } catch (e) {
    post({ type: 'error', text: String((e && e.message) || e) });
    schedule(500);
  } finally {
    busy = false;
    if (wake) { wake = false; kick(); }
  }
}

async function step() {
  const dt = tr.meta.step_dt, live = state.playing && state.visible;
  let n = 0;
  if (live) {
    const target = (performance.now() - wallT0) / 1000;
    if (target - simT > 0.25) wallT0 += (target - simT - 0.25) * 1000; // fall behind gracefully (slow motion)
    while (simT < (performance.now() - wallT0) / 1000 && n < BURST) {
      if (state.failed) {
        if (performance.now() - state.failedAt > 1500) restart(state.stroke, true);
        break;
      }
      const t0 = performance.now();
      tr.setCommand(state.rate, state.yaw);
      if (current[0] !== currentGoal[0] || current[1] !== currentGoal[1]) {
        for (let k = 0; k < 2; k++) { const gap = currentGoal[k] - current[k]; current[k] = Math.abs(gap) < 1e-3 ? currentGoal[k] : current[k] + gap * dt / 0.4; }
        tr.setPhysics({ current });
      }
      const e = await tr.policy();
      tr.apply(e);
      if (ledger.length < 400 * (LEDGER + 1)) ledger.push(simT + dt, ...tr.ledger);
      stepMs = 0.95 * stepMs + 0.05 * (performance.now() - t0);
      simT += dt;
      n++;
      dirty = true;
      const v = tr.d.qvel, fv = tr.meta.free_v;
      speed = 0.98 * speed + 0.02 * Math.hypot(v[fv[0]], v[fv[1]]);
      // the controller was trained for the default world only: in any other, losing the stroke is the result to watch
      if (!tr.offNominal && deviation() > FAIL_DEV) {
        state.failed = true;
        state.failedAt = performance.now();
      }
      if (performance.now() - lastPost >= FRAME_MS) postFrame();
    }
  }
  if (dirty && performance.now() - lastPost >= FRAME_MS) postFrame();
  if (!live || state.failed) return schedule(dirty ? FRAME_MS : 50);
  if (n === BURST) return soon(); // still behind: let messages in, then go on
  schedule(wallT0 + simT * 1000 - performance.now()); // the next step falls due
}

self.onmessage = (ev) => {
  const msg = ev.data;
  if (msg.type === 'load') queue.push({ type: 'load', url: msg.url, mode: msg.mode });
  else if (msg.type === 'set') {
    Object.assign(state, msg.state);
    if ((msg.state.playing && state.visible) || (msg.state.visible && state.playing)) wallT0 = performance.now() - simT * 1000;
    dirty = true;
  } else if (!tr) return;
  else if (msg.type === 'stroke') queue.push({ type: 'stroke', name: msg.name, restart: msg.restart });
  else if (msg.type === 'restart') queue.push({ type: 'restart', inPlace: !!msg.inPlace });
  else if (msg.type === 'physics') queue.push({ type: 'physics', physics: msg.physics });
  else if (msg.type === 'shove') queue.push({ type: 'shove', side: msg.side });
  else if (msg.type === 'grab') { tr.grab(tr.m.geom_bodyid[msg.geom], msg.point); dirty = true; }
  else if (msg.type === 'drag') { tr.drag(msg.target); dirty = true; }
  else if (msg.type === 'release') { tr.release(); dirty = true; }
  kick();
};

tick();
