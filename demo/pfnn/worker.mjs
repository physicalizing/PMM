// The PFNN page's worker: two PFNN runtimes (pfnn.mjs) on the same heightmap and the same joystick, one 60 Hz frame
// each per step, as the demo runs (pre_render + post_render):
//   ours   the Geno network (PFNN's procedure trained on Geno data; data/networks.json), read out as a Geno qpos
//          through 'ik' or 'fk' (readout.mjs) -> Geno's body poses for the skinned character
//   pfnn   the official release network on its own 31-joint skeleton, at its predicted joints
// Foot contact (cfg.contact, the page's default): each side runs as its own program -- PFNN with its demo's foot IK,
// ours with the ik readout plus the contact rows of readout.mjs ContactIK (the network's contact labels). Off: PFNN's
// raw network, ours the plain ik. Neither IK feeds a network. Both are always stepped (hiding a column keeps it in
// sync). The frames go to the page as they are computed; the page interpolates them on its display clock. Live foot
// meters (metrics.mjs) on what is drawn.
//
// Ours in physics (cfg.ours = 'phys'; data/physics.json): the same network
// plans as the physics evaluation runs it (phys/engine.mjs: re-anchored on the simulated body every 6 steps,
// 17 frames under the joystick held over the block), its pi executes in MuJoCo on the map's hfield (every other
// vertex of the same lattice), and the skinned Geno shows the simulated state: no readout, no foot IK. A fall (root
// < 0.25 m above the ground or tipped over) is counted; the character gets up 1 s later where it fell (cfg.fallWait,
// 0 = at once, as the evaluation). The G-only runtime is not stepped meanwhile; switching hands over the position.
//
// Runtime parameters (control.mjs runtimeOf; cfg.runtime 'page' | 'original', cfg.responsive): the same for
// both characters and for G inside the physics loop -- the page's default gait blend 0.3 per frame, 'original' = the
// demo's 0.1 (bit for bit; the evaluation's runtime), responsive turning (facing assist 2.5 %
// per frame) as a toggle. The HUD's speeds are measured: each root's planar displacement over the last 0.5 s.

import { fetchBytes, fetchJSON } from '../shared/fetch.mjs';
import { MUJOCO_URL, ORT_URL, MOBILE, modelFromMjb, session } from '../shared/runtime.mjs';
import { readBundle } from '../loco/core.mjs';
import { Net, Heightmap, PFNNDemo } from './pfnn.mjs';
import { joystickOf, homeOf, runtimeOf } from './control.mjs';
import { GenoReadout, ContactIK } from './readout.mjs';
import { FootMeter } from './metrics.mjs';
import { PhysLoco, PhysOurs, startsOf } from './phys/engine.mjs';
import { latticeOf, physicsOf, boxed } from './phys/maps.mjs';
import { PAGE_FALL } from '../terrain/core.mjs';

// EDGE_CM: how close to the map's border before both go home (only when a character is
// about to leave the map; checked every frame)
const DT = 1 / 60, EDGE_CM = 100, MAX_LAG = 0.25, RATE_WINDOW = 2000;
const post = (m, t) => self.postMessage(m, t || []);
let mj, ro, dataDir, nets = {}, metas = {}, maps, map = null, sims = null, meters = null, bodies, bridge, kpPfnn;
let phys = null; // {meta, policy, starts, eng, fallenAt}
// fall: the page's rule (PAGE_FALL) or 'evaluation' (?fall=evaluation: the paper's, for comparison); edgeCm: how close to
// the map's border a character may come before both go home
const cfg = { paused: false, readout: 'ik', contact: false, traj: true, switching: false, ours: 'g', fallWait: 1.0, runtime: 'page', responsive: false,
  fall: 'page', edgeCm: EDGE_CM };
let respawns = 0;
const input = { stick: [0, 0], gait: 'walk', strafe: 0, crouch: false, camYaw: 0, trigger: null };
const stats = { ours: [], pfnn: [], ik: [], step: [], g: [], pi: [], sim: [] };
const pending = []; // requests applied at the start of the next step (a physics step awaits pi)
let k = 0, homes = 0, t0 = 0, drops = [], busy = false;

/** a root's measured planar speed (m/s): the displacement over the last 0.5 s; a jump (home, mode switch) restarts it */
class SpeedMeter {
  constructor(n = 30) { this.n = n; this.p = []; }
  reset() { this.p = []; }
  push(x, y) {
    const p = this.p, l = p[p.length - 1];
    if (l && Math.hypot(x - l[0], y - l[1]) > 0.5) p.length = 0;
    p.push([x, y]);
    if (p.length > this.n + 1) p.shift();
    return p.length < 2 ? 0 : (Math.hypot(x - p[0][0], y - p[0][1]) * 60) / (p.length - 1);
  }
}
const speeds = { ours: new SpeedMeter(), pfnn: new SpeedMeter() }, speedNow = { ours: 0, pfnn: 0 };
const tune = () => runtimeOf(cfg);
/** the runtime parameters on every runtime (both characters, G in the physics loop): live, from the next frame / plan */
function applyRuntime() {
  const t = tune();
  if (sims) for (const s of Object.values(sims)) s.tune = { ...t };
  if (phys?.eng) phys.eng.tune = { ...t };
}

self.onmessage = (e) => {
  const m = e.data;
  if (m.type === 'load') return load(m).catch((err) => post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) }));
  if (!sims) return;
  if (m.type === 'input') Object.assign(input, m.input);
  else if (m.type === 'reset') pending.push(() => home());
  else if (m.type === 'pause') { cfg.paused = m.on; if (!m.on) t0 = performance.now() - k * DT * 1000; }
  else if (m.type === 'set') {
    const { ours, ...set } = m.set;
    if ((set.contact && !cfg.contact) || (set.readout && set.readout !== cfg.readout)) ro.cik.reset();
    Object.assign(cfg, set);
    if ('runtime' in set || 'responsive' in set) pending.push(applyRuntime);
    if (ours) pending.push(() => switchOurs(ours));
  } else if (m.type === 'map') switchMap(m.name).catch((err) => post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) }));
};

async function load({ base, map: mapName, bodies: b, ours = 'g', fallWait, runtime, responsive, fall, edge }) {
  if (fall === 'evaluation') cfg.fall = fall;
  if (Number.isFinite(edge) && edge > 0) cfg.edgeCm = 100 * edge;
  const dir = (dataDir = new URL('data/', base).href);
  bodies = Int32Array.from(b);
  if (fallWait != null && Number.isFinite(fallWait)) cfg.fallWait = fallWait;
  if (runtime === 'original' || runtime === 'page') cfg.runtime = runtime;
  cfg.responsive = !!responsive;
  // MuJoCo (Geno's FK / Jacobians for the readout) from the CDN, the same build as the other pages
  const mjP = (async () => {
    const { default: loadMujoco } = await import(`${MUJOCO_URL}mujoco.js`);
    const wasmBinary = await fetchBytes(`${MUJOCO_URL}mujoco.wasm`, (r, t) => post({ type: 'progress', key: 'runtime', frac: t ? r / t : 0, text: `${(r / 1e6).toFixed(1)} MB` }));
    return loadMujoco({ wasmBinary });
  })();
  metas = await fetchJSON(dir + 'networks.json'); // {ours, pfnn}
  maps = await fetchJSON(dir + 'maps.json');
  bridge = await fetchJSON(dir + 'readout.json');
  kpPfnn = bridge.keypoints_pfnn;
  const physP = fetchJSON(dir + 'physics.json').then((pm) => loadPhys(dir, pm)); // the tracker trained with this network
  const total = Object.values(metas).reduce((s, x) => s + x.sizes.cp + x.sizes.stats, 0);
  const got = {};
  const prog = (key) => (r) => { got[key] = r; post({ type: 'progress', key: 'models', frac: Object.values(got).reduce((s, x) => s + x, 0) / total, text: `${(Object.values(got).reduce((s, x) => s + x, 0) / 1e6).toFixed(1)} / ${(total / 1e6).toFixed(0)} MB` }); };
  const files = {};
  await Promise.all(Object.entries(metas).map(async ([role, x]) => {
    const [cp, st] = await Promise.all([fetchBytes(dir + x.files.cp, prog(role + 'cp')), fetchBytes(dir + x.files.stats, prog(role + 'st'))]);
    files[role] = { cp, st };
  }));
  post({ type: 'progress', key: 'models', frac: 1, text: 'downloaded' });
  let built = 0;
  for (const role of ['ours', 'pfnn']) {
    nets[role] = new Net(metas[role], files[role].cp, files[role].st, () => { built++; if (built % 10 === 0) post({ type: 'progress', key: 'tables', frac: built / 100, text: `${built} / 100 phases` }); });
  }
  mj = await mjP;
  post({ type: 'progress', key: 'runtime', frac: 1, text: 'ready' });
  const mb = await fetchBytes(dir + bridge.model);
  ro = new GenoReadout(mj, modelFromMjb(mj, mb, 'geno'), bridge);
  phys = await physP;
  cfg.ours = ours === 'phys' ? 'phys' : 'g';
  await setMap(maps.maps.find((x) => x.name === mapName) ?? maps.maps.find((x) => x.name === maps.default), dir);
  post({ type: 'ready', maps: maps.maps.map(mapInfo), legs: { ours: metas.ours.leg_m, pfnn: metas.pfnn.leg_m },
    meta: { ours: pick(metas.ours), pfnn: pick(metas.pfnn) }, ours: cfg.ours, fallWait: cfg.fallWait, runtime: cfg.runtime, responsive: cfg.responsive,
    phys: { label: phys.meta.label, note: phys.meta.note, threads: phys.threads }, ...mapMessage() });
  t0 = performance.now();
  loop();
}

/** onnxruntime-web, pi and the start bundle (the map's model comes with the map) */
async function loadPhys(dir, pm) {
  const pi = pm.policy, threads = self.crossOriginIsolated && !MOBILE ? Math.min(4, Math.max(1, (navigator.hardwareConcurrency || 4) - 2)) : 1;
  const ortP = import(`${ORT_URL}ort.wasm.min.mjs`).then((ort) => { ort.env.wasm.numThreads = threads; ort.env.wasm.wasmPaths = ORT_URL; return ort; });
  const [ort, bytes, sb] = await Promise.all([ortP,
    fetchBytes(dir + pi.file, (r, t) => post({ type: 'progress', key: 'physics', frac: t ? r / t : r / pi.size, text: `π ${(r / 1e6).toFixed(1)} MB` })),
    fetchBytes(dir + pm.start.file)]);
  const sess = await session(ort, bytes);
  const run = (o, g, s) => sess.run({ obs: new ort.Tensor('float32', o, [1, o.length]), goal: new ort.Tensor('float32', g, [1, g.length]),
    scan: new ort.Tensor('float32', s, [1, s.length]) }).then((r) => r.a.data);
  let last = Promise.resolve();
  const policy = (o, g, s) => { const p = last.then(() => run(o, g, s)); last = p.catch(() => {}); return p; };
  post({ type: 'progress', key: 'physics', frac: 1, text: 'ready' });
  return { meta: pm, policy, threads, starts: startsOf(readBundle(sb, pm.start.layout)), eng: null, fallenAt: null };
}

const pick = (x) => ({ label: x.label, njoints: x.njoints, parents: x.parents });
const mapInfo = (x) => ({ name: x.name, label: x.label, lo: x.lo, hi: x.hi, tile: x.tile, extent: [(x.Hh * 3.937007874) / 100, (x.W * 3.937007874) / 100] });

async function setMap(mp, dir) {
  const b = await fetchBytes(dir + mp.file, (r, t) => post({ type: 'progress', key: 'map', frac: t ? r / t : 0, text: `${(r / 1e6).toFixed(1)} MB` }));
  const raw = new Float32Array(b.buffer, b.byteOffset, b.byteLength / 4);
  map = { mp, hm: Heightmap.tiled(raw, mp.w, mp.h, mp.tile, mp.offset) };
  map.home = homeOf(map.hm);
  const ground = (x, y) => map.hm.sample(100 * y, 100 * x) / 100; // MuJoCo (x, y) m = PFNN (z, x) / 100
  if (ro.cik) ro.cik.ground = ground;
  else ro.cik = new ContactIK(mj, ro.m, ground);
  meters = { ours: new FootMeter(ground, { nSoles: 32, toeOffset: 0.028, scale: 1 }),
    pfnn: new FootMeter(ground, { nSoles: 4, toeOffset: 0.04, scale: metas.ours.leg_m / metas.pfnn.leg_m }) };
  if (phys) await setPhysMap(mp, dir);
  home(false);
  post({ type: 'progress', key: 'map', frac: 1, text: 'ready' });
}

/** the map's physics: its .mjb (hfield = every other lattice vertex), the lattice from the page's heightmap, the engine */
async function setPhysMap(mp, dir) {
  const e = phys.meta.maps[mp.name];
  if (!e || e.tile !== mp.tile) throw new Error(`physics: no model for ${mp.name} x${mp.tile}`);
  const bytes = await fetchBytes(dir + e.model, (r, t) => post({ type: 'progress', key: 'map', frac: t ? r / t : 0, text: `physics ${(r / 1e6).toFixed(1)} MB` }));
  const lat = latticeOf(map.hm), grid = physicsOf(lat);
  if (lat.H !== e.H || lat.W !== e.W || grid.H !== e.phys.H || grid.W !== e.phys.W) throw new Error(`physics: ${mp.name} lattice ${lat.H}x${lat.W} vs ${e.H}x${e.W}`);
  boxed(lat, grid);
  const old = phys.eng;
  const m = modelFromMjb(mj, bytes, `phys_${mp.name}`), L = new PhysLoco(phys.meta, mj, m, grid, e);
  phys.eng = new PhysOurs({ L, lat, net: nets.ours, policy: phys.policy, start: phys.starts[0], tune: tune(), fallRule: cfg.fall === 'evaluation' ? null : PAGE_FALL });
  phys.fallenAt = null;
  if (old) { try { old.data.delete(); old.L.dk.delete(); old.L.m.delete(); } catch { /* gone */ } }
}

/** the map for the page's mesh: the tiled lattice (a copy) and its scale */
function mapMessage() {
  const hm = map.hm;
  return { map: map.mp.name, grid: { data: hm.data.slice(), w: hm.w, h: hm.h, offset: hm.offset, hscale: hm.hscale, vscale: hm.vscale }, home: map.home };
}

async function switchMap(name) {
  const mp = maps.maps.find((x) => x.name === name);
  if (!mp || mp.name === map.mp.name || cfg.switching) return;
  cfg.switching = true;
  post({ type: 'switching', map: name });
  try {
    while (busy) await sleep(5);
    await setMap(mp, dataDir);
    k = 0; t0 = performance.now(); drops = [];
    post({ type: 'map', ...mapMessage() });
  } finally { cfg.switching = false; }
}

const physOn = () => cfg.ours === 'phys' && !!phys?.eng;
const cmToXy = (x, z) => [z / 100, x / 100]; // PFNN world (x, z) cm -> MuJoCo (x, y) m

/** fresh runtimes for both characters at home (the demo's reset() on a new character; Ours in physics: the start) */
function home(count = true) {
  sims = {
    ours: new PFNNDemo(nets.ours, map.hm, { parents: metas.ours.parents, ik: false, tune: tune() }),
    pfnn: new PFNNDemo(nets.pfnn, map.hm, { parents: metas.pfnn.parents, ik: true, tune: tune() }),
  };
  for (const s of Object.values(sims)) s.reset(map.home.pos, map.home.yaw);
  if (phys?.eng) { phys.eng.spawn(cmToXy(...map.home.pos), map.home.yaw); phys.fallenAt = null; phys.eng.tune = tune(); }
  for (const m of Object.values(meters)) m.reset();
  for (const s of Object.values(speeds)) s.reset();
  ro.cik.reset();
  if (count) homes++;
}

/** Ours: G only <-> G + pi in physics, where the character is now */
function switchOurs(mode) {
  if (mode === cfg.ours || (mode === 'phys' && !phys?.eng) || (mode !== 'phys' && mode !== 'g')) return;
  if (mode === 'phys') {
    const s = sims.ours, f = s.facing();
    phys.eng.spawn(cmToXy(s.tpos[3 * 60], s.tpos[3 * 60 + 2]), Math.atan2(f[0], f[1]));
    phys.fallenAt = null;
  } else {
    const h = phys.eng.here();
    sims.ours = new PFNNDemo(nets.ours, map.hm, { parents: metas.ours.parents, ik: false, tune: tune() });
    sims.ours.reset([h.xy[1] * 100, h.xy[0] * 100], h.yaw);
    ro.cik.reset();
  }
  meters.ours.reset();
  speeds.ours.reset();
  cfg.ours = mode;
}

/** one physics step of Ours under the held joystick; a fall: up again after cfg.fallWait s where it fell */
async function physStep(ax, yaw) {
  const e = phys.eng, j = e.j;
  const fell = await e.step(() => ({ axes: ax, cam: yaw }));
  if (fell && phys.fallenAt == null) phys.fallenAt = k;
  if (phys.fallenAt != null) {
    if (cfg.fallWait <= 0) { const h = e.here(); e.spawn(h.xy, h.yaw, j); phys.fallenAt = null; respawns++; } // the evaluation's reset
    else if ((k - phys.fallenAt) * DT >= cfg.fallWait && e.j === 0) { const h = e.here(); e.spawn(h.xy, h.yaw); phys.fallenAt = null; respawns++; }
  }
  if (j === 0) push(stats.g, e.timing.g);
  push(stats.pi, e.timing.pi); push(stats.sim, e.timing.sim);
}

const qbuf = new Float64Array(76);
async function step() {
  while (pending.length) pending.shift()();
  const a = performance.now(), { ax, yaw } = joystickOf(input), out = {}, P = physOn();
  for (const s of Object.values(sims)) { s.crouchedTarget = input.crouch ? 1 : 0; s.setCameraYaw(yaw); }
  if (P) await physStep(ax, yaw);
  else sims.ours.step(ax);
  const b = performance.now();
  sims.pfnn.step(ax);
  const c = performance.now();
  const geno = new Float32Array(7 * bodies.length);
  if (P) ro.pose(phys.eng.qpos(qbuf), bodies, geno, 0, meters.ours); // the simulated state, as it is
  else {
    // ours: the predicted joints / rotations -> fk qpos -> (ik) -> Geno's body poses
    const J = sims.ours.jointsNoIk, R = sims.ours.rotations(), qfk = ro.fkQpos(J, R);
    const kp = ro.keypoints(J), q = cfg.readout === 'fk' ? qfk : cfg.contact ? ro.cik.solve(qfk, kp, sims.ours.Yp.subarray(4, 8)) : ro.ik.solve(qfk, kp);
    ro.pose(q, bodies, geno, 0, meters.ours);
  }
  const d = performance.now();
  // PFNN: its joints (the demo IK off or on), MuJoCo frame m
  const Pj = cfg.contact ? sims.pfnn.jointsWorld() : sims.pfnn.jointsNoIk, nj = sims.pfnn.J, pf = new Float32Array(3 * nj);
  for (let i = 0; i < nj; i++) { pf[3 * i] = Pj[3 * i + 2] / 100; pf[3 * i + 1] = Pj[3 * i] / 100; pf[3 * i + 2] = Pj[3 * i + 1] / 100; }
  const mp = meters.pfnn;
  [[4, 5], [5, 4], [9, 5], [10, 4]].forEach(([jj, hh], s) => { mp.soles[3 * s] = pf[3 * jj]; mp.soles[3 * s + 1] = pf[3 * jj + 1]; mp.soles[3 * s + 2] = pf[3 * jj + 2] - hh / 100; });
  kpPfnn.forEach((jj, i) => { mp.kp[3 * i] = pf[3 * jj]; mp.kp[3 * i + 1] = pf[3 * jj + 1]; mp.kp[3 * i + 2] = pf[3 * jj + 2]; });
  oursKeypoints(meters.ours.kp);
  meters.ours.push(k);
  mp.push(k);
  push(stats.ours, b - a); push(stats.pfnn, c - b); push(stats.ik, d - c); push(stats.step, performance.now() - a);
  out.geno = geno;
  out.pfnn = pf;
  // the edge of the map: both back home (no ground beyond it)
  const [x0, x1, z0, z1] = map.hm.extent, E = cfg.edgeCm, near = (x, z) => x < x0 + E || x > x1 - E || z < z0 + E || z > z1 - E;
  const ox = P ? phys.eng.state.pos[1] * 100 : sims.ours.tpos[3 * 60], oz = P ? phys.eng.state.pos[0] * 100 : sims.ours.tpos[3 * 60 + 2];
  // measured speeds (m/s) of the roots: ours (the runtime's root, or the simulated body), PFNN's runtime root
  speedNow.ours = speeds.ours.push(ox / 100, oz / 100);
  speedNow.pfnn = speeds.pfnn.push(sims.pfnn.tpos[3 * 60] / 100, sims.pfnn.tpos[3 * 60 + 2] / 100);
  if (near(ox, oz) || near(sims.pfnn.tpos[3 * 60], sims.pfnn.tpos[3 * 60 + 2])) home();
  return out;
}

/** the 18 keypoint bodies of the Geno pose just computed (meter.kp of ro.pose holds keypoints 0-8 only) */
function oursKeypoints(out) {
  const xp = ro.d.xpos;
  ro.kp18 ??= bridge.keypoints.map((n) => mj.mj_name2id(ro.m, 1, n));
  ro.kp18.forEach((b, i) => { out[3 * i] = xp[3 * b]; out[3 * i + 1] = xp[3 * b + 1]; out[3 * i + 2] = xp[3 * b + 2]; });
}

function trajectories() {
  const t = {};
  for (const [role, s] of Object.entries(sims)) {
    const { p, d } = role === 'ours' && physOn() ? phys.eng.samples() : s.samples(), o = new Float32Array(12 * 5);
    for (let i = 0; i < 12; i++) { o[5 * i] = p[3 * i + 2] / 100; o[5 * i + 1] = p[3 * i] / 100; o[5 * i + 2] = map.hm.sample(p[3 * i], p[3 * i + 2]) / 100; o[5 * i + 3] = d[3 * i + 2]; o[5 * i + 4] = d[3 * i]; }
    t[role] = o;
  }
  return t;
}

const push = (arr, x) => { arr.push(x); if (arr.length > 120) arr.shift(); };
const median = (x) => (x.length ? x.slice().sort((p, q) => p - q)[x.length >> 1] : 0);
const due = () => Math.floor(((performance.now() - t0) / 1000) / DT);
const chan = new MessageChannel();
let woke = null;
chan.port1.onmessage = () => { const w = woke; woke = null; w?.(); };
const yieldTurn = () => new Promise((r) => { woke = r; chan.port2.postMessage(0); });
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

/** real time: a frame is computed when it falls due on the wall clock (at most 4 per turn); more than MAX_LAG behind
 * drops the debt (slow motion, reported as the real-time factor) */
async function loop() {
  for (;;) {
    if (cfg.paused || cfg.switching) { await sleep(20); continue; }
    let d = due();
    if (d - k > MAX_LAG / DT) { const ms = ((d - k) * DT - MAX_LAG / 2) * 1000; t0 += ms; drops.push([performance.now(), ms]); d = due(); }
    if (k >= d) { await sleep(Math.max(1, (k + 1) * DT * 1000 - (performance.now() - t0))); continue; }
    for (let n = 0; n < 4 && k < d && !cfg.switching; n++) {
      busy = true;
      const fr = await step();
      busy = false;
      k++;
      const now = performance.now();
      while (drops.length && drops[0][0] < now - RATE_WINDOW) drops.shift();
      const lost = drops.reduce((s, x) => s + x[1], 0), P = physOn(), sp = sims.pfnn, so = P ? null : sims.ours, rs = P ? phys.eng.pst : null;
      const msg = { type: 'frame', k, t: k * DT, map: map.mp.name, geno: fr.geno, pfnn: fr.pfnn, traj: cfg.traj ? trajectories() : null,
        hud: { gait: P ? gaitOfState(rs) : gaitLabel(so), speed: { ours: speedNow.ours, pfnn: speedNow.pfnn },
          phase: { ours: P ? rs.phase : so.phase, pfnn: sp.phase }, homes, readout: cfg.readout, contact: cfg.contact, runtime: cfg.runtime, responsive: runtimeOf(cfg).faceAssist > 0,
          strafe: P ? rs.strafe : so.strafeAmount, crouch: P ? 0 : so.crouchedAmount, ours: cfg.ours,
          phys: P ? { falls: phys.eng.falls, fell: phys.eng.fell, label: phys.meta.label, respawns, downS: phys.eng.downSteps / 60, fall: cfg.fall } : null },
        meters: k % 15 === 0 ? { ours: meters.ours.stats(), pfnn: meters.pfnn.stats() } : null,
        timing: { ours: median(stats.ours), pfnn: median(stats.pfnn), readout: median(stats.ik), step: median(stats.step), rate: Math.max(0, 1 - lost / RATE_WINDOW),
          phys: P ? { g: median(stats.g), pi: median(stats.pi), sim: median(stats.sim) } : null } };
      post(msg, [fr.geno.buffer, fr.pfnn.buffer]);
      if (k % 60 === 0) post({ type: 'second', t: k / 60, ours: meters.ours.perSecond.at(-1) ?? null, pfnn: meters.pfnn.perSecond.at(-1) ?? null });
    }
    await yieldTurn();
  }
}

function gaitLabel(s) {
  const g = s.gait, H = 60, w = { stand: g.stand[H], walk: g.walk[H], jog: g.jog[H], crouch: g.crouch[H] };
  return Object.entries(w).sort((p, q) => q[1] - p[1])[0][0];
}

/** the same label from a phys/rt.mjs state (gait (120, 6) at the current frame) */
function gaitOfState(s) {
  const o = 6 * 60, w = { stand: s.gait[o], walk: s.gait[o + 1], jog: s.gait[o + 2], crouch: s.gait[o + 3] };
  return Object.entries(w).sort((p, q) => q[1] - p[1])[0][0];
}
