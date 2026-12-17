// The browser port headless in Node on a scripted input (all four characters, the page's own seeded noise): writes
// every character's qpos at every 60 Hz step, the reference the offline loop is checked against
// (inference/parity.py; inference/test/golden_web.npz is this script's output, converted by inference/test/golden_to_npz.py).
//
//   cd demo && npm install && node loco/test/golden.mjs [out.json, default golden_web.json] [--seed 0]

import { readFileSync, writeFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { join, dirname } from 'node:path';
import { fileURLToPath } from 'node:url';
import loadMujoco from '@mujoco/mujoco';
import * as ort from 'onnxruntime-web';
import { modelFromMjb, session } from '../../shared/runtime.mjs';
import { buildLoco, buildStart, sessionInfer } from '../infer.mjs';
import { normalSource } from '../core.mjs';
import { Session, CHARS } from '../session.mjs';
import { InputScript } from '../control.mjs';

const SCRIPT = [{ t: 0, stick: [0, 0], gait: 'walk' }, { t: 0.5, stick: [0, 1] }, { t: 2.5, stick: [1, 0] }, { t: 4, stick: [0, 1], gait: 'run' },
  { t: 5.5, gait: 'sprint' }, { t: 7, stick: [-1, 0] }, { t: 8.5, stick: [0, 0], gait: 'walk' }, { t: 10, end: true }];

const args = process.argv.slice(2);
const out = args.find((a) => !a.startsWith('--') && args[args.indexOf(a) - 1] !== '--seed') || 'golden_web.json';
const seed = args.includes('--seed') ? Number(args[args.indexOf('--seed') + 1]) : 0;
const dir = join(dirname(fileURLToPath(import.meta.url)), '..', 'data', 'pmm');
const bytes = (f) => { const b = readFileSync(join(dir, f)); const u = f.endsWith('.gz') ? gunzipSync(b) : b; return new Uint8Array(u.buffer, u.byteOffset, u.byteLength); };
const meta = JSON.parse(readFileSync(join(dir, 'meta.json'), 'utf8'));
ort.env.wasm.numThreads = 4;
const mj = await loadMujoco();
const m = modelFromMjb(mj, bytes(meta.files.model), 'geno');
const L = buildLoco(meta, mj, m), start = buildStart(meta, bytes(meta.files.start));
const s = {};
for (const k of ['g_ours', 'g_base', 'pi', 'wm']) s[k] = await session(ort, bytes(meta.files[k]));
const infer = sessionInfer(ort, meta, { ours: s.g_ours, base: s.g_base, pi: s.pi, wm: s.wm });
const ses = new Session(L, infer, start, { show: CHARS, noise: normalSource(seed, meta.g.J_bank, meta.K + meta.F) });
const sc = new InputScript(SCRIPT, 'golden'), n = Math.round(sc.end * 60), qpos = [];
const t0 = performance.now();
for (let k = 0; k < n; k++) {
  sc.due(k / 60);
  await ses.tick({ stick: sc.stick, gait: sc.gait, facing: null });
  qpos.push(ses.rt.chars.map((c) => Array.from(L.qpos(c.state))));
}
writeFileSync(out, JSON.stringify({ modes: ses.rt.chars.map((c) => c.mode), script: SCRIPT, seed, seconds: sc.end, falls: ses.falls, qpos }));
console.log(`${n} steps in ${((performance.now() - t0) / 1000).toFixed(1)} s, falls ${JSON.stringify(ses.falls)} -> ${out}`);
