// One G sampler (export_web.GSampler: the whole 4-step DDPM, batch 1) in a worker of its own, so the characters' G calls
// of a block run in parallel (the simulation worker keeps a pool of these, shared/runtime.mjs ortThreads splits the
// cores). Messages: {type: 'load', bytes, threads, ep, dims} -> {type: 'ready', ms}; {type: 'run', id, past, traj_pose,
// traj_trans, noise} -> {type: 'x', id, x, ms}.

import { ORT_URL } from '../shared/runtime.mjs';

let ort, sess, dims;

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') {
      ort = await import(`${ORT_URL}${m.ep === 'webgpu' ? 'ort.webgpu.min.mjs' : 'ort.wasm.min.mjs'}`);
      ort.env.wasm.numThreads = m.threads;
      ort.env.wasm.wasmPaths = ORT_URL;
      dims = m.dims;
      const t0 = performance.now();
      sess = await ort.InferenceSession.create(m.bytes, { executionProviders: [m.ep], graphOptimizationLevel: 'all',
        ...(m.ep === 'webgpu' ? { preferredOutputLocation: 'cpu' } : {}) });
      // one warm-up run (the first run of a session plans its memory)
      await run({ past: new Float32Array(dims.J * 6 * dims.K), traj_pose: new Float32Array(6 * dims.F), traj_trans: new Float32Array(2 * dims.F),
        noise: new Float32Array(4 * dims.J * 6 * (dims.K + dims.F)) });
      self.postMessage({ type: 'ready', ms: performance.now() - t0, threads: ort.env.wasm.numThreads, ep: m.ep });
    } else if (m.type === 'run') {
      const t0 = performance.now();
      const x = await run(m);
      self.postMessage({ type: 'x', id: m.id, x, ms: performance.now() - t0 }, [x.buffer]);
    }
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) });
  }
};

async function run(f) {
  const { J, K, F } = dims, T = K + F;
  const out = await sess.run({
    past: new ort.Tensor('float32', f.past, [1, J, 6, K]), traj_pose: new ort.Tensor('float32', f.traj_pose, [1, 6, F]),
    traj_trans: new ort.Tensor('float32', f.traj_trans, [1, 2, F]), noise: new ort.Tensor('float32', f.noise, [4, 1, J, 6, T]),
  });
  return Float32Array.from(out.x.data);
}
