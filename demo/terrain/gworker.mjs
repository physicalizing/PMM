// One G sampler (the whole 4-step DDPM with the trajectory heights, batch 1) in a worker
// of its own, so the characters' G calls of a block run in parallel (../loco/gworker.mjs with the extra input).
// Messages: {type: 'load', bytes, threads, ep, dims} -> {type: 'ready', ms}; {type: 'run', past, traj_pose, traj_trans,
// traj_height, noise} -> {type: 'x', x, ms}.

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
      const { J, K, F } = dims;
      await run({ past: new Float32Array(J * 6 * K), traj_pose: new Float32Array(6 * F), traj_trans: new Float32Array(2 * F),
        traj_height: new Float32Array(3 * F), noise: new Float32Array(4 * J * 6 * (K + F)) }); // the first run plans memory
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
    traj_trans: new ort.Tensor('float32', f.traj_trans, [1, 2, F]), traj_height: new ort.Tensor('float32', f.traj_height, [1, 3, F]),
    noise: new ort.Tensor('float32', f.noise, [4, 1, J, 6, T]),
  });
  return Float32Array.from(out.x.data);
}
