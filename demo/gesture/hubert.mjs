// The audio rows of a user's clip in a worker of their own, loaded only when the user adds a clip: HuBERT up to layer 9
// (assets/hubert.onnx.gz, 136 MB, cached after the first time) on WebGPU, else WebAssembly, and the rest of the feature
// pipeline in features.mjs.
//
// Messages in:  load {url, ep: 'webgpu' | 'wasm'}      extract {id, wav (16 kHz mono), nFrames, mean, std}
// Messages out: progress {stage: 'download' | 'extract', ...}, ready {ep}, rows {id, rows, ms, netMs, ep}, error

import { fetchBytes } from '../shared/fetch.mjs';
import { loadOrt, ortThreads, session } from '../shared/runtime.mjs';
import { extract } from './features.mjs';

let ort, sess, ep;
const post = (m, t) => self.postMessage(m, t || []);

self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (m.type === 'load') {
      ep = m.ep === 'wasm' || !self.navigator?.gpu ? 'wasm' : 'webgpu';
      const bytes = await fetchBytes(m.url, (got, total) => post({ type: 'progress', stage: 'download', got, total }));
      post({ type: 'progress', stage: 'session', ep });
      ort = await loadOrt({ ep, threads: ortThreads(1) });
      ort.env.logLevel = 'error'; // the WebGPU EP warns (console.error) that shape ops stay on the CPU, as intended
      try {
        sess = await session(ort, bytes, { ep, logSeverityLevel: 3 });
      } catch (err) { // no usable adapter: the WebAssembly backend of the same bundle
        if (ep !== 'webgpu') throw err;
        console.warn('hubert: WebGPU failed, using WebAssembly', err);
        ep = 'wasm';
        sess = await session(ort, bytes, { ep, logSeverityLevel: 3 });
      }
      post({ type: 'ready', ep });
    } else if (m.type === 'extract') {
      const t0 = performance.now();
      let netMs = 0;
      const run = async (seg) => {
        const a = performance.now();
        const h = (await sess.run({ wav: new ort.Tensor('float32', seg, [1, seg.length]) })).h;
        netMs += performance.now() - a;
        return { data: h.data, T: h.dims[1] };
      };
      const rows = await extract(m.wav, run, m.nFrames, { mean: m.mean, std: m.std, onProgress: (done, total) => post({ type: 'progress', stage: 'extract', done, total }) });
      post({ type: 'rows', id: m.id, rows, ms: performance.now() - t0, netMs, ep }, [rows.buffer]);
    }
  } catch (err) {
    post({ type: 'error', message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) });
  }
};
