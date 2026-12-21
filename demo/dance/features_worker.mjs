// Music features of an uploaded track (dance/audio.mjs) off the main thread. The page decodes and resamples (Web Audio
// lives on the main thread only) and posts {sig48, sig44}; this worker answers with {music (n, 3), n, ms}.
//   in: {type: 'features', id, base, sig48, sig44}     out: {type: 'progress', id, frac, text} | {type: 'features', id, ...}

import { fetchBytes, f32 } from '../shared/fetch.mjs';
import { features } from './audio.mjs';

let cfg = null, weights = null;
self.onmessage = async (e) => {
  const m = e.data;
  try {
    if (!cfg) {
      cfg = JSON.parse(new TextDecoder().decode(await fetchBytes(new URL('audio.json', m.base).href)));
      weights = Float32Array.from(f32(await fetchBytes(new URL(cfg.beatnet.file, m.base).href)));
    }
    const out = features(cfg, weights, m.sig48, m.sig44, (frac, text) => self.postMessage({ type: 'progress', id: m.id, frac, text }));
    self.postMessage({ type: 'features', id: m.id, ...out }, [out.music.buffer]);
  } catch (err) {
    self.postMessage({ type: 'error', id: m.id, message: (String(err) + (err?.stack && !String(err.stack).startsWith(String(err)) ? '\n' + err.stack : '')) });
  }
};
