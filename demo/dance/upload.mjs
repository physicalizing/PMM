// An uploaded track, in the page: decode (any format the browser plays), mono, resampled to the two rates the features
// use (48 kHz: chroma / flux as Motorica's wavs; 44.1 kHz: madmom's beat network), the features in features_worker.mjs,
// and a WAV of the chosen window for playback. Nothing leaves the browser.

const SR48 = 48000, SR44 = 44100;
let fw = null, nextId = 0;
const pending = new Map();

/** File | Blob | ArrayBuffer -> {sig48, sig44, seconds}: Web Audio decodes at the context's rate (that is the
 * resampling) and the channels are averaged as madmom's remix does */
export async function decode(input) {
  const buf = input instanceof ArrayBuffer ? input : await input.arrayBuffer();
  const at = async (sr) => {
    const ab = await new OfflineAudioContext(1, 1, sr).decodeAudioData(buf.slice(0));
    const out = new Float32Array(ab.length);
    for (let c = 0; c < ab.numberOfChannels; c++) { const x = ab.getChannelData(c); for (let i = 0; i < out.length; i++) out[i] += x[i] / ab.numberOfChannels; }
    // madmom reads (ffmpeg-resampled) audio as int16: round and clip as that does. Resampling a loud 48 kHz track
    // overshoots full scale; without the clip the beat network differs on those passages (3 of the 6 checked takes)
    for (let i = 0; i < out.length; i++) out[i] = Math.max(-32768, Math.min(32767, Math.round(out[i] * 32768))) / 32768;
    return out;
  };
  const sig48 = await at(SR48), sig44 = await at(SR44);
  return { sig48, sig44, seconds: sig48.length / SR48 };
}

/** features of decoded signals in the worker: -> {music (n, 3) at 60 fps, n, ms}; onProgress(frac, text) */
export function analyse(base, sig48, sig44, onProgress = () => {}) {
  if (!fw) {
    fw = new Worker(new URL('./features_worker.mjs', import.meta.url), { type: 'module' });
    fw.onmessage = (e) => {
      const m = e.data, p = pending.get(m.id);
      if (!p) return;
      if (m.type === 'progress') p.onProgress(m.frac, m.text);
      else { pending.delete(m.id); m.type === 'error' ? p.reject(new Error(m.message)) : p.resolve(m); }
    };
  }
  const id = ++nextId;
  return new Promise((resolve, reject) => {
    pending.set(id, { resolve, reject, onProgress });
    const a = sig48.slice(), b = sig44.slice();
    fw.postMessage({ type: 'features', id, base, sig48: a, sig44: b }, [a.buffer, b.buffer]);
  });
}

/** a mono 16-bit WAV of sig (sample rate sr) from second t0 for `seconds`, as a blob URL (the player's clock) */
export function wavWindow(sig, sr, t0, seconds) {
  const a = Math.max(0, Math.round(t0 * sr)), n = Math.max(0, Math.min(sig.length - a, Math.round(seconds * sr)));
  const buf = new ArrayBuffer(44 + 2 * n), v = new DataView(buf), str = (o, s) => [...s].forEach((ch, i) => v.setUint8(o + i, ch.charCodeAt(0)));
  str(0, 'RIFF'); v.setUint32(4, 36 + 2 * n, true); str(8, 'WAVEfmt '); v.setUint32(16, 16, true); v.setUint16(20, 1, true); v.setUint16(22, 1, true);
  v.setUint32(24, sr, true); v.setUint32(28, 2 * sr, true); v.setUint16(32, 2, true); v.setUint16(34, 16, true); str(36, 'data'); v.setUint32(40, 2 * n, true);
  const pcm = new Int16Array(buf, 44);
  for (let i = 0; i < n; i++) pcm[i] = Math.max(-32768, Math.min(32767, Math.round(sig[a + i] * 32768)));
  return URL.createObjectURL(new Blob([buf], { type: 'audio/wav' }));
}
