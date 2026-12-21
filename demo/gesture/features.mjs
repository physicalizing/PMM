// G's 770-d audio rows of a user's clip: HuBERT hidden_states[9] + log-RMS energy + spectral flux at 30 fps, normalised
// as the training data. The network (hubert.onnx) maps a z-normalised chunk to (T, 768); everything around it is here.
//
//   rows = await extract(wav16k, runHubert, nFrames, { mean, std, onProgress })   // Float32Array(nFrames * 770)
//
// wav16k: Float32Array, 16 kHz mono in [-1, 1]; runHubert(seg Float32Array) -> {data Float32Array(T * 768), T}.

export const SR = 16000, FPS = 30, CHUNK = SR * 20, CTX = SR * 2, HOP = SR / 100, WIN = 512, DIM = 770, NH = 768;

/** HuBERT runs on 20 s chunks with 2 s of context on each side (shorter than 800 samples: skipped) */
export function chunks(n) {
  const out = [];
  for (let s0 = 0; s0 < n; s0 += CHUNK) {
    const lo = Math.max(0, s0 - CTX), hi = Math.min(n, s0 + CHUNK + CTX);
    if (hi - lo >= 800) out.push({ s0, lo, hi, end: Math.min(n, s0 + CHUNK) });
  }
  return out;
}

/** Wav2Vec2FeatureExtractor's normalisation of one chunk: (x - mean) / (std + 1e-7), population std */
export function normalizeChunk(wav, lo, hi) {
  let m = 0;
  for (let i = lo; i < hi; i++) m += wav[i];
  m /= hi - lo;
  let v = 0;
  for (let i = lo; i < hi; i++) v += (wav[i] - m) ** 2;
  const s = Math.sqrt(v / (hi - lo)) + 1e-7, out = new Float32Array(hi - lo);
  for (let i = lo; i < hi; i++) out[i - lo] = (wav[i] - m) / s;
  return out;
}

/** np.interp(x, xp, fp) for sorted x: linear inside, the end values outside; fp read as fp[k * stride + off] */
function interp(x, xp, fp, stride, off, out, ostride, ooff) {
  let k = 0;
  const n = xp.length;
  for (let i = 0; i < x.length; i++) {
    const t = x[i];
    let v;
    if (t <= xp[0]) v = fp[off];
    else if (t >= xp[n - 1]) v = fp[(n - 1) * stride + off];
    else {
      while (xp[k + 1] < t) k++;
      const a = (t - xp[k]) / (xp[k + 1] - xp[k]);
      v = fp[k * stride + off] + a * (fp[(k + 1) * stride + off] - fp[k * stride + off]);
    }
    out[i * ostride + ooff] = v;
  }
}

// ---- prosody: log-RMS energy and spectral flux at 100 Hz (Hann 512, hop 160), interpolated to 30 fps
const HANN = Float64Array.from({ length: WIN }, (_, n) => 0.5 - 0.5 * Math.cos((2 * Math.PI * n) / (WIN - 1))); // np.hanning
const BITREV = (() => { const r = new Uint16Array(WIN), b = Math.log2(WIN); for (let i = 0; i < WIN; i++) { let x = i, y = 0; for (let k = 0; k < b; k++) { y = (y << 1) | (x & 1); x >>= 1; } r[i] = y; } return r; })();
const COS = Float64Array.from({ length: WIN / 2 }, (_, k) => Math.cos((-2 * Math.PI * k) / WIN));
const SIN = Float64Array.from({ length: WIN / 2 }, (_, k) => Math.sin((-2 * Math.PI * k) / WIN));

/** |rfft(x)| of WIN real samples -> mag[0 .. WIN/2] (iterative radix-2) */
function rfftAbs(x, re, im, mag) {
  for (let i = 0; i < WIN; i++) { re[BITREV[i]] = x[i]; im[BITREV[i]] = 0; }
  for (let size = 2; size <= WIN; size *= 2) {
    const half = size / 2, step = WIN / size;
    for (let s = 0; s < WIN; s += size) {
      for (let k = 0; k < half; k++) {
        const c = COS[k * step], sn = SIN[k * step], a = s + k, b = a + half;
        const tr = re[b] * c - im[b] * sn, ti = re[b] * sn + im[b] * c;
        re[b] = re[a] - tr; im[b] = im[a] - ti;
        re[a] += tr; im[a] += ti;
      }
    }
  }
  for (let k = 0; k <= WIN / 2; k++) mag[k] = Math.hypot(re[k], im[k]);
}

/** prosody -> energy (n_frames), flux (n_frames) */
export function prosody(wav, nFrames) {
  const n = Math.max(1, Math.floor((wav.length - WIN) / HOP) + 1), nb = WIN / 2 + 1;
  const energy = new Float64Array(n), flux = new Float64Array(n), t100 = new Float64Array(n);
  const fr = new Float64Array(WIN), re = new Float64Array(WIN), im = new Float64Array(WIN), mag = new Float64Array(nb);
  let prev = new Float64Array(nb), cur = new Float64Array(nb);
  for (let i = 0; i < n; i++) {
    let e = 0;
    for (let k = 0; k < WIN; k++) { const v = wav[Math.min(i * HOP + k, wav.length - 1)] * HANN[k]; fr[k] = v; e += v * v; }
    energy[i] = Math.log(Math.sqrt(e / WIN) + 1e-5);
    rfftAbs(fr, re, im, mag);
    let f = 0;
    for (let k = 0; k < nb; k++) { cur[k] = Math.log1p(mag[k] * 10); if (i) f += Math.max(cur[k] - prev[k], 0); }
    flux[i] = i ? f / nb : 0;
    [prev, cur] = [cur, prev];
    t100[i] = (i * HOP + WIN / 2) / SR;
  }
  const t30 = Float64Array.from({ length: nFrames }, (_, i) => i / FPS);
  const out = { energy: new Float64Array(nFrames), flux: new Float64Array(nFrames) };
  interp(t30, t100, energy, 1, 0, out.energy, 1, 0);
  interp(t30, t100, flux, 1, 0, out.flux, 1, 0);
  return out;
}

/** round to the nearest float16 (ties to even), as numpy's astype(float16) of the normalised rows */
export function f16round(x) {
  if (x === 0 || !Number.isFinite(x)) return x;
  const a = Math.abs(x);
  if (a >= 65520) return Math.sign(x) * Infinity;
  let e = Math.floor(Math.log2(a));
  if (2 ** e > a) e--;
  else if (2 ** (e + 1) <= a) e++;
  const q = 2 ** (Math.max(e, -14) - 10), v = a / q;
  let r = Math.round(v);
  if (r - v === 0.5 && r % 2) r -= 1; // Math.round rounds .5 up: ties to even
  return Math.sign(x) * r * q;
}

/**
 * The rows of a whole clip. runHubert(seg) -> {data, T} for each chunk; mean / std: g_meta's audio statistics (the
 * library's normalisation, clipped to +-20 and stored as float16 like the shipped rows). onProgress(done, total chunks).
 */
export async function extract(wav, runHubert, nFrames, { mean, std, onProgress = () => {} } = {}) {
  const cs = chunks(wav.length), H = [], tH = [];
  for (let c = 0; c < cs.length; c++) {
    const { s0, lo, hi, end } = cs[c];
    const { data, T } = await runHubert(normalizeChunk(wav, lo, hi));
    for (let k = 0; k < T; k++) {
      const t = (lo + 320 * k + 200) / SR;
      if (t >= s0 / SR && t < end / SR) { H.push(data.subarray(k * NH, (k + 1) * NH)); tH.push(t); }
    }
    onProgress(c + 1, cs.length);
  }
  const Hf = new Float32Array(H.length * NH);
  H.forEach((h, k) => Hf.set(h, k * NH));
  const t30 = Float64Array.from({ length: nFrames }, (_, i) => i / FPS), xp = Float64Array.from(tH);
  const raw = new Float64Array(nFrames * DIM);
  for (let d = 0; d < NH; d++) interp(t30, xp, Hf, NH, d, raw, DIM, d);
  const p = prosody(wav, nFrames);
  for (let i = 0; i < nFrames; i++) { raw[i * DIM + NH] = Math.fround(p.energy[i]); raw[i * DIM + NH + 1] = Math.fround(p.flux[i]); }
  const rows = new Float32Array(nFrames * DIM);
  for (let i = 0; i < nFrames; i++) {
    for (let d = 0; d < DIM; d++) {
      const x = d < NH ? Math.fround(raw[i * DIM + d]) : raw[i * DIM + d]; // the training features were stored as float32
      rows[i * DIM + d] = f16round(Math.min(20, Math.max(-20, (x - mean[d]) / std[d])));
    }
  }
  return rows;
}

/** 20 Hz loudness envelope (u8, the cards' waveform) of 16 kHz mono */
export function envelope(wav) {
  const n = Math.floor(wav.length / 800), env = new Float64Array(n);
  for (let i = 0; i < n; i++) { let s = 0; for (let k = 0; k < 800; k++) s += wav[i * 800 + k] ** 2; env[i] = Math.sqrt(s / 800); }
  const sorted = Float64Array.from(env).sort(), p99 = sorted[Math.min(n - 1, Math.floor(0.99 * n))] || 1e-6;
  return Array.from(env, (x) => Math.round(255 * Math.min(1, x / Math.max(p99, 1e-6))));
}
