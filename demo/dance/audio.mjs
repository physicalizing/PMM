// The music features LDA reads, from any audio, in the browser: Chroma_0, Spectralflux_0 and Beatactivation_0 of
// Motorica's released audio29 features at 60 fps, reproduced from madmom (filterbanks in data/audio.json, the beat
// network's weights in assets/beat_network.bin):
//   chroma0, flux  the magnitude STFT of the 48 kHz mono signal (frame 2048, hop 800, hann): the sum over the bins of
//                  pitch class 0 of 6 (madmom PitchClassProfileFilterbank), and the sum of positive first differences
//   beat           madmom RNNBeatProcessor at fps 60: 44.1 kHz mono, 3 STFTs (1024 / 2048 / 4096), 6-per-octave log
//                  filterbanks, log10(1 + x), positive differences; 8 bidirectional LSTMs (3 x 25, peepholes) averaged
// Frame t is centred on sample t * sr / 60 (zero padding outside the signal); madmom scales int16 audio by 1/32767,
// decoded audio is int16 / 32768, hence int16_scale.

export const FPS = 60;

/** iterative radix-2 FFT of a real frame -> magnitudes of bins 0 .. n/2 - 1 */
export class FFT {
  constructor(n) {
    this.n = n;
    this.re = new Float64Array(n);
    this.im = new Float64Array(n);
    this.rev = new Uint32Array(n);
    const bits = Math.log2(n);
    for (let i = 0; i < n; i++) { let r = 0; for (let b = 0; b < bits; b++) r |= ((i >> b) & 1) << (bits - 1 - b); this.rev[i] = r; }
    this.cos = new Float64Array(n / 2);
    this.sin = new Float64Array(n / 2);
    for (let i = 0; i < n / 2; i++) { this.cos[i] = Math.cos((2 * Math.PI * i) / n); this.sin[i] = -Math.sin((2 * Math.PI * i) / n); }
    this.win = new Float64Array(n);
    for (let i = 0; i < n; i++) this.win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (n - 1)); // numpy.hanning
  }

  /** magnitudes (n/2) of the windowed frame of `sig` centred on sample `ref` (zero padded), times `scale` */
  frameMag(sig, ref, scale, out) {
    const { n, re, im, rev, win } = this, start = ref - n / 2;
    for (let i = 0; i < n; i++) {
      const s = start + i, x = s >= 0 && s < sig.length ? sig[s] : 0;
      re[rev[i]] = x * win[i] * scale;
      im[rev[i]] = 0;
    }
    for (let size = 2; size <= n; size *= 2) {
      const half = size / 2, step = n / size;
      for (let i = 0; i < n; i += size)
        for (let j = 0, k = 0; j < half; j++, k += step) {
          const a = i + j, b = a + half, wr = this.cos[k], wi = this.sin[k];
          const tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
          re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        }
    }
    for (let k = 0; k < n / 2; k++) out[k] = Math.hypot(re[k], im[k]);
    return out;
  }
}

export const numFrames = (len, sr) => Math.ceil(len / (sr / FPS));

/** Chroma_0 and Spectralflux_0 of a 48 kHz mono signal (Float32Array), 60 fps */
export function chromaFlux(cfg, sig, onProgress = () => {}) {
  const sr = cfg.spec.sample_rate, hop = sr / FPS, n = numFrames(sig.length, sr), fft = new FFT(cfg.spec.frame_size), nb = cfg.spec.frame_size / 2;
  const chroma = new Float32Array(n), flux = new Float32Array(n), bins = cfg.spec.pcp6_class0_bins;
  let cur = new Float64Array(nb), prev = new Float64Array(nb);
  for (let t = 0; t < n; t++) {
    fft.frameMag(sig, Math.floor(t * hop), cfg.int16_scale, cur);
    let c = 0;
    for (const k of bins) c += cur[k];
    chroma[t] = c;
    if (t > 0) { let f = 0; for (let k = 0; k < nb; k++) { const d = cur[k] - prev[k]; if (d > 0) f += d; } flux[t] = f; }
    [cur, prev] = [prev, cur];
    if (t % 500 === 0) onProgress(t / n);
  }
  return { chroma, flux, n };
}

/** madmom's RNNBeatProcessor input of a 44.1 kHz mono signal: (n, 266) [spec, diff] per frame size */
export function beatInput(cfg, sig, onProgress = () => {}) {
  const sr = cfg.beat.sample_rate, hop = sr / FPS, n = numFrames(sig.length, sr), fbs = cfg.beat.filterbanks;
  const dims = fbs.map((fb) => fb.length), D = 2 * dims.reduce((a, b) => a + b, 0), X = new Float32Array(n * D);
  let off = 0;
  cfg.beat.frame_sizes.forEach((fs, r) => {
    const fft = new FFT(fs), mag = new Float64Array(fs / 2), fb = fbs[r], nb = fb.length;
    const cur = new Float64Array(nb), prev = new Float64Array(nb);
    for (let t = 0; t < n; t++) {
      fft.frameMag(sig, Math.floor(t * hop), cfg.int16_scale, mag);
      for (let j = 0; j < nb; j++) {
        const [k0, w] = fb[j];
        let s = 0;
        for (let k = 0; k < w.length; k++) s += w[k] * mag[k0 + k];
        cur[j] = Math.log10(s + cfg.beat.log_add);
      }
      const o = t * D + off;
      for (let j = 0; j < nb; j++) { X[o + j] = cur[j]; X[o + nb + j] = t > 0 ? Math.max(0, cur[j] - prev[j]) : 0; }
      prev.set(cur);
      if (t % 500 === 0) onProgress((r + t / n) / fbs.length);
    }
    off += 2 * nb;
  });
  return { X, n, D };
}

/** the BLSTM ensemble (beatnet.bin) on (n, D) inputs -> the mean beat activation (n) */
export function beatNet(cfg, weights, X, n, onProgress = () => {}, nets = cfg.beatnet.nets) {
  const L = cfg.beatnet.layout, get = (k) => weights.subarray(L[k][0] / 4, L[k][0] / 4 + L[k][1].reduce((a, b) => a * b, 1));
  const act = new Float64Array(n);
  nets.forEach((net, ni) => {
    let x = X, din = net.layers[0].inputs;
    for (const layer of net.layers) {
      const H = layer.hidden, out = new Float32Array(n * 2 * H);
      layer.dirs.forEach((key, di) => lstm(x, n, din, get(`${key}_W`), get(`${key}_R`), get(`${key}_b`), get(`${key}_P`), H, di === 1, out, di * H, 2 * H));
      x = out;
      din = 2 * H;
    }
    const W = get(`${net.out}_W`), b = get(`${net.out}_b`)[0];
    for (let t = 0; t < n; t++) {
      let s = b;
      for (let j = 0; j < din; j++) s += x[t * din + j] * W[j];
      act[t] += 1 / (1 + Math.exp(-s));
    }
    onProgress((ni + 1) / nets.length);
  });
  const out = new Float32Array(n);
  for (let t = 0; t < n; t++) out[t] = act[t] / nets.length;
  return out;
}

/** one LSTM direction (madmom LSTMLayer): gates [i f c o] in W (din, 4H) / R (H, 4H) / b, peepholes [i f o] */
function lstm(X, n, din, W, R, b, P, H, reverse, out, oo, ostride) {
  const z = new Float64Array(4 * H), h = new Float64Array(H), c = new Float64Array(H), G = 4 * H;
  for (let s = 0; s < n; s++) {
    const t = reverse ? n - 1 - s : s, xo = t * din;
    for (let g = 0; g < G; g++) z[g] = b[g];
    for (let k = 0; k < din; k++) {
      const xv = X[xo + k];
      if (xv === 0) continue;
      const wo = k * G;
      for (let g = 0; g < G; g++) z[g] += xv * W[wo + g];
    }
    for (let k = 0; k < H; k++) {
      const hv = h[k];
      if (hv === 0) continue;
      const ro = k * G;
      for (let g = 0; g < G; g++) z[g] += hv * R[ro + g];
    }
    for (let j = 0; j < H; j++) {
      const ig = sig(z[j] + c[j] * P[j]), fg = sig(z[H + j] + c[j] * P[H + j]), cell = Math.tanh(z[2 * H + j]);
      c[j] = cell * ig + c[j] * fg;
      const og = sig(z[3 * H + j] + c[j] * P[2 * H + j]);
      h[j] = Math.tanh(c[j]) * og;
      out[t * ostride + oo + j] = h[j];
    }
  }
}
const sig = (x) => 1 / (1 + Math.exp(-x));

/** all three channels at 60 fps: music (n, 3) = [Chroma_0, Spectralflux_0, Beatactivation_0], as the library's columns */
export function features(cfg, weights, sig48, sig44, onProgress = () => {}) {
  const t0 = performance.now();
  const cf = chromaFlux(cfg, sig48, (f) => onProgress(0.1 * f, 'spectrum'));
  const bi = beatInput(cfg, sig44, (f) => onProgress(0.1 + 0.15 * f, 'beat spectra'));
  const act = beatNet(cfg, weights, bi.X, bi.n, (f) => onProgress(0.25 + 0.75 * f, 'beat network'));
  const n = Math.min(cf.n, bi.n), music = new Float32Array(n * 3);
  for (let t = 0; t < n; t++) { music[3 * t] = cf.chroma[t]; music[3 * t + 1] = cf.flux[t]; music[3 * t + 2] = act[t]; }
  return { music, n, ms: performance.now() - t0 };
}

/** beats for display: local maxima of the activation above `thr`, at least `gap` frames apart (frame indices) */
export function peaks(act, n, thr = 0.3, gap = 12) {
  const out = [];
  for (let t = 1; t < n - 1; t++) {
    if (act[t] < thr || act[t] < act[t - 1] || act[t] < act[t + 1]) continue;
    if (out.length && t - out[out.length - 1] < gap) { if (act[t] > act[out[out.length - 1]]) out[out.length - 1] = t; continue; }
    out.push(t);
  }
  return out;
}

/** the liveliest window of `len` 60 fps frames (mean beat activation + standardised flux), on whole seconds, avoiding
 * the first / last 2 s when the track allows */
export function livelyStart(music, n, len) {
  if (n <= len) return 0;
  let mf = 0, sf = 0;
  for (let t = 0; t < n; t++) mf += music[3 * t + 1];
  mf /= n;
  for (let t = 0; t < n; t++) sf += (music[3 * t + 1] - mf) ** 2;
  sf = Math.sqrt(sf / n) || 1;
  const score = new Float64Array(n + 1);
  for (let t = 0; t < n; t++) score[t + 1] = score[t] + music[3 * t + 2] + 0.25 * (music[3 * t + 1] - mf) / sf;
  const lo = Math.min(2 * FPS, n - len), hi = Math.max(lo, n - len - 2 * FPS);
  let best = lo, bs = -Infinity;
  for (let s = lo; s <= hi; s += FPS) { const v = score[s + len] - score[s]; if (v > bs) { bs = v; best = s; } }
  return best;
}
