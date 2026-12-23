// Downloads with progress, the browser's Cache API in front (a model downloads once), and gzip inflated on arrival:
// static hosts (HF Spaces, python http.server) serve .gz files as opaque bytes, so the exports are gzipped files and the
// page inflates them itself (DecompressionStream). Works in the page and in workers.
//
// Where a file comes from: shared/manifest.json lists the data files (path, bytes, sha256). An entry with `remote` is not
// in this folder: it is read from the address `remotes` gives under that name (the networks' or the assets' Hugging Face
// repository), unless demo/download.py fetched it (shared/local.json lists those).
//
// A server that stops answering (no byte for STALL_MS, or MIRROR_MS where there is a second source) is given up. The
// files of this folder are in the GitHub repository too: the hosted demo then reads them from there (MIRROR), and so
// does every later one of the same page.
//
// Cache: files are keyed by their URL here, wherever they came from. shared/prefetch.mjs puts a page's files into the
// cache first, each with its hash (HASH_HEADER), and drops the ones whose hash changed; without it a file replaced in
// place needs ?v=... on the URL or another CACHE name.

export const CACHE = 'pmm-demo';
export const HASH_HEADER = 'x-pmm-hash';
export const ROOT = new URL('../', import.meta.url).href; // demo/
// meta.json and other small descriptors are fetched fresh unless the prefetch cached them (with their hash); a miss is
// never stored (they name the big files, which are)
const NO_CACHE = /\.json(\?|$)/;
const RETRIES = 3;
const STALL_MS = 10000, MIRROR_MS = 4000;
const MIRROR = 'https://raw.githubusercontent.com/physicalizing/PMM/main/demo/';
const HOSTED = (self.location?.hostname ?? '').endsWith('.hf.space');
let down = false; // the Space's file server did not answer: straight to the mirror

async function openCache() {
  try { return await caches.open(CACHE); } catch { return null; } // no Cache API over plain http (except localhost)
}

let listed = null;
/** The manifest, read once: {files: Map(url -> entry)}; entry.source = the URL to download it from. Null without one. */
export function manifest() {
  return (listed ??= (async () => {
    const read = async (path) => { const r = await fetch(ROOT + path, { cache: 'no-cache' }); return r.ok ? r.json() : null; };
    try {
      const m = await read('shared/manifest.json');
      if (!m) return null;
      const local = new Set(m.remotes ? (await read('shared/local.json')) ?? [] : []);
      const at = (e) => e.url ?? ROOT + e.path;
      return { files: new Map(m.files.map((e) => [at(e), { ...e, source: e.remote && !local.has(e.path) ? m.remotes[e.remote] + e.path : at(e) }])) };
    } catch { return null; }
  })());
}

/** One download: the body as a Blob; onProgress(received, total). `bytes`: the expected size, checked. */
export async function download(source, opts = {}) {
  const mirror = HOSTED && source.startsWith(ROOT) ? MIRROR + source.slice(ROOT.length) : null;
  if (!mirror) return get(source, opts);
  if (!down) {
    try { return await get(source, opts, MIRROR_MS); } catch (err) {
      console.warn(`${source.split('/').pop()}: ${err.stalled ? 'the Space\'s file server is not answering' : err.message}; reading it from GitHub`);
      down ||= !!err.stalled;
    }
  }
  // the size is checked against the manifest: the repository may be ahead of this page
  return get(mirror, { ...opts, bytes: opts.bytes || (await manifest())?.files.get(source)?.bytes || 0 });
}

async function get(source, { bytes = 0, cache = 'default', onProgress = () => {} } = {}, stall = STALL_MS) {
  const ctl = new AbortController(), name = source.split('/').pop(), chunks = [];
  let timer = 0, got = 0;
  const alive = () => { clearTimeout(timer); timer = setTimeout(() => ctl.abort(), stall); };
  try {
    alive();
    const r = await fetch(source, { cache, signal: ctl.signal });
    if (!r.ok) throw new Error(`${name}: HTTP ${r.status}`);
    const total = bytes || Number(r.headers.get('content-length')) || 0, reader = r.body.getReader();
    for (;;) {
      alive();
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      onProgress(got, Math.max(total, got));
    }
  } catch (err) {
    if (!ctl.signal.aborted) throw err;
    throw Object.assign(new Error(`${name}: ${new URL(source).hostname} is not answering, please try again in a few minutes`), { stalled: true });
  } finally { clearTimeout(timer); }
  if (bytes && got !== bytes) throw new Error(`${source.split('/').pop()}: ${got} of ${bytes} bytes`);
  return new Blob(chunks);
}

/** Bytes of `url` (inflated if gzipped). onProgress(received, total, cached) while downloading. */
export async function fetchBytes(url, onProgress = () => {}) {
  url = new URL(url, self.location?.href ?? undefined).href;
  const json = NO_CACHE.test(url), cache = await openCache();
  let blob = null;
  if (cache) {
    const hit = await cache.match(url);
    if (hit) {
      blob = await hit.blob();
      onProgress(blob.size, blob.size, true);
    }
  }
  if (!blob) {
    const e = (await manifest())?.files.get(url), remote = !!e && e.source !== url;
    for (let k = 1; !blob; k++) {
      try {
        blob = await download(e?.source ?? url, { bytes: remote ? e.bytes : 0, cache: json ? 'no-cache' : 'default', onProgress: (r, t) => onProgress(r, t, false) });
      } catch (err) {
        if (!remote || k >= RETRIES) throw err;
        await new Promise((r) => setTimeout(r, 500 * k));
      }
    }
    if (cache && !json) {
      try { await cache.put(url, new Response(blob, { headers: { 'content-type': 'application/octet-stream', ...(remote ? { [HASH_HEADER]: e.sha256 } : {}) } })); } catch { /* quota: run uncached */ }
    }
  }
  const head = new Uint8Array(await blob.slice(0, 2).arrayBuffer());
  if (head[0] === 0x1f && head[1] === 0x8b) return new Uint8Array(await new Response(blob.stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
  return new Uint8Array(await blob.arrayBuffer());
}

export async function fetchJSON(url) {
  return JSON.parse(new TextDecoder().decode(await fetchBytes(url)));
}

/**
 * Downloads several files in parallel with one combined progress: files = {key: url}; onProgress(frac, mb, totalMb) where
 * frac counts bytes against the sizes the server announced (or `sizes` = {key: bytes}, e.g. from meta.json, when it
 * does not). Returns {key: Uint8Array}.
 */
export async function fetchAll(files, onProgress = () => {}, sizes = {}) {
  const got = {}, tot = {};
  const report = () => {
    const g = Object.values(got).reduce((a, b) => a + b, 0), t = Object.keys(files).reduce((a, k) => a + Math.max(tot[k] || sizes[k] || 0, got[k] || 0), 0);
    onProgress(t ? g / t : 0, g / 1e6, t / 1e6);
  };
  const out = await Promise.all(Object.entries(files).map(async ([k, u]) => [k, await fetchBytes(u, (r, t) => { got[k] = r; tot[k] = t; report(); })]));
  return Object.fromEntries(out);
}

/** A typed view of little-endian bytes: f32(bytes), f64(bytes), i32(bytes), u16(bytes) — copies only if misaligned. */
const view = (T) => (b, off = 0, n) => {
  const len = n ?? (b.byteLength - off) / T.BYTES_PER_ELEMENT;
  const start = b.byteOffset + off;
  return start % T.BYTES_PER_ELEMENT === 0 ? new T(b.buffer, start, len) : new T(b.slice(off, off + len * T.BYTES_PER_ELEMENT).buffer);
};
export const f32 = view(Float32Array), f64 = view(Float64Array), i32 = view(Int32Array), u16 = view(Uint16Array), u32 = view(Uint32Array);
