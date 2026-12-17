// Downloads with progress, the browser's Cache API in front (a model downloads once), and gzip inflated on arrival:
// static hosts (HF Spaces, python http.server) serve .gz files as opaque bytes, so the exports are gzipped files and the
// page inflates them itself (DecompressionStream). Works in the page and in workers.
//
// Cache: one cache per export version (CACHE). Files are keyed by URL, so an export written to a new directory or with a
// new file name is fetched again; overwriting a file in place needs ?v=... on the URL or a CACHE bump. With a manifest
// (not shipped in this release) the page puts every file into the cache first, each with its hash (HASH_HEADER), and
// drops the ones whose hash changed: then everything, the .json descriptors too, comes from the cache.

export const CACHE = 'pmm-loco-demo-v1'; // bump after replacing a model file in place
export const HASH_HEADER = 'x-pmm-hash';
// meta.json and other small descriptors are fetched fresh unless the prefetch cached them (with their hash); a miss is
// never stored (they name the big files, which are)
const NO_CACHE = /\.json(\?|$)/;

async function openCache() {
  try { return await caches.open(CACHE); } catch { return null; }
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
    const r = await fetch(url, { cache: json ? 'no-cache' : 'default' });
    if (!r.ok) throw new Error(`${url.split('/').pop()}: HTTP ${r.status}`);
    const total = Number(r.headers.get('content-length')) || 0;
    const reader = r.body.getReader(), chunks = [];
    let got = 0;
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      chunks.push(value);
      got += value.byteLength;
      onProgress(got, Math.max(total, got), false);
    }
    blob = new Blob(chunks);
    if (cache && !json) {
      try { await cache.put(url, new Response(blob, { headers: { 'content-type': 'application/octet-stream' } })); } catch { /* quota: run uncached */ }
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
