// The one-time download, per tab: before a page starts, every file of ITS task that it can fetch through
// shared/fetch.mjs (its folder's entries of the manifest, plus the shared ones: shared/, the CDN's MuJoCo binary) is
// put into the cache, so turning a feature on downloads nothing more; another tab downloads its own files the first
// time it is opened. The list is shared/manifest.json: path or url, bytes and sha256 of every data file the pages load,
// plus the CDN's MuJoCo binaries (3.17.0 for every tab, 3.11.0 with page "swim" for that tab only). While anything of
// this tab is missing, a modal over the page shows the total, the bytes done, a bar and the current file (an error
// offers Retry); when all is cached there is no modal, only the quick check.
//
//   await prefetch();      // in each page's main.mjs, right after chrome(): the page's own loads then hit the cache
//
// Cache: fetch.mjs's (CACHE), the same keys (absolute URLs); each entry carries its hash (HASH_HEADER), so a new version
// re-downloads only the files whose hash changed; entries of this demo that the manifest no longer lists, or with an
// old hash, are dropped. Downloads: POOL at a time, RETRIES tries each. No manifest, no Cache API (plain http on another
// machine's address, private mode) or ?noprefetch: nothing happens and the pages fetch as they go. Code (pages,
// three.js, the CDN's onnxruntime-web and MuJoCo glue) stays with the browser's HTTP cache.

import { CACHE, HASH_HEADER, ROOT, download, manifest } from './fetch.mjs';
import { el, TASKS } from './page.mjs';

const POOL = 4;
const RETRIES = 3;
const mb = (b) => (b / 1e6).toFixed(b < 1e8 ? 1 : 0);

let done = null;
/** resolves once every file of this tab is in the cache (at most one run per page) */
export function prefetch() {
  if (new URLSearchParams(location.search).has('noprefetch')) return Promise.resolve();
  done ??= run().catch((err) => { console.warn('prefetch skipped:', err?.message || err); });
  return done;
}

async function run() {
  const m = await manifest();
  if (!m || !globalThis.caches) return; // the pages fetch as they go
  // the hosted demo has its origin to itself: a cache under another name is an earlier version's, up to 1 GB
  if (location.hostname.endsWith('.hf.space')) for (const k of await caches.keys()) if (k !== CACHE) await caches.delete(k);
  const cache = await caches.open(CACHE).catch(() => null);
  if (!cache) return;
  const want = m.files;
  // what is there: entries with the manifest's hash stay; this demo's other entries (dropped files, old hashes) go
  const have = new Set();
  for (const req of await cache.keys()) {
    const e = want.get(req.url);
    if (e) {
      const hit = await cache.match(req);
      if (hit?.headers.get(HASH_HEADER) === e.sha256) { have.add(req.url); continue; }
      await cache.delete(req);
    } else if (req.url.startsWith(ROOT)) await cache.delete(req);
  }
  // this tab's share: the entries in its folder (the page's first path segment) and the shared ones; a CDN entry with a
  // `page` belongs to that tab only
  const here = location.href.startsWith(ROOT) ? location.href.slice(ROOT.length).split(/[/?#]/)[0] : '';
  const scope = (e) => e.page ?? (e.url || e.path.startsWith('shared/') ? 'shared' : e.path.split('/')[0]);
  const need = [...want].filter(([, e]) => scope(e) === 'shared' || scope(e) === here);
  const todo = need.filter(([url]) => !have.has(url));
  if (!todo.length) return;
  const title = TASKS.find((t) => t.id === here)?.title ?? (here === 'terrain' ? 'Rough terrain' : 'this demo');
  const ui = modal(title, need.reduce((a, [, e]) => a + e.bytes, 0), todo);
  for (;;) {
    try {
      await downloadAll(cache, todo.filter(([url]) => !have.has(url)), ui, (url) => have.add(url));
      ui.close();
      return;
    } catch (err) {
      await ui.fail(err); // waits for Retry
    }
  }
}

/** POOL parallel downloads with RETRIES tries each; onDone(url) per stored file; throws the first file that keeps failing */
async function downloadAll(cache, list, ui, onDone) {
  let next = 0, failed = null;
  const one = async () => {
    while (!failed && next < list.length) {
      const [url, e] = list[next++];
      for (let k = 1; ; k++) {
        try { await fetchInto(cache, url, e, ui); onDone(url); ui.fileDone(e); break; } catch (err) {
          if (k >= RETRIES) { failed ??= new Error(`${e.path ?? url.split('/').pop()}: ${err.message || err}`); break; }
          await new Promise((r) => setTimeout(r, 500 * k));
        }
      }
    }
  };
  await Promise.all(Array.from({ length: POOL }, one));
  if (failed) throw failed;
}

async function fetchInto(cache, url, e, ui) {
  ui.current(e);
  let blob;
  try {
    // the size is checked for what comes from elsewhere; a file of this folder may have been edited
    blob = await download(e.source, { bytes: e.source === url && !e.url ? 0 : e.bytes, cache: 'no-store', onProgress: (got) => ui.progress(e, got) });
  } catch (err) { ui.progress(e, 0); throw err; }
  try {
    await cache.put(url, new Response(blob, { headers: { 'content-type': 'application/octet-stream', [HASH_HEADER]: e.sha256 } }));
  } catch (err) { console.warn(`${e.path ?? url} is not cached (no room?), the page downloads it again:`, err?.message || err); }
}

/** the modal for one tab (`title`; `all` = its files' bytes, cached or not): total, bytes done / total, bar, current
 * file; fail(err) shows the error and resolves on Retry */
function modal(title, all, todo) {
  const total = todo.reduce((a, [, e]) => a + e.bytes, 0), part = new Map();
  let doneBytes = 0, files = 0;
  const bar = el('i'), count = el('span', { class: 'n' }), file = el('span', { class: 'file' }), err = el('p', { class: 'err' });
  const retry = el('button', { class: 'btn primary', text: 'Retry', hidden: true });
  const box = el('div', { class: 'box', role: 'dialog', 'aria-modal': 'true', 'aria-labelledby': 'prefetch-title' },
    el('h2', { id: 'prefetch-title', text: `One-time download · ${title}` }),
    el('p', { text: `The networks, characters and examples of this demo: ${mb(total)} MB${total < all ? ` (of ${mb(all)} MB; the rest is in this browser already)` : ''}. They stay in this browser's cache, so its features download nothing more; each other tab downloads its own files the first time you open it.` }),
    el('div', { class: 'bar' }, bar), el('div', { class: 'row' }, count, file), err, el('div', { class: 'actions' }, retry));
  const root = el('div', { class: 'modal prefetch' }, box);
  document.body.append(root);
  const draw = () => {
    const now = doneBytes + [...part.values()].reduce((a, b) => a + b, 0);
    bar.style.width = `${(100 * Math.min(1, now / total)).toFixed(2)}%`;
    count.textContent = `${mb(now)} / ${mb(total)} MB · ${files} / ${todo.length} files`;
  };
  draw();
  return {
    current(e) { file.textContent = e.path ?? e.url.split('/').slice(-2).join('/'); },
    progress(e, got) { part.set(e, got); draw(); },
    fileDone(e) { part.delete(e); doneBytes += e.bytes; files++; draw(); },
    fail(e) {
      part.clear();
      err.textContent = `The download stopped: ${e.message || e}. Retry continues with the files still missing.`;
      retry.hidden = false;
      root.classList.add('failed');
      draw();
      return new Promise((resolve) => { retry.onclick = () => { retry.hidden = true; err.textContent = ''; root.classList.remove('failed'); resolve(); }; });
    },
    close() { root.remove(); },
  };
}
