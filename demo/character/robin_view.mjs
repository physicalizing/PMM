// Robin in C (https://github.com/maracchi-konoenmuda/12-11-2026-Robin-in-C, Apache-2.0) as a character that something else
// moves: robin.mjs / robin.wasm are its renderer and spring physics plus native/ (the retarget). The character's files
// are not part of this demo: the browser loads them from that project, at a fixed commit, and keeps them in its cache.
import createRobinModule from './robin.mjs';
import { download, fetchBytes, fetchJSON } from '../shared/fetch.mjs';

const REPO = 'maracchi-konoenmuda/12-11-2026-Robin-in-C', COMMIT = 'ffa63c413c6c53d56f2559aac39dcfff75694a85';
const SOURCES = [`https://raw.githubusercontent.com/${REPO}/${COMMIT}/web/assets/`, 'https://maracchi-konoenmuda.github.io/12-11-2026-Robin-in-C/assets/'];

const image = (bytes) => new Promise((resolve, reject) => {
  const url = URL.createObjectURL(new Blob([bytes], { type: 'image/webp' })), img = new Image();
  img.onload = () => { URL.revokeObjectURL(url); resolve(img); };
  img.onerror = () => { URL.revokeObjectURL(url); reject(new Error('a texture could not be decoded')); };
  img.src = url;
});

/** canvas: its id must be "canvas" (the renderer looks it up). onFrame(dt) runs before every drawn frame. */
export async function loadRobin(canvas, { onProgress = () => {}, onFrame = () => {} } = {}) {
  // the renderer itself: through download (a server that hangs, the mirror), not kept in the demo's cache, which has no
  // version for it
  let ready = false, compiled = false;
  const module = async () => {
    const bytes = await (await download(new URL('./robin.wasm', import.meta.url).href, { cache: 'no-cache' })).arrayBuffer();
    const M = await new Promise((resolve, reject) => {
      createRobinModule({ canvas, extFrame: (dt) => { if (ready) onFrame(dt); },
        instantiateWasm: (info, receive) => { WebAssembly.instantiate(bytes, info).then((r) => receive(r.instance, r.module), reject); return {}; } })
        .then(resolve, reject);
    });
    compiled = true;
    return M;
  };
  const files = async (base) => {
    const man = await fetchJSON(base + 'manifest.json'), tex = Object.entries(man.textures), got = {};
    const list = [['pack', man.pack.file], ['side', man.sidecar.file], ...tex.map(([k, t]) => [k, t.webp])];
    const total = man.pack.bytes + man.sidecar.bytes + tex.reduce((a, [, t]) => a + t.webp_bytes, 0);
    return Object.fromEntries(await Promise.all(list.map(async ([k, f]) => [k, await fetchBytes(base + f, (n) => {
      got[k] = n;
      const s = Object.values(got).reduce((a, b) => a + b, 0);
      onProgress(s / total, s < total ? `${(s / 1e6).toFixed(0)} / ${(total / 1e6).toFixed(0)} MB` : compiled ? 'starting' : 'renderer');
    })])));
  };
  const load = async () => {
    try { return await files(SOURCES[0]); } catch (err) {
      console.warn('character files:', err.message, '- trying the project page');
      return files(SOURCES[1]);
    }
  };
  const [M, F] = await Promise.all([module(), load()]);
  onProgress(1, 'starting');
  const dpr = () => Math.min(devicePixelRatio || 1, M._robin_web_max_dpr() || 2);
  const size = (k) => [Math.max(1, Math.round(canvas.clientWidth * k)), Math.max(1, Math.round(canvas.clientHeight * k))];
  const put = (bytes) => { const p = M._malloc(bytes.length); if (!p) throw new Error('out of memory for the character'); M.HEAPU8.set(bytes, p); return p; };

  let [w, h] = size(Math.min(devicePixelRatio || 1, 2));
  canvas.width = w; canvas.height = h;
  const pack = put(F.pack), side = put(F.side);
  const rc = M._robin_web_init(pack, F.pack.length, side, F.side.length, w, h); // keeps the pack's memory
  M._free(side);
  if (rc !== 0) throw new Error(rc === -2 || rc === -3 ? 'WebGL2 is not available' : `the character's renderer did not start (${rc})`);
  for (let i = 0, n = M._robin_web_tex_count(); i < n; i++) {
    const key = M.UTF8ToString(M._robin_web_tex_file(i));
    if (!F[key]) { console.warn('no texture', key); continue; }
    window.__robinUploadImg = await image(F[key]); // where the renderer's own upload reads it
    if (M._robin_web_upload_tex_img(i, M._robin_web_tex_is_srgb(i)) !== 0) console.warn('texture not uploaded:', key);
  }
  window.__robinUploadImg = null;

  const fit = () => { [w, h] = size(dpr()); if (canvas.width !== w || canvas.height !== h) { canvas.width = w; canvas.height = h; M._robin_web_resize(w, h); } };
  new ResizeObserver(fit).observe(canvas);
  fit();
  pointers(canvas, M);
  canvas.addEventListener('webglcontextlost', () => location.reload());
  ready = true;

  const tmp = M._malloc(4 * 168);
  return {
    M,
    /** Geno's 24 bones in the bind pose (7 floats each: x y z qw qx qy qz, MuJoCo's world) */
    bind(poses) { M.HEAPF32.set(poses, tmp >> 2); const r = M._robin_ext_bind(tmp); if (r < 0) throw new Error(`the retarget did not start (${r})`); },
    /** one 60 Hz frame: the 24 bone poses; cut = a jump (the springs restart) */
    tick(frame, cut) { M.HEAPF32.set(frame, tmp >> 2); M._robin_ext_tick(tmp, cut ? 1 : 0); },
    /** where between the last two ticks the next picture is, 0-1 */
    alpha(a) { M._robin_ext_alpha(a); },
    preset(i) { M._robin_ext_preset(i); },
    /** the camera's azimuth about MuJoCo's +z */
    get azimuth() { return M._robin_ext_azimuth(); },
    get fps() { return M._robin_web_fps(); },
    bone(name) { M.ccall('robin_ext_bone', 'number', ['string', 'number'], [name, tmp]); return Array.from(M.HEAPF32.subarray(tmp >> 2, (tmp >> 2) + 3)); },
  };
}

/** drag: orbit; right / middle drag or two fingers: pan; wheel or pinch: zoom */
function pointers(canvas, M) {
  const pts = new Map();
  let pan = false;
  const mid = () => { const p = [...pts.values()]; return [(p[0][0] + p[1][0]) / 2, (p[0][1] + p[1][1]) / 2, Math.hypot(p[0][0] - p[1][0], p[0][1] - p[1][1])]; };
  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (e) => { canvas.setPointerCapture(e.pointerId); pts.set(e.pointerId, [e.clientX, e.clientY]); pan = e.button > 0; });
  canvas.addEventListener('pointermove', (e) => {
    const p = pts.get(e.pointerId);
    if (!p) return;
    const q = [e.clientX, e.clientY], H = canvas.clientHeight;
    if (pts.size === 1) {
      if (pan) M._robin_web_pan(q[0] - p[0], q[1] - p[1], H); else M._robin_web_orbit(q[0] - p[0], q[1] - p[1]);
      pts.set(e.pointerId, q);
    } else if (pts.size === 2) {
      const a = mid(); pts.set(e.pointerId, q); const b = mid();
      M._robin_web_pan(b[0] - a[0], b[1] - a[1], H); M._robin_web_zoom((b[2] - a[2]) * 0.015);
    }
  });
  for (const t of ['pointerup', 'pointercancel']) canvas.addEventListener(t, (e) => pts.delete(e.pointerId));
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); M._robin_web_zoom(-Math.max(-3, Math.min(3, e.deltaY / 100))); }, { passive: false });
}
