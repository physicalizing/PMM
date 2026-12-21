// The maps of the physics mode, as the evaluation builds them:
//   lattice  the (tiled) release heightmap: MuJoCo frame (x = PFNN z, y = PFNN x), m,
//            3.94 cm cells, heights vscale (data - offset) / 100 in float32 -> G's heights and pi's scan (bilinear)
//   physics  every other vertex of the lattice (HeightGrid(h[::2, ::2], x0, y0, 2 cell)) = the hfield in the .mjb and
//            the fall test's ground (bilinear)
//   box      the scan's lookups are clamped to the physics grid's extent 
// The page's Heightmap (../pfnn.mjs) is the source, so both characters stand on one surface.

import { HeightGrid } from '../../terrain/terrain.mjs';

const f = Math.fround;
export const CELL = f(3.937007874) / 100.0; // hscale (float32) / 100

/** the lattice HeightGrid of a pfnn.mjs Heightmap (data[x * h + y], x = line) */
export function latticeOf(hm) {
  const n = hm.w * hm.h, h = new Float32Array(n), d = hm.data, o = hm.offset, vs = hm.vscale, c100 = f(100);
  for (let i = 0; i < n; i++) h[i] = f(f(vs * f(d[i] - o)) / c100);
  return new HeightGrid(h, hm.w, hm.h, -Math.trunc(hm.h / 2) * CELL, -Math.trunc(hm.w / 2) * CELL, CELL);
}

/** HeightGrid(h[::2, ::2], x0, y0, 2 cell) */
export function physicsOf(lat) {
  const H = Math.ceil(lat.H / 2), Wd = Math.ceil(lat.W / 2), h = new Float32Array(H * Wd);
  for (let r = 0; r < H; r++) for (let c = 0; c < Wd; c++) h[r * Wd + c] = lat.h[2 * r * lat.W + 2 * c];
  return new HeightGrid(h, H, Wd, lat.x0, lat.y0, 2 * lat.cell);
}

/** the scan's lookup box = the physics grid's extent (float32, as the context tensor) */
export function boxed(lat, grid) {
  lat.lo = [f(grid.x0), f(grid.y0)];
  lat.hi = [f(grid.x1), f(grid.y1)];
  return lat;
}
