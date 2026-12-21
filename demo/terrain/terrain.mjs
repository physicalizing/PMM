// The terrain inputs of the networks, as in training: plain bilinear lookups on one height grid, float32 in the order written (every operation is
// rounded with Math.fround, so the lookups match torch's float32 bit for bit; the scan's heading goes through
// atan2 / cos / sin, which may differ from torch's in the last bit).
//
//   const g = new HeightGrid(h, H, W, x0, y0, cell);     // h Float32Array (H rows = y, W columns = x), MuJoCo frame
//   g.height(x, y)            bilinear, edge-clamped                   -> the features, the fall test
//   g.ground(x, y)            the point clamped to the grid's box first
//   g.surface(x, y)           MuJoCo's own hfield surface (two triangles per cell, diagonal (r, c) - (r + 1, c + 1))
//   g.scan(pos, rot)          pi's 13 x 7 height scan around the root -> {scan Float32Array(91), g0}
//   g.trajHeights(piv, xz, q) G's left / centre / right heights at the 45 trajectory samples -> {th (3, F), g0}
//   resample(raw, cell)       HeightGrid.resampled: a lattice resampled to another cell size (bilinear)

const f = Math.fround;
export const SCAN_X = Array.from({ length: 13 }, (_, i) => Math.round((-0.5 + 0.15 * i) * 1e4) / 1e4); // m forward
export const SCAN_Y = Array.from({ length: 7 }, (_, i) => Math.round((-0.45 + 0.15 * i) * 1e4) / 1e4); // m left
export const SCAN_DIM = 91;
export const SCAN_CLAMP = 1.0;
export const TRAJ_SIDE = [0.25, 0.0, -0.25]; // left, centre, right
export const TRAJ_CLAMP = 1.5;
const SX = SCAN_X.map(f), SY = SCAN_Y.map(f), SIDE = TRAJ_SIDE.map(f);

export class HeightGrid {
  /** h: Float32Array (H*W), h[r*W + c] at (x0 + c cell, y0 + r cell) */
  constructor(h, H, W, x0, y0, cell) {
    if (h.length !== H * W) throw new Error(`height grid: ${h.length} values for ${H} x ${W}`);
    Object.assign(this, { h, H, W, x0, y0, cell });
    // torch: a Python float meets a float32 tensor in float32
    this.fx0 = f(x0); this.fy0 = f(y0); this.fcell = f(cell);
    // the single scene's lookup box (float32)
    this.lo = [f(x0), f(y0)];
    this.hi = [f(x0 + (W - 1) * cell), f(y0 + (H - 1) * cell)];
  }

  get x1() { return this.x0 + (this.W - 1) * this.cell; }
  get y1() { return this.y0 + (this.H - 1) * this.cell; }

  /** the cell of a point: [i (r W + c), fu, fv] (HeightGrid._cell) */
  _cell(x, y) {
    const u = Math.min(Math.max(f(f(x - this.fx0) / this.fcell), 0), this.W - 1);
    const v = Math.min(Math.max(f(f(y - this.fy0) / this.fcell), 0), this.H - 1);
    const c = Math.min(Math.floor(u), this.W - 2), r = Math.min(Math.floor(v), this.H - 2);
    return [r * this.W + c, f(u - c), f(v - r)];
  }

  /** (1 - fv) ((1 - fu) h00 + fu h01) + fv ((1 - fu) h10 + fu h11), float32 */
  height(x, y) {
    const [i, fu, fv] = this._cell(x, y), h = this.h, W = this.W;
    const a = f(f(f(1 - fu) * h[i]) + f(fu * h[i + 1]));
    const b = f(f(f(1 - fu) * h[i + W]) + f(fu * h[i + W + 1]));
    return f(f(f(1 - fv) * a) + f(fv * b));
  }

  /** the point clamped to the grid's box, then the lookup (minus the offset, 0) */
  ground(x, y) {
    return this.height(Math.min(Math.max(f(x), this.lo[0]), this.hi[0]), Math.min(Math.max(f(y), this.lo[1]), this.hi[1]));
  }

  /** MuJoCo's collision / ray surface of the hfield: the triangle (r,c) (r,c+1) (r+1,c+1) where fu >= fv, else
   * (r,c) (r+1,c) (r+1,c+1) (measured on mj_ray and sphere contacts) */
  surface(x, y) {
    const [i, fu, fv] = this._cell(x, y), h = this.h, W = this.W, h00 = h[i];
    if (fu >= fv) return f(f(h00 + f(fu * f(h[i + 1] - h00))) + f(fv * f(h[i + W + 1] - h[i + 1])));
    return f(f(h00 + f(fv * f(h[i + W] - h00))) + f(fu * f(h[i + W + 1] - h[i + W])));
  }

  /** heading_mat 'twist' of a root rotation [9] row-major: [cos psi, sin psi], psi = atan2(R10 - R01, R00 + R11), float32
   * (torch's float32 atan2 / cos / sin are within an ulp of these; GPU and CPU builds differ among themselves too) */
  heading(rot) {
    const psi = f(Math.atan2(f(f(rot[3]) - f(rot[1])), f(f(rot[0]) + f(rot[4]))));
    return [f(Math.cos(psi)), f(Math.sin(psi))];
  }

  /** the height scan. pos [3], rot [9] row-major (body -> world), any precision (rounded to float32 first) ->
   * {scan: Float32Array(91), index ix * 7 + iy, g0: the ground under the root}; cs: a given heading [cos, sin] */
  scan(pos, rot, out = new Float32Array(SCAN_DIM), cs = null) {
    const px = f(pos[0]), py = f(pos[1]);
    const [c, s] = cs ?? this.heading(rot), g0 = this.ground(px, py);
    for (let ix = 0; ix < 13; ix++) {
      const dx = SX[ix], cx = f(c * dx), sx = f(s * dx);
      for (let iy = 0; iy < 7; iy++) {
        const dy = SY[iy];
        const qx = f(f(px + cx) - f(s * dy)), qy = f(f(py + sx) + f(c * dy));
        out[ix * 7 + iy] = Math.min(Math.max(f(this.ground(qx, qy) - g0), -SCAN_CLAMP), SCAN_CLAMP);
      }
    }
    return { scan: out, g0 };
  }

  /** G's trajectory heights: pivot root [3] (BVH),
   * traj_xz Float32Array (F,2) BVH relative to the pivot, traj_q Float32Array (F,4) wxyz -> {th: Float32Array (3,F)
   * side-major (left, centre, right), g0: the ground under the pivot} */
  trajHeights(piv, txz, tq, F = txz.length / 2, out = new Float32Array(3 * F)) {
    const pmx = f(piv[2]), pmy = f(piv[0]), g0 = this.ground(pmx, pmy); // MuJoCo xy = (BVH z, BVH x)
    for (let k = 0; k < F; k++) {
      const x = f(pmx + f(txz[2 * k + 1])), y = f(pmy + f(txz[2 * k]));
      // quat2mat(q / |q|)[:, 0] = (1 - 2 (y^2 + z^2), 2 (x y + z w), 2 (x z - y w)); left = (L.z, L.x) normalised
      const w0 = f(tq[4 * k]), x0 = f(tq[4 * k + 1]), y0 = f(tq[4 * k + 2]), z0 = f(tq[4 * k + 3]);
      const n = f(Math.sqrt(f(f(f(f(w0 * w0) + f(x0 * x0)) + f(y0 * y0)) + f(z0 * z0))));
      const qw = f(w0 / n), qx = f(x0 / n), qy = f(y0 / n), qz = f(z0 / n);
      const Lx = f(1 - f(2 * f(f(qy * qy) + f(qz * qz)))), Lz = f(2 * f(f(qx * qz) - f(qy * qw)));
      // torch's float32 norm of a 2-vector accumulates with a fused multiply-add: sqrt(fma(Lx, Lx, Lz Lz))
      const ln = Math.max(f(Math.sqrt(f(Lx * Lx + f(Lz * Lz)))), f(1e-6)), lx = f(Lz / ln), ly = f(Lx / ln);
      for (let si = 0; si < 3; si++) {
        const sd = SIDE[si], h = this.ground(f(x + f(sd * lx)), f(y + f(sd * ly)));
        out[si * F + k] = Math.min(Math.max(f(h - g0), -TRAJ_CLAMP), TRAJ_CLAMP);
      }
    }
    return { th: out, g0 };
  }
}

/** HeightGrid.resampled: the raw lattice bilinearly resampled to `cell`, covering the same extent (float64 vertex
 * coordinates rounded to float32, then the float32 lookup) */
export function resample(raw, cell) {
  if (Math.abs(cell - raw.cell) < 1e-9) return raw;
  const W = Math.floor(((raw.W - 1) * raw.cell) / cell) + 1, H = Math.floor(((raw.H - 1) * raw.cell) / cell) + 1;
  const h = new Float32Array(H * W);
  for (let r = 0; r < H; r++) {
    const y = f(raw.y0 + cell * r);
    for (let c = 0; c < W; c++) h[r * W + c] = raw.height(f(raw.x0 + cell * c), y);
  }
  return new HeightGrid(h, H, W, raw.x0, raw.y0, cell);
}

/** a map of meta.json ({H, W, x0, y0, cell}) over its heights file's bytes */
export function gridOf(map, bytes) {
  const h = bytes.byteOffset % 4 === 0 ? new Float32Array(bytes.buffer, bytes.byteOffset, map.H * map.W) : new Float32Array(bytes.slice().buffer);
  return new HeightGrid(h, map.H, map.W, map.x0, map.y0, map.cell);
}
