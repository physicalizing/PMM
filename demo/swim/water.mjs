// The water of the swimming task : buoyancy of the volume samples below the still level, and quasi-steady panel forces
// (front pressure, rear suction, skin friction, added mass) on the immersed envelope panels, with separate coefficients
// along the swimming heading and across it. Forces and torques about each body's center of mass, for xfrc_applied.
// Arrays: water.bin + meta.water.
//
// The demo's physics panel changes three things here, all exact at their defaults: the density (every term is
// proportional to it), gravity (buoyancy is rho g V) and a uniform current (the panels see the body's velocity relative
// to the water). `led` is the ledger of the last compute(): where the water's force went, for the page's force chart.
//
// The pool floor: the model's own collision shapes cover hands and feet only, so a body that sinks or falls (no water,
// heavy ankles) would pass through the floor up to them. Every skin panel below the floor is pushed back by a spring
// and damper per unit of its area, with friction; no panel is that deep while swimming.
const FLOOR = { k: 3e5, c: 8e3, mu: 0.6, vs: 0.05 }; // N/m^3, N s/m^3, Coulomb coefficient, its regularizing speed [m/s]

export class Water {
  constructor(buf, meta) {
    const all = new Float32Array(buf), o = meta.offsets, get = (k) => all.subarray(o[k][0], o[k][0] + o[k][1]);
    Object.assign(this, meta);
    this.px = get('px'); this.pn = get('pn'); this.pa = get('pa'); this.thHead = get('th_head'); this.thCross = get('th_cross');
    this.vx = get('vx'); this.vv = get('vv');
    this.pg = Int32Array.from(get('pg')); this.vg = Int32Array.from(get('vg'));
    const P = this.P;
    this.vPrev = new Float32Array(3 * P); this.acc = new Float32Array(3 * P); this.fresh = true;
    this.F = new Float64Array(3 * this.G); this.T = new Float64Array(3 * this.G);
    this.pose = new Float64Array(12 * this.G); // per group: position (3), rotation (9, row-major)
    this.vel = new Float64Array(6 * this.G); // per group: linear (3), angular (3), world frame, at the body frame
    this.com = new Float64Array(3 * this.G);
    this.rho0 = this.rho; this.g0 = this.g; // the export's values; setMedium() scales them
    this.current = [0, 0]; // the water's own velocity (world, horizontal) [m/s]
    // thrust, drag: the panel forces along the heading, those pushing forward and those pushing back [N]; lift: their vertical
    // sum [N]; buoy [N]; power: what the panels lose to the water, in the water's frame [W]
    this.led = { thrust: 0, drag: 0, lift: 0, buoy: 0, power: 0, floor: 0, floorH: 0 }; // floor: its normal force, floorH: its force along the heading [N]
  }

  /** Density and gravity as multiples of the export's (fresh water on Earth). */
  setMedium(rho, g) {
    this.rho = this.rho0 * rho;
    this.g = this.g0 * g;
  }

  reset() {
    this.fresh = true;
    this.acc.fill(0);
  }

  /** The water's wrench for the state of MjData d (after mj_step or mj_forward: xpos, xmat, cvel, xipos) and the heading
   * (unit horizontal, world); the per-group force F and torque T about the COM are left in this.F, this.T. */
  compute(m, d, heading, dt) {
    // the MjData field getters build a view per access: one each per call
    const G = this.G, ids = this.body_ids, rootid = m.body_rootid, c = d.cvel, xpos = d.xpos, xmat = d.xmat, scom = d.subtree_com, xipos = d.xipos;
    const { pose, vel, com } = this;
    for (let g = 0; g < G; g++) {
      const b = ids[g], r = rootid[b];
      for (let k = 0; k < 3; k++) pose[12 * g + k] = xpos[3 * b + k];
      for (let k = 0; k < 9; k++) pose[12 * g + 3 + k] = xmat[9 * b + k];
      const dx = xpos[3 * b] - scom[3 * r], dy = xpos[3 * b + 1] - scom[3 * r + 1], dz = xpos[3 * b + 2] - scom[3 * r + 2];
      const wx = c[6 * b], wy = c[6 * b + 1], wz = c[6 * b + 2];
      vel[6 * g] = c[6 * b + 3] + wy * dz - wz * dy - this.current[0]; // relative to the water
      vel[6 * g + 1] = c[6 * b + 4] + wz * dx - wx * dz - this.current[1];
      vel[6 * g + 2] = c[6 * b + 5] + wx * dy - wy * dx;
      vel[6 * g + 3] = wx; vel[6 * g + 4] = wy; vel[6 * g + 5] = wz;
      for (let k = 0; k < 3; k++) com[3 * g + k] = xipos[3 * b + k];
    }
    this._wrench(heading, dt);
  }

  _wrench(h, dt) {
    const { P, px, pn, pa, pg, thHead: tH, thCross: tC, pose, vel, com, F, T, rho, level, band, vPrev, acc } = this;
    F.fill(0); T.fill(0);
    let thrust = 0, drag = 0, lift = 0, power = 0, buoy = 0, floor = 0, floorH = 0;
    const ux = this.current[0], uy = this.current[1];
    const amax = this.acc_max, as = this.acc_smooth, fresh = this.fresh, h0 = h[0], h1 = h[1], h2 = h[2], hr = 0.5 * rho;
    for (let p = 0; p < P; p++) {
      const g = pg[p], o = 12 * g, i3 = 3 * p;
      const R0 = pose[o + 3], R1 = pose[o + 4], R2 = pose[o + 5], R3 = pose[o + 6], R4 = pose[o + 7], R5 = pose[o + 8], R6 = pose[o + 9], R7 = pose[o + 10], R8 = pose[o + 11];
      const lx = px[i3], ly = px[i3 + 1], lz = px[i3 + 2], mx = pn[i3], my = pn[i3 + 1], mz = pn[i3 + 2];
      const rx = R0 * lx + R1 * ly + R2 * lz, ry = R3 * lx + R4 * ly + R5 * lz, rz = R6 * lx + R7 * ly + R8 * lz;
      const nx = R0 * mx + R1 * my + R2 * mz, ny = R3 * mx + R4 * my + R5 * mz, nz = R6 * mx + R7 * my + R8 * mz;
      const vo = 6 * g, wx = vel[vo + 3], wy = vel[vo + 4], wz = vel[vo + 5];
      const vx = vel[vo] + wy * rz - wz * ry, vy = vel[vo + 1] + wz * rx - wx * rz, vz = vel[vo + 2] + wx * ry - wy * rx;
      // added-mass acceleration: finite difference of the panel velocity, capped (a reset teleport is not an acceleration), smoothed
      let ax = 0, ay = 0, az = 0;
      if (!fresh) {
        ax = (vx - vPrev[i3]) / dt; ay = (vy - vPrev[i3 + 1]) / dt; az = (vz - vPrev[i3 + 2]) / dt;
        const an = Math.sqrt(ax * ax + ay * ay + az * az), s = (1 - as) * amax / (an > amax ? an : amax);
        ax = as * acc[i3] + s * ax; ay = as * acc[i3 + 1] + s * ay; az = as * acc[i3 + 2] + s * az;
      }
      acc[i3] = ax; acc[i3 + 1] = ay; acc[i3 + 2] = az;
      vPrev[i3] = vx; vPrev[i3 + 1] = vy; vPrev[i3 + 2] = vz;
      const xz = pose[o + 2] + rz;
      let imm = (level - xz) / band + 0.5;
      if (imm <= 0) continue;
      imm = (imm > 1 ? 1 : imm) * pa[p];
      const vn = vx * nx + vy * ny + vz * nz, tx = vx - vn * nx, ty = vy - vn * ny, tz = vz - vn * nz, vtn = Math.sqrt(tx * tx + ty * ty + tz * tz);
      const an = ax * nx + ay * ny + az * nz;
      // the four terms are c_t * n (front, rear, added mass) and c_f * t (friction)
      const cF = vn > 0 ? -hr * imm * vn * vn : 0, cR = vn < 0 ? hr * imm * vn * vn : 0, cA = -rho * imm * an, cS = -hr * imm * vtn;
      const nh = nx * h0 + ny * h1 + nz * h2, th = tx * h0 + ty * h1 + tz * h2, q4 = 4 * p;
      // along = (term . h) h; f = sum_t along * head_t + (term - along) * cross_t
      const kn = cF * (tH[q4] - tC[q4]) + cR * (tH[q4 + 1] - tC[q4 + 1]) + cA * (tH[q4 + 3] - tC[q4 + 3]);
      const ks = cS * (tH[q4 + 2] - tC[q4 + 2]);
      const cn = cF * tC[q4] + cR * tC[q4 + 1] + cA * tC[q4 + 3], cs = cS * tC[q4 + 2], ah = kn * nh + ks * th;
      let fx = cn * nx + cs * tx + ah * h0, fy = cn * ny + cs * ty + ah * h1, fz = cn * nz + cs * tz + ah * h2;
      const g3 = 3 * g, fh = fx * h0 + fy * h1;
      if (fh > 0) thrust += fh; else drag += fh;
      lift += fz; power -= fx * vx + fy * vy + fz * vz;
      if (xz < 0) { // on the pool floor
        const wx0 = vx + ux, wy0 = vy + uy, fn = (-FLOOR.k * xz - FLOOR.c * vz) * pa[p];
        if (fn > 0) {
          const sl = Math.sqrt(wx0 * wx0 + wy0 * wy0), ft = -FLOOR.mu * fn / (sl > FLOOR.vs ? sl : FLOOR.vs);
          fx += ft * wx0; fy += ft * wy0; fz += fn;
          floor += fn; floorH += ft * (wx0 * h0 + wy0 * h1);
        }
      }
      F[g3] += fx; F[g3 + 1] += fy; F[g3 + 2] += fz;
      const cx = pose[o] + rx - com[g3], cy = pose[o + 1] + ry - com[g3 + 1], cz = xz - com[g3 + 2];
      T[g3] += cy * fz - cz * fy; T[g3 + 1] += cz * fx - cx * fz; T[g3 + 2] += cx * fy - cy * fx;
    }
    this.fresh = false;
    // buoyancy of the submerged volume samples, at their own positions
    const { vx: sx, vv, vg } = this, B = rho * this.g;
    for (let s = 0; s < this.V; s++) {
      const g = vg[s], o = 12 * g, i3 = 3 * s, lx = sx[i3], ly = sx[i3 + 1], lz = sx[i3 + 2];
      const z = pose[o + 2] + pose[o + 9] * lx + pose[o + 10] * ly + pose[o + 11] * lz;
      if (z >= level) continue;
      const g3 = 3 * g, fz = B * vv[s];
      const x = pose[o] + pose[o + 3] * lx + pose[o + 4] * ly + pose[o + 5] * lz - com[g3];
      const y = pose[o + 1] + pose[o + 6] * lx + pose[o + 7] * ly + pose[o + 8] * lz - com[g3 + 1];
      F[g3 + 2] += fz; T[g3] += y * fz; T[g3 + 1] -= x * fz;
      buoy += fz;
    }
    const led = this.led;
    led.thrust = thrust; led.drag = drag; led.lift = lift; led.buoy = buoy; led.power = power; led.floor = floor; led.floorH = floorH;
  }

  /** Write the wrench into xfrc_applied (overwriting those bodies' entries). */
  write(d) {
    const ids = this.body_ids, xf = d.xfrc_applied, { F, T } = this;
    for (let g = 0; g < this.G; g++) {
      const b = 6 * ids[g];
      for (let k = 0; k < 3; k++) {
        xf[b + k] = F[3 * g + k];
        xf[b + 3 + k] = T[3 * g + k];
      }
    }
  }
}

/** The swimming heading: the pelvis' head-ward axis projected on the horizontal plane. */
export function heading(d, meta) {
  const b = meta.pelvis_id, R = d.xmat.subarray(9 * b, 9 * b + 9), l = meta.heading_local;
  const hx = R[0] * l[0] + R[1] * l[1] + R[2] * l[2], hy = R[3] * l[0] + R[4] * l[1] + R[5] * l[2], n = Math.max(Math.hypot(hx, hy), 1e-6);
  return [hx / n, hy / n, 0];
}
