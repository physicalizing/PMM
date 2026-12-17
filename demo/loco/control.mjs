// User input -> a trajectory controller -> G's control signal (TrajectoryController, Gait, command, the scripted
// inputs; the Python twin is inference/pmm_infer/control.py). Frame: BVH world,
// Y-up, yaw = atan2(x, z); vectors are [x, y, z] arrays. The controller keeps 76 samples at 30 fps (sample 0 = now;
// 1..45 are G's traj condition), re-anchored on the character's root every control step (synchronization 1).

export const FPS = 30;
export const FUTURE = 45;
export const SAMPLES = 76;
export const MOVE_SENSITIVITY = 8.0; // 1/s
export const TURN_RATE = 120.0; // deg/s
export const TURN_RANGE = [30, 360];
export const MOVE_RANGE = [2, 16];
export const LEASH_RANGE = [0, 180];
export const HOP_RANGE = [2, 12];
export const LERP_EPS = 0.01;
export const SPEEDS = { walk: 1.02, run: 2.5, sprint: 3.5 };
export const SPEED_RANGE = { walk: [0.3, 2.0], run: [0.8, 4.0], sprint: [1.5, 6.0] };
export const PACE_RANGE = [0.5, 1.5];
export const RATIOS = { walk: [0.8984, 0.8735], run: [0.888, 0.8113], sprint: [0.888, 0.8113] }; // side, back / forward

const norm = (v) => Math.hypot(v[0], v[1], v[2]);
const unit = (v) => { const n = norm(v); return n > 0 ? v.map((x) => x / n) : v.slice(); };
export const yawOf = (d) => Math.atan2(d[0], d[2]);
// numpy's float % : the result takes the sign of the divisor
const pmod = (a, b) => a - b * Math.floor(a / b);

/** ramp_planar: the heading ramped from start toward end at `rate` deg/s for time t (one sample) */
export function rampPlanar(start, end, t, rate) {
  if (norm(start) === 0 || norm(end) === 0) return (norm(start) ? start : end).slice();
  const y0 = yawOf(start), y1 = yawOf(end);
  const delta = pmod(y1 - y0 + Math.PI, 2 * Math.PI) - Math.PI;
  const step = Math.min(Math.abs(delta), (rate * Math.PI / 180) * t);
  const y = y0 + Math.sign(delta) * step;
  return [Math.sin(y), 0, Math.cos(y)];
}

export class TrajectoryController {
  constructor(move = MOVE_SENSITIVITY, rate = TURN_RATE, n = SAMPLES) {
    this.move = move;
    this.rate = rate;
    this.n = n;
    this.dt = 1 / FPS;
    this.reset([0, 0, 0], [0, 0, 1]);
  }

  reset(position, direction) {
    const d = unit([direction[0], 0, direction[2]]);
    this.pos = Array.from({ length: this.n }, () => position.slice());
    this.dir = Array.from({ length: this.n }, () => d.slice());
    this.vel = Array.from({ length: this.n }, () => [0, 0, 0]);
  }

  copy(offset = [0, 0, 0]) {
    const c = new TrajectoryController(this.move, this.rate, this.n);
    c.pos = this.pos.map((p) => [p[0] + offset[0], p[1] + offset[1], p[2] + offset[2]]);
    c.dir = this.dir.map((p) => p.slice());
    c.vel = this.vel.map((p) => p.slice());
    return c;
  }

  _resolveDirection(direction, velocity) {
    let d = direction.slice();
    const cur = this.dir[0];
    if (norm(d) === 0) {
      d = velocity.slice();
      if (norm(d) === 0) return norm(cur) > 0 ? cur.slice() : [0, 0, 1];
    }
    d = unit(d);
    if (cur[0] * d[0] + cur[1] * d[1] + cur[2] * d[2] < -0.9995 * norm(cur)) {
      const a = (2 * Math.PI) / 180;
      d = [d[0] * Math.cos(a) + d[2] * Math.sin(a), 0, -d[0] * Math.sin(a) + d[2] * Math.cos(a)];
    }
    return [d[0], 0, d[2]];
  }

  /** one control step: root = the character's root ground point (x, 0, z), direction = facing setpoint (zeros = face
   * the movement), velocity = planar velocity setpoint m/s; rootForward / leash: the body's facing, deg (0 = off) */
  control(root, direction, velocity, dt, rootForward = null, leash = 0) {
    if (rootForward && leash > 0) this._leash(rootForward, leash);
    direction = this._resolveDirection(direction, velocity);
    const v0 = this.vel[0];
    let v = this.move ? v0.map((x, i) => x + (velocity[i] - x) * (1 - Math.exp(-dt * this.move))) : v0.slice();
    if (Math.hypot(v[0] - velocity[0], v[1] - velocity[1], v[2] - velocity[2]) < LERP_EPS) v = velocity.slice();
    this.vel[0] = v;
    this.pos[0] = [root[0] + v[0] * dt, root[1] + v[1] * dt, root[2] + v[2] * dt];
    this.dir[0] = rampPlanar(this.dir[0], direction, dt, this.rate);
    const step = this.dt, gap0 = [v[0] - velocity[0], v[1] - velocity[1], v[2] - velocity[2]];
    let cum = 0;
    const p = this.pos[0].slice();
    for (let i = 1; i < this.n; i++) {
      cum += Math.min(i / FUTURE, 1);
      let g;
      if (this.move !== 0) {
        const e = Math.exp(-step * this.move * cum);
        g = [gap0[0] * e, gap0[1] * e, gap0[2] * e];
        if (norm(g) < LERP_EPS) g = [0, 0, 0];
      } else g = gap0.slice();
      const vi = [velocity[0] + g[0], velocity[1] + g[1], velocity[2] + g[2]];
      this.vel[i] = vi;
      p[0] += step * vi[0]; p[1] += step * vi[1]; p[2] += step * vi[2];
      this.pos[i] = p.slice();
      this.dir[i] = rampPlanar(this.dir[0], direction, i * step, this.rate);
    }
  }

  _leash(rootForward, limitDeg) {
    const cur = this.dir[0], body = rootForward;
    if (norm(cur) === 0 || Math.hypot(body[0], body[2]) === 0) return;
    const yc = yawOf(cur), yb = yawOf(body);
    const d = pmod(yc - yb + Math.PI, 2 * Math.PI) - Math.PI, lim = (limitDeg * Math.PI) / 180;
    if (Math.abs(d) > lim) {
      const y = yb + Math.sign(d) * lim;
      this.dir[0] = [Math.sin(y), 0, Math.cos(y)];
    }
  }

  /** conditioning: traj_xz (45,2) = samples 1..45 minus sample 0, traj_q (45,4) wxyz yaw quaternions; float32 */
  conditioning() {
    const xz = new Float32Array(2 * FUTURE), q = new Float32Array(4 * FUTURE), p0 = this.pos[0];
    for (let k = 0; k < FUTURE; k++) {
      const p = this.pos[k + 1], d = this.dir[k + 1];
      xz[2 * k] = p[0] - p0[0];
      xz[2 * k + 1] = p[2] - p0[2];
      const y = Math.atan2(d[0], d[2]);
      q[4 * k] = Math.cos(y / 2);
      q[4 * k + 2] = Math.sin(y / 2);
    }
    return [xz, q];
  }

  facing() { return this.dir[0].slice(); }
  speed() { return norm(this.vel[0]); }
}

/** forward speed setpoints (m/s) x pace x a direction factor (side / back slower) */
export class Gait {
  constructor(speeds = SPEEDS, pace = 1) {
    this.speeds = { ...speeds };
    this.pace = pace;
  }

  cruise(gait) { return this.pace * this.speeds[gait]; }

  setpoint(gait, angle = 0) {
    const [side, back] = RATIOS[gait];
    const a = Math.min(Math.abs(angle), 180);
    const f = a <= 90 ? 1 + ((side - 1) * a) / 90 : side + ((back - side) * (a - 90)) / 90;
    return this.cruise(gait) * f;
  }

  static mode(angle, moving = true) {
    if (!moving) return 'idle';
    const a = Math.abs(angle);
    return a < 45 ? 'forward' : a < 135 ? 'strafe' : 'backpedal';
  }
}

/** stick (x, y) in the screen convention (+y = away from the camera, +x = right) -> world planar vector; camYaw = the
 * orbit camera's azimuth about +Y (0 = camera on +Z looking at -Z) */
export function stickToWorld(stick, camYaw = 0) {
  const c = Math.cos(camYaw), s = Math.sin(camYaw);
  return [c * stick[0] - s * stick[1], 0, -s * stick[0] - c * stick[1]];
}

/** the Q / E facing keys: turn = +1 rotates left (about +Y), -1 right, at 120 deg/s */
export function turnFacing(f, turn, dt, rate = 120) {
  const y = (rate * dt * turn * Math.PI) / 180;
  return [f[0] * Math.cos(y) + f[2] * Math.sin(y), 0, -f[0] * Math.sin(y) + f[2] * Math.cos(y)];
}

/** stick + gait + facing -> {vel, direction, setpoint, label} */
export function command(stick, gaitName, facing, gait, camYaw = 0) {
  let move = stickToWorld(stick, camYaw);
  const n = norm(move);
  if (n > 1) move = move.map((x) => x / n);
  const moving = n > 0;
  let angle = 0;
  if (moving && facing) {
    const f = unit(facing), u = unit(move);
    const cy = f[2] * u[0] - f[0] * u[2]; // (f x u)_y
    angle = (Math.atan2(cy, f[0] * u[0] + f[1] * u[1] + f[2] * u[2]) * 180) / Math.PI;
  }
  const sp = moving ? gait.setpoint(gaitName, angle) : 0;
  const direction = facing ? unit(facing) : [0, 0, 0];
  const label = moving ? `${gaitName} ${Gait.mode(angle, moving)}` : 'idle';
  return { vel: move.map((x) => sp * x), direction, setpoint: sp, label };
}

// ---- scripted input (headless): timed events {t, stick, gait, end}
export const SCRIPTS = {
  tour: [{ t: 0, stick: [0, 0], gait: 'walk' }, { t: 1, stick: [0, 1] }, { t: 6, stick: [1, 0] }, { t: 10, stick: [0, 1], gait: 'run' },
    { t: 14, stick: [-1, 0] }, { t: 17, stick: [0, 0], gait: 'walk' }, { t: 21, end: true }],
  walk: [{ t: 0, stick: [0, 1], gait: 'walk' }, { t: 15, end: true }],
  run: [{ t: 0, stick: [0, 1], gait: 'walk' }, { t: 2, gait: 'run' }, { t: 15, end: true }],
  sprint: [{ t: 0, stick: [0, 1], gait: 'walk' }, { t: 2, gait: 'run' }, { t: 4, gait: 'sprint' }, { t: 12, gait: 'walk' }, { t: 16, end: true }],
  turns: [{ t: 0, stick: [0, 1], gait: 'walk' }, { t: 3, stick: [1, 0] }, { t: 6, stick: [0, 1] }, { t: 9, stick: [-1, 0] }, { t: 12, stick: [1, 0] }, { t: 16, end: true }],
  stop: [{ t: 0, stick: [0, 0], gait: 'walk' }, { t: 2, stick: [0, 1] }, { t: 5, stick: [0, 0] }, { t: 8, stick: [0, 1], gait: 'run' }, { t: 11, stick: [0, 0] }, { t: 15, end: true }],
  idle: [{ t: 0, stick: [0, 0], gait: 'walk' }, { t: 10, end: true }],
  sharp: [{ t: 0, stick: [0, 1], gait: 'walk' }, { t: 3, gait: 'run' }, { t: 6, stick: [1, 0] }, { t: 9, stick: [-1, 0] }, { t: 12, stick: [0, 1] },
    { t: 15, gait: 'sprint' }, { t: 18, stick: [1, 0] }, { t: 21, stick: [-1, 0] }, { t: 24, stick: [0, -1] }, { t: 27, stick: [0, 1] },
    { t: 30, stick: [0.7071, -0.7071] }, { t: 33, gait: 'run' }, { t: 36, gait: 'walk' }, { t: 40, end: true }],
};

/** timed input events -> the held state at time t */
export class InputScript {
  constructor(events, name = 'script') {
    this.events = [...events].sort((a, b) => a.t - b.t);
    this.name = name;
    const e = this.events.find((x) => x.end);
    this.end = e ? e.t : this.events[this.events.length - 1].t + 5;
    this.i = 0;
    this.stick = [0, 0];
    this.gait = 'walk';
  }

  due(t) {
    const out = [];
    while (this.i < this.events.length && this.events[this.i].t <= t + 1e-9) {
      const e = this.events[this.i++];
      if (e.stick) this.stick = e.stick.map(Number);
      if (e.gait) this.gait = e.gait;
      out.push(e);
    }
    return out;
  }
}
