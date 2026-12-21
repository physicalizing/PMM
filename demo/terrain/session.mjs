// One input stream -> per-character trajectory controllers -> TerrainLoop, one 60 Hz control step per tick: the
// locomotion page's Session (../loco/session.mjs) on a heightfield, with two
// characters: Ours (G + π, physics) and Ours (G only). As there: the shown subset and its hand-overs, the idle anchor,
// falls and the stand-up 1.5 s later in place, hop / blend at block boundaries. New here: the start (home) is the map's
// own point, placements go onto the surface (core.TerrainLoop.reset), and a character that walks to within `edge` m of
// the map's border is brought back home (there is no ground beyond it). fallRule: core.PAGE_FALL on the page, null (the
// evaluation's rule) by default.

import { TrajectoryController, Gait, command, HOP_RANGE, MOVE_SENSITIVITY, TURN_RATE } from '../loco/control.mjs';
import { TerrainLoop, KIN_MODES, copyState } from './core.mjs';

export const CHARS = ['physics', 'kinematic']; // runtime order: index 0 = physics when shown
export const VIEW = ['kinematic', 'physics']; // on screen left to right (keys 1, 2)
export const TITLE = { kinematic: 'Ours (G only)', physics: 'Ours (G + π, physics)' };
export const CTRL_DT = 1 / 60;
export const EDGE = 2.0; // m from the map's border: back home (the default; the page passes its own `edge`)
export const charsOf = (show) => CHARS.filter((md) => show.includes(md));

export class Session {
  /**
   * L: core.TerrainLoco (the map's model and grid); infer: the networks; start: the standing start; home: [BVH xz, BVH
   * yaw] where characters start and come back to; noise: the bank's source.
   */
  constructor(L, infer, start, { show = ['physics'], home = [[0, 0], Math.PI], hop = 3, blend = 2, fallReset = 1.5, fallRule = null, edge = EDGE, idleAnchor = true,
    turnRate = TURN_RATE, moveSens = MOVE_SENSITIVITY, leash = 0, noise, available = CHARS } = {}) {
    Object.assign(this, { L, infer, start, home, hop, blend, fallReset, fallRule, edge, idleAnchor, available });
    this.respawns = 0; // stand-ups after a fall
    this.anchor = [];
    this.gait = new Gait();
    this.turn = { rate: turnRate, move: moveSens, leash };
    this.j = this.jStep = 0;
    this.show = charsOf(show);
    this.rt = new TerrainLoop(L, infer, this.show, { hop, blend, noise });
    this.rt.fallRule = fallRule;
    this.pending = {};
    this.fallenAt = new Map();
    this.falls = [];
    this.homes = 0; // returns from the map's edge
    this.reset();
  }

  /** every shown character at the same place (each column draws only its own) */
  places(center, yaw) { return this.show.map(() => [center, yaw]); }

  reset(center = this.home[0], yaw = this.home[1]) {
    const places = this.places(center, yaw);
    this.rt.reset(this.start, places);
    this.ctl = places.map(([, y], i) => {
      const c = new TrajectoryController(this.turn.move, this.turn.rate);
      c.reset(this.ground(i), [Math.sin(y), 0, Math.cos(y)]);
      return c;
    });
    this.fallenAt = new Map();
    this.anchor = [];
  }

  ground(i) { const [x, z] = this.rt.rootXZ(i); return [x, 0, z]; }

  /** show / toggle / reset / plan, applied at the next block boundary; showing nothing or a missing character is refused */
  request(kw) {
    if ('toggle' in kw) {
      const md = kw.toggle, cur = this.pending.show ?? this.show;
      kw = { ...kw, show: cur.includes(md) ? cur.filter((m) => m !== md) : [...cur, md] };
      delete kw.toggle;
    }
    if ('show' in kw) {
      const show = charsOf(kw.show);
      if (!show.length || show.some((md) => !this.available.includes(md))) delete kw.show;
      else kw.show = show;
    }
    Object.assign(this.pending, kw);
  }

  /** hand the current characters over to a runtime showing `show` (state, history, previous plan, controller); a new
   * character starts as a copy of the first shown one, where it is */
  _setShow(show) {
    if (show.join() === this.show.join()) return;
    const old = this.rt, oldCtl = this.ctl, oldShow = this.show;
    const rt = new TerrainLoop(this.L, this.infer, show, { hop: this.hop, blend: this.blend, noise: old.noiseSrc, bank: old.noise });
    rt.fallRule = this.fallRule;
    Object.assign(rt, { t: old.t, prevHop: old.prevHop });
    const held = this.anchor.length === oldShow.length ? this.anchor : oldShow.map(() => null), ctl = [], anchor = [];
    show.forEach((md, i) => {
      const k = oldShow.indexOf(md);
      if (k >= 0) { rt.chars[i] = old.chars[k]; ctl.push(oldCtl[k]); anchor.push(held[k]); return; }
      const c = old.chars[0];
      const prev = c.prev ? { R: c.prev.R, root: Float64Array.from(c.prev.root), n: c.prev.n } : null;
      rt.spawn(i, copyState(c.state), c.histR, Float64Array.from(c.histRoot), prev, KIN_MODES.has(md) ? 0 : null);
      ctl.push(oldCtl[0].copy([0, 0, 0]));
      anchor.push(held[0] == null ? null : Float32Array.from(held[0]));
    });
    Object.assign(this, { rt, ctl, show, anchor });
    this.fallenAt = new Map();
  }

  _setPlan(hop, blend) {
    this.hop = Math.min(Math.max(Math.round(hop), HOP_RANGE[0]), HOP_RANGE[1]);
    this.blend = Math.min(Math.max(Math.round(blend), 0), this.hop - 1);
    this.rt.hop = this.hop;
    this.rt.blend = this.blend;
  }

  _respawn(i) {
    const [x, z] = this.rt.rootXZ(i), f = this.ctl[i].facing(), yaw = Math.atan2(f[0], f[2]);
    const places = [];
    places[i] = [[x, z], yaw];
    this.rt.reset(this.start, places, i);
    this.ctl[i].reset(this.ground(i), f);
  }

  /** stick released and the controller at rest: every future row of the path condition = the rest point relative to
   * the character's current root, so a drifting G is pulled back; re-anchored past `slack` m */
  _hold(inp, conds, still = 0.05, slack = 0.5) {
    if (this.anchor.length !== this.ctl.length) this.anchor = this.ctl.map(() => null);
    const idle = inp.stick[0] === 0 && inp.stick[1] === 0;
    return conds.map(([xz, q], i) => {
      if (!idle || this.ctl[i].speed() > still) { this.anchor[i] = null; return [xz, q]; }
      const here = Float32Array.from(this.rt.rootXZ(i));
      if (this.anchor[i] == null || Math.hypot(this.anchor[i][0] - here[0], this.anchor[i][1] - here[1]) > slack) this.anchor[i] = here;
      const d = Float32Array.of(this.anchor[i][0] - here[0], this.anchor[i][1] - here[1]), out = new Float32Array(xz.length);
      for (let k = 0; k < out.length; k += 2) { out[k] = d[0]; out[k + 1] = d[1]; }
      return [out, q];
    });
  }

  /** a character's root within `edge` m of the map's border (MuJoCo x = BVH z, y = BVH x) */
  nearEdge() {
    const g = this.L.grid, e = this.edge;
    return this.rt.chars.some((c) => {
      const p = c.state.pos;
      return !(p[0] > g.x0 + e && p[0] < g.x1 - e && p[1] > g.y0 + e && p[1] < g.y1 - e);
    });
  }

  /**
   * one control step. inp: {stick [x, y], gait, facing (BVH [3] or null), camYaw, pace, speeds, turn {rate, move, leash},
   * plan {hop, blend}}. Returns {planned, label, setpoint, vel}.
   */
  async tick(inp) {
    if (inp.plan && (inp.plan.hop !== this.hop || inp.plan.blend !== this.blend)) this.pending.plan = { ...inp.plan };
    if (this.j === 0 && Object.keys(this.pending).length) {
      const p = this.pending;
      this.pending = {};
      if (p.reset) this.reset(...(p.reset === 'here' ? [this.rt.rootXZ(0), this.yawOf(0)] : []));
      if (p.show) this._setShow(p.show);
      if (p.plan) this._setPlan(p.plan.hop, p.plan.blend);
    }
    const rt = this.rt, j = this.j;
    this.gait.pace = inp.pace ?? 1;
    if (inp.speeds) Object.assign(this.gait.speeds, inp.speeds);
    if (inp.turn) Object.assign(this.turn, inp.turn);
    const cmd = command(inp.stick, inp.gait, inp.facing, this.gait, inp.camYaw ?? 0);
    const leash = this.turn.leash;
    this.ctl.forEach((c, i) => {
      c.rate = this.turn.rate;
      c.move = this.turn.move;
      c.control(this.ground(i), cmd.direction, cmd.vel, CTRL_DT, leash > 0 ? this.L.hipFacing(rt.chars[i].state) : null, leash);
    });
    const planned = j === 0;
    if (planned) {
      let conds = this.ctl.map((c) => c.conditioning());
      if (this.idleAnchor) conds = this._hold(inp, conds);
      this.lastConds = conds;
      await rt.plan(conds);
    }
    await rt.step(j);
    this.jStep = j;
    this.j = (j + 1) % (this.L.stride * this.hop);
    const t = rt.t * CTRL_DT;
    rt.chars.forEach((c, i) => {
      if (c.fell && !this.fallenAt.has(i)) { this.fallenAt.set(i, t); this.falls.push([Math.round(t * 100) / 100, c.mode]); }
      if (this.fallenAt.has(i) && t - this.fallenAt.get(i) >= this.fallReset && this.j === 0) { this._respawn(i); this.fallenAt.delete(i); this.respawns++; }
    });
    if (this.j === 0 && !this.pending.reset && this.nearEdge()) { this.pending.reset = 'home'; this.homes++; }
    return { planned, ...cmd };
  }

  yawOf(i) { const f = this.ctl[i].facing(); return Math.atan2(f[0], f[2]); }
}
