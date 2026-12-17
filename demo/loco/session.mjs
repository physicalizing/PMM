// One input stream -> per-character trajectory controllers -> LocoLoop, one 60 Hz control step per tick:
// the Session (the shown subset of the four characters and its hand-overs, the idle anchor,
// falls and stand-up, hop / blend changes at block boundaries). Order per tick: every controller
// steps with the input and its character's current root; on a block boundary (every 2 hop steps) the controllers'
// conditioning goes to plan(); then step().

import { TrajectoryController, Gait, command, HOP_RANGE, MOVE_SENSITIVITY, TURN_RATE } from './control.mjs';
import { LocoLoop, KIN_MODES, copyState } from './core.mjs';

export const CHARS = ['physics', 'kinematic', 'wm', 'base']; // runtime order: index 0 = physics when shown
export const VIEW = ['base', 'kinematic', 'wm', 'physics']; // on screen left to right (keys 1 - 4): the baseline first, ours with physics last
// the baseline = the G trained alone, titled by the method it stands for
export const TITLE = { base: 'CAMDM', kinematic: 'Ours (G only)', wm: 'Ours (G + π + WM)', physics: 'Ours (G + π, physics)' };
export const CTRL_DT = 1 / 60;

export const charsOf = (show) => CHARS.filter((md) => show.includes(md));

/** where each character stands, in spacing units to the left of the facing: the views' order centred */
function side(show) {
  const v = VIEW.filter((md) => show.includes(md));
  return Object.fromEntries(v.map((md, k) => [md, (v.length - 1) / 2 - k]));
}

export class Session {
  /**
   * L: core.Loco; infer: the networks; start: the standing start ({state, hist, yaw, lift}); noise: the bank's source.
   * available: the characters these models can show.
   */
  constructor(L, infer, start, { show = ['wm', 'base'], hop = 3, blend = 2, spacing = 0, fallReset = 1.5, idleAnchor = true,
    turnRate = TURN_RATE, moveSens = MOVE_SENSITIVITY, leash = 0, noise, available = CHARS } = {}) {
    Object.assign(this, { L, infer, start, hop, blend, spacing, fallReset, idleAnchor, available });
    this.anchor = [];
    this.gait = new Gait();
    this.turn = { rate: turnRate, move: moveSens, leash };
    this.j = this.jStep = 0;
    this.show = charsOf(show);
    this.rt = new LocoLoop(L, infer, this.show, { hop, blend, noise });
    this.pending = {};
    this.fallenAt = new Map();
    this.falls = [];
    this.reset();
  }

  /** the characters side by side around center (BVH xz), facing yaw (pi = -Z) */
  places(center = [0, 0], yaw = Math.PI) {
    const left = [Math.cos(yaw), -Math.sin(yaw)], sd = side(this.show);
    return this.show.map((md) => [[center[0] + this.spacing * sd[md] * left[0], center[1] + this.spacing * sd[md] * left[1]], yaw]);
  }

  reset(center = [0, 0], yaw = Math.PI) {
    const places = this.places(center, yaw);
    this.rt.reset(this.start, places);
    this.ctl = places.map(([, y], i) => {
      const c = new TrajectoryController(this.turn.move, this.turn.rate);
      c.reset(this.ground(i), [Math.sin(y), 0, Math.cos(y)]);
      return c;
    });
    this.fallenAt = new Map();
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

  /** hand the current characters over to a runtime showing `show` (state, history, previous plan, controller) */
  _setShow(show) {
    if (show.join() === this.show.join()) return;
    const old = this.rt, oldCtl = this.ctl, oldShow = this.show;
    const rt = new LocoLoop(this.L, this.infer, show, { hop: this.hop, blend: this.blend, noise: old.noiseSrc, bank: old.noise });
    Object.assign(rt, { t: old.t, prevHop: old.prevHop });
    const held = this.anchor.length === oldShow.length ? this.anchor : oldShow.map(() => null);
    const oldSide = side(oldShow), newSide = side(show), ctl = [], anchor = [];
    show.forEach((md, i) => {
      const k = oldShow.indexOf(md);
      if (k >= 0) { rt.chars[i] = old.chars[k]; ctl.push(oldCtl[k]); anchor.push(held[k]); return; }
      const c = old.chars[0];
      let off = [0, 0];
      if (show.length > 1) {
        const f = oldCtl[0].facing(), rel = newSide[md] - ((oldShow.length > 1 ? oldSide : newSide)[c.mode] ?? 0);
        off = [rel * this.spacing * f[2], -rel * this.spacing * f[0]];
      }
      const st = copyState(c.state);
      st.pos[0] += off[1]; st.pos[1] += off[0];
      const hr = Float64Array.from(c.histRoot);
      for (let f = 0; f < this.L.K; f++) { hr[3 * f] += off[0]; hr[3 * f + 2] += off[1]; }
      let prev = null;
      if (c.prev) {
        const root = Float64Array.from(c.prev.root);
        for (let f = 0; f < c.prev.n; f++) { root[3 * f] += off[0]; root[3 * f + 2] += off[1]; }
        prev = { R: c.prev.R, root, n: c.prev.n };
      }
      rt.spawn(i, st, c.histR, hr, prev, KIN_MODES.has(md) ? 0 : null);
      ctl.push(oldCtl[0].copy([off[0], 0, off[1]]));
      anchor.push(held[0] == null ? null : Float32Array.of(held[0][0] + off[0], held[0][1] + off[1]));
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

  /**
   * one control step. inp: {stick [x, y], gait, facing (BVH [3] or null), camYaw, pace, speeds, turn {rate, move, leash},
   * plan {hop, blend}}. Returns {planned, label, setpoint, vel}.
   */
  async tick(inp) {
    if (inp.plan && (inp.plan.hop !== this.hop || inp.plan.blend !== this.blend)) this.pending.plan = { ...inp.plan };
    if (this.j === 0 && Object.keys(this.pending).length) {
      const p = this.pending;
      this.pending = {};
      if (p.reset) this.reset(p.reset === 'here' ? this.rt.rootXZ(0) : [0, 0]);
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
      if (this.fallenAt.has(i) && t - this.fallenAt.get(i) >= this.fallReset && this.j === 0) { this._respawn(i); this.fallenAt.delete(i); }
    });
    return { planned, ...cmd };
  }
}
