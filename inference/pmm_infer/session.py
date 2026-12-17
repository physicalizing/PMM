"""One input stream -> per-character trajectory controllers -> LocoLoop, one 60 Hz control step per tick (the browser
demo's demo/loco/session.mjs): the idle anchor, falls and stand-up, hop / blend changes and resets at block
boundaries. Order per tick: every controller steps with the input and its character's current root; on a block boundary
(every 2 hop steps) the controllers' conditioning (or a route's) goes to plan(); then step().

The characters are fixed for a session (the browser's show / hide hand-over is not needed offline).
"""

import math

import numpy as np

from .control import HOP_RANGE, MOVE_SENSITIVITY, TURN_RATE, Gait, TrajectoryController, command
from .core import LocoLoop

CHARS = ('physics', 'kinematic', 'wm', 'base')  # runtime order
VIEW = ('base', 'kinematic', 'wm', 'physics')  # left to right on screen
CTRL_DT = 1 / 60


def chars_of(show):
    return [md for md in CHARS if md in show]


class Session:
    def __init__(self, L, infer, start, show=('physics',), hop=3, blend=2, spacing=0.0, fall_reset=1.5, idle_anchor=True,
                 turn_rate=TURN_RATE, move_sens=MOVE_SENSITIVITY, leash=0.0, noise=None, mujoco=None):  # fmt: skip
        self.L, self.infer, self.start, self.hop, self.blend = L, infer, start, hop, blend
        self.spacing, self.fall_reset, self.idle_anchor = spacing, fall_reset, idle_anchor
        self.anchor = []
        self.gait = Gait()
        self.turn = {'rate': turn_rate, 'move': move_sens, 'leash': leash}
        self.j = self.j_step = 0
        self.show = chars_of(show)
        self.rt = LocoLoop(L, infer, self.show, hop=hop, blend=blend, noise=noise, mujoco=mujoco)
        self.pending = {}
        self.fallen_at, self.falls = {}, []
        self.last_conds = None
        self.reset()

    def _side(self):
        v = [md for md in VIEW if md in self.show]
        return {md: (len(v) - 1) / 2 - k for k, md in enumerate(v)}

    def places(self, center=(0.0, 0.0), yaw=math.pi):
        left, sd = [math.cos(yaw), -math.sin(yaw)], self._side()
        return [
            ([center[0] + self.spacing * sd[md] * left[0], center[1] + self.spacing * sd[md] * left[1]], yaw)
            for md in self.show
        ]

    def reset(self, center=(0.0, 0.0), yaw=math.pi):
        places = self.places(center, yaw)
        self.rt.reset(self.start, places)
        self.ctl = []
        for i, (_, y) in enumerate(places):
            c = TrajectoryController(self.turn['move'], self.turn['rate'])
            c.reset(self.ground(i), [math.sin(y), 0.0, math.cos(y)])
            self.ctl.append(c)
        self.fallen_at = {}

    def ground(self, i):
        x, z = self.rt.root_xz(i)
        return [x, 0.0, z]

    def request(self, **kw):
        """reset ('here' | 'origin') / plan {hop, blend}, applied at the next block boundary"""
        self.pending.update(kw)

    def _set_plan(self, hop, blend):
        self.hop = min(max(round(hop), HOP_RANGE[0]), HOP_RANGE[1])
        self.blend = min(max(round(blend), 0), self.hop - 1)
        self.rt.hop, self.rt.blend = self.hop, self.blend

    def _respawn(self, i):
        x, z = self.rt.root_xz(i)
        f = self.ctl[i].facing()
        places = [None] * self.rt.B
        places[i] = ([x, z], math.atan2(f[0], f[2]))
        self.rt.reset(self.start, places, i)
        self.ctl[i].reset(self.ground(i), f)

    def _hold(self, inp, conds, still=0.05, slack=0.5):
        """stick released and the controller at rest: every future row of the path condition = the rest point relative
        to the character's current root, so a drifting G is pulled back; re-anchored past `slack` m"""
        if len(self.anchor) != len(self.ctl):
            self.anchor = [None] * len(self.ctl)
        idle = inp['stick'][0] == 0 and inp['stick'][1] == 0
        out = []
        for i, (xz, q) in enumerate(conds):
            if not idle or self.ctl[i].speed() > still:
                self.anchor[i] = None
                out.append((xz, q))
                continue
            here = np.array(self.rt.root_xz(i), np.float32)
            if self.anchor[i] is None or math.hypot(*(self.anchor[i] - here)) > slack:
                self.anchor[i] = here
            d = np.array(self.anchor[i] - here, np.float32)
            out.append((np.broadcast_to(d, xz.shape).astype(np.float32), q))
        return out

    def tick(self, inp, conds=None):
        """one control step. inp: {stick [x, y], gait, facing (BVH [3] or None), cam_yaw, pace, speeds, turn, plan}.
        conds: a route's G conditioning for this block (per character), used in place of the controllers' when given.
        Returns the command {planned, label, setpoint, vel, direction}."""
        if inp.get('plan') and (inp['plan']['hop'] != self.hop or inp['plan']['blend'] != self.blend):
            self.pending['plan'] = dict(inp['plan'])
        if self.j == 0 and self.pending:
            p, self.pending = self.pending, {}
            if p.get('reset'):
                self.reset(self.rt.root_xz(0) if p['reset'] == 'here' else (0.0, 0.0))
            if p.get('plan'):
                self._set_plan(p['plan']['hop'], p['plan']['blend'])
        rt, j = self.rt, self.j
        self.gait.pace = inp.get('pace', 1.0)
        if inp.get('speeds'):
            self.gait.speeds.update(inp['speeds'])
        if inp.get('turn'):
            self.turn.update(inp['turn'])
        cmd = command(inp['stick'], inp['gait'], inp.get('facing'), self.gait, inp.get('cam_yaw', 0.0))
        leash = self.turn['leash']
        for i, c in enumerate(self.ctl):
            c.rate, c.move = self.turn['rate'], self.turn['move']
            c.control(self.ground(i), cmd['direction'], cmd['vel'], CTRL_DT,
                      self.L.hip_facing(rt.chars[i].state) if leash > 0 else None, leash)  # fmt: skip
        planned = j == 0
        if planned:
            if conds is None:
                conds = [c.conditioning() for c in self.ctl]
                if self.idle_anchor:
                    conds = self._hold(inp, conds)
            self.last_conds = conds
            rt.plan(conds)
        rt.step(j)
        self.j_step = j
        self.j = (j + 1) % (self.L.stride * self.hop)
        t = rt.t * CTRL_DT
        for i, c in enumerate(rt.chars):
            if c.fell and i not in self.fallen_at:
                self.fallen_at[i] = t
                self.falls.append((round(t * 100) / 100, c.mode))
            if i in self.fallen_at and t - self.fallen_at[i] >= self.fall_reset and self.j == 0:
                self._respawn(i)
                del self.fallen_at[i]
        return {'planned': planned, **cmd}
