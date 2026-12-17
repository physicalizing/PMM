"""User input -> trajectory controller -> G's control signal; the same code as the browser demo's demo/loco/control.mjs.

Frame: BVH world, Y up, yaw = atan2(x, z); vectors are [x, y, z] lists. The controller keeps 76 samples at 30 fps
(sample 0 = now; 1..45 are G's path condition), re-anchored on the character's root every control step.
"""

import math

import numpy as np

FPS = 30
FUTURE = 45
SAMPLES = 76
MOVE_SENSITIVITY = 8.0  # 1/s
TURN_RATE = 120.0  # deg/s
HOP_RANGE = (2, 12)
LERP_EPS = 0.01
SPEEDS = {'walk': 1.02, 'run': 2.5, 'sprint': 3.5}  # m/s
RATIOS = {'walk': (0.8984, 0.8735), 'run': (0.888, 0.8113), 'sprint': (0.888, 0.8113)}  # side, back / forward


def _norm(v):
    return math.hypot(v[0], v[1], v[2])


def _unit(v):
    n = _norm(v)
    return [x / n for x in v] if n > 0 else list(v)


def yaw_of(d):
    return math.atan2(d[0], d[2])


def _pmod(a, b):
    return a - b * math.floor(a / b)


def _sign(x):
    return (x > 0) - (x < 0)


def ramp_planar(start, end, t, rate):
    """the heading ramped from start toward end at `rate` deg/s for time t"""
    if _norm(start) == 0 or _norm(end) == 0:
        return list(start if _norm(start) else end)
    y0, y1 = yaw_of(start), yaw_of(end)
    delta = _pmod(y1 - y0 + math.pi, 2 * math.pi) - math.pi
    step = min(abs(delta), (rate * math.pi / 180) * t)
    y = y0 + _sign(delta) * step
    return [math.sin(y), 0.0, math.cos(y)]


class TrajectoryController:
    def __init__(self, move=MOVE_SENSITIVITY, rate=TURN_RATE, n=SAMPLES):
        self.move, self.rate, self.n, self.dt = move, rate, n, 1 / FPS
        self.reset([0.0, 0.0, 0.0], [0.0, 0.0, 1.0])

    def reset(self, position, direction):
        d = _unit([direction[0], 0.0, direction[2]])
        self.pos = [list(position) for _ in range(self.n)]
        self.dir = [list(d) for _ in range(self.n)]
        self.vel = [[0.0, 0.0, 0.0] for _ in range(self.n)]

    def _resolve_direction(self, direction, velocity):
        d = list(direction)
        cur = self.dir[0]
        if _norm(d) == 0:
            d = list(velocity)
            if _norm(d) == 0:
                return list(cur) if _norm(cur) > 0 else [0.0, 0.0, 1.0]
        d = _unit(d)
        if cur[0] * d[0] + cur[1] * d[1] + cur[2] * d[2] < -0.9995 * _norm(cur):
            a = 2 * math.pi / 180
            d = [d[0] * math.cos(a) + d[2] * math.sin(a), 0.0, -d[0] * math.sin(a) + d[2] * math.cos(a)]
        return [d[0], 0.0, d[2]]

    def control(self, root, direction, velocity, dt, root_forward=None, leash=0.0):
        """one control step: root = the character's root ground point (x, 0, z), direction = facing setpoint (zeros =
        face the movement), velocity = planar velocity setpoint m/s"""
        if root_forward is not None and leash > 0:
            self._leash(root_forward, leash)
        direction = self._resolve_direction(direction, velocity)
        v0 = self.vel[0]
        if self.move:
            v = [x + (velocity[i] - x) * (1 - math.exp(-dt * self.move)) for i, x in enumerate(v0)]
        else:
            v = list(v0)
        if math.hypot(v[0] - velocity[0], v[1] - velocity[1], v[2] - velocity[2]) < LERP_EPS:
            v = list(velocity)
        self.vel[0] = v
        self.pos[0] = [root[0] + v[0] * dt, root[1] + v[1] * dt, root[2] + v[2] * dt]
        self.dir[0] = ramp_planar(self.dir[0], direction, dt, self.rate)
        step, gap0 = self.dt, [v[i] - velocity[i] for i in range(3)]
        cum = 0.0
        p = list(self.pos[0])
        for i in range(1, self.n):
            cum += min(i / FUTURE, 1)
            if self.move != 0:
                e = math.exp(-step * self.move * cum)
                g = [gap0[0] * e, gap0[1] * e, gap0[2] * e]
                if _norm(g) < LERP_EPS:
                    g = [0.0, 0.0, 0.0]
            else:
                g = list(gap0)
            vi = [velocity[k] + g[k] for k in range(3)]
            self.vel[i] = vi
            p = [p[0] + step * vi[0], p[1] + step * vi[1], p[2] + step * vi[2]]
            self.pos[i] = list(p)
            self.dir[i] = ramp_planar(self.dir[0], direction, i * step, self.rate)

    def _leash(self, body, limit_deg):
        cur = self.dir[0]
        if _norm(cur) == 0 or math.hypot(body[0], body[2]) == 0:
            return
        yc, yb = yaw_of(cur), yaw_of(body)
        d = _pmod(yc - yb + math.pi, 2 * math.pi) - math.pi
        lim = limit_deg * math.pi / 180
        if abs(d) > lim:
            y = yb + _sign(d) * lim
            self.dir[0] = [math.sin(y), 0.0, math.cos(y)]

    def conditioning(self):
        """traj_xz (45,2) = samples 1..45 minus sample 0, traj_q (45,4) wxyz yaw quaternions; float32"""
        xz, q, p0 = np.zeros((FUTURE, 2), np.float32), np.zeros((FUTURE, 4), np.float32), self.pos[0]
        for k in range(FUTURE):
            p, d = self.pos[k + 1], self.dir[k + 1]
            xz[k] = (p[0] - p0[0], p[2] - p0[2])
            y = math.atan2(d[0], d[2])
            q[k, 0], q[k, 2] = math.cos(y / 2), math.sin(y / 2)
        return xz, q

    def facing(self):
        return list(self.dir[0])

    def speed(self):
        return _norm(self.vel[0])


class Gait:
    """forward speed setpoints (m/s) x pace x a direction factor (side / back slower)"""

    def __init__(self, speeds=None, pace=1.0):
        self.speeds, self.pace = dict(speeds or SPEEDS), pace

    def setpoint(self, gait, angle=0.0):
        side, back = RATIOS[gait]
        a = min(abs(angle), 180)
        f = 1 + (side - 1) * a / 90 if a <= 90 else side + (back - side) * (a - 90) / 90
        return self.pace * self.speeds[gait] * f

    @staticmethod
    def mode(angle, moving=True):
        if not moving:
            return 'idle'
        a = abs(angle)
        return 'forward' if a < 45 else 'strafe' if a < 135 else 'backpedal'


def stick_to_world(stick, cam_yaw=0.0):
    """stick (x, y): +y = away from the camera, +x = right -> world planar vector; cam_yaw = the camera's azimuth
    about +Y (0 = camera on +Z looking at -Z)"""
    c, s = math.cos(cam_yaw), math.sin(cam_yaw)
    return [c * stick[0] - s * stick[1], 0.0, -s * stick[0] - c * stick[1]]


def command(stick, gait_name, facing, gait, cam_yaw=0.0):
    """-> {vel, direction, setpoint, label}"""
    move = stick_to_world(stick, cam_yaw)
    n = _norm(move)
    if n > 1:
        move = [x / n for x in move]
    moving = n > 0
    angle = 0.0
    if moving and facing is not None:
        f, u = _unit(facing), _unit(move)
        cy = f[2] * u[0] - f[0] * u[2]
        angle = math.atan2(cy, f[0] * u[0] + f[1] * u[1] + f[2] * u[2]) * 180 / math.pi
    sp = gait.setpoint(gait_name, angle) if moving else 0.0
    direction = _unit(facing) if facing is not None else [0.0, 0.0, 0.0]
    label = f'{gait_name} {Gait.mode(angle, moving)}' if moving else 'idle'
    return {'vel': [sp * x for x in move], 'direction': direction, 'setpoint': sp, 'label': label}


# scripted inputs: timed events {t, stick, gait, facing, end}; facing in degrees of BVH yaw (0 = +Z), or null = face
# the movement
SCRIPTS = {
    'tour': [{'t': 0, 'stick': [0, 0], 'gait': 'walk'}, {'t': 1, 'stick': [0, 1]}, {'t': 6, 'stick': [1, 0]},
             {'t': 10, 'stick': [0, 1], 'gait': 'run'}, {'t': 14, 'stick': [-1, 0]}, {'t': 17, 'stick': [0, 0], 'gait': 'walk'},
             {'t': 21, 'end': True}],
    'walk': [{'t': 0, 'stick': [0, 1], 'gait': 'walk'}, {'t': 15, 'end': True}],
    'run': [{'t': 0, 'stick': [0, 1], 'gait': 'walk'}, {'t': 2, 'gait': 'run'}, {'t': 15, 'end': True}],
    'sprint': [{'t': 0, 'stick': [0, 1], 'gait': 'walk'}, {'t': 2, 'gait': 'run'}, {'t': 4, 'gait': 'sprint'},
               {'t': 12, 'gait': 'walk'}, {'t': 16, 'end': True}],
    'turns': [{'t': 0, 'stick': [0, 1], 'gait': 'walk'}, {'t': 3, 'stick': [1, 0]}, {'t': 6, 'stick': [0, 1]},
              {'t': 9, 'stick': [-1, 0]}, {'t': 12, 'stick': [1, 0]}, {'t': 16, 'end': True}],
    'stop': [{'t': 0, 'stick': [0, 0], 'gait': 'walk'}, {'t': 2, 'stick': [0, 1]}, {'t': 5, 'stick': [0, 0]},
             {'t': 8, 'stick': [0, 1], 'gait': 'run'}, {'t': 11, 'stick': [0, 0]}, {'t': 15, 'end': True}],
    'idle': [{'t': 0, 'stick': [0, 0], 'gait': 'walk'}, {'t': 10, 'end': True}],
    'sharp': [{'t': 0, 'stick': [0, 1], 'gait': 'walk'}, {'t': 3, 'gait': 'run'}, {'t': 6, 'stick': [1, 0]},
              {'t': 9, 'stick': [-1, 0]}, {'t': 12, 'stick': [0, 1]}, {'t': 15, 'gait': 'sprint'}, {'t': 18, 'stick': [1, 0]},
              {'t': 21, 'stick': [-1, 0]}, {'t': 24, 'stick': [0, -1]}, {'t': 27, 'stick': [0, 1]},
              {'t': 30, 'stick': [0.7071, -0.7071]}, {'t': 33, 'gait': 'run'}, {'t': 36, 'gait': 'walk'}, {'t': 40, 'end': True}],
}  # fmt: skip


class InputScript:
    """timed input events -> the held state at time t"""

    def __init__(self, events, name='script'):
        self.events = sorted(events, key=lambda e: e['t'])
        self.name = name
        ends = [e['t'] for e in self.events if e.get('end')]
        self.end = ends[0] if ends else self.events[-1]['t'] + 5
        self.i, self.stick, self.gait, self.facing = 0, [0.0, 0.0], 'walk', None

    def due(self, t):
        out = []
        while self.i < len(self.events) and self.events[self.i]['t'] <= t + 1e-9:
            e = self.events[self.i]
            self.i += 1
            if 'stick' in e:
                self.stick = [float(x) for x in e['stick']]
            if 'gait' in e:
                self.gait = e['gait']
            if 'facing' in e:
                f = e['facing']
                self.facing = None if f is None else [math.sin(math.radians(f)), 0.0, math.cos(math.radians(f))]
            out.append(e)
        return out
