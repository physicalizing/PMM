// The PFNN page's input conventions, shared by the page and the worker: the page's input ->
// the demo's SDL joystick, the map's home, the runtime parameters, and the scripted inputs.

import { restAxes, STICK_L_H, STICK_L_V, TRIGGER_L, TRIGGER_R } from './pfnn.mjs';

/**
 * The runtime parameters : both characters, G only and G in the physics loop alike.
 *   original  PFNN's demo (pfnn.cpp): gait blend 0.1 per frame, no facing assist -- the runtime
 *             the paper's evaluation uses, bit for bit
 *   page      the page's default: gait blend 0.3 per frame (stand / walk / jog reach 90 % in 100 ms instead of 350)
 * responsive turning (a toggle, off by default; not with 'original'): after the network's own turn the root's facing
 * moves 2.5 % per frame toward the commanded direction while moving (the body turns about the root; planted feet slide)
 */
export const RUNTIMES = { original: { gaitSmooth: 0.1, faceAssist: 0 }, page: { gaitSmooth: 0.3, faceAssist: 0 } };
export const RESPONSIVE_TURN = 0.025;
/** {runtime: 'page' | 'original', responsive: bool} -> the runtimes' tune {gaitSmooth, faceAssist} */
export function runtimeOf({ runtime = 'page', responsive = false } = {}) {
  const base = RUNTIMES[runtime] ?? RUNTIMES.page;
  return { ...base, faceAssist: runtime !== 'original' && responsive ? RESPONSIVE_TURN : 0 };
}

/**
 * input {stick [x right, y away from the camera], gait 'walk' | 'run' | 'sprint', strafe 0..1, trigger (raw right
 * trigger or null), camYaw (the page's orbit azimuth, MuJoCo frame)} -> {ax: the joystick's 6 axes, yaw: the demo
 * camera's yaw}. As pfnn.cpp l. 1445-1499: the left stick moves in the camera's frame, the right trigger sets the
 * speed and the jog gait (released: walk, 2.5 cm/frame at full stick; half: 5; full: 7.5), the left trigger strafes
 * (faces the camera). The demo camera looks where the page's camera looks: forward on the floor (-cos az, -sin az) in
 * MuJoCo = PFNN (x, z) = (-sin az, -cos az), heading f = atan2(-sin az, -cos az), demo yaw = f + pi/2.
 */
export function joystickOf(input) {
  const ax = restAxes();
  let [sx, sy] = input.stick;
  const n = Math.hypot(sx, sy);
  if (n > 1) { sx /= n; sy /= n; }
  ax[STICK_L_H] = sx * 32767;
  ax[STICK_L_V] = -sy * 32767;
  ax[TRIGGER_R] = input.trigger != null ? input.trigger : input.gait === 'sprint' ? 32767 : input.gait === 'run' ? 0 : -32768;
  ax[TRIGGER_L] = -32768 + 65535 * Math.min(1, Math.max(0, +input.strafe || 0));
  const az = input.camYaw ?? 0, heading = Math.atan2(-Math.sin(az), -Math.cos(az));
  return { ax, yaw: heading + Math.PI / 2 };
}

/** home: the smoothest point near the middle of the (tiled) map, PFNN world cm (1 m lattice over the central half,
 * at most +-6 m; height spread over a 2 m disc plus a pull toward the centre); facing -Z = MuJoCo -x, away from the
 * page's default camera */
export function homeOf(hm) {
  const [x0, x1, z0, z1] = hm.extent, cx = (x0 + x1) / 2, cz = (z0 + z1) / 2, hx = Math.min((x1 - x0) / 4, 600), hz = Math.min((z1 - z0) / 4, 600);
  let best = null;
  for (let x = cx - hx; x <= cx + hx; x += 100) for (let z = cz - hz; z <= cz + hz; z += 100) {
    let lo = Infinity, hi = -Infinity;
    for (let a = 0; a < 16; a++) for (const r of [50, 100]) { const y = hm.sample(x + r * Math.cos((a * Math.PI) / 8), z + r * Math.sin((a * Math.PI) / 8)); lo = Math.min(lo, y); hi = Math.max(hi, y); }
    const score = hi - lo + 0.01 * Math.hypot(x - cx, z - cz);
    if (!best || score < best[0]) best = [score, x, z];
  }
  return { pos: [best[1], best[2]], yaw: Math.PI };
}

/** scripted inputs (?script=<name>, tests): the stick in the camera's frame (the page's default camera, azimuth 0.35),
 * loco/control.mjs InputScript events. hills (30 s): walk, turn, run, turn back, walk back, stop; tour (30 s): walk,
 * run, sprint, turn, stop, run back, stop */
export const SCRIPTS = {
  hills: [{ t: 0, stick: [0, 0], gait: 'walk' }, { t: 1, stick: [0, 1] }, { t: 7, stick: [1, 0] }, { t: 11, stick: [0, 1], gait: 'run' },
    { t: 16, stick: [-1, 0], gait: 'walk' }, { t: 20, stick: [0, -1] }, { t: 25, stick: [0, 1] }, { t: 28, stick: [0, 0] }, { t: 30, end: true }],
  tour: [{ t: 0, stick: [0, 1], gait: 'walk' }, { t: 4, gait: 'run' }, { t: 8, gait: 'sprint' }, { t: 11, stick: [1, 0], gait: 'walk' }, { t: 15, stick: [0, 1] },
    { t: 20, stick: [0, 0] }, { t: 22, stick: [0, -1], gait: 'run' }, { t: 27, stick: [0, 0] }, { t: 30, end: true }],
};
// drive60 (60 s; the terrain page has the same): hills, then tour
SCRIPTS.drive60 = [...SCRIPTS.hills.filter((e) => !e.end), ...SCRIPTS.tour.map((e) => ({ ...e, t: e.t + 30 }))];
export const DEFAULT_AZIMUTH = 0.35;
