// The PFNN runtime as the physics evaluation runs it, for one character. Only what it calls:
// command_joystick (the demo's pre_render without areas: no crouch, no jump / bump), network_step (MODE_CONSTANT, the
// heights through `hfn`, the lattice), post_render, readout_local, and the state copy. The camera is the yaw the
// joystick mapping gives (no orbit object, pitch irrelevant). The network is pfnn.mjs's Net (the 50 phase tables of
// the control points).
//
// Numerics as torch float32: every elementwise operation rounded with Math.fround in the evaluation's order
// (scalars cast to float32), small matrix products accumulated in double and rounded once.
//
//   const st = newState(J);  commandJoystick(st, axes, camYaw, tune);  const { Yp, rot, pos } = networkStep(st, net, hfn);
//   postRender(st, Yp, tune);  const { R, root } = readoutLocal(rot, pos, parents);
//   hfn(x_cm, z_cm) -> cm: the terrain under a PFNN-world point; state arrays Float32Array, PFNN world (Y up, cm, +Z)
//   tune (../control.mjs RUNTIMES, optional): {gaitSmooth, faceAssist}; omitted = the evaluation's (0.1, 0)

const f = Math.fround;
export const LENGTH = 120, HALF = 60, W = 12;
const PI = Math.PI, FPI = f(Math.PI), F2PI = f(2 * Math.PI);
const STICK_L_H = 0, STICK_L_V = 1, TRIGGER_L = 4, TRIGGER_R = 5;
const S_DIR = f(0.9), S_VEL = f(0.9), S_STRAFE = f(0.9), S_CROUCH = f(0.9), S_GAIT = f(0.1), S_JOINT = f(0.5);
const WIDTH = f(25.0);

export function newState(J) {
  const tdir = new Float32Array(3 * LENGTH);
  for (let i = 0; i < LENGTH; i++) tdir[3 * i + 2] = 1;
  return { tpos: new Float32Array(3 * LENGTH), tdir, theight: new Float32Array(LENGTH), gait: new Float32Array(6 * LENGTH), phase: 0,
    target_vel: new Float32Array(3), target_dir: Float32Array.of(0, 0, 1), strafe: 0, crouched: 0,
    jpos: new Float32Array(3 * J), jvel: new Float32Array(3 * J) };
}

export function cloneState(s) {
  const o = {};
  for (const [k, v] of Object.entries(s)) o[k] = typeof v === 'number' ? v : v.slice();
  return o;
}

// ---------------------------------------------------------------------------------------------------------- helpers
export const yawOf = (x, z) => f(Math.atan2(x, z));
/** rot_y(a) v: [c x + s z, y, -s x + c z] */
export function rotyApply(a, x, y, z, out, o = 0) {
  const c = f(Math.cos(a)), s = f(Math.sin(a));
  out[o] = f(f(c * x) + f(s * z)); out[o + 1] = y; out[o + 2] = f(f(f(-s) * x) + f(c * z));
  return out;
}
/** rot_y(a)^-1 v: [c x - s z, y, s x + c z] */
export function rotyInvApply(a, x, y, z, out, o = 0) {
  const c = f(Math.cos(a)), s = f(Math.sin(a));
  out[o] = f(f(c * x) - f(s * z)); out[o + 1] = y; out[o + 2] = f(f(s * x) + f(c * z));
  return out;
}
const mix = (x, y, a) => f(x + f(a * f(y - x)));
/** torch.remainder on float32: fmod, then the divisor's sign */
function remainder(a, b) { let m = f(a % b); if (m !== 0 && (b < 0) !== (m < 0)) m = f(m + b); return m; }
/** mix_directions: the yaw angle interpolated along the shortest arc -> (sin t, 0, cos t) into out[o] */
function mixDirections(x0, x2, y0, y2, a, out, o) {
  const ax = yawOf(x0, x2), ay = yawOf(y0, y2), d = f(remainder(f(f(ay - ax) + FPI), F2PI) - FPI), t = f(ax + f(a * d));
  out[o] = f(Math.sin(t)); out[o + 1] = 0; out[o + 2] = f(Math.cos(t));
}
function norm3(x, y, z) { return f(Math.sqrt(f(f(f(x * x) + f(y * y)) + f(z * z)))); }

/** quat_exp_mat: log rotation l -> rotation matrix (row-major) into out[o] */
function quatExpMat(l0, l1, l2, out, o) {
  const w = f(Math.sqrt(Math.max(f(f(f(l0 * l0) + f(l1 * l1)) + f(l2 * l2)), f(1e-20)))), small = w < 0.01;
  const ws = small ? 1 : w, sw = f(f(Math.sin(ws)) / ws);
  let qw = small ? 1 : f(Math.cos(ws)), x = small ? 0 : f(l0 * sw), y = small ? 0 : f(l1 * sw), z = small ? 0 : f(l2 * sw);
  const n = f(Math.sqrt(f(f(f(f(qw * qw) + f(x * x)) + f(y * y)) + f(z * z))));
  qw = f(qw / n); x = f(x / n); y = f(y / n); z = f(z / n);
  const xx = f(x * x), yy = f(y * y), zz = f(z * z), xz = f(x * z), xy = f(x * y), yz = f(y * z), wx = f(qw * x), wy = f(qw * y), wz = f(qw * z);
  out[o] = f(1 - f(2 * f(yy + zz))); out[o + 1] = f(2 * f(xy - wz)); out[o + 2] = f(2 * f(xz + wy));
  out[o + 3] = f(2 * f(xy + wz)); out[o + 4] = f(1 - f(2 * f(xx + zz))); out[o + 5] = f(2 * f(yz - wx));
  out[o + 6] = f(2 * f(xz - wy)); out[o + 7] = f(2 * f(yz + wx)); out[o + 8] = f(1 - f(2 * f(xx + yy)));
}

// ---------------------------------------------------------------------------------------------------------- pre_render
/** command_joystick (pre_render l. 1445-1549 without areas): axes (6, SDL ranges), camYaw (the demo camera's yaw) */
export function commandJoystick(st, axes, camYaw, tune = null) {
  const H = HALF, sGait = tune ? f(tune.gaitSmooth) : S_GAIT;
  let xv = -axes[STICK_L_H], yv = -axes[STICK_L_V];
  if (Math.abs(xv) + Math.abs(yv) < 10000) xv = yv = 0;
  xv = f(xv); yv = f(yv);
  const cy = f(camYaw), t0 = f(-f(Math.cos(cy))), t2 = f(Math.sin(cy)), tn = norm3(t0, 0, t2);
  const tdn = [f(t0 / tn), 0, f(t2 / tn)];
  const trigR = f(axes[TRIGGER_R]), speed = f(2.5 + f(2.5 * f(f(trigR / 32768.0) + 1.0)));
  const tv = new Float32Array(3);
  rotyApply(yawOf(tdn[0], tdn[2]), f(xv / 32768.0), 0, f(yv / 32768.0), tv);
  const tg = st.target_vel;
  for (let k = 0; k < 3; k++) tg[k] = mix(tg[k], f(speed * tv[k]), S_VEL);
  const strafeT = f(f(f(f(axes[TRIGGER_L]) / 32768.0) + 1.0) / 2.0);
  st.strafe = mix(st.strafe, strafeT, S_STRAFE);
  const tvlen = norm3(tg[0], tg[1], tg[2]);
  const tvd = tvlen < 1e-5 ? st.target_dir.slice() : Float32Array.from(tg, (v) => f(v / Math.max(tvlen, f(1e-30))));
  const tdn2 = new Float32Array(3), td = st.target_dir;
  mixDirections(tvd[0], tvd[2], tdn[0], tdn[2], st.strafe, tdn2, 0);
  mixDirections(td[0], td[2], tdn2[0], tdn2[2], S_DIR, td, 0);
  st.crouched = mix(st.crouched, 0, S_CROUCH);
  // gait targets (l. 1470-1499)
  const isStand = tvlen < 0.1, isCrouch = st.crouched > 0.1, jog = f(f(trigR / 32768.0) + 1.0) !== 0;
  const tgt = [isStand ? f(1 - Math.min(Math.max(f(tvlen / f(0.1)), 0), 1)) : 0, !isStand && !isCrouch && !jog ? 1 : 0,
    !isStand && !isCrouch && jog ? 1 : 0, !isStand && isCrouch ? st.crouched : 0, 0, 0];
  const g = st.gait, gH = new Float32Array(6);
  for (let c = 0; c < 6; c++) gH[c] = mix(g[6 * H + c], tgt[c], sGait);
  // future trajectory (l. 1503-1549)
  const s = st.strafe, biasPos = f(0.5 + f(s * 0.5)), biasDir = f(2.0 + f(s * -1.5));
  const tp = st.tpos, tdir = st.tdir, acc = [0, 0, 0];
  const fut = new Float32Array(3 * LENGTH), fdir = new Float32Array(3 * LENGTH);
  for (let i = H + 1; i < LENGTH; i++) {
    const fr = f(1 - f(f(i - H) / H)), sp = f(1 - f(Math.pow(fr, biasPos))), sd = f(1 - f(Math.pow(fr, biasDir)));
    for (let k = 0; k < 3; k++) {
      const d = f(tp[3 * i + k] - tp[3 * (i - 1) + k]);
      acc[k] = f(acc[k] + mix(d, tg[k], sp)); // torch.cumsum: sequential float32
      fut[3 * i + k] = f(tp[3 * H + k] + acc[k]);
    }
    mixDirections(tdir[3 * i], tdir[3 * i + 2], td[0], td[2], sd, fdir, 3 * i);
  }
  for (let i = H + 1; i < LENGTH; i++) {
    for (let k = 0; k < 3; k++) { tp[3 * i + k] = fut[3 * i + k]; tdir[3 * i + k] = fdir[3 * i + k]; }
    st.theight[i] = st.theight[H];
  }
  for (let i = H; i < LENGTH; i++) for (let c = 0; c < 6; c++) g[6 * i + c] = c === 4 ? 0 : gH[c]; // jump 0 from H on
  for (let i = 0; i < LENGTH; i++) g[6 * i + 5] = 0; // bump 0 (no walls)
}

/** network_step (pre_render l. 1586-1724 after the command): heights, the input, the regression, the joints.
 * -> {X, Yp, rot (J*9 global, row-major), pos (J*3 cm)} */
export function networkStep(st, net, hfn) {
  const H = HALF, tp = st.tpos, td = st.tdir, J = st.jpos.length / 3;
  const yaw = new Float32Array(LENGTH);
  for (let i = 0; i < LENGTH; i++) yaw[i] = yawOf(td[3 * i], td[3 * i + 2]);
  for (let i = H; i < LENGTH; i++) tp[3 * i + 1] = hfn(tp[3 * i], tp[3 * i + 2]);
  let acc = 0;
  for (let k = 0; k < W; k++) acc = f(acc + f(tp[30 * k + 1] / W));
  st.theight[H] = acc;
  const root = [tp[3 * H], acc, tp[3 * H + 2]], yH = yaw[H];
  const X = new Float32Array(net.xdim), v = new Float32Array(3);
  for (let k = 0; k < W; k++) {
    const i = 10 * k;
    rotyInvApply(yH, f(tp[3 * i] - root[0]), f(tp[3 * i + 1] - root[1]), f(tp[3 * i + 2] - root[2]), v);
    X[k] = v[0]; X[W + k] = v[2];
    rotyInvApply(yH, td[3 * i], td[3 * i + 1], td[3 * i + 2], v);
    X[2 * W + k] = v[0]; X[3 * W + k] = v[2];
    for (let c = 0; c < 5; c++) X[(4 + c) * W + k] = st.gait[6 * i + c];
    X[9 * W + k] = 0;
  }
  const o0 = 10 * W, prev = [tp[3 * (H - 1)], st.theight[H - 1], tp[3 * (H - 1) + 2]], yP = yaw[H - 1];
  for (let j = 0; j < J; j++) {
    const p = st.jpos, q = st.jvel;
    rotyInvApply(yP, f(p[3 * j] - prev[0]), f(p[3 * j + 1] - prev[1]), f(p[3 * j + 2] - prev[2]), X, o0 + 3 * j);
    rotyInvApply(yP, q[3 * j], q[3 * j + 1], q[3 * j + 2], X, o0 + 3 * J + 3 * j);
  }
  const o1 = o0 + 6 * J;
  for (let k = 0; k < W; k++) {
    const i = 10 * k, c = f(Math.cos(yaw[i])), s = f(Math.sin(yaw[i])), sx = f(c * WIDTH), sz = f(f(-s) * WIDTH);
    const px = tp[3 * i], pz = tp[3 * i + 2];
    X[o1 + k] = f(hfn(f(px + sx), f(pz + sz)) - root[1]);
    X[o1 + W + k] = f(tp[3 * i + 1] - root[1]);
    X[o1 + 2 * W + k] = f(hfn(f(px - sx), f(pz - sz)) - root[1]);
  }
  const Yp = net.predict(X, st.phase);
  const o = 8 + (HALF / 10) * 4, c = f(Math.cos(yH)), s = f(Math.sin(yH));
  const RH = [c, 0, s, 0, 1, 0, f(-s), 0, c], pos = new Float32Array(3 * J), rot = new Float32Array(9 * J), E = new Float32Array(9);
  const mv = (a, b, d, out, oo) => { for (let r = 0; r < 3; r++) out[oo + r] = f(RH[3 * r] * a + RH[3 * r + 1] * b + RH[3 * r + 2] * d); };
  const vel = new Float32Array(3);
  for (let j = 0; j < J; j++) {
    mv(Yp[o + 3 * j], Yp[o + 3 * j + 1], Yp[o + 3 * j + 2], pos, 3 * j);
    for (let k = 0; k < 3; k++) pos[3 * j + k] = f(pos[3 * j + k] + root[k]);
    mv(Yp[o + 3 * J + 3 * j], Yp[o + 3 * J + 3 * j + 1], Yp[o + 3 * J + 3 * j + 2], vel, 0);
    quatExpMat(Yp[o + 6 * J + 3 * j], Yp[o + 6 * J + 3 * j + 1], Yp[o + 6 * J + 3 * j + 2], E, 0);
    for (let r = 0; r < 3; r++) for (let cc = 0; cc < 3; cc++) rot[9 * j + 3 * r + cc] = f(RH[3 * r] * E[cc] + RH[3 * r + 1] * E[3 + cc] + RH[3 * r + 2] * E[6 + cc]);
    for (let k = 0; k < 3; k++) {
      st.jpos[3 * j + k] = mix(f(st.jpos[3 * j + k] + vel[k]), pos[3 * j + k], S_JOINT);
      st.jvel[3 * j + k] = vel[k];
    }
  }
  return { X, Yp, rot, pos };
}

// ---------------------------------------------------------------------------------------------------------- post_render
/** post_render (l. 1931-1999 without walls); tune.faceAssist > 0: responsive turning (the page's toggle, not pfnn_rt) */
export function postRender(st, Yp, tune = null) {
  const H = HALF, w = HALF / 10, tp = st.tpos, td = st.tdir, th = st.theight, g = st.gait;
  tp.copyWithin(0, 3, 3 * (H + 1)); td.copyWithin(0, 3, 3 * (H + 1)); th.copyWithin(0, 1, H + 1); g.copyWithin(0, 6, 6 * (H + 1));
  const stand = f(Math.pow(Math.max(f(1 - g[6 * H]), 0), 0.25));
  let yH = yawOf(td[3 * H], td[3 * H + 2]);
  const u = rotyApply(yH, Yp[0], 0, Yp[1], new Float32Array(3));
  const pH = [f(tp[3 * H] + f(stand * u[0])), f(tp[3 * H + 1] + f(stand * u[1])), f(tp[3 * H + 2] + f(stand * u[2]))];
  const dH = rotyApply(f(stand * f(-Yp[2])), td[3 * H], td[3 * H + 1], td[3 * H + 2], new Float32Array(3));
  const fa = tune?.faceAssist ?? 0, tv = st.target_vel;
  if (fa > 0 && norm3(tv[0], tv[1], tv[2]) > 0.1) mixDirections(dH[0], dH[2], st.target_dir[0], st.target_dir[2], f(fa), dH, 0);
  yH = yawOf(dH[0], dH[2]);
  const fp = new Float32Array(3), fd = new Float32Array(3);
  for (let i = H + 1; i < LENGTH; i++) {
    const m = f(((i - H) / 10.0) % 1.0), b = 8 + Math.floor(i / 10) - w, um = f(1 - m);
    const lerp = (k) => f(f(um * Yp[b + k]) + f(m * Yp[b + k + 1]));
    rotyApply(yH, lerp(0), tp[3 * i + 1], lerp(w), fp);
    for (let k = 0; k < 3; k++) tp[3 * i + k] = f(fp[k] + pH[k]);
    rotyApply(yH, lerp(2 * w), td[3 * i + 1], lerp(3 * w), fd);
    const n = norm3(fd[0], fd[1], fd[2]);
    for (let k = 0; k < 3; k++) td[3 * i + k] = f(fd[k] / n);
  }
  tp.set(pH, 3 * H); td.set(dH, 3 * H);
  // l. 1990: (float) * 2pi (double) * Yp(3) in double, fmod in double, stored as float
  const inc = f(f(stand * f(0.9)) + f(0.1)) * (2 * PI) * Yp[3];
  st.phase = f((st.phase + inc) % (2 * PI));
}

/** readout_local: global rotations (J*9) -> local (parent^T child; the root's own), root = Hips position / 100 (m) */
export function readoutLocal(rot, pos, parents, R = new Float32Array(rot.length), ro = 0) {
  R.set(rot.subarray(0, 9), ro);
  for (let j = 1; j < parents.length; j++) {
    const p = 9 * parents[j], c = 9 * j;
    for (let r = 0; r < 3; r++) for (let k = 0; k < 3; k++) R[ro + c + 3 * r + k] = f(rot[p + r] * rot[c + k] + rot[p + 3 + r] * rot[c + 3 + k] + rot[p + 6 + r] * rot[c + 6 + k]);
  }
  return { R, root: [f(pos[0] / 100), f(pos[1] / 100), f(pos[2] / 100)] };
}

