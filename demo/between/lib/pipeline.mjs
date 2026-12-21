// One in-betweening request from the page, end to end (the worker runs it):
//
//   timeline   60 Hz: steps 0..18 the start clip up to the pivot (the start keyframe; its 10 history frames at 30 fps
//              are steps 0, 2, .., 18), 18..200 the plan (the target at 200 = 3.03 s later), then LOOK = 10 frames of the
//              target's clip continued (moved like the target): only pi's look-ahead before the target. The result ends
//              at the target, T = 201 steps (past it pi meets a jump in the reference velocity)
//   physics    pi resets on step 0 and tracks the start clip to the pivot (the clip's own continuation is its look-ahead)
//   G          at the pivot, one batch of two rows with the same noise: row 0 reads the executed history (10 simulated
//              states, hinge-projected), row 1 the clip's history; both toward the placed target
//   physics    pi tracks row 0's plan to the target; row 1's plan is the G-only result
//   baseline   (optional, `base` = {gen, gStep}: G trained alone, titled CAMDM on the page) its own G, both rows
//              the clip's history toward the same target with the same noise; row 0's plan is the baseline's result,
//              played kinematically like the G-only one (after the physics, so the timings above stay apart)
//
// Callbacks: onPhase(name), onStep(i) after each Euler step, onFrames(from, to) as physics steps get logged.

const NQ = 73;

export const SPEC = { T: 201, I_PIV: 18, I_TGT: 200, LOOK: 10, STRIDE: 2, K: 10 };
SPEC.TL = SPEC.T + SPEC.LOOK; // timeline frames (the look-ahead included)

/** default placement of a target (clip b, sample sb) relative to the start keyframe (clip a, sample sa) */
export function defaultPlacement(lib, gen, a, sa, b, sb) {
  if (a === b) return gen.relative(lib.qpos(a, 2 * sa), lib.qpos(b, 2 * sb));
  if (sb >= 91) return gen.relative(lib.qpos(b, 2 * (sb - 91)), lib.qpos(b, 2 * sb));
  return [0, 0, 0];
}

/** the placed target and the LOOK frames of its clip after it (pi's look-ahead), LOOK + 1 frames of 73 */
export function targetFrames(lib, gen, req, pivot) {
  return gen.place(pivot, lib.timeline(req.b, 2 * req.sb, SPEC.LOOK + 1), req.placement);
}

/**
 * req: {a, sa, b, sb, placement [forward, left, dyaw] (null = default)}; noise
 * Float32Array(S*D); gStep(x, cond, i) -> Promise<Float32Array> (the denoiser). Returns the executed qpos (T*73, up to
 * the target), per-step fall flags, both timelines (TL*73), the history G read, the placement used.
 */
export async function rollout({ lib, gen, tracker, req, noise, gStep, base = null, onPhase = () => {}, onStep = () => {}, onFrames = () => {} }) {
  const { T, TL, I_PIV, I_TGT, STRIDE } = SPEC;
  const { a, sa } = req;
  if (sa < I_PIV / STRIDE) throw new Error(`the start keyframe needs ${I_PIV / STRIDE} frames of history before it`);
  req = { ...req, placement: req.placement ?? defaultPlacement(lib, gen, a, sa, req.b, req.sb) };
  const start = lib.timeline(a, 2 * sa - I_PIV, TL);
  const pivot = start.subarray(I_PIV * NQ, (I_PIV + 1) * NQ);
  const tgt = targetFrames(lib, gen, req, pivot);
  const target = gen.stateToG(tgt, 0);

  // physics: the warm-up on the start clip
  onPhase('warm-up');
  const qpos = new Float64Array(T * NQ), fall = new Uint8Array(T), bad = new Uint8Array(T);
  let ref = tracker.reference(start);
  tracker.reset(ref, 0);
  tracker.qpos(qpos, 0);
  const hist = [tracker.qpos()];
  for (let t = 0; t < I_PIV; t++) {
    const r = await tracker.step(ref, t);
    fall[t + 1] = r.fall; bad[t + 1] = r.bad;
    tracker.qpos(qpos, (t + 1) * NQ);
    if ((t + 1) % STRIDE === 0) hist.push(tracker.qpos());
  }
  onFrames(0, I_PIV + 1);

  // G: row 0 from the executed history (hinge-projected), row 1 from the clip's own history
  onPhase('generate');
  const hExec = hist.map((q) => { const g = gen.stateToG(q); gen.projectHinges(g.R); return g; });
  const hClip = Array.from({ length: SPEC.K }, (_, k) => gen.stateToG(start, STRIDE * k * NQ));
  const win = gen.window([{ hist: hExec, target }, { hist: hClip, target }]);
  const x = await gen.sample(win, noise, gStep, onStep);
  const plans = gen.decode(win, x).map((p) => gen.planQpos(p));
  const tls = plans.map((p) => {
    const tl = Float64Array.from(start);
    tl.set(tgt, I_TGT * NQ); // the look-ahead after the target
    tl.set(p, I_PIV * NQ); // through the target step (the plan's last frame is the target, decoded)
    return tl;
  });

  // physics: pi tracks row 0's plan up to the target
  onPhase('physics');
  ref = tracker.reference(tls[0]);
  for (let t = I_PIV; t < T - 1; t++) {
    const r = await tracker.step(ref, t);
    fall[t + 1] = r.fall; bad[t + 1] = r.bad;
    tracker.qpos(qpos, (t + 1) * NQ);
    if ((t + 2) % 30 === 0 || t === T - 2) onFrames(0, t + 2);
  }
  // the baseline: its own G (its own normalisation) on the clip's history, both rows
  let tlBase = null;
  if (base) {
    onPhase('baseline');
    const bg = base.gen, bHist = Array.from({ length: SPEC.K }, (_, k) => bg.stateToG(start, STRIDE * k * NQ)), bTarget = bg.stateToG(tgt, 0);
    const bWin = bg.window([{ hist: bHist, target: bTarget }, { hist: bHist, target: bTarget }]);
    const bx = await bg.sample(bWin, noise, base.gStep, onStep);
    tlBase = Float64Array.from(start);
    tlBase.set(tgt, I_TGT * NQ);
    tlBase.set(bg.planQpos(bg.decode(bWin, bx)[0]), I_PIV * NQ);
  }
  return { qpos, fall, bad, tlPhys: tls[0], tlKin: tls[1], tlBase, hist, placement: req.placement, x, win, target: tgt.subarray(0, NQ) };
}
