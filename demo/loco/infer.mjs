// The export's files -> the port's objects, shared by the page's workers and the Node tests: core.Loco from meta.json and
// the .mjb, the standing start from start.bin, and the `infer` service of core.LocoLoop over onnxruntime sessions.

import { Loco, readBundle } from './core.mjs';

/** core.Models.start('stand') as exported: the start state and its K history frames (library world frame) */
export function buildStart(meta, bytes) {
  const a = readBundle(bytes, meta.stand.layout), f = (x) => Float64Array.from(x);
  const state = { pos: f(a.pos), rot: f(a.rot), q: f(a.q), v: f(a.v), w: f(a.w), qd: f(a.qd) };
  const hist = { pos: f(a.hist_pos), rot: f(a.hist_rot), q: f(a.hist_q) };
  return { state, hist, yaw: meta.stand.yaw, lift: meta.stand.lift, clip: meta.stand.clip, f0: meta.stand.f0 };
}

export function buildLoco(meta, mj, model) {
  return new Loco(meta, mj, model);
}

/** one session run at a time (onnxruntime-web refuses concurrent runs of a session) */
function serial(session) {
  let last = Promise.resolve();
  return (feeds) => {
    const p = last.then(() => session.run(feeds));
    last = p.catch(() => {});
    return p;
  };
}

/**
 * infer over onnxruntime sessions: {ours, base, pi, wm} (any may be missing). G's feeds are the batch-1 tensors of
 * export_web.GSampler; `sample` may be replaced by a worker pool (the page) with the same signature.
 */
export function sessionInfer(ort, meta, { ours, base, pi, wm }) {
  const K = meta.K, F = meta.F, T = K + F, g = meta.g;
  const run = { ours: ours && serial(ours), base: base && serial(base), pi: pi && serial(pi), wm: wm && serial(wm) };
  return {
    async sample(role, f) {
      const J = role === 'base' ? g.J_base : g.J;
      const out = await run[role]({
        past: new ort.Tensor('float32', f.past, [1, J, 6, K]), traj_pose: new ort.Tensor('float32', f.traj_pose, [1, 6, F]),
        traj_trans: new ort.Tensor('float32', f.traj_trans, [1, 2, F]), noise: new ort.Tensor('float32', f.noise, [4, 1, J, 6, T]),
      });
      return out.x.data;
    },
    async policy(obs, goal) {
      const out = await run.pi({ obs: new ort.Tensor('float32', obs, [1, obs.length]), goal: new ort.Tensor('float32', goal, [1, goal.length]) });
      return out.a.data;
    },
    async wm(x) {
      const out = await run.wm({ x: new ort.Tensor('float32', x, [1, x.length]) });
      return out.d.data;
    },
  };
}
