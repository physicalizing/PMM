// The data files -> the loop's objects, for the page's worker: core.TerrainLoco from
// meta.json, a map's .mjb and heights, the standing start from start.bin, and the `infer` service of
// core.TerrainLoop over onnxruntime sessions.

import { TerrainLoco } from './core.mjs';
import { gridOf } from './terrain.mjs';
export { buildStart } from '../loco/infer.mjs';

export function buildTerrain(meta, mj, model, map, heightBytes) {
  return new TerrainLoco(meta, mj, model, gridOf(map, heightBytes), map);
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

/** infer over onnxruntime sessions {g, pi}; G's feeds are batch-1 tensors; `sample`
 * may be replaced by a worker pool (the page) with the same signature */
export function sessionInfer(ort, meta, { g, pi }) {
  const K = meta.K, F = meta.F, T = K + F, J = meta.g.J;
  const run = { g: g && serial(g), pi: pi && serial(pi) };
  return {
    async sample(role, x) {
      const out = await run.g({
        past: new ort.Tensor('float32', x.past, [1, J, 6, K]), traj_pose: new ort.Tensor('float32', x.traj_pose, [1, 6, F]),
        traj_trans: new ort.Tensor('float32', x.traj_trans, [1, 2, F]), traj_height: new ort.Tensor('float32', x.traj_height, [1, 3, F]),
        noise: new ort.Tensor('float32', x.noise, [4, 1, J, 6, T]),
      });
      return out.x.data;
    },
    async policy(obs, goal, scan) {
      const out = await run.pi({ obs: new ort.Tensor('float32', obs, [1, obs.length]), goal: new ort.Tensor('float32', goal, [1, goal.length]),
        scan: new ort.Tensor('float32', scan, [1, scan.length]) });
      return out.a.data;
    },
  };
}
