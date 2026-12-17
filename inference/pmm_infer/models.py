"""The exported models -> the loop's objects: meta.json tables (core.Loco), the standing start, onnxruntime sessions for
G (ours / baseline), pi and the world model, and (physics only) the MuJoCo model. The files are the browser demo's own
(demo/loco/data/pmm/), so the offline loop and the web demo run the same networks."""

import gzip
import json
import os

import numpy as np

from .core import Loco, read_bundle

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
EXPORT = os.path.join(REPO, 'demo', 'loco', 'data', 'pmm')


def sim_options(mj):
    """the simulation options written into geno.mjb (training's MuJoCo settings, 240 Hz)"""
    return dict(timestep=1.0 / 240, integrator=mj.mjtIntegrator.mjINT_IMPLICITFAST, impratio=1.0,
                cone=mj.mjtCone.mjCONE_PYRAMIDAL, jacobian=mj.mjtJacobian.mjJAC_AUTO, solver=mj.mjtSolver.mjSOL_NEWTON,
                iterations=10, tolerance=1e-8, ls_iterations=20, ls_tolerance=0.01, ccd_iterations=50)  # fmt: skip


RIG = os.path.join(REPO, 'demo', 'shared', 'assets', 'geno', 'geno.json')


def read_bytes(path):
    with open(path, 'rb') as f:
        b = f.read()
    return gzip.decompress(b) if b[:2] == b'\x1f\x8b' else b


def load_start(meta, data):
    """the standing start: state, its K history frames (library world frame), yaw, lift"""
    a = read_bundle(data, meta['stand']['layout'])
    f = lambda x: np.array(x, np.float64)  # noqa: E731
    state = {
        'pos': f(a['pos']),
        'rot': f(a['rot']).reshape(3, 3),
        'q': f(a['q']),
        'v': f(a['v']),
        'w': f(a['w']),
        'qd': f(a['qd']),
    }
    hist = {'pos': f(a['hist_pos']), 'rot': f(a['hist_rot']).reshape(-1, 3, 3), 'q': f(a['hist_q'])}
    st = meta['stand']
    return {'state': state, 'hist': hist, 'yaw': st['yaw'], 'lift': st['lift']}


class OnnxInfer:
    """the three networks over onnxruntime (CPU); roles 'ours' / 'base' for G"""

    def __init__(self, meta, export=EXPORT, roles=('ours', 'base'), policy=True, wm=True, threads=0):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if threads:
            so.intra_op_num_threads = threads
        so.log_severity_level = 3

        def load(key):
            path = os.path.join(export, meta['files'][key])
            return ort.InferenceSession(read_bytes(path), so, providers=['CPUExecutionProvider'])

        self.meta = meta
        self.g = {r: load('g_ours' if r == 'ours' else 'g_base') for r in roles}
        self.pi = load('pi') if policy else None
        self.wm_sess = load('wm') if wm else None
        self.calls = {'g': 0, 'pi': 0, 'wm': 0}

    def sample(self, role, past, traj_pose, traj_trans, noise):
        self.calls['g'] += 1
        J, K = past.shape[0], past.shape[2]
        F, T = traj_pose.shape[1], noise.shape[-1]
        x = self.g[role].run(['x'], {'past': past.reshape(1, J, 6, K), 'traj_pose': traj_pose.reshape(1, 6, F),
                                     'traj_trans': traj_trans.reshape(1, 2, F), 'noise': noise.reshape(4, 1, J, 6, T)})[0]  # fmt: skip
        return x.reshape(-1)

    def policy(self, obs, goal):
        self.calls['pi'] += 1
        return self.pi.run(['a'], {'obs': obs.reshape(1, -1), 'goal': goal.reshape(1, -1)})[0].reshape(-1)

    def wm(self, x):
        self.calls['wm'] += 1
        return self.wm_sess.run(['d'], {'x': x.reshape(1, -1)})[0].reshape(-1)


def load_export(export=EXPORT, physics=False, roles=('ours', 'base'), policy=True, wm=True, threads=0):
    """-> meta, Loco, start, infer, mujoco module (or None)"""
    with open(os.path.join(export, 'meta.json')) as f:
        meta = json.load(f)
    mj = m = None
    if physics:
        import mujoco as mj

        name = 'geno.mjb'
        try:  # the browser's exact model (a MuJoCo 3.17.0 binary)
            m = mj.MjModel.from_binary_path(name, {name: read_bytes(os.path.join(export, meta['files']['model']))})
        except ValueError:  # another MuJoCo version: compile the same ragdoll from its XML with the same options
            m = mj.MjModel.from_xml_path(os.path.join(REPO, 'assets', 'geno_scene.xml'))
            for k, v in sim_options(mj).items():
                setattr(m.opt, k, v)
    L = Loco(meta, m)
    start = load_start(meta, read_bytes(os.path.join(export, meta['files']['start'])))
    infer = OnnxInfer(meta, export, roles, policy, wm, threads)
    return meta, L, start, infer, mj
