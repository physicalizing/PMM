"""Fits Robin's helper bones (knee / elbow volume bones, twist bones) to their driving joints on her own clips and writes
helpers.h. Local rotation vector, translation and scale = linear in the drivers' rotation vectors, clamped to the
range the clips use; the twist bones take a fixed share of the driver's twist.

    python fit_helpers.py upstream/web/assets/robin.pack helpers.h"""
import struct
import sys

import numpy as np

d = open(sys.argv[1], 'rb').read()
_, _, tc, to = struct.unpack_from('<4I', d, 8)
T = {}
for i in range(tc):
    n, off, sz, cnt, st = struct.unpack_from('<16sQQII', d, to + i * 48)
    T[n.rstrip(b'\0').decode()] = (off, sz, cnt, st)
s = d[T['strings'][0] : sum(T['strings'][:2])]


def S(o):
    return s[o : s.index(b'\0', o)].decode()


o, _, nb, st = T['bones']
names = [S(struct.unpack_from('<I', d, o + i * st)[0]) for i in range(nb)]
ix = {n: i for i, n in enumerate(names)}
nchan = struct.unpack_from('<I', d, T['info'][0] + 8)[0]


def arr(k, t):
    return np.frombuffer(d, t, T[k][1] // 4, T[k][0])


ch, co, de = arr('clip_chan', '<i4'), arr('clip_const', '<f4'), arr('clip_dense', '<f4')
Q = []
o, _, nc, st = T['clips']
for i in range(nc):
    f = struct.unpack_from('<IIIIfiIIIIIIQ', d, o + i * st)
    if 'Facial' in S(f[0]):
        continue
    c = ch[f[6] : f[6] + nb * 10]
    D = de[f[12] : f[12] + f[1] * f[8]].reshape(f[1], f[8])[::3]
    v = np.empty((len(D), nb * 10), 'f4')
    m = c >= 0
    v[:, m], v[:, ~m] = D[:, c[m]], co[-1 - c[~m]]
    Q.append(v)
Q = np.concatenate(Q).reshape(-1, nb, 10).astype('f8')


def rv(b):
    q = Q[:, ix[b], 3:7]
    q = q / np.linalg.norm(q, axis=1, keepdims=True) * np.where(q[:, :1] < 0, -1, 1)
    n = np.linalg.norm(q[:, 1:], axis=1)
    return q[:, 1:] * np.where(n > 1e-9, 2 * np.arctan2(n, q[:, 0]) / np.maximum(n, 1e-9), 2)[:, None]


FIT = {'Knee_Fix_01': ['Calf'], 'Knee_Fix_02': ['Calf'], 'Knee_Fix_New': ['Calf'], 'Calf_Adv': ['Calf'], 'Calf_Shake': ['Calf'], 'Foot_Fix': ['Foot'],
       'Elbow01': ['Forearm'], 'Elbow02': ['Forearm'], 'Finesse': ['Hand'], 'Clavicle_A': ['Clavicle', 'UpperArm'], 'Clavicle_B': ['Clavicle', 'UpperArm'],
       'Clavicle_C': ['Clavicle', 'UpperArm'], 'Pelvis_01': ['Thigh'], 'Pelvis_02': ['Thigh'], 'Pelvis_03': ['Thigh'], 'Pelvis_04': ['Thigh'],
       'RouTui': ['Thigh'], 'Thigh_Shake': ['Thigh']}  # fmt: skip
TWIST = {'Thigh_Twist': ('Thigh', -1.0), 'Thigh_Twist02': ('Thigh', 0.0), 'UpArm_Twist01': ('UpperArm', -1.0), 'UpArm_Twist02': ('UpperArm', -0.5),
         'ForeArm_Twist02': ('Hand', 0.25), 'ForeArm_Twist03': ('Hand', 0.5)}  # fmt: skip
out = []
for side in 'LR':
    for h, (drv, k) in TWIST.items():
        if k and f'Skn_{side}_{h}' in ix:
            out.append((ix[f'Skn_{side}_{h}'], [ix[f'Bip001 {side} {drv}'], -1], k, np.zeros((7, 9)), np.zeros(9), np.zeros(9), h))
    for h, drv in FIT.items():
        b = f'Skn_{side}_{h}'
        if b not in ix:
            continue
        A = np.zeros((len(Q), 7))
        for j, x in enumerate(drv):
            A[:, 3 * j : 3 * j + 3] = rv(f'Bip001 {side} {x}')
        A[:, 6] = 1
        Y = np.concatenate([rv(b), Q[:, ix[b], :3], Q[:, ix[b], 7:]], 1)
        reg = np.diag([1e-3 * len(Q)] * 6 + [1e-9])
        W = np.linalg.solve(A.T @ A + reg, A.T @ Y)
        r = 1 - ((Y[:, :3] - (A @ W)[:, :3]) ** 2).sum() / max(((Y[:, :3] - Y[:, :3].mean(0)) ** 2).sum(), 1e-9)
        lo, hi = Y.min(0), Y.max(0)
        lo[:3], hi[:3] = lo[:3] * 1.6 - 0.05, hi[:3] * 1.6 + 0.05  # running bends the knee further than any clip
        print(f'{b:22s} R2 {r:.3f}')
        out.append((ix[b], ([ix[f'Bip001 {side} {x}'] for x in drv] + [-1])[:2], 0.0, W, lo, hi, h))


def cf(a):
    return '{' + ','.join(f'{x:.6g}f' if '.' in f'{x:.6g}' or 'e' in f'{x:.6g}' else f'{x:.6g}.0f' for x in a) + '}'


with open(sys.argv[2], 'w') as fh:
    fh.write('/* written by helpers.py from the clips of robin.pack */\ntypedef struct Helper { int bone, drv[2]; float twist, w[7][9], lo[9], hi[9]; } Helper;\n')
    fh.write(f'#define N_HELPERS {len(out)}\nstatic const Helper HELPERS[N_HELPERS] = {{\n')
    for b, dr, k, W, lo, hi, h in out:
        fh.write(f'  {{{b}, {{{dr[0]},{dr[1]}}}, {k}f, {{{",".join(cf(w) for w in W)}}}, {cf(lo)}, {cf(hi)}}}, /* {h} */\n')
    fh.write('};\n')
print(len(out), 'helpers')
