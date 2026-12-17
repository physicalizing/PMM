"""BVH text -> arrays, and an independent numpy FK (reference for the MuJoCo model checks).

  from pmm.character.bvh import read_bvh, fk
  b = read_bvh('walk1_subject5.bvh')            # .bvh, or an npz holding the BVH text
  t, R = local_transforms(b, ['Hips', 'Spine'])  # (T,J,3) cm, (T,J,3,3)

Rotation channels are composed in file order as intrinsic Euler (scipy upper-case sequence), so
'Zrotation Yrotation Xrotation' gives R = Rz Ry Rx. Position channels *replace* the OFFSET (the convention
Geno's files follow: every joint has 6 channels whose positions equal the bone offsets). Units are the file's (cm, deg).

parse_bvh_text reads the MOTION block with one str.split (float64, ~6x faster than np.loadtxt on 15k-frame clips).
"""

import numpy as np


# ---- parsing
def parse_bvh_text(text):
    """BVH text -> names [J], parents (J,), offsets (J,3), channels [J][...], data (T,C), frame time s"""
    hier, motion = text.split('MOTION', 1)
    toks = hier.split()
    names, parents, offsets, chans = [], [], [], []
    stack, i = [], 1
    while i < len(toks):
        t = toks[i]
        if t in ('ROOT', 'JOINT'):
            names.append(toks[i + 1])
            parents.append(next((s for s in reversed(stack) if s >= 0), -1))
            offsets.append(None)
            chans.append([])
            stack.append(len(names) - 1)
            i += 2
        elif t == 'End':
            stack.append(-1)
            i += 2
        elif t == '{':
            i += 1
        elif t == '}':
            stack.pop()
            i += 1
        elif t == 'OFFSET':
            if stack[-1] >= 0:
                offsets[stack[-1]] = np.array([float(x) for x in toks[i + 1 : i + 4]])
            i += 4
        elif t == 'CHANNELS':
            n = int(toks[i + 1])
            chans[stack[-1]] = toks[i + 2 : i + 2 + n]
            i += 2 + n
        else:
            raise ValueError(t)
    lines = motion.strip().split('\n', 2)
    T = int(lines[0].split(':')[1])
    ft = float(lines[1].split(':')[1])
    data = np.array(lines[2].split(), dtype=np.float64) if T else np.zeros(0)
    ncol = sum(len(c) for c in chans)
    if data.size != T * ncol:
        raise ValueError(f'MOTION has {data.size} values, expected {T} frames x {ncol} channels')
    return names, np.array(parents), np.array(offsets), chans, data.reshape(T, ncol), ft


def read_bvh(path):
    """.bvh, or an ingest .npz holding the BVH text -> dict(names, parents, offsets, chans, data (T,C), fps)"""
    if str(path).endswith('.npz'):
        z = np.load(path)
        text = str(z['text'])
    else:
        text = open(path).read()
    names, parents, offsets, chans, data, ft = parse_bvh_text(text)
    return dict(names=names, parents=parents, offsets=offsets, chans=chans, data=data, fps=1.0 / ft)


# ---- local transforms and FK
def local_transforms(b, joints):
    """read_bvh dict, joint names (parents before children) -> local translations (T,J,3), rotations (T,J,3,3)"""
    from scipy.spatial.transform import Rotation

    T = len(b['data'])
    col0 = np.cumsum([0] + [len(c) for c in b['chans']])
    t = np.zeros((T, len(joints), 3))
    R = np.zeros((T, len(joints), 3, 3))
    for k, name in enumerate(joints):
        j = b['names'].index(name)
        t[:, k] = b['offsets'][j]
        axes, cols = '', []
        for c, ch in enumerate(b['chans'][j]):
            if ch.endswith('position'):
                t[:, k, 'XYZ'.index(ch[0])] = b['data'][:, col0[j] + c]
            else:
                axes += ch[0].upper()
                cols.append(col0[j] + c)
        R[:, k] = Rotation.from_euler(axes, b['data'][:, cols], degrees=True).as_matrix() if axes else np.eye(3)
    return t, R


def subset_parents(b, joints):
    """joint names -> (J,) parent index inside `joints` (-1 root); every parent must be in the subset"""
    out = []
    for name in joints:
        p = b['parents'][b['names'].index(name)]
        out.append(-1 if p < 0 else joints.index(b['names'][p]))
    return np.array(out)


def fk(parents, t, R):
    """(J,) parents (before children), (T,J,3) local translations, (T,J,3,3) local rotations -> global pos, rot"""
    pos = np.zeros_like(t)
    rot = np.zeros_like(R)
    for j, p in enumerate(parents):
        if p < 0:
            pos[:, j] = t[:, j]
            rot[:, j] = R[:, j]
        else:
            pos[:, j] = pos[:, p] + np.einsum('tab,tb->ta', rot[:, p], t[:, j])
            rot[:, j] = rot[:, p] @ R[:, j]
    return pos, rot
