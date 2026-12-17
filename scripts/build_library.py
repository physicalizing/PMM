"""Build the training library: ControlOperators' 39 LAFAN1-resolved clips + their mirrors at 60 fps, for G and the ragdoll.

  python -m scripts.build_library                                   # data/lafan1-resolved/bvh -> data/library.npz
  python -m scripts.build_library --max-clips 2 --out data/smoke    # quick check (2 clips + mirrors)

Run from the repository root (python -m puts it on the import path for pmm).

Inputs (scripts/prepare_data.sh build downloads both): lafan1-resolved's BVH files (LAFAN1 re-solved onto the Geno
skeleton at 60 fps) and GenoViewPython's Geno_bind.bvh (the bind pose: bone offsets). Needs assets/geno.xml and
assets/geno_build.json (the ragdoll). The clip list is pmm/data/clips.py ('all': 39 whole files); G later restricts its
windows to the 12 'locomotion' ranges (train.py --g-tag), while pi and W see every clip.

Per clip and mirror copy (name suffix '_mirror', geno.mirror on the symmetric skeleton), at 60 fps; G reads 30 fps
windows from either frame phase:
  rot        (N,24,4) f32  local rotations wxyz in the BVH frame (Y-up, +Z forward at rest); row 0 = root world rotation
  root       (N,3)    f32  root (Hips) position, m, BVH frame, y lifted by the clip's ground offset
  contact    (N,2)    u8   foot contact [left, right] on the toes (features.foot_contact; not read by the paper model)
  traj_pose  (N,2,4)  f32  heading quaternions wxyz, sigma 3 / 6 frames at 30 fps (features.traj_pose)
  qpos       (N,76)   f32  ragdoll qpos (geno.qpos_from_local, MuJoCo frame), same ground lift
plus names / starts / lengths / ground_m per clip, offsets (24,3) m (bind pose, symmetric skeleton, BVH frame; row 0 =
bind root position), parents (24,), bodies and fps.
Ground per clip: the lift that puts the median lowest collision geom of the clip's ground-contact frames (lowest geom
< GROUND_CONTACT, every 4th frame) on z = 0.
Self-check at the end: FK of (rot, root, offsets) equals MuJoCo's body positions from qpos on the first clips.
Writes <out>/library.npz + <out>/build.json (sources, sha256, counts) atomically.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import mujoco
import numpy as np

from pmm.character import bvh, geno
from pmm.data import clips as clip_lists
from pmm.data import features

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')

GROUND_CONTACT = 0.05  # m
GROUND_STRIDE = 4  # frames between ground samples
J = {n: geno.BODIES.index(n) for n in ('LeftToeBase', 'RightToeBase', 'LeftUpLeg', 'RightUpLeg')}


def clip_path(lafan_dir, name):
    """the clip's .bvh (or an .npz holding the BVH text, which bvh.read_bvh also reads)"""
    for ext in ('.bvh', '.npz'):
        p = os.path.join(lafan_dir, name + ext)
        if os.path.exists(p):
            return p
    raise SystemExit(f'{name}.bvh not found in {lafan_dir}')


def clip_arrays(m, spec, b, flip):
    """read_bvh dict -> dict of the per-frame arrays above for the clip or its mirror, plus its ground lift (m)"""
    t, R = geno.bvh_locals(b, flip)  # cm, BVH frame
    pos, _ = bvh.fk(geno.PARENTS, t, R)  # (T,24,3) cm
    qpos = geno.qpos_from_local(geno.to_mj_vec(t), geno.conj(R), spec['joints'])
    low = geno.lowest_point(m, *geno.poses(m, qpos[::GROUND_STRIDE])[2:])
    lift = -float(np.median(low[low < GROUND_CONTACT])) if (low < GROUND_CONTACT).any() else spec['ground_offset']
    qpos[:, 2] += lift
    root = geno.CM * t[:, 0]
    root[:, 1] += lift
    toes = pos[:, [J['LeftToeBase'], J['RightToeBase']]]
    return dict(
        rot=geno.mat_to_wxyz(R).astype(np.float32),
        root=root.astype(np.float32),
        contact=features.foot_contact(toes, b['fps']).astype(np.uint8),
        traj_pose=features.traj_pose(pos[:, J['LeftUpLeg']], pos[:, J['RightUpLeg']], b['fps']).astype(np.float32),
        qpos=qpos.astype(np.float32),
    ), lift


def self_check(m, lib, offsets, n_clips=2, stride=7):
    """max |FK(rot, root, offsets) - MuJoCo body pos(qpos)| in mm over the first clips"""
    ids = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n) for n in geno.BODIES]
    err = 0.0
    for c in range(min(n_clips, len(lib['lengths']))):
        sl = slice(lib['starts'][c], lib['starts'][c] + lib['lengths'][c], stride)
        R = geno.wxyz_to_mat(lib['rot'][sl])
        t = np.broadcast_to(offsets, R.shape[:2] + (3,)).copy()
        t[:, 0] = lib['root'][sl]
        pos, _ = bvh.fk(geno.PARENTS, t, R)
        xpos = geno.poses(m, lib['qpos'][sl].astype(np.float64))[0][:, ids]
        err = max(err, 1e3 * float(np.abs(geno.to_mj_vec(pos, 1.0) - xpos).max()))
    return err


def sha256(path):
    return hashlib.sha256(open(path, 'rb').read()).hexdigest()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--lafan-dir', default=os.path.join(ROOT, 'data', 'lafan1-resolved', 'bvh'))
    ap.add_argument('--bind-bvh', default=os.path.join(ROOT, 'data', 'Geno_bind.bvh'))
    ap.add_argument('--assets', default=os.path.join(ROOT, 'assets'))
    ap.add_argument('--out', default=os.path.join(ROOT, 'data'), help='output folder (library.npz, build.json)')
    ap.add_argument('--max-clips', type=int, default=0, help='0 = all')
    args = ap.parse_args(argv)

    m = mujoco.MjModel.from_xml_path(os.path.join(args.assets, 'geno.xml'))
    spec = geno.load_spec(os.path.join(args.assets, 'geno_build.json'))
    t_bind, _ = geno.bvh_locals(bvh.read_bvh(args.bind_bvh))
    offsets = geno.CM * t_bind[0]  # (24,3) m, BVH frame, symmetric
    clips = clip_lists.files('all')[: args.max_clips or None]  # ControlOperators' database: whole files

    keys = ('rot', 'root', 'contact', 'traj_pose', 'qpos')
    parts = {k: [] for k in keys}
    names, lengths, grounds, t0 = [], [], [], time.time()
    for i, clip in enumerate(clips):
        b = bvh.read_bvh(clip_path(args.lafan_dir, clip))
        if round(b['fps']) != clip_lists.FPS:
            raise SystemExit(f'{clip}: {b["fps"]} fps, expected {clip_lists.FPS}')
        for flip in (False, True):
            arr, lift = clip_arrays(m, spec, b, flip)
            for k in keys:
                parts[k].append(arr[k])
            names.append(clip + ('_mirror' if flip else ''))
            lengths.append(len(arr['rot']))
            grounds.append(lift)
        print(f'  [{i + 1}/{len(clips)}] {clip}: {lengths[-1]} frames, ground +{100 * grounds[-2]:.2f} / '
              f'+{100 * grounds[-1]:.2f} cm (mirror), {time.time() - t0:.0f} s', flush=True)  # fmt: skip

    lengths = np.array(lengths, dtype=np.int64)
    lib = {k: np.concatenate(v) for k, v in parts.items()}
    lib.update(
        names=np.array(names),
        starts=np.concatenate([[0], np.cumsum(lengths)[:-1]]),
        lengths=lengths,
        ground_m=np.array(grounds, dtype=np.float32),
        offsets=offsets.astype(np.float32),
        parents=np.array(geno.PARENTS),
        bodies=np.array(geno.BODIES),
        fps=np.float32(clip_lists.FPS),
    )
    err = self_check(m, lib, offsets)
    print(f'self-check: FK(rot, root, offsets) vs MuJoCo(qpos) max {err:.4f} mm')
    if err > 0.1:
        raise SystemExit('library representations disagree')

    os.makedirs(args.out, exist_ok=True)
    path = os.path.join(args.out, 'library.npz')
    np.savez(path + '.tmp.npz', **lib)
    os.replace(path + '.tmp.npz', path)
    srcs = (args.bind_bvh, os.path.join(args.assets, 'geno_build.json'), os.path.join(args.assets, 'geno.xml'))
    build = dict(
        script='scripts/build_library.py',
        clip_list=clip_lists.SOURCE,
        sources={os.path.basename(p): sha256(p) for p in srcs},
        clips=len(names),
        frames=int(lengths.sum()),
        minutes=round(float(lengths.sum()) / clip_lists.FPS / 60, 1),
        ground_cm=dict(
            min=round(100 * min(grounds), 2),
            median=round(100 * float(np.median(grounds)), 2),
            max=round(100 * max(grounds), 2),
        ),  # fmt: skip
        contact_density=[round(float(x), 3) for x in lib['contact'].mean(0)],
        self_check_mm=round(err, 5),
        library_sha256=sha256(path),
    )
    with open(os.path.join(args.out, 'build.json.tmp'), 'w') as fh:
        json.dump(build, fh, indent=1)
    os.replace(os.path.join(args.out, 'build.json.tmp'), os.path.join(args.out, 'build.json'))
    print(json.dumps(build, indent=1))
    return 0


if __name__ == '__main__':
    sys.exit(main())
