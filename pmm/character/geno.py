"""Geno ragdoll for MuJoCo: skeleton tables, Geno.bin reader, the BVH -> MuJoCo frame map and BVH clip -> qpos.

  from pmm.character import bvh, geno
  spec = geno.load_spec('assets/geno_build.json')
  qpos = geno.clip_to_qpos(bvh.read_bvh('.../lafan1-resolved/bvh/walk1_subject5.bvh'), spec)   # (T,7+69)

Sources (the public GenoView assets; LAFAN1 retargeted onto Geno):
  Geno.bin         skinned mesh (4 bones / vertex) + 75 bones with global bind transforms; m, Y-up, quat xyzw
  Geno_bind.bvh    the same 75 joints as a BVH in the bind (A-)pose; cm, Y-up, ZYX Euler degrees
  lafan1-resolved  77 LAFAN1 clips on that skeleton, 60 fps (.bvh, or an npz holding the BVH text)

Frames: quaternions wxyz, SI, Z-up. Geno faces +Z with its left at +X in the BVH world. C_YUP maps
that to MuJoCo's x forward / y left / z up, v_mj = C v_bvh = (z, x, y), and every rotation is conjugated the same way
(R_mj = C R C^T). Each ragdoll body frame is therefore its BVH joint frame seen through C, and FK commutes with the map.

Skeleton: Geno's legs are left/right symmetric but its left forearm is 1.0 cm and left hand bone 1.9 cm longer than
the right ones; bvh_locals averages each Right/Left offset pair (mirrored), so mirror() is exact and the ragdoll, the
generator's FK and both mirror copies share one skeleton (hands move <= 1 cm).
Mirror: swap Left/Right and reflect across the BVH x = 0 plane (R -> M R M, M = diag(-1,1,1); quaternion wxyz ->
(w, x, -y, -z)), root x negated.

Simulated: the 24 BODIES. Hips carries the free joint; each other body has 3 hinges about its own x/y/z axes in a
per-body Euler order, measured from a reference rotation `ref` (the mean pose of the training clips), so that
R_local = ref * R_a1(q1) R_a2(q2) R_a3(q3) (MuJoCo applies a body's joints in document order). 23 x 3 = 69 hinge DoF.
Fingers and the *End markers stay kinematic (rendered from the reference, never simulated).

Ground: LAFAN1-resolved puts Geno's feet ~2.4 cm lower than its mesh allows (the skinned Geno mesh's lowest
point has median -2.0 cm on walk1_subject5, toe joints reach -1.4 cm; the collision geoms sit within 4 mm of the mesh).
clip_to_qpos therefore raises the root by ground_offset_m, which the build estimates from the training clips.
Known residual: the retarget stretches knee and elbow bones by up to 5.7 mm in rare frames (P99.9 0.9 mm), which the
fixed-length model cannot follow.
"""

import json
import struct

import numpy as np

CM = 0.01  # m per cm
C_YUP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])  # BVH (x left, y up, z fwd) -> MuJoCo


def _lr(*names):
    return tuple(n.replace('Side', s) for s in ('Right', 'Left') for n in names)


# Depth-first in the BVH order, parents before children; MuJoCo's qpos follows this order too.
BODIES = (
    ('Hips', 'Spine', 'Spine1', 'Spine2', 'Spine3', 'Neck', 'Neck1', 'Head')
    + _lr('SideShoulder', 'SideArm', 'SideForeArm', 'SideHand')
    + _lr('SideUpLeg', 'SideLeg', 'SideFoot', 'SideToeBase')
)
PARENTS = (-1, 0, 1, 2, 3, 4, 5, 6, 4, 8, 9, 10, 4, 12, 13, 14, 0, 16, 17, 18, 0, 20, 21, 22)  # into BODIES
HINGED = BODIES[1:]
NJ = 3 * len(HINGED)  # 69 hinge DoF

# Collision geom per body, fitted to the skin vertices it dominates in the bind pose:
#   lateral  capsule along the body's left-right axis (torso slices)     bone  capsule from the joint to TIP
#   sphere   head                                                         box   oriented box (PCA), hands
#   sole     box aligned with the bind-pose ground frame, bottom on the shared sole height (feet, toes)
GEOM = dict(
    Hips='lateral',
    Spine='lateral',
    Spine1='lateral',
    Spine2='lateral',
    Spine3='lateral',
    Neck='bone',
    Neck1='bone',
    Head='sphere',
    **{n: 'bone' for n in _lr('SideShoulder', 'SideArm', 'SideForeArm', 'SideUpLeg', 'SideLeg')},
    **{n: 'box' for n in _lr('SideHand')},
    **{n: 'sole' for n in _lr('SideFoot', 'SideToeBase')},
)
TIP = dict(
    Neck='Neck1',
    Neck1='Head',
    **{
        f'{s}{a}': f'{s}{b}'
        for s in ('Right', 'Left')
        for a, b in (('Shoulder', 'Arm'), ('Arm', 'ForeArm'), ('ForeArm', 'Hand'), ('UpLeg', 'Leg'), ('Leg', 'Foot'))
    },
)

# Segment mass fractions of total body mass: de Leva 1996 (male), trunk/head/foot split over Geno's finer segments.
# lower trunk 11.17 | middle 16.33 | upper 15.96 (incl. clavicles) | head+neck 6.94 | upper arm 2.71 | forearm 1.62
# | hand 0.61 | thigh 14.16 | shank 4.33 | foot 1.37 (foot 1.07 + toes 0.30)          -> sums to 100 %
MASS_PCT = dict(
    Hips=11.17,
    Spine=8.17,
    Spine1=8.16,
    Spine2=6.0,
    Spine3=7.96,
    Neck=0.8,
    Neck1=0.8,
    Head=5.34,
    **{
        f'{s}{k}': v
        for s in ('Right', 'Left')
        for k, v in (
            ('Shoulder', 1.0),
            ('Arm', 2.71),
            ('ForeArm', 1.62),
            ('Hand', 0.61),
            ('UpLeg', 14.16),
            ('Leg', 4.33),
            ('Foot', 1.07),
            ('ToeBase', 0.30),
        )
    },
)
BMI = 22.5  # kg/m^2: total mass = BMI * height^2 (Geno is 1.70 m -> 65 kg)

# PD gains and torque limits per body (same for its 3 hinges), set from human strength and checked by root-guided
# tracking error and torque saturation.
KP = dict(  # N m / rad
    Spine=400,
    Spine1=400,
    Spine2=300,
    Spine3=300,
    Neck=100,
    Neck1=100,
    Head=60,
    **{
        f'{s}{k}': v
        for s in ('Right', 'Left')
        for k, v in (
            ('Shoulder', 200),
            ('Arm', 200),
            ('ForeArm', 120),
            ('Hand', 40),
            ('UpLeg', 500),
            ('Leg', 400),
            ('Foot', 250),
            ('ToeBase', 60),
        )
    },
)
TAU_MAX = dict(  # N m
    Spine=300,
    Spine1=300,
    Spine2=250,
    Spine3=250,
    Neck=60,
    Neck1=60,
    Head=40,
    **{
        f'{s}{k}': v
        for s in ('Right', 'Left')
        for k, v in (
            ('Shoulder', 150),
            ('Arm', 150),
            ('ForeArm', 100),
            ('Hand', 30),
            ('UpLeg', 300),
            ('Leg', 300),
            ('Foot', 200),
            ('ToeBase', 40),
        )
    },
)
KD_RATIO = 0.1  # s: kd = KD_RATIO * kp
ARMATURE = 0.02  # kg m^2 per hinge; keeps the light distal bodies (hands, toes) stable at 5 ms with kp ~50
TIMESTEP = 1.0 / 240  # s physics step
CTRL_HZ = 60  # policy rate: 4 physics steps per control, an integer ratio to LAFAN1's 60 fps and the generator's 30
MIRROR = np.array(
    [BODIES.index(n.replace('Right', 'Tmp').replace('Left', 'Right').replace('Tmp', 'Left')) for n in BODIES]
)
M_X = np.diag([-1.0, 1.0, 1.0])  # BVH-frame reflection across x = 0


# ---- frame map
def conj(R):
    """(...,3,3) BVH rotation -> MuJoCo frame (C R C^T)"""
    return C_YUP @ R @ C_YUP.T


def to_mj_vec(v, scale=CM):
    """(...,3) BVH vector -> MuJoCo frame, scaled (cm -> m by default)"""
    return scale * np.einsum('ab,...b->...a', C_YUP, v)


def mat_to_wxyz(R):
    from scipy.spatial.transform import Rotation

    xyzw = Rotation.from_matrix(R.reshape(-1, 3, 3)).as_quat()
    return np.concatenate([xyzw[:, 3:], xyzw[:, :3]], -1).reshape(R.shape[:-2] + (4,))


def wxyz_to_mat(q):
    from scipy.spatial.transform import Rotation

    q = np.asarray(q, dtype=np.float64)
    return (
        Rotation.from_quat(np.concatenate([q[..., 1:], q[..., :1]], -1).reshape(-1, 4))
        .as_matrix()
        .reshape(q.shape[:-1] + (3, 3))
    )


# ---- Geno.bin
def read_geno_bin(path):
    """Geno.bin -> dict(verts (V,3) m Z-up, bone_ids (V,4), bone_w (V,4), tris (F,3), names, parents,
    bind_pos (75,3) m Z-up, bind_rot (75,3,3) Z-up): global bind transforms of the 75 bones"""
    f = open(path, 'rb').read()
    nv, nt, nb = struct.unpack_from('III', f, 0)
    o = 12

    def take(dtype, n, shape):
        nonlocal o
        a = np.frombuffer(f, dtype, n, o).reshape(shape)
        o += a.nbytes
        return a

    verts = take(np.float32, nv * 3, (nv, 3))
    take(np.float32, nv * 2, (nv, 2))
    take(np.float32, nv * 3, (nv, 3))
    ids = take(np.uint8, nv * 4, (nv, 4))
    w = take(np.float32, nv * 4, (nv, 4))
    tris = take(np.uint16, nt * 3, (nt, 3))
    names, parents = [], []
    for _ in range(nb):
        n, p = struct.unpack_from('32si', f, o)
        o += 36
        names.append(n.split(b'\0')[0].decode())
        parents.append(p)
    bind = take(np.float32, nb * 10, (nb, 10)).astype(np.float64)  # translation 3 | quat xyzw 4 | scale 3
    if o != len(f):
        raise SystemExit(f'{path}: parsed {o} of {len(f)} bytes')
    quat_xyzw = bind[:, 3:7]
    rot = conj(wxyz_to_mat(np.concatenate([quat_xyzw[:, 3:], quat_xyzw[:, :3]], -1)))
    return dict(
        verts=to_mj_vec(verts.astype(np.float64), 1.0),
        bone_ids=ids,
        bone_w=w,
        tris=tris,
        names=names,
        parents=np.array(parents),
        bind_pos=to_mj_vec(bind[:, :3], 1.0),
        bind_rot=rot,
    )


def owner_body(names, parents):
    """75 bone names/parents -> (75,) index into BODIES of the simulated body each bone rides on (fingers -> Hand)"""
    out = []
    for j in range(len(names)):
        k = j
        while names[k] not in BODIES:
            k = parents[k]
        out.append(BODIES.index(names[k]))
    return np.array(out)


# ---- clips (BVH frame) -> MuJoCo
def symmetric_offsets(t):
    """(...,24,3) BVH-frame local offsets -> each Right/Left pair replaced by its mirrored mean (root row untouched)"""
    out = t.copy()
    for k, n in enumerate(BODIES):
        if n.startswith('Right'):
            mean = 0.5 * (t[..., k, :] + t[..., MIRROR[k], :] @ M_X)
            out[..., k, :] = mean
            out[..., MIRROR[k], :] = mean @ M_X
    return out


def mirror(t, R):
    """BVH-frame locals (T,24,3), (T,24,3,3) -> the left/right mirrored motion (exact on symmetric offsets)"""
    return t[:, MIRROR] @ M_X, M_X @ R[:, MIRROR] @ M_X


def bvh_locals(b, flip=False):
    """read_bvh dict -> BODIES locals in the BVH frame: translations (T,24,3) cm on the symmetric skeleton (root =
    its position channels), rotations (T,24,3,3); flip = the mirrored copy"""
    from pmm.character.bvh import local_transforms

    t, R = local_transforms(b, list(BODIES))
    t = symmetric_offsets(t)
    return mirror(t, R) if flip else (t, R)


def clip_local_mj(b, flip=False):
    """read_bvh dict -> BODIES local translations (T,24,3) m and rotations (T,24,3,3) in the MuJoCo frame"""
    t, R = bvh_locals(b, flip)
    return to_mj_vec(t), conj(R)


def load_spec(path):
    """geno_build.json -> dict(joints={hinged body: ref (3,3), order 'XYZ'-like, range (3,2) rad}, ground_offset m)"""
    js = json.load(open(path))
    joints = {
        k: dict(ref=wxyz_to_mat(v['ref_wxyz']), order=v['order'], range=np.array(v['range']))
        for k, v in js['joints'].items()
    }
    return dict(joints=joints, ground_offset=js['ground_offset_m'])


def hinge_angles(R, ref, order):
    """(T,3,3) local rotations, (3,3) reference, intrinsic order -> (T,3) rad, R = ref Ra1(q1) Ra2(q2) Ra3(q3)"""
    import warnings

    from scipy.spatial.transform import Rotation

    with warnings.catch_warnings():
        warnings.simplefilter('ignore')  # gimbal-lock warning; the build picks orders that keep away from it
        return Rotation.from_matrix(ref.T @ R).as_euler(order)


def qpos_from_local(t, R, joints, ground_offset=0.0):
    """(T,24,3) m, (T,24,3,3) MuJoCo-frame locals, {body: ref, order} -> (T,7+69) qpos, root raised by ground_offset m"""
    q = [t[:, 0] + np.array([0.0, 0.0, ground_offset]), mat_to_wxyz(R[:, 0])]
    for k, name in enumerate(HINGED, 1):
        q.append(hinge_angles(R[:, k], joints[name]['ref'], joints[name]['order']))
    return np.concatenate(q, -1)


def clip_to_qpos(b, spec, flip=False):
    """read_bvh dict, load_spec dict -> (T, 7+69) qpos: root pos m | root quat wxyz | hinges in BODIES order"""
    t, R = clip_local_mj(b, flip)
    return qpos_from_local(t, R, spec['joints'], spec['ground_offset'])


# ---- model kinematics
def poses(m, qpos):
    """MjModel, (T,nq) -> body pos (T,nbody,3), body rot (T,nbody,3,3), geom pos (T,ngeom,3), geom rot (T,ngeom,3,3)"""
    import mujoco

    d = mujoco.MjData(m)
    T = len(qpos)
    out = [
        np.zeros((T, m.nbody, 3)),
        np.zeros((T, m.nbody, 3, 3)),
        np.zeros((T, m.ngeom, 3)),
        np.zeros((T, m.ngeom, 3, 3)),
    ]
    for i, q in enumerate(qpos):
        d.qpos[:] = q
        mujoco.mj_kinematics(m, d)
        out[0][i] = d.xpos
        out[1][i] = d.xmat.reshape(-1, 3, 3)
        out[2][i] = d.geom_xpos
        out[3][i] = d.geom_xmat.reshape(-1, 3, 3)
    return out


def lowest_point(m, gpos, grot):
    """(T,G,3), (T,G,3,3) -> (T,) min height over the sphere / capsule / box geoms, m"""
    import mujoco

    lows = []
    for g in range(m.ngeom):
        p, R, s = gpos[:, g], grot[:, g], m.geom_size[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE:
            lows.append(p[:, 2] - s[0])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CAPSULE:
            lows.append(p[:, 2] - np.abs(R[:, 2, 2]) * s[1] - s[0])
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:
            lows.append(p[:, 2] - np.abs(R[:, 2, :]) @ s)
    return np.min(lows, axis=0)
