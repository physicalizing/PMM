"""Task-execution metrics of the "whole system" table (CPU, numpy only), per character and per cell.

Conventions: route row r = 30 fps row, r = 0 the start, r = 1..1800 the executed rows.
  x(r)  the executed pelvis (root) on the ground plane, BVH (x, z): x(0) = the start root (closed_loop.npz root0_xz, or
        the library root at f0), x(r) = (qpos[2r-1, 1], qpos[2r-1, 0]) for r >= 1 (MuJoCo xy -> BVH xz)
  c(r)  the commanded position, route_xz rows 0..1800
  ff    the first fall: rows 1..ff are scored. ff = min(common rule, native rule), where the common rule is the first
        30 fps row of the executed 16-joint body (lc_exec) whose pelvis is below 0.25 / 0.85 of its standing height
        (0.8419 m) or whose pelvis-to-head axis has cos < 0.4 against up, and the native rule is the rollout's own fall
        (root below 0.25 m or pelvis z axis . up < 0.4, fell_row). Nothing after the first fall is scored.
  H     Geno's stature, 1.6495 m (the unit l of Dist.)

Per character, over rows before the first fall:
  fall         1 if the character fell within the minute (Fall/min = falls over the characters' minutes)
  t1_A_wu      Deliv.: the pelvis displacement along the unit tangent of the commanded route, divided by the commanded
               path length, sum_r (x(r+1) - x(r)) . u(r) / sum_r |c(r+1) - c(r)| over r < ff (still command steps,
               speed < 1e-3 m/s, add nothing)
  t2_A_eH      Dist.: mean |x(r) - c(r)| / H over r = 1..ff
  t4_A         Cover.: share of the 1800 commanded positions c(1..1800) within 1 H of some pelvis position x(0..ff)
  win_cm_geno  Path: mean over 10-row (0.33 s) windows ending at rows 10, 20, .. <= ff of
               |(x(e) - x(e-10)) - (c(e) - c(e-10))|, cm
  latency_s    Latency: the lag L in 0..90 rows (0-3 s) maximising sum_t vc(t) . vx(t+L) / sqrt(sum |vc|^2 sum |vx|^2)
               with vc, vx the 0.5-s planar velocities on rows t, t + L <= ff - 15; NaN for characters with ff < 315
Cell value: the mean over its characters (latency: the median; Fall: the fallen characters over the minutes).
System value: the plain mean of its cells (nine per training seed: 3 routes x eval seeds 0-2).
"""

import numpy as np

FPS = 30.0
H_GENO = 1.6495  # m, stature
HP_GENO = 0.8419  # m, standing pelvis height
LYING = 0.25 / 0.85  # common rule: pelvis below this fraction of its standing height
TILT_COS = 0.4
PEL, HEAD = 0, 9  # indices in the logged 16-joint body (eval.rollout LC_JOINTS)
NAT_LYING_Z, NAT_TILT_COS = 0.25, 0.4  # the rollout's own (native) fall rule
STILL = 1e-3  # m/s: a command step slower than this has no tangent
W_SPD, LAG_MAX, LAT_MIN = 15, 90, 300
KEYS = ('fall', 't1_A_wu', 't4_A', 'win_cm_geno', 't2_A_eH', 'latency_s')
MEDIAN = ('latency_s',)


def first_fall(X):
    """X (T,16,3) world z-up -> index of the first frame meeting the common fall rule, else T"""
    low = X[:, PEL, 2] < LYING * HP_GENO
    tv = X[:, HEAD] - X[:, PEL]
    cos = tv[:, 2] / np.maximum(np.linalg.norm(tv, axis=-1), 1e-9)
    bad = low | (cos < TILT_COS)
    w = np.nonzero(bad)[0]
    return int(w[0]) if len(w) else len(X)


def cmd_steps(c, scale):
    """command steps r = 0..1799: unit tangent u (0 where still), length (0 where still), speed (m/s), still mask"""
    dc = np.diff(c, axis=0)
    n = np.linalg.norm(dc, axis=1)
    sp = n * FPS / scale
    still = sp < STILL
    u = np.where(still[:, None], 0.0, dc / np.where(still, 1.0, n)[:, None])
    return u, np.where(still, 0.0, n), sp, still


def t_metrics(x, c, ff, n_rows, Hb, scale=1.0):
    """x (n_rows + 1, 2) rows 0..n_rows; c (1801, 2); ff: scored rows 1..ff -> t1_A_wu, t2_A_eH, t4_A"""
    assert len(x) == n_rows + 1 and len(c) == 1801 and 0 <= ff <= n_rows
    out = {}
    u, dcn, _, _ = cmd_steps(c, scale)
    dx = x[1:] - x[:-1]  # steps r = 0..n_rows-1
    proj = (dx * u[:n_rows]).sum(-1)
    out['t1_A_wu'] = proj[:ff].sum() / dcn[:ff].sum() if ff >= 1 and dcn[:ff].sum() > 0 else np.nan
    e = np.linalg.norm(x - c[: n_rows + 1], axis=1)
    eH = e / Hb
    out['t2_A_eH'] = eH[1 : ff + 1].mean() if ff >= 1 else np.nan
    C = c[1:1801]
    mA = np.full(len(C), np.inf)
    for i in range(0, len(C), 300):
        d2 = ((C[i : i + 300, None, :] - x[None, : n_rows + 1, :]) ** 2).sum(-1)
        mA[i : i + 300] = d2[:, : ff + 1].min(1)
    out['t4_A'] = float((mA <= Hb * Hb).mean())
    return out


def win_path(x, ff, c, scale=1.0, rows_max=1800):
    """windowed path error (cm) over 10-row windows ending at or before the first fall; NaN without a scored window"""
    if ff < 1:
        return np.nan
    Xp = x[: ff + 1]
    ends = np.arange(10, min(ff, rows_max) + 1, 10)
    if not len(ends):
        return np.nan
    w = np.linalg.norm((Xp[ends] - Xp[ends - 10]) - (c[ends] - c[ends - 10]), axis=1)
    return 100.0 * w.mean() / scale


def latency(x, c, ff):
    if ff < LAT_MIN + W_SPD:
        return np.nan
    n = ff + 1 - W_SPD
    vx = x[W_SPD : ff + 1] - x[:n]
    vc = c[W_SPD : ff + 1] - c[:n]
    best, bl = -np.inf, 0
    for L in range(0, LAG_MAX + 1):
        a, b = vc[: n - L], vx[L:]
        den = np.sqrt((a * a).sum() * (b * b).sum())
        s = (a * b).sum() / den if den > 0 else -np.inf
        if s > best:
            best, bl = s, L
    return bl / FPS


def cell_rows(z, root0_xz):
    """one whole-system cell (closed_loop.npz contents) and the start roots (B,2) -> per-character metric dicts"""
    E = z['lc_exec'].astype(np.float64)
    q = z['qpos'][..., :7].astype(np.float64)
    rxz, fr = z['route_xz'].astype(np.float64), z['fell_row']
    B, T = E.shape[:2]
    assert T == 1800 and q.shape[1] == 3600 and rxz.shape[1] == 1801, (E.shape, q.shape, rxz.shape)
    rows = []
    for b in range(B):
        ff_c = first_fall(E[b])
        ff_n = max(int(fr[b]) - 1, 0) if fr[b] >= 0 else T
        ff = min(ff_c, ff_n)
        x = np.concatenate([np.asarray(root0_xz[b], np.float64)[None], np.stack([q[b, 1::2, 1], q[b, 1::2, 0]], -1)], 0)
        m = t_metrics(x, rxz[b], ff, T, H_GENO)
        m.update(fall=float(ff < T), minutes=T / FPS / 60.0, ff=ff, win_cm_geno=win_path(x, ff, rxz[b]),
                 latency_s=latency(x, rxz[b], ff))  # fmt: skip
        rows.append(m)
    return rows


def cell_value(rows, key):
    v = np.array([np.nan if r.get(key) is None else r[key] for r in rows], np.float64)
    if key == 'fall':
        mins = np.array([r['minutes'] for r in rows], np.float64)
        return float(np.nansum(v) / np.nansum(mins))
    if not np.isfinite(v).any():
        return np.nan
    return float(np.nanmedian(v)) if key in MEDIAN else float(np.nanmean(v))
