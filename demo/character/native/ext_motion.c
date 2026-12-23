/* ext_motion.c: Robin's motion player driven from outside, one tick per 60 Hz frame of a simulated Geno character.
 * The upstream file is included, not edited: this adds a second way to fill the channels (a retarget of the frame
 * instead of the clip state machine); Robin's own layers (face, gaze, hair / skirt springs) run on top as before.
 *
 * Space: the armature's (+Y up, +X left, +Z front). A MuJoCo vector (x front, y left, z up) is (y, z, x) there. The
 * travel goes into the root bone, not into the armature's world matrix, so the springs feel the acceleration. */
#include "motion.c"
#include "ext_loco.h"
#include "helpers.h"

enum { G_HIPS, G_SPINE, G_SPINE1, G_SPINE2, G_SPINE3, G_NECK, G_NECK1, G_HEAD, G_RSHO, G_RARM, G_RFORE, G_RHAND, G_LSHO,
       G_LARM, G_LFORE, G_LHAND, G_RUP, G_RLEG, G_RFOOT, G_RTOE, G_LUP, G_LLEG, G_LFOOT, G_LTOE, G_N };
enum { AL_NONE, AL_DIR, AL_YAW, AL_PREV }; /* rest alignment: none, bone direction, heading only, the bone's before */

typedef struct Map { const char *bone; int g, align; const char *child; int gchild; } Map;
static const Map MAP[] = { /* parents first */
    {"Bip001", G_HIPS, AL_NONE, 0, 0},
    {"Bip001 Pelvis", G_HIPS, AL_NONE, 0, 0},
    {"Bip001 Spine", G_SPINE, AL_NONE, 0, 0},
    {"Bip001 Spine1", G_SPINE2, AL_NONE, 0, 0},
    {"Bip001 Spine2", G_SPINE3, AL_NONE, 0, 0},
    {"Bip001 Neck", G_NECK, AL_NONE, 0, 0},
    {"Bip001 Head", G_HEAD, AL_NONE, 0, 0},
    {"Bip001 L Clavicle", G_LSHO, AL_NONE, 0, 0},
    {"Bip001 L UpperArm", G_LARM, AL_DIR, "Bip001 L Forearm", G_LFORE},
    {"Bip001 L Forearm", G_LFORE, AL_DIR, "Bip001 L Hand", G_LHAND},
    {"Bip001 L Hand", G_LHAND, AL_PREV, 0, 0},
    {"Bip001 R Clavicle", G_RSHO, AL_NONE, 0, 0},
    {"Bip001 R UpperArm", G_RARM, AL_DIR, "Bip001 R Forearm", G_RFORE},
    {"Bip001 R Forearm", G_RFORE, AL_DIR, "Bip001 R Hand", G_RHAND},
    {"Bip001 R Hand", G_RHAND, AL_PREV, 0, 0},
    {"Bip001 L Thigh", G_LUP, AL_DIR, "Bip001 L Calf", G_LLEG},
    {"Bip001 L Calf", G_LLEG, AL_DIR, "Bip001 L Foot", G_LFOOT},
    {"Bip001 L Foot", G_LFOOT, AL_YAW, "Bip001 L Toe0", G_LTOE},
    {"Bip001 L Toe0", G_LTOE, AL_PREV, 0, 0},
    {"Bip001 R Thigh", G_RUP, AL_DIR, "Bip001 R Calf", G_RLEG},
    {"Bip001 R Calf", G_RLEG, AL_DIR, "Bip001 R Foot", G_RFOOT},
    {"Bip001 R Foot", G_RFOOT, AL_YAW, "Bip001 R Toe0", G_RTOE},
    {"Bip001 R Toe0", G_RTOE, AL_PREV, 0, 0},
};
#define NMAP ((int)(sizeof MAP / sizeof *MAP))

static struct {
    int ready, bone[NMAP];
    double gbind[G_N][7];        /* Geno's bind pose, armature space: position, quaternion */
    double pre[NMAP][9];         /* bind^-1 * align * Robin's rest rotation: target = R_geno * pre */
} E;

static void to_arm(const float *f, double *o)
{
    o[0] = f[1]; o[1] = f[2]; o[2] = f[0];
    o[3] = f[3]; o[4] = f[5]; o[5] = f[6]; o[6] = f[4];
}
static void m3_t(double *o, const double *a) { for (int i = 0; i < 3; i++) for (int j = 0; j < 3; j++) o[3 * i + j] = a[3 * j + i]; }
static void m3v(double *o, const double *R, const double *v)
{
    double r[3];
    for (int i = 0; i < 3; i++) r[i] = R[3 * i] * v[0] + R[3 * i + 1] * v[1] + R[3 * i + 2] * v[2];
    memcpy(o, r, sizeof r);
}
static void rest_rot(const Motion *m, int b, double *R) { m4_rot3(R, m->rig.rest + 16 * b); }
static void rest_pos(const Motion *m, int b, double *p) { m4_pos(p, m->rig.rest + 16 * b); }

int motion_ext_bind(Motion *m, const float *bind)
{
    const BodyPack *pk = m->pk;
    memset(&E, 0, sizeof E);
    for (int g = 0; g < G_N; g++) to_arm(bind + 7 * g, E.gbind[g]);
    double A[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    for (int i = 0; i < NMAP; i++) {
        const Map *mp = &MAP[i];
        int b = E.bone[i] = body_find_bone(pk, mp->bone);
        if (b < 0) return -1;
        if (mp->align == AL_NONE) { memset(A, 0, sizeof A); A[0] = A[4] = A[8] = 1.0; }
        else if (mp->align != AL_PREV) {
            int c = body_find_bone(pk, mp->child);
            if (c < 0) return -1;
            double p[3], q[3], dr[3], dg[3];
            rest_pos(m, b, p); rest_pos(m, c, q); v3sub(dr, q, p);
            v3sub(dg, E.gbind[mp->gchild], E.gbind[mp->g]);
            if (mp->align == AL_YAW) dr[1] = dg[1] = 0.0;
            rotation_between(A, dr, dg);
        }
        double Gb[9], Gt[9], Rr[9], t[9];
        quat_to_m3(Gb, 3, E.gbind[mp->g] + 3); m3_t(Gt, Gb);
        rest_rot(m, b, Rr); mm3(t, A, Rr); mm3(E.pre[i], Gt, t);
    }
    m->cfg.feet = m->cfg.keep_out = 0; /* made for the clips' planted feet and blends */
    E.ready = 1;
    return 0;
}

static void set_global(Motion *m, double *chan, int b, const double *R)
{
    double Pr[9], L[9], t[9], ti[9], q[9];
    int p = m->rig.parent[b];
    m4_rot3(L, m->rig.rel + 16 * b);
    if (p >= 0) { m4_rot3(Pr, m->pose + 16 * p); mm3(t, Pr, L); } else memcpy(t, L, sizeof t);
    m3_t(ti, t); mm3(q, ti, R);
    double *c = chan + 10 * b;
    c[0] = c[1] = c[2] = 0.0; c[7] = c[8] = c[9] = 1.0;
    m3_to_quat(c + 3, q);
    mrig_basis_one(&m->rig, b, chan, m->basis);
    mrig_fk_one(&m->rig, b, m->basis, m->pose);
}

/* her skirt is wider than Geno's hips: a hand that would hang inside it swings the arm outwards from the shoulder */
static void arm_clear(Motion *m, double *chan, int k, int side, double R[NMAP][9])
{
    double sh[3], ha[3], pe[3], P[9], Pt[9], Rr[9], Rt[9], h[3], d0[3], d1[3], Q[9], t[9];
    int pel = E.bone[1];
    m4_pos(sh, m->pose + 16 * E.bone[k]); m4_pos(ha, m->pose + 16 * E.bone[k + 2]); m4_pos(pe, m->pose + 16 * pel);
    rest_rot(m, pel, Rr); m3_t(Rt, Rr); m4_rot3(P, m->pose + 16 * pel); mm3(P, P, Rt); m3_t(Pt, P);
    v3sub(d0, ha, sh); v3sub(h, ha, pe); m3v(h, Pt, h);
    double y = h[1] - 0.135; /* above the waistband, where the skirt starts */
    double r = y < 0.0 ? 0.20 - 0.52 * y : 0.20 - 1.3 * y, out = side * h[0];
    if (r <= fabs(h[2])) return;
    double want = sqrt(r * r - h[2] * h[2]);
    if (out >= want) return;
    double push = fmin(want - out, 0.16), v[3] = {side * push, 0.0, 0.0};
    m3v(v, P, v);
    for (int i = 0; i < 3; i++) d1[i] = d0[i] + v[i];
    rotation_between(Q, d0, d1);
    for (int i = 0; i < 3; i++) { mm3(t, Q, R[k + i]); set_global(m, chan, E.bone[k + i], t); }
}

static void rotvec(const double *q0, double *o)
{
    double q[4] = {q0[0], q0[1], q0[2], q0[3]}; mq_normalize(q);
    double s = q[0] < 0 ? -1.0 : 1.0, n = sqrt(q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    double a = 2.0 * atan2(n, s * q[0]), k = n > 1e-9 ? s * a / n : 2.0;
    for (int i = 0; i < 3; i++) o[i] = q[i + 1] * k;
}

/* the helper bones (knee / elbow volume, twist): fitted on Robin's own clips (fit_helpers.py) */
static void helpers(double *chan)
{
    for (int h = 0; h < N_HELPERS; h++) {
        const Helper *H = &HELPERS[h];
        double *c = chan + 10 * H->bone;
        if (H->twist != 0.0f) { /* a share of the driver's twist about its own axis (x) */
            const double *q = chan + 10 * H->drv[0] + 3;
            double a = 2.0 * atan2(q[0] < 0 ? -q[1] : q[1], fabs(q[0])) * H->twist * 0.5;
            c[0] = c[1] = c[2] = 0.0; c[3] = cos(a); c[4] = sin(a); c[5] = c[6] = 0.0; c[7] = c[8] = c[9] = 1.0;
            continue;
        }
        double x[7] = {0, 0, 0, 0, 0, 0, 1.0}, y[9];
        rotvec(chan + 10 * H->drv[0] + 3, x);
        if (H->drv[1] >= 0) rotvec(chan + 10 * H->drv[1] + 3, x + 3);
        for (int j = 0; j < 9; j++) {
            y[j] = 0.0; for (int i = 0; i < 7; i++) y[j] += x[i] * H->w[i][j];
            y[j] = r_clampd(y[j], H->lo[j], H->hi[j]);
        }
        double a = v3d_len(y), k = a > 1e-9 ? sin(0.5 * a) / a : 0.5;
        c[0] = y[3]; c[1] = y[4]; c[2] = y[5];
        c[3] = cos(0.5 * a); c[4] = y[0] * k; c[5] = y[1] * k; c[6] = y[2] * k;
        c[7] = y[6]; c[8] = y[7]; c[9] = y[8];
    }
}

/* f: 24 bone poses (7 floats, MuJoCo world). The legs take the simulated body's joint rotations as they are: no foot IK,
 * no correction against the floor. */
static void retarget(Motion *m, const float *f, double *chan)
{
    static double R[NMAP][9];
    double g[G_N][7];
    for (int i = 0; i < G_N; i++) to_arm(f + 7 * i, g[i]);
    for (int i = 0; i < NMAP; i++) { double Rg[9]; quat_to_m3(Rg, 3, g[MAP[i].g] + 3); mm3(R[i], Rg, E.pre[i]); }
    /* the root: Geno's hips; the two hip heights at rest differ by 1 cm and Robin's legs are 2 cm shorter */
    int b0 = E.bone[0];
    double loc[3], Li[16], w[3] = {g[0][0], g[0][1] + 0.004, g[0][2]};
    set_global(m, chan, b0, R[0]);
    m4_inverse_affine(Li, m->rig.rel + 16 * b0);
    for (int i = 0; i < 3; i++) loc[i] = Li[4 * i] * w[0] + Li[4 * i + 1] * w[1] + Li[4 * i + 2] * w[2] + Li[4 * i + 3];
    memcpy(chan + 10 * b0, loc, sizeof loc);
    mrig_basis_one(&m->rig, b0, chan, m->basis); mrig_fk_one(&m->rig, b0, m->basis, m->pose);
    for (int i = 1; i < NMAP; i++) set_global(m, chan, E.bone[i], R[i]);
    arm_clear(m, chan, 8, 1, R); arm_clear(m, chan, 12, -1, R);
    helpers(chan);
}

int motion_ext_tick(Motion *m, const float *frame, int cut)
{
    if (!E.ready) return -1;
    int first = !m->started || cut;
    m->xf_new = m->seam = 0;
    if (!m->started) {
        track_init(m, &m->tr[0], m->idle, MOTION_IDLE, -1, 0.0);
        m->ntr = 1; m->started = 1;
    } else {
        /* as in tick(): her clips go on underneath, their face, fingers and spring rest poses show */
        for (int i = 0; i < m->ntr; i++) track_advance(&m->tr[i]);
        for (int i = m->ntr - 1; i > 0; i--)
            if (m->tr[i].bt >= m->tr[i].bn) {
                memmove(&m->tr[0], &m->tr[i], sizeof(MTrack) * (size_t)(m->ntr - i));
                m->ntr -= i; break;
            }
        sm_tick(m);
    }
    eval_tracks(m, m->chan);
    memcpy(m->chan + 10 * m->nb + m->ns, (double[3]){m->pk->info->rest_loc[0], m->pk->info->rest_loc[1], m->pk->info->rest_loc[2]}, 24);
    retarget(m, frame, m->chan);
    ml_layers(m, m->chan, first);
    float *o = m->out_prev; m->out_prev = m->out_cur; m->out_cur = o;
    for (int i = 0; i < m->nc; i++) o[i] = (float)m->chan[i];
    if (first) memcpy(m->out_prev, m->out_cur, sizeof(float) * m->nc);
    m->tick++;
    return 0;
}

void motion_ext_out(Motion *m, double alpha, BodyFrame *fr)
{
    m->alpha = r_clampd(alpha, 0.0, 1.0);
    write_out(m, fr->chan); body_pose(m->pk, fr);
}
