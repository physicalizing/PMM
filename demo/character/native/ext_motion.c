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
enum { M_THIGH_L = 15, M_THIGH_R = 19 }; /* then calf, foot, toe */
#define MAXSOLE 400

static struct {
    int ready, bone[NMAP];
    double gbind[G_N][7];        /* Geno's bind pose, armature space: position, quaternion */
    double pre[NMAP][9];         /* bind^-1 * align * Robin's rest rotation: target = R_geno * pre */
    int nsole[2];
    double sole[2][MAXSOLE][3];  /* rest sole points relative to the ankle (foot) or the toe joint (toe) */
    uint8_t sole_toe[2][MAXSOLE];
    double toe_off[2][3];        /* ankle -> toe joint at rest */
    double ball[2][3];           /* Geno's ball of the foot ahead of Robin's when the ankles meet, bind axes */
    double gtoe_t[2][9];         /* inverse of Geno's toe bind rotation */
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
    for (int s = 0; s < 2; s++) { /* the sole: rest points at the floor whose main bone is the foot or the toe */
        int k = s ? M_THIGH_R : M_THIGH_L, foot = E.bone[k + 2], toe = E.bone[k + 3];
        double pf[3], pt[3];
        rest_pos(m, foot, pf); rest_pos(m, toe, pt); v3sub(E.toe_off[s], pt, pf);
        /* the foot is carried by its ball (it stays put through the push-off; her shoe is shorter than Geno's foot) */
        double Gb[9], off[3], Rr[9], Rt[9], D[9];
        const double *ga = E.gbind[MAP[k + 2].g], *gt = E.gbind[MAP[k + 3].g];
        rest_rot(m, foot, Rr); m3_t(Rt, Rr); quat_to_m3(Gb, 3, ga + 3); mm3(D, Gb, E.pre[k + 2]); mm3(D, D, Rt);
        m3v(off, D, E.toe_off[s]);
        for (int i = 0; i < 3; i++) E.ball[s][i] = i == 1 ? 0.0 : gt[i] - ga[i] - off[i];
        quat_to_m3(Gb, 3, gt + 3); m3_t(E.gtoe_t[s], Gb);
        double lo = 1e9;
        for (int pass = 0; pass < 2; pass++)
            for (uint32_t p = 0; p < pk->n_points; p++) {
                const uint16_t *bi = pk->pt_bone + (size_t)p * pk->max_infl;
                const float *w = pk->pt_wgt + (size_t)p * pk->max_infl, *x = pk->pt_pos + 3 * (size_t)p;
                int best = -1; float bw = 0.0f;
                for (uint32_t j = 0; j < pk->max_infl; j++) if (bi[j] != BODY_NO_BONE && w[j] > bw) { bw = w[j]; best = bi[j]; }
                if (best != foot && best != toe) continue;
                if (!pass) { if (x[1] < lo) lo = x[1]; continue; }
                if (x[1] > lo + 0.012 || E.nsole[s] >= MAXSOLE) continue;
                const double *o = best == toe ? pt : pf; int n = E.nsole[s]++;
                E.sole_toe[s][n] = best == toe;
                for (int i = 0; i < 3; i++) E.sole[s][n][i] = x[i] - o[i];
            }
        if (!E.nsole[s]) return -2;
    }
    m->cfg.feet = m->cfg.keep_out = 0; /* made for the clips' planted feet and blends */
    E.ready = 1;
    return E.nsole[0] * 1000 + E.nsole[1];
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

static void leg_ik(Motion *m, double *chan, int k, const double *target, double R[NMAP][9])
{
    int th = E.bone[k], ca = E.bone[k + 1], fo = E.bone[k + 2];
    double h[3], kn[3], an[3], u[3], v[3], d[3], pole[3], Q[9], t[9];
    m4_pos(h, m->pose + 16 * th); m4_pos(kn, m->pose + 16 * ca); m4_pos(an, m->pose + 16 * fo);
    v3sub(u, kn, h); v3sub(v, an, kn); v3sub(d, target, h);
    double a = v3d_len(u), b = v3d_len(v), L = v3d_len(d), Lc = r_clampd(L, fabs(a - b) + 1e-4, (a + b) * 0.9995);
    for (int i = 0; i < 3; i++) d[i] /= fmax(L, 1e-9);
    double du = v3d_dot(u, d);
    for (int i = 0; i < 3; i++) pole[i] = u[i] - du * d[i];
    if (v3d_len(pole) < 1e-4) { /* a straight leg: the knee bends along the thigh's front */
        double f[3] = {0, 0, 1}, fr[3], Rr[9], Rt[9], D[9];
        rest_rot(m, th, Rr); m3_t(Rt, Rr); mm3(D, R[k], Rt); m3v(fr, D, f);
        double fd = v3d_dot(fr, d); for (int i = 0; i < 3; i++) pole[i] = fr[i] - fd * d[i];
    }
    v3d_norm(pole);
    double x = (a * a - b * b + Lc * Lc) / (2.0 * Lc), y = sqrt(fmax(a * a - x * x, 0.0)), nu[3], nv[3];
    for (int i = 0; i < 3; i++) { nu[i] = d[i] * x + pole[i] * y; nv[i] = d[i] * Lc - nu[i]; }
    rotation_between(Q, u, nu); mm3(t, Q, R[k]); set_global(m, chan, th, t);
    rotation_between(Q, v, nv); mm3(t, Q, R[k + 1]); set_global(m, chan, ca, t);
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

/* f: 24 bone poses (7 floats, MuJoCo world) + the two soles' heights (left, right) */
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
    for (int s = 0; s < 2; s++) {
        int k = s ? M_THIGH_R : M_THIGH_L, fo = E.bone[k + 2], to = E.bone[k + 3];
        double Rr[9], Rt[9], Df[9], Dt[9], joint[3], lo = 1e9;
        rest_rot(m, fo, Rr); m3_t(Rt, Rr); mm3(Df, R[k + 2], Rt);
        rest_rot(m, to, Rr); m3_t(Rt, Rr); mm3(Dt, R[k + 3], Rt);
        m3v(joint, Df, E.toe_off[s]);
        for (int i = 0; i < E.nsole[s]; i++) {
            double p[3]; m3v(p, E.sole_toe[s][i] ? Dt : Df, E.sole[s][i]);
            double y = p[1] + (E.sole_toe[s][i] ? joint[1] : 0.0);
            if (y < lo) lo = y;
        }
        double Rg[9], Dg[9], c[3], ground = f[7 * G_N + s];
        const double *ball = g[MAP[k + 3].g];
        quat_to_m3(Rg, 3, ball + 3); mm3(Dg, Rg, E.gtoe_t[s]); m3v(c, Dg, E.ball[s]);
        double tgt[3] = {ball[0] - joint[0] - c[0], (ground > 0.0 ? ground : 0.0) - lo, ball[2] - joint[2] - c[2]};
        leg_ik(m, chan, k, tgt, R);
        set_global(m, chan, fo, R[k + 2]); set_global(m, chan, to, R[k + 3]);
    }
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
