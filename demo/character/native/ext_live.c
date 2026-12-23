/* ext_live.c: the live controller with an outside character: same camera, face and render path, the pose from
 * motion_ext_tick. Until the first outside frame arrives Robin plays her own idle. */
#undef live_app_step
#include "live_app.c"
#include "ext_loco.h"

float ext_far = 1.75f;
extern float ext_ground[2];
static struct { int on, snap; double alpha; float at[3]; } X;

int ext_bind(LiveApp *a, const float *b)
{
    int r = motion_ext_bind(a->m, b);
    a->look_cam = 0; motion_look_at(a->m, NULL);
    return r;
}
int ext_tick(LiveApp *a, const float *f, int cut)
{
    int c = cut || !X.on, r = motion_ext_tick(a->m, f, c);
    if (r == 0) { X.on = 1; if (c) X.snap = 1; }
    return r;
}
void ext_alpha(double al) { X.alpha = al; }
void ext_off(void) { memset(&X, 0, sizeof X); }

void ext_preset(LiveApp *a, int which)
{
    if (which < 0 || which > 3) return;
    cam_preset(&a->cam, a->cam_t, which, CAM_EASE_S);
    if (!X.on) return;
    /* the side is taken from where she faces now (Robin's own presets are fixed in the world: she never turns) */
    const float *D = a->fr.deform; /* the root bone: rest front (+Z) -> D[8..10]; armature x = world x, z = -world y */
    double front = atan2(-(double)D[10], (double)D[8]), cur = a->cam.o.yaw;
    double want = front - a->cam.o.base_yaw + (which == ROBIN_CAM_BEHIND ? M_PI : 0.0);
    a->cam.to[0] = (float)(cur + remainder(want - cur, 2.0 * M_PI));
}

int ext_app_step(LiveApp *a, double dt, double aspect)
{
    ext_js_frame(dt);
    if (!X.on) return live_app_step(a, dt, aspect);
    dt = r_clampd(dt, 0.0, 0.25);
    double asp = aspect > 0.0 ? aspect : 1.0;
    a->cam_t += dt;
    if (a->cam.easing) {
        double u = r_clampd((a->cam_t - a->cam.t0) / a->cam.dur, 0.0, 1.0);
        float s = (float)(u * u * (3.0 - 2.0 * u)), x[5];
        for (int i = 0; i < 5; i++) x[i] = a->cam.from[i] + (a->cam.to[i] - a->cam.from[i]) * s;
        cam_put(&a->cam, x);
        if (u >= 1.0) a->cam.easing = 0;
    }
    a->off[0] = a->off[1] = a->off[2] = 0.0f;
    live_pre(a, a->view.cam + 12);
    motion_ext_out(a->m, X.alpha, &a->fr);
    a->fr.arm_world[14] = a->sole; /* the retarget puts the floor at armature height 0 */
    frame_finish(a->pk, &a->fr);
    app_skirt(a, dt);
    a->steps++; a->t += dt;

    /* the camera: the full view follows the hips on the ground, the face view the head */
    float hip[16], head[16];
    body_bone_world(a->pk, &a->fr, 0, hip);
    body_bone_world(a->pk, &a->fr, a->cam.head, head);
    ext_ground[0] = hip[12]; ext_ground[1] = hip[13];
    float k = X.snap ? 1.0f : (float)(1.0 - exp(-dt * 6.0));
    X.snap = 0;
    for (int i = 0; i < 2; i++) X.at[i] += (hip[12 + i] - X.at[i]) * k;
    DrawOrbit o = a->cam.o;
    float z = r_clampf(o.zoom, 0.0f, 1.0f), lift = head[14] - a->cam.head0[2];
    for (int i = 0; i < 2; i++) {
        o.center[i] = X.at[i];
        o.face[i] = X.at[i] + z * z * (head[12 + i] - X.at[i]);
    }
    X.at[2] += (lift - X.at[2]) * k;
    o.face[2] += X.at[2];
    o.dist_full *= ext_far;
    draw_view_orbit(a->pk, &o, asp, &a->view);
    a->view.floor = 1; a->view.time = (float)a->t;
    a->th = a->view.tan_half_y;
    a->pose_dirty = 1; a->dirty = a->repose = 0;
    return 1;
}
