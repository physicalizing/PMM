/* ext_main.c: the web host with the outside-character exports. */
#define live_app_step ext_app_step
#include "main_web.c"
#undef live_app_step
#include "ext_loco.h"

EM_JS(void, js_ext_frame, (double dt), { if (Module.extFrame) Module.extFrame(dt); });
void ext_js_frame(double dt) { js_ext_frame(dt); }

EMSCRIPTEN_KEEPALIVE int robin_ext_bind(const float *b) { return g.ready ? ext_bind(&g.app, b) : -9; }
EMSCRIPTEN_KEEPALIVE int robin_ext_tick(const float *f, int cut) { return g.ready ? ext_tick(&g.app, f, cut) : -9; }
EMSCRIPTEN_KEEPALIVE void robin_ext_alpha(double a) { ext_alpha(a); }
EMSCRIPTEN_KEEPALIVE void robin_ext_preset(int i) { if (g.ready) ext_preset(&g.app, i); }
EMSCRIPTEN_KEEPALIVE void robin_ext_far(float x) { ext_far = x; }
/* the camera's azimuth about MuJoCo's +z (0: the camera on +x), the angle the demo's controller takes */
EMSCRIPTEN_KEEPALIVE double robin_ext_azimuth(void) { return (double)g.app.cam.o.base_yaw + g.app.cam.o.yaw + 1.5707963267948966; }
/* a bone's position in MuJoCo's world, for tests */
EMSCRIPTEN_KEEPALIVE int robin_ext_bone(const char *name, float *out)
{
    int b = g.ready ? body_find_bone(&g.pk, name) : -1;
    if (b < 0) return -1;
    float m[16]; body_bone_world(&g.pk, &g.app.fr, b, m);
    out[0] = -m[13]; out[1] = m[12]; out[2] = m[14] - g.app.sole;
    return 0;
}
EMSCRIPTEN_KEEPALIVE float robin_ext_low(void) /* the lowest skinned point above the floor */
{
    float lo = 1e9f; for (uint32_t p = 0; p < g.pk.n_points; p++) if (g.app.fr.pos[3 * p + 1] < lo) lo = g.app.fr.pos[3 * p + 1];
    return lo;
}
