/* ext_draw.c: the renderer with another floor: a 1 m grid around the camera with a soft shadow under the character
 * (the original is a 3 m disc, made for a character who stays in place; her key light hangs on the camera, too low for
 * a cast shadow on the floor). */
#define ROBIN_GL_VS_FLOOR ORIG_VS_FLOOR
#define ROBIN_GL_FS_FLOOR ORIG_FS_FLOOR
#include "shaders/robin_gl_shaders.h"
#undef ROBIN_GL_VS_FLOOR
#undef ROBIN_GL_FS_FLOOR
static const char *const ROBIN_GL_VS_FLOOR =
    "out vec2 v_fxy;\n"
    "const vec2 Q[6] = vec2[6](vec2(-1.,-1.), vec2(1.,-1.), vec2(1.,1.), vec2(-1.,-1.), vec2(1.,1.), vec2(-1.,1.));\n"
    "void main() {\n"
    "    v_fxy = Q[gl_VertexID % 6] * 40.0 + g_cam_pos.xy;\n"
    "    gl_Position = g_proj * (g_view * vec4(v_fxy, g_floor.w - 0.002, 1.0));\n"
    "}\n";
static const char *const ROBIN_GL_FS_FLOOR =
    "in vec2 v_fxy;\n"
    "layout(location=0) out vec4 frag_color;\n"
    "float line(vec2 p, float w) { vec2 fw = max(fwidth(p), vec2(1e-5)), d = abs(fract(p - 0.5) - 0.5) / fw;\n"
    "    float fade = clamp(1.0 - max(fw.x, fw.y) * 2.0, 0.0, 1.0);\n"
    "    return (1.0 - smoothstep(w, w + 1.0, min(d.x, d.y))) * fade; }\n"
    "void main() {\n"
    "    float edge = 1.0 - smoothstep(9.0, 30.0, distance(v_fxy, g_cam_pos.xy));\n"
    "    if (edge <= 0.001) discard;\n"
    "    vec2 c = floor(v_fxy); float chk = mod(c.x + c.y, 2.0);\n"
    "    vec3 col = mix(vec3(0.80, 0.81, 0.87), vec3(0.86, 0.87, 0.92), chk);\n"
    "    col = mix(col, vec3(0.62, 0.62, 0.74), 0.7 * line(v_fxy, 0.6));\n"
    "    float r = distance(v_fxy, g_floor.xy);\n"
    "    col *= 1.0 - 0.34 * exp(-r * r / 0.07) - 0.10 * exp(-r * r / 0.5);\n"
    "    frag_color = vec4(col * edge, edge);\n"
    "}\n";
/* the floor colour's place in the frame block carries the shadow's centre */
#include "geom.h"
float ext_ground[2];
static void ext_fill_frame_cb(const GeomScene *sc, const BodyPack *pk, const BodyFrame *fr, const DrawView *v, int w, int h,
                              int ss, int clip, FrameCB *out)
{
    geom_fill_frame_cb(sc, pk, fr, v, w, h, ss, clip, out);
    out->floor[0] = ext_ground[0]; out->floor[1] = ext_ground[1];
}
#define geom_fill_frame_cb ext_fill_frame_cb
#include "draw_gl.c"
