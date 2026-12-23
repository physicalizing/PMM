/* ext_loco.h: an outside character (the PMM locomotion demo's simulated Geno) drives Robin. */
#ifndef EXT_LOCO_H
#define EXT_LOCO_H
#include "motion.h"
#include "live_app.h"
int motion_ext_bind(Motion *m, const float *bind24x7);
int motion_ext_tick(Motion *m, const float *frame24x7, int cut);
void motion_ext_out(Motion *m, double alpha, BodyFrame *fr);
int ext_app_step(LiveApp *a, double dt, double aspect);
int ext_bind(LiveApp *a, const float *bind);
int ext_tick(LiveApp *a, const float *frame, int cut);
void ext_alpha(double alpha);
void ext_off(void);
void ext_preset(LiveApp *a, int which); /* full, waist, face: from her front; behind */
void ext_js_frame(double dt); /* the page's hook, before each drawn frame */
extern float ext_far;         /* the full view's distance, times Robin's own */
#endif
