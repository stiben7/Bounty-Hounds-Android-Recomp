/* Right-stick camera. Hooks the game's kxnCameraAgent update (vtable slot 1,
   0x088d9468) and orbits its follow camera around the player.

   The agent is a follow camera with no heading value of its own. It keeps:
     0x500 eye, 0x50c look direction, 0x520 / 0x52c target points (state,
           carried from frame to frame)
     0x3e0 output camera (eye, direction, projection), copied to 0x300 and
           0x220 and turned into matrices when bit 0x04000000 of the pending
           flags (+20) is set at the start of an update
   It only rebuilds the output while the player moves, so the hook rotates
   both the state and the output, then asks for a rebuild.

   The same agent serves the hub (your room and the city) and missions. The
   manual camera (stick, and no automatic swing behind the player) works only
   outside the hub, whose levels are named "*qs_*.kxn"
   (g_hle_level, tracked by the file layer). */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <unistd.h>
#include "recomp.h"
#include "hle.h"
#include "gpu/gpu.h"

extern char g_hle_level[64];
static int cam_allowed(void) { return g_hle_level[0] && !strstr(g_hle_level, "qs_"); }

#define CAM_AGENT_UPDATE 0x088d9468u
#define CAM_SIZE 0x600
#define CAM_REBUILD 0x04000000u
#define CAM_DEG_PER_FRAME 2.5f      /* full stick: 150 degrees a second */
#define CAM_DEADZONE 0.2f
#define CAM_TILT_PER_FRAME 1.5f     /* full stick: 90 degrees a second */
#define CAM_PITCH_MIN -70.0f        /* looking down, degrees */
#define CAM_PITCH_MAX 25.0f         /* looking up */

extern void f_088d9468(Ctx *c);

/* The point the camera orbits: a point above the player, smoothed. The game's
   own look-at point (0x520) is not used: when an enemy explodes the game moves
   it onto the enemy and shakes it. The followed object (0x558) holds the
   player's feet position at +0xE20; the look-at height above the feet comes
   from the game while nothing is going on (its look-at point near the player). */
#define CAM_PIVOT_SMOOTH 0.3f        /* share of the way to the player per update */
static float g_pv[3], g_pv_h = 15.8f;
static int g_pv_ok;
static uint32_t g_pv_self;

static int player_pos(uint32_t self, float *p) {
    uint32_t o = MEM_R32(self + 0x558);
    if (o < 0x08800000u || o >= 0x0A000000u - 0x1000) return 0;
    memcpy(p, MEM_PTR(o + 0xe20), 12);
    return p[0] == p[0] && p[1] == p[1] && p[2] == p[2];
}

/* once per update, before the stick and the hold use it */
static void cam_pivot_step(uint32_t self) {
    float p[3];
    const float *t = (const float *)MEM_PTR(self) + 0x520 / 4;
    if (!player_pos(self, p)) { memcpy(g_pv, t, 12); g_pv_ok = 0; return; }
    float dx = t[0] - p[0], dz = t[2] - p[2], dy = t[1] - p[1];
    if (dx * dx + dz * dz < 4.0f * 4.0f && dy > 5.0f && dy < 40.0f) g_pv_h += (dy - g_pv_h) * 0.05f;
    float want[3] = {p[0], p[1] + g_pv_h, p[2]};
    float ex = want[0] - g_pv[0], ey = want[1] - g_pv[1], ez = want[2] - g_pv[2];
    if (!g_pv_ok || g_pv_self != self || ex * ex + ey * ey + ez * ez > 100.0f * 100.0f) {
        memcpy(g_pv, want, 12);           /* first frame, or a jump: no glide */
        g_pv_ok = 1; g_pv_self = self;
        return;
    }
    g_pv[0] += ex * CAM_PIVOT_SMOOTH; g_pv[1] += ey * CAM_PIVOT_SMOOTH; g_pv[2] += ez * CAM_PIVOT_SMOOTH;
}

static void cam_pivot(uint32_t self, float *out) {
    (void)self;
    memcpy(out, g_pv, 12);
}

static void rot_xz(float *p, const float *pivot, float c, float s) {
    float px = pivot ? pivot[0] : 0, pz = pivot ? pivot[2] : 0;
    float x = p[0] - px, z = p[2] - pz;
    p[0] = px + c * x - s * z;
    p[2] = pz + s * x + c * z;
}

static void cam_orbit(uint32_t self, float deg) {
    float c = cosf(deg * 0.0174533f), s = sinf(deg * 0.0174533f);
    float *b = (float *)MEM_PTR(self), t[3];
    cam_pivot(self, t);
    rot_xz(b + 0x500 / 4, t, c, s);
    rot_xz(b + 0x50c / 4, 0, c, s);
    rot_xz(b + 0x52c / 4, t, c, s);
    rot_xz(b + 0x3e0 / 4, t, c, s);
    rot_xz(b + 0x3ec / 4, 0, c, s);
    MEM_W32(self + 20, MEM_R32(self + 20) | CAM_REBUILD);
}

/* rotate v about the unit axis k (Rodrigues) */
static void rot_axis(float *v, const float *k, float c, float s) {
    float kv = k[0] * v[0] + k[1] * v[1] + k[2] * v[2];
    float x = k[1] * v[2] - k[2] * v[1], y = k[2] * v[0] - k[0] * v[2], z = k[0] * v[1] - k[1] * v[0];
    float r[3] = {v[0] * c + x * s + k[0] * kv * (1 - c), v[1] * c + y * s + k[1] * kv * (1 - c), v[2] * c + z * s + k[2] * kv * (1 - c)};
    memcpy(v, r, sizeof r);
}
static void rot_axis_about(float *p, const float *pivot, const float *k, float c, float s) {
    float v[3] = {p[0] - pivot[0], p[1] - pivot[1], p[2] - pivot[2]};
    rot_axis(v, k, c, s);
    p[0] = pivot[0] + v[0]; p[1] = pivot[1] + v[1]; p[2] = pivot[2] + v[2];
}

/* tilt the camera up (deg > 0) or down about the target, within the pitch limits */
static void cam_tilt(uint32_t self, float deg) {
    float *b = (float *)MEM_PTR(self), *d = b + 0x50c / 4;
    float len = sqrtf(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]), h = sqrtf(d[0] * d[0] + d[2] * d[2]);
    if (len < 1e-4f || h < 1e-4f) return;
    float pitch = asinf(d[1] / len) * 57.2958f, want = pitch + deg;
    if (want > CAM_PITCH_MAX) want = CAM_PITCH_MAX;
    if (want < CAM_PITCH_MIN) want = CAM_PITCH_MIN;
    float th = (want - pitch) * 0.0174533f;
    if (fabsf(th) < 1e-6f) return;
    float k[3] = {-d[2] / h, 0, d[0] / h}, c = cosf(th), s = sinf(th);
    float t[3];
    cam_pivot(self, t);
    rot_axis_about(b + 0x500 / 4, t, k, c, s);
    rot_axis(b + 0x50c / 4, k, c, s);
    rot_axis_about(b + 0x52c / 4, t, k, c, s);
    rot_axis_about(b + 0x3e0 / 4, t, k, c, s);
    rot_axis(b + 0x3ec / 4, k, c, s);
    MEM_W32(self + 20, MEM_R32(self + 20) | CAM_REBUILD);
}

static float stick(float v) {
    if (fabsf(v) <= CAM_DEADZONE) return 0;
    return (v - (v > 0 ? CAM_DEADZONE : -CAM_DEADZONE)) / (1 - CAM_DEADZONE);
}

/* After the game's update: undo its follow swing. Keep the look direction the
   camera had before the update (the player's choice), take the game's new
   target (it still tracks the player) and its distance, and put the eye
   behind the target along that direction. */
static void cam_hold(uint32_t self, const float *dir) {
    float *b = (float *)MEM_PTR(self), t[3], *e = b + 0x500 / 4;
    cam_pivot(self, t);
    float len = sqrtf(dir[0] * dir[0] + dir[1] * dir[1] + dir[2] * dir[2]);
    if (len < 1e-4f) return;
    float d[3] = {dir[0] / len, dir[1] / len, dir[2] / len};
    float vx = e[0] - t[0], vy = e[1] - t[1], vz = e[2] - t[2], dist = sqrtf(vx * vx + vy * vy + vz * vz);
    if (dist < 1e-3f) return;
    float ne[3] = {t[0] - d[0] * dist, t[1] - d[1] * dist, t[2] - d[2] * dist};
    memcpy(e, ne, 12);
    memcpy(b + 0x50c / 4, d, 12);
    memcpy(b + 0x3e0 / 4, ne, 12);
    memcpy(b + 0x3ec / 4, d, 12);
    MEM_W32(self + 20, MEM_R32(self + 20) | CAM_REBUILD);
}

/* the player's camera direction, kept here: other game code (the kill camera)
   turns the agent's direction between updates, so it is never read back */
static float g_hd[3];
static uint32_t g_hd_self;
static char g_hd_level[64];

/* View distance: the output camera's far distance (0x420) times the setting.
   The game sets it from its presets; a value that is not the one written here
   last is the game's own, and becomes the new base. */
float g_cam_far_base, g_cam_far_set;   /* the game's far distance, and what it was raised to */
static void cam_far(uint32_t self) {
    float *f = (float *)MEM_PTR(self + 0x420), k = g_gpu_settings.view_dist;
    if (*f != g_cam_far_set) g_cam_far_base = *f;
    if (!(g_cam_far_base > 0)) return;
    float want = g_cam_far_base * (k >= 1 ? k : 1);
    if (*f != want) { *f = want; MEM_W32(self + 20, MEM_R32(self + 20) | CAM_REBUILD); }
    g_cam_far_set = want;
}

int cam_hook(Ctx *c, uint32_t addr) {
    if (addr != CAM_AGENT_UPDATE) return 0;
    uint32_t self = c->r[4];
    float deg = stick(g_hle_input.rx) * CAM_DEG_PER_FRAME, tilt = -stick(g_hle_input.ry) * CAM_TILT_PER_FRAME;
    int manual = cam_allowed();
    float dir[3];
    if (manual) cam_pivot_step(self);
    else g_pv_ok = 0;
    if (manual && g_hd_self == self && !strcmp(g_hd_level, g_hle_level)) {
        const float *ad = (const float *)MEM_PTR(self) + 0x50c / 4;
        float dot = ad[0] * g_hd[0] + ad[1] * g_hd[1] + ad[2] * g_hd[2];
        if (dot < 0.9999f) {
            cam_hold(self, g_hd);
        }
    }
    if (manual) {
        if (deg != 0) cam_orbit(self, deg);
        if (tilt != 0) cam_tilt(self, tilt);
        memcpy(dir, (float *)MEM_PTR(self) + 0x50c / 4, 12);
    }
    f_088d9468(c);
    cam_far(self);
    if (manual) {
        cam_hold(self, dir);
        memcpy(g_hd, (const float *)MEM_PTR(self) + 0x50c / 4, 12);   /* normalised by the hold */
        g_hd_self = self;
        snprintf(g_hd_level, sizeof g_hd_level, "%s", g_hle_level);
    } else g_hd_self = 0;
    return 1;
}

/* once a frame (nothing to do; kept for the display hook) */
void cam_frame(const char *dir) { (void)dir; }
