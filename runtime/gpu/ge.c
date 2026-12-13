/* PSP GE (graphics engine) command decoder.

   The game's graphics library builds display lists; hle.c walks them
   (JUMP/CALL/RET, stalls, signals) and hands every other command here. This
   file keeps the GE register state and turns PRIM commands into backend
   draws: vertices are decoded, skinned, transformed and lit on the CPU (the
   PSP pushes a few thousand vertices a frame), primitives become triangle
   or line lists, and textures are decoded to RGBA8 and cached by content. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <pthread.h>
#include <stdatomic.h>

#include "../recomp.h"
#include "gpu.h"

/* ------------------------------------------------------------------ state */

static uint32_t R[256];                 /* last value of every command */
static float g_bone[96], g_world[12], g_view[12], g_proj[16], g_tgen[12];
static int g_bone_i, g_world_i, g_view_i, g_proj_i, g_tgen_i;
static uint32_t g_vaddr, g_iaddr;
static uint8_t g_clut[1024];
static uint64_t g_clut_hash;
static uint64_t g_frame_seen = ~0ull;
static FILE *g_dump;
static int g_dump_n, g_draws3d, g_auto_dumped;
/* debug: <dir>/debug_draws holds "first last": only draws in that range are rendered */
static int g_dbg_first, g_dbg_last, g_frame_draws, g_dbg_tick;
static int g_cull_mode;   /* debug: 0 = normal, 1 = flipped, 2 = off */

void ge_flush(void);
static int g_ge_sync;   /* debug: <dir>/ge_sync present = vertex work on the GE thread only */
static uint64_t g_st_xf, g_st_idx;   /* vertices transformed / indices drawn */
/* Targets (colour and depth) of the draws queued since the last flush. A
   texture in VRAM may be one of them; only then must the queue drain before
   bind_texture asks the backend whether it is a live render target. Most
   textures in VRAM are plain images, and draining for each one serialised the
   worker threads. */
#define PEND_MAX 8
static uint32_t g_pend_fb[PEND_MAX], g_pend_zb[PEND_MAX];
static int g_pend_n, g_pend_all;
static void pend_add(uint32_t fb, uint32_t zb) {
    for (int i = 0; i < g_pend_n; i++) if (g_pend_fb[i] == fb && g_pend_zb[i] == zb) return;
    if (g_pend_n == PEND_MAX) { g_pend_all = 1; return; }   /* too many: assume any */
    g_pend_fb[g_pend_n] = fb; g_pend_zb[g_pend_n] = zb; g_pend_n++;
}
/* could a queued draw be writing the target that holds VRAM address va? */
static int pend_hits(uint32_t va) {
    if (g_pend_all) return 1;
    va = (va & 0x001FFFFFu) | 0x04000000u;
    for (int i = 0; i < g_pend_n; i++) {
        uint32_t f = (g_pend_fb[i] & 0x001FFFFFu) | 0x04000000u, z = (g_pend_zb[i] & 0x001FFFFFu) | 0x04000000u;
        if (va - f < 0x88000u || f - va < 0x88000u) return 1;     /* within a 512x272x4 frame either way */
        if (va - z < 0x88000u || z - va < 0x88000u) return 1;
    }
    return 0;
}


void ge_frame_end(const char *dir) {
    char path[600], trig[600];
    if (g_dbg_tick % 30 == 0) {
        snprintf(trig, sizeof trig, "%s/ge_sync", dir);
        g_ge_sync = access(trig, 0) == 0;
        snprintf(trig, sizeof trig, "%s/relief", dir);
        FILE *rf = fopen(trig, "r");
        g_gpu_relief_dbg[0] = g_gpu_relief_dbg[1] = 0;
        if (rf) { if (fscanf(rf, "%f %f", &g_gpu_relief_dbg[0], &g_gpu_relief_dbg[1]) != 2) g_gpu_relief_dbg[0] = 0; fclose(rf); }
        snprintf(trig, sizeof trig, "%s/no_mips", dir);
        g_gpu_no_mips = access(trig, 0) == 0;
        snprintf(trig, sizeof trig, "%s/ao", dir);          /* debug: "radius strength distance" */
        rf = fopen(trig, "r");
        g_gpu_ao_dbg[0] = g_gpu_ao_dbg[1] = g_gpu_ao_dbg[2] = 0;
        if (rf) { if (fscanf(rf, "%f %f %f", &g_gpu_ao_dbg[0], &g_gpu_ao_dbg[1], &g_gpu_ao_dbg[2]) != 3) g_gpu_ao_dbg[0] = 0; fclose(rf); }
    }
    if (g_dump) { fclose(g_dump); g_dump = 0; fprintf(stderr, "[ge] frame dump written (%d draws)\n", g_dump_n); return; }
    int n3d = g_draws3d;
    g_draws3d = 0;
    g_frame_draws = 0;
    if ((g_dbg_tick + 1) % 300 == 0) {
        fprintf(stderr, "[ge] per frame: %llu verts transformed, %llu indices, %d 3d draws\n",
                (unsigned long long)(g_st_xf / 300), (unsigned long long)(g_st_idx / 300), n3d);
        g_st_xf = g_st_idx = 0;
    }
    if (++g_dbg_tick % 30 == 0) {
        char dp[600];
        snprintf(dp, sizeof dp, "%s/debug_draws", dir);
        FILE *df = fopen(dp, "r");
        int a = 0, b = 0;
        unsigned rt = 0;
        int var = 1;
        if (df) { if (fscanf(df, "%d %d %x %d", &a, &b, &rt, &var) < 2) a = b = 0; fclose(df); }
        { extern int g_vfpu_variant; g_vfpu_variant = var & 1; }
        g_cull_mode = (var >> 1) & 3;
        g_dbg_first = a; g_dbg_last = b;
        g_gpu_debug_rt = rt;
    }
    snprintf(trig, sizeof trig, "%s/dump_frame", dir);
    if (access(trig, 0) == 0) remove(trig);
    else if (n3d >= 30 && g_auto_dumped < 2) g_auto_dumped++;     /* first 3D scenes dump themselves */
    else return;
    snprintf(path, sizeof path, "%s/frame%d.txt", dir, g_auto_dumped);
    g_dump = fopen(path, "w");
    g_dump_n = 0;
}

GpuSettings g_gpu_settings = {4.0f, 0, 1, 1, 4, 0, 1, 0, 0, 0, 1.0f};

static float f24(uint32_t v) { uint32_t u = v << 8; float f; memcpy(&f, &u, 4); return f; }

void ge_reset(void) {
    memset(R, 0, sizeof R);
    for (int i = 0; i < 12; i++) g_world[i] = g_view[i] = g_tgen[i] = 0;
    g_world[0] = g_world[4] = g_world[8] = 1;
    g_view[0] = g_view[4] = g_view[8] = 1;
    memset(g_proj, 0, sizeof g_proj);
    g_proj[0] = g_proj[5] = g_proj[10] = g_proj[15] = 1;
}

static uint64_t hash_bytes(const uint8_t *p, size_t n, uint64_t h) {
    h ^= 0x9E3779B97F4A7C15ull + n;
    size_t i = 0;
    /* four independent lanes: the multiplies overlap instead of waiting on each other */
    uint64_t l0 = h, l1 = h ^ 0x632BE59BD9B4E019ull, l2 = h ^ 0x85EBCA77C2B2AE63ull, l3 = h ^ 0xC2B2AE3D27D4EB4Full;
    for (; i + 32 <= n; i += 32) {
        uint64_t w[4];
        memcpy(w, p + i, 32);
        l0 = (l0 ^ w[0]) * 0x100000001B3ull; l0 ^= l0 >> 29;
        l1 = (l1 ^ w[1]) * 0x100000001B3ull; l1 ^= l1 >> 29;
        l2 = (l2 ^ w[2]) * 0x100000001B3ull; l2 ^= l2 >> 29;
        l3 = (l3 ^ w[3]) * 0x100000001B3ull; l3 ^= l3 >> 29;
    }
    h = l0 ^ (l1 * 0x9E3779B97F4A7C15ull) ^ (l2 * 0xC2B2AE3D27D4EB4Full) ^ (l3 * 0x165667B19E3779F9ull);
    for (; i + 8 <= n; i += 8) {
        uint64_t w;
        memcpy(&w, p + i, 8);
        h = (h ^ w) * 0x100000001B3ull;
        h ^= h >> 29;
    }
    for (; i < n; i++) h = (h ^ p[i]) * 0x100000001B3ull;
    return h ^ (h >> 32);
}

static uint32_t vram_or_ram(uint32_t a) { return a & 0x0FFFFFFFu; }

/* ---------------------------------------------------------- vertex decode */

typedef struct {
    float pos[3], nrm[3], uv[2], col[4];
    float w[8];
    int has_col;
} DVert;

typedef struct {
    int tc, col, nrm, pos, wt, idx, nw, nmorph, through;
    int o_w, o_tc, o_col, o_nrm, o_pos, size;
} VFmt;

static int align_up(int v, int a) { return (v + a - 1) & ~(a - 1); }

static void vfmt_decode(uint32_t vt, VFmt *f) {
    static const int tcsz[4] = {0, 1, 2, 4}, colsz[8] = {0, 0, 0, 0, 2, 2, 2, 4};
    static const int nsz[4] = {0, 1, 2, 4}, psz[4] = {0, 1, 2, 4}, wsz[4] = {0, 1, 2, 4};
    f->tc = vt & 3; f->col = (vt >> 2) & 7; f->nrm = (vt >> 5) & 3; f->pos = (vt >> 7) & 3;
    f->wt = (vt >> 9) & 3; f->idx = (vt >> 11) & 3; f->nw = ((vt >> 14) & 7) + 1;
    f->nmorph = ((vt >> 18) & 7) + 1; f->through = (vt >> 23) & 1;
    int o = 0, maxa = 1;
    if (f->wt) { o = align_up(o, wsz[f->wt]); f->o_w = o; o += wsz[f->wt] * f->nw; if (wsz[f->wt] > maxa) maxa = wsz[f->wt]; }
    if (f->tc) { o = align_up(o, tcsz[f->tc]); f->o_tc = o; o += tcsz[f->tc] * 2; if (tcsz[f->tc] > maxa) maxa = tcsz[f->tc]; }
    if (f->col) { o = align_up(o, colsz[f->col]); f->o_col = o; o += colsz[f->col]; if (colsz[f->col] > maxa) maxa = colsz[f->col]; }
    if (f->nrm) { o = align_up(o, nsz[f->nrm]); f->o_nrm = o; o += nsz[f->nrm] * 3; if (nsz[f->nrm] > maxa) maxa = nsz[f->nrm]; }
    if (f->pos) { o = align_up(o, psz[f->pos]); f->o_pos = o; o += psz[f->pos] * 3; if (psz[f->pos] > maxa) maxa = psz[f->pos]; }
    f->size = align_up(o, maxa);
}

static float rd_comp(uint32_t a, int kind, int is_signed, float norm8, float norm16, int raw) {
    switch (kind) {
    case 1: { uint8_t b = MEM_R8(a); float v = is_signed ? (float)(int8_t)b : (float)b; return raw ? v : v / norm8; }
    case 2: { uint16_t h = MEM_R16(a); float v = is_signed ? (float)(int16_t)h : (float)h; return raw ? v : v / norm16; }
    case 3: { uint32_t u = MEM_R32(a); float v; memcpy(&v, &u, 4); return v; }
    }
    return 0;
}

static void rd_color(uint32_t a, int kind, float out[4]) {
    uint32_t c;
    switch (kind) {
    case 4: c = MEM_R16(a);
        out[0] = ((c & 31) * 255 / 31) / 255.0f; out[1] = (((c >> 5) & 63) * 255 / 63) / 255.0f;
        out[2] = (((c >> 11) & 31) * 255 / 31) / 255.0f; out[3] = 1; break;
    case 5: c = MEM_R16(a);
        out[0] = (c & 31) / 31.0f; out[1] = ((c >> 5) & 31) / 31.0f; out[2] = ((c >> 10) & 31) / 31.0f;
        out[3] = (c >> 15) ? 1.0f : 0.0f; break;
    case 6: c = MEM_R16(a);
        out[0] = (c & 15) / 15.0f; out[1] = ((c >> 4) & 15) / 15.0f; out[2] = ((c >> 8) & 15) / 15.0f;
        out[3] = ((c >> 12) & 15) / 15.0f; break;
    case 7: c = MEM_R32(a);
        out[0] = (c & 255) / 255.0f; out[1] = ((c >> 8) & 255) / 255.0f; out[2] = ((c >> 16) & 255) / 255.0f;
        out[3] = (c >> 24) / 255.0f; break;
    default: out[0] = out[1] = out[2] = out[3] = 1; break;
    }
}

/* one vertex (all morph targets blended) */
static void decode_vertex(const uint32_t *R, const VFmt *f, uint32_t base, DVert *d) {
    memset(d, 0, sizeof *d);
    d->has_col = f->col >= 4;
    for (int m = 0; m < f->nmorph; m++) {
        uint32_t a = base + (uint32_t)(m * f->size);
        float mw = f->nmorph > 1 ? f24(R[0x2C + m]) : 1.0f;
        int raw = f->through;
        if (m == 0 && f->wt) {
            int sz = f->wt == 3 ? 4 : f->wt;
            for (int i = 0; i < f->nw && i < 8; i++)
                d->w[i] = rd_comp(a + (uint32_t)(f->o_w + i * sz), f->wt, 0, 128.0f, 32768.0f, 0);
        }
        if (f->tc) {
            int sz = f->tc == 3 ? 4 : f->tc;
            for (int i = 0; i < 2; i++) d->uv[i] += mw * rd_comp(a + (uint32_t)(f->o_tc + i * sz), f->tc, 0, 128.0f, 32768.0f, raw);
        }
        if (f->col >= 4) {
            float c[4];
            rd_color(a + (uint32_t)f->o_col, f->col, c);
            for (int i = 0; i < 4; i++) d->col[i] += mw * c[i];
        }
        if (f->nrm) {
            int sz = f->nrm == 3 ? 4 : f->nrm;
            for (int i = 0; i < 3; i++) d->nrm[i] += mw * rd_comp(a + (uint32_t)(f->o_nrm + i * sz), f->nrm, 1, 127.0f, 32767.0f, 0);
        }
        if (f->pos) {
            int sz = f->pos == 3 ? 4 : f->pos;
            for (int i = 0; i < 3; i++) {
                /* through mode: s16 x/y are screen pixels, z is unsigned depth */
                int is_signed = !(f->through && i == 2);
                d->pos[i] += mw * rd_comp(a + (uint32_t)(f->o_pos + i * sz), f->pos, is_signed, 128.0f, 32768.0f, raw);
            }
        }
    }
    if (!d->has_col) { d->col[0] = d->col[1] = d->col[2] = d->col[3] = 1; }
}

/* ------------------------------------------------------------- transforms */

static void m43_point(const float *m, const float *v, float *o) {
    o[0] = m[0] * v[0] + m[3] * v[1] + m[6] * v[2] + m[9];
    o[1] = m[1] * v[0] + m[4] * v[1] + m[7] * v[2] + m[10];
    o[2] = m[2] * v[0] + m[5] * v[1] + m[8] * v[2] + m[11];
}
static void m43_dir(const float *m, const float *v, float *o) {
    o[0] = m[0] * v[0] + m[3] * v[1] + m[6] * v[2];
    o[1] = m[1] * v[0] + m[4] * v[1] + m[7] * v[2];
    o[2] = m[2] * v[0] + m[5] * v[1] + m[8] * v[2];
}
static void m44_point(const float *m, const float *v, float *o) {
    for (int i = 0; i < 4; i++) o[i] = m[i] * v[0] + m[4 + i] * v[1] + m[8 + i] * v[2] + m[12 + i];
}
static float dot3(const float *a, const float *b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
static void norm3(float *v) {
    float l = sqrtf(dot3(v, v));
    if (l > 1e-12f) { v[0] /= l; v[1] /= l; v[2] /= l; }
}
static void rgb24(uint32_t v, float *o) { o[0] = (v & 255) / 255.0f; o[1] = ((v >> 8) & 255) / 255.0f; o[2] = ((v >> 16) & 255) / 255.0f; }
static float clamp01(float v) { return v < 0 ? 0 : (v > 1 ? 1 : v); }
static uint32_t pack(const float *c) {
    return (uint32_t)(clamp01(c[0]) * 255.0f + 0.5f) | (uint32_t)(clamp01(c[1]) * 255.0f + 0.5f) << 8 |
           (uint32_t)(clamp01(c[2]) * 255.0f + 0.5f) << 16 | (uint32_t)(clamp01(c[3]) * 255.0f + 0.5f) << 24;
}

/* PSP fixed-function lighting, in world space, viewer along +z.
   Register state is decoded once per draw (light_setup), not per vertex. */
typedef struct {
    int on, comp, type;
    float L[3];                     /* directional: normalised direction */
    float pos[3], k[3];             /* point / spot: position, attenuation */
    float sd[3], cut, sexp;         /* spot: normalised direction, cutoff, exponent */
    float la[3], ld[3], ls[3];
} LightC;
typedef struct {
    int cmat, flip, sep, any;
    float mamb[4], mdif[4], mspe[4], emis[3], alamb[4], spow;
    LightC l[4];
    /* viewport, folded: clip.x = ax * w + bx * x, ... */
    float ax, bx, ay, by, az, bz;
    float uvs[4], fog[2];
    int need_world;
    float wv[12];                   /* view * world, for draws without lighting */
} XS;
static XS X;

/* everything the vertex work of one draw reads, so it can run on a worker */
typedef struct Job {
    VFmt f;
    int type, count, lo, hi, tw, th, stride, topo, cull_mode, skip, n;
    uint32_t vaddr;
    uint16_t *idx;
    GpuVertex *out;
    XS x;
    uint32_t R[256];
    float bone[96], world[12], view[12], proj[16], tgen[12];
    GpuDraw dr;
    _Atomic int done;
} Job;

static void light_setup(void) {
    X.cmat = R[0x53];
    rgb24(R[0x55], X.mamb); X.mamb[3] = (R[0x58] & 255) / 255.0f;
    rgb24(R[0x56], X.mdif); X.mdif[3] = 1;
    rgb24(R[0x57], X.mspe); X.mspe[3] = 1;
    rgb24(R[0x54], X.emis);
    rgb24(R[0x5C], X.alamb); X.alamb[3] = (R[0x5D] & 255) / 255.0f;
    X.flip = R[0x51] & 1;
    X.sep = R[0x5E] & 1;
    X.spow = f24(R[0x5B]);
    X.any = 0;
    for (int l = 0; l < 4; l++) {
        LightC *c = &X.l[l];
        c->on = R[0x18 + l] & 1;
        if (!c->on) continue;
        X.any = 1;
        uint32_t lt = R[0x5F + l];
        c->comp = lt & 3; c->type = (lt >> 8) & 3;
        c->pos[0] = f24(R[0x63 + 3 * l]); c->pos[1] = f24(R[0x64 + 3 * l]); c->pos[2] = f24(R[0x65 + 3 * l]);
        memcpy(c->L, c->pos, sizeof c->L); norm3(c->L);
        c->k[0] = f24(R[0x7B + 3 * l]); c->k[1] = f24(R[0x7C + 3 * l]); c->k[2] = f24(R[0x7D + 3 * l]);
        c->sd[0] = f24(R[0x6F + 3 * l]); c->sd[1] = f24(R[0x70 + 3 * l]); c->sd[2] = f24(R[0x71 + 3 * l]);
        norm3(c->sd);
        c->cut = f24(R[0x8B + l]); c->sexp = f24(R[0x87 + l]);
        rgb24(R[0x8F + 3 * l], c->la); rgb24(R[0x90 + 3 * l], c->ld); rgb24(R[0x91 + 3 * l], c->ls);
    }
}

static float pow_spec(float b, float e) { return e == 1.0f ? b : powf(b, e); }

static void light_vertex(const XS *Xp, const DVert *d, const float *wpos, float *nrm, float *c0, float *c1) {
    const float *mamb = Xp->mamb, *mdif = Xp->mdif, *mspe = Xp->mspe;
    if (d->has_col) {
        if (Xp->cmat & 1) mamb = d->col;
        if (Xp->cmat & 2) mdif = d->col;
        if (Xp->cmat & 4) mspe = d->col;
    }
    for (int i = 0; i < 3; i++) { c0[i] = Xp->emis[i] + Xp->alamb[i] * mamb[i]; c1[i] = 0; }
    c0[3] = mamb[3] * Xp->alamb[3];
    c1[3] = 1;
    if (Xp->flip) { nrm[0] = -nrm[0]; nrm[1] = -nrm[1]; nrm[2] = -nrm[2]; }
    for (int l = 0; l < 4; l++) {
        const LightC *c = &Xp->l[l];
        if (!c->on) continue;
        float L[3], att = 1;
        if (c->type == 0) memcpy(L, c->L, sizeof L);
        else {
            for (int i = 0; i < 3; i++) L[i] = c->pos[i] - wpos[i];
            float dist = sqrtf(dot3(L, L));
            if (dist > 1e-6f) { float r = 1.0f / dist; L[0] *= r; L[1] *= r; L[2] *= r; }
            float den = c->k[0] + c->k[1] * dist + c->k[2] * dist * dist;
            att = den > 1e-6f ? 1.0f / den : 1.0f;
            if (att > 1) att = 1;
            if (c->type == 2) {
                float cs = -dot3(L, c->sd);
                att = cs >= c->cut ? att * powf(cs > 0 ? cs : 0, c->sexp) : 0;
            }
        }
        float ndl = dot3(nrm, L);
        if (ndl < 0) ndl = 0;
        if (c->comp == 2) ndl = ndl > 0 ? pow_spec(ndl, Xp->spow) : 0;
        for (int i = 0; i < 3; i++) c0[i] += att * (c->la[i] * mamb[i] + c->ld[i] * mdif[i] * ndl);
        if (c->comp == 1 && ndl > 0) {
            float H[3] = {L[0], L[1], L[2] + 1};
            norm3(H);
            float sp = dot3(nrm, H);
            sp = sp > 0 ? pow_spec(sp, Xp->spow) : 0;
            for (int i = 0; i < 3; i++) c1[i] += att * c->ls[i] * mspe[i] * sp;
        }
    }
    if (!Xp->sep) { for (int i = 0; i < 3; i++) { c0[i] += c1[i]; c1[i] = 0; } }
}

/* ------------------------------------------------------------- textures */

static uint32_t tex_addr(int level) { return vram_or_ram(((R[0xA8 + level] & 0x0F0000) << 8) | (R[0xA0 + level] & 0xFFFFFF)); }
static int tex_bufw(int level) { return (int)(R[0xA8 + level] & 0x7FF); }

static const int k_bpp[11] = {16, 16, 16, 32, 4, 8, 16, 32, 4, 8, 8};   /* bits per texel */

static uint32_t clut_color(uint32_t idx) {
    uint32_t cm = R[0xC5];
    int fmt = cm & 3, shift = (cm >> 2) & 31, mask = (cm >> 8) & 255, start = (cm >> 16) & 31;
    idx = ((idx >> shift) & (uint32_t)mask) | (uint32_t)(start << 4);
    float c[4];
    if (fmt == 3) { uint32_t v; memcpy(&v, g_clut + ((idx * 4) & 1023), 4); return v; }
    uint16_t h;
    memcpy(&h, g_clut + ((idx * 2) & 1023), 2);
    switch (fmt) {
    case 0: c[0] = (h & 31) / 31.0f; c[1] = ((h >> 5) & 63) / 63.0f; c[2] = ((h >> 11) & 31) / 31.0f; c[3] = 1; break;
    case 1: c[0] = (h & 31) / 31.0f; c[1] = ((h >> 5) & 31) / 31.0f; c[2] = ((h >> 10) & 31) / 31.0f; c[3] = (float)(h >> 15); break;
    default: c[0] = (h & 15) / 15.0f; c[1] = ((h >> 4) & 15) / 15.0f; c[2] = ((h >> 8) & 15) / 15.0f; c[3] = ((h >> 12) & 15) / 15.0f; break;
    }
    return pack(c);
}

static uint32_t direct_color(uint32_t v, int fmt) {
    float c[4];
    switch (fmt) {
    case 0: c[0] = (v & 31) / 31.0f; c[1] = ((v >> 5) & 63) / 63.0f; c[2] = ((v >> 11) & 31) / 31.0f; c[3] = 1; break;
    case 1: c[0] = (v & 31) / 31.0f; c[1] = ((v >> 5) & 31) / 31.0f; c[2] = ((v >> 10) & 31) / 31.0f; c[3] = (float)((v >> 15) & 1); break;
    case 2: c[0] = (v & 15) / 15.0f; c[1] = ((v >> 4) & 15) / 15.0f; c[2] = ((v >> 8) & 15) / 15.0f; c[3] = ((v >> 12) & 15) / 15.0f; break;
    default: return v;
    }
    return pack(c);
}

static uint32_t g_tex_rgba[512 * 512];
static uint8_t g_tex_lin[512 * 513 * 4 + 64];

/* PSP DXT blocks: 4 index bytes, then the two 565 colors */
static void dxt_block(uint32_t a, int fmt, uint32_t out[16]) {
    uint32_t idx = MEM_R32(a), alpha_a = a + 8;
    uint16_t c0 = MEM_R16(a + 4), c1 = MEM_R16(a + 6);
    if (fmt != 8) { alpha_a = a + 8; idx = MEM_R32(a); c0 = MEM_R16(a + 4); c1 = MEM_R16(a + 6); }
    int r0 = (c0 >> 11) & 31, g0 = (c0 >> 5) & 63, b0 = c0 & 31, r1 = (c1 >> 11) & 31, g1 = (c1 >> 5) & 63, b1 = c1 & 31;
    uint32_t pal[4];
    int R0 = r0 * 255 / 31, G0 = g0 * 255 / 63, B0 = b0 * 255 / 31, R1 = r1 * 255 / 31, G1 = g1 * 255 / 63, B1 = b1 * 255 / 31;
    pal[0] = (uint32_t)(B0 | G0 << 8 | R0 << 16);
    pal[1] = (uint32_t)(B1 | G1 << 8 | R1 << 16);
    if (c0 > c1 || fmt != 8) {
        pal[2] = (uint32_t)(((2 * B0 + B1) / 3) | ((2 * G0 + G1) / 3) << 8 | ((2 * R0 + R1) / 3) << 16);
        pal[3] = (uint32_t)(((B0 + 2 * B1) / 3) | ((G0 + 2 * G1) / 3) << 8 | ((R0 + 2 * R1) / 3) << 16);
    } else {
        pal[2] = (uint32_t)(((B0 + B1) / 2) | ((G0 + G1) / 2) << 8 | ((R0 + R1) / 2) << 16);
        pal[3] = 0;
    }
    for (int i = 0; i < 16; i++) {
        uint32_t c = pal[(idx >> (2 * i)) & 3];
        /* stored B,G,R high-to-low above: swap to R low */
        uint32_t rgba = ((c >> 16) & 255) | (c & 0xFF00) | ((c & 255) << 16);
        uint32_t al = 255;
        if (fmt == 8) al = (c0 <= c1 && ((idx >> (2 * i)) & 3) == 3) ? 0 : 255;
        else if (fmt == 9) { uint16_t row = MEM_R16(alpha_a + (uint32_t)(i / 4) * 2); al = ((row >> (4 * (i & 3))) & 15) * 17; }
        else {
            uint32_t lo = MEM_R32(alpha_a), hi16 = MEM_R16(alpha_a + 4);
            uint8_t a0 = MEM_R8(alpha_a + 6), a1 = MEM_R8(alpha_a + 7);
            uint64_t bits = ((uint64_t)hi16 << 32) | lo;
            int code = (int)((bits >> (3 * i)) & 7);
            if (code == 0) al = a0; else if (code == 1) al = a1;
            else if (a0 > a1) al = (uint32_t)(((8 - code) * a0 + (code - 1) * a1) / 7);
            else al = code == 6 ? 0 : code == 7 ? 255 : (uint32_t)(((6 - code) * a0 + (code - 1) * a1) / 5);
        }
        out[i] = rgba | (al << 24);
    }
}

/* decode level 0 of the bound texture into g_tex_rgba (w*h) */
static void decode_texture(int w, int h) {
    int fmt = R[0xC3] & 15, bufw = tex_bufw(0), swz = R[0xC2] & 1;
    uint32_t a = tex_addr(0);
    static int logged;
    if (logged < 0) {
        logged++;
        fprintf(stderr, "[ge] tex %08x fmt %d %dx%d bufw %d swz %d clut %06x tmode %06x\n", a, fmt, w, h, bufw, swz, R[0xC5], R[0xC2]);
    }
    if (fmt >= 8 && fmt <= 10) {
        int bsz = fmt == 8 ? 8 : 16;
        for (int by = 0; by < h / 4; by++)
            for (int bx = 0; bx < w / 4; bx++) {
                uint32_t px[16];
                dxt_block(a + (uint32_t)((by * (bufw / 4) + bx) * bsz), fmt, px);
                for (int i = 0; i < 16; i++) g_tex_rgba[(by * 4 + i / 4) * w + bx * 4 + (i & 3)] = px[i];
            }
        return;
    }
    if (fmt > 7) { for (int i = 0; i < w * h; i++) g_tex_rgba[i] = 0xFFFF00FFu; return; }
    int bpp = k_bpp[fmt];
    if (bufw <= 0) bufw = w;
    /* rows are bufw texels apart even when the texture is wider: texels past
       the end of a row read into the next one, as on the PSP */
    int stride = bufw * bpp / 8;           /* bytes per row */
    if (swz) stride = (stride + 15) & ~15;
    if (stride > 512 * 4) stride = 512 * 4;
    int rows = h + 1;
    if ((size_t)rows * (size_t)stride > sizeof g_tex_lin) rows = (int)(sizeof g_tex_lin / (size_t)stride);
    /* linearize (unswizzle) into g_tex_lin */
    if (swz) {
        int bw = stride / 16;
        for (int y = 0; y < rows; y++)
            for (int xb = 0; xb < stride && xb < 512 * 4; xb += 16) {
                uint32_t src = a + (uint32_t)(((y / 8) * bw + xb / 16) * 128 + (y % 8) * 16);
                memcpy(g_tex_lin + y * stride + xb, MEM_PTR(src), 16);
            }
    } else {
        for (int y = 0; y < rows; y++) memcpy(g_tex_lin + y * stride, MEM_PTR(a + (uint32_t)(y * stride)), (size_t)stride);
    }
    for (int y = 0; y < h; y++) {
        const uint8_t *row = g_tex_lin + y * stride;
        uint32_t *o = g_tex_rgba + y * w;
        for (int x = 0; x < w; x++) {
            switch (fmt) {
            case 0: case 1: case 2: { uint16_t v; memcpy(&v, row + 2 * x, 2); o[x] = direct_color(v, fmt); break; }
            case 3: memcpy(&o[x], row + 4 * x, 4); break;
            case 4: o[x] = clut_color((row[x / 2] >> ((x & 1) * 4)) & 15); break;
            case 5: o[x] = clut_color(row[x]); break;
            case 6: { uint16_t v; memcpy(&v, row + 2 * x, 2); o[x] = clut_color(v); break; }
            case 7: { uint32_t v; memcpy(&v, row + 4 * x, 4); o[x] = clut_color(v); break; }
            }
        }
    }
}

/* per-frame memo so each texture's data is hashed once a frame */
typedef struct { uint64_t params, key, dkey, frame; } TexMemo;
static uint64_t g_tex_dkey;            /* last texture_key: hash of the pixel data alone, palette excluded */
static TexMemo g_memo[1024];

static uint64_t texture_key(int w, int h) {
    int fmt = R[0xC3] & 15, bufw = tex_bufw(0);
    uint32_t a = tex_addr(0);
    uint64_t params = ((uint64_t)a << 32) ^ ((uint64_t)fmt << 28) ^ ((uint64_t)w << 16) ^ ((uint64_t)h << 4) ^
                      ((uint64_t)bufw << 40) ^ (R[0xC2] & 1);
    uint64_t pal = fmt >= 4 && fmt <= 7 ? g_clut_hash * 31 + R[0xC5] : 0;
    uint64_t data_params = params;
    params ^= pal;
    uint64_t frame = gpu_frame();
    TexMemo *m = &g_memo[(params ^ (params >> 17)) & 1023];
    if (m->params == params && m->frame == frame) { g_tex_dkey = m->dkey; return m->key; }
    int bpp = fmt <= 10 ? k_bpp[fmt] : 32;
    if (bufw < w) bufw = w;
    size_t bytes = (size_t)bufw * (size_t)h * (size_t)bpp / 8;
    if (bytes > 4u << 20) bytes = 4u << 20;
    uint64_t dkey = hash_bytes(MEM_PTR(a), bytes, data_params);
    uint64_t key = dkey ^ (pal * 0x9E3779B97F4A7C15ull);
    m->params = params; m->key = key; m->dkey = dkey; m->frame = frame;
    g_tex_dkey = dkey;
    return key;
}

/* ---------------------------------------------------------------- prims */


static int fb_stride(void) { int s = (int)(R[0x9D] & 0x7FF); return s ? s : 512; }

/* scale and translate clip space so the PSP viewport lands where it should
   inside a render target of fb_stride x GPU_RT_H PSP pixels */
static void xf_setup(void) {
    float W = (float)fb_stride(), H = (float)GPU_RT_H;
    float sx = f24(R[0x42]), sy = f24(R[0x43]), sz = f24(R[0x44]);
    float cx = f24(R[0x45]), cy = f24(R[0x46]), cz = f24(R[0x47]);
    float ox = (float)(R[0x4C] & 0xFFFF) / 16.0f, oy = (float)(R[0x4D] & 0xFFFF) / 16.0f;
    X.ax = 2.0f * (cx - ox) / W - 1.0f; X.bx = 2.0f * sx / W;
    X.ay = 2.0f * (cy - oy) / H - 1.0f; X.by = 2.0f * sy / H;
    X.az = cz / 65535.0f; X.bz = sz / 65535.0f;
    X.uvs[0] = f24(R[0x48]); X.uvs[1] = f24(R[0x49]); X.uvs[2] = f24(R[0x4A]); X.uvs[3] = f24(R[0x4B]);
    X.fog[0] = f24(R[0xCD]); X.fog[1] = f24(R[0xCE]);
    /* longer view distance: the fog starts and ends that much farther away too
       (fog = (z + end) * scale, view-space z) */
    if (g_gpu_settings.view_dist > 1 && X.fog[1] != 0) { X.fog[0] *= g_gpu_settings.view_dist; X.fog[1] /= g_gpu_settings.view_dist; }
    if (R[0x17] & 1) light_setup();
    X.need_world = (R[0x17] & 1) || (R[0xC0] & 3) == 2;
    if (!X.need_world) {
        /* columns: x, y, z axes then translation (m43 layout) */
        for (int c = 0; c < 3; c++) m43_dir(g_view, g_world + 3 * c, X.wv + 3 * c);
        m43_point(g_view, g_world + 9, X.wv + 9);
    }
}

static void to_target(const uint32_t *R, float *clip, int through, const float *spos) {
    float W = (float)((R[0x9D] & 0x7FF) ? (int)(R[0x9D] & 0x7FF) : 512), H = (float)GPU_RT_H;
    if (through) {
        clip[0] = 2.0f * spos[0] / W - 1.0f;
        clip[1] = 2.0f * spos[1] / H - 1.0f;
        clip[2] = spos[2] / 65535.0f;
        clip[3] = 1.0f;
        return;
    }
    float sx = f24(R[0x42]), sy = f24(R[0x43]), sz = f24(R[0x44]);
    float cx = f24(R[0x45]), cy = f24(R[0x46]), cz = f24(R[0x47]);
    float ox = (float)(R[0x4C] & 0xFFFF) / 16.0f, oy = (float)(R[0x4D] & 0xFFFF) / 16.0f;
    float x = clip[0], y = clip[1], z = clip[2], w = clip[3];
    clip[0] = (2.0f * (cx - ox) / W - 1.0f) * w + (2.0f * sx / W) * x;
    clip[1] = (2.0f * (cy - oy) / H - 1.0f) * w + (2.0f * sy / H) * y;
    clip[2] = (cz * w + sz * z) / 65535.0f;
}

static void transform(const Job *J, const VFmt *f, const DVert *d, GpuVertex *o, int tw, int th) {
    const uint32_t *R = J->R;
    const float *g_bone = J->bone, *g_world = J->world, *g_view = J->view, *g_proj = J->proj, *g_tgen = J->tgen;
    const XS *Xp = &J->x;
    float c0[4], c1[4] = {0, 0, 0, 0};
    memcpy(c0, d->col, sizeof c0);
    if (!d->has_col) {               /* material ambient stands in for vertex color */
        rgb24(R[0x55], c0);
        c0[3] = (R[0x58] & 255) / 255.0f;
    }
    float uv[2] = {d->uv[0], d->uv[1]};
    o->fog = 1.0f;
    if (f->through) {
        float clip[4];
        to_target(R, clip, 1, d->pos);
        o->x = clip[0]; o->y = clip[1]; o->z = clip[2]; o->w = clip[3];
        o->u = tw ? uv[0] / (float)tw : 0;
        o->v = th ? uv[1] / (float)th : 0;
        o->vx = o->vy = o->vz = 0;
    } else {
        float p[3], n[3] = {0, 0, 1};
        memcpy(p, d->pos, sizeof p);
        if (f->nrm) memcpy(n, d->nrm, sizeof n);
        if (f->wt) {                 /* skinning: blend the bone matrices, then transform once */
            float b[12] = {0};
            for (int i = 0; i < f->nw; i++) {
                float w = d->w[i];
                if (w == 0) continue;
                const float *m = g_bone + 12 * i;
                for (int k = 0; k < 12; k++) b[k] += w * m[k];
            }
            float t[3];
            m43_point(b, p, t); memcpy(p, t, sizeof p);
            m43_dir(b, n, t); memcpy(n, t, sizeof n);
        }
        float wp[3], wn[3] = {0, 0, 1}, vp[3], clip[4];
        if (Xp->need_world) {          /* lighting / environment mapping work in world space */
            m43_point(g_world, p, wp);
            m43_dir(g_world, n, wn);
            norm3(wn);
            m43_point(g_view, wp, vp);
        } else m43_point(Xp->wv, p, vp);
        o->vx = vp[0]; o->vy = vp[1]; o->vz = vp[2];
        float v4[3] = {vp[0], vp[1], vp[2]};
        m44_point(g_proj, v4, clip);
        if (R[0x17] & 1) light_vertex(Xp, d, wp, wn, c0, c1);
        if ((R[0x1F] & 1)) o->fog = (vp[2] + Xp->fog[0]) * Xp->fog[1];
        float w = clip[3];
        o->x = Xp->ax * w + Xp->bx * clip[0];
        o->y = Xp->ay * w + Xp->by * clip[1];
        o->z = Xp->az * w + Xp->bz * clip[2];
        o->w = w;
        int tmap = R[0xC0] & 3;
        if (tmap == 0) {
            o->u = uv[0] * Xp->uvs[0] + Xp->uvs[2];
            o->v = uv[1] * Xp->uvs[1] + Xp->uvs[3];
        } else if (tmap == 1) {
            int src = (R[0xC0] >> 8) & 3;
            float s[3], t[3];
            if (src == 0) memcpy(s, p, sizeof s);
            else if (src == 1) { s[0] = uv[0]; s[1] = uv[1]; s[2] = 0; }
            else { memcpy(s, n, sizeof s); if (src == 2) norm3(s); }
            m43_point(g_tgen, s, t);
            float z = fabsf(t[2]) > 1e-6f ? t[2] : 1.0f;
            o->u = t[0] / z; o->v = t[1] / z;
        } else {                       /* environment map from two light directions */
            int l0 = R[0xC1] & 3, l1 = (R[0xC1] >> 8) & 3;
            float a[3] = {f24(R[0x63 + 3 * l0]), f24(R[0x64 + 3 * l0]), f24(R[0x65 + 3 * l0])};
            float b[3] = {f24(R[0x63 + 3 * l1]), f24(R[0x64 + 3 * l1]), f24(R[0x65 + 3 * l1])};
            norm3(a); norm3(b);
            o->u = (dot3(wn, a) + 1.0f) * 0.5f;
            o->v = (dot3(wn, b) + 1.0f) * 0.5f;
        }
    }
    o->c0 = pack(c0);
    o->c1 = pack(c1);
}

static void fill_state(GpuDraw *dr, int topology) {
    memset(dr, 0, sizeof *dr);
    dr->fb_addr = vram_or_ram(0x04000000u | (R[0x9C] & 0xFFFFFF) | ((R[0x9D] & 0xFF0000) << 8)) | 0x04000000u;
    dr->fb_stride = (uint32_t)fb_stride();
    dr->fb_format = R[0xD2] & 3;
    dr->topology = topology;
    dr->zb_addr = (R[0x9E] & 0xFFFFFF) | 0x04000000u;
    int clear = R[0xD3] & 1;
    dr->scissor[0] = (int)(R[0xD4] & 0x3FF); dr->scissor[1] = (int)((R[0xD4] >> 10) & 0x3FF);
    dr->scissor[2] = (int)(R[0xD5] & 0x3FF); dr->scissor[3] = (int)((R[0xD5] >> 10) & 0x3FF);
    if (clear) {
        uint32_t cm = R[0xD3];
        dr->color_mask = (uint8_t)(((cm >> 8) & 1 ? 7 : 0) | ((cm >> 9) & 1 ? 8 : 0));
        dr->depth_test = 1; dr->depth_func = 1; dr->depth_write = (cm >> 10) & 1;
        dr->flags = GF_CLEAR;
        return;
    }
    uint32_t pm = R[0xE8], pa = R[0xE9];
    dr->color_mask = (uint8_t)(((pm & 0xFF) != 0xFF ? 1 : 0) | (((pm >> 8) & 0xFF) != 0xFF ? 2 : 0) |
                               (((pm >> 16) & 0xFF) != 0xFF ? 4 : 0) | ((pa & 0xFF) != 0xFF ? 8 : 0));
    /* framebuffer alpha is the PSP's stencil: drawing changes it only through
       stencil ops, so with the stencil test off it keeps its value */
    if (!(R[0x24] & 1)) dr->color_mask &= 7;
    if (R[0x21] & 1) {
        dr->blend = 1;
        dr->blend_src = R[0xDF] & 15; dr->blend_dst = (R[0xDF] >> 4) & 15; dr->blend_op = (R[0xDF] >> 8) & 7;
        dr->blend_fixa = R[0xE0] & 0xFFFFFF; dr->blend_fixb = R[0xE1] & 0xFFFFFF;
    }
    if (R[0x23] & 1) { dr->depth_test = 1; dr->depth_func = R[0xDE] & 7; }
    dr->depth_write = dr->depth_test && !(R[0xE7] & 1);
    uint32_t f = 0;
    if (R[0x22] & 1) {
        f |= GF_ATEST | GF_AFUNC(R[0xDB] & 7);
        dr->aref = (float)((R[0xDB] >> 8) & 255);
        dr->amask = (float)((R[0xDB] >> 16) & 255);
    }
    if ((R[0x1F] & 1) && !((R[0x12] >> 23) & 1) && !g_gpu_settings.no_fog) {
        f |= GF_FOG;
        float fc[3];
        rgb24(R[0xCF], fc);
        dr->fogcolor[0] = fc[0]; dr->fogcolor[1] = fc[1]; dr->fogcolor[2] = fc[2]; dr->fogcolor[3] = 1;
    }
    if (R[0x1E] & 1) {
        f |= GF_TEX | GF_TFUNC(R[0xC9] & 7);
        if ((R[0xC9] >> 8) & 1) f |= GF_TEXALPHA;
        if ((R[0xC9] >> 16) & 1) f |= GF_DOUBLE;
        float ec[3];
        rgb24(R[0xCA], ec);
        dr->texenv[0] = ec[0]; dr->texenv[1] = ec[1]; dr->texenv[2] = ec[2]; dr->texenv[3] = 1;
    }
    dr->flags = f;
}

static void bind_texture(GpuDraw *dr, int *tw, int *th) {
    *tw = *th = 0;
    if (!(R[0x1E] & 1) || (R[0xD3] & 1)) { dr->flags &= ~(uint32_t)GF_TEX; return; }
    int w = 1 << (R[0xB8] & 15), h = 1 << ((R[0xB8] >> 8) & 15);
    if (w > 512) w = 512;
    if (h > 512) h = 512;
    *tw = w; *th = h;
    dr->tex_w = w; dr->tex_h = h;
    uint32_t flt = R[0xC6];
    dr->tex_linear_min = (flt & 1) != 0;                   /* odd min modes are linear */
    dr->tex_linear_mag = ((flt >> 8) & 1) != 0;
    dr->tex_clamp_u = R[0xC7] & 1;
    dr->tex_clamp_v = (R[0xC7] >> 8) & 1;
    uint32_t a = tex_addr(0);
    int fmt = R[0xC3] & 15;
    if ((a & 0x0F000000u) == 0x04000000u) {
        if (pend_hits(a)) ge_flush();                        /* rt state must be current */
        uint32_t va = (a & 0x001FFFFFu) | 0x04000000u;
        int depth = (a & 0x00600000u) != 0;                  /* depth-buffer mirrors */
        if (fmt <= 3 && !depth) {
            dr->tex_mode = GPU_TEX_RT;                       /* maybe a render target */
            dr->tex_rt_addr = va;
            if (gpu_rt_live(va)) return;                     /* sampled on the GPU, no decode */
        } else if ((fmt == 6 || fmt == 7) && (depth ? gpu_zb_live(va) : gpu_rt_live(va))) {
            /* the frame (or its depth) read as palette indices: post effects */
            static uint32_t pal[512];
            int cf = R[0xC5] & 3;
            for (int i = 0; i < 512; i++) {
                if (cf == 3) { uint32_t v; memcpy(&v, g_clut + ((i * 4) & 1023), 4); pal[i] = v; }
                else { uint16_t h; memcpy(&h, g_clut + i * 2, 2); pal[i] = direct_color(h, cf); }
            }
            uint32_t cm = R[0xC5];
            dr->tex_mode = GPU_TEX_RT;
            dr->tex_rt_addr = va;
            dr->flags |= GF_DEPAL | (depth ? GF_DEPTHSRC : 0);
            dr->depal = ((cm >> 2) & 31) | ((cm >> 8) & 255) << 8 | ((cm >> 16) & 31) << 16 | (uint32_t)(cf == 3) << 26;
            dr->clut_key = g_clut_hash * 4 + (uint64_t)cf;
            dr->clut_rgba = pal;
            return;
        }
    }
    uint64_t key = texture_key(w, h);
    dr->tex_key = key;
    dr->tex_addr = a;
    dr->tex_dkey = g_tex_dkey;
    if (dr->tex_mode != GPU_TEX_RT) dr->tex_mode = GPU_TEX_IMAGE;
    if (!gpu_tex_has(key)) {
        decode_texture(w, h);
        dr->tex_rgba = g_tex_rgba;
    }
}

int g_pose_smooth = 1;
/* One slot per drawn character mesh instance. Instances sharing a model (same
   vertex address) are told apart by where they are, not by draw order.
   Pose (bones) and placement (world matrix) are tracked separately: a walking
   enemy may move every frame while its legs animate every other frame. */
typedef struct { uint64_t h; float last[96]; } PoseTrack;
typedef struct { uint32_t va; int nw; uint64_t fr; PoseTrack b, w; } PoseSlot;
#define POSE_N 512
static PoseSlot g_pose[POSE_N];

static float pose_dist2(const float *a, const float *b) {
    float dx = a[9] - b[9], dy = a[10] - b[10], dz = a[11] - b[11];
    return dx * dx + dy * dy + dz * dz;
}
static void track_reset(PoseTrack *t, const float *now, int n, uint64_t h, uint64_t fr) {
    (void)fr; t->h = h; memcpy(t->last, now, sizeof(float) * n);
}
/* Draw the average of this frame's values and the previous frame's. Values the
   game updates every other frame (A A B B C) become a steady glide (A A A.5 B B.5);
   values that change every frame only lag by half a frame. 1: out filled. */
static int track_step(PoseTrack *t, const float *now, int n, uint64_t h, uint64_t fr, int gap, float *out) {
    (void)fr;
    int ok = gap == 1;
    if (ok) for (int i = 0; i < n; i++) out[i] = 0.5f * (now[i] + t->last[i]);
    t->h = h; memcpy(t->last, now, sizeof(float) * n);
    return ok;
}

/* returns 1 if g_bone/g_world were replaced (originals saved for restoring) */
static int pose_smooth(uint64_t fr, int nw, float *save_bone, float *save_world) {
    uint32_t va = g_vaddr;
    int nb = (nw ? nw : 1) * 12;
    uint64_t hb = hash_bytes((const uint8_t *)g_bone, sizeof(float) * nb, 1);
    uint64_t hw = hash_bytes((const uint8_t *)g_world, sizeof g_world, 2);

    PoseSlot *p = 0, *free_s = 0;
    float best = 1e30f;
    int start = (int)((va >> 4) * 2654435761u % POSE_N);
    for (int n = 0; n < 32; n++) {
        PoseSlot *c = &g_pose[(start + n) % POSE_N];
        if (c->va == va && c->nw == nw && c->fr != fr) {
            if (c->w.h == hw && c->b.h == hb) { p = c; break; }
            float d = pose_dist2(c->w.last, g_world);
            if (d < best) { best = d; p = c; }
        } else if (!free_s && (c->va == 0 || c->fr + 30 < fr)) free_s = c;
    }
    if (!p) {
        if (!free_s) return 0;
        p = free_s;
        p->va = va; p->nw = nw; p->fr = fr;
        track_reset(&p->b, g_bone, nb, hb, fr);
        track_reset(&p->w, g_world, 12, hw, fr);
        return 0;
    }
    int gap = (int)(fr - p->fr);
    p->fr = fr;
    float ob[96], ow[12];
    int sb = track_step(&p->b, g_bone, nb, hb, fr, gap, ob);
    int sw = track_step(&p->w, g_world, 12, hw, fr, gap, ow);
    if (!sb && !sw) return 0;
    memcpy(save_bone, g_bone, sizeof(float) * 96); memcpy(save_world, g_world, sizeof(float) * 12);
    if (sb) memcpy(g_bone, ob, sizeof(float) * nb);
    if (sw) memcpy(g_world, ow, sizeof ow);
    return 1;
}

/* ---------------------------------------------------- parallel vertex work
   prim() snapshots what a draw's vertex work reads into a Job; worker threads
   decode and transform the vertices, and ge_flush() hands the finished draws to
   the GPU in order. hle's ge_walk flushes before it returns or calls back into
   the game, so nothing is pending outside a display list walk. */
#define JOB_CAP 4096
#define OUT_CAP (1 << 20)
#define IDX_CAP (1 << 20)
#define N_WORKERS 3
typedef struct { DVert *dv; GpuVertex *tv; } Scratch;
static Job *g_jobs;
static GpuVertex *g_out_arena;
static uint16_t *g_idx_arena;
static int g_out_used, g_idx_used, g_workers_on;
static _Atomic uint64_t g_jn, g_jnext;       /* jobs published / claimed (never reset) */
static uint64_t g_jsub;                       /* jobs submitted */
static _Atomic int g_idle;
static pthread_mutex_t g_jmu = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_jcv = PTHREAD_COND_INITIALIZER;
static Scratch g_main_scratch;

static void scratch_init(Scratch *s) {
    s->dv = malloc(sizeof(DVert) * 65536);
    s->tv = malloc(sizeof(GpuVertex) * 65536);
}

static void job_exec(Job *J, Scratch *S) {
    const VFmt *f = &J->f;
    const uint32_t *R = J->R;
    int lo = J->lo, hi = J->hi, count = J->count, type = J->type, topo = J->topo;
    DVert *dv = S->dv;
    GpuVertex *tv = S->tv, *out = J->out;
    const uint16_t *idx = J->idx;
    for (int v = lo; v <= hi; v++) {
        decode_vertex(R, f, J->vaddr + (uint32_t)(v * J->stride), &dv[v - lo]);
        transform(J, f, &dv[v - lo], &tv[v - lo], J->tw, J->th);
    }
    int flat = !(R[0x50] & 1);
    int n = 0;
#define V(i) tv[idx[i] - lo]
    switch (type) {
    case 0: for (int i = 0; i < count; i++) out[n++] = V(i); break;
    case 1: for (int i = 0; i + 1 < count; i += 2) { out[n++] = V(i); out[n++] = V(i + 1); } break;
    case 2: for (int i = 0; i + 1 < count; i++) { out[n++] = V(i); out[n++] = V(i + 1); } break;
    case 3: for (int i = 0; i + 2 < count; i += 3) { out[n++] = V(i); out[n++] = V(i + 1); out[n++] = V(i + 2); } break;
    case 4:
        for (int i = 0; i + 2 < count; i++) {
            if (i & 1) { out[n++] = V(i + 1); out[n++] = V(i); }
            else { out[n++] = V(i); out[n++] = V(i + 1); }
            out[n++] = V(i + 2);
        }
        break;
    case 5: for (int i = 1; i + 1 < count; i++) { out[n++] = V(0); out[n++] = V(i); out[n++] = V(i + 1); } break;
    case 6:                        /* sprites: two corners -> rectangle, attributes from the second */
        for (int i = 0; i + 1 < count; i += 2) {
            GpuVertex a = V(i), b = V(i + 1);
            if (!f->through) {      /* to screen space, w = 1 */
                a.x /= a.w; a.y /= a.w; a.z /= a.w; a.w = 1;
                b.x /= b.w; b.y /= b.w; b.z /= b.w; b.w = 1;
            }
            GpuVertex q[4] = {b, b, b, b};
            q[0].x = a.x; q[0].y = a.y; q[0].u = a.u; q[0].v = a.v;
            q[1].x = b.x; q[1].y = a.y; q[1].u = b.u; q[1].v = a.v;
            q[2].x = a.x; q[2].y = b.y; q[2].u = a.u; q[2].v = b.v;
            q[3].x = b.x; q[3].y = b.y;
            out[n++] = q[0]; out[n++] = q[1]; out[n++] = q[2];
            out[n++] = q[1]; out[n++] = q[3]; out[n++] = q[2];
        }
        break;
    }
#undef V
    /* backface culling (GE 0x1D enable, 0x9B direction) */
    if (topo == GPU_TRIANGLES && type != 6 && !f->through && (R[0x1D] & 1) && J->cull_mode != 2) {
        int want = (int)(R[0x9B] & 1) ^ J->cull_mode, m = 0;
        for (int i = 0; i + 2 < n; i += 3) {
            GpuVertex *t = &out[i];
            int keep = 1;
            if (t[0].w > 0 && t[1].w > 0 && t[2].w > 0) {
                float ax = t[0].x / t[0].w, ay = t[0].y / t[0].w;
                float bx = t[1].x / t[1].w - ax, by = t[1].y / t[1].w - ay;
                float cx = t[2].x / t[2].w - ax, cy = t[2].y / t[2].w - ay;
                float area = bx * cy - by * cx;
                keep = want ? area >= 0 : area <= 0;
            }
            if (keep) { if (m != i) { out[m] = t[0]; out[m + 1] = t[1]; out[m + 2] = t[2]; } m += 3; }
        }
        n = m;
    }
    if (flat && topo == GPU_TRIANGLES && type != 6)
        for (int i = 0; i + 2 < n; i += 3) { out[i].c0 = out[i + 1].c0 = out[i + 2].c0; out[i].c1 = out[i + 1].c1 = out[i + 2].c1; }
    J->n = n;
    if (g_dump) {
        g_dump_n++;
        fprintf(g_dump, "draw %d type %d count %d n %d vtype %06x through %d fb %08x/%u fmt %u | flags %03x blend %d %d/%d op %d fix %06x %06x | z %d f%d w%d cmask %x | tex %d %08x f%d %dx%d bufw %d tfunc %06x | lte %d fge %d fog %g %g fc %06x | sc %d,%d-%d,%d | mat amb %06x a%02x dif %06x emi %06x lamb %06x cmat %x\n",
                g_dump_n, type, count, n, R[0x12], f->through, J->dr.fb_addr, J->dr.fb_stride, J->dr.fb_format, J->dr.flags, J->dr.blend, J->dr.blend_src, J->dr.blend_dst,
                J->dr.blend_op, J->dr.blend_fixa, J->dr.blend_fixb, J->dr.depth_test, J->dr.depth_func, J->dr.depth_write, J->dr.color_mask, J->dr.tex_mode, tex_addr(0),
                R[0xC3] & 15, J->tw, J->th, tex_bufw(0), R[0xC9], R[0x17] & 1, R[0x1F] & 1, f24(R[0xCD]), f24(R[0xCE]), R[0xCF],
                J->dr.scissor[0], J->dr.scissor[1], J->dr.scissor[2], J->dr.scissor[3], R[0x55], R[0x58] & 255, R[0x56], R[0x54], R[0x5C], R[0x53]);
        if (J->dr.flags & GF_DEPAL) {
            int cf = R[0xC5] & 3, cnt = cf == 3 ? 256 : 512;
            fprintf(g_dump, "   depal clutmode %06x shift %u mask %02x start %u cf %d pal:", R[0xC5], J->dr.depal & 31, (J->dr.depal >> 8) & 255,
                    (J->dr.depal >> 16) & 31, cf);
            for (int i = 0; i < cnt; i++) fprintf(g_dump, "%s%08x", i % 16 ? " " : "\n     ", J->dr.clut_rgba[i]);
            fprintf(g_dump, "\n");
        }
        for (int i = 0; i < n && i < 3; i++) {
            const GpuVertex *q = &out[i];
            const DVert *d = &dv[idx[i] - lo];
            fprintf(g_dump, "   v pos %g %g %g -> clip %g %g %g %g uv %g %g c0 %08x c1 %08x fog %g | col %g %g %g %g\n",
                    d->pos[0], d->pos[1], d->pos[2], q->x, q->y, q->z, q->w, q->u, q->v, q->c0, q->c1, q->fog, d->col[0], d->col[1], d->col[2], d->col[3]);
        }
        if (f->wt && g_dump_n < 120) {
            fprintf(g_dump, "   skin nw %d bone_i %d world %g %g %g %g %g %g %g %g %g | %g %g %g\n", f->nw, g_bone_i,
                    g_world[0], g_world[1], g_world[2], g_world[3], g_world[4], g_world[5], g_world[6], g_world[7], g_world[8], g_world[9], g_world[10], g_world[11]);
            for (int b = 0; b < f->nw; b++)
                fprintf(g_dump, "   bone%d %g %g %g | %g %g %g | %g %g %g | %g %g %g\n", b, g_bone[b * 12], g_bone[b * 12 + 1], g_bone[b * 12 + 2],
                        g_bone[b * 12 + 3], g_bone[b * 12 + 4], g_bone[b * 12 + 5], g_bone[b * 12 + 6], g_bone[b * 12 + 7], g_bone[b * 12 + 8],
                        g_bone[b * 12 + 9], g_bone[b * 12 + 10], g_bone[b * 12 + 11]);
            for (int i = 0; i < 3 && i <= hi - lo; i++)
                fprintf(g_dump, "   w %g %g %g %g\n", dv[i].w[0], dv[i].w[1], dv[i].w[2], dv[i].w[3]);
        }
        if (g_dump_n == 1 || (g_dump_n % 50) == 0)
            fprintf(g_dump, "   world %g %g %g %g | view %g %g %g %g | proj %g %g %g %g %g | vp %g %g %g c %g %g %g off %d %d\n",
                    g_world[0], g_world[4], g_world[8], g_world[9], g_view[0], g_view[4], g_view[8], g_view[11],
                    g_proj[0], g_proj[5], g_proj[10], g_proj[11], g_proj[14], f24(R[0x42]), f24(R[0x43]), f24(R[0x44]),
                    f24(R[0x45]), f24(R[0x46]), f24(R[0x47]), R[0x4C], R[0x4D]);
    }
}

static int job_try(Scratch *S) {
    uint64_t i = atomic_load(&g_jnext);
    while (i < atomic_load(&g_jn)) {
        if (atomic_compare_exchange_weak(&g_jnext, &i, i + 1)) {
            Job *J = &g_jobs[i % JOB_CAP];
            job_exec(J, S);
            atomic_store_explicit(&J->done, 1, memory_order_release);
            return 1;
        }
    }
    return 0;
}

static void *job_worker(void *arg) {
    (void)arg;
    Scratch S;
    scratch_init(&S);
    for (;;) {
        if (job_try(&S)) continue;
        int spin = 0;
        while (spin < 2000 && atomic_load(&g_jnext) >= atomic_load(&g_jn)) { spin++; __asm__ volatile("yield"); }
        if (spin < 2000) continue;
        pthread_mutex_lock(&g_jmu);
        atomic_fetch_add(&g_idle, 1);
        while (atomic_load(&g_jnext) >= atomic_load(&g_jn)) pthread_cond_wait(&g_jcv, &g_jmu);
        atomic_fetch_sub(&g_idle, 1);
        pthread_mutex_unlock(&g_jmu);
    }
    return 0;
}

static void jobs_init(void) {
    g_jobs = calloc(JOB_CAP, sizeof(Job));
    g_out_arena = malloc(sizeof(GpuVertex) * OUT_CAP);
    g_idx_arena = malloc(sizeof(uint16_t) * IDX_CAP);
    scratch_init(&g_main_scratch);
    const char *e = getenv("BH_GE_THREADS");
    int nw = e ? atoi(e) : N_WORKERS;
    for (int i = 0; i < nw; i++) {
        pthread_t t;
        if (pthread_create(&t, 0, job_worker, 0) == 0) { pthread_detach(t); g_workers_on++; }
    }
}

void ge_flush(void) {
    if (!g_jobs) return;
    uint64_t n = atomic_load(&g_jn);
    while (g_jsub < n) {
        Job *J = &g_jobs[g_jsub % JOB_CAP];
        while (!atomic_load_explicit(&J->done, memory_order_acquire))
            if (!job_try(&g_main_scratch)) __asm__ volatile("yield");
        if (!J->skip && J->n) gpu_draw(&J->dr, J->out, J->n);
        g_jsub++;
    }
    g_out_used = g_idx_used = 0;
    g_pend_n = 0; g_pend_all = 0;
}

/* the light that shapes per-pixel relief, in view space: the brightest game
   light on lit draws, else a fixed light from the upper left of the view
   (the world is mostly prelit) */
static void key_light(float out[4]) {
    out[0] = -0.35f; out[1] = 0.55f; out[2] = 0.76f; out[3] = 0;
    if (!(R[0x17] & 1) || !X.any) return;
    const LightC *best = 0;
    float bw = 0;
    for (int l = 0; l < 4; l++) {
        const LightC *c = &X.l[l];
        float w = c->on ? c->ld[0] + c->ld[1] + c->ld[2] : 0;
        if (w > bw) { bw = w; best = c; }
    }
    if (!best) return;
    if (best->type == 0) { m43_dir(g_view, best->L, out); norm3(out); out[3] = 0; }
    else { m43_point(g_view, best->pos, out); out[3] = 1; }
}

static void prim(uint32_t arg) {
    int count = (int)(arg & 0xFFFF), type = (arg >> 16) & 7;
    if (count <= 0) return;
    uint64_t fr = gpu_frame();
    if (fr != g_frame_seen) g_frame_seen = fr;
    VFmt f;
    vfmt_decode(R[0x12], &f);
    if (!f.pos) return;
    if (!g_jobs) jobs_init();
    if (atomic_load(&g_jn) - g_jsub >= JOB_CAP || g_out_used + count * 3 > OUT_CAP || g_idx_used + count > IDX_CAP) ge_flush();
    Job *J = &g_jobs[atomic_load(&g_jn) % JOB_CAP];
    /* texture first: binding a render target flushes, which recycles the arenas */
    int topo = type == 0 ? GPU_POINTS : (type <= 2 ? GPU_LINES : GPU_TRIANGLES);
    fill_state(&J->dr, topo);
    J->dr.ui = f.through;
    int tw, th;
    bind_texture(&J->dr, &tw, &th);
    J->idx = g_idx_arena + g_idx_used; g_idx_used += count;
    J->out = g_out_arena + g_out_used; g_out_used += count * 3;
    /* indices */
    int lo = 0, hi = count - 1;
    if (f.idx) {
        lo = 65535; hi = 0;
        for (int i = 0; i < count; i++) {
            int v = f.idx == 1 ? MEM_R8(g_iaddr + (uint32_t)i) : MEM_R16(g_iaddr + (uint32_t)(2 * i));
            J->idx[i] = (uint16_t)v;
            if (v < lo) lo = v;
            if (v > hi) hi = v;
        }
        g_iaddr += (uint32_t)(count * (f.idx == 1 ? 1 : 2));
    } else {
        for (int i = 0; i < count; i++) J->idx[i] = (uint16_t)i;
    }
    /* Pose smoothing: the game re-poses some characters only every other frame
       (animation LOD); draw them between the last two poses. */
    float save_bone[96], save_world[12];
    int smoothed = 0;
    if (f.wt && !f.through && g_pose_smooth) smoothed = pose_smooth(fr, f.nw, save_bone, save_world);
    if (!f.through) {
        xf_setup();
        key_light(J->dr.light);
        /* for ambient occlusion: depth d -> view z = k1 / (d - k0), screen x = ax + sx * x / z */
        J->dr.zl[6] = 0;
        if (g_proj[11] != 0 && g_proj[0] != 0 && g_proj[5] != 0 && X.bz != 0) {
            float p11 = g_proj[11];
            J->dr.zl[0] = X.az + X.bz * g_proj[10] / p11; J->dr.zl[1] = X.bz * g_proj[14] / p11;
            J->dr.zl[2] = X.ax; J->dr.zl[3] = X.bx * g_proj[0] / p11;
            J->dr.zl[4] = X.ay; J->dr.zl[5] = X.by * g_proj[5] / p11;
            J->dr.zl[6] = J->dr.zl[1] != 0;
        }
    }
    J->f = f; J->type = type; J->count = count; J->lo = lo; J->hi = hi; J->tw = tw; J->th = th;
    J->stride = f.size * f.nmorph; J->topo = topo; J->cull_mode = g_cull_mode; J->vaddr = g_vaddr;
    J->x = X;
    memcpy(J->R, R, sizeof J->R);
    memcpy(J->bone, g_bone, sizeof J->bone); memcpy(J->world, g_world, sizeof J->world);
    memcpy(J->view, g_view, sizeof J->view); memcpy(J->proj, g_proj, sizeof J->proj); memcpy(J->tgen, g_tgen, sizeof J->tgen);
    if (smoothed) { memcpy(g_bone, save_bone, sizeof save_bone); memcpy(g_world, save_world, sizeof save_world); }
    if (!f.idx) g_vaddr += (uint32_t)(count * J->stride);
    g_st_xf += (uint64_t)(hi - lo + 1);
    g_st_idx += (uint64_t)count;
    if (!f.through) g_draws3d++;
    g_frame_draws++;
    J->skip = g_dbg_last && (g_frame_draws < g_dbg_first || g_frame_draws > g_dbg_last);
    J->n = 0;
    J->done = 0;
    /* a new texture or palette lives in a shared buffer: draw this one now */
    if (g_dump || g_ge_sync || J->dr.tex_rgba || J->dr.clut_rgba || !g_workers_on) {
        ge_flush();
        job_exec(J, &g_main_scratch);
        if (!J->skip && J->n) gpu_draw(&J->dr, J->out, J->n);
        return;
    }
    pend_add(J->dr.fb_addr, J->dr.zb_addr);
    atomic_store(&g_jn, atomic_load(&g_jn) + 1);
    if (atomic_load(&g_idle)) { pthread_mutex_lock(&g_jmu); pthread_cond_signal(&g_jcv); pthread_mutex_unlock(&g_jmu); }
}

/* block transfer: rectangle copy in guest memory */
static void transfer(uint32_t arg) {
    ge_flush();
    int bpp = (arg & 1) ? 4 : 2;
    uint32_t src = vram_or_ram(((R[0xB3] & 0xFF0000) << 8) | (R[0xB2] & 0xFFFFFF));
    uint32_t dst = vram_or_ram(((R[0xB5] & 0xFF0000) << 8) | (R[0xB4] & 0xFFFFFF));
    int sw = (int)(R[0xB3] & 0x7FF), dw = (int)(R[0xB5] & 0x7FF);
    int sx = (int)(R[0xEB] & 0x3FF), sy = (int)((R[0xEB] >> 10) & 0x3FF);
    int dx = (int)(R[0xEC] & 0x3FF), dy = (int)((R[0xEC] >> 10) & 0x3FF);
    int w = (int)(R[0xEE] & 0x3FF) + 1, h = (int)((R[0xEE] >> 10) & 0x3FF) + 1;
    for (int y = 0; y < h; y++)
        memmove(MEM_PTR(dst + (uint32_t)(((dy + y) * dw + dx) * bpp)), MEM_PTR(src + (uint32_t)(((sy + y) * sw + sx) * bpp)), (size_t)(w * bpp));
    gpu_memory_written(dst + (uint32_t)((dy * dw + dx) * bpp), (uint32_t)(h * dw * bpp));
}

void ge_command(uint32_t pc, uint32_t cmd, uint32_t base, uint32_t offset) {
    (void)pc;
    uint32_t op = cmd >> 24, arg = cmd & 0xFFFFFF;
    R[op] = arg;
    switch (op) {
    case 0x01: g_vaddr = vram_or_ram((base | arg) + offset); break;
    case 0x02: g_iaddr = vram_or_ram((base | arg) + offset); break;
    case 0x04: prim(arg); break;
    case 0x2A: g_bone_i = (int)(arg % 96); break;
    case 0x2B: g_bone[g_bone_i] = f24(arg); g_bone_i = (g_bone_i + 1) % 96; break;
    case 0x3A: g_world_i = (int)(arg % 12); break;
    case 0x3B: g_world[g_world_i] = f24(arg); g_world_i = (g_world_i + 1) % 12; break;
    case 0x3C: g_view_i = (int)(arg % 12); break;
    case 0x3D: g_view[g_view_i] = f24(arg); g_view_i = (g_view_i + 1) % 12; break;
    case 0x3E: g_proj_i = (int)(arg % 16); break;
    case 0x3F: g_proj[g_proj_i] = f24(arg); g_proj_i = (g_proj_i + 1) % 16; break;
    case 0x40: g_tgen_i = (int)(arg % 12); break;
    case 0x41: g_tgen[g_tgen_i] = f24(arg); g_tgen_i = (g_tgen_i + 1) % 12; break;
    case 0xC4: {                               /* CLUT load: copied now, RAM may change later */
        uint32_t a = vram_or_ram(((R[0xB1] & 0xFF0000) << 8) | (R[0xB0] & 0xFFFFFF));
        uint32_t bytes = (arg & 0x3F) * 32;
        if (bytes > sizeof g_clut) bytes = sizeof g_clut;
        memcpy(g_clut, MEM_PTR(a), bytes);
        g_clut_hash = hash_bytes(g_clut, sizeof g_clut, 7);
        break;
    }
    case 0xEA: transfer(arg); break;
    default: break;
    }
}
