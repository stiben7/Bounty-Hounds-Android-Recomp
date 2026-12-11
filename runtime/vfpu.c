/* PSP VFPU (vector unit) for recompiled code. The game has only ~670 VFPU
   instructions; each recompiled site calls vfpu_exec with its encoding.

   Register file: 128 floats in 8 matrices. A vector/matrix register number
   decodes to lane indices exactly as the hardware does (matrix, column, row,
   transpose bit). Prefixes (vpfxs/vpfxt/vpfxd) modify the next instruction. */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "recomp.h"

enum { CTL_SPFX = 0, CTL_TPFX = 1, CTL_DPFX = 2, CTL_CC = 3 };
#define PFX_IDENT 0xE4u

static void vec_regs(int out[4], int n, int reg) {
    int mtx = (reg >> 2) & 7, col = reg & 3, row = 0;
    int tr = (reg >> 5) & 1;
    switch (n) {
    case 1: tr = 0; row = (reg >> 5) & 3; break;
    case 2: row = (reg >> 5) & 2; break;
    case 3: row = (reg >> 6) & 1; break;
    default: row = (reg >> 5) & 2; break;
    }
    for (int i = 0; i < n; i++)
        out[i] = mtx * 4 + (tr ? ((row + i) & 3) + col * 32 : col + ((row + i) & 3) * 32);
}

/* m[j*4+i]: j = vector (column of the encoding), i = lane */
static void mtx_regs(int out[16], int n, int reg) {
    int mtx = (reg >> 2) & 7, col = reg & 3, row = 0;
    int tr = (reg >> 5) & 1;
    switch (n) {
    case 1: tr = 0; row = (reg >> 5) & 3; break;
    case 2: row = (reg >> 5) & 2; break;
    case 3: row = (reg >> 6) & 1; break;
    default: row = (reg >> 5) & 2; break;
    }
    for (int i = 0; i < n; i++)
        for (int j = 0; j < n; j++)
            out[j * 4 + i] = mtx * 4 + (tr ? ((row + i) & 3) + ((col + j) & 3) * 32
                                           : ((col + j) & 3) + ((row + i) & 3) * 32);
}

static const float k_pfx_const[8] = {0.0f, 1.0f, 2.0f, 0.5f, 3.0f, 1.0f / 3.0f, 0.25f, 1.0f / 6.0f};

static void read_vec(Ctx *c, float out[4], int n, int reg, int which /* CTL_SPFX/CTL_TPFX or -1 */) {
    int r[4];
    float raw[4] = {0, 0, 0, 0};
    vec_regs(r, n, reg);
    for (int i = 0; i < n; i++) raw[i] = c->v[r[i]];
    uint32_t p = which >= 0 ? c->vfpu_ctrl[which] : PFX_IDENT;
    if (p == PFX_IDENT) { for (int i = 0; i < 4; i++) out[i] = raw[i]; return; }
    for (int i = 0; i < n; i++) {
        int sw = (p >> (i * 2)) & 3, ab = (p >> (8 + i)) & 1, cn = (p >> (12 + i)) & 1, ng = (p >> (16 + i)) & 1;
        float x = cn ? k_pfx_const[sw + ab * 4] : (ab ? fabsf(raw[sw]) : raw[sw]);
        out[i] = ng ? -x : x;
    }
}

static void write_vec(Ctx *c, const float in[4], int n, int reg) {
    int r[4];
    vec_regs(r, n, reg);
    uint32_t p = c->vfpu_ctrl[CTL_DPFX];
    for (int i = 0; i < n; i++) {
        if ((p >> (8 + i)) & 1) continue;               /* write mask */
        float x = in[i];
        switch ((p >> (i * 2)) & 3) {
        case 1: x = x < 0 ? 0 : (x > 1 ? 1 : x); break;
        case 3: x = x < -1 ? -1 : (x > 1 ? 1 : x); break;
        }
        c->v[r[i]] = x;
    }
}

static void read_mtx(Ctx *c, float m[16], int n, int reg) {
    int r[16];
    mtx_regs(r, n, reg);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) m[j * 4 + i] = c->v[r[j * 4 + i]];
}

static void write_mtx(Ctx *c, const float m[16], int n, int reg) {
    int r[16];
    mtx_regs(r, n, reg);
    for (int j = 0; j < n; j++)
        for (int i = 0; i < n; i++) c->v[r[j * 4 + i]] = m[j * 4 + i];
}

/* debug A/B switch (set from <data>/debug_draws): bit 0 = vtfm uses the
   source matrix transposed, like vmmul does */
int g_vfpu_variant = 1;

static void reset_prefixes(Ctx *c) {
    c->vfpu_ctrl[CTL_SPFX] = PFX_IDENT;
    c->vfpu_ctrl[CTL_TPFX] = PFX_IDENT;
    c->vfpu_ctrl[CTL_DPFX] = 0;
}

static float bits2f(uint32_t u) { float f; memcpy(&f, &u, 4); return f; }
static uint32_t f2bits(float f) { uint32_t u; memcpy(&u, &f, 4); return u; }

static float half2f(uint16_t h) {
    uint32_t s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, u;
    if (e == 0) { float f = ldexpf((float)m, -24); return s ? -f : f; }
    if (e == 31) u = (s << 31) | 0x7F800000u | (m << 13);
    else u = (s << 31) | ((e + 112) << 23) | (m << 13);
    return bits2f(u);
}

static int32_t f2i_round(float x, int mode) {
    double d = x;
    switch (mode) {
    case 0: d = nearbyint(d); break;
    case 1: d = trunc(d); break;
    case 2: d = ceil(d); break;
    default: d = floor(d); break;
    }
    if (d != d) return 0x7FFFFFFF;
    if (d >= 2147483647.0) return 0x7FFFFFFF;
    if (d <= -2147483648.0) return (int32_t)0x80000000;
    return (int32_t)d;
}

static const float k_vcst[32] = {
    0.0f, 3.40282346638528859812e+38f, 1.41421356237309504880f, 0.70710678118654752440f,
    1.12837916709551257390f, 0.63661977236758134308f, 0.31830988618379067154f, 0.78539816339744830962f,
    1.57079632679489661923f, 3.14159265358979323846f, 2.71828182845904523536f, 1.44269504088896340736f,
    0.43429448190325182765f, 0.69314718055994530942f, 2.30258509299404568402f, 6.28318530717958647692f,
    0.52359877559829887307f, 0.30102999566398119521f, 3.32192809488736234787f, 0.86602540378443864676f};

int g_vfpu_check;    /* --vfpu-check: report instead of stopping */
static int g_vfpu_failed;
static void vfpu_fail(Ctx *c, uint32_t pc, uint32_t w, const char *what) {
    fprintf(stderr, "VFPU: %s (%08x) at %08x not implemented\n", what, w, pc);
    g_vfpu_failed = 1;
    if (!g_vfpu_check) recomp_unhandled(c, pc, w);
}

/* run every VFPU word of the game once on scratch state */
int vfpu_check_all(const uint32_t *words, int n) {
    static Ctx c;
    int bad = 0;
    g_vfpu_check = 1;
    for (int i = 0; i < n; i++) {
        memset(&c, 0, sizeof c);
        for (int k = 0; k < 32; k++) c.r[k] = 0x09000000u;
        for (int k = 0; k < 128; k++) c.v[k] = 0.5f;
        c.vfpu_ctrl[0] = c.vfpu_ctrl[1] = 0xE4;
        g_vfpu_failed = 0;
        vfpu_exec(&c, 0, words[i]);
        bad += g_vfpu_failed;
    }
    fprintf(stderr, "[vfpu] %d of %d encodings unimplemented\n", bad, n);
    return bad;
}

int vfpu_cc(Ctx *c, int n) { return (c->vfpu_ctrl[CTL_CC] >> n) & 1; }

static void cmp_op(Ctx *c, int cond, const float s[4], const float t[4], int n) {
    uint32_t cc = 0, any = 0, all = 1;
    for (int i = 0; i < n; i++) {
        float a = s[i], b = t[i];
        int r;
        switch (cond) {
        case 0: r = 0; break;
        case 1: r = a == b; break;
        case 2: r = a < b; break;
        case 3: r = a <= b; break;
        case 4: r = 1; break;
        case 5: r = a != b; break;
        case 6: r = a >= b; break;
        case 7: r = a > b; break;
        case 8: r = a == 0.0f; break;
        case 9: r = a != a; break;
        case 10: r = isinf(a); break;
        case 11: r = a != a || isinf(a); break;
        case 12: r = a != 0.0f; break;
        case 13: r = a == a; break;
        case 14: r = !isinf(a); break;
        default: r = !(a != a || isinf(a)); break;
        }
        cc |= (uint32_t)r << i;
        any |= (uint32_t)r;
        all &= (uint32_t)r;
    }
    c->vfpu_ctrl[CTL_CC] = (c->vfpu_ctrl[CTL_CC] & ~0x3Fu) | cc | (any << 4) | (all << 5);
}

void vfpu_exec(Ctx *c, uint32_t pc, uint32_t w) {
    int op = w >> 26;
    int n = (((w >> 7) & 1) | ((w >> 14) & 2)) + 1;   /* vector size from the .s/.p/.t/.q bits */
    int vd = w & 0x7F, vs = (w >> 8) & 0x7F, vt = (w >> 16) & 0x7F;
    float s[4] = {0}, t[4] = {0}, d[4] = {0};

    switch (op) {
    case 0x32: case 0x3A: {                               /* lv.s / sv.s */
        int reg = ((w >> 16) & 0x1F) | ((w & 3) << 5);
        uint32_t a = c->r[(w >> 21) & 31] + (int32_t)(int16_t)(w & 0xFFFC);
        int r[1];
        vec_regs(r, 1, reg);
        if (op == 0x32) c->v[r[0]] = bits2f(MEM_R32(a)); else MEM_W32(a, f2bits(c->v[r[0]]));
        return;
    }
    case 0x36: case 0x3E: {                               /* lv.q / sv.q */
        int reg = ((w >> 16) & 0x1F) | ((w & 1) << 5);
        uint32_t a = c->r[(w >> 21) & 31] + (int32_t)(int16_t)(w & 0xFFFC);
        int r[4];
        vec_regs(r, 4, reg);
        for (int i = 0; i < 4; i++) {
            if (op == 0x36) c->v[r[i]] = bits2f(MEM_R32(a + 4 * i));
            else MEM_W32(a + 4 * i, f2bits(c->v[r[i]]));
        }
        return;
    }
    case 0x12: {                                          /* mfv/mfvc/mtv/mtvc */
        int sub = (w >> 21) & 31, rt = (w >> 16) & 31, imm = w & 0xFF;
        if (sub == 3) {
            uint32_t v = imm < 128 ? f2bits(c->v[imm]) : c->vfpu_ctrl[imm & 15];
            if (rt) c->r[rt] = v;
        } else if (sub == 7) {
            if (imm < 128) c->v[imm] = bits2f(c->r[rt]); else c->vfpu_ctrl[imm & 15] = c->r[rt];
        } else vfpu_fail(c, pc, w, "cop2 transfer");
        return;
    }
    case 0x37: {                                          /* prefixes, viim, vfim */
        int sub = (w >> 24) & 3;
        if (sub == 0) { c->vfpu_ctrl[CTL_SPFX] = w & 0xFFFFF; return; }
        if (sub == 1) { c->vfpu_ctrl[CTL_TPFX] = w & 0xFFFFF; return; }
        if (sub == 2) { c->vfpu_ctrl[CTL_DPFX] = w & 0xFFF; return; }
        int r[1];
        vec_regs(r, 1, vt);
        c->v[r[0]] = (w >> 23) & 1 ? half2f((uint16_t)w) : (float)(int16_t)(w & 0xFFFF);
        reset_prefixes(c);
        return;
    }
    case 0x3F:                                            /* vnop / vsync / vflush */
        return;
    case 0x18:                                            /* vadd vsub vsbn vdiv */
        read_vec(c, s, n, vs, CTL_SPFX); read_vec(c, t, n, vt, CTL_TPFX);
        for (int i = 0; i < n; i++) {
            switch ((w >> 23) & 7) {
            case 0: d[i] = s[i] + t[i]; break;
            case 1: d[i] = s[i] - t[i]; break;
            case 7: d[i] = s[i] / t[i]; break;
            default: vfpu_fail(c, pc, w, "vfpu0 op");
            }
        }
        write_vec(c, d, n, vd);
        break;
    case 0x19: {                                          /* vmul vdot vscl vhdp vcrs vdet */
        int sub = (w >> 23) & 7;
        read_vec(c, s, n, vs, CTL_SPFX);
        read_vec(c, t, sub == 2 ? 1 : n, vt, CTL_TPFX);
        switch (sub) {
        case 0: for (int i = 0; i < n; i++) d[i] = s[i] * t[i]; write_vec(c, d, n, vd); break;
        case 1: d[0] = 0; for (int i = 0; i < n; i++) d[0] += s[i] * t[i]; write_vec(c, d, 1, vd); break;
        case 2: for (int i = 0; i < n; i++) d[i] = s[i] * t[0]; write_vec(c, d, n, vd); break;
        case 4: d[0] = 0; for (int i = 0; i < n - 1; i++) d[0] += s[i] * t[i]; d[0] += t[n - 1];
                write_vec(c, d, 1, vd); break;
        case 5: d[0] = s[1] * t[2]; d[1] = s[2] * t[0]; d[2] = s[0] * t[1]; write_vec(c, d, 3, vd); break;
        case 6: d[0] = s[0] * t[1] - s[1] * t[0]; write_vec(c, d, 1, vd); break;
        default: vfpu_fail(c, pc, w, "vfpu1 op");
        }
        break;
    }
    case 0x1B: {                                          /* vcmp vmin vmax vscmp vsge vslt */
        int sub = (w >> 23) & 7;
        read_vec(c, s, n, vs, CTL_SPFX); read_vec(c, t, n, vt, CTL_TPFX);
        if (sub == 0) { cmp_op(c, w & 15, s, t, n); break; }
        for (int i = 0; i < n; i++) {
            switch (sub) {
            case 2: d[i] = fminf(s[i], t[i]); break;
            case 3: d[i] = fmaxf(s[i], t[i]); break;
            case 5: d[i] = s[i] > t[i] ? 1.0f : (s[i] < t[i] ? -1.0f : 0.0f); break;
            case 6: d[i] = s[i] >= t[i] ? 1.0f : 0.0f; break;
            case 7: d[i] = s[i] < t[i] ? 1.0f : 0.0f; break;
            default: vfpu_fail(c, pc, w, "vfpu3 op");
            }
        }
        write_vec(c, d, n, vd);
        break;
    }
    case 0x34: {
        int grp = (w >> 21) & 31, sub = (w >> 16) & 31;
        if (grp == 0) {                                   /* single-operand ops */
            read_vec(c, s, n, vs, CTL_SPFX);
            for (int i = 0; i < n; i++) {
                float x = s[i];
                switch (sub) {
                case 0x00: d[i] = x; break;
                case 0x01: d[i] = fabsf(x); break;
                case 0x02: d[i] = -x; break;
                case 0x03: d[i] = ((vd & (n >= 3 ? 3 : 1)) == i) ? 1.0f : 0.0f; break;   /* vidt */
                case 0x04: d[i] = x < 0 ? 0 : (x > 1 ? 1 : x); break;
                case 0x05: d[i] = x < -1 ? -1 : (x > 1 ? 1 : x); break;
                case 0x06: d[i] = 0.0f; break;
                case 0x07: d[i] = 1.0f; break;
                case 0x10: d[i] = 1.0f / x; break;
                case 0x11: d[i] = 1.0f / sqrtf(x); break;
                case 0x12: d[i] = sinf(x * (float)M_PI_2); break;
                case 0x13: d[i] = cosf(x * (float)M_PI_2); break;
                case 0x14: d[i] = exp2f(x); break;
                case 0x15: d[i] = log2f(x); break;
                case 0x16: d[i] = sqrtf(x); break;
                case 0x17: d[i] = asinf(x) / (float)M_PI_2; break;
                case 0x18: d[i] = -1.0f / x; break;
                case 0x1A: d[i] = -sinf(x * (float)M_PI_2); break;
                case 0x1C: d[i] = 1.0f / exp2f(x); break;
                default: vfpu_fail(c, pc, w, "vv2op");
                }
            }
            if (sub == 0x03 && n == 4) for (int i = 0; i < 4; i++) d[i] = (i == (vd & 3)) ? 1.0f : 0.0f;
            write_vec(c, d, n, vd);
        } else if (grp == 2) {                            /* vsrt/vbfy/vocp/vfad/vavg/vsgn */
            read_vec(c, s, n, vs, CTL_SPFX);
            int on = n;
            switch (sub) {
            case 4: for (int i = 0; i < n; i++) d[i] = 1.0f - s[i]; break;
            case 6: d[0] = 0; for (int i = 0; i < n; i++) d[0] += s[i]; on = 1; break;
            case 7: d[0] = 0; for (int i = 0; i < n; i++) d[0] += s[i]; d[0] /= (float)n; on = 1; break;
            case 10: for (int i = 0; i < n; i++) d[i] = s[i] > 0 ? 1.0f : (s[i] < 0 ? -1.0f : 0.0f); break;
            case 2: d[0] = s[1] + s[0]; d[1] = s[0] - s[1]; if (n == 4) { d[2] = s[3] + s[2]; d[3] = s[2] - s[3]; } break;
            default: vfpu_fail(c, pc, w, "vfpu9 op");
            }
            write_vec(c, d, on, vd);
        } else if (grp == 1) {                            /* integer/byte/half conversions */
            int rs_[4], rd_[4];
            uint32_t si[4] = {0}, di[4] = {0};
            vec_regs(rs_, n, vs);
            for (int i = 0; i < n; i++) si[i] = f2bits(c->v[rs_[i]]);
            int on = n;
            switch (sub) {
            case 0x1C: case 0x1D: {                       /* vi2uc / vi2c: 4 ints -> 4 bytes */
                uint32_t r = 0;
                for (int i = 0; i < 4; i++) {
                    int32_t x = (int32_t)si[i];
                    uint32_t b = sub == 0x1C ? (x < 0 ? 0u : (uint32_t)x >> 23) : ((uint32_t)x >> 24);
                    r |= (b & 0xFF) << (8 * i);
                }
                di[0] = r; on = 1;
                break;
            }
            case 0x1E: case 0x1F: {                       /* vi2us / vi2s: pairs -> halves */
                for (int i = 0; i < n / 2; i++) {
                    uint32_t lo, hi;
                    if (sub == 0x1E) {
                        int32_t a = (int32_t)si[2 * i], b2 = (int32_t)si[2 * i + 1];
                        lo = a < 0 ? 0 : (uint32_t)a >> 15; hi = b2 < 0 ? 0 : (uint32_t)b2 >> 15;
                    } else { lo = si[2 * i] >> 16; hi = si[2 * i + 1] >> 16; }
                    di[i] = (lo & 0xFFFF) | (hi << 16);
                }
                on = n / 2;
                break;
            }
            case 0x18: case 0x19:                         /* vuc2i / vc2i: bytes of s[0] -> 4 ints */
                for (int i = 0; i < 4; i++) {
                    uint32_t b = (si[0] >> (8 * i)) & 0xFF;
                    di[i] = sub == 0x18 ? ((b << 24) | (b << 16) | (b << 8) | b) >> 1 : b << 24;
                }
                on = 4;
                break;
            case 0x1A: case 0x1B:                         /* vus2i / vs2i: halves -> ints */
                for (int i = 0; i < n; i++) {
                    uint32_t h = (si[i / 2] >> (16 * (i & 1))) & 0xFFFF;
                    di[i] = sub == 0x1A ? h << 15 : h << 16;
                }
                on = n * 2 > 4 ? 4 : n * 2;
                break;
            case 0x12:                                    /* vf2h: floats -> packed halves */
                for (int i = 0; i < n / 2; i++) {
                    uint32_t h[2];
                    for (int k = 0; k < 2; k++) {
                        float x = bits2f(si[2 * i + k]);
                        uint32_t u = f2bits(x), sg = (u >> 16) & 0x8000;
                        int e = (int)((u >> 23) & 0xFF) - 127 + 15;
                        uint32_t m = (u >> 13) & 0x3FF;
                        h[k] = e <= 0 ? sg : e >= 31 ? (sg | 0x7C00) : (sg | ((uint32_t)e << 10) | m);
                    }
                    di[i] = h[0] | (h[1] << 16);
                }
                on = n / 2;
                break;
            case 0x13:                                    /* vh2f: packed halves -> floats */
                for (int i = 0; i < n * 2 && i < 4; i++)
                    di[i] = f2bits(half2f((uint16_t)(si[i / 2] >> (16 * (i & 1)))));
                on = n * 2 > 4 ? 4 : n * 2;
                break;
            default: vfpu_fail(c, pc, w, "vfpu7 op"); on = 0;
            }
            if (on) {
                vec_regs(rd_, on, vd);
                for (int i = 0; i < on; i++) c->v[rd_[i]] = bits2f(di[i]);
            }
        } else if (grp == 3) {                            /* vcst */
            for (int i = 0; i < n; i++) d[i] = k_vcst[sub];
            write_vec(c, d, n, vd);
        } else if (grp >= 16 && grp <= 19) {              /* vf2in/z/u/d: float -> fixed point */
            read_vec(c, s, n, vs, CTL_SPFX);
            uint32_t bits[4];
            for (int i = 0; i < n; i++) bits[i] = (uint32_t)f2i_round(ldexpf(s[i], sub), grp - 16);
            for (int i = 0; i < n; i++) d[i] = bits2f(bits[i]);
            c->vfpu_ctrl[CTL_DPFX] &= ~0xFFu;             /* no saturation on integer results */
            write_vec(c, d, n, vd);
        } else if (grp == 20) {                           /* vi2f */
            int r[4];
            vec_regs(r, n, vs);
            for (int i = 0; i < n; i++) d[i] = ldexpf((float)(int32_t)f2bits(c->v[r[i]]), -sub);
            write_vec(c, d, n, vd);
        } else if (grp == 21) {                           /* vcmov */
            read_vec(c, s, n, vs, CTL_SPFX);
            int r[4];
            vec_regs(r, n, vd);
            int tf = (w >> 19) & 1, imm3 = (w >> 16) & 7;
            uint32_t cc = c->vfpu_ctrl[CTL_CC];
            for (int i = 0; i < n; i++) {
                int bit = imm3 < 6 ? (cc >> imm3) & 1 : (cc >> i) & 1;
                d[i] = (bit == !tf) ? s[i] : c->v[r[i]];
            }
            write_vec(c, d, n, vd);
        } else vfpu_fail(c, pc, w, "vfpu4 group");
        break;
    }
    case 0x3C: {
        int sub = (w >> 23) & 7;
        float m[16] = {0}, m2[16] = {0}, r16[16] = {0};
        if (sub == 0) {                                   /* vmmul */
            read_mtx(c, m, n, vs); read_mtx(c, m2, n, vt);
            for (int a = 0; a < n; a++)
                for (int b = 0; b < n; b++) {
                    float sum = 0;
                    for (int k = 0; k < n; k++) sum += m[b * 4 + k] * m2[a * 4 + k];
                    r16[a * 4 + b] = sum;
                }
            write_mtx(c, r16, n, vd);
        } else if (sub >= 1 && sub <= 3) {                /* vtfm2/3/4, vhtfm2/3/4 */
            int ins = sub, vn = n, homog = 0;
            if (vn == ins) { vn++; homog = 1; }
            read_mtx(c, m, vn, vs);
            read_vec(c, t, vn, vt, -1);
            if (homog) t[vn - 1] = 1.0f;
            for (int i = 0; i < vn; i++) {
                d[i] = 0;
                for (int k = 0; k < vn; k++) d[i] += (g_vfpu_variant & 1) ? m[i * 4 + k] * t[k] : m[k * 4 + i] * t[k];
            }
            write_vec(c, d, vn, vd);
        } else if (sub == 4) {                            /* vmscl */
            read_mtx(c, m, n, vs);
            read_vec(c, t, 1, vt, -1);
            for (int i = 0; i < 16; i++) r16[i] = m[i] * t[0];
            write_mtx(c, r16, n, vd);
        } else if (sub == 5) {                            /* vcrsp.t / vqmul.q */
            read_vec(c, s, n, vs, -1); read_vec(c, t, n, vt, -1);
            if (n == 3) {
                d[0] = s[1] * t[2] - s[2] * t[1]; d[1] = s[2] * t[0] - s[0] * t[2]; d[2] = s[0] * t[1] - s[1] * t[0];
            } else {
                d[0] = s[0] * t[3] + s[1] * t[2] - s[2] * t[1] + s[3] * t[0];
                d[1] = -s[0] * t[2] + s[1] * t[3] + s[2] * t[0] + s[3] * t[1];
                d[2] = s[0] * t[1] - s[1] * t[0] + s[2] * t[3] + s[3] * t[2];
                d[3] = -s[0] * t[0] - s[1] * t[1] - s[2] * t[2] + s[3] * t[3];
            }
            write_vec(c, d, n, vd);
        } else if (sub == 7) {
            int grp = (w >> 16) & 0x7F;
            if ((w >> 21) & 1) {                          /* vrot */
                int imm = (w >> 16) & 0x1F;
                read_vec(c, s, 1, vs, CTL_SPFX);
                float sn = sinf(s[0] * (float)M_PI_2), cs = cosf(s[0] * (float)M_PI_2);
                if (imm & 0x10) sn = -sn;
                int sl = (imm >> 2) & 3, cl = imm & 3;
                for (int i = 0; i < n; i++) d[i] = sl == cl ? sn : 0.0f;
                d[sl] = sn; d[cl] = cs;
                write_vec(c, d, n, vd);
            } else if (grp == 0x00) {                     /* vmmov */
                read_mtx(c, m, n, vs); write_mtx(c, m, n, vd);
            } else if (grp == 0x03) {                     /* vmidt */
                for (int j = 0; j < 4; j++) for (int i = 0; i < 4; i++) r16[j * 4 + i] = i == j;
                write_mtx(c, r16, n, vd);
            } else if (grp == 0x06) {                     /* vmzero */
                write_mtx(c, r16, n, vd);
            } else if (grp == 0x07) {                     /* vmone */
                for (int i = 0; i < 16; i++) r16[i] = 1.0f;
                write_mtx(c, r16, n, vd);
            } else vfpu_fail(c, pc, w, "vfpu6 matrix op");
        } else vfpu_fail(c, pc, w, "vfpu6 op");
        break;
    }
    default:
        vfpu_fail(c, pc, w, "opcode");
    }
    reset_prefixes(c);
}
