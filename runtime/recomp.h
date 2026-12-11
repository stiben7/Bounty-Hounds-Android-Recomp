/* Shared definitions for recompiled PSP code and the native runtime. */
#pragma once
#include <math.h>
#include <stdint.h>
#include <string.h>

typedef union { float f; uint32_t u; } FReg;

typedef struct Ctx {
    uint32_t r[32];
    uint32_t hi, lo;
    FReg f[32];
    uint32_t fcr31;
    int fcc;
    uint32_t ic;              /* interrupt-control flag (mfic/mtic) */
    float v[128];             /* VFPU registers */
    uint32_t vfpu_ctrl[16];
    void *thread;             /* runtime thread that owns this context */
    uint32_t ret_to;          /* where the last guest return went (see codegen chk) */
} Ctx;

typedef struct { uint32_t addr; void (*fn)(Ctx *); } FuncEntry;
typedef struct { uint32_t stub; const char *lib; uint32_t nid; } ImportEntry;

extern uint8_t *g_mem;        /* host base of the 512 MB guest window */
extern const FuncEntry g_func_table[];
extern const unsigned g_func_count;
extern const ImportEntry g_imports[];
extern const unsigned g_import_count;
extern const uint32_t g_image_base, g_image_size, g_module_entry, g_module_gp;

/* Guest addresses: user RAM 0x08800000, VRAM 0x04000000, plus the cached/
   uncached/kernel mirrors, all folded by masking to 29 bits. */
#define GADDR(a) ((uint32_t)(a) & 0x1FFFFFFFu)
static inline void *MEM_PTR(uint32_t a) { return g_mem + GADDR(a); }
static inline uint8_t MEM_R8(uint32_t a) { return g_mem[GADDR(a)]; }
static inline uint16_t MEM_R16(uint32_t a) { uint16_t v; memcpy(&v, g_mem + GADDR(a), 2); return v; }
static inline uint32_t MEM_R32(uint32_t a) { uint32_t v; memcpy(&v, g_mem + GADDR(a), 4); return v; }
static inline void MEM_W8(uint32_t a, uint8_t v) { g_mem[GADDR(a)] = v; }
static inline void MEM_W16(uint32_t a, uint16_t v) { memcpy(g_mem + GADDR(a), &v, 2); }
static inline void MEM_W32(uint32_t a, uint32_t v) { memcpy(g_mem + GADDR(a), &v, 4); }

/* little-endian unaligned word halves */
static inline uint32_t MEM_LWL(uint32_t rt, uint32_t a) {
    uint32_t sh = (a & 3) * 8, w = MEM_R32(a & ~3u);
    return (rt & (0x00FFFFFFu >> sh)) | (w << (24 - sh));
}
static inline uint32_t MEM_LWR(uint32_t rt, uint32_t a) {
    uint32_t sh = (a & 3) * 8, w = MEM_R32(a & ~3u);
    return (rt & ~(0xFFFFFFFFu >> sh)) | (w >> sh);
}
static inline void MEM_SWL(uint32_t a, uint32_t rt) {
    uint32_t sh = (a & 3) * 8, w = MEM_R32(a & ~3u);
    MEM_W32(a & ~3u, (w & ~(0xFFFFFFFFu >> (24 - sh))) | (rt >> (24 - sh)));
}
static inline void MEM_SWR(uint32_t a, uint32_t rt) {
    uint32_t sh = (a & 3) * 8, w = MEM_R32(a & ~3u);
    MEM_W32(a & ~3u, (w & ~(0xFFFFFFFFu << sh)) | (rt << sh));
}

static inline uint32_t ROTR32(uint32_t v, uint32_t s) { s &= 31; return s ? (v >> s) | (v << (32 - s)) : v; }
static inline uint32_t CLZ32(uint32_t v) { return v ? (uint32_t)__builtin_clz(v) : 32u; }
static inline uint32_t BSWAP32(uint32_t v) { return __builtin_bswap32(v); }
static inline uint32_t WSBH32(uint32_t v) { return ((v & 0x00FF00FFu) << 8) | ((v >> 8) & 0x00FF00FFu); }
static inline uint32_t BITREV32(uint32_t v) {
    v = ((v >> 1) & 0x55555555u) | ((v & 0x55555555u) << 1);
    v = ((v >> 2) & 0x33333333u) | ((v & 0x33333333u) << 2);
    v = ((v >> 4) & 0x0F0F0F0Fu) | ((v & 0x0F0F0F0Fu) << 4);
    return BSWAP32(v);
}

static inline void recomp_div(Ctx *c, int32_t a, int32_t b) {
    if (b == 0) { c->lo = a < 0 ? 1u : 0xFFFFFFFFu; c->hi = (uint32_t)a; }
    else if (a == INT32_MIN && b == -1) { c->lo = (uint32_t)INT32_MIN; c->hi = 0; }
    else { c->lo = (uint32_t)(a / b); c->hi = (uint32_t)(a % b); }
}
static inline void recomp_divu(Ctx *c, uint32_t a, uint32_t b) {
    if (b == 0) { c->lo = 0xFFFFFFFFu; c->hi = a; }
    else { c->lo = a / b; c->hi = a % b; }
}

/* float -> int32 with the PSP's saturation (NaN and overflow give INT32_MAX) */
static inline int32_t sat_i32(double d) {
    if (d != d || d >= 2147483647.0) return INT32_MAX;
    if (d <= -2147483648.0) return INT32_MIN;
    return (int32_t)d;
}
static inline int32_t cvt_w_round(float x) { return sat_i32(nearbyint(x)); }
static inline int32_t cvt_w_trunc(float x) { return sat_i32(trunc(x)); }
static inline int32_t cvt_w_ceil(float x) { return sat_i32(ceil(x)); }
static inline int32_t cvt_w_floor(float x) { return sat_i32(floor(x)); }
static inline int32_t cvt_w_cur(Ctx *c, float x) {
    switch (c->fcr31 & 3) {
    case 1: return cvt_w_trunc(x);
    case 2: return cvt_w_ceil(x);
    case 3: return cvt_w_floor(x);
    default: return cvt_w_round(x);
    }
}
/* c.cond.s: bit0 unordered, bit1 equal, bit2 less */
static inline int fcmp(float a, float b, int cond) {
    int un = (a != a) || (b != b);
    return ((cond & 1) && un) || ((cond & 2) && !un && a == b) || ((cond & 4) && !un && a < b);
}
static inline uint32_t recomp_cfc1(Ctx *c, int n) {
    return n == 31 ? ((c->fcr31 & ~(1u << 23)) | ((uint32_t)c->fcc << 23)) : (n == 0 ? 0x00003351u : 0u);
}
static inline void recomp_ctc1(Ctx *c, int n, uint32_t v) {
    if (n == 31) { c->fcr31 = v; c->fcc = (v >> 23) & 1; }
}

/* runtime services (runtime/*.c) */
void recomp_call_indirect(Ctx *c, uint32_t addr);
void recomp_bad_call(Ctx *c, uint32_t addr);
void recomp_bad_branch(Ctx *c, uint32_t addr);
void recomp_unhandled(Ctx *c, uint32_t pc, uint32_t word);
void recomp_syscall(Ctx *c, uint32_t pc, uint32_t code);
void recomp_break(Ctx *c, uint32_t pc);
void recomp_special2(Ctx *c, uint32_t pc, uint32_t word);
void recomp_cop0(Ctx *c, uint32_t pc, uint32_t word);
void vfpu_exec(Ctx *c, uint32_t pc, uint32_t word);
int vfpu_cc(Ctx *c, int n);
void hle_call(Ctx *c, unsigned import_index);
