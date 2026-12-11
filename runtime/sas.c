/* sceSasCore: the PSP's software voice mixer, used by the game for sound
   effects and streamed sounds. 32 voices of VAG ADPCM (PSX SPU format) with
   pitch, stereo volume and an ADSR envelope, mixed into a "grain" of stereo
   16-bit samples per __sceSasCore call. Reverb is accepted and ignored.

   Envelope rates and curve modes follow the PSP's documented behaviour (as
   used by open-source PSP emulators): height runs 0..0x40000000 and steps
   once per output sample. */
#include <stdint.h>
#include <stdio.h>
#include <string.h>

#include "recomp.h"
#include "sas.h"

#define VOICES 32
#define HMAX 0x40000000

enum { M_LIN_INC, M_LIN_DEC, M_LIN_BENT, M_EXP_DEC, M_EXP_INC, M_DIRECT };
enum { E_OFF, E_ATTACK, E_DECAY, E_SUSTAIN, E_RELEASE };

typedef struct {
    /* source */
    uint32_t addr, size;
    int loop, noise, noise_freq;
    /* decoder */
    uint32_t cur, loop_start;
    int16_t blk[28];
    int blk_pos, blk_ok, ended;
    int32_t s1, s2;
    int16_t prev, now;               /* for interpolation */
    uint32_t frac;                   /* 12.12 position fraction */
    uint32_t noise_state;
    /* playback */
    int on, paused;
    int pitch, vl, vr;
    /* envelope */
    int estate;
    int64_t height;
    int ar, dr, sr, rr, am, dm, sm, rm;
    int64_t sl;
} Voice;

static struct {
    int grain, out_mode;
    Voice v[VOICES];
} S;

static const int k_coef[5][2] = {{0, 0}, {60, 0}, {115, -52}, {98, -55}, {122, -60}};

static void voice_reset_decoder(Voice *v) {
    v->cur = v->addr;
    v->loop_start = v->addr;
    v->blk_pos = 28;
    v->blk_ok = 0;
    v->ended = 0;
    v->s1 = v->s2 = 0;
    v->prev = v->now = 0;
    v->frac = 0;
}

static int decode_block(Voice *v) {
    if (v->ended || !v->addr) return 0;
    if (v->cur + 16 > v->addr + v->size) {
        if (v->loop) { v->cur = v->loop_start; }
        else { v->ended = 1; return 0; }
    }
    uint32_t a = v->cur;
    uint8_t h = MEM_R8(a), flags = MEM_R8(a + 1);
    if (flags == 7) { v->ended = 1; return 0; }          /* end marker block */
    if (flags & 4) v->loop_start = a;
    int shift = h & 15, pred = (h >> 4) & 7;
    if (pred > 4) pred = 0;
    if (shift > 12) shift = 9;
    for (int i = 0; i < 28; i++) {
        uint8_t b = MEM_R8(a + 2 + (uint32_t)(i / 2));
        int n = (i & 1) ? (b >> 4) : (b & 15);
        int32_t s = (int32_t)(int16_t)(uint16_t)(n << 12) >> shift;
        s += (v->s1 * k_coef[pred][0] + v->s2 * k_coef[pred][1]) >> 6;
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        v->s2 = v->s1;
        v->s1 = s;
        v->blk[i] = (int16_t)s;
    }
    v->cur = a + 16;
    if (flags & 1) {                                     /* end of data: loop or stop after this block */
        if ((flags & 2) || v->loop) v->cur = v->loop_start;
        else v->cur = v->addr + v->size;                 /* next fetch ends the voice */
    }
    v->blk_pos = 0;
    return 1;
}

static int16_t next_sample(Voice *v) {
    if (v->noise) {
        v->noise_state = v->noise_state * 1103515245u + 12345u;
        return (int16_t)(v->noise_state >> 16);
    }
    if (v->blk_pos >= 28 && !decode_block(v)) return 0;
    return v->blk[v->blk_pos++];
}

/* ------------------------------------------------------------ envelope */

static int64_t env_step(int64_t h, int mode, int rate) {
    switch (mode) {
    case M_LIN_INC: return h + rate;
    case M_LIN_DEC: return h - rate;
    case M_LIN_BENT: return h + (h < HMAX * 3LL / 4 ? rate : rate / 4);
    case M_EXP_DEC: { int64_t d = (h * (int64_t)(uint32_t)rate) >> 31; if (d < 1) d = 1; return h - d; }
    case M_EXP_INC: { int64_t d = ((HMAX - h) * (int64_t)(uint32_t)rate) >> 31; if (d < 1) d = 1; return h + d; }
    case M_DIRECT: return rate;
    }
    return h;
}

static void env_tick(Voice *v) {
    switch (v->estate) {
    case E_ATTACK:
        v->height = env_step(v->height, v->am, v->ar);
        if (v->height >= HMAX || v->am == M_DIRECT) { v->height = HMAX; v->estate = E_DECAY; }
        break;
    case E_DECAY:
        v->height = env_step(v->height, v->dm, v->dr);
        if (v->height <= v->sl) { v->height = v->sl; v->estate = E_SUSTAIN; }
        break;
    case E_SUSTAIN:
        v->height = env_step(v->height, v->sm, v->sr);
        if (v->height <= 0) { v->height = 0; }
        if (v->height > HMAX) v->height = HMAX;
        break;
    case E_RELEASE:
        v->height = env_step(v->height, v->rm, v->rr);
        if (v->height <= 0 || v->rr == 0x7FFFFFFF) { v->height = 0; v->estate = E_OFF; v->on = 0; }
        break;
    }
    if (v->height < 0) v->height = 0;
    if (v->height > HMAX) v->height = HMAX;
}

/* PSX-style packed ADSR (SetSimpleADSR) */
static int simple_rate(int n) {
    n &= 0x7F;
    if (n == 0x7F) return 0;
    int r = ((7 - (n & 3)) << 26) >> (n >> 2);
    return r ? r : 1;
}

static void set_simple(Voice *v, uint32_t e1, uint32_t e2) {
    v->ar = simple_rate((int)(e1 >> 8));
    v->am = (e1 & 0x8000) ? M_LIN_BENT : M_LIN_INC;
    int dn = (e1 >> 4) & 15;
    v->dr = dn ? (int)(0x80000000u >> dn) : 0x7FFFFFFF;
    v->dm = M_EXP_DEC;
    v->sl = (int64_t)((e1 & 15) + 1) << 26;
    v->sr = simple_rate((int)(e2 >> 6));
    switch ((e2 >> 13) & 7) {
    case 0: v->sm = M_LIN_INC; break;
    case 2: v->sm = M_LIN_DEC; break;
    case 4: v->sm = M_LIN_BENT; break;
    default: v->sm = M_EXP_DEC; break;
    }
    v->rm = (e2 & 0x20) ? M_EXP_DEC : M_LIN_DEC;
    int rn = e2 & 31;
    if (rn == 31) v->rr = 0;
    else if (v->rm == M_LIN_DEC) v->rr = rn == 30 ? 0x40000000 : rn == 29 ? 1 : (0x10000000 >> rn);
    else v->rr = rn ? (int)(0x80000000u >> rn) : 0x7FFFFFFF;
}

/* ------------------------------------------------------------------ api */

static Voice *voice(uint32_t i) { return i < VOICES ? &S.v[i] : 0; }

int sas_init(uint32_t core, int grain, int voices, int out_mode, int rate) {
    (void)core; (void)voices; (void)rate;
    memset(&S, 0, sizeof S);
    S.grain = grain > 0 && grain <= 2048 ? grain : 256;
    S.out_mode = out_mode;
    for (int i = 0; i < VOICES; i++) {
        Voice *v = &S.v[i];
        v->pitch = 0x1000;
        v->vl = v->vr = 0x1000;
        v->ar = 0x7FFFFFFF; v->am = M_DIRECT;
        v->dr = 0; v->dm = M_LIN_DEC;
        v->sl = HMAX; v->sr = 0; v->sm = M_LIN_DEC;
        v->rr = 0x7FFFFFFF; v->rm = M_LIN_DEC;
        v->noise_state = 0x1234567u + (uint32_t)i;
    }
    return 0;
}

int sas_set_voice(uint32_t vi, uint32_t addr, uint32_t size, int loop) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    int changed = v->addr != addr;
    v->addr = addr & 0x3FFFFFFFu;
    v->size = size;
    v->loop = loop;
    v->noise = 0;
    if (changed || !v->on) voice_reset_decoder(v);
    return 0;
}

int sas_set_noise(uint32_t vi, int freq) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    v->noise = 1;
    v->noise_freq = freq;
    return 0;
}

int sas_key_on(uint32_t vi) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    voice_reset_decoder(v);
    v->on = 1;
    v->paused = 0;
    v->estate = E_ATTACK;
    v->height = 0;
    return 0;
}

int sas_key_off(uint32_t vi) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    if (v->on) v->estate = E_RELEASE;
    return 0;
}

int sas_set_pitch(uint32_t vi, int pitch) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    v->pitch = pitch < 0 ? 0 : pitch > 0x4000 ? 0x4000 : pitch;
    return 0;
}

int sas_set_volume(uint32_t vi, int l, int r) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    v->vl = l; v->vr = r;
    return 0;
}

int sas_set_adsr(uint32_t vi, int flag, int a, int d, int s, int r) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    if (flag & 1) v->ar = a;
    if (flag & 2) v->dr = d;
    if (flag & 4) v->sr = s;
    if (flag & 8) v->rr = r;
    return 0;
}

int sas_set_adsr_mode(uint32_t vi, int flag, int a, int d, int s, int r) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    if (flag & 1) v->am = a;
    if (flag & 2) v->dm = d;
    if (flag & 4) v->sm = s;
    if (flag & 8) v->rm = r;
    return 0;
}

int sas_set_sl(uint32_t vi, int level) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    v->sl = level;
    return 0;
}

int sas_set_simple_adsr(uint32_t vi, uint32_t e1, uint32_t e2) {
    Voice *v = voice(vi);
    if (!v) return (int)0x80420010;
    set_simple(v, e1, e2);
    return 0;
}

int sas_get_height(uint32_t vi) { Voice *v = voice(vi); return v ? (int)v->height : 0; }

uint32_t sas_end_flags(void) {
    uint32_t m = 0;
    for (int i = 0; i < VOICES; i++) if (!S.v[i].on) m |= 1u << i;
    return m;
}

uint32_t sas_pause_flags(void) {
    uint32_t m = 0;
    for (int i = 0; i < VOICES; i++) if (S.v[i].paused) m |= 1u << i;
    return m;
}

void sas_set_pause(uint32_t mask, int pause) {
    for (int i = 0; i < VOICES; i++) if (mask & (1u << i)) S.v[i].paused = pause;
}

int sas_grain(void) { return S.grain; }

/* mix one grain; mix != 0 adds to the existing buffer scaled by lvol/rvol (0..0x1000) */
void sas_core(uint32_t out, int mix, int lvol, int rvol) {
    static int32_t acc[2048 * 2];
    int n = S.grain;
    memset(acc, 0, (size_t)n * 2 * sizeof acc[0]);
    for (int i = 0; i < VOICES; i++) {
        Voice *v = &S.v[i];
        if (!v->on || v->paused) continue;
        for (int k = 0; k < n; k++) {
            v->frac += (uint32_t)v->pitch;
            while (v->frac >= 0x1000) {
                v->frac -= 0x1000;
                v->prev = v->now;
                v->now = next_sample(v);
            }
            int32_t s = v->prev + (((int32_t)v->now - v->prev) * (int32_t)v->frac >> 12);
            env_tick(v);
            s = (int32_t)(((int64_t)s * (v->height >> 15)) >> 15);
            acc[2 * k] += (s * v->vl) >> 12;
            acc[2 * k + 1] += (s * v->vr) >> 12;
            if (v->ended && v->blk_pos >= 28 && !v->noise) { v->on = 0; v->estate = E_OFF; v->height = 0; break; }
            if (!v->on) break;
        }
    }
    for (int k = 0; k < n * 2; k++) {
        int32_t s = acc[k];
        if (mix) {
            int16_t old = (int16_t)MEM_R16(out + (uint32_t)k * 2);
            s = ((old * ((k & 1) ? rvol : lvol)) >> 12) + s;
        }
        if (s > 32767) s = 32767;
        if (s < -32768) s = -32768;
        MEM_W16(out + (uint32_t)k * 2, (uint16_t)(int16_t)s);
    }
}
