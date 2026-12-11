#include "audio.h"

#include <string.h>

#define CHANNELS 8
#define RING 16384                       /* frames per channel (power of two) */
#define MAX_LAG 4096                     /* drop audio beyond this much latency */

typedef struct {
    int16_t buf[RING * 2];
    volatile uint32_t w, r;              /* frame counters; single producer, single consumer */
} Ring;

static Ring g_ring[CHANNELS];
float g_audio_volume = 1.0f;

void audio_submit(int ch, const int16_t *s, int frames, int mono, int lvol, int rvol) {
    if (ch < 0 || ch >= CHANNELS) return;
    Ring *q = &g_ring[ch];
    uint32_t w = q->w, r = __atomic_load_n(&q->r, __ATOMIC_ACQUIRE);
    if (w - r > MAX_LAG) {               /* consumer fell behind or is not running: drop the backlog */
        r = w - MAX_LAG / 2;
        __atomic_store_n(&q->r, r, __ATOMIC_RELEASE);
    }
    for (int i = 0; i < frames; i++) {
        int32_t l = mono ? s[i] : s[2 * i], rr = mono ? s[i] : s[2 * i + 1];
        uint32_t k = (w + (uint32_t)i) & (RING - 1);
        q->buf[2 * k] = (int16_t)((l * lvol) >> 15);
        q->buf[2 * k + 1] = (int16_t)((rr * rvol) >> 15);
    }
    __atomic_store_n(&q->w, w + (uint32_t)frames, __ATOMIC_RELEASE);
}

void audio_mix(int16_t *out, int frames) {
    static int32_t acc[8192 * 2];
    if (frames > 8192) frames = 8192;
    memset(acc, 0, (size_t)frames * 2 * sizeof acc[0]);
    for (int ch = 0; ch < CHANNELS; ch++) {
        Ring *q = &g_ring[ch];
        uint32_t r = q->r, w = __atomic_load_n(&q->w, __ATOMIC_ACQUIRE);
        uint32_t avail = w - r, n = avail < (uint32_t)frames ? avail : (uint32_t)frames;
        for (uint32_t i = 0; i < n; i++) {
            uint32_t k = (r + i) & (RING - 1);
            acc[2 * i] += q->buf[2 * k];
            acc[2 * i + 1] += q->buf[2 * k + 1];
        }
        __atomic_store_n(&q->r, r + n, __ATOMIC_RELEASE);
    }
    float g = g_audio_volume;
    for (int i = 0; i < frames * 2; i++) {
        int32_t v = (int32_t)((float)acc[i] * g);
        out[i] = (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
    }
}
