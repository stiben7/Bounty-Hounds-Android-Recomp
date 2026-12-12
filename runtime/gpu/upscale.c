/* Texture upscaling for UI art and fonts: Scale2x (EPX), run once for 2x
   and twice for 4x. It only rounds off edges between flat colour areas, so
   text and icons get smooth diagonals instead of blocky steps, while
   gradients and photos come through unchanged. Colours count as equal
   within a small tolerance, so lightly dithered art still gets the effect. */
#include <stdlib.h>
#include <string.h>

#include "upscale.h"

static int same(uint32_t a, uint32_t b) {
    if (a == b) return 1;
    int d = 0;
    for (int i = 0; i < 32; i += 8) {
        int x = (int)((a >> i) & 255) - (int)((b >> i) & 255);
        d += x < 0 ? -x : x;
    }
    return d < 24;
}

static void scale2x(const uint32_t *src, int w, int h, uint32_t *dst) {
    for (int y = 0; y < h; y++) {
        const uint32_t *row = src + y * w, *up = src + (y > 0 ? y - 1 : y) * w, *dn = src + (y < h - 1 ? y + 1 : y) * w;
        uint32_t *o0 = dst + (2 * y) * (2 * w), *o1 = o0 + 2 * w;
        for (int x = 0; x < w; x++) {
            uint32_t P = row[x], A = up[x], D = dn[x];
            uint32_t C = row[x > 0 ? x - 1 : x], B = row[x < w - 1 ? x + 1 : x];
            uint32_t e0 = P, e1 = P, e2 = P, e3 = P;
            if (!same(C, B) && !same(A, D)) {
                if (same(A, C)) e0 = A;
                if (same(A, B)) e1 = B;
                if (same(D, C)) e2 = C;
                if (same(D, B)) e3 = D;
            }
            o0[2 * x] = e0; o0[2 * x + 1] = e1;
            o1[2 * x] = e2; o1[2 * x + 1] = e3;
        }
    }
}

/* fonts and icons: give fully transparent texels the colour of an opaque
   neighbour (so blending never pulls in black), then soften the alpha with
   a 3x3 tent so letter edges come out anti-aliased instead of stepped */
static void smooth_alpha(uint32_t *p, int w, int h) {
    uint32_t *tmp = malloc((size_t)w * h * 4);
    if (!tmp) return;
    memcpy(tmp, p, (size_t)w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint32_t *o = &p[y * w + x];
            if (*o >> 24) continue;
            for (int k = 0; k < 8; k++) {
                static const int dx[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, dy[8] = {0, 0, -1, 1, -1, -1, 1, 1};
                int nx = x + dx[k], ny = y + dy[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                uint32_t n = tmp[ny * w + nx];
                if (n >> 24) { *o = n & 0x00FFFFFFu; break; }
            }
        }
    memcpy(tmp, p, (size_t)w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            int sum = 0, wt = 0;
            for (int j = -1; j <= 1; j++)
                for (int i = -1; i <= 1; i++) {
                    int nx = x + i, ny = y + j;
                    if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                    int k = (i ? 1 : 2) * (j ? 1 : 2);
                    sum += (int)(tmp[ny * w + nx] >> 24) * k; wt += k;
                }
            p[y * w + x] = (p[y * w + x] & 0x00FFFFFFu) | (uint32_t)(sum / wt) << 24;
        }
    free(tmp);
}

/* fully transparent texels take an opaque neighbour's colour (source
   resolution, before scaling), so later filtering never pulls in black */
static void fill_transparent(uint32_t *p, int w, int h) {
    uint32_t *tmp = malloc((size_t)w * h * 4);
    if (!tmp) return;
    memcpy(tmp, p, (size_t)w * h * 4);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++) {
            uint32_t *o = &p[y * w + x];
            if (*o >> 24) continue;
            for (int k = 0; k < 8; k++) {
                static const int dx[8] = {-1, 1, 0, 0, -1, 1, -1, 1}, dy[8] = {0, 0, -1, 1, -1, -1, 1, 1};
                int nx = x + dx[k], ny = y + dy[k];
                if (nx < 0 || ny < 0 || nx >= w || ny >= h) continue;
                uint32_t n = tmp[ny * w + nx];
                if (n >> 24) { *o = n & 0x00FFFFFFu; break; }
            }
        }
    free(tmp);
}

/* box filter by an integer factor: supersampled edges */
static uint32_t *downsample(const uint32_t *src, int w, int h, int k) {
    int ow = w / k, oh = h / k;
    uint32_t *d = malloc((size_t)ow * oh * 4);
    if (!d) return 0;
    for (int y = 0; y < oh; y++)
        for (int x = 0; x < ow; x++) {
            uint32_t acc[4] = {0, 0, 0, 0};
            for (int j = 0; j < k; j++) {
                const uint32_t *row = src + (size_t)(y * k + j) * w + x * k;
                for (int i = 0; i < k; i++)
                    for (int c = 0; c < 4; c++) acc[c] += (row[i] >> (8 * c)) & 255;
            }
            uint32_t n = (uint32_t)(k * k), v = 0;
            for (int c = 0; c < 4; c++) v |= ((acc[c] + n / 2) / n) << (8 * c);
            d[(size_t)y * ow + x] = v;
        }
    return d;
}

/* factor: 2..32 (power of two), the Scale2x work resolution. The result is
   stored at no more than `keep` times the source; anything above that is
   box-filtered down, which turns the extra passes into smoother edges. */
uint32_t *upscale_rgba(const uint32_t *src, int w, int h, int factor, int keep, int alpha_data, int *ow, int *oh) {
    if (factor < 2) return 0;
    while (factor > 2 && (int64_t)w * h * factor * factor * 4 > (64 << 20)) factor >>= 1;   /* work size cap */
    int has_alpha = 0;
    /* alpha_data: alpha holds something else (it is ignored when drawn), so the
       colours of "transparent" texels are real detail: scale them as they are */
    for (int i = 0; i < w * h && !has_alpha && !alpha_data; i++) if ((src[i] >> 24) != 255) has_alpha = 1;
    uint32_t *a = malloc((size_t)w * h * 4);
    if (!a) return 0;
    memcpy(a, src, (size_t)w * h * 4);
    if (has_alpha) fill_transparent(a, w, h);
    int cw = w, ch = h;
    for (int f = 1; f < factor; f *= 2) {
        uint32_t *b = malloc((size_t)cw * ch * 16);
        if (!b) break;
        scale2x(a, cw, ch, b);
        free(a); a = b; cw *= 2; ch *= 2;
    }
    int cur = cw / w;
    if (keep < 2) keep = 2;
    if (cur > keep) {
        uint32_t *d = downsample(a, cw, ch, cur / keep);
        if (d) { free(a); a = d; cw = w * keep; ch = h * keep; }
    } else if (has_alpha) smooth_alpha(a, cw, ch);       /* not supersampled: soften the alpha steps */
    *ow = cw; *oh = ch;
    return a;
}
