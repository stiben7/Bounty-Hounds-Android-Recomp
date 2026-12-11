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

uint32_t *upscale_rgba(const uint32_t *src, int w, int h, int factor, int *ow, int *oh) {
    if (factor < 2) return 0;
    uint32_t *a = malloc((size_t)w * h * 16), *b = 0;
    if (!a) return 0;
    scale2x(src, w, h, a);
    *ow = w * 2; *oh = h * 2;
    if (factor >= 4) {
        b = malloc((size_t)w * h * 64);
        if (b) { scale2x(a, w * 2, h * 2, b); free(a); a = b; *ow = w * 4; *oh = h * 4; }
    }
    int has_alpha = 0;
    for (int i = 0; i < w * h && !has_alpha; i++) if ((src[i] >> 24) != 255) has_alpha = 1;
    if (has_alpha) smooth_alpha(a, *ow, *oh);
    return a;
}
