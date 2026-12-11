#pragma once
#include <stdint.h>

/* returns a malloc'd w*factor x h*factor image (factor 2 or 4), or 0 */
uint32_t *upscale_rgba(const uint32_t *src, int w, int h, int factor, int *ow, int *oh);
