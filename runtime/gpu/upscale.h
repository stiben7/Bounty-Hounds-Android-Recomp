#pragma once
#include <stdint.h>

/* returns a malloc'd w*factor x h*factor image (factor 2..32;
   stored at no more than `keep` times the source, box-filtered down), or 0 */
uint32_t *upscale_rgba(const uint32_t *src, int w, int h, int factor, int keep, int alpha_data, int *ow, int *oh);
