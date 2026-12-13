#pragma once
#include <stdint.h>

#include "recomp.h"

typedef struct {
    const char *disc_root;      /* extracted UMD (the folder holding PSP_GAME) */
    const char *save_root;      /* stands in for the memory stick (ms0:) */
    const char *lbn_map;        /* sector table of the disc, for raw sector reads */
    int verbose, trace;
} HleConfig;

/* counters the performance overlay will read */
typedef struct {
    uint64_t calls, frames, ge_lists, ge_commands, ge_prims, audio_buffers, bytes_read, files_opened;
} HleStats;

/* PSP button bits (PSP_CTRL_*) and analog stick, written by the host input layer */
/* latched: buttons pressed since the game last read the pad, so taps shorter than a frame still count */
/* rx, ry: right stick (-1..1), not a PSP input: drives the camera */
typedef struct { uint32_t buttons; uint8_t lx, ly; uint32_t latched; float rx, ry; } HleInput;

extern HleConfig g_hle;
extern HleStats g_hle_stats;
extern HleInput g_hle_input;

void hle_init(void);
