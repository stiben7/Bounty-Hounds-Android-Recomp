/* Native implementations of the PSP system calls Bounty Hounds imports.

   Each import stub in generated/imports.c calls hle_call(c, index); the NID
   picks a handler here. Arguments arrive in a0-a3, t0-t3 (r4..r11), results
   go to v0 (and v1 for 64-bit values). Names are for logging only.

   Kernel objects live in kernel.c; this file adapts the PSP calling
   convention to it and implements the device-level services (files on the
   extracted disc, display, GE command lists, audio pacing, controls). */
#define _GNU_SOURCE
#include <dirent.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <strings.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <time.h>
#include <unistd.h>

#include "hle.h"
#include "kernel.h"
#include "gpu/gpu.h"
#include "audio.h"
#include "sas.h"
#include "atrac.h"
#include "mpeg.h"

#define A0 c->r[4]
#define A1 c->r[5]
#define A2 c->r[6]
#define A3 c->r[7]
#define T0 c->r[8]
#define T1 c->r[9]
#define RET(v) (c->r[2] = (uint32_t)(v))
#define RET64(v) do { uint64_t _v = (v); c->r[2] = (uint32_t)_v; c->r[3] = (uint32_t)(_v >> 32); } while (0)

#define ERR_NOFILE 0x80010002u
#define ERR_BADF   0x80010009u
#define ERR_EXIST  0x80010011u

HleConfig g_hle = {"disc", "save", "lbn_map.txt", 0, 0};
HleStats g_hle_stats;

static const char *gstr(uint32_t a) { return a ? (const char *)MEM_PTR(a) : "(null)"; }

/* ------------------------------------------------------------ guest printf */

/* PSP EABI passes variadic integer arguments in a1..a3, t0..t3 */
static void guest_printf(Ctx *c, const char *fmt, int first_reg, char *out, size_t cap) {
    int reg = first_reg;
    size_t o = 0;
    for (const char *p = fmt; *p && o + 1 < cap; p++) {
        if (*p != '%') { out[o++] = *p; continue; }
        char spec[16] = "%";
        int k = 1;
        p++;
        while (*p && strchr("-+ #0123456789.lhz", *p) && k < 12) { if (*p != 'l' && *p != 'h' && *p != 'z') spec[k++] = *p; p++; }
        if (!*p) break;
        uint32_t arg = reg <= 11 ? c->r[reg] : 0;
        spec[k++] = *p; spec[k] = 0;
        int n = 0;
        switch (*p) {
        case 'd': case 'i': case 'u': case 'x': case 'X': case 'o': case 'c':
            n = snprintf(out + o, cap - o, spec, arg); reg++; break;
        case 'p': n = snprintf(out + o, cap - o, "%08x", arg); reg++; break;
        case 's': n = snprintf(out + o, cap - o, spec, gstr(arg)); reg++; break;
        case '%': out[o++] = '%'; continue;
        default: n = snprintf(out + o, cap - o, "<%%%c>", *p); reg++; break;
        }
        if (n > 0) o += (size_t)n < cap - o ? (size_t)n : cap - o - 1;
    }
    out[o] = 0;
}

/* ----------------------------------------------------------------- files */

/* raw-sector files (sce_lbn...) are windows [base, base+limit) into an extracted file */
typedef struct { int used, fd; DIR *dir; char path[512]; int64_t async_result; int async_pending; int64_t base, limit; } HFile;
static HFile g_files[64];

/* disc0:/x, umd0:/x, host0:/x -> <disc>/x ; ms0:/x -> <save>/x */
static int map_path(const char *gp, char *out, size_t cap) {
    const char *colon = strchr(gp, ':');
    const char *root = g_hle.disc_root, *rest = gp;
    if (colon) {
        size_t dl = (size_t)(colon - gp);
        if (dl >= 2 && !strncasecmp(gp, "ms", 2)) root = g_hle.save_root;
        else if (dl >= 5 && !strncasecmp(gp, "flash", 5)) return 0;
        rest = colon + 1;
    }
    while (*rest == '/') rest++;
    snprintf(out, cap, "%s/%s", root, rest);
    return 1;
}

/* ISO9660 names are case-insensitive: when an exact open fails, resolve each
   path component against the directory listing */
static int fix_case(char *path) {
    char work[512], built[512];
    snprintf(work, sizeof work, "%s", path);
    size_t root_len = strlen(g_hle.disc_root);
    if (strncmp(work, g_hle.disc_root, root_len) != 0) return 0;
    snprintf(built, sizeof built, "%s", g_hle.disc_root);
    char *save = 0;
    for (char *tok = strtok_r(work + root_len, "/", &save); tok; tok = strtok_r(0, "/", &save)) {
        DIR *d = opendir(built);
        if (!d) return 0;
        struct dirent *e;
        int found = 0;
        while ((e = readdir(d))) {
            if (!strcasecmp(e->d_name, tok)) {
                size_t bl = strlen(built);
                snprintf(built + bl, sizeof built - bl, "/%s", e->d_name);
                found = 1;
                break;
            }
        }
        closedir(d);
        if (!found) return 0;
    }
    snprintf(path, 512, "%s", built);
    return 1;
}

/* lbn_map.txt (tools/iso_lbn_map.py): "<lba> <size> <path>" for every file on the disc */
typedef struct { uint32_t lba, size; char path[160]; } LbnEntry;
static LbnEntry *g_lbn;
static int g_lbn_count;

static void load_lbn_map(void) {
    FILE *f = fopen(g_hle.lbn_map, "r");
    if (!f) { fprintf(stderr, "[io] no %s: raw sector reads will fail\n", g_hle.lbn_map); return; }
    int cap = 256;
    g_lbn = malloc(sizeof *g_lbn * cap);
    LbnEntry e;
    while (fscanf(f, "%u %u %159[^\n]", &e.lba, &e.size, e.path) == 3) {
        if (g_lbn_count == cap) g_lbn = realloc(g_lbn, sizeof *g_lbn * (cap *= 2));
        g_lbn[g_lbn_count++] = e;
    }
    fclose(f);
}

/* disc0:/sce_lbn0x5f00_size0x9cc000 -> file holding sector 0x5f00, window offset and length */
static int map_lbn(const char *gp, char *out, size_t cap, int64_t *base, int64_t *limit) {
    const char *p = strstr(gp, "sce_lbn");
    unsigned lba, size;
    if (!p || sscanf(p, "sce_lbn%x_size%x", &lba, &size) != 2) return 0;
    for (int i = 0; i < g_lbn_count; i++) {
        LbnEntry *e = &g_lbn[i];
        uint64_t start = e->lba, end = start + (e->size + 2047) / 2048;
        if (lba >= start && lba < (end > start ? end : start + 1)) {
            snprintf(out, cap, "%s/%s", g_hle.disc_root, e->path);
            *base = (int64_t)(lba - e->lba) * 2048;
            *limit = size;
            return 1;
        }
    }
    fprintf(stderr, "[io] no file holds sector %x\n", lba);
    return -1;
}

static HFile *hfile(uint32_t fd) {
    if (fd >= 64 || !g_files[fd].used) return 0;
    return &g_files[fd];
}

static int alloc_fd(void) {
    for (int i = 3; i < 64; i++) if (!g_files[i].used) { memset(&g_files[i], 0, sizeof g_files[i]); g_files[i].used = 1; return i; }
    return -1;
}

/* The level being played: the last *.kxn the game opened out of an XPK
   archive, e.g. "geez/1qs_g01a.kxn" (the hub) or "geez/1gz_g01a.kxn". The game
   reads archives by raw sector, so the name comes from the archive's index
   (0x0C: count * 0x80-byte entries, name[64] then start sector at +0x48). */
char g_hle_level[64];
static struct { char path[512]; uint32_t n; uint8_t *idx; } g_xpk[8];

static void xpk_note_level(int fd, const char *path, int64_t base) {
    size_t len = strlen(path);
    if (len < 4 || strcmp(path + len - 4, ".xpk")) return;
    int k = 0;
    while (k < 8 && g_xpk[k].idx && strcmp(g_xpk[k].path, path)) k++;
    if (k == 8) return;
    if (!g_xpk[k].idx) {
        uint8_t hdr[12];
        if (pread(fd, hdr, 12, 0) != 12 || memcmp(hdr, "XPK0100", 8)) return;
        uint32_t n; memcpy(&n, hdr + 8, 4);
        if (n == 0 || n > 65536) return;
        uint8_t *idx = malloc((size_t)n * 0x80);
        if (!idx) return;
        if (pread(fd, idx, (size_t)n * 0x80, 12) != (ssize_t)((size_t)n * 0x80)) { free(idx); return; }
        snprintf(g_xpk[k].path, sizeof g_xpk[k].path, "%s", path);
        g_xpk[k].n = n; g_xpk[k].idx = idx;
    }
    uint32_t sector = (uint32_t)(base / 2048);
    for (uint32_t i = 0; i < g_xpk[k].n; i++) {
        const uint8_t *e = g_xpk[k].idx + (size_t)i * 0x80;
        uint32_t st; memcpy(&st, e + 0x48, 4);
        if (st != sector) continue;
        char name[65]; memcpy(name, e, 64); name[64] = 0;
        size_t nl = strlen(name);
        if (nl > 4 && !strcmp(name + nl - 4, ".kxn") && strcmp(name, g_hle_level)) {
            snprintf(g_hle_level, sizeof g_hle_level, "%s", name);
            fprintf(stderr, "[level] %s\n", g_hle_level);
        }
        return;
    }
}

static int io_open(const char *gp, uint32_t flags) {
    char path[512];
    int64_t base = 0, limit = -1;
    int lbn = map_lbn(gp, path, sizeof path, &base, &limit);
    if (lbn < 0 || (!lbn && !map_path(gp, path, sizeof path))) return (int)ERR_NOFILE;
    int of = 0;
    switch (flags & 3) { case 1: of = O_RDONLY; break; case 2: of = O_WRONLY; break; default: of = O_RDWR; }
    if (flags & 0x0100) of |= O_APPEND;
    if (flags & 0x0200) of |= O_CREAT;
    if (flags & 0x0400) of |= O_TRUNC;
    if (flags & 0x0800) of |= O_EXCL;
    int fd = open(path, of, 0644);
    if (fd < 0 && errno == ENOENT && fix_case(path)) fd = open(path, of, 0644);
    if (fd < 0) {
        if (g_hle.verbose) fprintf(stderr, "[io] open %s -> %s failed (%s)\n", gp, path, strerror(errno));
        return errno == EEXIST ? (int)ERR_EXIST : (int)ERR_NOFILE;
    }
    int id = alloc_fd();
    if (id < 0) { close(fd); return (int)ERR_BADF; }
    g_files[id].fd = fd;
    g_files[id].base = base;
    g_files[id].limit = limit;
    if (base) lseek(fd, base, SEEK_SET);
    snprintf(g_files[id].path, sizeof g_files[id].path, "%s", path);
    g_hle_stats.files_opened++;
    if (g_hle.verbose) fprintf(stderr, "[io] open %s -> fd %d\n", gp, id);
    if (lbn && base) xpk_note_level(fd, path, base);
    return id;
}

static void fill_stat(uint8_t *st, const struct stat *s) {
    memset(st, 0, 0x58);
    int dir = S_ISDIR(s->st_mode);
    uint32_t mode = (dir ? 0x1000u : 0x2000u) | 0x1FFu, attr = dir ? 0x10u : 0x20u;
    uint64_t size = (uint64_t)s->st_size;
    memcpy(st + 0, &mode, 4);
    memcpy(st + 4, &attr, 4);
    memcpy(st + 8, &size, 8);
    struct tm tm;
    time_t t = s->st_mtime;
    localtime_r(&t, &tm);
    uint16_t dt[8] = {(uint16_t)(tm.tm_year + 1900), (uint16_t)(tm.tm_mon + 1), (uint16_t)tm.tm_mday,
                      (uint16_t)tm.tm_hour, (uint16_t)tm.tm_min, (uint16_t)tm.tm_sec, 0, 0};
    for (int k = 0; k < 3; k++) memcpy(st + 16 + k * 16, dt, 16);
}

static int64_t io_read(uint32_t fd, uint32_t buf, uint32_t size) {
    HFile *f = hfile(fd);
    if (!f || f->dir) return (int32_t)ERR_BADF;
    if (f->limit >= 0) {
        int64_t pos = lseek(f->fd, 0, SEEK_CUR) - f->base, left = f->limit - pos;
        if (left < (int64_t)size) size = left > 0 ? (uint32_t)left : 0;
    }
    ssize_t n = read(f->fd, MEM_PTR(buf), size);
    if (n > 0) g_hle_stats.bytes_read += (uint64_t)n;
    return n < 0 ? (int32_t)ERR_BADF : n;
}

/* ------------------------------------------------------------- GE lists */

/* The GE consumes display lists built by the game's graphics library. Until
   the Vulkan backend lands, lists are walked (so JUMP/CALL/RET, stalls and
   the FINISH/SIGNAL callbacks behave) but nothing is drawn. */
typedef struct {
    int used, id, done;
    uint32_t pc, stall, base, offset;
    uint32_t stack[32];
    int sp;
    uint32_t cbid, arg;
} GeList;
static GeList g_lists[16];
static int g_next_list = 1;
static uint32_t g_ge_cb[4];        /* signal func, signal arg, finish func, finish arg */
static int g_ge_cb_set;

/* lock NOT held (runs guest callbacks) */
static void ge_call_back(Ctx *c, uint32_t func, uint32_t a0, uint32_t a1, uint32_t a2) {
    if (!func) return;
    Ctx saved = *c;
    c->r[4] = a0; c->r[5] = a1; c->r[6] = a2;
    c->r[31] = 0;
    recomp_call_indirect(c, func);
    *c = saved;
}

void ge_flush(void);
static void ge_walk_list(Ctx *c, GeList *l);
static void ge_walk(Ctx *c, GeList *l) { ge_walk_list(c, l); ge_flush(); }
static void ge_walk_list(Ctx *c, GeList *l) {
    int budget = 1 << 22;
    while (!l->done && budget-- > 0) {
        if (l->stall && l->pc == l->stall) return;
        uint32_t cmd = MEM_R32(l->pc);
        uint32_t op = cmd >> 24, arg = cmd & 0xFFFFFF;
        uint32_t here = l->pc;
        l->pc += 4;
        g_hle_stats.ge_commands++;
        switch (op) {
        case 0x10: l->base = (arg << 8) & 0x0F000000u; break;                       /* BASE */
        case 0x13: l->offset = arg << 8; break;                                      /* OFFSET */
        case 0x08: l->pc = ((l->base | arg) + l->offset) & ~3u; break;               /* JUMP */
        case 0x0A:                                                                   /* CALL */
            if (l->sp < 32) l->stack[l->sp++] = l->pc;
            l->pc = ((l->base | arg) + l->offset) & ~3u;
            break;
        case 0x0B: if (l->sp) l->pc = l->stack[--l->sp]; break;                     /* RET */
        case 0x0E: {                                                                 /* SIGNAL */
            uint32_t next = MEM_R32(l->pc);
            if ((next >> 24) == 0x0C) {                                              /* SIGNAL+END */
                l->pc += 4;
                if (g_ge_cb_set) ge_flush(), ge_call_back(c, g_ge_cb[0], arg & 0xFFFF, g_ge_cb[1], here);
            }
            break;
        }
        case 0x0F: {                                                                 /* FINISH */
            uint32_t next = MEM_R32(l->pc);
            if ((next >> 24) == 0x0C) {
                l->done = 1;
                g_hle_stats.ge_lists++;
                if (g_ge_cb_set) ge_flush(), ge_call_back(c, g_ge_cb[2], arg & 0xFFFF, g_ge_cb[3], here);
            }
            break;
        }
        case 0x0C: l->done = 1; g_hle_stats.ge_lists++; break;                      /* END */
        case 0x04: g_hle_stats.ge_prims++; ge_command(here, cmd, l->base, l->offset); break;
        default: ge_command(here, cmd, l->base, l->offset); break;
        }
    }
}

/* ----------------------------------------------------------------- audio */

typedef struct { int reserved; uint32_t samples, format; uint64_t next_us; } AudioCh;
static AudioCh g_audio[8];

/* blocks the calling guest thread for the length of one buffer: the game's
   mixer threads use these calls as their clock */
static int audio_output(Ctx *c, int ch, int blocking, uint32_t lvol, uint32_t rvol, uint32_t buf) {
    if (ch < 0 || ch >= 8 || !g_audio[ch].reserved) return (int)0x80260003;
    AudioCh *a = &g_audio[ch];
    if (buf && a->samples && a->samples <= 4096) {
        int mono = (a->format & 0x10) != 0;
        audio_submit(ch, (const int16_t *)MEM_PTR(buf), (int)a->samples, mono, (int)(lvol & 0xFFFF), (int)(rvol & 0xFFFF));
    }
    /* the mixer may run up to AUDIO_LEAD_US ahead of playback, so a busy frame on
       the game thread does not starve the output (which crackles) */
    const uint64_t AUDIO_LEAD_US = 50000;
    uint64_t dur = (uint64_t)a->samples * 1000000ull / 44100ull, now = k_now_us();
    if (a->next_us > now + dur + AUDIO_LEAD_US && !blocking) return (int)0x80260002;  /* busy */
    if (a->next_us > now + AUDIO_LEAD_US) {
        k_lock();
        k_delay(a->next_us - AUDIO_LEAD_US - now, 0);
        k_unlock();
        now = k_now_us();
    }
    a->next_us = (a->next_us > now ? a->next_us : now) + dur;
    g_hle_stats.audio_buffers++;
    (void)c;
    return (int)a->samples;
}

/* ------------------------------------------------------------- dispatch */

typedef void (*HleFn)(Ctx *c);
typedef struct { uint32_t nid; const char *name; HleFn fn; } HleFunc;

#define H(nm) static void nm(Ctx *c)
#define LOCKED(expr) do { k_lock(); RET(expr); k_unlock(); } while (0)

/* --- threads */
H(CreateThread) { LOCKED(k_thread_create(gstr(A0), A1, (int)A2, A3, T0)); }
H(StartThread) { LOCKED(k_thread_start((int)A0, A1, A2)); }
H(ExitThread) { k_thread_exit(A0); }
H(DeleteThread) { LOCKED(k_thread_delete((int)A0)); }
H(TerminateDeleteThread) { k_lock(); int r = k_thread_terminate((int)A0); if (r >= 0) k_thread_delete((int)A0); RET(r); k_unlock(); }
H(WaitThreadEnd) { LOCKED(k_thread_wait_end((int)A0, A1, 0)); }
H(DelayThread) { LOCKED(k_delay(A0, 0)); }
H(CreateCallback) { LOCKED(k_callback_create(gstr(A0), A1, A2)); }
H(CheckCallback) { RET(k_callback_check()); }
H(CreateSema) { LOCKED(k_sema_create(gstr(A0), A1, (int)A2, (int)A3)); }
H(DeleteSema) { LOCKED(k_sema_delete((int)A0)); }
H(SignalSema) { LOCKED(k_sema_signal((int)A0, (int)A1)); }
H(WaitSema) { LOCKED(k_sema_wait((int)A0, (int)A1, A2, 0)); }
H(PollSema) { LOCKED(k_sema_poll((int)A0, (int)A1)); }
H(CreateEventFlag) { LOCKED(k_evf_create(gstr(A0), A1, A2)); }
H(DeleteEventFlag) { LOCKED(k_evf_delete((int)A0)); }
H(SetEventFlag) { LOCKED(k_evf_set((int)A0, A1)); }
H(ClearEventFlag) { LOCKED(k_evf_clear((int)A0, A1)); }
H(WaitEventFlag) { LOCKED(k_evf_wait((int)A0, A1, A2, A3, T0, 0)); }
H(GetSystemTimeLow) { RET(k_now_us()); }
H(GetSystemTimeWide) { RET64(k_now_us()); }

/* --- memory */
H(AllocPartitionMemory) {
    k_lock();
    int uid = k_mem_alloc((int)A0, gstr(A1), (int)A2, A3, T0);
    if (g_hle.verbose) fprintf(stderr, "[mem] alloc '%s' type %d size %x -> %x at %08x\n", gstr(A1), (int)A2, A3, uid, k_mem_head(uid));
    RET(uid);
    k_unlock();
}
H(FreePartitionMemory) { LOCKED(k_mem_free((int)A0)); }
H(GetBlockHeadAddr) { LOCKED(k_mem_head((int)A0)); }
H(MaxFreeMemSize) { LOCKED(k_mem_max_free()); }
H(SetCompiledSdkVersion) { RET(0); }
H(SetCompilerVersion) { RET(0); }
H(KernelPrintf) {
    char buf[1024];
    guest_printf(c, gstr(A0), 5, buf, sizeof buf);
    fprintf(stderr, "[game] %s", buf);
    RET(0);
}

/* --- interrupts: only one guest thread runs at a time and it is switched
   only inside kernel calls, so "interrupts disabled" needs no state */
H(CpuSuspendIntr) { RET(1); }
H(CpuResumeIntr) { RET(0); }

/* --- modules / exit */
H(ExitGame) { fprintf(stderr, "[hle] sceKernelExitGame\n"); k_exit_game(0); }
H(RegisterExitCallback) { RET(0); }
H(LoadExec) { fprintf(stderr, "[hle] sceKernelLoadExec(%s) not supported\n", gstr(A0)); k_exit_game(7); }
H(GetModuleId) { RET(1); }
H(ReturnZero) { RET(0); }
H(StopUnloadSelf) { fprintf(stderr, "[hle] module unloaded itself\n"); k_exit_game(0); }

/* --- stdio */
H(Stdin) { RET(0); }
H(Stdout) { RET(1); }
H(Stderr) { RET(2); }

/* --- files */
H(IoOpen) { RET(io_open(gstr(A0), A1)); }
H(IoClose) {
    HFile *f = hfile(A0);
    if (!f) { RET(ERR_BADF); return; }
    close(f->fd);
    f->used = 0;
    RET(0);
}
H(IoRead) { RET(io_read(A0, A1, A2)); }
H(IoWrite) {
    if (A0 == 1 || A0 == 2) { fprintf(stderr, "[game] %.*s", (int)A2, (const char *)MEM_PTR(A1)); RET(A2); return; }
    HFile *f = hfile(A0);
    if (!f) { RET(ERR_BADF); return; }
    ssize_t n = write(f->fd, MEM_PTR(A1), A2);
    RET(n < 0 ? (int32_t)ERR_BADF : n);
}
/* sceIoLseek(fd, int64 offset, whence): the 64-bit offset is in a2:a3 */
H(IoLseek) {
    HFile *f = hfile(A0);
    if (!f) { RET64((int64_t)(int32_t)ERR_BADF); return; }
    int64_t off = (int64_t)(((uint64_t)A3 << 32) | A2);
    int whence = (int)T0;
    if (f->limit >= 0) {
        if (whence == SEEK_SET) off += f->base;
        else if (whence == SEEK_END) { off += f->base + f->limit; whence = SEEK_SET; }
    }
    RET64((uint64_t)(lseek(f->fd, off, whence) - f->base));
}
H(IoReadAsync) {
    HFile *f = hfile(A0);
    if (!f) { RET(ERR_BADF); return; }
    f->async_result = io_read(A0, A1, A2);
    f->async_pending = 1;
    RET(0);
}
static void async_wait(Ctx *c) {
    HFile *f = hfile(A0);
    if (!f) { RET(ERR_BADF); return; }
    /* a result is handed out once; asking again without a new async call is an
       error (SCE_KERNEL_ERROR_NOASYNC). Games poll every frame and act on 0. */
    if (!f->async_pending) { RET(0x8002032Au); return; }
    if (A1) { MEM_W32(A1, (uint32_t)f->async_result); MEM_W32(A1 + 4, (uint32_t)((uint64_t)f->async_result >> 32)); }
    f->async_pending = 0;
    RET(0);
}
H(IoWaitAsync) { async_wait(c); }
H(IoPollAsync) { async_wait(c); }
H(IoGetstat) {
    char path[512];
    struct stat s;
    if (!map_path(gstr(A0), path, sizeof path)) { RET(ERR_NOFILE); return; }
    if (stat(path, &s) && !(fix_case(path) && !stat(path, &s))) { RET(ERR_NOFILE); return; }
    fill_stat(MEM_PTR(A1), &s);
    RET(0);
}
H(IoChstat) { RET(0); }
H(IoRemove) { char p[512]; RET(map_path(gstr(A0), p, sizeof p) && !unlink(p) ? 0 : ERR_NOFILE); }
H(IoMkdir) { char p[512]; RET(map_path(gstr(A0), p, sizeof p) && !mkdir(p, 0755) ? 0 : ERR_EXIST); }
H(IoRmdir) { char p[512]; RET(map_path(gstr(A0), p, sizeof p) && !rmdir(p) ? 0 : ERR_NOFILE); }
H(IoRename) {
    char a[512], b[512];
    RET(map_path(gstr(A0), a, sizeof a) && map_path(gstr(A1), b, sizeof b) && !rename(a, b) ? 0 : ERR_NOFILE);
}
H(IoChdir) { RET(0); }
H(IoDopen) {
    char path[512];
    if (!map_path(gstr(A0), path, sizeof path)) { RET(ERR_NOFILE); return; }
    DIR *d = opendir(path);
    if (!d && fix_case(path)) d = opendir(path);
    if (!d) { RET(ERR_NOFILE); return; }
    int id = alloc_fd();
    g_files[id].dir = d;
    snprintf(g_files[id].path, sizeof g_files[id].path, "%s", path);
    RET(id);
}
H(IoDread) {
    HFile *f = hfile(A0);
    if (!f || !f->dir) { RET(ERR_BADF); return; }
    struct dirent *e;
    while ((e = readdir(f->dir)) && (!strcmp(e->d_name, ".") || !strcmp(e->d_name, ".."))) {}
    if (!e) { RET(0); return; }
    uint8_t *ent = MEM_PTR(A1);
    char full[1024];
    struct stat s;
    snprintf(full, sizeof full, "%s/%s", f->path, e->d_name);
    if (stat(full, &s)) memset(&s, 0, sizeof s);
    fill_stat(ent, &s);
    snprintf((char *)ent + 0x58, 256, "%s", e->d_name);
    RET(1);
}
H(IoDclose) {
    HFile *f = hfile(A0);
    if (!f || !f->dir) { RET(ERR_BADF); return; }
    closedir(f->dir);
    f->used = 0;
    RET(0);
}
/* sceIoDevctl(dev, cmd, in, inlen, out, outlen): the memory stick is always
   inserted, with plenty of room */
H(IoDevctl) {
    uint32_t cmd = A1, in = A2, out = T0;
    if (g_hle.verbose) fprintf(stderr, "[io] devctl %s cmd %08x\n", gstr(A0), cmd);
    switch (cmd) {
    case 0x02415821:                          /* register insert/eject callback */
    case 0x02015804:
        if (in) { k_lock(); k_callback_notify((int)MEM_R32(in), 1); k_unlock(); }   /* 1 = inserted */
        break;
    case 0x02425823:                          /* inserted and usable? */
    case 0x02025806:                          /* inserted? */
    case 0x02025801:                          /* state: 4 = ready */
        if (out) MEM_W32(out, cmd == 0x02025801 ? 4 : 1);
        break;
    case 0x02425818:                          /* free space, via pointer in indata */
        if (in && MEM_R32(in)) {
            uint32_t q = MEM_R32(in);
            MEM_W32(q + 0, 0x8000);               /* max clusters */
            MEM_W32(q + 4, 0x8000);               /* free clusters */
            MEM_W32(q + 8, 0x8000);
            MEM_W32(q + 12, 512);                 /* sector size */
            MEM_W32(q + 16, 64);                  /* sectors per cluster: 32 KB clusters, 1 GB free */
        }
        break;
    }
    RET(0);
}

/* --- utils */
H(LibcTime) { uint32_t t = (uint32_t)time(0); if (A0) MEM_W32(A0, t); RET(t); }
H(LibcGettimeofday) {
    struct timeval tv;
    gettimeofday(&tv, 0);
    if (A0) { MEM_W32(A0, (uint32_t)tv.tv_sec); MEM_W32(A0 + 4, (uint32_t)tv.tv_usec); }
    RET(0);
}
H(LibcClock) { RET(k_now_us()); }
H(Nop) { RET(0); }

/* --- display */
static uint32_t g_fb_addr, g_fb_width, g_fb_format;
H(DisplaySetMode) { RET(0); }
H(DisplaySetFrameBuf) {
    if (A0 && A0 != g_fb_addr) {
        g_hle_stats.frames++;
        if (g_hle_stats.frames <= 3 || g_hle.verbose)
            fprintf(stderr, "[display] frame %llu: framebuffer %08x width %u format %u\n",
                    (unsigned long long)g_hle_stats.frames, A0, A1, A2);
    }
    g_fb_addr = A0; g_fb_width = A1; g_fb_format = A2;
    if (A0) {
        char dir[600];
        snprintf(dir, sizeof dir, "%s/..", g_hle.save_root);
        gpu_display(A0, A1, A2);
        ge_frame_end(dir);
        { void cam_frame(const char *); cam_frame(dir); }
    }
    RET(0);
}
H(DisplayWaitVblankStart) { LOCKED(k_wait_vblank(0)); }
H(DisplayWaitVblankStartCB) { LOCKED(k_wait_vblank(1)); }
H(DisplayGetVcount) { RET(k_vcount()); }

/* --- controls: SceCtrlData { u32 timestamp, u32 buttons, u8 lx, ly, rsrv[6] } */
static uint32_t g_ctrl_last_vc = ~0u;
H(CtrlSetSamplingMode) { RET(0); }
H(CtrlSetSamplingCycle) { RET(0); }
H(CtrlReadBufferPositive) {
    if (k_vcount() == g_ctrl_last_vc) { k_lock(); k_wait_vblank(0); k_unlock(); }
    g_ctrl_last_vc = k_vcount();
    int n = (int)A1 < 1 ? 1 : (int)A1;
    for (int i = 0; i < n; i++) {
        uint8_t *d = MEM_PTR(A0 + 16 * i);
        uint32_t ts = (uint32_t)k_now_us(), buttons = g_hle_input.buttons | __atomic_exchange_n(&g_hle_input.latched, 0, __ATOMIC_ACQ_REL);
        memcpy(d, &ts, 4);
        memcpy(d + 4, &buttons, 4);
        d[8] = g_hle_input.lx; d[9] = g_hle_input.ly;
        memset(d + 10, 0, 6);
    }
    RET(n);
}

/* --- GE */
H(GeEdramGetAddr) { RET(0x04000000); }
H(GeEdramGetSize) { RET(0x00200000); }
static GeList *ge_find(uint32_t id) {
    for (int i = 0; i < 16; i++) if (g_lists[i].used && g_lists[i].id == (int)id) return &g_lists[i];
    return 0;
}
static void ge_enqueue(Ctx *c) {
    GeList *l = 0;
    for (int i = 0; i < 16; i++) if (!g_lists[i].used || g_lists[i].done) { l = &g_lists[i]; break; }
    if (!l) { RET(0x80000021); return; }
    memset(l, 0, sizeof *l);
    l->used = 1;
    l->id = g_next_list++;
    l->pc = A0 & 0x0FFFFFFFu;
    l->stall = A1 & 0x0FFFFFFFu;
    l->cbid = A2;
    ge_walk(c, l);
    RET(l->id);
}
H(GeListEnQueue) { ge_enqueue(c); }
H(GeListEnQueueHead) { ge_enqueue(c); }
H(GeListUpdateStallAddr) {
    GeList *l = ge_find(A0);
    if (!l) { RET(0x80000100); return; }
    l->stall = A1 & 0x0FFFFFFFu;
    ge_walk(c, l);
    RET(0);
}
H(GeListSync) { RET(0); }           /* lists complete synchronously */
H(GeDrawSync) { RET(0); }
H(GeSetCallback) {
    for (int i = 0; i < 4; i++) g_ge_cb[i] = MEM_R32(A0 + 4 * i);
    g_ge_cb_set = 1;
    RET(1);
}
H(GeUnsetCallback) { g_ge_cb_set = 0; RET(0); }
H(GeBreak) { RET(0); }
H(GeContinue) { RET(0); }

/* --- audio */
H(AudioChReserve) {
    int ch = (int)A0;
    if (ch < 0) for (ch = 0; ch < 8 && g_audio[ch].reserved; ch++) {}
    if (ch >= 8 || g_audio[ch].reserved) { RET(0x80260002); return; }
    g_audio[ch].reserved = 1;
    g_audio[ch].samples = A1;
    g_audio[ch].format = A2;
    g_audio[ch].next_us = 0;
    RET(ch);
}
H(AudioChRelease) { if (A0 < 8) g_audio[A0].reserved = 0; RET(0); }
H(AudioSetChannelDataLen) { if (A0 < 8) g_audio[A0].samples = A1; RET(0); }
H(AudioChangeChannelConfig) { if (A0 < 8) g_audio[A0].format = A1; RET(0); }
H(AudioChangeChannelVolume) { RET(0); }
H(AudioGetChannelRestLength) {
    if (A0 >= 8) { RET(0x80260003); return; }
    uint64_t now = k_now_us();
    RET(g_audio[A0].next_us > now ? (g_audio[A0].next_us - now) * 44100ull / 1000000ull : 0);
}
H(AudioOutputBlocking) { RET(audio_output(c, (int)A0, 1, A1, A1, A2)); }
H(AudioOutputPannedBlocking) { RET(audio_output(c, (int)A0, 1, A1, A2, A3)); }
H(AudioOutputPanned) { RET(audio_output(c, (int)A0, 0, A1, A2, A3)); }

/* --- sceSasCore (sas.c); args past a3 are in t0..t2 */
#define T0 c->r[8]
#define T1 c->r[9]
#define T2 c->r[10]

/* ---- sceAtrac3plus (atrac.c) */
static void w32(uint32_t a, uint32_t v) { if (a) MEM_W32(a, v); }
H(AtracSetDataAndGetID) { RET((uint32_t)atrac_set_data(A0, A1)); }
H(AtracReleaseAtracID) { RET((uint32_t)atrac_release(A0)); }
H(AtracSetLoopNum) { RET((uint32_t)atrac_set_loop_num(A0, (int)A1)); }
H(AtracGetStreamDataInfo) {
    uint32_t wp = 0, wb = 0, ro = 0;
    int r = atrac_stream_info(A0, &wp, &wb, &ro);
    w32(A1, wp); w32(A2, wb); w32(A3, ro);
    RET((uint32_t)r);
}
H(AtracAddStreamData) { RET((uint32_t)atrac_add_stream_data(A0, A1)); }
H(AtracGetRemainFrame) { int rem = 0; int r = atrac_get_remain_frame(A0, &rem); w32(A1, (uint32_t)rem); RET((uint32_t)r); }
H(AtracDecodeData) {
    int n = 0, fin = 0, rem = 0;
    int r = atrac_decode(A0, A1, &n, &fin, &rem);
    w32(A2, (uint32_t)n); w32(A3, (uint32_t)fin); w32(T0, (uint32_t)rem);
    RET((uint32_t)r);
}
H(AtracGetInternalErrorInfo) { w32(A1, 0); RET(0); }


/* ---- sceMpeg (mpeg.c) */
H(MpegRingbufferQueryMemSize) { RET(mpeg_ringbuffer_query_mem_size((int)A0)); }
H(MpegRingbufferConstruct) { RET((uint32_t)mpeg_ringbuffer_construct(A0, (int)A1, A2, A3, T0, T1)); }
H(MpegRingbufferPut) { RET((uint32_t)mpeg_ringbuffer_put(A0, (int)A1, (int)A2)); }
H(MpegRingbufferAvailableSize) { RET((uint32_t)mpeg_ringbuffer_available_size(A0)); }
H(MpegQueryMemSize) { RET(0x10000); }
H(MpegCreate) { RET((uint32_t)mpeg_create(A0, A1, A2, A3, (int)T0, (int)T1)); }
H(MpegDelete) { RET((uint32_t)mpeg_delete()); }
H(MpegRegistStream) { RET(0x09FFF000u + A1 * 0x40u + A2 * 4u); }
H(MpegMallocAvcEsBuf) { RET(1); }
H(MpegInitAu) { RET((uint32_t)mpeg_init_au(A1, A2)); }
H(MpegGetAvcAu) { RET((uint32_t)mpeg_get_avc_au(A2, A3)); }
H(MpegGetAtracAu) { RET((uint32_t)mpeg_get_atrac_au(A2, A3)); }
H(MpegAvcDecode) { RET((uint32_t)mpeg_avc_decode((int)A2, A3, T0)); }
H(MpegAvcDecodeStop) { RET((uint32_t)mpeg_avc_decode_stop((int)A1, A2, A3)); }
H(MpegAvcDecodeMode) { mpeg_avc_decode_mode(A1); RET(0); }
H(MpegAtracDecode) { RET((uint32_t)mpeg_atrac_decode(A2)); }
H(MpegQueryAtracEsSize) { if (A1) MEM_W32(A1, 2112); if (A2) MEM_W32(A2, 8192); RET(0); }

H(SasInit) { RET(sas_init(A0, (int)A1, (int)A2, (int)A3, (int)T0)); }
H(SasCore) { sas_core(A1, 0, 0, 0); RET(0); }
H(SasCoreWithMix) { sas_core(A1, 1, (int)A2, (int)A3); RET(0); }
H(SasSetVoice) { RET(sas_set_voice(A1, A2, A3, (int)T0)); }
H(SasSetNoise) { RET(sas_set_noise(A1, (int)A2)); }
H(SasSetKeyOn) { RET(sas_key_on(A1)); }
H(SasSetKeyOff) { RET(sas_key_off(A1)); }
H(SasSetPitch) { RET(sas_set_pitch(A1, (int)A2)); }
H(SasSetVolume) { RET(sas_set_volume(A1, (int)A2, (int)A3)); }
H(SasSetADSR) { RET(sas_set_adsr(A1, (int)A2, (int)A3, (int)T0, (int)T1, (int)T2)); }
H(SasSetADSRmode) { RET(sas_set_adsr_mode(A1, (int)A2, (int)A3, (int)T0, (int)T1, (int)T2)); }
H(SasSetSL) { RET(sas_set_sl(A1, (int)A2)); }
H(SasSetSimpleADSR) { RET(sas_set_simple_adsr(A1, A2, A3)); }
H(SasGetEnvelopeHeight) { RET(sas_get_height(A1)); }
H(SasGetEndFlag) { RET(sas_end_flags()); }
H(SasGetPauseFlag) { RET(sas_pause_flags()); }
H(SasSetPause) { sas_set_pause(A1, (int)A2); RET(0); }
H(SasRevNop) { RET(0); }

/* --- system */
H(ImposeGetLanguageMode) { if (A0) MEM_W32(A0, 1); if (A1) MEM_W32(A1, 1); RET(0); }   /* English, X confirms */
H(PowerRegisterCallback) { RET(0); }
H(RtcGetCurrentTick) {
    struct timeval tv;
    gettimeofday(&tv, 0);
    uint64_t t = (uint64_t)tv.tv_sec * 1000000ull + (uint64_t)tv.tv_usec + 62135596800000000ull;
    MEM_W32(A0, (uint32_t)t); MEM_W32(A0 + 4, (uint32_t)(t >> 32));
    RET(0);
}
H(RtcGetCurrentClockLocalTime) {
    struct timeval tv;
    gettimeofday(&tv, 0);
    struct tm tm;
    time_t s = tv.tv_sec;
    localtime_r(&s, &tm);
    uint16_t v[6] = {(uint16_t)(tm.tm_year + 1900), (uint16_t)(tm.tm_mon + 1), (uint16_t)tm.tm_mday,
                     (uint16_t)tm.tm_hour, (uint16_t)tm.tm_min, (uint16_t)tm.tm_sec};
    memcpy(MEM_PTR(A0), v, 12);
    MEM_W32(A0 + 12, (uint32_t)tv.tv_usec);
    RET(0);
}
H(UmdCheckMedium) { RET(1); }
H(UmdGetDriveStat) { RET(0x32); }      /* inserted | ready | readable */
H(UmdWaitDriveStatCB) { RET(0); k_callback_check(); }   /* the drive is always ready; run callbacks */

/* --- sceUtility dialogs. The PSP draws these itself; here each one completes
   at once (message dialogs answer "yes", save data goes to files) and walks
   the status sequence games poll: 1 init, 2 visible, 3 quit, 4 finished, 0 none. */
enum { DLG_MSG, DLG_SAVE, DLG_OSK, DLG_NET, DLG_SHARE, DLG_N };
static int g_dlg[DLG_N];

static int dlg_status(int k) {
    int st = g_dlg[k];
    if (st == 1 || st == 2) g_dlg[k] = st + 1;
    else if (st == 4) g_dlg[k] = 0;
    return st;
}
static int dlg_start(int k) {
    if (g_dlg[k] != 0) return (int)0x80110001;   /* busy */
    g_dlg[k] = 1;
    return 0;
}
static int dlg_shutdown(int k) { if (g_dlg[k] == 3) g_dlg[k] = 4; return 0; }

static void mkdirs(const char *path) {
    char tmp[512];
    snprintf(tmp, sizeof tmp, "%s", path);
    for (char *p = tmp + 1; *p; p++)
        if (*p == '/') { *p = 0; mkdir(tmp, 0755); *p = '/'; }
    mkdir(tmp, 0755);
}

static void gstrn(uint32_t a, char *out, size_t n) {
    size_t i = 0;
    for (; a && i + 1 < n; i++) { char ch = (char)MEM_R8(a + (uint32_t)i); if (!ch) break; out[i] = ch; }
    out[i] = 0;
}

H(MsgDialogInitStart) {
    /* pspUtilityMsgDialogParams: base 0x30, unknown, mode +0x34, errorValue +0x38,
       message[512] +0x3C, options +0x23C, buttonPressed +0x240 */
    uint32_t p = A0, size = MEM_R32(p), mode = MEM_R32(p + 0x34);
    char msg[512];
    gstrn(p + 0x3C, msg, sizeof msg);
    if (mode == 0) fprintf(stderr, "[utility] message dialog: error %08x\n", MEM_R32(p + 0x38));
    else fprintf(stderr, "[utility] message dialog (size %x): \"%s\" (options %x)\n", size, msg, MEM_R32(p + 0x23C));
    MEM_W32(p + 28, 0);                 /* base.result */
    if (size >= 0x244) MEM_W32(p + 0x240, 1);   /* buttonPressed: yes / ok */
    RET(dlg_start(DLG_MSG));
}
H(MsgDialogGetStatus) { RET(dlg_status(DLG_MSG)); }
H(MsgDialogShutdownStart) { RET(dlg_shutdown(DLG_MSG)); }

/* SceUtilitySavedataParam: mode +0x30, gameName +0x3C, saveName +0x4C,
   saveNameList +0x60, fileName +0x64, dataBuf +0x74, dataBufSize +0x78, dataSize +0x7C */
#define SAVE_NO_DATA 0x80110307u
static int save_dir(uint32_t p, const char *save, char *out, size_t n) {
    char game[16];
    gstrn(p + 0x3C, game, sizeof game);
    return snprintf(out, n, "%s/PSP/SAVEDATA/%s%s", g_hle.save_root, game, save);
}
static void save_pick(uint32_t p, int listing, int want_existing, char *save, size_t n) {
    gstrn(p + 0x4C, save, n);
    uint32_t list = MEM_R32(p + 0x60);
    if (!listing || !list) return;
    for (int i = 0; i < 64; i++) {
        char cand[24], dir[512];
        gstrn(list + 20 * (uint32_t)i, cand, sizeof cand);
        if (!cand[0]) break;
        if (i == 0) snprintf(save, n, "%s", cand);
        save_dir(p, cand, dir, sizeof dir);
        struct stat st;
        if (!want_existing || !stat(dir, &st)) { snprintf(save, n, "%s", cand); return; }
    }
}
H(SavedataInitStart) {
    uint32_t p = A0, mode = MEM_R32(p + 0x30);
    char save[24], file[16], dir[512], path[600];
    int listing = mode == 4 || mode == 5 || mode == 6;
    int loading = mode == 0 || mode == 2 || mode == 4;
    save_pick(p, listing, loading, save, sizeof save);
    gstrn(p + 0x64, file, sizeof file);
    save_dir(p, save, dir, sizeof dir);
    snprintf(path, sizeof path, "%s/%s", dir, file);
    uint32_t result = 0;
    if (loading) {
        FILE *f = fopen(path, "rb");
        if (!f) result = SAVE_NO_DATA;
        else {
            size_t got = fread(MEM_PTR(MEM_R32(p + 0x74)), 1, MEM_R32(p + 0x78), f);
            fclose(f);
            MEM_W32(p + 0x7C, (uint32_t)got);
        }
    } else if (mode == 1 || mode == 3 || mode == 5) {
        mkdirs(dir);
        FILE *f = fopen(path, "wb");
        if (f) { fwrite(MEM_PTR(MEM_R32(p + 0x74)), 1, MEM_R32(p + 0x7C), f); fclose(f); }
        else result = 0x8011030Bu;
    } else if (mode == 6 || mode == 7) {
        unlink(path);
        rmdir(dir);
    }
    if (listing) memcpy(MEM_PTR(p + 0x4C), save, strlen(save) + 1);
    fprintf(stderr, "[utility] savedata mode %u %s -> %08x\n", mode, path, result);
    MEM_W32(p + 28, result);
    RET(dlg_start(DLG_SAVE));
}
H(SavedataGetStatus) { RET(dlg_status(DLG_SAVE)); }
H(SavedataShutdownStart) { RET(dlg_shutdown(DLG_SAVE)); }

/* keyboard, network setup, game sharing: report "cancelled" */
static void dlg_cancel(Ctx *c, int k, const char *what) {
    fprintf(stderr, "[utility] %s dialog (cancelled)\n", what);
    MEM_W32(A0 + 28, 1);
    RET(dlg_start(k));
}
H(OskInitStart) { dlg_cancel(c, DLG_OSK, "keyboard"); }
H(OskGetStatus) { RET(dlg_status(DLG_OSK)); }
H(OskShutdownStart) { RET(dlg_shutdown(DLG_OSK)); }
H(NetconfInitStart) { dlg_cancel(c, DLG_NET, "network"); }
H(NetconfGetStatus) { RET(dlg_status(DLG_NET)); }
H(NetconfShutdownStart) { RET(dlg_shutdown(DLG_NET)); }
H(GameSharingInitStart) { dlg_cancel(c, DLG_SHARE, "game sharing"); }
H(GameSharingGetStatus) { RET(dlg_status(DLG_SHARE)); }
H(GameSharingShutdownStart) { RET(dlg_shutdown(DLG_SHARE)); }

static const HleFunc k_funcs[] = {
    /* ThreadManForUser */
    {0x446D8DE6, "sceKernelCreateThread", CreateThread},
    {0xF475845D, "sceKernelStartThread", StartThread},
    {0xAA73C935, "sceKernelExitThread", ExitThread},
    {0x9FA03CD3, "sceKernelDeleteThread", DeleteThread},
    {0x383F7BCC, "sceKernelTerminateDeleteThread", TerminateDeleteThread},
    {0x278C0DF5, "sceKernelWaitThreadEnd", WaitThreadEnd},
    {0xCEADEB47, "sceKernelDelayThread", DelayThread},
    {0xE81CAF8F, "sceKernelCreateCallback", CreateCallback},
    {0x349D6D6C, "sceKernelCheckCallback", CheckCallback},
    {0xD6DA4BA1, "sceKernelCreateSema", CreateSema},
    {0x28B6489C, "sceKernelDeleteSema", DeleteSema},
    {0x3F53E640, "sceKernelSignalSema", SignalSema},
    {0x4E3A1105, "sceKernelWaitSema", WaitSema},
    {0x58B1F937, "sceKernelPollSema", PollSema},
    {0x55C20A00, "sceKernelCreateEventFlag", CreateEventFlag},
    {0xEF9E4C70, "sceKernelDeleteEventFlag", DeleteEventFlag},
    {0x1FB15A32, "sceKernelSetEventFlag", SetEventFlag},
    {0x812346E4, "sceKernelClearEventFlag", ClearEventFlag},
    {0x402FCF22, "sceKernelWaitEventFlag", WaitEventFlag},
    {0x369ED59D, "sceKernelGetSystemTimeLow", GetSystemTimeLow},
    {0x82BC5777, "sceKernelGetSystemTimeWide", GetSystemTimeWide},
    /* SysMemUserForUser */
    {0x237DBD4F, "sceKernelAllocPartitionMemory", AllocPartitionMemory},
    {0xB6D61D02, "sceKernelFreePartitionMemory", FreePartitionMemory},
    {0x9D9A5BA1, "sceKernelGetBlockHeadAddr", GetBlockHeadAddr},
    {0xA291F107, "sceKernelMaxFreeMemSize", MaxFreeMemSize},
    {0x7591C7DB, "sceKernelSetCompiledSdkVersion", SetCompiledSdkVersion},
    {0xF77D77CB, "sceKernelSetCompilerVersion", SetCompilerVersion},
    {0x13A5ABEF, "sceKernelPrintf", KernelPrintf},
    /* Kernel_Library */
    {0x092968F4, "sceKernelCpuSuspendIntr", CpuSuspendIntr},
    {0x5F10D406, "sceKernelCpuResumeIntr", CpuResumeIntr},
    /* LoadExecForUser */
    {0x05572A5F, "sceKernelExitGame", ExitGame},
    {0x4AC57943, "sceKernelRegisterExitCallback", RegisterExitCallback},
    {0xBD2F1094, "sceKernelLoadExec", LoadExec},
    /* ModuleMgrForUser */
    {0xF0A26395, "sceKernelGetModuleId", GetModuleId},
    {0xD8B73127, "sceKernelGetModuleIdByAddress", GetModuleId},
    {0xD1FF982A, "sceKernelStopModule", ReturnZero},
    {0x2E0911AA, "sceKernelUnloadModule", ReturnZero},
    {0x8F2DF740, "sceKernelStopUnloadSelfModuleWithStatus", StopUnloadSelf},
    /* StdioForUser */
    {0x172D316E, "sceKernelStdin", Stdin},
    {0xA6BAB2E9, "sceKernelStdout", Stdout},
    {0xF78BA90A, "sceKernelStderr", Stderr},
    /* IoFileMgrForUser */
    {0x109F50BC, "sceIoOpen", IoOpen},
    {0x810C4BC3, "sceIoClose", IoClose},
    {0x6A638D83, "sceIoRead", IoRead},
    {0x42EC03AC, "sceIoWrite", IoWrite},
    {0x27EB27B8, "sceIoLseek", IoLseek},
    {0xA0B5A7C2, "sceIoReadAsync", IoReadAsync},
    {0xE23EEC33, "sceIoWaitAsync", IoWaitAsync},
    {0x3251EA56, "sceIoPollAsync", IoPollAsync},
    {0xACE946E8, "sceIoGetstat", IoGetstat},
    {0xB8A740F4, "sceIoChstat", IoChstat},
    {0xF27A9C51, "sceIoRemove", IoRemove},
    {0x06A70004, "sceIoMkdir", IoMkdir},
    {0x1117C65F, "sceIoRmdir", IoRmdir},
    {0x779103A0, "sceIoRename", IoRename},
    {0x55F4717D, "sceIoChdir", IoChdir},
    {0xB29DDF9C, "sceIoDopen", IoDopen},
    {0xE3EB004C, "sceIoDread", IoDread},
    {0xEB092469, "sceIoDclose", IoDclose},
    {0x54F5FB11, "sceIoDevctl", IoDevctl},
    /* UtilsForUser */
    {0x27CC57F0, "sceKernelLibcTime", LibcTime},
    {0x71EC4271, "sceKernelLibcGettimeofday", LibcGettimeofday},
    {0x91E4F6A7, "sceKernelLibcClock", LibcClock},
    {0x79D1C3FA, "sceKernelDcacheWritebackAll", Nop},
    {0x3EE30821, "sceKernelDcacheWritebackRange", Nop},
    {0x34B9FA9E, "sceKernelDcacheWritebackInvalidateRange", Nop},
    {0x37FB5C42, "sceKernelGetGPI", Nop},
    {0x6AD345D7, "sceKernelSetGPO", Nop},
    /* sceDisplay */
    {0x0E20F177, "sceDisplaySetMode", DisplaySetMode},
    {0x289D82FE, "sceDisplaySetFrameBuf", DisplaySetFrameBuf},
    {0x984C27E7, "sceDisplayWaitVblankStart", DisplayWaitVblankStart},
    {0x46F186C3, "sceDisplayWaitVblankStartCB", DisplayWaitVblankStartCB},
    {0x9C6EAAD7, "sceDisplayGetVcount", DisplayGetVcount},
    /* sceCtrl */
    {0x1F4011E6, "sceCtrlSetSamplingMode", CtrlSetSamplingMode},
    {0x6A2774F3, "sceCtrlSetSamplingCycle", CtrlSetSamplingCycle},
    {0x1F803938, "sceCtrlReadBufferPositive", CtrlReadBufferPositive},
    /* sceGe_user */
    {0xE47E40E4, "sceGeEdramGetAddr", GeEdramGetAddr},
    {0x1F6752AD, "sceGeEdramGetSize", GeEdramGetSize},
    {0xAB49E76A, "sceGeListEnQueue", GeListEnQueue},
    {0x1C0D95A6, "sceGeListEnQueueHead", GeListEnQueueHead},
    {0xE0D68148, "sceGeListUpdateStallAddr", GeListUpdateStallAddr},
    {0x03444EB4, "sceGeListSync", GeListSync},
    {0xB287BD61, "sceGeDrawSync", GeDrawSync},
    {0xA4FC06A4, "sceGeSetCallback", GeSetCallback},
    {0x05DB22CE, "sceGeUnsetCallback", GeUnsetCallback},
    {0xB448EC0D, "sceGeBreak", GeBreak},
    {0x4C06E472, "sceGeContinue", GeContinue},
    /* sceAudio */
    {0x5EC81C55, "sceAudioChReserve", AudioChReserve},
    {0x6FC46853, "sceAudioChRelease", AudioChRelease},
    {0xCB2E439E, "sceAudioSetChannelDataLen", AudioSetChannelDataLen},
    {0x95FD0C2D, "sceAudioChangeChannelConfig", AudioChangeChannelConfig},
    {0xB7E1D8E7, "sceAudioChangeChannelVolume", AudioChangeChannelVolume},
    {0xB011922F, "sceAudioGetChannelRestLength", AudioGetChannelRestLength},
    {0x136CAF51, "sceAudioOutputBlocking", AudioOutputBlocking},
    {0x13F592BC, "sceAudioOutputPannedBlocking", AudioOutputPannedBlocking},
    {0xE2D56B2D, "sceAudioOutputPanned", AudioOutputPanned},
    /* sceSasCore */
    {0x42778A9F, "__sceSasInit", SasInit},
    {0xA3589D81, "__sceSasCore", SasCore},
    {0x50A14DFC, "__sceSasCoreWithMix", SasCoreWithMix},
    {0x99944089, "__sceSasSetVoice", SasSetVoice},
    {0xB7660A23, "__sceSasSetNoise", SasSetNoise},
    {0x76F01ACA, "__sceSasSetKeyOn", SasSetKeyOn},
    {0xA0CF2FA4, "__sceSasSetKeyOff", SasSetKeyOff},
    {0xAD84D37F, "__sceSasSetPitch", SasSetPitch},
    {0x440CA7D8, "__sceSasSetVolume", SasSetVolume},
    {0x019B25EB, "__sceSasSetADSR", SasSetADSR},
    {0x9EC3676A, "__sceSasSetADSRmode", SasSetADSRmode},
    {0x5F9529F6, "__sceSasSetSL", SasSetSL},
    {0xCBCD4F79, "__sceSasSetSimpleADSR", SasSetSimpleADSR},
    {0x74AE582A, "__sceSasGetEnvelopeHeight", SasGetEnvelopeHeight},
    {0x68A46B95, "__sceSasGetEndFlag", SasGetEndFlag},
    {0x2C8E6AB3, "__sceSasGetPauseFlag", SasGetPauseFlag},
    {0x787D04D5, "__sceSasSetPause", SasSetPause},
    {0x33D4AB37, "__sceSasRevType", SasRevNop},
    {0x267A6DD2, "__sceSasRevParam", SasRevNop},
    {0xD5A229C9, "__sceSasRevEVOL", SasRevNop},
    {0xF983B186, "__sceSasRevVON", SasRevNop},
    /* system */
    {0x36AA6E91, "sceImposeGetLanguageMode", ImposeGetLanguageMode},
    {0x04B7766E, "scePowerRegisterCallback", PowerRegisterCallback},
    {0x3F7AD767, "sceRtcGetCurrentTick", RtcGetCurrentTick},
    {0xE7C27D1B, "sceRtcGetCurrentClockLocalTime", RtcGetCurrentClockLocalTime},
    {0xEADB1BD7, "sceKernelPowerLock", Nop},
    {0x3AEE7261, "sceKernelPowerUnlock", Nop},
    {0x090CCB3F, "sceKernelPowerTick", Nop},
    {0x46EBB729, "sceUmdCheckMedium", UmdCheckMedium},
    {0xC6183D47, "sceUmdActivate", Nop},
    {0xE83742BA, "sceUmdDeactivate", Nop},
    {0x6B4A146C, "sceUmdGetDriveStat", UmdGetDriveStat},
    {0x8EF08FCE, "sceUmdWaitDriveStat", Nop},
    {0x4A9E5E29, "sceUmdWaitDriveStatCB", UmdWaitDriveStatCB},
    {0xAEE7404D, "sceUmdRegisterUMDCallBack", Nop},
    /* sceUtility */
    {0x2AD8E239, "sceUtilityMsgDialogInitStart", MsgDialogInitStart},
    {0x9A1C91D7, "sceUtilityMsgDialogGetStatus", MsgDialogGetStatus},
    {0x95FC253B, "sceUtilityMsgDialogUpdate", Nop},
    {0x67AF3428, "sceUtilityMsgDialogShutdownStart", MsgDialogShutdownStart},
    {0x50C4CD57, "sceUtilitySavedataInitStart", SavedataInitStart},
    {0x8874DBE0, "sceUtilitySavedataGetStatus", SavedataGetStatus},
    {0xD4B95FFB, "sceUtilitySavedataUpdate", Nop},
    {0x9790B33C, "sceUtilitySavedataShutdownStart", SavedataShutdownStart},
    {0xF6269B82, "sceUtilityOskInitStart", OskInitStart},
    {0xF3F76017, "sceUtilityOskGetStatus", OskGetStatus},
    {0x4B85C861, "sceUtilityOskUpdate", Nop},
    {0x3DFAEBA9, "sceUtilityOskShutdownStart", OskShutdownStart},
    {0x4DB1E739, "sceUtilityNetconfInitStart", NetconfInitStart},
    {0x6332AA39, "sceUtilityNetconfGetStatus", NetconfGetStatus},
    {0x91E70E35, "sceUtilityNetconfUpdate", Nop},
    {0xF88155F6, "sceUtilityNetconfShutdownStart", NetconfShutdownStart},
    {0xC492F751, "sceUtilityGameSharingInitStart", GameSharingInitStart},
    {0x946963F3, "sceUtilityGameSharingGetStatus", GameSharingGetStatus},
    {0x7853182D, "sceUtilityGameSharingUpdate", Nop},
    {0xEFC6F80F, "sceUtilityGameSharingShutdownStart", GameSharingShutdownStart},
    {0x7A20E7AF, "sceAtracSetDataAndGetID", AtracSetDataAndGetID},
    {0x61EB33F5, "sceAtracReleaseAtracID", AtracReleaseAtracID},
    {0x868120B5, "sceAtracSetLoopNum", AtracSetLoopNum},
    {0x5D268707, "sceAtracGetStreamDataInfo", AtracGetStreamDataInfo},
    {0x7DB31251, "sceAtracAddStreamData", AtracAddStreamData},
    {0x9AE849A7, "sceAtracGetRemainFrame", AtracGetRemainFrame},
    {0x6A8C3CD5, "sceAtracDecodeData", AtracDecodeData},
    {0xE88F759B, "sceAtracGetInternalErrorInfo", AtracGetInternalErrorInfo},
    {0xD7A29F46, "sceMpegRingbufferQueryMemSize", MpegRingbufferQueryMemSize},
    {0x37295ED8, "sceMpegRingbufferConstruct", MpegRingbufferConstruct},
    {0x13407F13, "sceMpegRingbufferDestruct", Nop},
    {0xB240A59E, "sceMpegRingbufferPut", MpegRingbufferPut},
    {0xB5F6DC87, "sceMpegRingbufferAvailableSize", MpegRingbufferAvailableSize},
    {0xC132E22F, "sceMpegQueryMemSize", MpegQueryMemSize},
    {0xD8C5F121, "sceMpegCreate", MpegCreate},
    {0x606A4649, "sceMpegDelete", MpegDelete},
    {0x682A619B, "sceMpegInit", Nop},
    {0x874624D6, "sceMpegFinish", Nop},
    {0x42560F23, "sceMpegRegistStream", MpegRegistStream},
    {0x591A4AA2, "sceMpegUnRegistStream", Nop},
    {0xA780CF7E, "sceMpegMallocAvcEsBuf", MpegMallocAvcEsBuf},
    {0xCEB870B1, "sceMpegFreeAvcEsBuf", Nop},
    {0x167AFD9E, "sceMpegInitAu", MpegInitAu},
    {0xFE246728, "sceMpegGetAvcAu", MpegGetAvcAu},
    {0xE1CE83A7, "sceMpegGetAtracAu", MpegGetAtracAu},
    {0x0E3C2E9D, "sceMpegAvcDecode", MpegAvcDecode},
    {0x740FCCD1, "sceMpegAvcDecodeStop", MpegAvcDecodeStop},
    {0xA11C7026, "sceMpegAvcDecodeMode", MpegAvcDecodeMode},
    {0x800C44DF, "sceMpegAtracDecode", MpegAtracDecode},
    {0xF8DCB679, "sceMpegQueryAtracEsSize", MpegQueryAtracEsSize},
    {0xC629AF26, "sceUtilityLoadAvModule", Nop},
    {0xF7D8D092, "sceUtilityUnloadAvModule", Nop},
    {0x1579A159, "sceUtilityLoadNetModule", Nop},
    {0x64D50C56, "sceUtilityUnloadNetModule", Nop},
};

static const HleFunc **g_by_import;     /* import index -> handler (0 = unimplemented) */
static unsigned char *g_seen;
HleInput g_hle_input = {0, 0x80, 0x80, 0, 0, 0};

void hle_init(void) {
    load_lbn_map();
    g_by_import = calloc(g_import_count, sizeof *g_by_import);
    g_seen = calloc(g_import_count, 1);
    unsigned found = 0;
    for (unsigned i = 0; i < g_import_count; i++)
        for (unsigned k = 0; k < sizeof k_funcs / sizeof k_funcs[0]; k++)
            if (k_funcs[k].nid == g_imports[i].nid) { g_by_import[i] = &k_funcs[k]; found++; break; }
    fprintf(stderr, "[hle] %u of %u imports implemented natively\n", found, g_import_count);
}

void hle_call(Ctx *c, unsigned i) {
    c->ret_to = c->r[31];          /* imports return to their caller */
    const HleFunc *f = g_by_import[i];
    /* the PSP preempts a busy-waiting thread when a higher-priority one
       wakes; here threads only switch inside kernel calls, so check often */
    if ((++g_hle_stats.calls & 255) == 0) { k_lock(); k_preempt_check(); k_unlock(); }
    if (g_hle.trace && f) fprintf(stderr, "[trace] %s(%08x, %08x, %08x, %08x)\n", f->name, A0, A1, A2, A3);
    if (f) { f->fn(c); return; }
    if (!g_seen[i]) {
        g_seen[i] = 1;
        fprintf(stderr, "[hle] unimplemented %-22s %08x  a0=%08x a1=%08x a2=%08x a3=%08x ra=%08x -> 0\n",
                g_imports[i].lib, g_imports[i].nid, A0, A1, A2, A3, c->r[31]);
    }
    RET(0);
}
