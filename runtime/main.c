/* Native runtime: map guest memory, load the relocated image, start the
   kernel with module_start as the first thread. */
#define _GNU_SOURCE
#include <dlfcn.h>
#include <signal.h>
#include <ucontext.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <unistd.h>

#include "hle.h"
#include "kernel.h"
#include "recomp.h"
#include <pthread.h>
#include <string.h>

uint8_t *g_mem;
static int g_time_limit;             /* seconds, 0 = run until the game exits */

#define GUEST_WINDOW 0x20000000u     /* 512 MB reserved, pages commit on first touch */

static void dump(Ctx *c, const char *why) {
    fprintf(stderr, "\n=== %s ===\n", why);
    if (!c) return;
    for (int i = 0; i < 32; i += 4)
        fprintf(stderr, "r%-2d %08x  r%-2d %08x  r%-2d %08x  r%-2d %08x\n",
                i, c->r[i], i + 1, c->r[i + 1], i + 2, c->r[i + 2], i + 3, c->r[i + 3]);
    fprintf(stderr, "hi %08x lo %08x  ra %08x\n", c->hi, c->lo, c->r[31]);
}

static void on_fault(int sig, siginfo_t *si, void *uc) {
    char buf[96];
    uintptr_t off = (uintptr_t)si->si_addr - (uintptr_t)g_mem;
    ucontext_t *u = uc;
    uintptr_t pc = (uintptr_t)u->uc_mcontext.pc, lr = (uintptr_t)u->uc_mcontext.regs[30];
    Dl_info di = {0};
    dladdr((void *)pc, &di);
    uintptr_t fb = (uintptr_t)di.dli_fbase;
    snprintf(buf, sizeof buf, "signal %d at host %p (guest +%08lx) pc +%lx lr +%lx sp %p", sig, si->si_addr,
             (unsigned long)(off < GUEST_WINDOW ? off : 0), (unsigned long)(pc - fb), (unsigned long)(lr - fb),
             (void *)u->uc_mcontext.sp);
    dump(k_ctx(), buf);
    _exit(128 + sig);
}

int cam_hook(Ctx *c, uint32_t addr);
void recomp_call_indirect(Ctx *c, uint32_t addr) {
    if (__builtin_expect(addr == 0x088d9468u, 0) && cam_hook(c, addr)) return;
    unsigned lo = 0, hi = g_func_count;
    while (lo < hi) {
        unsigned mid = (lo + hi) / 2;
        if (g_func_table[mid].addr < addr) lo = mid + 1; else hi = mid;
    }
    if (lo < g_func_count && g_func_table[lo].addr == addr) { g_func_table[lo].fn(c); return; }
    recomp_bad_call(c, addr);
}

void recomp_bad_call(Ctx *c, uint32_t addr) {
    char b[64]; snprintf(b, sizeof b, "call to unknown guest address %08x", addr); dump(c, b); exit(2);
}
void recomp_bad_branch(Ctx *c, uint32_t addr) {
    char b[64]; snprintf(b, sizeof b, "branch to unknown guest address %08x", addr); dump(c, b); exit(2);
}
void recomp_unhandled(Ctx *c, uint32_t pc, uint32_t w) {
    char b[80]; snprintf(b, sizeof b, "unhandled instruction %08x at %08x", w, pc); dump(c, b); exit(3);
}
void recomp_syscall(Ctx *c, uint32_t pc, uint32_t code) {
    char b[80]; snprintf(b, sizeof b, "raw syscall %x at %08x", code, pc); dump(c, b); exit(3);
}
void recomp_break(Ctx *c, uint32_t pc) {
    char b[64]; snprintf(b, sizeof b, "break at %08x", pc); dump(c, b); exit(4);
}
void recomp_special2(Ctx *c, uint32_t pc, uint32_t w) { recomp_unhandled(c, pc, w); }
void recomp_cop0(Ctx *c, uint32_t pc, uint32_t w) { recomp_unhandled(c, pc, w); }

static void *watchdog(void *arg) {
    (void)arg;
    sleep((unsigned)g_time_limit);
    fprintf(stderr, "[runtime] time limit (%d s): %llu import calls, %llu frames, %llu GE lists\n", g_time_limit,
            (unsigned long long)g_hle_stats.calls, (unsigned long long)g_hle_stats.frames, (unsigned long long)g_hle_stats.ge_lists);
    _exit(0);
}

static int load_image(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return 0; }
    size_t n = fread(MEM_PTR(g_image_base), 1, g_image_size, f);
    fclose(f);
    if (n != g_image_size) { fprintf(stderr, "%s: short read %zu/%u\n", path, n, g_image_size); return 0; }
    return 1;
}

int bh_main(int argc, char **argv) {
    const char *image = "image.bin";
    int vfpu_check = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-v")) g_hle.verbose = 1;
        else if (!strcmp(argv[i], "--vfpu-check")) vfpu_check = 1;
        else if (!strcmp(argv[i], "-t")) g_hle.trace = 1;
        else if (!strcmp(argv[i], "-d") && i + 1 < argc) g_hle.disc_root = argv[++i];
        else if (!strcmp(argv[i], "-s") && i + 1 < argc) g_hle.save_root = argv[++i];
        else if (!strcmp(argv[i], "-m") && i + 1 < argc) g_hle.lbn_map = argv[++i];
        else if (!strcmp(argv[i], "-T") && i + 1 < argc) g_time_limit = atoi(argv[++i]);
        else image = argv[i];
    }
    g_mem = mmap(0, GUEST_WINDOW, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    if (g_mem == MAP_FAILED) { perror("mmap guest window"); return 1; }
    struct sigaction sa = {0};
    sa.sa_sigaction = on_fault;
    sa.sa_flags = SA_SIGINFO;
    sigaction(SIGSEGV, &sa, 0);
    sigaction(SIGBUS, &sa, 0);
    sigaction(SIGILL, &sa, 0);
    if (!load_image(image)) return 1;
    if (vfpu_check) {
        extern const uint32_t g_vfpu_words[];
        extern const int g_vfpu_word_count;
        int vfpu_check_all(const uint32_t *, int);
        return vfpu_check_all(g_vfpu_words, g_vfpu_word_count) ? 1 : 0;
    }
    if (g_time_limit) { pthread_t w; pthread_create(&w, 0, watchdog, 0); }
    fprintf(stderr, "loaded image %08x..%08x, %u functions, %u imports\n",
            g_image_base, g_image_base + g_image_size, g_func_count, g_import_count);

    hle_init();
    /* module_start(argsize, argp): argp is the boot path, as the PSP loader passes it */
    static const char boot_path[] = "disc0:/PSP_GAME/SYSDIR/EBOOT.BIN";
    uint32_t argp = 0x09FFFF00u;
    memcpy(MEM_PTR(argp), boot_path, sizeof boot_path);
    int code = k_run(g_module_entry, sizeof boot_path, argp);
    fprintf(stderr, "exit %d: %llu import calls, %llu frames, %llu GE lists (%llu prims), %llu audio buffers, %llu MB read\n",
            code, (unsigned long long)g_hle_stats.calls, (unsigned long long)g_hle_stats.frames,
            (unsigned long long)g_hle_stats.ge_lists, (unsigned long long)g_hle_stats.ge_prims,
            (unsigned long long)g_hle_stats.audio_buffers, (unsigned long long)(g_hle_stats.bytes_read >> 20));
    return code;
}

/* debugging aid: write the guest context and user memory to a file */
void debug_snapshot(Ctx *c, const char *path) {
    FILE *f = fopen(path, "wb");
    if (!f) return;
    fwrite(c, sizeof *c, 1, f);
    fwrite(MEM_PTR(0x08800000u), 1, 0x01800000u, f);
    fclose(f);
    fprintf(stderr, "[debug] snapshot %s (ctx %zu bytes)\n", path, sizeof *c);
}
