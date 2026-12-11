/* PSP kernel services, natively.

   Scheduling: every guest thread is a host pthread, but only the thread that
   holds the baton (g_running) executes guest code, so the game sees the PSP's
   single-core, strict-priority behaviour. A thread gives up the baton only in
   kernel calls (waits, delays, vblank, exit) or when it wakes a thread of
   higher priority, which is exactly when the PSP switches threads. */
#define _GNU_SOURCE
#include "kernel.h"

#include <pthread.h>
#include <setjmp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

enum { T_FREE, T_DORMANT, T_READY, T_RUNNING, T_WAITING, T_DEAD };
enum { W_NONE, W_DELAY, W_SEMA, W_EVF, W_THEND, W_VBLANK };

typedef struct KThread {
    int uid, state;
    char name[32];
    uint32_t entry, stack_size, stack_addr, attr;
    int prio, stack_uid;
    uint32_t args, argp, exit_status;
    pthread_t host;
    pthread_cond_t cv;
    jmp_buf exit_jb;
    int exiting;
    Ctx ctx;
    /* waiting */
    int wait, wait_uid, wait_cb;
    uint32_t wait_a, wait_b, wait_out;     /* need / bits, mode, out ptr */
    uint64_t deadline;                      /* 0 = none */
    uint32_t timeout_ptr;
    uint32_t wait_result;
    uint64_t ready_seq;
} KThread;

typedef struct { int uid, used; char name[32]; int count, max; uint32_t attr; } KSema;
typedef struct { int uid, used; char name[32]; uint32_t bits, attr; } KEvf;
typedef struct { int uid, used, owner; char name[32]; uint32_t func, arg, notify_arg; int count; } KCallback;
typedef struct { int uid, used; char name[32]; uint32_t addr, size; } KBlock;

#define MAX_THREADS 64
#define MAX_OBJS 256
static KThread g_threads[MAX_THREADS];
static KSema g_semas[MAX_OBJS];
static KEvf g_evfs[MAX_OBJS];
static KCallback g_cbs[MAX_OBJS];
static KBlock g_blocks[MAX_OBJS];

static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_done_cv = PTHREAD_COND_INITIALIZER;
static KThread *g_running;
static __thread KThread *t_self;
static int g_next_uid = 0x100;
static uint64_t g_ready_seq, g_t0;
static int g_exit_requested, g_exit_code;

#define VBLANK_US 16683ull                  /* 59.94 Hz */

/* the scheduler asks for the time on every system call: on arm64 read the
   CPU's own counter (a few ns) instead of going through clock_gettime */
uint64_t k_now_us(void) {
#if defined(__aarch64__)
    static uint64_t mul;                    /* microseconds per tick, 32.32 fixed point */
    if (!mul) {
        uint64_t freq;
        __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
        if (freq) mul = (uint64_t)(((unsigned __int128)1000000u << 32) / freq);
    }
    if (mul) {
        uint64_t cnt;
        __asm__ volatile("mrs %0, cntvct_el0" : "=r"(cnt));
        return (uint64_t)(((unsigned __int128)cnt * mul) >> 32);   /* multiply only, no division */
    }
#endif
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000ull + (uint64_t)ts.tv_nsec / 1000ull;
}
static uint32_t vcount_at(uint64_t now) { return (uint32_t)((now - g_t0) / VBLANK_US); }
uint32_t k_vcount(void) { return vcount_at(k_now_us()); }

void k_lock(void) { pthread_mutex_lock(&g_lock); }
void k_unlock(void) { pthread_mutex_unlock(&g_lock); }
Ctx *k_ctx(void) { return t_self ? &t_self->ctx : 0; }
int k_current_uid(void) { return t_self ? t_self->uid : 0; }

static KThread *find_thread(int uid) {
    for (int i = 0; i < MAX_THREADS; i++)
        if (g_threads[i].state != T_FREE && g_threads[i].uid == uid) return &g_threads[i];
    return 0;
}
#define FIND(arr, want) ({ __typeof__(&arr[0]) _r = 0; \
    for (int _i = 0; _i < MAX_OBJS; _i++) if (arr[_i].used && arr[_i].uid == (want)) { _r = &arr[_i]; break; } _r; })
#define ALLOC(arr) ({ __typeof__(&arr[0]) _r = 0; \
    for (int _i = 0; _i < MAX_OBJS; _i++) if (!arr[_i].used) { _r = &arr[_i]; memset(_r, 0, sizeof *_r); \
        _r->used = 1; _r->uid = g_next_uid++; break; } _r; })

/* ------------------------------------------------------------------ waits */

static void make_ready(KThread *t, uint32_t result) {
    t->state = T_READY;
    t->wait = W_NONE;
    t->wait_result = result;
    t->deadline = 0;
    t->ready_seq = ++g_ready_seq;
}

static int evf_match(KEvf *e, uint32_t bits, uint32_t mode) {
    return (mode & 1) ? (e->bits & bits) != 0 : (e->bits & bits) == bits;
}
static void evf_consume(KEvf *e, uint32_t bits, uint32_t mode, uint32_t out_ptr) {
    if (out_ptr) MEM_W32(out_ptr, e->bits);
    if (mode & 0x20) e->bits = 0;                  /* WAITCLEARALL */
    else if (mode & 0x10) e->bits &= ~bits;        /* WAITCLEAR (pattern) */
}

/* lock held: wake every waiter whose condition now holds, and expire timeouts */
static void check_waits(void) {
    uint64_t now = k_now_us();
    uint32_t vc = vcount_at(now);
    for (int i = 0; i < MAX_THREADS; i++) {
        KThread *t = &g_threads[i];
        if (t->state != T_WAITING) continue;
        switch (t->wait) {
        case W_DELAY:
            if (now >= t->deadline) { make_ready(t, 0); continue; }
            break;
        case W_VBLANK:
            if (vc != t->wait_a) { make_ready(t, 0); continue; }
            break;
        case W_SEMA: {
            KSema *s = FIND(g_semas, t->wait_uid);
            if (!s) { make_ready(t, K_ERR_WAIT_DELETE); continue; }
            if (s->count >= (int)t->wait_a) { s->count -= (int)t->wait_a; make_ready(t, 0); continue; }
            break;
        }
        case W_EVF: {
            KEvf *e = FIND(g_evfs, t->wait_uid);
            if (!e) { make_ready(t, K_ERR_WAIT_DELETE); continue; }
            if (evf_match(e, t->wait_a, t->wait_b)) { evf_consume(e, t->wait_a, t->wait_b, t->wait_out); make_ready(t, 0); continue; }
            break;
        }
        case W_THEND: {
            KThread *o = find_thread(t->wait_uid);
            if (!o || o->state == T_DEAD || o->state == T_DORMANT) {
                make_ready(t, o ? o->exit_status : 0);
                continue;
            }
            break;
        }
        }
        if (t->deadline && now >= t->deadline) {          /* timeout */
            if (t->timeout_ptr) MEM_W32(t->timeout_ptr, 0);
            make_ready(t, K_ERR_TIMEOUT);
        }
    }
}

static KThread *pick_ready(void) {
    KThread *best = 0;
    for (int i = 0; i < MAX_THREADS; i++) {
        KThread *t = &g_threads[i];
        if (t->state != T_READY) continue;
        if (!best || t->prio < best->prio || (t->prio == best->prio && t->ready_seq < best->ready_seq)) best = t;
    }
    return best;
}

static uint64_t next_deadline(void) {
    uint64_t dl = UINT64_MAX;
    for (int i = 0; i < MAX_THREADS; i++) {
        KThread *t = &g_threads[i];
        if (t->state != T_WAITING) continue;
        if (t->deadline && t->deadline < dl) dl = t->deadline;
        if (t->wait == W_VBLANK) {
            uint64_t v = g_t0 + (uint64_t)(t->wait_a + 1) * VBLANK_US;
            if (v < dl) dl = v;
        }
    }
    return dl;
}

static void dump_threads(void) {
    for (int i = 0; i < MAX_THREADS; i++) {
        KThread *t = &g_threads[i];
        if (t->state == T_FREE) continue;
        fprintf(stderr, "  thread %x %-24s prio %2x state %d wait %d on %x  pc~ra %08x\n",
                t->uid, t->name, t->prio, t->state, t->wait, t->wait_uid, t->ctx.r[31]);
    }
}

/* lock held. self has already set its own state (READY, WAITING or DEAD).
   Hands the baton to the best ready thread and, unless self is dead, blocks
   until self gets it back. */
static void schedule(KThread *self) {
    for (;;) {
        if (g_exit_requested) {
            pthread_cond_broadcast(&g_done_cv);
            if (self->state != T_DEAD) { pthread_mutex_unlock(&g_lock); for (;;) pause(); }
            return;
        }
        check_waits();
        KThread *next = pick_ready();
        if (next) {
            g_running = next;
            next->state = T_RUNNING;
            if (next != self) {
                pthread_cond_signal(&next->cv);
                if (self->state == T_DEAD) return;
                while (g_running != self && !g_exit_requested) pthread_cond_wait(&self->cv, &g_lock);
                if (g_exit_requested && g_running != self) continue;
            }
            return;
        }
        uint64_t dl = next_deadline();
        if (dl == UINT64_MAX) {
            int alive = 0;
            for (int i = 0; i < MAX_THREADS; i++)
                if (g_threads[i].state == T_WAITING) alive = 1;
            if (alive) { fprintf(stderr, "[kernel] deadlock: every thread is waiting with no timeout\n"); dump_threads(); }
            else fprintf(stderr, "[kernel] all threads finished\n");
            g_exit_requested = 1;
            g_exit_code = alive ? 6 : 0;
            continue;
        }
        g_running = 0;
        pthread_mutex_unlock(&g_lock);
        uint64_t now = k_now_us();
        if (dl > now) {
            struct timespec ts = {(time_t)((dl - now) / 1000000ull), (long)((dl - now) % 1000000ull) * 1000};
            nanosleep(&ts, 0);
        }
        pthread_mutex_lock(&g_lock);
    }
}

/* lock held */
void k_preempt_check(void) {
    KThread *self = t_self;
    check_waits();
    KThread *best = pick_ready();
    if (self && best && best->prio < self->prio) {
        self->state = T_READY;
        self->ready_seq = ++g_ready_seq;
        schedule(self);
    }
}

/* lock held: put self to sleep in a wait; returns the wait result */
static uint32_t block(KThread *self, int kind, int uid, uint32_t a, uint32_t b, uint32_t out,
                      uint32_t timeout_ptr, uint64_t deadline, int cb) {
    self->state = T_WAITING;
    self->wait = kind;
    self->wait_uid = uid;
    self->wait_a = a;
    self->wait_b = b;
    self->wait_out = out;
    self->wait_cb = cb;
    self->timeout_ptr = timeout_ptr;
    self->deadline = deadline;
    if (timeout_ptr && !deadline) self->deadline = k_now_us() + MEM_R32(timeout_ptr);
    schedule(self);
    if (cb) { pthread_mutex_unlock(&g_lock); k_callback_check(); pthread_mutex_lock(&g_lock); }
    return self->wait_result;
}

/* ---------------------------------------------------------------- threads */

static void *thread_main(void *arg) {
    KThread *t = arg;
    t_self = t;
    pthread_mutex_lock(&g_lock);
    while (g_running != t && !g_exit_requested) pthread_cond_wait(&t->cv, &g_lock);
    pthread_mutex_unlock(&g_lock);
    if (!g_exit_requested && !setjmp(t->exit_jb)) {
        recomp_call_indirect(&t->ctx, t->entry);
        t->exit_status = t->ctx.r[2];
    }
    pthread_mutex_lock(&g_lock);
    t->state = T_DEAD;
    if (t->stack_uid) { k_mem_free(t->stack_uid); t->stack_uid = 0; }
    schedule(t);
    pthread_mutex_unlock(&g_lock);
    return 0;
}

int k_thread_create(const char *name, uint32_t entry, int prio, uint32_t stack, uint32_t attr) {
    KThread *t = 0;
    for (int i = 0; i < MAX_THREADS; i++)
        if (g_threads[i].state == T_FREE) { t = &g_threads[i]; break; }
    if (!t) return (int)K_ERR_NO_MEMORY;
    memset(t, 0, sizeof *t);
    t->uid = g_next_uid++;
    snprintf(t->name, sizeof t->name, "%s", name ? name : "?");
    t->entry = entry;
    t->prio = prio;
    t->stack_size = (stack + 0xFF) & ~0xFFu;
    t->attr = attr;
    t->state = T_DORMANT;
    pthread_cond_init(&t->cv, 0);
    return t->uid;
}

int k_thread_start(int uid, uint32_t args, uint32_t argp) {
    KThread *t = find_thread(uid);
    if (!t) return (int)K_ERR_NOT_FOUND;
    if (t->state != T_DORMANT) return (int)K_ERR_NOT_DORMANT;
    t->stack_uid = k_mem_alloc(2, t->name, 1 /* high */, t->stack_size, 0);
    if (t->stack_uid < 0) return t->stack_uid;
    t->stack_addr = k_mem_head(t->stack_uid);
    memset(MEM_PTR(t->stack_addr), 0xFF, t->stack_size);
    uint32_t sp = t->stack_addr + t->stack_size;
    memset(&t->ctx, 0, sizeof t->ctx);
    t->ctx.thread = t;
    if (args && argp) {
        sp -= (args + 15) & ~15u;
        memmove(MEM_PTR(sp), MEM_PTR(argp), args);
        t->ctx.r[5] = sp;
    }
    t->ctx.r[4] = args;
    t->ctx.r[28] = g_module_gp;
    t->ctx.r[29] = sp - 64;
    t->ctx.r[31] = 0;
    for (int i = 0; i < 16; i++) t->ctx.vfpu_ctrl[i] = 0;
    t->ctx.vfpu_ctrl[0] = t->ctx.vfpu_ctrl[1] = 0xE4;
    make_ready(t, 0);
    pthread_attr_t pa;
    pthread_attr_init(&pa);
    pthread_attr_setstacksize(&pa, 16u << 20);       /* guest call depth = host call depth */
    pthread_attr_setdetachstate(&pa, PTHREAD_CREATE_DETACHED);
    pthread_create(&t->host, &pa, thread_main, t);
    pthread_attr_destroy(&pa);
    fprintf(stderr, "[kernel] start thread %x '%s' entry %08x prio %x stack %08x+%x\n",
            t->uid, t->name, t->entry, t->prio, t->stack_addr, t->stack_size);
    return 0;
}

void k_thread_exit(uint32_t status) {
    KThread *t = t_self;
    t->exit_status = status;
    longjmp(t->exit_jb, 1);
}

int k_thread_delete(int uid) {
    KThread *t = find_thread(uid);
    if (!t) return (int)K_ERR_NOT_FOUND;
    if (t->state == T_DEAD || t->state == T_DORMANT) t->state = T_FREE;
    return 0;
}

int k_thread_terminate(int uid) {
    KThread *t = find_thread(uid);
    if (!t) return (int)K_ERR_NOT_FOUND;
    if (t == t_self) { k_unlock(); k_thread_exit(0); }
    /* the host thread is parked waiting for the baton; it is simply never
       scheduled again (its host stack is leaked, which is fine for a game
       that terminates a handful of threads) */
    t->state = T_DEAD;
    t->wait = W_NONE;
    return 0;
}

int k_thread_wait_end(int uid, uint32_t timeout_ptr, int cb) {
    KThread *t = find_thread(uid);
    if (!t) return (int)K_ERR_NOT_FOUND;
    if (t->state == T_DEAD || t->state == T_DORMANT) return (int)t->exit_status;
    return (int)block(t_self, W_THEND, uid, 0, 0, 0, timeout_ptr, 0, cb);
}

int k_delay(uint64_t us, int cb) {
    if (us < 1) us = 1;
    return (int)block(t_self, W_DELAY, 0, 0, 0, 0, 0, k_now_us() + us, cb);
}

int k_wait_vblank(int cb) {
    return (int)block(t_self, W_VBLANK, 0, k_vcount(), 0, 0, 0, 0, cb);
}

/* ------------------------------------------------------------- semaphores */

int k_sema_create(const char *name, uint32_t attr, int init, int max) {
    KSema *s = ALLOC(g_semas);
    if (!s) return (int)K_ERR_NO_MEMORY;
    snprintf(s->name, sizeof s->name, "%s", name ? name : "?");
    s->attr = attr; s->count = init; s->max = max;
    return s->uid;
}
int k_sema_delete(int uid) {
    KSema *s = FIND(g_semas, uid);
    if (!s) return (int)K_ERR_NOT_FOUND;
    s->used = 0;
    k_preempt_check();
    return 0;
}
int k_sema_signal(int uid, int n) {
    KSema *s = FIND(g_semas, uid);
    if (!s) return (int)K_ERR_NOT_FOUND;
    s->count += n;
    if (s->max > 0 && s->count > s->max) s->count = s->max;
    k_preempt_check();
    return 0;
}
int k_sema_wait(int uid, int n, uint32_t timeout_ptr, int cb) {
    KSema *s = FIND(g_semas, uid);
    if (!s) return (int)K_ERR_NOT_FOUND;
    if (s->count >= n) { s->count -= n; return 0; }
    return (int)block(t_self, W_SEMA, uid, (uint32_t)n, 0, 0, timeout_ptr, 0, cb);
}
int k_sema_poll(int uid, int n) {
    KSema *s = FIND(g_semas, uid);
    if (!s) return (int)K_ERR_NOT_FOUND;
    if (s->count >= n) { s->count -= n; return 0; }
    return (int)K_ERR_SEMA_ZERO;
}

/* ------------------------------------------------------------ event flags */

int k_evf_create(const char *name, uint32_t attr, uint32_t bits) {
    KEvf *e = ALLOC(g_evfs);
    if (!e) return (int)K_ERR_NO_MEMORY;
    snprintf(e->name, sizeof e->name, "%s", name ? name : "?");
    e->attr = attr; e->bits = bits;
    return e->uid;
}
int k_evf_delete(int uid) {
    KEvf *e = FIND(g_evfs, uid);
    if (!e) return (int)K_ERR_NOT_FOUND;
    e->used = 0;
    k_preempt_check();
    return 0;
}
int k_evf_set(int uid, uint32_t bits) {
    KEvf *e = FIND(g_evfs, uid);
    if (!e) return (int)K_ERR_NOT_FOUND;
    e->bits |= bits;
    k_preempt_check();
    return 0;
}
int k_evf_clear(int uid, uint32_t bits) {
    KEvf *e = FIND(g_evfs, uid);
    if (!e) return (int)K_ERR_NOT_FOUND;
    e->bits &= bits;
    return 0;
}
int k_evf_wait(int uid, uint32_t bits, uint32_t mode, uint32_t out_ptr, uint32_t timeout_ptr, int cb) {
    KEvf *e = FIND(g_evfs, uid);
    if (!e) return (int)K_ERR_NOT_FOUND;
    if (evf_match(e, bits, mode)) { evf_consume(e, bits, mode, out_ptr); return 0; }
    return (int)block(t_self, W_EVF, uid, bits, mode, out_ptr, timeout_ptr, 0, cb);
}
int k_evf_poll(int uid, uint32_t bits, uint32_t mode, uint32_t out_ptr) {
    KEvf *e = FIND(g_evfs, uid);
    if (!e) return (int)K_ERR_NOT_FOUND;
    if (evf_match(e, bits, mode)) { evf_consume(e, bits, mode, out_ptr); return 0; }
    if (out_ptr) MEM_W32(out_ptr, e->bits);
    return (int)K_ERR_EVF_COND;
}

/* -------------------------------------------------------------- callbacks */

int k_callback_create(const char *name, uint32_t func, uint32_t arg) {
    KCallback *cb = ALLOC(g_cbs);
    if (!cb) return (int)K_ERR_NO_MEMORY;
    snprintf(cb->name, sizeof cb->name, "%s", name ? name : "?");
    cb->func = func; cb->arg = arg; cb->owner = k_current_uid();
    return cb->uid;
}
void k_callback_notify(int uid, uint32_t arg) {
    KCallback *cb = FIND(g_cbs, uid);
    if (cb) { cb->count++; cb->notify_arg = arg; }
}
/* lock NOT held: run this thread's pending callbacks; returns how many ran */
int k_callback_check(void) {
    int ran = 0, me = k_current_uid();
    for (int i = 0; i < MAX_OBJS; i++) {
        KCallback *cb = &g_cbs[i];
        if (!cb->used || cb->owner != me || !cb->count) continue;
        Ctx *c = k_ctx(), saved = *c;
        c->r[4] = (uint32_t)cb->count; c->r[5] = cb->notify_arg; c->r[6] = cb->arg;
        cb->count = 0;
        recomp_call_indirect(c, cb->func);
        uint32_t ret = c->r[2];
        *c = saved;
        if (ret) cb->used = 0;
        ran++;
    }
    return ran;
}

/* ----------------------------------------------------------------- memory */

#define USER_LO 0x08800000u
#define USER_HI 0x09FF0000u     /* the top 64 KB holds the boot arguments */

static int overlaps(uint32_t a, uint32_t size) {
    if (a < USER_LO || a + size > USER_HI) return 1;
    if (a < g_image_base + g_image_size && a + size > g_image_base) return 1;
    for (int i = 0; i < MAX_OBJS; i++) {
        KBlock *b = &g_blocks[i];
        if (b->used && a < b->addr + b->size && a + size > b->addr) return 1;
    }
    return 0;
}

/* candidate addresses are the partition edges and the edges of every block */
static uint32_t find_gap(uint32_t size, uint32_t align, int high) {
    uint32_t best = 0;
    int found = 0;
    uint32_t cands[2 * MAX_OBJS + 4];
    int n = 0;
    cands[n++] = USER_LO;
    cands[n++] = USER_HI - size;
    cands[n++] = g_image_base + g_image_size;
    cands[n++] = g_image_base - size;
    for (int i = 0; i < MAX_OBJS; i++)
        if (g_blocks[i].used) { cands[n++] = g_blocks[i].addr + g_blocks[i].size; cands[n++] = g_blocks[i].addr - size; }
    for (int i = 0; i < n; i++) {
        uint32_t a = cands[i];
        a = high ? a & ~(align - 1) : (a + align - 1) & ~(align - 1);
        if (overlaps(a, size)) continue;
        if (!found || (high ? a > best : a < best)) { best = a; found = 1; }
    }
    return found ? best : 0;
}

int k_mem_alloc(int partition, const char *name, int type, uint32_t size, uint32_t addr_or_align) {
    (void)partition;
    size = (size + 0xFF) & ~0xFFu;
    uint32_t align = 0x100, addr = 0;
    if (type == 3 || type == 4) { align = addr_or_align ? addr_or_align : 0x100; if (align < 0x100) align = 0x100; }
    if (type == 2) addr = overlaps(addr_or_align, size) ? 0 : addr_or_align;
    else addr = find_gap(size, align, type == 1 || type == 4);
    KBlock *b = addr ? ALLOC(g_blocks) : 0;
    if (b) {
        b->addr = addr; b->size = size;
        snprintf(b->name, sizeof b->name, "%s", name ? name : "?");
    }
    if (!b) {
        fprintf(stderr, "[kernel] alloc '%s' %x bytes type %d failed\n", name ? name : "?", size, type);
        return (int)K_ERR_NO_MEMORY;
    }
    memset(MEM_PTR(addr), 0, size);
    return b->uid;
}
int k_mem_free(int uid) {
    KBlock *b = FIND(g_blocks, uid);
    if (b) b->used = 0;
    return b ? 0 : (int)K_ERR_NOT_FOUND;
}
uint32_t k_mem_head(int uid) {
    KBlock *b = FIND(g_blocks, uid);
    return b ? b->addr : 0;
}
static uint32_t free_spans(int want_max) {
    /* walk the user range in 4 KB steps; cheap enough for an occasional query */
    uint32_t best = 0, total = 0, run = 0;
    for (uint32_t a = USER_LO; a < USER_HI; a += 0x1000) {
        if (!overlaps(a, 0x1000)) { run += 0x1000; total += 0x1000; if (run > best) best = run; }
        else run = 0;
    }
    return want_max ? best : total;
}
uint32_t k_mem_max_free(void) { return free_spans(1); }
uint32_t k_mem_total_free(void) { return free_spans(0); }

/* ---------------------------------------------------------------- startup */

void k_exit_game(int code) {
    k_lock();
    g_exit_requested = 1;
    g_exit_code = code;
    pthread_cond_broadcast(&g_done_cv);
    k_unlock();
    for (;;) pause();
}

int k_run(uint32_t entry, uint32_t args, uint32_t argp) {
    g_t0 = k_now_us();
    int uid = k_thread_create("module_start", entry, 0x20, 0x4000, 0);
    k_lock();
    k_thread_start(uid, args, argp);
    KThread *t = find_thread(uid);
    g_running = t;
    t->state = T_RUNNING;
    pthread_cond_signal(&t->cv);
    while (!g_exit_requested) pthread_cond_wait(&g_done_cv, &g_lock);
    int code = g_exit_code;
    k_unlock();
    return code;
}
