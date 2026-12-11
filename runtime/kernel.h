/* Native replacement for the PSP kernel services the game uses. */
#pragma once
#include <stdint.h>

#include "recomp.h"

#define K_ERR_TIMEOUT      0x800201A8u
#define K_ERR_NOT_FOUND    0x80020198u
#define K_ERR_WAIT_DELETE  0x800201B5u
#define K_ERR_NO_MEMORY    0x800200D9u
#define K_ERR_SEMA_ZERO    0x800201ADu
#define K_ERR_EVF_COND     0x800201AFu
#define K_ERR_NOT_DORMANT  0x800201A4u

uint64_t k_now_us(void);
uint32_t k_vcount(void);

/* run module_start (and every thread it creates) until the game exits */
int k_run(uint32_t entry, uint32_t args, uint32_t argp);
void k_exit_game(int code);
Ctx *k_ctx(void);                        /* context of the running guest thread */
int k_current_uid(void);

/* every HLE function that touches kernel state wraps itself in these */
void k_lock(void);
void k_unlock(void);
void k_preempt_check(void);               /* lock held: yield if a higher-priority thread is ready */

/* threads */
int k_thread_create(const char *name, uint32_t entry, int prio, uint32_t stack, uint32_t attr);
int k_thread_start(int uid, uint32_t args, uint32_t argp);
void k_thread_exit(uint32_t status);     /* does not return */
int k_thread_delete(int uid);
int k_thread_terminate(int uid);
int k_thread_wait_end(int uid, uint32_t timeout_ptr, int cb);
int k_delay(uint64_t us, int cb);
int k_wait_vblank(int cb);

/* semaphores and event flags */
int k_sema_create(const char *name, uint32_t attr, int init, int max);
int k_sema_delete(int uid);
int k_sema_signal(int uid, int n);
int k_sema_wait(int uid, int n, uint32_t timeout_ptr, int cb);
int k_sema_poll(int uid, int n);
int k_evf_create(const char *name, uint32_t attr, uint32_t bits);
int k_evf_delete(int uid);
int k_evf_set(int uid, uint32_t bits);
int k_evf_clear(int uid, uint32_t bits);
int k_evf_wait(int uid, uint32_t bits, uint32_t mode, uint32_t out_ptr, uint32_t timeout_ptr, int cb);
int k_evf_poll(int uid, uint32_t bits, uint32_t mode, uint32_t out_ptr);

/* callbacks */
int k_callback_create(const char *name, uint32_t func, uint32_t arg);
void k_callback_notify(int uid, uint32_t arg);
int k_callback_check(void);

/* user memory partition (lock held, like every k_ function except k_run,
   k_exit_game and k_callback_check) */
int k_mem_alloc(int partition, const char *name, int type, uint32_t size, uint32_t addr_or_align);
int k_mem_free(int uid);
uint32_t k_mem_head(int uid);
uint32_t k_mem_max_free(void);
uint32_t k_mem_total_free(void);
