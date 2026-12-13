/* Backend for the command-line build: decodes everything, draws nothing. */
#include "gpu.h"

static uint64_t g_frames;
int gpu_tex_has(uint64_t key) { (void)key; return 0; }
int gpu_rt_live(uint32_t addr) { (void)addr; return 0; }
int gpu_zb_live(uint32_t addr) { (void)addr; return 0; }
void gpu_draw(const GpuDraw *d, const GpuVertex *v, int count) { (void)d; (void)v; (void)count; }
void gpu_display(uint32_t addr, uint32_t stride, uint32_t format) { (void)addr; (void)stride; (void)format; g_frames++; }
void gpu_memory_written(uint32_t addr, uint32_t size) { (void)addr; (void)size; }
uint64_t gpu_frame(void) { return g_frames; }

uint32_t g_gpu_debug_rt;
int g_gpu_no_mips;
float g_gpu_relief_dbg[2];
float g_gpu_ao_dbg[3];
char g_gpu_tex_dir[512];
volatile uint64_t g_gpu_video_frame;
