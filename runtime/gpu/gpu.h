/* Interface between the GE command decoder (ge.c) and a drawing backend
   (gpu_vk.c on Android, gpu_null.c for the command-line build).

   ge.c does everything PSP-specific on the CPU: vertex decoding, skinning,
   transform, lighting, primitive assembly, texture decoding. Vertices reach
   the backend in clip space for a render target of RT_W(stride) x RT_H PSP
   pixels; the backend scales that by the render-scale setting. */
#pragma once
#include <stdint.h>

#define GPU_RT_H 512            /* PSP-pixel height of every render target */

typedef struct {
    float x, y, z, w;           /* clip space */
    float u, v;                 /* normalized texture coordinates */
    uint32_t c0, c1;            /* RGBA8 (R in the low byte): primary, specular */
    float fog;                  /* fog factor, 1 = no fog */
    float vx, vy, vz;           /* view-space position (3D draws), for per-pixel relief */
} GpuVertex;

enum { GPU_TRIANGLES, GPU_LINES, GPU_POINTS };
enum { GPU_TEX_NONE, GPU_TEX_IMAGE, GPU_TEX_RT };

/* fragment flags */
#define GF_TEX        0x0001
#define GF_TFUNC(f)   (((f) & 7) << 1)
#define GF_TEXALPHA   0x0010
#define GF_DOUBLE     0x0020
#define GF_FOG        0x0040
#define GF_ATEST      0x0080
#define GF_AFUNC(f)   (((f) & 7) << 8)
#define GF_CLEAR      0x0800
#define GF_DEPAL      0x1000    /* texture is a render target read through the CLUT */
#define GF_DEPTHSRC   0x2000    /* ... its depth buffer, not its colors */
#define GF_PREMUL     0x4000    /* backend: upscaled texture drawn without alpha blending: rgb *= a */
#define GF_AMID       0x8000    /* backend: upscaled texture under alpha test: threshold at least 50% */
#define GF_RELIEF     0x10000   /* backend: per-pixel relief lighting from texture brightness */

typedef struct {
    /* render target */
    uint32_t fb_addr, fb_stride, fb_format;
    int topology;
    /* fixed-function state */
    uint8_t blend, blend_src, blend_dst, blend_op;
    uint32_t blend_fixa, blend_fixb;            /* RGB, R in the low byte */
    uint8_t depth_test, depth_func, depth_write;
    uint8_t color_mask;                         /* bit 0 R .. bit 3 A */
    int scissor[4];                             /* x1, y1, x2, y2 inclusive, PSP pixels */
    /* texture */
    int tex_mode;
    uint64_t tex_key;
    uint32_t tex_addr;                          /* PSP address of the texture data */
    uint64_t tex_dkey;                          /* hash of the pixel data only (palette excluded) */
    int tex_w, tex_h;                           /* PSP texture size */
    int ui;                                     /* 2D (through-mode) draw: HUD, menus, text */
    const uint32_t *tex_rgba;                   /* set when the backend lacks tex_key */
    uint32_t tex_rt_addr;                       /* for GPU_TEX_RT */
    uint8_t tex_linear_min, tex_linear_mag, tex_clamp_u, tex_clamp_v;
    /* GF_DEPAL: shift | mask << 8 | start << 16 | 32-bit CLUT << 26 (backend adds the
       source format in bits 24-25); clut_rgba holds 512 decoded entries */
    uint32_t depal;
    uint64_t clut_key;
    const uint32_t *clut_rgba;
    uint32_t zb_addr;                           /* depth buffer of this target */
    /* fragment constants */
    uint32_t flags;
    float texenv[4], fogcolor[4];
    float aref, amask;
    float light[4];             /* key light in view space: xyz direction (w 0) or position (w 1) */
    float zl[7];                /* 3D draws: depth -> view position (k0 k1 ax sx ay sy, valid) */
} GpuDraw;

typedef struct {
    float render_scale;         /* internal resolution multiplier (1 = native 480x272) */
    int linear_filter;          /* force bilinear on nearest-filtered textures */
    int vsync;
    int post_fx;                /* game glow / depth-blur passes on */
    int tex_scale;              /* UI/texture upscaling: 1 off, 2..32 (Scale2x) */
    int tex_dump;               /* save each new texture to <tex dir>/dump/<hash>.png */
    int tex_hd;                 /* use <tex dir>/replace/<hash>.bht when present */
    float relief;               /* surface relief lighting strength, 0 = off */
    float ao;                   /* ambient occlusion strength, 0 = off */
    int no_fog;                 /* ignore the game's distance fog */
    float view_dist;            /* camera far distance multiplier (1 = the game's) */
} GpuSettings;
extern float g_gpu_relief_dbg[2];
extern float g_gpu_ao_dbg[3];   /* debug: <dir>/relief "<height> <strength>" overrides */
extern char g_gpu_tex_dir[512];  /* texture pack folder ("" = none) */

extern GpuSettings g_gpu_settings;
extern int g_gpu_no_mips;           /* debug: <dir>/no_mips present = sample the top level only */
extern uint32_t g_gpu_debug_rt;     /* debug: present this render target instead of the frame */

/* backend */
int gpu_tex_has(uint64_t key);
int gpu_rt_live(uint32_t addr);              /* a render target was drawn at addr recently */
int gpu_zb_live(uint32_t addr);              /* ... with its depth buffer at addr */
void gpu_draw(const GpuDraw *d, const GpuVertex *v, int count);
void gpu_display(uint32_t addr, uint32_t stride, uint32_t format);   /* flip: present a frame */
void gpu_memory_written(uint32_t addr, uint32_t size);                /* CPU/transfer wrote VRAM */
uint64_t gpu_frame(void);
extern volatile uint64_t g_gpu_video_frame;   /* last frame a movie frame was decoded (texture packs skip video) */

/* ge.c */
void ge_command(uint32_t pc, uint32_t cmd, uint32_t base, uint32_t offset);
void ge_reset(void);
/* end of a displayed frame; dumps the next frame's draws while <dir>/dump_frame exists */
void ge_frame_end(const char *dir);
