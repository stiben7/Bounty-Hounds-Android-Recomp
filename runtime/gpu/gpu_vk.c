/* Vulkan backend for the GE decoder.

   Render targets: one color image (RGBA8) + depth/stencil per PSP framebuffer
   address, sized stride x GPU_RT_H PSP pixels times the render scale, kept in
   VK_IMAGE_LAYOUT_GENERAL so they can be drawn to and sampled without layout
   juggling. Draws are recorded into the current frame's command buffer;
   texture uploads go into a separate upload command buffer submitted first.
   gpu_display() (the game's sceDisplaySetFrameBuf) submits the frame and
   presents the displayed target, pre-rotated for the device orientation.

   Threads: the game thread does all Vulkan work. The Android main thread only
   hands over / takes back the window through gpu_set_window(). */
#define VK_USE_PLATFORM_ANDROID_KHR
#include <android/log.h>
#include <android/native_window.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include <dirent.h>
#include <errno.h>
#include <sys/stat.h>
#include <unistd.h>
#include <zlib.h>

#include "../recomp.h"
#include "gpu.h"
#include "upscale.h"
#include "gpu_vk.h"
#include "shaders.h"

#define LOG(...) __android_log_print(ANDROID_LOG_INFO, "bhgpu", __VA_ARGS__)
#define CK(x) do { VkResult _r = (x); if (_r != VK_SUCCESS) LOG("%s failed: %d (line %d)", #x, _r, __LINE__); } while (0)

#define FRAMES 2
#define VB_SIZE (16u << 20)
#define STAGE_SIZE (48u << 20)
#define MAX_TEX 4096
#define TEX_BUDGET (768ll << 20)     /* GPU memory for cached textures */
#define UP_RAM_CAP (160ll << 20)     /* finished background results waiting for upload */
#define MAX_RT 32
#define MAX_PIPE 512

typedef struct { VkImage img; VkDeviceMemory mem; VkImageView view; int w, h; uint64_t key; uint64_t last; int used, scaled, premul_ok, levels; } Tex;
typedef struct {
    int used;
    uint32_t addr, stride, format;
    int pw, ph;                     /* pixel size (scaled) */
    float scale;
    VkImage color, depth;
    VkDeviceMemory cmem, dmem;
    VkImageView cview, dview, dsview;      /* dsview: depth only, for sampling */
    uint32_t zaddr;
    VkFramebuffer fb;
    VkFramebuffer ao_fb;            /* colour only, for the ambient occlusion pass */
    float zl[6];                    /* depth -> view position of this frame's 3D scene */
    int z3d;                        /* depth-writing 3D draws since the last occlusion pass */
    uint64_t ao_frame;
    uint64_t drawn_frame;
    uint64_t seq;                   /* draw order across targets: newest wins */
} RT;
typedef struct { uint64_t key; VkPipeline pipe; } Pipe;

typedef struct {
    VkCommandBuffer cmd, upload;
    VkFence fence;
    VkSemaphore acquired;
    VkBuffer vb, stage;
    VkDeviceMemory vbmem, stagemem;
    uint8_t *vbmap, *stagemap;
    uint32_t vboff, stageoff;
    VkDescriptorPool dpool;
    int upload_used;
} Frame;

static struct {
    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    VkPhysicalDeviceMemoryProperties memprops;
    VkCommandPool pool;
    VkFormat depth_fmt;
    VkRenderPass rt_pass, present_pass;
    VkDescriptorSetLayout dsl;
    VkPipelineLayout ge_layout, present_layout;
    VkShaderModule ge_vs, ge_fs, pr_vs, pr_fs;
    VkPipeline present_pipe;
    VkSampler samplers[8];          /* bit0 linear min, bit1 linear mag, bit2 clamp (both axes) */
    VkSampler flat_samplers[8];     /* same, top mip level only (debug A/B) */
    float max_aniso;                /* anisotropic filtering, 1 = off */
    VkSampler present_sampler;
    VkPipelineCache pcache;
    Frame fr[FRAMES];
    int fi;
    int frame_open;
    uint64_t frame_no;
    /* surface */
    VkSurfaceKHR surface;
    VkSwapchainKHR swapchain;
    VkFormat sc_fmt;
    VkExtent2D sc_ext;
    VkSurfaceTransformFlagBitsKHR transform;
    uint32_t sc_count;
    VkImage sc_img[8];
    VkImageView sc_view[8];
    VkFramebuffer sc_fb[8];
    VkSemaphore sc_done[8];
    /* draw state */
    RT *cur_rt;
    int in_pass;
    VkPipeline cur_pipe;
    /* objects */
    Tex tex[MAX_TEX];
    int64_t tex_bytes;              /* GPU memory held by cached textures */
    RT rt[MAX_RT];
    Pipe pipes[MAX_PIPE];
    Tex white, display;             /* 1x1 white; CPU framebuffer upload */
    int ready;
    uint64_t seq;
    VkPipelineLayout reint_layout;
    VkShaderModule ri_vs, ri_fs;
    VkPipeline reint_pipe;
    /* ambient occlusion */
    VkRenderPass ao_pass1, ao_pass2;
    VkPipelineLayout ao_layout;
    VkPipeline ao_pipe1, ao_pipe2;
    VkShaderModule ao_vs, ao_fs1, ao_fs2;
    VkImage ao_img; VkDeviceMemory ao_mem; VkImageView ao_view; VkFramebuffer ao_fb;
    int ao_w, ao_h;
} V;

/* --------------------------------------------------------- window handoff */

static pthread_mutex_t g_win_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_win_cv = PTHREAD_COND_INITIALIZER;
static ANativeWindow *g_win_pending, *g_win_current;
static int g_win_changed;

void gpu_set_window(ANativeWindow *w) {
    pthread_mutex_lock(&g_win_lock);
    g_win_pending = w;
    g_win_changed = 1;
    pthread_cond_broadcast(&g_win_cv);
    if (!w) {                       /* wait (bounded) until the game thread let go of the old window */
        struct timespec ts;
        clock_gettime(CLOCK_REALTIME, &ts);
        ts.tv_sec += 2;
        while (g_win_current && g_win_changed) if (pthread_cond_timedwait(&g_win_cv, &g_win_lock, &ts)) break;
    }
    pthread_mutex_unlock(&g_win_lock);
}

/* ---------------------------------------------------------------- helpers */

static uint32_t mem_type(uint32_t bits, VkMemoryPropertyFlags want) {
    for (uint32_t i = 0; i < V.memprops.memoryTypeCount; i++)
        if ((bits & (1u << i)) && (V.memprops.memoryTypes[i].propertyFlags & want) == want) return i;
    return 0;
}

static void make_buffer(VkDeviceSize size, VkBufferUsageFlags usage, VkBuffer *b, VkDeviceMemory *m, uint8_t **map) {
    VkBufferCreateInfo bi = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, 0, 0, size, usage, VK_SHARING_MODE_EXCLUSIVE};
    CK(vkCreateBuffer(V.dev, &bi, 0, b));
    VkMemoryRequirements r;
    vkGetBufferMemoryRequirements(V.dev, *b, &r);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, r.size,
                               mem_type(r.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)};
    CK(vkAllocateMemory(V.dev, &ai, 0, m));
    CK(vkBindBufferMemory(V.dev, *b, *m, 0));
    CK(vkMapMemory(V.dev, *m, 0, size, 0, (void **)map));
}

static void make_image_mips(int w, int h, int levels, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                            VkImage *img, VkDeviceMemory *mem, VkImageView *view) {
    VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = (VkExtent3D){(uint32_t)w, (uint32_t)h, 1};
    ii.mipLevels = (uint32_t)levels;
    ii.arrayLayers = 1;
    ii.samples = VK_SAMPLE_COUNT_1_BIT;
    ii.tiling = VK_IMAGE_TILING_OPTIMAL;
    ii.usage = usage;
    ii.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    CK(vkCreateImage(V.dev, &ii, 0, img));
    VkMemoryRequirements r;
    vkGetImageMemoryRequirements(V.dev, *img, &r);
    VkMemoryAllocateInfo ai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, 0, r.size,
                               mem_type(r.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)};
    CK(vkAllocateMemory(V.dev, &ai, 0, mem));
    CK(vkBindImageMemory(V.dev, *img, *mem, 0));
    VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
    vi.image = *img;
    vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
    vi.format = fmt;
    vi.subresourceRange = (VkImageSubresourceRange){aspect, 0, (uint32_t)levels, 0, 1};
    CK(vkCreateImageView(V.dev, &vi, 0, view));
}
static void make_image(int w, int h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                       VkImage *img, VkDeviceMemory *mem, VkImageView *view) {
    make_image_mips(w, h, 1, fmt, usage, aspect, img, mem, view);
}

static void barrier_image(VkCommandBuffer cb, VkImage img, VkImageAspectFlags aspect, VkImageLayout from, VkImageLayout to,
                          VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, 0, sa, da, from, to,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {aspect, 0, 1, 0, 1}};
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, 0, 0, 0, 1, &b);
}

static VkShaderModule shader(const uint32_t *code, size_t size) {
    VkShaderModuleCreateInfo ci = {VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, 0, 0, size, code};
    VkShaderModule m;
    CK(vkCreateShaderModule(V.dev, &ci, 0, &m));
    return m;
}

/* ------------------------------------------------------------- device init */

static void init_device(void) {
    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO, 0, "Bounty Hounds recomp", 1, "bhrecomp", 1, VK_API_VERSION_1_1};
    const char *iext[] = {VK_KHR_SURFACE_EXTENSION_NAME, VK_KHR_ANDROID_SURFACE_EXTENSION_NAME};
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO, 0, 0, &app, 0, 0, 2, iext};
    CK(vkCreateInstance(&ici, 0, &V.inst));
    uint32_t n = 1;
    VkPhysicalDevice pd[4];
    n = 4;
    vkEnumeratePhysicalDevices(V.inst, &n, pd);
    V.phys = pd[0];
    VkPhysicalDeviceProperties props;
    vkGetPhysicalDeviceProperties(V.phys, &props);
    LOG("GPU: %s (Vulkan %u.%u)", props.deviceName, VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion));
    vkGetPhysicalDeviceMemoryProperties(V.phys, &V.memprops);
    uint32_t qn = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(V.phys, &qn, 0);
    VkQueueFamilyProperties qp[16];
    if (qn > 16) qn = 16;
    vkGetPhysicalDeviceQueueFamilyProperties(V.phys, &qn, qp);
    for (uint32_t i = 0; i < qn; i++) if (qp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) { V.qfam = i; break; }
    float prio = 1;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO, 0, 0, V.qfam, 1, &prio};
    const char *dext[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    VkPhysicalDeviceFeatures feat = {0}, have;
    vkGetPhysicalDeviceFeatures(V.phys, &have);
    feat.depthClamp = have.depthClamp;
    feat.samplerAnisotropy = have.samplerAnisotropy;
    V.max_aniso = have.samplerAnisotropy ? props.limits.maxSamplerAnisotropy : 1.0f;
    if (V.max_aniso > 16.0f) V.max_aniso = 16.0f;
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, 0, 0, 1, &qci, 0, 0, 1, dext, &feat};
    CK(vkCreateDevice(V.phys, &dci, 0, &V.dev));
    vkGetDeviceQueue(V.dev, V.qfam, 0, &V.queue);

    VkFormat dcands[] = {VK_FORMAT_D24_UNORM_S8_UINT, VK_FORMAT_D32_SFLOAT_S8_UINT, VK_FORMAT_D16_UNORM};
    for (int i = 0; i < 3; i++) {
        VkFormatProperties fp;
        vkGetPhysicalDeviceFormatProperties(V.phys, dcands[i], &fp);
        if (fp.optimalTilingFeatures & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) { V.depth_fmt = dcands[i]; break; }
    }

    VkCommandPoolCreateInfo cpi = {VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, 0, VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, V.qfam};
    CK(vkCreateCommandPool(V.dev, &cpi, 0, &V.pool));

    /* render target pass: keep contents, GENERAL layout throughout */
    VkAttachmentDescription at[2] = {
        {0, VK_FORMAT_R8G8B8A8_UNORM, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL},
        {0, V.depth_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
         VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL}};
    VkAttachmentReference cref = {0, VK_IMAGE_LAYOUT_GENERAL}, dref = {1, VK_IMAGE_LAYOUT_GENERAL};
    VkSubpassDescription sp = {0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 0, 1, &cref, 0, &dref};
    VkRenderPassCreateInfo rpi = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, 0, 0, 2, at, 1, &sp};
    CK(vkCreateRenderPass(V.dev, &rpi, 0, &V.rt_pass));

    VkDescriptorSetLayoutBinding b[2] = {{0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT},
                                         {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_FRAGMENT_BIT}};
    VkDescriptorSetLayoutCreateInfo dli = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, 0, 0, 2, b};
    CK(vkCreateDescriptorSetLayout(V.dev, &dli, 0, &V.dsl));
    VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 96};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &V.dsl, 1, &pr};
    CK(vkCreatePipelineLayout(V.dev, &pli, 0, &V.ge_layout));
    VkPushConstantRange pr2 = {VK_SHADER_STAGE_VERTEX_BIT, 0, 64};
    VkPipelineLayoutCreateInfo pli2 = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &V.dsl, 1, &pr2};
    CK(vkCreatePipelineLayout(V.dev, &pli2, 0, &V.present_layout));

    V.ge_vs = shader(k_ge_vert, sizeof k_ge_vert);
    V.ge_fs = shader(k_ge_frag, sizeof k_ge_frag);
    V.pr_vs = shader(k_present_vert, sizeof k_present_vert);
    V.pr_fs = shader(k_present_frag, sizeof k_present_frag);
    VkPipelineCacheCreateInfo pci = {VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO};
    CK(vkCreatePipelineCache(V.dev, &pci, 0, &V.pcache));

    for (int i = 0; i < 8; i++) {
        VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
        si.minFilter = (i & 1) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        si.magFilter = (i & 2) ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
        /* textures carry mip chains: trilinear + anisotropic when the game asks for
           linear minification, nearest mip otherwise (keeps the pixel look) */
        si.mipmapMode = (i & 1) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
        VkSamplerAddressMode am = (i & 4) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        si.addressModeU = si.addressModeV = si.addressModeW = am;
        si.maxLod = VK_LOD_CLAMP_NONE;
        si.anisotropyEnable = (i & 1) && V.max_aniso > 1.0f;
        si.maxAnisotropy = si.anisotropyEnable ? V.max_aniso : 1.0f;
        CK(vkCreateSampler(V.dev, &si, 0, &V.samplers[i]));
        si.maxLod = 0; si.anisotropyEnable = VK_FALSE; si.maxAnisotropy = 1.0f;
        CK(vkCreateSampler(V.dev, &si, 0, &V.flat_samplers[i]));
    }
    VkSamplerCreateInfo si = {VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO};
    si.minFilter = si.magFilter = VK_FILTER_LINEAR;
    si.addressModeU = si.addressModeV = si.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    CK(vkCreateSampler(V.dev, &si, 0, &V.present_sampler));

    for (int i = 0; i < FRAMES; i++) {
        Frame *f = &V.fr[i];
        VkCommandBuffer cbs[2];
        VkCommandBufferAllocateInfo cai = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, 0, V.pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 2};
        CK(vkAllocateCommandBuffers(V.dev, &cai, cbs));
        f->cmd = cbs[0]; f->upload = cbs[1];
        VkFenceCreateInfo fci = {VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, 0, VK_FENCE_CREATE_SIGNALED_BIT};
        CK(vkCreateFence(V.dev, &fci, 0, &f->fence));
        VkSemaphoreCreateInfo sci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        CK(vkCreateSemaphore(V.dev, &sci, 0, &f->acquired));
        make_buffer(VB_SIZE, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, &f->vb, &f->vbmem, &f->vbmap);
        make_buffer(STAGE_SIZE, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, &f->stage, &f->stagemem, &f->stagemap);
        VkDescriptorPoolSize ps = {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 16384};
        VkDescriptorPoolCreateInfo dpi = {VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO, 0, 0, 8192, 1, &ps};
        CK(vkCreateDescriptorPool(V.dev, &dpi, 0, &f->dpool));
    }
    V.ready = 1;
}

/* ------------------------------------------------------------- swapchain */

static void destroy_swapchain(void) {
    if (!V.swapchain) return;
    vkDeviceWaitIdle(V.dev);
    for (uint32_t i = 0; i < V.sc_count; i++) {
        vkDestroyFramebuffer(V.dev, V.sc_fb[i], 0);
        vkDestroyImageView(V.dev, V.sc_view[i], 0);
        vkDestroySemaphore(V.dev, V.sc_done[i], 0);
    }
    vkDestroySwapchainKHR(V.dev, V.swapchain, 0);
    V.swapchain = 0;
}

static void create_swapchain(void) {
    VkSurfaceCapabilitiesKHR caps;
    CK(vkGetPhysicalDeviceSurfaceCapabilitiesKHR(V.phys, V.surface, &caps));
    uint32_t nf = 16;
    VkSurfaceFormatKHR fmts[16];
    vkGetPhysicalDeviceSurfaceFormatsKHR(V.phys, V.surface, &nf, fmts);
    V.sc_fmt = fmts[0].format;
    for (uint32_t i = 0; i < nf; i++)
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM || fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM) { V.sc_fmt = fmts[i].format; break; }
    V.transform = caps.currentTransform;
    VkExtent2D ext = caps.currentExtent;
    if (V.transform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR)) {
        uint32_t t = ext.width; ext.width = ext.height; ext.height = t;
    }
    V.sc_ext = ext;
    uint32_t np = 8;
    VkPresentModeKHR modes[8], mode = VK_PRESENT_MODE_FIFO_KHR;
    vkGetPhysicalDeviceSurfacePresentModesKHR(V.phys, V.surface, &np, modes);
    if (!g_gpu_settings.vsync)
        for (uint32_t i = 0; i < np; i++) if (modes[i] == VK_PRESENT_MODE_MAILBOX_KHR) mode = modes[i];
    uint32_t count = caps.minImageCount + 1;
    if (caps.maxImageCount && count > caps.maxImageCount) count = caps.maxImageCount;
    VkCompositeAlphaFlagBitsKHR ca = (caps.supportedCompositeAlpha & VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR) ?
        VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR : VK_COMPOSITE_ALPHA_INHERIT_BIT_KHR;
    VkSwapchainCreateInfoKHR sci = {VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR};
    sci.surface = V.surface;
    sci.minImageCount = count;
    sci.imageFormat = V.sc_fmt;
    sci.imageColorSpace = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    sci.imageExtent = ext;
    sci.imageArrayLayers = 1;
    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT;
    sci.preTransform = V.transform;
    sci.compositeAlpha = ca;
    sci.presentMode = mode;
    sci.clipped = VK_TRUE;
    CK(vkCreateSwapchainKHR(V.dev, &sci, 0, &V.swapchain));
    V.sc_count = 8;
    vkGetSwapchainImagesKHR(V.dev, V.swapchain, &V.sc_count, V.sc_img);
    if (!V.present_pass) {
        VkAttachmentDescription a = {0, V.sc_fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_CLEAR, VK_ATTACHMENT_STORE_OP_STORE,
                                     VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE,
                                     VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR};
        VkAttachmentReference r = {0, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL};
        VkSubpassDescription sp = {0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 0, 1, &r};
        VkSubpassDependency dep = {VK_SUBPASS_EXTERNAL, 0, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                   VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0};
        VkRenderPassCreateInfo rpi = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, 0, 0, 1, &a, 1, &sp, 1, &dep};
        CK(vkCreateRenderPass(V.dev, &rpi, 0, &V.present_pass));
        /* present pipeline */
        VkPipelineShaderStageCreateInfo st[2] = {
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_VERTEX_BIT, V.pr_vs, "main"},
            {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_FRAGMENT_BIT, V.pr_fs, "main"}};
        VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
        VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, 0, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP};
        VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, 0, 0, 1, 0, 1, 0};
        VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
        rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1;
        VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, 0, 0, VK_SAMPLE_COUNT_1_BIT};
        VkPipelineColorBlendAttachmentState cba = {0};
        cba.colorWriteMask = 15;
        VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, 0, 0, 0, 0, 1, &cba};
        VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
        VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, 0, 0, 2, dyn};
        VkGraphicsPipelineCreateInfo gp = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, 0, 0, 2, st, &vi, &ia, 0, &vp, &rs, &ms, 0, &cb, &ds,
                                           V.present_layout, V.present_pass, 0};
        CK(vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &gp, 0, &V.present_pipe));
    }
    for (uint32_t i = 0; i < V.sc_count; i++) {
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = V.sc_img[i];
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = V.sc_fmt;
        vi.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        CK(vkCreateImageView(V.dev, &vi, 0, &V.sc_view[i]));
        VkFramebufferCreateInfo fi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, 0, 0, V.present_pass, 1, &V.sc_view[i], ext.width, ext.height, 1};
        CK(vkCreateFramebuffer(V.dev, &fi, 0, &V.sc_fb[i]));
        VkSemaphoreCreateInfo sci2 = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        CK(vkCreateSemaphore(V.dev, &sci2, 0, &V.sc_done[i]));
    }
    LOG("swapchain %ux%u, %u images, transform %u, format %d", ext.width, ext.height, V.sc_count, V.transform, V.sc_fmt);
}

/* game thread: pick up window changes; blocks while the app has no window */
static int poll_window(void) {
    pthread_mutex_lock(&g_win_lock);
    while (g_win_changed || !g_win_current) {
        if (g_win_changed) {
            ANativeWindow *w = g_win_pending;
            g_win_changed = 0;
            if (V.ready && V.swapchain) destroy_swapchain();
            if (V.surface) { vkDestroySurfaceKHR(V.inst, V.surface, 0); V.surface = 0; }
            g_win_current = w;
            pthread_cond_broadcast(&g_win_cv);
            if (w) {
                pthread_mutex_unlock(&g_win_lock);
                if (!V.ready) init_device();
                VkAndroidSurfaceCreateInfoKHR si = {VK_STRUCTURE_TYPE_ANDROID_SURFACE_CREATE_INFO_KHR, 0, 0, w};
                CK(vkCreateAndroidSurfaceKHR(V.inst, &si, 0, &V.surface));
                VkBool32 ok = 0;
                vkGetPhysicalDeviceSurfaceSupportKHR(V.phys, V.qfam, V.surface, &ok);
                create_swapchain();
                pthread_mutex_lock(&g_win_lock);
            }
            continue;
        }
        pthread_cond_wait(&g_win_cv, &g_win_lock);   /* backgrounded: the game waits here */
    }
    pthread_mutex_unlock(&g_win_lock);
    return 1;
}

/* ----------------------------------------------------------------- frames */

static Frame *frame(void) { return &V.fr[V.fi]; }

static void tex_flush_if_changed(void);
static void begin_frame(void) {
    if (V.frame_open) return;
    if (!V.ready) poll_window();
    Frame *f = frame();
    CK(vkWaitForFences(V.dev, 1, &f->fence, VK_TRUE, UINT64_MAX));
    tex_flush_if_changed();
    CK(vkResetDescriptorPool(V.dev, f->dpool, 0));
    f->vboff = f->stageoff = 0;
    f->upload_used = 0;
    VkCommandBufferBeginInfo bi = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, 0, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT};
    CK(vkBeginCommandBuffer(f->cmd, &bi));
    CK(vkBeginCommandBuffer(f->upload, &bi));
    /* everything uploaded before this frame's draws is visible to them */
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT};
    vkCmdPipelineBarrier(f->cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, 0, 1, &mb, 0, 0, 0, 0);
    V.frame_open = 1;
    V.cur_rt = 0;
    V.in_pass = 0;
    V.cur_pipe = 0;
    if (!V.white.img) {                   /* 1x1 white for untextured draws */
        make_image(1, 1, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &V.white.img, &V.white.mem, &V.white.view);
        barrier_image(f->upload, V.white.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        VkClearColorValue white = {{1, 1, 1, 1}};
        VkImageSubresourceRange rr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        vkCmdClearColorImage(f->upload, V.white.img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &white, 1, &rr);
        barrier_image(f->upload, V.white.img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                      VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
        f->upload_used = 1;
    }
}

static void end_pass(void) {
    if (!V.in_pass) return;
    Frame *f = frame();
    vkCmdEndRenderPass(f->cmd);
    VkMemoryBarrier mb = {VK_STRUCTURE_TYPE_MEMORY_BARRIER, 0,
                          VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                          VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT |
                          VK_ACCESS_TRANSFER_READ_BIT};
    vkCmdPipelineBarrier(f->cmd, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         0, 1, &mb, 0, 0, 0, 0);
    V.in_pass = 0;
    V.cur_rt = 0;
    V.cur_pipe = 0;
}

/* ------------------------------------------------------- render targets */

static void destroy_rt(RT *r) {
    vkDeviceWaitIdle(V.dev);
    vkDestroyFramebuffer(V.dev, r->fb, 0);
    if (r->ao_fb) vkDestroyFramebuffer(V.dev, r->ao_fb, 0);
    vkDestroyImageView(V.dev, r->cview, 0); vkDestroyImageView(V.dev, r->dview, 0); vkDestroyImageView(V.dev, r->dsview, 0);
    vkDestroyImage(V.dev, r->color, 0); vkDestroyImage(V.dev, r->depth, 0);
    vkFreeMemory(V.dev, r->cmem, 0); vkFreeMemory(V.dev, r->dmem, 0);
    memset(r, 0, sizeof *r);
}

/* most recently drawn target at this address (any width) */
static RT *find_rt(uint32_t addr) {
    RT *best = 0;
    for (int i = 0; i < MAX_RT; i++)
        if (V.rt[i].used && V.rt[i].addr == addr && (!best || V.rt[i].seq > best->seq)) best = &V.rt[i];
    return best;
}

static int bpp(uint32_t format) { return format == 3 ? 4 : 2; }

static RT *get_rt(uint32_t addr, uint32_t stride, uint32_t format, int *xoff) {
    /* keyed by address and width: games reuse one VRAM area at several
       widths (blur / bloom chains), and rebuilding would stall every frame */
    RT *r = 0;
    float scale = g_gpu_settings.render_scale;
    *xoff = 0;
    /* an address inside the first row of an existing target of the same
       layout is that target, shifted right (games draw half-screens this way) */
    for (int i = 0; i < MAX_RT; i++) {
        RT *e = &V.rt[i];
        if (e->used && e->stride == stride && e->format == format && addr > e->addr &&
            addr - e->addr < stride * (uint32_t)bpp(format) && (addr - e->addr) % (uint32_t)bpp(format) == 0 && e->scale == scale) {
            *xoff = (int)((addr - e->addr) / (uint32_t)bpp(format));
            return e;
        }
    }
    for (int i = 0; i < MAX_RT && !r; i++)
        if (V.rt[i].used && V.rt[i].addr == addr && V.rt[i].stride == stride) r = &V.rt[i];
    if (r && r->scale != scale) { end_pass(); destroy_rt(r); r = 0; }
    if (r) { r->format = format; return r; }
    for (int i = 0; i < MAX_RT && !r; i++) if (!V.rt[i].used) r = &V.rt[i];
    if (!r) {                           /* evict the least recently drawn */
        r = &V.rt[0];
        for (int i = 1; i < MAX_RT; i++) if (V.rt[i].drawn_frame < r->drawn_frame) r = &V.rt[i];
        end_pass(); destroy_rt(r);
    }
    r->used = 1; r->addr = addr; r->stride = stride; r->format = format; r->scale = scale;
    r->pw = (int)(stride * scale); r->ph = (int)(GPU_RT_H * scale);
    make_image(r->pw, r->ph, VK_FORMAT_R8G8B8A8_UNORM,
               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
               VK_IMAGE_ASPECT_COLOR_BIT, &r->color, &r->cmem, &r->cview);
    VkImageAspectFlags da = VK_IMAGE_ASPECT_DEPTH_BIT | (V.depth_fmt == VK_FORMAT_D16_UNORM ? 0 : VK_IMAGE_ASPECT_STENCIL_BIT);
    make_image(r->pw, r->ph, V.depth_fmt, VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
               da, &r->depth, &r->dmem, &r->dview);
    {
        VkImageViewCreateInfo vi = {VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO};
        vi.image = r->depth;
        vi.viewType = VK_IMAGE_VIEW_TYPE_2D;
        vi.format = V.depth_fmt;
        vi.subresourceRange = (VkImageSubresourceRange){VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, 1};
        CK(vkCreateImageView(V.dev, &vi, 0, &r->dsview));
    }
    /* depth views may only carry the depth aspect when sampled; as attachment both are fine */
    VkImageView views[2] = {r->cview, r->dview};
    VkFramebufferCreateInfo fi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, 0, 0, V.rt_pass, 2, views, (uint32_t)r->pw, (uint32_t)r->ph, 1};
    CK(vkCreateFramebuffer(V.dev, &fi, 0, &r->fb));
    /* to GENERAL, cleared, in the upload buffer (runs before this frame's draws) */
    Frame *f = frame();
    barrier_image(f->upload, r->color, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                  0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    barrier_image(f->upload, r->depth, da, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                  0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkClearColorValue cc = {{0, 0, 0, 0}};
    VkClearDepthStencilValue dc = {0, 0};
    VkImageSubresourceRange cr = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}, dr = {da, 0, 1, 0, 1};
    vkCmdClearColorImage(f->upload, r->color, VK_IMAGE_LAYOUT_GENERAL, &cc, 1, &cr);
    vkCmdClearDepthStencilImage(f->upload, r->depth, VK_IMAGE_LAYOUT_GENERAL, &dc, 1, &dr);
    f->upload_used = 1;
    LOG("render target %08x stride %u -> %dx%d", addr, stride, r->pw, r->ph);
    return r;
}

/* ---------------------------------------------------------------- textures */

static Tex *find_tex(uint64_t key) {
    uint32_t h = (uint32_t)(key ^ (key >> 32)) % MAX_TEX;
    for (int i = 0; i < 64; i++) {
        Tex *t = &V.tex[(h + (uint32_t)i) % MAX_TEX];
        if (t->used && t->key == key) return t;
    }
    return 0;
}

/* the cache key includes the upscaling factor, so changing it rebuilds textures */
static uint64_t scaled_key(uint64_t key) { return key ^ ((uint64_t)g_gpu_settings.tex_scale * 0x9E3779B97F4A7C15ull); }

static Tex *create_tex(uint64_t key, int w, int h, const uint32_t *rgba);
static uint64_t raw_key(uint64_t key) { return key ^ 0x9E3779B97F4A7C15ull; }   /* factor 1 */

/* ---------------------------------------------- background texture upscaling
   Upscaling runs on worker threads so a new texture never stalls a frame:
   it draws at its original size until the upscaled copy is ready. */
#define UP_JOBS 96
#define UP_THREADS 3
typedef struct { uint64_t key, hash; int state, kind, w, h, f, keep, ow, oh, premul_ok; uint32_t *src, *out; } UpJob;   /* state: 0 free 1 queued 2 running 3 done; kind below */
enum { JOB_UPSCALE, JOB_HD_LOAD, JOB_DUMP };
static uint32_t *hd_load(uint64_t hash, int *w, int *h);
static void tex_dump_png(uint64_t hash, const uint32_t *rgba, int w, int h);
/* textures/ui.txt lists the content hashes of textures drawn as 2D UI, so the
   pack builder can treat interface art differently from world textures */
static void ui_mark(uint64_t hash) {
    static uint64_t seen[8192];
    uint32_t i = (uint32_t)(hash ^ (hash >> 29)) & 8191;
    for (int k = 0; k < 8192; k++, i = (i + 1) & 8191) {
        if (seen[i] == hash) return;
        if (!seen[i]) break;
    }
    seen[i] = hash;
    char p[600];
    snprintf(p, sizeof p, "%s/ui.txt", g_gpu_tex_dir);
    FILE *f = fopen(p, "a");
    if (f) { fprintf(f, "%016llx\n", (unsigned long long)hash); fclose(f); chmod(p, 0664); }   /* readable over adb */
}
static UpJob g_up[UP_JOBS];
static pthread_mutex_t g_up_lock = PTHREAD_MUTEX_INITIALIZER;
static pthread_cond_t g_up_cv = PTHREAD_COND_INITIALIZER;
static int g_up_started;
static int hd_failed(uint64_t h, int add);

/* Textures whose contents keep changing (animated screens, scrolling effects,
   CPU-drawn images) get a new key every frame. Upscaling, dumping or looking
   those up in the HD pack would redo the work every frame, so they are drawn
   as they are. Tracked per texture address. */
#define VOL_N 1024
static struct { uint32_t addr; uint64_t key; uint64_t frame; int changes; } g_vol[VOL_N];
static int tex_volatile(uint32_t addr, uint64_t key, uint64_t frame) {
    if (!addr) return 0;
    uint32_t i = (addr >> 4) * 2654435761u % VOL_N;
    if (g_vol[i].addr != addr) { g_vol[i].addr = addr; g_vol[i].key = key; g_vol[i].frame = frame; g_vol[i].changes = 0; return 0; }
    if (g_vol[i].key != key) {
        /* a change counts if the last one was recent; long quiet spells reset it */
        g_vol[i].changes = frame - g_vol[i].frame < 120 ? g_vol[i].changes + 1 : 1;
        g_vol[i].key = key; g_vol[i].frame = frame;
    }
    return g_vol[i].changes >= 4;
}
static int64_t g_up_ram;                 /* bytes held by finished jobs (under g_up_lock) */
static int g_st_sub[3], g_st_done, g_st_evict, g_st_create;   /* debug counters */

static void *up_worker(void *arg) {
    (void)arg;
    pthread_mutex_lock(&g_up_lock);
    for (;;) {
        UpJob *j = 0;
        if (g_up_ram < UP_RAM_CAP)
            for (int i = 0; i < UP_JOBS && !j; i++) if (g_up[i].state == 1) j = &g_up[i];
        if (!j) { pthread_cond_wait(&g_up_cv, &g_up_lock); continue; }
        j->state = 2;
        pthread_mutex_unlock(&g_up_lock);
        int ow = 0, oh = 0;
        uint32_t *out = 0;
        if (j->kind == JOB_UPSCALE) out = upscale_rgba(j->src, j->w, j->h, j->f, j->keep, !j->premul_ok, &ow, &oh);
        else if (j->kind == JOB_HD_LOAD) out = hd_load(j->hash, &ow, &oh);
        else tex_dump_png(j->hash, j->src, j->w, j->h);
        pthread_mutex_lock(&g_up_lock);
        free(j->src); j->src = 0;
        j->out = out; j->ow = ow; j->oh = oh; j->state = 3;
        if (out) g_up_ram += (int64_t)ow * oh * 4;
    }
    return 0;
}

static int up_pending(uint64_t key) {
    int r = 0;
    pthread_mutex_lock(&g_up_lock);
    for (int i = 0; i < UP_JOBS && !r; i++) if (g_up[i].state && g_up[i].key == key) r = 1;
    pthread_mutex_unlock(&g_up_lock);
    return r;
}

/* Some textures keep other data in alpha (many character skins: a glow mask,
   near zero almost everywhere) and are drawn with alpha ignored, so the colour of
   their "transparent" texels is the real art. Those are upscaled as they are and
   drawn without rgb *= a; real cutouts (mostly opaque, or transparent areas of
   one flat colour) keep the hole filling. Matches alpha_is_data() in hd_pack.py. */
static int premul_ok(const uint32_t *rgba, int w, int h) {
    if (!rgba) return 1;
    int n = w * h, m = 0;
    double s[3] = {0}, q[3] = {0};
    for (int i = 0; i < n; i++) {
        uint32_t c = rgba[i];
        if ((c >> 24) >= 128) continue;
        m++;
        for (int k = 0; k < 3; k++) { double v = (double)((c >> (8 * k)) & 0xFF); s[k] += v; q[k] += v * v; }
    }
    if (m * 2 < n) return 1;                     /* mostly opaque: a cutout */
    double sd = 0;
    for (int k = 0; k < 3; k++) { double mu = s[k] / m, var = q[k] / m - mu * mu; sd += sqrt(var > 0 ? var : 0); }
    return sd / 3 <= 12.0;                       /* flat filler colour: a cutout */
}
static void up_submit_kind(int kind, uint64_t key, uint64_t hash, const uint32_t *rgba, int w, int h, int f, int keep, int pm) {
    if (!g_up_started) {
        g_up_started = 1;
        for (int i = 0; i < UP_THREADS; i++) { pthread_t th; pthread_create(&th, 0, up_worker, 0); pthread_detach(th); }
    }
    uint32_t *copy = 0;
    if (rgba) {
        copy = malloc((size_t)w * h * 4);
        if (!copy) return;
        memcpy(copy, rgba, (size_t)w * h * 4);
    }
    pthread_mutex_lock(&g_up_lock);
    UpJob *j = 0;
    for (int i = 0; i < UP_JOBS && !j; i++) if (!g_up[i].state) j = &g_up[i];
    if (j) { *j = (UpJob){key, hash, 1, kind, w, h, f, keep, 0, 0, pm, copy, 0}; g_st_sub[kind]++; pthread_cond_signal(&g_up_cv); }
    pthread_mutex_unlock(&g_up_lock);
    if (!j) free(copy);                   /* queue full: try again on a later draw */
}

/* upload finished jobs (once a frame, within the staging budget) */
static void up_collect(void) {
    static uint64_t seen = ~0ull;
    if (seen == V.frame_no) return;
    seen = V.frame_no;
    if (V.frame_no % 300 == 0) {
        int n = 0;
        for (int i = 0; i < MAX_TEX; i++) n += V.tex[i].used;
        LOG("tex: scale %d hd %d | %d cached, %lld MB | jobs up %d hd %d dump %d, done %d | created %d evicted %d | ram %lld MB",
            g_gpu_settings.tex_scale, g_gpu_settings.tex_hd, n, (long long)(V.tex_bytes >> 20), g_st_sub[0], g_st_sub[1], g_st_sub[2], g_st_done, g_st_create, g_st_evict, (long long)(g_up_ram >> 20));
        g_st_sub[0] = g_st_sub[1] = g_st_sub[2] = g_st_done = g_st_create = g_st_evict = 0;
    }
    pthread_mutex_lock(&g_up_lock);
    for (int i = 0; i < UP_JOBS; i++) {
        UpJob *j = &g_up[i];
        if (j->state != 3) continue;
        Tex *t = 0;
        if (j->kind == JOB_DUMP) { j->state = 0; continue; }
        if (j->kind == JOB_HD_LOAD && !j->out) hd_failed(j->hash, 1);   /* fall back to the original for good */
        if (j->out && !find_tex(j->key)) {
            t = create_tex(j->key, j->ow, j->oh, j->out);
            if (!t) continue;              /* staging full: next frame */
            t->scaled = 1;
            t->premul_ok = j->premul_ok;
        }
        if (j->out) g_up_ram -= (int64_t)j->ow * j->oh * 4;
        g_st_done++;
        free(j->out); j->out = 0; j->state = 0;
    }
    pthread_cond_broadcast(&g_up_cv);      /* room again for workers held by the RAM cap */
    pthread_mutex_unlock(&g_up_lock);
}

/* ------------------------------------------------------- HD texture packs
   Textures are named by a hash of their decoded pixels (stable across runs):
   dump/<hash>.png is written for packing, replace/<hash>.bht is loaded.
   .bht: "BHT1", u32 width, u32 height, then zlib-compressed RGBA8. */
char g_gpu_tex_dir[512];
volatile uint64_t g_gpu_video_frame;
static uint64_t hd_key(uint64_t key) { return key ^ 0xD6E8FEB86659FD93ull; }

static uint64_t content_hash(const uint32_t *p, int w, int h) {
    uint64_t x = 0xCBF29CE484222325ull ^ ((uint64_t)w << 32 | (uint32_t)h);
    const uint8_t *b = (const uint8_t *)p;
    for (size_t i = 0, n = (size_t)w * h * 4; i < n; i++) x = (x ^ b[i]) * 0x100000001B3ull;
    return x;
}

/* sorted list of available replacements, rescanned when the pack is switched on */
static uint64_t *g_hd_list;
static int g_hd_count, g_hd_scanned;
/* replacements that failed to load: never retried until the pack is rescanned */
#define HD_FAILED_N 4096
static uint64_t g_hd_failed[HD_FAILED_N];
static int hd_failed(uint64_t h, int add) {
    if (!h) h = 1;
    for (uint32_t i = (uint32_t)h % HD_FAILED_N, n = 0; n < HD_FAILED_N; i = (i + 1) % HD_FAILED_N, n++) {
        if (g_hd_failed[i] == h) return 1;
        if (!g_hd_failed[i]) { if (add) g_hd_failed[i] = h; return add; }
    }
    return 1;
}
static int cmp_u64(const void *a, const void *b) { uint64_t x = *(const uint64_t *)a, y = *(const uint64_t *)b; return x < y ? -1 : x > y; }
static void hd_scan(void) {
    g_hd_scanned = 1;
    free(g_hd_list); g_hd_list = 0; g_hd_count = 0;
    memset(g_hd_failed, 0, sizeof g_hd_failed);
    char d[600];
    snprintf(d, sizeof d, "%s/replace", g_gpu_tex_dir);
    DIR *dir = opendir(d);
    if (!dir) return;
    int cap = 0;
    struct dirent *e;
    while ((e = readdir(dir))) {
        unsigned long long h;
        char ext[8];
        if (sscanf(e->d_name, "%16llx.%4s", &h, ext) != 2 || strcmp(ext, "bht")) continue;
        if (g_hd_count == cap) { cap = cap ? cap * 2 : 256; g_hd_list = realloc(g_hd_list, cap * sizeof *g_hd_list); }
        g_hd_list[g_hd_count++] = h;
    }
    closedir(dir);
    qsort(g_hd_list, g_hd_count, sizeof *g_hd_list, cmp_u64);
    fprintf(stderr, "[tex] %d HD replacements in %s\n", g_hd_count, d);
}
static int hd_has(uint64_t hash) {
    return g_hd_count && bsearch(&hash, g_hd_list, g_hd_count, sizeof *g_hd_list, cmp_u64) != 0 && !hd_failed(hash, 0);
}

static uint32_t *hd_load(uint64_t hash, int *w, int *h) {
    char path[640];
    snprintf(path, sizeof path, "%s/replace/%016llx.bht", g_gpu_tex_dir, (unsigned long long)hash);
    FILE *f = fopen(path, "rb");
    static int logged;
    if (!f) { if (logged++ < 10) LOG("hd: cannot open %s (errno %d)", path, errno); return 0; }
    uint32_t hd[3];
    uint32_t *out = 0;
    if (fread(hd, 4, 3, f) == 3 && hd[0] == 0x31544842u && hd[1] && hd[2] && hd[1] <= 4096 && hd[2] <= 4096) {
        fseek(f, 0, SEEK_END);
        long n = ftell(f) - 12;
        fseek(f, 12, SEEK_SET);
        uint8_t *z = n > 0 ? malloc((size_t)n) : 0;
        uLongf sz = (uLongf)hd[1] * hd[2] * 4;
        out = malloc(sz);
        if (!z || !out || fread(z, 1, (size_t)n, f) != (size_t)n || uncompress((Bytef *)out, &sz, z, (uLong)n) != Z_OK ||
            sz != (uLongf)hd[1] * hd[2] * 4) { if (logged++ < 10) LOG("hd: bad data in %s", path); free(out); out = 0; }
        else { *w = (int)hd[1]; *h = (int)hd[2]; }
        free(z);
    }
    fclose(f);
    return out;
}

static void png_chunk(FILE *f, const char *type, const uint8_t *d, uint32_t n) {
    uint8_t b[4] = {(uint8_t)(n >> 24), (uint8_t)(n >> 16), (uint8_t)(n >> 8), (uint8_t)n};
    fwrite(b, 1, 4, f);
    fwrite(type, 1, 4, f);
    if (n) fwrite(d, 1, n, f);
    uLong c = crc32(crc32(0, (const Bytef *)type, 4), d, n);
    uint8_t cb[4] = {(uint8_t)(c >> 24), (uint8_t)(c >> 16), (uint8_t)(c >> 8), (uint8_t)c};
    fwrite(cb, 1, 4, f);
}
static void tex_dump_png(uint64_t hash, const uint32_t *rgba, int w, int h) {
    char path[640];
    snprintf(path, sizeof path, "%s/dump/%016llx.png", g_gpu_tex_dir, (unsigned long long)hash);
    if (access(path, 0) == 0) return;
    size_t raw_n = (size_t)(w * 4 + 1) * h;
    uint8_t *raw = malloc(raw_n);
    uLongf zn = compressBound((uLong)raw_n);
    uint8_t *z = malloc(zn);
    if (raw && z) {
        for (int y = 0; y < h; y++) { raw[(size_t)y * (w * 4 + 1)] = 0; memcpy(raw + (size_t)y * (w * 4 + 1) + 1, rgba + (size_t)y * w, (size_t)w * 4); }
        if (compress2(z, &zn, raw, (uLong)raw_n, 6) == Z_OK) {
            char tmp[660];
            snprintf(tmp, sizeof tmp, "%s.tmp", path);
            FILE *f = fopen(tmp, "wb");
            if (f) {
                static const uint8_t sig[8] = {0x89, 'P', 'N', 'G', '\r', '\n', 0x1A, '\n'};
                uint8_t ih[13] = {(uint8_t)(w >> 24), (uint8_t)(w >> 16), (uint8_t)(w >> 8), (uint8_t)w,
                                  (uint8_t)(h >> 24), (uint8_t)(h >> 16), (uint8_t)(h >> 8), (uint8_t)h, 8, 6, 0, 0, 0};
                fwrite(sig, 1, 8, f);
                png_chunk(f, "IHDR", ih, 13);
                png_chunk(f, "IDAT", z, (uint32_t)zn);
                png_chunk(f, "IEND", 0, 0);
                fclose(f);
                rename(tmp, path);
                chmod(path, 0664);             /* readable over adb for the pack builder */
            }
        }
    }
    free(raw); free(z);
}

/* remember dumped hashes so each texture is written once a session */
#define DUMPED_N 16384
static uint64_t g_dumped[DUMPED_N];
static int dumped_mark(uint64_t h) {           /* returns 1 if it was already marked */
    if (!h) h = 1;
    for (uint32_t i = (uint32_t)h % DUMPED_N, n = 0; n < DUMPED_N; i = (i + 1) % DUMPED_N, n++) {
        if (g_dumped[i] == h) return 1;
        if (!g_dumped[i]) { g_dumped[i] = h; return 0; }
    }
    return 1;
}

int gpu_tex_has(uint64_t key) {
    if (!V.ready) return 0;
    if (g_gpu_settings.tex_hd && find_tex(hd_key(key))) return 1;
    if (g_gpu_settings.tex_hd && up_pending(hd_key(key)) && find_tex(raw_key(key))) return 1;
    uint64_t sk = scaled_key(key);
    if (find_tex(sk)) return 1;
    return sk != raw_key(key) && find_tex(raw_key(key)) && up_pending(sk);   /* drawing the original meanwhile */
}

int gpu_zb_live(uint32_t addr) {
    if (!V.ready) return 0;
    for (int i = 0; i < MAX_RT; i++)
        if (V.rt[i].used && V.rt[i].zaddr == addr && V.rt[i].drawn_frame + 2 >= V.frame_no) return 1;
    return 0;
}

int gpu_rt_live(uint32_t addr) {
    RT *r = V.ready ? find_rt((addr & 0x001FFFFFu) | 0x04000000u) : 0;
    return r && r->drawn_frame + 2 >= V.frame_no;
}

static void free_tex(Tex *t) {
    V.tex_bytes -= (int64_t)t->w * t->h * 4 * (t->levels > 1 ? 4 : 3) / 3;
    vkDestroyImageView(V.dev, t->view, 0);
    vkDestroyImage(V.dev, t->img, 0);
    vkFreeMemory(V.dev, t->mem, 0);
    t->used = 0;
}

static void tex_barrier(VkCommandBuffer cb, VkImage img, uint32_t lvl, uint32_t n, VkImageLayout from, VkImageLayout to,
                        VkAccessFlags sa, VkAccessFlags da, VkPipelineStageFlags ss, VkPipelineStageFlags ds) {
    VkImageMemoryBarrier b = {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, 0, sa, da, from, to,
                              VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, {VK_IMAGE_ASPECT_COLOR_BIT, lvl, n, 0, 1}};
    vkCmdPipelineBarrier(cb, ss, ds, 0, 0, 0, 0, 0, 1, &b);
}

/* level 0 from the CPU; smaller levels blitted down on the GPU (box filter) */
static void upload_rgba(Tex *t, int w, int h, const uint32_t *rgba, int fresh) {
    Frame *f = frame();
    uint32_t bytes = (uint32_t)(w * h * 4), L = t->levels > 1 ? (uint32_t)t->levels : 1;
    if (f->stageoff + bytes > STAGE_SIZE) { LOG("staging full"); return; }
    memcpy(f->stagemap + f->stageoff, rgba, bytes);
    VkCommandBuffer cb = f->upload;
    tex_barrier(cb, t->img, 0, L, fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                fresh ? 0 : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                fresh ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy c = {f->stageoff, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {(uint32_t)w, (uint32_t)h, 1}};
    vkCmdCopyBufferToImage(cb, f->stage, t->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    int mw = w, mh = h;
    for (uint32_t l = 1; l < L; l++) {
        tex_barrier(cb, t->img, l - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                    VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        int nw = mw > 1 ? mw / 2 : 1, nh = mh > 1 ? mh / 2 : 1;
        VkImageBlit bl = {{VK_IMAGE_ASPECT_COLOR_BIT, l - 1, 0, 1}, {{0, 0, 0}, {mw, mh, 1}},
                          {VK_IMAGE_ASPECT_COLOR_BIT, l, 0, 1}, {{0, 0, 0}, {nw, nh, 1}}};
        vkCmdBlitImage(cb, t->img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, t->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &bl, VK_FILTER_LINEAR);
        mw = nw; mh = nh;
    }
    if (L > 1)
        tex_barrier(cb, t->img, 0, L - 1, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                    VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    tex_barrier(cb, t->img, L - 1, 1, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    f->stageoff = (f->stageoff + bytes + 255) & ~255u;
    f->upload_used = 1;
}

static Tex *create_tex(uint64_t key, int w, int h, const uint32_t *rgba) {
    if (frame()->stageoff + (uint32_t)(w * h * 4) > STAGE_SIZE) return 0;      /* upload next frame instead */
    uint32_t hsh = (uint32_t)(key ^ (key >> 32)) % MAX_TEX;
    Tex *t = 0, *oldest = 0;
    for (int i = 0; i < 64; i++) {
        Tex *c = &V.tex[(hsh + (uint32_t)i) % MAX_TEX];
        if (!c->used) { t = c; break; }
        if (!oldest || c->last < oldest->last) oldest = c;
    }
    if (!t) {
        if (V.frame_no - oldest->last < FRAMES + 1) return 0;     /* still in flight */
        free_tex(oldest);
        t = oldest;
    }
    /* GPU budget: drop least recently used textures not needed by frames in flight */
    while (V.tex_bytes + (int64_t)w * h * 4 > TEX_BUDGET) {
        Tex *lru = 0;
        for (int i = 0; i < MAX_TEX; i++) {
            Tex *c = &V.tex[i];
            if (c->used && c != t && V.frame_no - c->last >= 60 && (!lru || c->last < lru->last)) lru = c;
        }
        if (!lru) break;                   /* everything in use: go over budget rather than thrash */
        free_tex(lru);
        g_st_evict++;
    }
    /* full mip chain, except for palettes and strips (1-texel-high CLUTs are
       looked up by coordinate and must never blend levels) */
    int levels = 1;
    if (w >= 8 && h >= 8) for (int m = w > h ? w : h; m > 1; m >>= 1) levels++;
    make_image_mips(w, h, levels, VK_FORMAT_R8G8B8A8_UNORM,
                    VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | (levels > 1 ? VK_IMAGE_USAGE_TRANSFER_SRC_BIT : 0),
                    VK_IMAGE_ASPECT_COLOR_BIT, &t->img, &t->mem, &t->view);
    t->levels = levels;
    V.tex_bytes += (int64_t)w * h * 4 * (levels > 1 ? 4 : 3) / 3;
    g_st_create++;
    t->used = 1; t->scaled = 0; t->premul_ok = 1; t->key = key; t->w = w; t->h = h; t->last = V.frame_no;
    upload_rgba(t, w, h, rgba, 1);
    return t;
}

/* drop textures nobody used for a while */
static void evict(void) {
    static int cursor;
    for (int n = 0; n < 64; n++) {
        Tex *t = &V.tex[cursor];
        cursor = (cursor + 1) % MAX_TEX;
        if (t->used && V.frame_no - t->last > 600) free_tex(t);
    }
}

/* -------------------------------------------------------------- pipelines */

static const VkBlendFactor k_src_factor[11] = {
    VK_BLEND_FACTOR_DST_COLOR, VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_CONSTANT_COLOR};
static const VkBlendFactor k_dst_factor[11] = {
    VK_BLEND_FACTOR_SRC_COLOR, VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_SRC_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA,
    VK_BLEND_FACTOR_DST_ALPHA, VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA, VK_BLEND_FACTOR_CONSTANT_COLOR};
static const VkBlendOp k_blend_op[8] = {VK_BLEND_OP_ADD, VK_BLEND_OP_SUBTRACT, VK_BLEND_OP_REVERSE_SUBTRACT, VK_BLEND_OP_MIN,
                                        VK_BLEND_OP_MAX, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD, VK_BLEND_OP_ADD};

/* fixed colors: 0 and white become ZERO / ONE, so both factors can be fixed */
static VkBlendFactor fix_factor(uint32_t fix, VkBlendFactor dflt, int *uses_const) {
    if (fix == 0) return VK_BLEND_FACTOR_ZERO;
    if (fix == 0xFFFFFF) return VK_BLEND_FACTOR_ONE;
    *uses_const = 1;
    return dflt;
}

static VkPipeline get_pipeline(const GpuDraw *d, float *blend_const) {
    VkBlendFactor sf = VK_BLEND_FACTOR_ONE, df = VK_BLEND_FACTOR_ZERO;
    VkBlendOp op = VK_BLEND_OP_ADD;
    int blend = d->blend && !(d->flags & GF_CLEAR);
    blend_const[0] = blend_const[1] = blend_const[2] = blend_const[3] = 0;
    if (blend) {
        int uc = 0;
        sf = d->blend_src < 11 ? k_src_factor[d->blend_src] : VK_BLEND_FACTOR_ONE;
        df = d->blend_dst < 11 ? k_dst_factor[d->blend_dst] : VK_BLEND_FACTOR_ZERO;
        if (d->blend_src == 10) sf = fix_factor(d->blend_fixa, VK_BLEND_FACTOR_CONSTANT_COLOR, &uc);
        if (d->blend_dst == 10) {
            int uc2 = 0;
            df = fix_factor(d->blend_fixb, VK_BLEND_FACTOR_CONSTANT_COLOR, &uc2);
            if (uc2 && uc && d->blend_fixb != d->blend_fixa) df = VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;  /* best effort */
            if (uc2 && !uc) {
                uint32_t c = d->blend_fixb;
                blend_const[0] = (c & 255) / 255.0f; blend_const[1] = ((c >> 8) & 255) / 255.0f; blend_const[2] = ((c >> 16) & 255) / 255.0f;
            }
        }
        if (uc) {
            uint32_t c = d->blend_fixa;
            blend_const[0] = (c & 255) / 255.0f; blend_const[1] = ((c >> 8) & 255) / 255.0f; blend_const[2] = ((c >> 16) & 255) / 255.0f;
        }
        op = k_blend_op[d->blend_op & 7];
    }
    uint64_t key = (uint64_t)blend | (uint64_t)sf << 1 | (uint64_t)df << 6 | (uint64_t)op << 11 |
                   (uint64_t)d->depth_test << 14 | (uint64_t)d->depth_func << 15 | (uint64_t)d->depth_write << 18 |
                   (uint64_t)d->color_mask << 19 | (uint64_t)d->topology << 23;
    uint32_t h = (uint32_t)((key * 0x9E3779B97F4A7C15ull) >> 40) % MAX_PIPE;
    for (int i = 0; i < MAX_PIPE; i++) {
        Pipe *p = &V.pipes[(h + (uint32_t)i) % MAX_PIPE];
        if (p->pipe && p->key == key) return p->pipe;
        if (!p->pipe) {
            VkPipelineShaderStageCreateInfo st[2] = {
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_VERTEX_BIT, V.ge_vs, "main"},
                {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_FRAGMENT_BIT, V.ge_fs, "main"}};
            VkVertexInputBindingDescription bd = {0, sizeof(GpuVertex), VK_VERTEX_INPUT_RATE_VERTEX};
            VkVertexInputAttributeDescription ad[6] = {
                {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32G32_SFLOAT, 16},
                {2, 0, VK_FORMAT_R8G8B8A8_UNORM, 24}, {3, 0, VK_FORMAT_R8G8B8A8_UNORM, 28}, {4, 0, VK_FORMAT_R32_SFLOAT, 32},
                {5, 0, VK_FORMAT_R32G32B32_SFLOAT, 36}};
            VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, 0, 0, 1, &bd, 6, ad};
            VkPrimitiveTopology topo = d->topology == GPU_POINTS ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST :
                                       d->topology == GPU_LINES ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
            VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, 0, 0, topo};
            VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, 0, 0, 1, 0, 1, 0};
            VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
            rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1;
            VkPhysicalDeviceFeatures have;
            vkGetPhysicalDeviceFeatures(V.phys, &have);
            rs.depthClampEnable = have.depthClamp;
            VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, 0, 0, VK_SAMPLE_COUNT_1_BIT};
            VkPipelineDepthStencilStateCreateInfo dss = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
            dss.depthTestEnable = d->depth_test;
            dss.depthWriteEnable = d->depth_write;
            dss.depthCompareOp = (VkCompareOp)d->depth_func;      /* PSP order matches Vulkan's */
            if (d->depth_func == 1) dss.depthCompareOp = VK_COMPARE_OP_ALWAYS;
            static const VkCompareOp psp2vk[8] = {VK_COMPARE_OP_NEVER, VK_COMPARE_OP_ALWAYS, VK_COMPARE_OP_EQUAL, VK_COMPARE_OP_NOT_EQUAL,
                                                  VK_COMPARE_OP_LESS, VK_COMPARE_OP_LESS_OR_EQUAL, VK_COMPARE_OP_GREATER, VK_COMPARE_OP_GREATER_OR_EQUAL};
            dss.depthCompareOp = psp2vk[d->depth_func & 7];
            VkPipelineColorBlendAttachmentState cba = {(VkBool32)blend, sf, df, op, VK_BLEND_FACTOR_ONE, VK_BLEND_FACTOR_ZERO, VK_BLEND_OP_ADD,
                                                       d->color_mask};
            VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, 0, 0, 0, 0, 1, &cba};
            VkDynamicState dyn[3] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR, VK_DYNAMIC_STATE_BLEND_CONSTANTS};
            VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, 0, 0, 3, dyn};
            VkGraphicsPipelineCreateInfo gp = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, 0, 0, 2, st, &vi, &ia, 0, &vp, &rs, &ms, &dss, &cb, &ds,
                                               V.ge_layout, V.rt_pass, 0};
            CK(vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &gp, 0, &p->pipe));
            p->key = key;
            return p->pipe;
        }
    }
    return V.pipes[h].pipe;
}

/* ------------------------------------------------------------------ draws */

/* binding 0: the texture; binding 1: the CLUT for GF_DEPAL draws (white otherwise) */
static VkDescriptorSet make_set(VkImageView view, VkImageLayout layout, VkSampler s, VkImageView clut) {
    Frame *f = frame();
    VkDescriptorSet set;
    VkDescriptorSetAllocateInfo ai = {VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, 0, f->dpool, 1, &V.dsl};
    if (vkAllocateDescriptorSets(V.dev, &ai, &set) != VK_SUCCESS) return VK_NULL_HANDLE;
    VkDescriptorImageInfo ii[2] = {{s, view, layout}, {V.samplers[4], clut ? clut : V.white.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL}};
    VkWriteDescriptorSet w[2] = {{VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, set, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii[0]},
                                 {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, 0, set, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &ii[1]}};
    vkUpdateDescriptorSets(V.dev, 2, w, 0, 0);
    return set;
}
static VkDescriptorSet tex_set(VkImageView view, VkSampler s) { return make_set(view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, s, 0); }
static VkDescriptorSet rt_set(RT *r, VkSampler s) { return make_set(r->cview, VK_IMAGE_LAYOUT_GENERAL, s, 0); }

/* A 32-bit target whose memory was last drawn as a 16-bit target (same
   bytes per row): rebuild its pixels from the 16-bit one first. */
static VkPipeline reint_pipeline(void) {
    if (V.reint_pipe) return V.reint_pipe;
    V.ri_vs = shader(k_reint_vert, sizeof k_reint_vert);
    V.ri_fs = shader(k_reint_frag, sizeof k_reint_frag);
    VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 8};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &V.dsl, 1, &pr};
    CK(vkCreatePipelineLayout(V.dev, &pli, 0, &V.reint_layout));
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_VERTEX_BIT, V.ri_vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_FRAGMENT_BIT, V.ri_fs, "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, 0, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, 0, 0, 1, 0, 1, 0};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, 0, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo dss = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba = {0};
    cba.colorWriteMask = 15;
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, 0, 0, 0, 0, 1, &cba};
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, 0, 0, 2, dyn};
    VkGraphicsPipelineCreateInfo gp = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, 0, 0, 2, st, &vi, &ia, 0, &vp, &rs, &ms, &dss, &cb, &ds,
                                       V.reint_layout, V.rt_pass, 0};
    CK(vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &gp, 0, &V.reint_pipe));
    return V.reint_pipe;
}

static VkDescriptorSet make_set(VkImageView view, VkImageLayout layout, VkSampler s, VkImageView clut);

static void reinterpret_into(RT *r) {
    if (r->format != 3) return;
    RT *src = 0;
    for (int i = 0; i < MAX_RT; i++) {
        RT *e = &V.rt[i];
        if (e != r && e->used && e->addr == r->addr && e->format != 3 && e->stride * 2 == r->stride * 4 &&
            e->seq > r->seq && e->scale == r->scale && (!src || e->seq > src->seq)) src = e;
    }
    if (!src) return;
    Frame *f = frame();
    end_pass();
    VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, 0, V.rt_pass, r->fb, {{0, 0}, {(uint32_t)r->pw, (uint32_t)r->ph}}};
    vkCmdBeginRenderPass(f->cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp = {0, 0, (float)r->pw, (float)r->ph, 0, 1};
    VkRect2D sc = {{0, 0}, {(uint32_t)r->pw, (uint32_t)r->ph}};
    vkCmdSetViewport(f->cmd, 0, 1, &vp);
    vkCmdSetScissor(f->cmd, 0, 1, &sc);
    vkCmdBindPipeline(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, reint_pipeline());
    VkDescriptorSet set = make_set(src->cview, VK_IMAGE_LAYOUT_GENERAL, V.samplers[4], 0);
    if (set) {
        vkCmdBindDescriptorSets(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, V.reint_layout, 0, 1, &set, 0, 0);
        struct { float scale; uint32_t fmt; } pc = {r->scale, src->format};
        vkCmdPushConstants(f->cmd, V.reint_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, &pc);
        vkCmdDraw(f->cmd, 3, 1, 0, 0);
    }
    V.in_pass = 1;
    V.cur_rt = r;
    end_pass();
    r->seq = ++V.seq;
}

/* ------------------------------------------------------ ambient occlusion
   Once a frame's 3D scene is in a full-screen target, and before its 2D
   overlay is drawn or anything reads it, darken creases and contact areas
   from the depth buffer. Pass 1 estimates occlusion at half resolution into
   V.ao_img; pass 2 averages it 4x4 and multiplies it into the colour. */
#define AO_MIN_DRAWS 20             /* a menu with one 3D model is not a scene */
float g_gpu_ao_dbg[3];

static VkRenderPass ao_make_pass(VkFormat fmt) {
    VkAttachmentDescription at = {0, fmt, VK_SAMPLE_COUNT_1_BIT, VK_ATTACHMENT_LOAD_OP_LOAD, VK_ATTACHMENT_STORE_OP_STORE,
                                  VK_ATTACHMENT_LOAD_OP_DONT_CARE, VK_ATTACHMENT_STORE_OP_DONT_CARE, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_GENERAL};
    VkAttachmentReference cref = {0, VK_IMAGE_LAYOUT_GENERAL};
    VkSubpassDescription sp = {0, VK_PIPELINE_BIND_POINT_GRAPHICS, 0, 0, 1, &cref, 0, 0};
    VkRenderPassCreateInfo rpi = {VK_STRUCTURE_TYPE_RENDER_PASS_CREATE_INFO, 0, 0, 1, &at, 1, &sp};
    VkRenderPass p;
    CK(vkCreateRenderPass(V.dev, &rpi, 0, &p));
    return p;
}

static VkPipeline ao_make_pipe(VkShaderModule fs, VkRenderPass pass, int multiply) {
    VkPipelineShaderStageCreateInfo st[2] = {
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_VERTEX_BIT, V.ao_vs, "main"},
        {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, 0, 0, VK_SHADER_STAGE_FRAGMENT_BIT, fs, "main"}};
    VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO};
    VkPipelineInputAssemblyStateCreateInfo ia = {VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO, 0, 0, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST};
    VkPipelineViewportStateCreateInfo vp = {VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO, 0, 0, 1, 0, 1, 0};
    VkPipelineRasterizationStateCreateInfo rs = {VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO};
    rs.cullMode = VK_CULL_MODE_NONE; rs.lineWidth = 1;
    VkPipelineMultisampleStateCreateInfo ms = {VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO, 0, 0, VK_SAMPLE_COUNT_1_BIT};
    VkPipelineDepthStencilStateCreateInfo dss = {VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO};
    VkPipelineColorBlendAttachmentState cba = {0};
    cba.colorWriteMask = 15;
    if (multiply) {                 /* colour * occlusion, alpha kept */
        cba.blendEnable = VK_TRUE;
        cba.srcColorBlendFactor = VK_BLEND_FACTOR_DST_COLOR; cba.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO; cba.colorBlendOp = VK_BLEND_OP_ADD;
        cba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ZERO; cba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE; cba.alphaBlendOp = VK_BLEND_OP_ADD;
    }
    VkPipelineColorBlendStateCreateInfo cb = {VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO, 0, 0, 0, 0, 1, &cba};
    VkDynamicState dyn[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo ds = {VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, 0, 0, 2, dyn};
    VkGraphicsPipelineCreateInfo gp = {VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO, 0, 0, 2, st, &vi, &ia, 0, &vp, &rs, &ms, &dss, &cb, &ds,
                                       V.ao_layout, pass, 0};
    VkPipeline p;
    CK(vkCreateGraphicsPipelines(V.dev, V.pcache, 1, &gp, 0, &p));
    return p;
}

static void ao_init(void) {
    if (V.ao_pipe1) return;
    V.ao_vs = shader(k_reint_vert, sizeof k_reint_vert);
    V.ao_fs1 = shader(k_ao_frag, sizeof k_ao_frag);
    V.ao_fs2 = shader(k_aoblur_frag, sizeof k_aoblur_frag);
    VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 48};
    VkPipelineLayoutCreateInfo pli = {VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, 0, 0, 1, &V.dsl, 1, &pr};
    CK(vkCreatePipelineLayout(V.dev, &pli, 0, &V.ao_layout));
    V.ao_pass1 = ao_make_pass(VK_FORMAT_R8_UNORM);
    V.ao_pass2 = ao_make_pass(VK_FORMAT_R8G8B8A8_UNORM);
    V.ao_pipe1 = ao_make_pipe(V.ao_fs1, V.ao_pass1, 0);
    V.ao_pipe2 = ao_make_pipe(V.ao_fs2, V.ao_pass2, 1);
}

/* the half-resolution occlusion image, at least w x h */
static void ao_image(int w, int h) {
    if (V.ao_img && V.ao_w >= w && V.ao_h >= h) return;
    if (V.ao_img) {
        vkDeviceWaitIdle(V.dev);
        vkDestroyFramebuffer(V.dev, V.ao_fb, 0); vkDestroyImageView(V.dev, V.ao_view, 0);
        vkDestroyImage(V.dev, V.ao_img, 0); vkFreeMemory(V.dev, V.ao_mem, 0);
    }
    make_image(w, h, VK_FORMAT_R8_UNORM, VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT,
               VK_IMAGE_ASPECT_COLOR_BIT, &V.ao_img, &V.ao_mem, &V.ao_view);
    Frame *f = frame();
    barrier_image(f->upload, V.ao_img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                  0, 0, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    f->upload_used = 1;
    VkFramebufferCreateInfo fi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, 0, 0, V.ao_pass1, 1, &V.ao_view, (uint32_t)w, (uint32_t)h, 1};
    CK(vkCreateFramebuffer(V.dev, &fi, 0, &V.ao_fb));
    V.ao_w = w; V.ao_h = h;
}

static void ao_quad(VkRenderPass pass, VkFramebuffer fb, int w, int h, VkPipeline pipe, VkDescriptorSet set, const void *pc) {
    Frame *f = frame();
    VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, 0, pass, fb, {{0, 0}, {(uint32_t)w, (uint32_t)h}}};
    vkCmdBeginRenderPass(f->cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
    VkViewport vp = {0, 0, (float)w, (float)h, 0, 1};
    VkRect2D sc = {{0, 0}, {(uint32_t)w, (uint32_t)h}};
    vkCmdSetViewport(f->cmd, 0, 1, &vp);
    vkCmdSetScissor(f->cmd, 0, 1, &sc);
    vkCmdBindPipeline(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, pipe);
    vkCmdBindDescriptorSets(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, V.ao_layout, 0, 1, &set, 0, 0);
    vkCmdPushConstants(f->cmd, V.ao_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, 48, pc);
    vkCmdDraw(f->cmd, 3, 1, 0, 0);
    V.in_pass = 1;                  /* end_pass closes it with its barrier */
    end_pass();
}

static void ao_apply(RT *r) {
    r->z3d = 0;
    r->ao_frame = V.frame_no;
    float R = 14.0f, S = 3.5f * g_gpu_settings.ao, fade = 800.0f;   /* view units: a character is ~25 tall */
    if (g_gpu_ao_dbg[0] > 0) { R = g_gpu_ao_dbg[0]; S = g_gpu_ao_dbg[1]; fade = g_gpu_ao_dbg[2]; }
    if (!(S > 0) || !(fade > 0)) return;
    end_pass();
    ao_init();
    int aw = (r->pw + 1) / 2, ah = (r->ph + 1) / 2;
    ao_image(aw, ah);
    if (!r->ao_fb) {
        VkFramebufferCreateInfo fi = {VK_STRUCTURE_TYPE_FRAMEBUFFER_CREATE_INFO, 0, 0, V.ao_pass2, 1, &r->cview, (uint32_t)r->pw, (uint32_t)r->ph, 1};
        CK(vkCreateFramebuffer(V.dev, &fi, 0, &r->ao_fb));
    }
    struct { float k[4], a[4], s[4]; } pc = {{r->zl[0], r->zl[1], r->zl[2], r->zl[3]}, {r->zl[4], r->zl[5], (float)aw, (float)ah}, {R, S, fade, 0}};
    VkDescriptorSet set = make_set(r->dsview, VK_IMAGE_LAYOUT_GENERAL, V.samplers[4], 0);
    if (!set) return;
    ao_quad(V.ao_pass1, V.ao_fb, aw, ah, V.ao_pipe1, set, &pc);
    float k2[4] = {(float)r->pw, (float)r->ph, (float)V.ao_w, (float)V.ao_h};
    memcpy(pc.k, k2, sizeof k2);
    set = make_set(V.ao_view, VK_IMAGE_LAYOUT_GENERAL, V.present_sampler, 0);
    if (!set) return;
    ao_quad(V.ao_pass2, r->ao_fb, r->pw, r->ph, V.ao_pipe2, set, &pc);
}

uint32_t g_gpu_debug_rt;
int g_gpu_no_mips;
float g_gpu_relief_dbg[2];
static VkImageView g_last_view;
static VkSampler g_last_sampler;
static VkDescriptorSet g_last_set;

/* HD pack switched or upscaling level changed: drop every cached texture so
   what is on screen reloads with the new setting (between frames, GPU idle) */
static void tex_flush_if_changed(void) {
    static int hd = -1, scale = -1;
    if (hd == g_gpu_settings.tex_hd && scale == g_gpu_settings.tex_scale) return;
    int first = hd < 0;
    hd = g_gpu_settings.tex_hd; scale = g_gpu_settings.tex_scale;
    if (first || !V.ready) return;
    vkDeviceWaitIdle(V.dev);
    int n = 0;
    for (int i = 0; i < MAX_TEX; i++) if (V.tex[i].used) { free_tex(&V.tex[i]); n++; }
    g_last_view = VK_NULL_HANDLE; g_last_set = VK_NULL_HANDLE;
    LOG("texture settings changed: %d cached textures dropped", n);
}

void gpu_draw(const GpuDraw *d, const GpuVertex *v, int count) {
    if (!g_win_current && !V.ready) return;
    begin_frame();
    Frame *f = frame();
    uint32_t bytes = (uint32_t)count * sizeof(GpuVertex);
    if (f->vboff + bytes > VB_SIZE) return;

    /* texture first: may need the upload buffer, never the pass */
    VkDescriptorSet set = VK_NULL_HANDLE;
    float uvscale[2] = {1, 1};
    int sidx = (d->tex_linear_min || g_gpu_settings.linear_filter ? 1 : 0) | (d->tex_linear_mag || g_gpu_settings.linear_filter ? 2 : 0) |
               (d->tex_clamp_u && d->tex_clamp_v ? 4 : 0);
    VkImageView view = V.white.view;
    RT *src_rt = 0;
    VkImageView clut_view = 0;
    int depal = (d->flags & GF_DEPAL) != 0, depth_src = (d->flags & GF_DEPTHSRC) != 0, scaled = 0, pm_ok = 1;
    /* post effects off: skip passes that read a render target back into the frame */
    if (!g_gpu_settings.post_fx && (d->flags & GF_TEX) && d->tex_mode == GPU_TEX_RT && (depal || find_rt(d->tex_rt_addr))) return;
    if (d->flags & GF_TEX) {
        if (d->tex_mode == GPU_TEX_RT) {
            if (depth_src) {
                for (int i = 0; i < MAX_RT; i++)
                    if (V.rt[i].used && V.rt[i].zaddr == d->tex_rt_addr && (!src_rt || V.rt[i].drawn_frame > src_rt->drawn_frame)) src_rt = &V.rt[i];
            } else src_rt = find_rt(d->tex_rt_addr);
            if (src_rt && src_rt->drawn_frame + 2 < V.frame_no) src_rt = 0;   /* stale: use memory */
        }
        if (depal) {
            if (!src_rt) return;                                               /* nothing sensible to read */
            uint64_t ck = d->clut_key ^ 0xC1C1C1C1C1C1C1C1ull;
            Tex *ct = find_tex(ck);
            if (!ct) ct = create_tex(ck, 512, 1, d->clut_rgba);
            if (!ct) return;
            ct->last = V.frame_no;
            clut_view = ct->view;
            sidx = 4;                                                          /* nearest: indices must not blend */
        }
        /* compare with this draw's target, not the previous draw's (V.cur_rt) */
        if (src_rt && (src_rt->addr != d->fb_addr || src_rt->stride != d->fb_stride || depal)) {
            uvscale[0] = (float)d->tex_w / (float)src_rt->stride;
            uvscale[1] = (float)d->tex_h / (float)GPU_RT_H;
        } else {
            src_rt = 0;
            up_collect();
            static int hd_was;
            if (g_gpu_settings.tex_hd != hd_was) { hd_was = g_gpu_settings.tex_hd; if (hd_was) hd_scan(); }
            if (hd_was && !g_hd_scanned) hd_scan();
            uint64_t key = scaled_key(d->tex_key), hk = hd_key(d->tex_key);
            Tex *t = hd_was ? find_tex(hk) : 0;
            if (!t) t = find_tex(key);
            int anim = !t && tex_volatile(d->tex_addr, d->tex_dkey, V.frame_no);   /* palette swaps don't count */
            if (anim) {
                uint64_t rk = raw_key(d->tex_key);
                t = find_tex(rk);
                if (!t && d->tex_rgba) t = create_tex(rk, d->tex_w, d->tex_h, d->tex_rgba);
            }
            int video = g_gpu_video_frame && V.frame_no - g_gpu_video_frame < 30;   /* movie playing: its frames are not pack material */
            if (!t && d->tex_rgba && g_gpu_tex_dir[0] && !video && (hd_was || g_gpu_settings.tex_dump)) {
                uint64_t ch = content_hash(d->tex_rgba, d->tex_w, d->tex_h);
                if (d->ui) ui_mark(ch);
                int have_hd = hd_was && hd_has(ch);
                if (g_gpu_settings.tex_dump && !have_hd && !dumped_mark(ch))
                    up_submit_kind(JOB_DUMP, 0, ch, d->tex_rgba, d->tex_w, d->tex_h, 1, 1, 1);
                if (have_hd) {
                    /* HD replacement: load in the background, draw the original meanwhile */
                    if (!up_pending(hk)) up_submit_kind(JOB_HD_LOAD, hk, ch, 0, 0, 0, 1, 1, premul_ok(d->tex_rgba, d->tex_w, d->tex_h));
                    uint64_t rk = raw_key(d->tex_key);
                    t = find_tex(rk);
                    if (!t) t = create_tex(rk, d->tex_w, d->tex_h, d->tex_rgba);
                }
            }
            if (!t) {
                int f = g_gpu_settings.tex_scale, keep = f < 8 ? f : 8;
                /* stored size: at most 4 MB and 2048 px a side (beyond screen resolution anyway) */
                while (keep > 2 && ((int64_t)d->tex_w * d->tex_h * keep * keep * 4 > (4 << 20) || d->tex_w * keep > 2048 || d->tex_h * keep > 2048)) keep >>= 1;
                if (f > 1 && keep == 2 && (int64_t)d->tex_w * d->tex_h * 16 > (4 << 20)) f = 2;   /* big textures: cheap 2x only */
                int upscale = f > 1 && d->tex_w * d->tex_h <= 512 * 512;
                if (upscale) {
                    /* upscale in the background; draw the original until it is ready */
                    if (d->tex_rgba && !up_pending(key)) up_submit_kind(JOB_UPSCALE, key, 0, d->tex_rgba, d->tex_w, d->tex_h, f, keep, premul_ok(d->tex_rgba, d->tex_w, d->tex_h));
                    uint64_t rk = raw_key(d->tex_key);
                    t = find_tex(rk);
                    if (!t && d->tex_rgba) t = create_tex(rk, d->tex_w, d->tex_h, d->tex_rgba);
                } else if (d->tex_rgba) t = create_tex(key, d->tex_w, d->tex_h, d->tex_rgba);
            }
            if (t) {
                t->last = V.frame_no; view = t->view;
                if (t->scaled) { sidx |= 3; scaled = 1; pm_ok = t->premul_ok; }                     /* smooth the upscaled art */
            }
        }
    }

    int xoff;
    RT *r = get_rt(d->fb_addr, d->fb_stride, d->fb_format, &xoff);
    reinterpret_into(r);
    /* ambient occlusion: when the 3D scene is complete (its 2D overlay starts,
       or another pass is about to read it) */
    if (src_rt && src_rt->z3d >= AO_MIN_DRAWS) ao_apply(src_rt);
    if (d->ui && r->z3d >= AO_MIN_DRAWS) ao_apply(r);
    if (!d->ui && d->depth_write && d->zl[6] != 0 && r->stride >= 480 && r->ao_frame != V.frame_no) {
        memcpy(r->zl, d->zl, sizeof r->zl);
        r->z3d++;
    }
    if (V.cur_rt != r || !V.in_pass) {
        end_pass();
        VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, 0, V.rt_pass, r->fb, {{0, 0}, {(uint32_t)r->pw, (uint32_t)r->ph}}};
        vkCmdBeginRenderPass(f->cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
        V.in_pass = 1;
        V.cur_rt = r;
        VkViewport vp = {0, 0, (float)r->pw, (float)r->ph, 0, 1};
        vkCmdSetViewport(f->cmd, 0, 1, &vp);
        VkDeviceSize off = 0;
        vkCmdBindVertexBuffers(f->cmd, 0, 1, &f->vb, &off);
        g_last_view = VK_NULL_HANDLE;
    }
    r->drawn_frame = V.frame_no;
    r->seq = ++V.seq;
    r->zaddr = d->zb_addr;
    if (depal && src_rt == r) { end_pass(); return; }       /* depth of the target being drawn: unsupported */

    float bc[4];
    VkPipeline p = get_pipeline(d, bc);
    if (p != V.cur_pipe) { vkCmdBindPipeline(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, p); V.cur_pipe = p; }
    vkCmdSetBlendConstants(f->cmd, bc);

    if (depal) set = make_set(depth_src ? src_rt->dsview : src_rt->cview, VK_IMAGE_LAYOUT_GENERAL, V.samplers[sidx], clut_view);
    else if (src_rt) set = rt_set(src_rt, V.samplers[sidx]);
    else if (view == g_last_view && (g_gpu_no_mips ? V.flat_samplers : V.samplers)[sidx] == g_last_sampler) set = g_last_set;
    else set = tex_set(view, (g_gpu_no_mips ? V.flat_samplers : V.samplers)[sidx]);
    if (!set) return;
    g_last_view = src_rt ? VK_NULL_HANDLE : view; g_last_sampler = (g_gpu_no_mips ? V.flat_samplers : V.samplers)[sidx]; g_last_set = set;
    vkCmdBindDescriptorSets(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, V.ge_layout, 0, 1, &set, 0, 0);

    float s = r->scale;
    int x0 = (int)((d->scissor[0] + xoff) * s), y0 = (int)(d->scissor[1] * s);
    int x1 = (int)((d->scissor[2] + 1 + xoff) * s), y1 = (int)((d->scissor[3] + 1) * s);
    if (x1 > r->pw) x1 = r->pw;
    if (y1 > r->ph) y1 = r->ph;
    if (x1 <= x0 || y1 <= y0) return;
    VkRect2D sc = {{x0, y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
    vkCmdSetScissor(f->cmd, 0, 1, &sc);

    struct { uint32_t flags; float aref, amask; uint32_t depal; float texenv[4], fog[4]; float uvs[2], pad2[2]; float light[4], relief[4]; } pc;
    pc.flags = d->flags; pc.aref = d->aref; pc.amask = d->amask;
    if (scaled) {
        /* upscaled art has soft alpha edges and coloured transparent texels;
           keep fonts and icons from growing or glowing under other blend setups */
        int atest = (d->flags & GF_ATEST) != 0, afn = (d->flags >> 8) & 7;
        int s = d->blend_src, alpha_blend = d->blend && (d->flags & GF_TEXALPHA) && (s == 2 || s == 3 || s == 6 || s == 7);
        if (atest && (afn == 6 || afn == 7)) pc.flags |= GF_AMID;
        if (pm_ok && (d->flags & GF_TEXALPHA) && !alpha_blend && !(atest && !d->blend)) pc.flags |= GF_PREMUL;   /* alpha ignored: keep colours as drawn */
    }
    pc.depal = d->depal | (src_rt ? (src_rt->format & 3) << 24 : 0);
    memcpy(pc.texenv, d->texenv, 16); memcpy(pc.fog, d->fogcolor, 16);
    pc.uvs[0] = uvscale[0]; pc.uvs[1] = uvscale[1]; pc.pad2[0] = pc.pad2[1] = 0;
    /* relief: opaque textured 3D surfaces only (not UI, effects or render targets) */
    float rh = g_gpu_relief_dbg[0] > 0 ? g_gpu_relief_dbg[0] : 0.6f, rk = g_gpu_relief_dbg[0] > 0 ? g_gpu_relief_dbg[1] : g_gpu_settings.relief;
    if (rk > 0 && (d->flags & GF_TEX) && !d->ui && !src_rt && !depal && !d->blend && d->topology == GPU_TRIANGLES && !(d->flags & GF_CLEAR))
        pc.flags |= GF_RELIEF;
    memcpy(pc.light, d->light, 16);
    pc.relief[0] = rh; pc.relief[1] = rk; pc.relief[2] = pc.relief[3] = 0;
    vkCmdPushConstants(f->cmd, V.ge_layout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof pc, &pc);

    memcpy(f->vbmap + f->vboff, v, bytes);
    if (xoff) {                                   /* shift clip-space x by xoff target pixels */
        GpuVertex *o = (GpuVertex *)(f->vbmap + f->vboff);
        float dx = 2.0f * (float)xoff / (float)r->stride;
        for (int i = 0; i < count; i++) o[i].x += dx * o[i].w;
    }
    vkCmdDraw(f->cmd, (uint32_t)count, 1, f->vboff / sizeof(GpuVertex), 0);
    f->vboff += bytes;
}

/* --------------------------------------------------------------- display */

static uint32_t g_disp_rgba[512 * 272];
static int g_mem_dirty;

void gpu_memory_written(uint32_t addr, uint32_t size) { (void)addr; (void)size; g_mem_dirty = 1; }

uint64_t gpu_frame(void) { return V.frame_no; }

static void upload_display(uint32_t addr, uint32_t stride, uint32_t fmt) {
    if (!V.display.img) {
        make_image(512, 272, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
                   VK_IMAGE_ASPECT_COLOR_BIT, &V.display.img, &V.display.mem, &V.display.view);
        V.display.used = 2;          /* first upload uses UNDEFINED */
    }
    if (stride > 512) stride = 512;
    for (int y = 0; y < 272; y++)
        for (int x = 0; x < 512; x++) {
            uint32_t c;
            if (fmt == 3) c = MEM_R32(addr + (uint32_t)((y * (int)stride + x) * 4)) | 0xFF000000u;
            else {
                uint32_t v = MEM_R16(addr + (uint32_t)((y * (int)stride + x) * 2));
                uint32_t r, g, b;
                if (fmt == 0) { r = (v & 31) * 255 / 31; g = ((v >> 5) & 63) * 255 / 63; b = ((v >> 11) & 31) * 255 / 31; }
                else if (fmt == 1) { r = (v & 31) * 255 / 31; g = ((v >> 5) & 31) * 255 / 31; b = ((v >> 10) & 31) * 255 / 31; }
                else { r = (v & 15) * 17; g = ((v >> 4) & 15) * 17; b = ((v >> 8) & 15) * 17; }
                c = r | g << 8 | b << 16 | 0xFF000000u;
            }
            g_disp_rgba[y * 512 + x] = c;
        }
    upload_rgba(&V.display, 512, 272, g_disp_rgba, V.display.used == 2);
    V.display.used = 1;
}

/* map a logical (landscape, y down) point in [0,1]^2 to NDC of the
   pre-rotated swapchain image */
static void to_ndc(float lx, float ly, float *x, float *y) {
    float nx = lx * 2 - 1, ny = ly * 2 - 1;
    switch (V.transform) {
    case VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR: *x = -ny; *y = nx; break;
    case VK_SURFACE_TRANSFORM_ROTATE_180_BIT_KHR: *x = -nx; *y = -ny; break;
    case VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR: *x = ny; *y = -nx; break;
    default: *x = nx; *y = ny; break;
    }
}

void gpu_display(uint32_t addr, uint32_t stride, uint32_t format) {
    poll_window();
    if (!V.ready) return;
    begin_frame();
    end_pass();
    Frame *f = frame();
    addr = (addr & 0x001FFFFFu) | 0x04000000u;
    RT *r = find_rt(addr);
    int use_rt = r && r->drawn_frame == V.frame_no;
    if (use_rt && r->z3d >= AO_MIN_DRAWS) ao_apply(r);     /* a frame with no 2D overlay */
    for (int i = 0; i < MAX_RT; i++) V.rt[i].z3d = 0;
    if (g_gpu_debug_rt) { RT *d = find_rt(g_gpu_debug_rt); if (d) { r = d; use_rt = 1; } }
    if (!use_rt) upload_display(addr, stride ? stride : 512, format);

    uint32_t img = 0;
    VkResult ar = vkAcquireNextImageKHR(V.dev, V.swapchain, UINT64_MAX, f->acquired, VK_NULL_HANDLE, &img);
    if (ar == VK_ERROR_OUT_OF_DATE_KHR) {
        destroy_swapchain(); create_swapchain();
        ar = vkAcquireNextImageKHR(V.dev, V.swapchain, UINT64_MAX, f->acquired, VK_NULL_HANDLE, &img);
    }
    int acquired = ar == VK_SUCCESS || ar == VK_SUBOPTIMAL_KHR;
    if (acquired) {
        VkClearValue clr = {{{0, 0, 0, 1}}};
        VkRenderPassBeginInfo rb = {VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO, 0, V.present_pass, V.sc_fb[img], {{0, 0}, V.sc_ext}, 1, &clr};
        vkCmdBeginRenderPass(f->cmd, &rb, VK_SUBPASS_CONTENTS_INLINE);
        VkViewport vp = {0, 0, (float)V.sc_ext.width, (float)V.sc_ext.height, 0, 1};
        VkRect2D sc = {{0, 0}, V.sc_ext};
        vkCmdSetViewport(f->cmd, 0, 1, &vp);
        vkCmdSetScissor(f->cmd, 0, 1, &sc);
        vkCmdBindPipeline(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, V.present_pipe);
        VkDescriptorSet set = use_rt ? rt_set(r, V.present_sampler) : tex_set(V.display.view, V.present_sampler);
        vkCmdBindDescriptorSets(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, V.present_layout, 0, 1, &set, 0, 0);
        /* logical screen: landscape */
        int rot = V.transform & (VK_SURFACE_TRANSFORM_ROTATE_90_BIT_KHR | VK_SURFACE_TRANSFORM_ROTATE_270_BIT_KHR);
        float lw = rot ? (float)V.sc_ext.height : (float)V.sc_ext.width, lh = rot ? (float)V.sc_ext.width : (float)V.sc_ext.height;
        float sx = lw / 480.0f, sy = lh / 272.0f, s = sx < sy ? sx : sy;
        float w = 480.0f * s / lw, h = 272.0f * s / lh, x0 = (1 - w) / 2, y0 = (1 - h) / 2;
        float u1 = use_rt ? 480.0f / (float)r->stride : 480.0f / 512.0f, v1 = use_rt ? 272.0f / (float)GPU_RT_H : 1.0f;
        struct { float pos[8], uv[8]; } pc;
        float lc[4][2] = {{x0, y0}, {x0 + w, y0}, {x0, y0 + h}, {x0 + w, y0 + h}};
        float uc[4][2] = {{0, 0}, {u1, 0}, {0, v1}, {u1, v1}};
        for (int i = 0; i < 4; i++) {
            to_ndc(lc[i][0], lc[i][1], &pc.pos[2 * i], &pc.pos[2 * i + 1]);
            pc.uv[2 * i] = uc[i][0]; pc.uv[2 * i + 1] = uc[i][1];
        }
        vkCmdPushConstants(f->cmd, V.present_layout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof pc, &pc);
        vkCmdDraw(f->cmd, 4, 1, 0, 0);
        vkCmdEndRenderPass(f->cmd);
    }
    CK(vkEndCommandBuffer(f->upload));
    CK(vkEndCommandBuffer(f->cmd));
    VkCommandBuffer cbs[2] = {f->upload, f->cmd};
    VkPipelineStageFlags ws = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSubmitInfo si = {VK_STRUCTURE_TYPE_SUBMIT_INFO, 0, acquired ? 1u : 0u, &f->acquired, &ws, 2, cbs,
                       acquired ? 1u : 0u, acquired ? &V.sc_done[img] : 0};
    CK(vkResetFences(V.dev, 1, &f->fence));
    CK(vkQueueSubmit(V.queue, 1, &si, f->fence));
    if (acquired) {
        VkPresentInfoKHR pi = {VK_STRUCTURE_TYPE_PRESENT_INFO_KHR, 0, 1, &V.sc_done[img], 1, &V.swapchain, &img};
        VkResult pr = vkQueuePresentKHR(V.queue, &pi);
        if (pr == VK_ERROR_OUT_OF_DATE_KHR || pr == VK_SUBOPTIMAL_KHR) { destroy_swapchain(); create_swapchain(); }
    }
    V.frame_open = 0;
    V.frame_no++;
    V.fi = (V.fi + 1) % FRAMES;
    g_mem_dirty = 0;
    evict();
}
