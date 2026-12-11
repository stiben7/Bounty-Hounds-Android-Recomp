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
#define MAX_RT 32
#define MAX_PIPE 512

typedef struct { VkImage img; VkDeviceMemory mem; VkImageView view; int w, h; uint64_t key; uint64_t last; int used, scaled; } Tex;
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
    RT rt[MAX_RT];
    Pipe pipes[MAX_PIPE];
    Tex white, display;             /* 1x1 white; CPU framebuffer upload */
    int ready;
    uint64_t seq;
    VkPipelineLayout reint_layout;
    VkShaderModule ri_vs, ri_fs;
    VkPipeline reint_pipe;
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

static void make_image(int w, int h, VkFormat fmt, VkImageUsageFlags usage, VkImageAspectFlags aspect,
                       VkImage *img, VkDeviceMemory *mem, VkImageView *view) {
    VkImageCreateInfo ii = {VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO};
    ii.imageType = VK_IMAGE_TYPE_2D;
    ii.format = fmt;
    ii.extent = (VkExtent3D){(uint32_t)w, (uint32_t)h, 1};
    ii.mipLevels = 1;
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
    vi.subresourceRange = (VkImageSubresourceRange){aspect, 0, 1, 0, 1};
    CK(vkCreateImageView(V.dev, &vi, 0, view));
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
    VkPushConstantRange pr = {VK_SHADER_STAGE_FRAGMENT_BIT, 0, 64};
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
        si.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
        VkSamplerAddressMode am = (i & 4) ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE : VK_SAMPLER_ADDRESS_MODE_REPEAT;
        si.addressModeU = si.addressModeV = si.addressModeW = am;
        si.maxLod = 0;
        CK(vkCreateSampler(V.dev, &si, 0, &V.samplers[i]));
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

static void begin_frame(void) {
    if (V.frame_open) return;
    if (!V.ready) poll_window();
    Frame *f = frame();
    CK(vkWaitForFences(V.dev, 1, &f->fence, VK_TRUE, UINT64_MAX));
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

int gpu_tex_has(uint64_t key) { return V.ready && find_tex(scaled_key(key)) != 0; }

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
    vkDestroyImageView(V.dev, t->view, 0);
    vkDestroyImage(V.dev, t->img, 0);
    vkFreeMemory(V.dev, t->mem, 0);
    t->used = 0;
}

static void upload_rgba(Tex *t, int w, int h, const uint32_t *rgba, int fresh) {
    Frame *f = frame();
    uint32_t bytes = (uint32_t)(w * h * 4);
    if (f->stageoff + bytes > STAGE_SIZE) { LOG("staging full"); return; }
    memcpy(f->stagemap + f->stageoff, rgba, bytes);
    barrier_image(f->upload, t->img, VK_IMAGE_ASPECT_COLOR_BIT,
                  fresh ? VK_IMAGE_LAYOUT_UNDEFINED : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                  fresh ? 0 : VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                  fresh ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    VkBufferImageCopy c = {f->stageoff, 0, 0, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1}, {0, 0, 0}, {(uint32_t)w, (uint32_t)h, 1}};
    vkCmdCopyBufferToImage(f->upload, f->stage, t->img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &c);
    barrier_image(f->upload, t->img, VK_IMAGE_ASPECT_COLOR_BIT, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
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
    make_image(w, h, VK_FORMAT_R8G8B8A8_UNORM, VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
               VK_IMAGE_ASPECT_COLOR_BIT, &t->img, &t->mem, &t->view);
    t->used = 1; t->scaled = 0; t->key = key; t->w = w; t->h = h; t->last = V.frame_no;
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
            VkVertexInputAttributeDescription ad[5] = {
                {0, 0, VK_FORMAT_R32G32B32A32_SFLOAT, 0}, {1, 0, VK_FORMAT_R32G32_SFLOAT, 16},
                {2, 0, VK_FORMAT_R8G8B8A8_UNORM, 24}, {3, 0, VK_FORMAT_R8G8B8A8_UNORM, 28}, {4, 0, VK_FORMAT_R32_SFLOAT, 32}};
            VkPipelineVertexInputStateCreateInfo vi = {VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO, 0, 0, 1, &bd, 5, ad};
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

uint32_t g_gpu_debug_rt;
static VkImageView g_last_view;
static VkSampler g_last_sampler;
static VkDescriptorSet g_last_set;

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
    int depal = (d->flags & GF_DEPAL) != 0, depth_src = (d->flags & GF_DEPTHSRC) != 0;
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
            uint64_t key = scaled_key(d->tex_key);
            Tex *t = find_tex(key);
            if (!t && d->tex_rgba) {
                int f = g_gpu_settings.tex_scale, ow, oh;
                if (f > 1 && (int64_t)d->tex_w * d->tex_h * f * f * 4 > (8 << 20)) f = 2;   /* keep big textures cheap */
                uint32_t *up = f > 1 && d->tex_w * d->tex_h <= 512 * 512 ? upscale_rgba(d->tex_rgba, d->tex_w, d->tex_h, f, &ow, &oh) : 0;
                t = up ? create_tex(key, ow, oh, up) : create_tex(key, d->tex_w, d->tex_h, d->tex_rgba);
                if (t) t->scaled = up != 0;
                free(up);
            }
            if (t) {
                t->last = V.frame_no; view = t->view;
                if (t->scaled) sidx |= 3;                                     /* smooth the upscaled art */
            }
        }
    }

    int xoff;
    RT *r = get_rt(d->fb_addr, d->fb_stride, d->fb_format, &xoff);
    reinterpret_into(r);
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
    else if (view == g_last_view && V.samplers[sidx] == g_last_sampler) set = g_last_set;
    else set = tex_set(view, V.samplers[sidx]);
    if (!set) return;
    g_last_view = src_rt ? VK_NULL_HANDLE : view; g_last_sampler = V.samplers[sidx]; g_last_set = set;
    vkCmdBindDescriptorSets(f->cmd, VK_PIPELINE_BIND_POINT_GRAPHICS, V.ge_layout, 0, 1, &set, 0, 0);

    float s = r->scale;
    int x0 = (int)((d->scissor[0] + xoff) * s), y0 = (int)(d->scissor[1] * s);
    int x1 = (int)((d->scissor[2] + 1 + xoff) * s), y1 = (int)((d->scissor[3] + 1) * s);
    if (x1 > r->pw) x1 = r->pw;
    if (y1 > r->ph) y1 = r->ph;
    if (x1 <= x0 || y1 <= y0) return;
    VkRect2D sc = {{x0, y0}, {(uint32_t)(x1 - x0), (uint32_t)(y1 - y0)}};
    vkCmdSetScissor(f->cmd, 0, 1, &sc);

    struct { uint32_t flags; float aref, amask; uint32_t depal; float texenv[4], fog[4]; float uvs[2], pad2[2]; } pc;
    pc.flags = d->flags; pc.aref = d->aref; pc.amask = d->amask;
    pc.depal = d->depal | (src_rt ? (src_rt->format & 3) << 24 : 0);
    memcpy(pc.texenv, d->texenv, 16); memcpy(pc.fog, d->fogcolor, 16);
    pc.uvs[0] = uvscale[0]; pc.uvs[1] = uvscale[1]; pc.pad2[0] = pc.pad2[1] = 0;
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
