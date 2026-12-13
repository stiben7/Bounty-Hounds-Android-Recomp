/* Android entry (NativeActivity): runs the game on its own thread, hands the
   window to the renderer and turns gamepad/touch input into PSP buttons.

   Game files live in the app's external files folder
   (/sdcard/Android/data/<package>/files): image.bin, lbn_map.txt, disc/
   (the UMD contents, with PSP_GAME inside) and save/. */
#include <aaudio/AAudio.h>
#include <android/log.h>
#include <android_native_app_glue.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>
#include <dirent.h>

#include "../runtime/gpu/gpu_vk.h"
#include "../runtime/audio.h"
#include "../runtime/hle.h"
#include "../runtime/gpu/gpu.h"
#include <jni.h>

static volatile int g_touch_on = 1;   /* setting: the invisible touch controls */

/* settings bridge for GameActivity.java (the settings panel) */
JNIEXPORT void JNICALL Java_io_github_stiben7_bhrecomp_GameActivity_nativeSet(JNIEnv *env, jclass cls, jint id, jfloat v) {
    (void)env; (void)cls;
    switch (id) {
    case 0: if (v >= 1 && v <= 4) g_gpu_settings.render_scale = v; break;
    case 1: g_gpu_settings.tex_scale = v >= 32 ? 32 : v >= 16 ? 16 : v >= 8 ? 8 : v >= 4 ? 4 : v >= 2 ? 2 : 1; break;
    case 2: g_gpu_settings.linear_filter = v != 0; break;
    case 4: g_gpu_settings.post_fx = v != 0; break;
    case 3: g_audio_volume = v < 0 ? 0 : v > 1 ? 1 : v; break;
    case 5: g_gpu_settings.tex_dump = v != 0; break;
    case 6: g_gpu_settings.tex_hd = v != 0; break;
    case 7: g_gpu_settings.relief = v < 0 ? 0 : v > 2 ? 2 : v; break;
    case 8: g_touch_on = v != 0; break;
    case 9: g_gpu_settings.no_fog = v != 0; break;
    case 11: g_gpu_settings.ao = v; break;
    case 10: g_gpu_settings.view_dist = v < 1 ? 1 : v > 4 ? 4 : v; break;
    }
}
JNIEXPORT jlong JNICALL Java_io_github_stiben7_bhrecomp_GameActivity_nativeFrames(JNIEnv *env, jclass cls) {
    (void)env; (void)cls;
    return (jlong)g_hle_stats.frames;
}

int bh_main(int argc, char **argv);

static char g_dir[512];

/* ---- audio: one low-latency AAudio stream pulling the game's channel mix */
static AAudioStream *g_stream;
static volatile int g_audio_restart;

static aaudio_data_callback_result_t audio_cb(AAudioStream *s, void *user, void *data, int32_t frames) {
    (void)s; (void)user;
    audio_mix((int16_t *)data, frames);
    return AAUDIO_CALLBACK_RESULT_CONTINUE;
}

static void audio_err(AAudioStream *s, void *user, aaudio_result_t err) {
    (void)s; (void)user;
    __android_log_print(ANDROID_LOG_WARN, "bhrecomp", "audio stream error %d, restarting", err);
    g_audio_restart = 1;                        /* device changed (headphones etc.): reopen from the main loop */
}

static void audio_start(void) {
    AAudioStreamBuilder *b;
    if (AAudio_createStreamBuilder(&b) != AAUDIO_OK) return;
    AAudioStreamBuilder_setFormat(b, AAUDIO_FORMAT_PCM_I16);
    AAudioStreamBuilder_setChannelCount(b, 2);
    AAudioStreamBuilder_setSampleRate(b, AUDIO_RATE);
    AAudioStreamBuilder_setPerformanceMode(b, AAUDIO_PERFORMANCE_MODE_LOW_LATENCY);
    AAudioStreamBuilder_setDataCallback(b, audio_cb, 0);
    AAudioStreamBuilder_setErrorCallback(b, audio_err, 0);
    aaudio_result_t r = AAudioStreamBuilder_openStream(b, &g_stream);
    AAudioStreamBuilder_delete(b);
    if (r != AAUDIO_OK) { __android_log_print(ANDROID_LOG_WARN, "bhrecomp", "audio open failed %d", r); g_stream = 0; return; }
    AAudioStream_requestStart(g_stream);
    __android_log_print(ANDROID_LOG_INFO, "bhrecomp", "audio: %d Hz, burst %d frames", AAudioStream_getSampleRate(g_stream),
                        AAudioStream_getFramesPerBurst(g_stream));
}

static void audio_stop(void) {
    if (!g_stream) return;
    AAudioStream_requestStop(g_stream);
    AAudioStream_close(g_stream);
    g_stream = 0;
}
static int g_started;

/* stderr -> logcat */
static void *log_pump(void *arg) {
    int fd = (int)(intptr_t)arg;
    char buf[1024];
    size_t used = 0;
    for (;;) {
        ssize_t n = read(fd, buf + used, sizeof buf - 1 - used);
        if (n <= 0) break;
        used += (size_t)n;
        buf[used] = 0;
        char *start = buf, *nl;
        while ((nl = strchr(start, '\n'))) {
            *nl = 0;
            __android_log_write(ANDROID_LOG_INFO, "bhrecomp", start);
            start = nl + 1;
        }
        used = strlen(start);
        memmove(buf, start, used);
        if (used == sizeof buf - 1) { buf[used] = 0; __android_log_write(ANDROID_LOG_INFO, "bhrecomp", buf); used = 0; }
    }
    return 0;
}

static void *game_thread(void *arg) {
    struct android_app *app = arg;
    static char disc[600], save[600], map[600], image[600];
    snprintf(disc, sizeof disc, "%s/disc", g_dir);
    snprintf(save, sizeof save, "%s/save", g_dir);
    snprintf(map, sizeof map, "%s/lbn_map.txt", g_dir);
    snprintf(image, sizeof image, "%s/image.bin", g_dir);
    mkdir(save, 0755);
    char *argv[] = {"bhrecomp", "-d", disc, "-s", save, "-m", map, image, 0};
    int code = bh_main(8, argv);
    __android_log_print(ANDROID_LOG_INFO, "bhrecomp", "game exited with %d", code);
    ANativeActivity_finish(app->activity);
    return 0;
}

/* PSP_CTRL_* bits */
enum { B_SELECT = 0x1, B_START = 0x8, B_UP = 0x10, B_RIGHT = 0x20, B_DOWN = 0x40, B_LEFT = 0x80, B_L = 0x100, B_R = 0x200,
       B_TRIANGLE = 0x1000, B_CIRCLE = 0x2000, B_CROSS = 0x4000, B_SQUARE = 0x8000 };

static uint32_t key_to_button(int32_t k) {
    switch (k) {
    case AKEYCODE_BUTTON_A: return B_CROSS;
    case AKEYCODE_BUTTON_B: case AKEYCODE_BACK: return B_CIRCLE;
    case AKEYCODE_BUTTON_X: return B_SQUARE;
    case AKEYCODE_BUTTON_Y: return B_TRIANGLE;
    case AKEYCODE_BUTTON_L1: return B_L;
    case AKEYCODE_BUTTON_R1: return B_R;
    case AKEYCODE_BUTTON_START: return B_START;
    case AKEYCODE_BUTTON_SELECT: return B_SELECT;
    case AKEYCODE_DPAD_UP: return B_UP;
    case AKEYCODE_DPAD_DOWN: return B_DOWN;
    case AKEYCODE_DPAD_LEFT: return B_LEFT;
    case AKEYCODE_DPAD_RIGHT: return B_RIGHT;
    }
    return 0;
}

static uint8_t axis(float v) { int a = (int)(128 + v * 127); return (uint8_t)(a < 0 ? 0 : a > 255 ? 255 : a); }

/* Temporary touch layout until the overlay lands: left half = analog stick
   (relative to where the finger went down), right half: top-right corner
   START, otherwise the four face buttons by quadrant around the touch's
   region center. */
static float g_stick_x, g_stick_y;
static uint32_t g_touch_buttons;

static int32_t on_input(struct android_app *app, AInputEvent *e) {
    (void)app;
    if (AInputEvent_getType(e) == AINPUT_EVENT_TYPE_KEY) {
        uint32_t b = key_to_button(AKeyEvent_getKeyCode(e));
        if (!b) return 0;
        if (AKeyEvent_getAction(e) == AKEY_EVENT_ACTION_DOWN) { g_hle_input.buttons |= b; __atomic_fetch_or(&g_hle_input.latched, b, __ATOMIC_ACQ_REL); }
        else if (AKeyEvent_getAction(e) == AKEY_EVENT_ACTION_UP) g_hle_input.buttons &= ~b;
        return 1;
    }
    if (AInputEvent_getType(e) != AINPUT_EVENT_TYPE_MOTION) return 0;
    int32_t src = AInputEvent_getSource(e);
    if (src & AINPUT_SOURCE_JOYSTICK) {
        g_hle_input.lx = axis(AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_X, 0));
        g_hle_input.ly = axis(AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_Y, 0));
        g_hle_input.rx = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_Z, 0);
        g_hle_input.ry = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_RZ, 0);
        float hx = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_HAT_X, 0), hy = AMotionEvent_getAxisValue(e, AMOTION_EVENT_AXIS_HAT_Y, 0);
        uint32_t d = (hx < -0.5f ? B_LEFT : 0) | (hx > 0.5f ? B_RIGHT : 0) | (hy < -0.5f ? B_UP : 0) | (hy > 0.5f ? B_DOWN : 0);
        g_hle_input.buttons = (g_hle_input.buttons & ~(uint32_t)(B_LEFT | B_RIGHT | B_UP | B_DOWN)) | d;
        return 1;
    }
    if (!(src & AINPUT_SOURCE_TOUCHSCREEN)) return 0;
    if (!g_touch_on) {                      /* off: release anything still held by touch */
        if (g_touch_buttons) { g_hle_input.buttons &= ~g_touch_buttons; g_touch_buttons = 0; g_hle_input.lx = g_hle_input.ly = 128; }
        return 0;
    }
    int32_t action = AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_MASK;
    float W = (float)ANativeWindow_getWidth(app->window), H = (float)ANativeWindow_getHeight(app->window);
    uint32_t buttons = 0;
    int stick = 0;
    size_t n = AMotionEvent_getPointerCount(e);
    int lifted = (action == AMOTION_EVENT_ACTION_UP || action == AMOTION_EVENT_ACTION_CANCEL) ? -1 :
                 action == AMOTION_EVENT_ACTION_POINTER_UP ? (int)((AMotionEvent_getAction(e) & AMOTION_EVENT_ACTION_POINTER_INDEX_MASK) >>
                                                                    AMOTION_EVENT_ACTION_POINTER_INDEX_SHIFT) : -2;
    for (size_t i = 0; i < n; i++) {
        if (lifted == -1 || lifted == (int)i) continue;
        float x = AMotionEvent_getX(e, i) / W, y = AMotionEvent_getY(e, i) / H;
        if (x < 0.5f) {
            if (action == AMOTION_EVENT_ACTION_DOWN || action == AMOTION_EVENT_ACTION_POINTER_DOWN) { g_stick_x = x; g_stick_y = y; }
            float dx = (x - g_stick_x) * 8, dy = (y - g_stick_y) * 8;
            g_hle_input.lx = axis(dx > 1 ? 1 : dx < -1 ? -1 : dx);
            g_hle_input.ly = axis(dy > 1 ? 1 : dy < -1 ? -1 : dy);
            stick = 1;
        } else if (x > 0.85f && y < 0.2f) buttons |= B_START;
        else if (x > 0.5f && x < 0.65f && y < 0.2f) buttons |= B_SELECT;
        else {
            float cx = 0.8f, cy = 0.65f, dx = x - cx, dy = y - cy;
            if (dx * dx > dy * dy) buttons |= dx > 0 ? B_CIRCLE : B_SQUARE;
            else buttons |= dy > 0 ? B_CROSS : B_TRIANGLE;
        }
    }
    if (!stick) { g_hle_input.lx = g_hle_input.ly = 128; }
    __atomic_fetch_or(&g_hle_input.latched, buttons & ~g_touch_buttons, __ATOMIC_ACQ_REL);
    g_hle_input.buttons = (g_hle_input.buttons & ~g_touch_buttons) | buttons;
    g_touch_buttons = buttons;
    return 1;
}

static void on_cmd(struct android_app *app, int32_t cmd) {
    switch (cmd) {
    case APP_CMD_INIT_WINDOW:
        gpu_set_window(app->window);
        if (!g_started) {
            g_started = 1;
            pthread_t t;
            pthread_attr_t a;
            pthread_attr_init(&a);
            pthread_attr_setstacksize(&a, 16u << 20);
            pthread_create(&t, &a, game_thread, app);
        }
        break;
    case APP_CMD_TERM_WINDOW:
        gpu_set_window(0);
        break;
    case APP_CMD_RESUME:
        if (!g_stream) audio_start();
        break;
    case APP_CMD_PAUSE:
        audio_stop();                           /* silent while backgrounded */
        break;
    }
}

void android_main(struct android_app *app) {
    int fds[2];
    if (!pipe(fds)) {
        dup2(fds[1], 2);
        setvbuf(stderr, 0, _IOLBF, 0);
        pthread_t t;
        pthread_create(&t, 0, log_pump, (void *)(intptr_t)fds[0]);
    }
    snprintf(g_dir, sizeof g_dir, "%s", app->activity->externalDataPath ? app->activity->externalDataPath : "/sdcard/bhrecomp");
    mkdir(g_dir, 0755);
    snprintf(g_gpu_tex_dir, sizeof g_gpu_tex_dir, "%s/textures", g_dir);
    /* group-writable so `adb push` (ext_data_rw) can add texture packs */
    mkdir(g_gpu_tex_dir, 0775); chmod(g_gpu_tex_dir, 0775);
    {
        char sub[600];
        snprintf(sub, sizeof sub, "%s/dump", g_gpu_tex_dir); mkdir(sub, 0775); chmod(sub, 0775);
        {   /* older dumps were written owner/group only: make them readable over adb */
            DIR *dd = opendir(sub);
            struct dirent *de;
            char fp[1200];
            while (dd && (de = readdir(dd))) {
                if (de->d_name[0] == '.') continue;
                snprintf(fp, sizeof fp, "%s/%s", sub, de->d_name);
                chmod(fp, 0664);
            }
            if (dd) closedir(dd);
            snprintf(fp, sizeof fp, "%s/ui.txt", g_gpu_tex_dir);
            chmod(fp, 0664);
        }
        snprintf(sub, sizeof sub, "%s/replace", g_gpu_tex_dir); mkdir(sub, 0775); chmod(sub, 0775);
    }
    __android_log_print(ANDROID_LOG_INFO, "bhrecomp", "data folder: %s", g_dir);
    app->onAppCmd = on_cmd;
    app->onInputEvent = on_input;
    for (;;) {
        int events;
        struct android_poll_source *src;
        while (ALooper_pollOnce(250, 0, &events, (void **)&src) >= ALOOPER_POLL_TIMEOUT) {
            if (src) src->process(app, src);
            if (g_audio_restart) { g_audio_restart = 0; audio_stop(); audio_start(); }
            if (app->destroyRequested) { _exit(0); }
        }
    }
}
