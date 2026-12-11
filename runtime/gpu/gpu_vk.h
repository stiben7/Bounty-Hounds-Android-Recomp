#pragma once
#include <android/native_window.h>

/* Android main thread: hand the window to the renderer (NULL when it goes away) */
void gpu_set_window(ANativeWindow *w);
