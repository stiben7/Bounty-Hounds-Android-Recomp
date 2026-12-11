/* Host audio: the game's sceAudio channels feed per-channel ring buffers;
   a platform stream (AAudio on Android) pulls a mix of them. */
#pragma once
#include <stdint.h>

#define AUDIO_RATE 44100

/* game thread: queue one output buffer (s16; mono or interleaved stereo); vol 0..0x8000 */
void audio_submit(int ch, const int16_t *samples, int frames, int mono, int lvol, int rvol);
/* audio thread: mix `frames` stereo frames into out */
void audio_mix(int16_t *out, int frames);
extern float g_audio_volume;   /* master, 0..1 */
