/* sceAtrac3plus on FFmpeg's ATRAC3+ decoder.

   The game hands over the start of an .at3 file (RIFF/WAVE) and then
   streams the rest through a buffer it owns: GetStreamDataInfo says where
   to write and from which file offset, AddStreamData says how much arrived.
   Every byte that arrives is copied into a host-side copy of the file, so
   decoding and looping work from that copy and the guest buffer is only a
   mailbox. Output is always 16-bit stereo, 2048 samples per frame. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libavcodec/avcodec.h>

#include "recomp.h"
#include "atrac.h"

#define MAX_ATRAC 8
#define SAMPLES_PER_FRAME 2048

#define ERR_BAD_ID        0x80630005u
#define ERR_UNKNOWN_FMT   0x80630006u
#define ERR_NO_ID         0x80630003u
#define ERR_ALL_DECODED   0x80630024u
#define ERR_ADD_TOO_MUCH  0x80630018u

typedef struct {
    int used;
    uint32_t buf, buf_size;        /* the game's streaming buffer */
    uint8_t *file;                 /* host copy of the whole file */
    uint32_t file_size, received;  /* bytes of the file we have */
    uint32_t data_off, data_size;  /* the "data" chunk */
    int channels, block_align;
    int64_t end_sample;            /* total samples, from "fact" */
    int skip;                      /* encoder delay to drop from the start */
    int64_t loop_start, loop_end;  /* in samples, from "smpl"; -1 = none */
    int loop_num;
    uint32_t frame;                /* next frame to decode */
    int64_t pos;                   /* output samples produced so far (file timeline) */
    AVCodecContext *ctx;
    AVPacket *pkt;
    AVFrame *frm;
} Atrac;

static Atrac g_at[MAX_ATRAC];

static uint32_t rd32(const uint8_t *p) { return p[0] | p[1] << 8 | p[2] << 16 | (uint32_t)p[3] << 24; }
static uint16_t rd16(const uint8_t *p) { return (uint16_t)(p[0] | p[1] << 8); }

static Atrac *get(uint32_t id) { return id < MAX_ATRAC && g_at[id].used ? &g_at[id] : 0; }

static void close_atrac(Atrac *a) {
    if (a->ctx) avcodec_free_context(&a->ctx);
    if (a->pkt) av_packet_free(&a->pkt);
    if (a->frm) av_frame_free(&a->frm);
    free(a->file);
    memset(a, 0, sizeof *a);
}

static int parse_header(Atrac *a, const uint8_t *d, uint32_t n) {
    if (n < 12 || memcmp(d, "RIFF", 4) || memcmp(d + 8, "WAVE", 4)) return -1;
    a->file_size = rd32(d + 4) + 8;
    a->loop_start = a->loop_end = -1;
    uint32_t off = 12;
    int have_fmt = 0;
    while (off + 8 <= n) {
        uint32_t id = rd32(d + off), sz = rd32(d + off + 4);
        const uint8_t *c = d + off + 8;
        if (id == 0x20746d66 && off + 8 + 16 <= n) {            /* "fmt " */
            if (rd16(c) != 0xFFFE) return -2;                   /* ATRAC3+ only */
            a->channels = rd16(c + 2);
            a->block_align = rd16(c + 12);
            have_fmt = 1;
        } else if (id == 0x74636166 && off + 8 + 8 <= n) {      /* "fact" */
            a->end_sample = rd32(c);
            if (sz >= 8) a->skip = (int)rd32(c + 4);
        } else if (id == 0x6c706d73 && off + 8 + 36 + 24 <= n) { /* "smpl" */
            if (rd32(c + 28) >= 1) {
                a->loop_start = rd32(c + 36 + 8);
                a->loop_end = rd32(c + 36 + 12);
            }
        } else if (id == 0x61746164) {                          /* "data" */
            a->data_off = off + 8;
            a->data_size = sz;
            return have_fmt ? 0 : -1;
        }
        off += 8 + sz + (sz & 1);
    }
    return -1;
}

static uint32_t frame_count(const Atrac *a) { return a->data_size / (uint32_t)a->block_align; }

/* frames of data we hold beyond the decode position */
static int frames_buffered(const Atrac *a) {
    if (a->received >= a->file_size) return 1 << 30;
    int64_t have = (int64_t)a->received - a->data_off;
    if (have < 0) return 0;
    return (int)(have / a->block_align) - (int)a->frame;
}

int atrac_set_data(uint32_t buf, uint32_t size) {
    int id = -1;
    for (int i = 0; i < MAX_ATRAC; i++) if (!g_at[i].used) { id = i; break; }
    if (id < 0) return (int)ERR_NO_ID;
    Atrac *a = &g_at[id];
    memset(a, 0, sizeof *a);
    const uint8_t *src = MEM_PTR(buf);
    int r = parse_header(a, src, size);
    if (r < 0) { fprintf(stderr, "[atrac] unsupported file (%d)\n", r); return (int)ERR_UNKNOWN_FMT; }

    const AVCodec *codec = avcodec_find_decoder(AV_CODEC_ID_ATRAC3P);
    if (!codec) return (int)ERR_UNKNOWN_FMT;
    a->ctx = avcodec_alloc_context3(codec);
    av_channel_layout_default(&a->ctx->ch_layout, a->channels);
    a->ctx->sample_rate = 44100;
    a->ctx->block_align = a->block_align;
    if (avcodec_open2(a->ctx, codec, 0) < 0) { close_atrac(a); return (int)ERR_UNKNOWN_FMT; }
    a->pkt = av_packet_alloc();
    a->frm = av_frame_alloc();

    a->file = calloc(1, a->file_size + AV_INPUT_BUFFER_PADDING_SIZE);
    a->received = size < a->file_size ? size : a->file_size;
    memcpy(a->file, src, a->received);
    a->buf = buf; a->buf_size = size;
    a->used = 1;
    fprintf(stderr, "[atrac] id %d: %u bytes, %d ch, frame %d, %lld samples, loop %lld-%lld, %s\n", id, a->file_size,
            a->channels, a->block_align, (long long)a->end_sample, (long long)a->loop_start, (long long)a->loop_end,
            a->received >= a->file_size ? "in memory" : "streamed");
    return id;
}

int atrac_release(uint32_t id) {
    Atrac *a = get(id);
    if (!a) return (int)ERR_BAD_ID;
    close_atrac(a);
    return 0;
}

int atrac_set_loop_num(uint32_t id, int n) {
    Atrac *a = get(id);
    if (!a) return (int)ERR_BAD_ID;
    a->loop_num = n;
    return 0;
}

int atrac_stream_info(uint32_t id, uint32_t *write_ptr, uint32_t *writable, uint32_t *read_off) {
    Atrac *a = get(id);
    if (!a) return (int)ERR_BAD_ID;
    uint32_t left = a->file_size - a->received;
    *write_ptr = a->buf;
    *writable = left < a->buf_size ? left : a->buf_size;
    *read_off = a->received;
    return 0;
}

int atrac_add_stream_data(uint32_t id, uint32_t bytes) {
    Atrac *a = get(id);
    if (!a) return (int)ERR_BAD_ID;
    if (bytes > a->file_size - a->received || bytes > a->buf_size) return (int)ERR_ADD_TOO_MUCH;
    memcpy(a->file + a->received, MEM_PTR(a->buf), bytes);
    a->received += bytes;
    return 0;
}

static int remain_frames(const Atrac *a) {
    if (a->received >= a->file_size) return a->buf_size >= a->file_size ? -1 : (a->loop_num ? -3 : -2);
    int f = frames_buffered(a);
    return f < 0 ? 0 : f;
}

int atrac_get_remain_frame(uint32_t id, int *remain) {
    Atrac *a = get(id);
    if (!a) return (int)ERR_BAD_ID;
    *remain = remain_frames(a);
    return 0;
}

static void seek_frame(Atrac *a, uint32_t f) {
    a->frame = f;
    avcodec_flush_buffers(a->ctx);
}

static int16_t clamp16(float f) {
    int v = (int)(f * 32767.0f);
    return (int16_t)(v > 32767 ? 32767 : v < -32768 ? -32768 : v);
}

/* decode one frame into out (stereo s16); returns samples written, or -1 at end, -2 starved */
static int decode_frame(Atrac *a, int16_t *out) {
    int64_t end = a->end_sample > 0 ? a->end_sample + a->skip : (int64_t)frame_count(a) * SAMPLES_PER_FRAME;
    int64_t loop_end = a->loop_end >= 0 ? a->loop_end + a->skip + 1 : end;
    for (int tries = 0; tries < 4; tries++) {
        if (a->loop_num != 0 && a->loop_start >= 0 && a->pos >= loop_end) {
            int64_t ls = a->loop_start + a->skip;
            seek_frame(a, (uint32_t)(ls / SAMPLES_PER_FRAME));
            a->pos = (int64_t)a->frame * SAMPLES_PER_FRAME;
            if (a->loop_num > 0) a->loop_num--;
        }
        if (a->pos >= end || a->frame >= frame_count(a)) return -1;
        if (frames_buffered(a) <= 0) return -2;

        a->pkt->data = a->file + a->data_off + a->frame * (uint32_t)a->block_align;
        a->pkt->size = a->block_align;
        a->frame++;
        int64_t frame_start = a->pos;
        a->pos += SAMPLES_PER_FRAME;
        if (avcodec_send_packet(a->ctx, a->pkt) < 0) continue;
        if (avcodec_receive_frame(a->ctx, a->frm) < 0) continue;

        int n = a->frm->nb_samples, first = 0;
        if (frame_start < a->skip) first = (int)(a->skip - frame_start);       /* encoder delay */
        int64_t stop = a->loop_num != 0 && a->loop_start >= 0 ? loop_end : end;
        if (frame_start + n > stop) n = (int)(stop - frame_start);
        if (n <= first) continue;
        const float *l = (const float *)a->frm->extended_data[0];
        const float *r = a->frm->ch_layout.nb_channels > 1 ? (const float *)a->frm->extended_data[1] : l;
        int w = 0;
        for (int i = first; i < n; i++) { out[w * 2] = clamp16(l[i]); out[w * 2 + 1] = clamp16(r[i]); w++; }
        return w;
    }
    return -1;
}

int atrac_decode(uint32_t id, uint32_t out, int *samples, int *finish, int *remain) {
    Atrac *a = get(id);
    if (!a) return (int)ERR_BAD_ID;
    int16_t tmp[SAMPLES_PER_FRAME * 2];
    int n = decode_frame(a, tmp);
    *remain = remain_frames(a);
    if (n == -1) { *samples = 0; *finish = 1; return (int)ERR_ALL_DECODED; }
    if (n == -2) { *samples = 0; *finish = 0; return 0; }
    if (out) memcpy(MEM_PTR(out), tmp, (size_t)n * 4);
    *samples = n;
    *finish = 0;
    return 0;
}
