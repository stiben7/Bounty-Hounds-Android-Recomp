/* sceMpeg (PSMF movie playback) on FFmpeg's H.264 and ATRAC3+ decoders.

   The game owns the file reading: sceMpegRingbufferPut calls its callback,
   which reads 2048-byte MPEG-PS packs into the ring buffer. Each pack is
   demuxed right away into host-side queues (H.264 access units, ATRAC3+
   frames), so the ring is only a mailbox; its free space is reported from
   how much demuxed data is still waiting, which keeps reading paced to
   playback. GetAvcAu/GetAtracAu hand out the next unit with its timestamp,
   AvcDecode/AtracDecode decode it into guest memory. One movie at a time. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <libavcodec/avcodec.h>

#include "recomp.h"
#include "kernel.h"
#include "mpeg.h"
#include "gpu/gpu.h"

#define ERR_NO_DATA 0x80618001u
#define PACKET 2048
#define AUDIO_FRAME_SAMPLES 2048
#define AUDIO_PTS_STEP 4180          /* 2048 samples at 44.1 kHz in 90 kHz ticks */
#define VIDEO_PTS_STEP 3003          /* 29.97 fps */

typedef struct { uint8_t *data; int size; int64_t pts; } Unit;
typedef struct { Unit *u; int head, count, cap; size_t bytes; } Queue;

static struct {
    int active;
    uint32_t rb;                     /* guest SceMpegRingBuffer */
    int pixel_mode;
    int eof;
    Queue video, audio;
    Unit cur_video, cur_audio;
    AVCodecParserContext *parser;
    AVCodecContext *vdec, *adec;
    AVPacket *pkt;
    AVFrame *frm;
    uint8_t abuf[16384]; int alen;   /* private-stream bytes not yet split into frames */
    int64_t audio_pts, video_pts, last_vpts;
    int frames_out;
} M;

/* debug: once a second, what the player has been doing */
#include <time.h>
static struct { int puts, packets, avail, vau, vnodata, aau, anodata, vdec, adec, last_avail; long t; } S;
static void stats(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    if (ts.tv_sec == S.t) return;
    S.t = ts.tv_sec;
    fprintf(stderr, "[mpeg] puts %d packets %d avail-calls %d (last %d) | video au %d nodata %d dec %d out %d q %d | audio au %d nodata %d dec %d q %d eof %d\n",
            S.puts, S.packets, S.avail, S.last_avail, S.vau, S.vnodata, S.vdec, M.frames_out, M.video.count, S.aau, S.anodata, S.adec, M.audio.count, M.eof);
}

/* ring buffer struct fields */
enum { RB_PACKETS = 0, RB_READ = 4, RB_WRITTEN = 8, RB_AVAIL = 12, RB_PSIZE = 16, RB_DATA = 20, RB_CB = 24,
       RB_CBARG = 28, RB_UPPER = 32, RB_SEMA = 36, RB_MPEG = 40 };

static void q_push(Queue *q, const uint8_t *d, int n, int64_t pts) {
    if (q->count == q->cap) {
        int nc = q->cap ? q->cap * 2 : 64;
        Unit *nu = malloc(sizeof *nu * (size_t)nc);
        for (int i = 0; i < q->count; i++) nu[i] = q->u[(q->head + i) % q->cap];
        free(q->u); q->u = nu; q->cap = nc; q->head = 0;
    }
    Unit *u = &q->u[(q->head + q->count) % q->cap];
    u->data = malloc((size_t)n + AV_INPUT_BUFFER_PADDING_SIZE);
    memcpy(u->data, d, (size_t)n);
    memset(u->data + n, 0, AV_INPUT_BUFFER_PADDING_SIZE);
    u->size = n; u->pts = pts;
    q->count++; q->bytes += (size_t)n;
}
static int q_pop(Queue *q, Unit *out) {
    if (!q->count) return 0;
    *out = q->u[q->head];
    q->head = (q->head + 1) % q->cap; q->count--; q->bytes -= (size_t)out->size;
    return 1;
}
static void q_clear(Queue *q) { Unit u; while (q_pop(q, &u)) free(u.data); free(q->u); memset(q, 0, sizeof *q); }
static void unit_free(Unit *u) { free(u->data); memset(u, 0, sizeof *u); }

static int64_t read_pts(const uint8_t *p) {
    return ((int64_t)((p[0] >> 1) & 7) << 30) | ((int64_t)p[1] << 22) | ((int64_t)(p[2] >> 1) << 15) | ((int64_t)p[3] << 7) | (p[4] >> 1);
}

static void video_es(const uint8_t *d, int n, int64_t pts) {
    while (n > 0 || (n == 0 && !d)) {
        uint8_t *out; int outn;
        int used = av_parser_parse2(M.parser, M.vdec, &out, &outn, d, n, pts, pts, 0);
        pts = AV_NOPTS_VALUE;
        if (outn > 0) {
            int64_t p = M.parser->pts;
            if (p == AV_NOPTS_VALUE) p = M.last_vpts + VIDEO_PTS_STEP;
            M.last_vpts = p;
            q_push(&M.video, out, outn, p);
        }
        if (!d) break;
        d += used; n -= used;
    }
}

static void audio_es(const uint8_t *d, int n, int64_t pts) {
    if (pts != AV_NOPTS_VALUE && M.audio_pts < 0) M.audio_pts = pts;
    if (M.alen + n > (int)sizeof M.abuf) M.alen = 0;              /* lost sync: drop */
    memcpy(M.abuf + M.alen, d, (size_t)n); M.alen += n;
    int i = 0;
    while (M.alen - i >= 8) {
        const uint8_t *h = M.abuf + i;
        if (h[0] != 0x0F || h[1] != 0xD0) { i++; continue; }
        int size = (((h[2] & 3) << 8) | h[3]) * 8 + 8;
        if (M.alen - i < 8 + size) break;
        q_push(&M.audio, h + 8, size, M.audio_pts < 0 ? 0 : M.audio_pts);
        if (M.audio_pts >= 0) M.audio_pts += AUDIO_PTS_STEP;
        i += 8 + size;
    }
    memmove(M.abuf, M.abuf + i, (size_t)(M.alen - i)); M.alen -= i;
}

static void demux_pack(const uint8_t *p) {
    if (p[0] || p[1] || p[2] != 1 || p[3] != 0xBA) return;
    int j = 14 + (p[13] & 7);
    while (j + 6 <= PACKET) {
        if (p[j] || p[j + 1] || p[j + 2] != 1) break;
        int sc = p[j + 3], len = p[j + 4] << 8 | p[j + 5];
        int end = j + 6 + len;
        if (end > PACKET) end = PACKET;
        if (sc == 0xE0 || sc == 0xBD) {
            int hl = p[j + 8];
            int64_t pts = (p[j + 7] & 0x80) ? read_pts(p + j + 9) : AV_NOPTS_VALUE;
            int s = j + 9 + hl;
            if (sc == 0xE0) { if (s < end) video_es(p + s, end - s, pts); }
            else if (s + 4 < end && p[s] == 0) audio_es(p + s + 4, end - s - 4, pts);
        }
        j = j + 6 + len;
    }
}

static int pending_packets(void) { return (int)((M.video.bytes + M.audio.bytes + PACKET - 1) / PACKET); }

static void reset(void) {
    q_clear(&M.video); q_clear(&M.audio);
    unit_free(&M.cur_video); unit_free(&M.cur_audio);
    if (M.parser) av_parser_close(M.parser);
    if (M.vdec) avcodec_free_context(&M.vdec);
    if (M.adec) avcodec_free_context(&M.adec);
    if (M.pkt) av_packet_free(&M.pkt);
    if (M.frm) av_frame_free(&M.frm);
    memset(&M, 0, sizeof M);
}

static void open_decoders(void) {
    const AVCodec *h = avcodec_find_decoder(AV_CODEC_ID_H264), *a = avcodec_find_decoder(AV_CODEC_ID_ATRAC3P);
    M.vdec = avcodec_alloc_context3(h);
    M.vdec->thread_count = 1;
    avcodec_open2(M.vdec, h, 0);
    M.parser = av_parser_init(AV_CODEC_ID_H264);
    M.adec = avcodec_alloc_context3(a);
    av_channel_layout_default(&M.adec->ch_layout, 2);
    M.adec->sample_rate = 44100;
    M.adec->block_align = 744;
    avcodec_open2(M.adec, a, 0);
    M.pkt = av_packet_alloc();
    M.frm = av_frame_alloc();
    M.audio_pts = -1;
    M.last_vpts = 90000 - VIDEO_PTS_STEP;
}

/* ------------------------------------------------------------------ API */

uint32_t mpeg_ringbuffer_query_mem_size(int packets) { return (uint32_t)packets * (104 + PACKET); }

int mpeg_ringbuffer_construct(uint32_t rb, int packets, uint32_t data, uint32_t size, uint32_t cb, uint32_t cbarg) {
    (void)size;
    MEM_W32(rb + RB_PACKETS, (uint32_t)packets);
    MEM_W32(rb + RB_READ, 0); MEM_W32(rb + RB_WRITTEN, 0); MEM_W32(rb + RB_AVAIL, 0);
    MEM_W32(rb + RB_PSIZE, PACKET);
    MEM_W32(rb + RB_DATA, data);
    MEM_W32(rb + RB_CB, cb); MEM_W32(rb + RB_CBARG, cbarg);
    MEM_W32(rb + RB_UPPER, data + (uint32_t)packets * PACKET);
    MEM_W32(rb + RB_SEMA, 0); MEM_W32(rb + RB_MPEG, 0);
    return 0;
}

int mpeg_create(uint32_t mpeg, uint32_t data, uint32_t size, uint32_t rb, int width, int mode) {
    (void)size; (void)width; (void)mode;
    reset();
    memset(&S, 0, sizeof S);
    open_decoders();
    M.active = 1;
    M.rb = rb;
    M.pixel_mode = 3;
    uint32_t h = data + 0x30;
    MEM_W32(mpeg, h);
    memcpy(MEM_PTR(h), "LIBMPEG\0" "001\0", 12);
    MEM_W32(h + 12, 0xFFFFFFFFu);
    MEM_W32(h + 16, rb);
    MEM_W32(h + 20, rb ? MEM_R32(rb + RB_UPPER) : 0);
    if (rb) MEM_W32(rb + RB_MPEG, mpeg);
    fprintf(stderr, "[mpeg] create: ring %u packets\n", rb ? MEM_R32(rb + RB_PACKETS) : 0);
    return 0;
}

int mpeg_delete(void) {
    if (M.active) fprintf(stderr, "[mpeg] done: %d video frames shown\n", M.frames_out);
    reset();
    return 0;
}

static void sync_ring(uint32_t rb) {
    int packets = (int)MEM_R32(rb + RB_PACKETS), pend = pending_packets();
    if (pend > packets) pend = packets;
    MEM_W32(rb + RB_AVAIL, (uint32_t)pend);
}

int mpeg_ringbuffer_available_size(uint32_t rb) {
    int packets = (int)MEM_R32(rb + RB_PACKETS), pend = pending_packets();
    sync_ring(rb);
    S.avail++; S.last_avail = pend >= packets ? 0 : packets - pend; stats();
    return pend >= packets ? 0 : packets - pend;
}

int mpeg_ringbuffer_put(uint32_t rb, int num, int available) {
    if (num > available) num = available;
    if (num <= 0 || !M.active) return 0;
    int packets = (int)MEM_R32(rb + RB_PACKETS);
    uint32_t data = MEM_R32(rb + RB_DATA), cb = MEM_R32(rb + RB_CB), arg = MEM_R32(rb + RB_CBARG);
    int total = 0;
    while (num > 0) {
        uint32_t wr = MEM_R32(rb + RB_WRITTEN);
        int at = (int)(wr % (uint32_t)packets), chunk = packets - at;
        if (chunk > num) chunk = num;
        uint32_t dst = data + (uint32_t)at * PACKET;
        Ctx *c = k_ctx(), saved = *c;
        c->r[4] = dst; c->r[5] = (uint32_t)chunk; c->r[6] = arg;
        recomp_call_indirect(c, cb);
        int got = (int)c->r[2];
        *c = saved;
        if (got < 0) return total ? total : got;
        for (int i = 0; i < got; i++) demux_pack(MEM_PTR(dst + (uint32_t)i * PACKET));
        MEM_W32(rb + RB_WRITTEN, wr + (uint32_t)got);
        MEM_W32(rb + RB_READ, wr + (uint32_t)got);
        total += got;
        num -= got;
        if (got == 0) {                          /* end of file */
            if (!M.eof) { M.eof = 1; video_es(0, 0, AV_NOPTS_VALUE); }
            break;
        }
        if (got < chunk) break;                  /* the callback reads in pieces */
    }
    sync_ring(rb);
    S.puts++; S.packets += total; stats();
    return total;
}

static void write_au(uint32_t au, const Unit *u) {
    if (!au) return;
    MEM_W32(au + 0, (uint32_t)(u->pts >> 32)); MEM_W32(au + 4, (uint32_t)u->pts);
    MEM_W32(au + 8, (uint32_t)(u->pts >> 32)); MEM_W32(au + 12, (uint32_t)u->pts);
    MEM_W32(au + 20, (uint32_t)u->size);
}

int mpeg_init_au(uint32_t buf, uint32_t au) {
    MEM_W32(au + 0, 0xFFFFFFFFu); MEM_W32(au + 4, 0xFFFFFFFFu);
    MEM_W32(au + 8, 0xFFFFFFFFu); MEM_W32(au + 12, 0xFFFFFFFFu);
    MEM_W32(au + 16, buf); MEM_W32(au + 20, 0);
    return 0;
}

int mpeg_get_avc_au(uint32_t au, uint32_t attr) {
    unit_free(&M.cur_video);
    stats();
    if (!q_pop(&M.video, &M.cur_video)) { S.vnodata++; if (M.rb) sync_ring(M.rb); return (int)ERR_NO_DATA; }
    S.vau++;
    write_au(au, &M.cur_video);
    if (attr) MEM_W32(attr, 1);
    if (M.rb) sync_ring(M.rb);
    return 0;
}

int mpeg_get_atrac_au(uint32_t au, uint32_t attr) {
    unit_free(&M.cur_audio);
    stats();
    if (!q_pop(&M.audio, &M.cur_audio)) { S.anodata++; if (M.rb) sync_ring(M.rb); return (int)ERR_NO_DATA; }
    S.aau++;
    write_au(au, &M.cur_audio);
    if (attr) MEM_W32(attr, 0);
    if (M.rb) sync_ring(M.rb);
    return 0;
}

static inline uint8_t clip(int v) { return (uint8_t)(v < 0 ? 0 : v > 255 ? 255 : v); }

static void convert(const AVFrame *f, uint32_t dst, int stride) {
    int w = f->width, h = f->height;
    if (w > stride) w = stride;
    if (h > 272) h = 272;
    int bpp = M.pixel_mode == 3 ? 4 : 2;
    for (int y = 0; y < h; y++) {
        const uint8_t *Y = f->data[0] + y * f->linesize[0];
        const uint8_t *U = f->data[1] + (y >> 1) * f->linesize[1];
        const uint8_t *V = f->data[2] + (y >> 1) * f->linesize[2];
        uint8_t *o = MEM_PTR(dst + (uint32_t)(y * stride * bpp));
        for (int x = 0; x < w; x++) {
            int c = (Y[x] - 16) * 298, d = U[x >> 1] - 128, e = V[x >> 1] - 128;
            uint8_t r = clip((c + 409 * e + 128) >> 8), g = clip((c - 100 * d - 208 * e + 128) >> 8), b = clip((c + 516 * d + 128) >> 8);
            switch (M.pixel_mode) {
            case 3: o[x * 4] = r; o[x * 4 + 1] = g; o[x * 4 + 2] = b; o[x * 4 + 3] = 0xFF; break;
            case 0: { uint16_t v = (uint16_t)(r >> 3 | (g >> 2) << 5 | (b >> 3) << 11); memcpy(o + x * 2, &v, 2); break; }
            case 1: { uint16_t v = (uint16_t)(r >> 3 | (g >> 3) << 5 | (b >> 3) << 10 | 0x8000); memcpy(o + x * 2, &v, 2); break; }
            default: { uint16_t v = (uint16_t)(r >> 4 | (g >> 4) << 4 | (b >> 4) << 8 | 0xF000); memcpy(o + x * 2, &v, 2); break; }
            }
        }
    }
    gpu_memory_written(dst, (uint32_t)(h * stride * bpp));
    g_gpu_video_frame = gpu_frame();
}

int mpeg_avc_decode(int width, uint32_t buf_ptr, uint32_t init) {
    int got = 0;
    S.vdec++; stats();
    if (!M.vdec) { if (init) MEM_W32(init, 0); return 0; }
    if (M.cur_video.size) {
        M.pkt->data = M.cur_video.data; M.pkt->size = M.cur_video.size; M.pkt->pts = M.cur_video.pts;
        avcodec_send_packet(M.vdec, M.pkt);
        M.cur_video.size = 0;
    }
    if (avcodec_receive_frame(M.vdec, M.frm) == 0) {
        uint32_t dst = buf_ptr ? MEM_R32(buf_ptr) : 0;
        if (dst) convert(M.frm, dst, width);
        got = 1;
        M.frames_out++;
    }
    if (init) MEM_W32(init, (uint32_t)got);
    return 0;
}

int mpeg_avc_decode_stop(int width, uint32_t buf_ptr, uint32_t status) {
    int got = 0;
    if (M.vdec) avcodec_send_packet(M.vdec, 0);
    if (M.vdec && avcodec_receive_frame(M.vdec, M.frm) == 0) {
        uint32_t dst = buf_ptr ? MEM_R32(buf_ptr) : 0;
        if (dst) convert(M.frm, dst, width);
        got = 1;
    }
    if (status) MEM_W32(status, (uint32_t)got);
    return 0;
}

void mpeg_avc_decode_mode(uint32_t mode) {
    int pm = (int)MEM_R32(mode + 4);
    if (pm >= 0 && pm <= 3) M.pixel_mode = pm;
}

int mpeg_atrac_decode(uint32_t buf) {
    int16_t *out = buf ? (int16_t *)MEM_PTR(buf) : 0;
    S.adec++; stats();
    if (out) memset(out, 0, AUDIO_FRAME_SAMPLES * 4);
    if (!M.cur_audio.size || !out || !M.adec) return 0;
    M.pkt->data = M.cur_audio.data; M.pkt->size = M.cur_audio.size; M.pkt->pts = M.cur_audio.pts;
    M.cur_audio.size = 0;
    if (avcodec_send_packet(M.adec, M.pkt) < 0 || avcodec_receive_frame(M.adec, M.frm) < 0) return 0;
    int n = M.frm->nb_samples < AUDIO_FRAME_SAMPLES ? M.frm->nb_samples : AUDIO_FRAME_SAMPLES;
    const float *l = (const float *)M.frm->extended_data[0];
    const float *r = M.frm->ch_layout.nb_channels > 1 ? (const float *)M.frm->extended_data[1] : l;
    for (int i = 0; i < n; i++) {
        int a = (int)(l[i] * 32767.0f), b = (int)(r[i] * 32767.0f);
        out[i * 2] = (int16_t)(a > 32767 ? 32767 : a < -32768 ? -32768 : a);
        out[i * 2 + 1] = (int16_t)(b > 32767 ? 32767 : b < -32768 ? -32768 : b);
    }
    return 0;
}
