#pragma once
#include <stdint.h>

uint32_t mpeg_ringbuffer_query_mem_size(int packets);
int mpeg_ringbuffer_construct(uint32_t rb, int packets, uint32_t data, uint32_t size, uint32_t cb, uint32_t cbarg);
int mpeg_ringbuffer_put(uint32_t rb, int num, int available);
int mpeg_ringbuffer_available_size(uint32_t rb);
int mpeg_create(uint32_t mpeg, uint32_t data, uint32_t size, uint32_t rb, int width, int mode);
int mpeg_delete(void);
int mpeg_init_au(uint32_t buf, uint32_t au);
int mpeg_get_avc_au(uint32_t au, uint32_t attr);
int mpeg_get_atrac_au(uint32_t au, uint32_t attr);
int mpeg_avc_decode(int width, uint32_t buf_ptr, uint32_t init);
int mpeg_avc_decode_stop(int width, uint32_t buf_ptr, uint32_t status);
void mpeg_avc_decode_mode(uint32_t mode);
int mpeg_atrac_decode(uint32_t buf);
