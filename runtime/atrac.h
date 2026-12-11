#pragma once
#include <stdint.h>

int atrac_set_data(uint32_t buf, uint32_t size);
int atrac_release(uint32_t id);
int atrac_set_loop_num(uint32_t id, int n);
int atrac_stream_info(uint32_t id, uint32_t *write_ptr, uint32_t *writable, uint32_t *read_off);
int atrac_add_stream_data(uint32_t id, uint32_t bytes);
int atrac_get_remain_frame(uint32_t id, int *remain);
int atrac_decode(uint32_t id, uint32_t out, int *samples, int *finish, int *remain);
