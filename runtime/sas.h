#pragma once
#include <stdint.h>

int sas_init(uint32_t core, int grain, int voices, int out_mode, int rate);
int sas_set_voice(uint32_t v, uint32_t addr, uint32_t size, int loop);
int sas_set_noise(uint32_t v, int freq);
int sas_key_on(uint32_t v);
int sas_key_off(uint32_t v);
int sas_set_pitch(uint32_t v, int pitch);
int sas_set_volume(uint32_t v, int l, int r);
int sas_set_adsr(uint32_t v, int flag, int a, int d, int s, int r);
int sas_set_adsr_mode(uint32_t v, int flag, int a, int d, int s, int r);
int sas_set_sl(uint32_t v, int level);
int sas_set_simple_adsr(uint32_t v, uint32_t e1, uint32_t e2);
int sas_get_height(uint32_t v);
uint32_t sas_end_flags(void);
uint32_t sas_pause_flags(void);
void sas_set_pause(uint32_t mask, int pause);
int sas_grain(void);
void sas_core(uint32_t out, int mix, int lvol, int rvol);
