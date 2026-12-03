#ifndef VALENCE_C29_GEN21_H
#define VALENCE_C29_GEN21_H
#include <stddef.h>
#include <stdint.h>

typedef struct {
    unsigned extended,dense_b4,out_s32,credits,groups;
    unsigned base[5],stride[4],lines[5];
} g21_job;
int g21_decode(const uint8_t desc[32],g21_job *job);
int64_t g21_mac(int64_t acc,int32_t dot,int32_t mant,int distance,int pow2,unsigned *sticky);
int32_t g21_out_s32(int64_t acc);
void g21_unpack_dense(const uint8_t line[64],uint8_t first[64],uint8_t second[64]);

typedef struct { uint32_t epoch,next,seq,data,ack_epoch; unsigned valid,armed; } g21_result;
void g21_start(g21_result *m,uint32_t epoch);
int g21_offer(g21_result *m,uint32_t epoch,uint32_t value);
void g21_ack_epoch(g21_result *m,uint32_t tag);
int g21_ack_seq(g21_result *m,uint32_t seq);
#endif
