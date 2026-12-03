#ifndef C29_STREAM_EXPAND_H
#define C29_STREAM_EXPAND_H
#include <stddef.h>
#include <stdint.h>
/* Each 32-byte dense line becomes one 64-byte frozen TC B line.
 * Input and output must be disjoint. Logical B0 and B1 stay independent. */
void c29_expand_lines(const uint8_t *dense,uint8_t *native,size_t lines);
#endif
