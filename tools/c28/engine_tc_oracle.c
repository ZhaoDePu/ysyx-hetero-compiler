/* Offline C99 oracle for the C28 TC launch payloads. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

static unsigned u32(const unsigned char *p)
{
    return p[0] | (unsigned)p[1] << 8 | (unsigned)p[2] << 16 | (unsigned)p[3] << 24;
}

static unsigned u16(const unsigned char *p) { return p[0] | (unsigned)p[1] << 8; }
static int s8(unsigned v) { return (int)(v ^ 128) - 128; }

static unsigned symbol(const unsigned char *p, unsigned width, unsigned i)
{
    unsigned off = width * i, word = p[off / 8];
    if (off % 8 + width > 8) word |= (unsigned)p[off / 8 + 1] << 8;
    return (word >> (off % 8)) & ((1u << width) - 1);
}

static int decode(unsigned fmt, unsigned v, unsigned zero)
{
    static const int x4[] = {0,1,2,3,4,6,8,12};
    if (fmt == 0) return s8(v);
    if (fmt == 2) return (int)v - (int)zero;
    if (fmt == 3) return (v & 8 ? -1 : 1) * x4[v & 7];
    if (fmt == 4) {
        unsigned exponent = (v >> 3) & 3, fraction = v & 7;
        int mag = exponent ? (8 + (int)fraction) << (exponent - 1) : (int)fraction;
        return (v & 32 ? -1 : 1) * mag;
    }
    return v == 1 ? 1 : -(v == 2);
}

static int64_t scale(int dot, int shift, unsigned mant)
{
    uint64_t p = (dot < 0 ? -(int64_t)dot : dot) * mant;
    if (shift >= 39) p = 0;
    else if (shift > 0) p = (p + (UINT64_C(1) << (shift - 1))) >> shift;
    else if (shift < 0) {
        unsigned l = (unsigned)-shift;
        uint64_t limit = (UINT64_C(1) << 47) - (dot >= 0);
        if (l > 47 || p > (limit >> l)) p = p == 0 ? 0 : limit;
        else p <<= l;
    }
    return dot < 0 ? -(int64_t)p : (int64_t)p;
}

int main(int argc, char **argv)
{
    if (argc != 3) return 2;
    FILE *in = fopen(argv[1], "rb");
    if (in == NULL) return 2;
    unsigned char data[8192];
    size_t n = fread(data, 1, sizeof data, in);
    int ok = feof(in) && !ferror(in);
    if (fclose(in) != 0 || !ok || n < 220) return 2;
    const unsigned fmt = u32(data), fold = u32(data+4), m = u32(data+8),
        g = u32(data+12), wm = u32(data+16), am = u32(data+20), r = u32(data+24);
    const unsigned widths[] = {8,0,4,4,6,2};
    if (fmt >= 6 || !widths[fmt] || (fold != 1 && fold != 2) || m == 0 || m > 16/fold ||
        (g != 32 && g != 64 && g != 128) || wm != am || (wm != 0 && wm != 2) || r > 255)
        return 2;
    unsigned panels = g/(4*fold);
    if (n != 220 + (1 + 2*fold)*panels*64) return 2;
    const unsigned char *cfg = data+28, *a = cfg+192, *boards = a+panels*64;
    FILE *out = fopen(argv[2], "wb");
    if (out == NULL) return 2;
    for (unsigned row = 0; row < m; ++row)
        for (unsigned col = 0; col < 32; ++col) {
            int dot = 0, ref = s8(r), ea, ew;
            unsigned mant, weight = u16(cfg+64+2*col), act = u16(cfg+128+2*row);
            if (wm == 0) {
                if (act != 0x3c00 || weight >= 0x7c00) return 2;
                unsigned e = weight >> 10;
                mant = ((weight & 1023) + (e ? 1024 : 0))*16;
                ea = 0;
                ew = (int)e - (e ? 15 : 14);
            } else {
                if (act >= 255 || weight >= 255) return 2;
                mant = 16384;
                ea = (int)act - 127;
                ew = (int)weight - 127;
            }
            for (unsigned k = 0; k < g; ++k) {
                unsigned p = k/(4*fold), f = k/4%fold;
                const unsigned char *b = boards + (col/16*panels*fold + p*fold + f)*64;
                unsigned v = symbol(b, widths[fmt], col%16*4+k%4);
                if (fmt == 5 && v == 3) return 2;
                unsigned z = symbol(cfg, 4, col);
                dot += s8(a[p*64 + row*fold*4 + f*4 + k%4]) * decode(fmt, v, z);
            }
            uint64_t y = (uint64_t)scale(dot, ref - ea - ew + (fmt == 3 ? 1 : fmt == 4 ? 3 : 0), mant);
            for (unsigned byte = 0; byte < 6; ++byte)
                if (fputc((int)(y >> (8*byte) & 255), out) == EOF) return 2;
        }
    return fclose(out) != 0;
}
