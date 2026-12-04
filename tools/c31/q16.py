
"""Independent s32 Q16.16 oracle and the frozen Wave2 VC cast fixtures."""
import argparse
from pathlib import Path
from random import Random
import struct

from tools.vc_asm import assemble


def binary32(raw):
    """Return the IEEE-754 word, with exact round-to-nearest-even."""
    if not -2**31 <= raw < 2**31:
        raise ValueError("Q16 input outside signed 32 bits")
    if raw == 0:
        return 0
    sign = int(raw < 0)
    mag = abs(raw)
    exponent = mag.bit_length()-1
    shift = exponent-23
    if shift > 0:
        rounded, remainder = divmod(mag, 1<<shift)
        midpoint = 1<<(shift-1)
        rounded += remainder > midpoint or remainder == midpoint and rounded & 1
        if rounded == 1<<24:
            exponent += 1
            rounded >>= 1
    else:
        rounded = mag<<-shift
    return sign<<31 | (exponent+111)<<23 | (rounded & 0x7fffff)


def samples():
    edge = {0, -1, 1, -2**31, 2**31-1}
    for bit in range(1,32):
        for direction in (-1,1):
            for near in (-2,-1,0,1,2):
                x = direction*(1<<bit)+near
                if -2**31<=x<2**31:
                    edge.add(x)
    for bit in range(24,31):
        half=1<<(bit-24)
        for q in (0,1,2,3,17,110,511):
            for n in (half-1,half,half+1):
                mag=(1<<bit)+q*2*half+n
                edge.update((-mag,mag))
    for i in (1,2,63,64,65,127,128,255,256,32767):
        edge.update((i*65536-1,i*65536,i*65536+1,-i*65536-1,-i*65536,-i*65536+1))
    return sorted(edge,key=lambda x:(abs(abs(x)-(1<<22)),x))


def assemble_macro():
    return assemble(Path(__file__).with_suffix(".vcs").read_text())


def fixtures(out, iterations, boundary_only):
    if not 1 <= iterations <= 255:
        raise ValueError("work_count must fit 8 bits and be nonzero")
    out.mkdir(parents=True,exist_ok=True)
    blob, entries = assemble_macro()
    if entries!={"Q16_TO_FP32":0}:
        raise ValueError("unexpected conversion entry")
    out.joinpath("vc.bin").write_bytes(blob)
    words = [w for (w,) in struct.iter_unpack("<I",blob)]
    out.joinpath("code.hex").write_text("".join(f"{w:08x}\n" for w in words))
    hard=[-2147483648,2147483647,-4194305,-4194304,-4194303,-1,0,1,
          4194303,4194304,4194305,16777217,16777219,-16777217,-16777219,65535]
    rnd=Random(0xc31)
    test=hard+samples()
    if boundary_only and len(test)>=iterations*16:
        # Mix in the far boundaries even in a short Icarus run.
        test=hard+test[16:iterations*8]+test[-iterations*8:]
    test=(test+[rnd.randrange(-2**31,2**31) for _ in range(iterations*16)])[:iterations*16]
    if not boundary_only:
        rnd.shuffle(test)
    inp = [int(x)&0xffffffff for x in test]
    exp = [binary32(x) for x in test]
    def lines(data):
        for i in range(0,len(data),16):
            yield "".join(f"{v:08x}" for v in data[i:i+16][::-1])+"\n"
    out.joinpath("input.hex").write_text("".join(lines(inp)))
    out.joinpath("expected.hex").write_text("".join(lines(exp)))
    return len(words), iterations


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("output",type=Path)
    p.add_argument("--iterations",type=int,default=128)
    p.add_argument("--boundary-only",action="store_true")
    args=p.parse_args()
    words, rows=fixtures(args.output,args.iterations,args.boundary_only)
    print(f"Q16 vectors words={words} code_bytes={4*words} rows={rows} lanes={rows*16}")


if __name__=="__main__":
    main()
