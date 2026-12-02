"""Decode the carved-out A12 Stage 0 capability table and reject stale plans."""
import struct

STAGE0=(0x56313241,0x00010003,10,0x00020001,15,0,0x00030002,
        0x04100807,0x00200000,0x16200430)


def capabilities(blob):
    if len(blob)<12 or len(blob)%4:
        raise ValueError("unaligned capability table")
    words=struct.unpack(f"<{len(blob)//4}I",blob)
    if words[:2]!=STAGE0[:2] or words[2]!=len(words):
        raise ValueError("unexpected magic, ABI major, header or table size")
    result={}
    i=3
    while i<len(words):
        count,kind=words[i]>>16,words[i]&0xffff
        end=i+1+count
        if not count or end>len(words) or kind in result or kind not in (1,2):
            raise ValueError("unknown, duplicate or truncated capability TLV")
        result[kind]=words[i+1:end]
        i=end
    if result.get(1)!=(15,0) or result.get(2)!=STAGE0[7:]:
        raise ValueError("unsupported Gen2 capabilities/geometry")
    return dict(abi_major=1,queues=7,queue_depth=8,groups=4,sram_bytes=2097152,
                max_read_ids=32,ddr_address_bits=48,board_modes=["tma-loopback"])
