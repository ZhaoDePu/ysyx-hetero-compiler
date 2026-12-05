"""Gen3-ABI-v3.1 §5 wire encoder, disassembler and static checker."""
import argparse
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
import json
import struct

from tools.c42.macro import program as graph

MAGIC = 0x00030001434D3347
HEADER = struct.Struct("<Q14I")
WIRE = struct.Struct("<8I")
TENSOR = struct.Struct("<4I")
NULL = 0xffffffff
NO_AUX = 0xffff
DUAL, COMMIT, ZERO, CHAIN = 1, 2, 4, 8
SRAM = {
    "hidden": (0x04000, 0x0c000), "residual": (0x0c000, 0x14000),
    "a8": (0x14000, 0x1c000), "qkv": (0x20000, 0x38000),
    "z": (0x38000, 0x40000), "b": (0x40000, 0x41000),
    "a": (0x41000, 0x42000), "key": (0x42000, 0x44000),
    "value": (0x44000, 0x46000), "dne": (0x46000, 0x4e000),
    "gate": (0x50000, 0x68000), "up": (0x68000, 0x80000),
    "vector_workspace": (0x80000, 0xf0000), "top": (0xf0000, 0xf1000),
    "ffn_a8": (0xf1000, 0xf9000),
}
OP = {"GEMV_MACRO": 1, "DNE_MACRO": 2, "VOP_VLOOP": 3,
      "GQA_MACRO": 4, "LM_HEAD_TOPK": 5, "BARRIER": 6}
HNAME = ("desc_count", "matrix_count", "desc_offset", "matrix_table_offset",
         "sram_map_offset", "program_flags", "active_m", "active_slot_mask",
         "w4_base_hi", "w4_base_lo", "meta_base_lo", "aux_base_lo",
         "state_base_lo", "kv_base_lo")


@dataclass(frozen=True)
class Descriptor:
    opcode: int
    subop: int
    layer: int
    prod: int
    mask: int
    waits: int
    epi: int
    flags: int
    prefix: int
    n: int
    k: int
    mat0: int
    mat1: int
    src0: int
    src1: int
    dst: int
    aux: int

    def words(self):
        values = tuple(asdict(self).values())
        widths = (8,8,8,4,4,16,8,4,4,32,32,32,32,16,16,16,16)
        if any(not 0 <= v < 1 << b for v,b in zip(values,widths)):
            raise ValueError("descriptor field width")
        return (self.opcode | self.subop<<8 | self.layer<<16 | self.prod<<24 | self.mask<<28,
                self.waits | self.epi<<16 | self.flags<<24 | self.prefix<<28,
                self.n, self.k, self.mat0, self.mat1, self.src0 | self.src1<<16,
                self.dst | self.aux<<16)

    @classmethod
    def read(cls, w):
        a,b,n,k,x,y,c,d = w
        return cls(a&255,a>>8&255,a>>16&255,a>>24&15,a>>28,b&65535,b>>16&255,
                   b>>24&15,b>>28,n,k,x,y,c&65535,c>>16,d&65535,d>>16)


def _block(name):
    return SRAM[name][0] // 64 if name else 0


def _bindings(c, two_stage):
    if c.name == "input_rms_quant":
        return 1, "hidden", None, "a8"
    if c.name == "post_rms_quant":
        return 1, "residual", None, "a8"
    if c.name == "final_rms_quant":
        return 1, "hidden", None, "a8"
    if c.name == "conv_silu_l2_alpha_beta":
        return 2, "qkv", "z", "vector_workspace"
    if c.name == "gated_rms_quant":
        return 3, "dne", "z", "a8"
    if c.name == "qk_norm":
        return 4, "qkv", "key", "vector_workspace"
    if c.name == "dne_state_prefix":
        return 0, "vector_workspace", None, "dne"
    if c.name == "rope_kv8_gqa_gate_quant":
        return 0, "vector_workspace", "value", "a8"
    if c.name == "attention_out":
        return 0, "a8", "hidden", "residual"
    if c.name == "down_residual":
        return 0, "ffn_a8", "residual", "hidden"
    if c.name == "gate_up_swiglu_quant":
        return 1, "a8", None, "ffn_a8"
    if c.name == "gate":
        return 0, "a8", None, "gate"
    if c.name == "up_swiglu_quant":
        return 0, "a8", "gate", "ffn_a8"
    if c.name == "tied_vocab_top1":
        return int(two_stage), "a8", None, "top"
    if c.name == "commit_prefix_and_publish":
        return 0, "top", None, None
    dest = {"in_proj_qkv":"qkv","in_proj_z":"z","in_proj_b":"b","in_proj_a":"a",
            "q_proj":"qkv","k_proj":"key","v_proj":"value"}
    return 0, "a8", None, dest[c.name]


def _check_span(name, length):
    start, end = SRAM[name]
    if length > end-start:
        raise ValueError(f"{name} footprint {length} B exceeds reservation")
    return [start,start+length]


def compile_program(image, *, dual, m, ctx=1, prefix=None, cold=False, fp16_handle=None):
    if m not in range(1,5) or not 1 <= ctx <= 32768:
        raise ValueError("unsupported M or context")
    prefix = int(m==1) if prefix is None else prefix
    if not 0 <= prefix <= m or (cold and ctx != 1):
        raise ValueError("invalid commit prefix or cold-state context")
    if fp16_handle is not None and not 0 <= fp16_handle < NULL:
        raise ValueError("invalid FP16 vocabulary handle")
    plan = graph(image,m,pair=dual)
    keys = list(image["matrices"])
    ids = {key: i for i,key in enumerate(keys)}
    tensors = [tuple(image["matrices"][key][f] for f in ("weight_offset","meta_offset","n","k"))
               for key in keys]
    hidden = next(c.n for c in plan if c.name == "input_rms_quant")
    intermediate = next(c.k for c in plan if c.name == "down_residual")
    # G64 A codes, FP16 scales and per-slot alignment. F32 work regions
    # reserve the maximum simultaneous aligned slice, not the entire KV history.
    a8_bytes = m*((intermediate + 2*((intermediate+63)//64)+63)//64)*64
    sizes = {"hidden":m*hidden*4, "residual":m*hidden*4, "a8":a8_bytes,
             "qkv":m*6144*4, "z":m*2048*4, "b":m*64, "a":m*64,
             "key":m*512*4, "value":m*512*4, "dne":m*2048*4,
             "gate":m*intermediate*4, "up":m*intermediate*4,
             "vector_workspace":m*65536, "top":m*64, "ffn_a8":a8_bytes}
    end=0x4000
    for start,limit in sorted(SRAM.values()):
        if start<end or limit<=start or limit>1<<20 or start%64 or limit%64:
            raise ValueError("SRAM reservation overlaps or exceeds shared 1 MiB budget")
        end=limit
    footprints = {name:_check_span(name,size) for name,size in sizes.items()}
    bindings = [_bindings(c,fp16_handle is not None) for c in plan]
    result = []
    for i,c in enumerate(plan):
        op = OP[c.op]
        sub, src0, src1, dst = bindings[i]
        flags = DUAL if op==1 and sub==1 else 0
        commit = prefix if op in (2,4,6) else 0
        if commit:
            flags |= COMMIT
        if op==2 and cold:
            sub,flags = 1,flags|ZERO
        if (op==1 and i+1<len(plan) and plan[i+1].op=="GEMV_MACRO"
            and dst not in bindings[i+1][1:3] and bindings[i+1][1]=="a8"):
            flags |= CHAIN
        x,y = [ids[name] for name in c.matrix] + [NULL]*(2-len(c.matrix))
        if op==5 and fp16_handle is not None:
            y = fp16_handle
        n,k = (8,ctx) if op==4 else (c.n,c.k)
        # Final RMS uses auxiliary directory index 24; Head and Barrier
        # consume no layer record. Zero block indexes mean unused operands.
        aux = c.layer if c.layer<24 or op==3 else NO_AUX
        result.append(Descriptor(op,sub,c.layer if c.layer<24 else 255,c.slot if op!=6 else 0,
                                 7 if m==3 else 0,sum(1<<p for p in c.waits),c.epilogue_mask,
                                 flags,commit,n,k,x,y,_block(src0),_block(src1),_block(dst),aux))
    flags = dual | ((fp16_handle is not None)<<1) | ((m>1)<<2)
    buf = HEADER.pack(MAGIC,len(result),len(tensors),64,64+32*len(result),0,flags,m,
                      (1<<m)-1,0,0,0,0,0,0)
    out = buf + b"".join(WIRE.pack(*d.words()) for d in result)
    out += b"".join(TENSOR.pack(*t) for t in tensors)
    unpack_program(out)
    sidecar = {
        "model": image.get("model"), "matrix_order": keys,
        "sram_reservations": SRAM, "active_footprints": footprints,
        "layers": {str(i): {name:z for name,z in image.get("aux",{}).items()
                            if f".layers.{i}." in name and not name.startswith("mtp.")}
                   for i in range(24)},
        "final_aux": {name:z for name,z in image.get("aux",{}).items()
                      if name == "model.language_model.norm.weight"},
        "commands": [{"name":c.name, "workspace":b[1:]} for c,b in zip(plan,bindings)],
    }
    return out,sidecar


def unpack_program(data):
    if len(data)<HEADER.size or len(data)>16384:
        raise ValueError("TCM size")
    magic,*values = HEADER.unpack_from(data)
    h = dict(zip(HNAME,values))
    n,t,d,m,a,mode,active,mask,_,low,meta,*_ = values
    if (magic!=MAGIC or active not in range(1,5) or mask!=(1<<active)-1 or mode&~7
            or bool(mode&4)!=(active>1) or d!=64 or m!=d+n*32 or a
            or m+t*16!=len(data) or low%4096 or meta%64 or not n or not t):
        raise ValueError("invalid header or section bounds")
    matrices = [TENSOR.unpack_from(data,m+16*i) for i in range(t)]
    for w,ms,r,k in matrices:
        if w%4096 or ms%8 or not r or r%16 or not k or k%256:
            raise ValueError("invalid weight tensor")
    descriptors = [Descriptor.read(WIRE.unpack_from(data,d+i*32)) for i in range(n)]
    generations = [0]*16
    known = {0,*(_block(name) for name in SRAM)}
    for i,c in enumerate(descriptors):
        op,sub = c.opcode,c.subop
        legal_subops = {0:(0,),1:(0,1),2:(0,1),3:(1,2,3,4),4:(0,),5:(0,1),6:(0,)}
        if op not in legal_subops or sub not in legal_subops[op] or c.epi&~63:
            raise ValueError("unsupported opcode or subop")
        if c.waits & ~sum(1<<k for k,g in enumerate(generations) if g):
            raise ValueError("forward dependency")
        if i and op not in (0,6) and c.waits != 1<<descriptors[i-1].prod:
            raise ValueError("missing serialized workspace dependency")
        if c.mask not in (0,mask) or active==3 and c.mask!=7 or c.prefix>active:
            raise ValueError("lane or prefix")
        if bool(c.prefix)!=bool(c.flags&COMMIT) or (c.flags&COMMIT and op not in (2,4,6)):
            raise ValueError("commit flag")
        if bool(c.flags&ZERO)!=(op==2 and sub==1):
            raise ValueError("cold-state flag")
        if any(x not in known for x in (c.src0,c.src1,c.dst)):
            raise ValueError("SRAM block outside fixed map")
        if c.aux not in (*range(25),NO_AUX):
            raise ValueError("auxiliary ID")
        if op in (1,5):
            if not c.mat0<t or matrices[c.mat0][2:]!=(c.n,c.k):
                raise ValueError("primary tensor shape")
        elif c.mat0!=NULL:
            raise ValueError("unreferenced matrix")
        if op==1 and sub==1:
            if not mode&1 or not c.flags&DUAL or not c.mat1<t or matrices[c.mat1][2:]!=(c.n,c.k):
                raise ValueError("dual tensor")
        elif c.flags&DUAL or (c.mat1!=NULL and not (op==5 and sub==1 and mode&2)):
            raise ValueError("unexpected matrix")
        if op==5 and sub==1 and (not mode&2 or c.mat1==NULL):
            raise ValueError("missing FP16 table handle")
        if c.flags&CHAIN and (op!=1 or i+1==n or descriptors[i+1].opcode!=1):
            raise ValueError("chain must target contiguous GEMV")
        if op not in (0,6):
            # Every live command is drained by its immediate successor before
            # new work is issued. A wrap therefore cannot overwrite a live slot.
            if i and c.prod==descriptors[i-1].prod and not c.waits&(1<<c.prod):
                raise ValueError("WAW")
            generations[c.prod] += 1
        if op==6 and i!=n-1:
            raise ValueError("early publication")
    if descriptors[-1].opcode!=6 or (n>1 and descriptors[-1].waits != 1<<descriptors[-2].prod):
        raise ValueError("missing terminal barrier dependency")
    p=descriptors[-1].prefix
    if any(c.prefix!=p for c in descriptors if c.opcode in (2,4)):
        raise ValueError("inconsistent state publication prefix")
    return h,descriptors,matrices


def main():
    p=argparse.ArgumentParser(description=__doc__)
    sub=p.add_subparsers(dest="command",required=True)
    e=sub.add_parser("emit")
    e.add_argument("manifest",type=Path)
    e.add_argument("output",type=Path)
    e.add_argument("--m",type=int,default=1)
    e.add_argument("--ctx",type=int,default=1)
    e.add_argument("--prefix",type=int)
    e.add_argument("--single-matrix",action="store_true")
    e.add_argument("--cold",action="store_true")
    e.add_argument("--fp16-handle",type=lambda x:int(x,0))
    d=sub.add_parser("disasm")
    d.add_argument("image",type=Path)
    args=p.parse_args()
    if args.command=="emit":
        data,meta=compile_program(json.loads(args.manifest.read_bytes()),dual=not args.single_matrix,
                                  m=args.m,ctx=args.ctx,prefix=args.prefix,cold=args.cold,
                                  fp16_handle=args.fp16_handle)
        args.output.write_bytes(data)
        args.output.with_suffix(".json").write_text(json.dumps(meta,indent=2)+"\n")
    else:
        h,c,t=unpack_program(args.image.read_bytes())
        print(json.dumps({"header":h,"op_counts":Counter(x.opcode for x in c),
                          "descriptors":[asdict(x) for x in c],"tensors":t},indent=2))


if __name__=="__main__":
    main()
