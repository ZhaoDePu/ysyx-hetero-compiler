"""Lower a C28 64-byte VQ record sequence to a loadable C29 NPC image."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile

from tools.c28.plan import make_image, write_image
from tools.c29.npc_bench import assemble
from tools.c29.npc_hot import RECORD, compile_hot


def emit(input_path, out, width, before, after):
    raw = input_path.read_bytes()
    if len(raw) % RECORD.size:
        raise ValueError("input must consist of whole 64-byte VQ records")
    records = [raw[i:i+RECORD.size] for i in range(0,len(raw),RECORD.size)]
    if not 0<=before+after<=len(records) or min(before,after,width)<0:
        raise ValueError("invalid hot template geometry")
    if not width and (before or after):
        raise ValueError("static prefix/suffix is only available for hot code")
    out.mkdir()
    with tempfile.TemporaryDirectory() as scratch:
        obj = Path(scratch)/"firmware.o"
        if width:
            # The hot image always drains all queues on exit. Any explicit
            # ordinary VQ FENCE within the input remains a generic-only case.
            body_end = len(records)-after
            hot = compile_hot(records[before:body_end],width,
                              before=records[:before],after=records[body_end:])
            asm = out/"npc.S"
            asm.write_text(hot.asm)
            code = assemble(asm,obj)
            image = code.ljust(((len(code)+63)//64)*64,b"\0")
            details = {"loop_instructions":hot.loop_instructions, "loop_pushes":hot.loop_pushes,
                       "repetitions":hot.repetitions, "prefix_pushes":before, "suffix_pushes":after}
        else:
            asm = Path(__file__).with_name("npc_generic.S")
            code = assemble(asm,obj)
            image = make_image(code,raw)
            details = {"max_generic_push_instructions":32}
    write_image(out,image)
    (out/"npc-manifest.json").write_text(json.dumps(dict(
        details, mode="hot" if width else "generic", source_records=len(records),
        load_bytes=len(image), elf_is_rv32e=True, code_bytes=len(code),
        npc_sha256=hashlib.sha256(image).hexdigest(), input_sha256=hashlib.sha256(raw).hexdigest()
    ),indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("records",type=Path)
    p.add_argument("out",type=Path)
    p.add_argument("--hot-width",type=int,default=0)
    p.add_argument("--prefix",type=int,default=0)
    p.add_argument("--suffix",type=int,default=0)
    a=p.parse_args()
    emit(a.records,a.out,a.hot_width,a.prefix,a.suffix)
