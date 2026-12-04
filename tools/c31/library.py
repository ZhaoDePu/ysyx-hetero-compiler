
"""Link independently validated VC routines under the Gen2.1 2 KiB limit."""
import argparse
import hashlib
import json
from pathlib import Path

from tools.c31.layers import HERE, ROOT
from tools.vc_asm import assemble


def build(sources):
    payload=bytearray()
    entries={}
    for source in sources:
        blob,symbols=assemble(source.read_text())
        for name,pc in symbols.items():
            if name in entries:
                raise ValueError(f"duplicate VC entry {name}")
            entries[name]=len(payload)//4+pc
        payload.extend(blob)
    if len(payload)>2048:
        raise ValueError("2 KiB VC microcode RAM overflow")
    return payload,entries


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("out",type=Path)
    a=p.parse_args()
    sources=(ROOT/"firmware/gen2_npc/vc_wave2b.vcs",ROOT/"tools/c26/q35_vc.vcs",
             HERE/"rms.vcs",HERE/"q16.vcs")
    blob,entries=build(sources)
    a.out.mkdir(parents=True,exist_ok=True)
    (a.out/"vc-gen21-c31.bin").write_bytes(blob)
    info=dict(bytes=len(blob),limit=2048,entries_word_address=entries,sha256=hashlib.sha256(blob).hexdigest(),
              source=[str(x.relative_to(ROOT)) for x in sources])
    (a.out/"vc-gen21-c31.json").write_text(json.dumps(info,indent=2)+"\n")
    print(json.dumps(info))


if __name__=="__main__":
    main()
