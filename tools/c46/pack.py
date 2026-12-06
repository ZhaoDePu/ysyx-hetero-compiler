"""Build context-specific Gen3 v3.2 auxiliary images and check exact DDR spans."""
import argparse
import hashlib
import json
from pathlib import Path

from tools.c44.aux_dir import AUX_HEAD, ENTRY, KV_RECORD, align, make

BANKS = {"0.8B": (0x40000000, 512 << 20), "2B": (0x800000000, 1536 << 20)}
CTX = (128, 512, 1024, 2048)


def run(model, source, wimage, out):
    base, capacity = BANKS[model]
    config = json.loads((source/"config.json").read_bytes())
    manifest = json.loads((wimage/"wimage.json").read_bytes())
    raw = (wimage/"aux.bin").read_bytes()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    weight_sizes = [(name, (wimage/name).stat().st_size) for name in ("w4.bin", "scale-zp.bin")]
    for ctx in CTX:
        blob, info = make(config, manifest, raw, ctx)
        offsets = [ENTRY.unpack_from(blob, (i+1)*64)[9] for i in range(3, 24, 4)]
        assert AUX_HEAD.unpack_from(blob)[10] == ctx
        assert offsets == [i*ctx*KV_RECORD for i in range(6)]
        file = out/f"aux-{model}-ctx{ctx}.bin"
        file.write_bytes(blob)
        sizes = [*weight_sizes, ("aux", len(blob)),
                 *(("state"+str(i), info["state_bank_bytes"]) for i in range(2)),
                 *(("kv"+str(i), info["kv_bank_bytes"]) for i in range(2))]
        regions, cursor = [], 0
        for name, length in sizes:
            cursor = align(cursor,4096)
            regions.append({"name":name,"base":hex(base+cursor),"offset":cursor,"bytes":length})
            cursor += length
        assert cursor <= capacity and all(a["offset"]+a["bytes"] <= b["offset"]
                                          for a,b in zip(regions,regions[1:]))
        rows.append({"model":model,"context":ctx,"pool_bytes":cursor,"capacity":capacity,
                     "margin_bytes":capacity-cursor,"kv_pair_bytes":2*info["kv_bank_bytes"],
                     "kv_layer_offsets":offsets,"aux_sha256":hashlib.sha256(blob).hexdigest(),"regions":regions})
    (out/"pool-layout.json").write_text(json.dumps(rows,indent=2)+"\n",encoding="utf-8")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("model", choices=BANKS)
    for f in ("source","wimage","out"):
        p.add_argument(f,type=Path)
    a=p.parse_args()
    run(a.model,a.source,a.wimage,a.out)
