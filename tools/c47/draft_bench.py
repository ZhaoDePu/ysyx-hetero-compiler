"""Time the official MTP block and tied full-vocabulary head on the host."""
import argparse
import json
from pathlib import Path
import statistics
import time

from tools.c26.reference import PREFIX, State, Weight
from tools.c32.model import Wave2, AuditedDense


def bench(source, pack, native, wave):
    weight = Weight(source)
    block = {k: {"shape": weight.tensor(k).shape, "bytes": weight.tensor(k).nbytes}
             for k in weight.index if k.startswith("mtp.")}
    head = weight.tensor(PREFIX+"embed_tokens.weight")
    model = Wave2(AuditedDense(source, pack, native), wave)
    state = State()
    h, _ = model.step(248045, state)
    times = {"block_only_ms": [], "full_head_ms": []}
    for _ in range(8):
        for key, output in (("block_only_ms",False), ("full_head_ms",True)):
            trial = State()
            t = time.perf_counter()
            model.draft(198,h,trial,output)
            times[key].append((time.perf_counter()-t)*1000)
    return {"tensor_shapes":block,"block_checkpoint_bytes":sum(t["bytes"] for t in block.values()),
            "head_checkpoint_bytes":head.nbytes,"head_shape":head.shape,
            "head_w4_g64_bytes":head.size//2+head.size//64*5//2,
            "block_projection_w4_g64_bytes":sum(t["shape"][0]*t["shape"][1]*69//128
                    for t in block.values() if len(t["shape"])==2),
            "timed":times,"median":{k:statistics.median(v) for k,v in times.items()}}


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","pack","native","wave","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(bench(a.source,a.pack,a.native,a.wave),indent=2))
