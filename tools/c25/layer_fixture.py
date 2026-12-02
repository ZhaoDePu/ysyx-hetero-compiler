"""True Layer 0 expected output and verify/restore comparisons for KV8 positions."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import numpy as np

from tools.c25.speculative import PackedDraft


def run(lib,model,tokens):
    worker=PackedDraft(lib,model)
    probe=worker.lib.q15_probe_layer0
    enable=worker.lib.q15_probe_enable
    probe.argtypes=[ct.c_void_p,ct.c_void_p,ct.c_void_p]
    enable.argtypes=[ct.c_void_p]
    if enable(worker.state):
        raise ValueError("cannot enable Layer 0 capture")
    def capture(token):
        worker.step(token,False)
        x=np.empty(1536,dtype="<i4")
        y=np.empty(528,dtype=np.uint8)
        if probe(worker.state,x.ctypes.data,y.ctypes.data):
            raise ValueError("capture failure")
        return x.tobytes()+y.tobytes()
    prefix=list(tokens[:4])
    suffix=list(tokens[4:8])
    alternate=list(tokens[8:12])
    plain=[capture(t) for t in prefix]
    tentative=[capture(t) for t in suffix]
    for j in range(5):
        worker.lib.q15_reset(worker.state)
        assert [capture(t) for t in prefix]==plain
        assert [capture(t) for t in suffix]==tentative
        assert not worker.rewind(worker.state,len(prefix)+j)
        after=[capture(t) for t in alternate]
        worker.lib.q15_reset(worker.state)
        replay=[capture(t) for t in prefix+suffix[:j]+alternate]
        assert after==replay[-len(alternate):]
    worker.lib.q15_close(worker.state)
    return b"".join(plain+tentative)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ("library","model","prompts","output"):
        p.add_argument(k,type=Path)
    p.add_argument("--expected",type=Path)
    a=p.parse_args()
    contents=json.loads(a.prompts.read_text())
    tokens=(contents[0]["ids"] if isinstance(contents,list) else contents["tokens"])
    blob=run(a.library,a.model,tokens)
    if a.expected is not None and a.expected.read_bytes()!=blob:
        raise ValueError("Layer 0 differed from golden")
    a.output.write_bytes(blob)
    a.output.with_suffix(".json").write_text(json.dumps(dict(hidden_bytes=6144,kv_bytes=528,
        record_count=8,verified_prefixes=list(range(5)),tokens=tokens[:12]),indent=2)+"\n")
    print("real Layer 0, 8 hidden+KV records, all 5 accepted prefixes byte-identical")


if __name__=="__main__":
    main()
