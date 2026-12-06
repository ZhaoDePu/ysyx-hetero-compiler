"""Read compiler CLI transcripts through the installed Web app's WireParser."""
import argparse
import importlib.util
from pathlib import Path
import sys


def check(server, folder):
    sys.path.insert(0,str(server.parent))
    spec=importlib.util.spec_from_file_location("valence_web_c48b_check",server)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    files=list(folder.glob("*.wire"))
    assert len(files)==24
    for path in files:
        model,ctx,m=path.stem.split("-")
        data=path.read_bytes()
        batch=module.WireParser("c48b")
        expected=list(batch.feed(data,final=True))
        stream=module.WireParser("c48b")
        chunks=[item for x in data for item in stream.feed(bytes([x]))]
        chunks.extend(stream.feed(b"",final=True))
        for kind in ("perf","counters","gen3"):
            first=[x for k,x in expected if k==kind]
            assert len(first)==3 and first==[x for k,x in chunks if k==kind],(path,kind)
        lines=[x for k,x in chunks if k=="gen3"]
        assert all(x["ctx"]==int(ctx) for x in lines),(path,lines)
        sample = next(raw for raw in data.splitlines() if raw.startswith(b"gen3 perf "))
        if int(m)>1:
            # Future official backend prints the already reserved mtp value.
            sample = sample.replace(b"mtp_draft=ngram", b"mtp_draft=mtp")
            assert b"mtp_draft=mtp" in sample
            p=module.WireParser("c48b")
            results=[x for t in sample+b"\n" for x in p.feed(bytes([t]))]
            assert len(results)==1 and results[0][0]=="gen3",(path,results)
    print("PASS installed WireParser: 24 transcripts, 72 telemetry triples, 16 MTP suffix probes")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("server",type=Path)
    p.add_argument("folder",type=Path)
    a=p.parse_args()
    check(a.server,a.folder)
