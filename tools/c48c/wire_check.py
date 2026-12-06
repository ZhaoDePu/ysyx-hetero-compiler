"""Pass the shipping CLI's actual mock transcript through the installed Web parser."""
import importlib.util
from pathlib import Path
import sys


def check(server, folder):
    sys.path.insert(0,str(server.parent))
    spec=importlib.util.spec_from_file_location("valence_web_c48c_check",server)
    module=importlib.util.module_from_spec(spec)
    sys.modules[spec.name]=module
    spec.loader.exec_module(module)
    paths=list(folder.glob("*.wire"))
    assert len(paths)==24
    counts={"official":0,"legacy":0}
    for path in paths:
        _,ctx,m=path.stem.split("-")
        data=path.read_bytes()
        whole=list(module.WireParser("c48c").feed(data,final=True))
        stream=module.WireParser("c48c")
        chunks=[item for value in data for item in stream.feed(bytes([value]))]
        chunks.extend(stream.feed(b"",final=True))
        for key in ("perf","counters","gen3"):
            expected=[v for k,v in whole if k==key]
            assert len(expected)==3 and expected==[v for k,v in chunks if k==key],(path,key)
        telemetry=[x for kind,x in chunks if kind=="gen3"]
        assert all(x["ctx"]==int(ctx) for x in telemetry)
        if m=="2":
            assert all(x["mtp_draft"]=="mtp" and x["mtp_replays"]==0 and x["prefill_chunk"]==2
                       for x in telemetry), (path,telemetry)
            counts["official"]+=len(telemetry)
        else:
            counts["legacy"]+=len(telemetry)
    print(f"PASS WireParser byte stream: {len(paths)} transcripts, {counts}")


if __name__=="__main__":
    check(Path(sys.argv[1]),Path(sys.argv[2]))
