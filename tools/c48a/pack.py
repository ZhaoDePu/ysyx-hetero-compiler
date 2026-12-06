"""Gather exact C26/C42 W4+zp draft weights into Gen3 SoA images."""
import argparse
from collections import Counter
from hashlib import sha256
import json
import mmap
from pathlib import Path

import numpy as np

from tools.c23_qwen15b import CALIBRATION
from tools.c30.pack import record_chunk
from tools.c42.tokenizer import Tokenizer
from tools.c42.wimage import HEAD, align_length, compact

WIDTHS = (8192, 16384, 32768, 248320)
EOS = {248044, 248046}
CAL_SOURCES = ("tools/c26/reference.py", "tools/c26/ledger.py", "runtime/p22_contract/p22_vc.c")


def rankings(tokenizer):
    corpus = list(CALIBRATION) + [Path(p).read_text(encoding="utf-8") for p in CAL_SOURCES]
    counts = Counter(t for doc in corpus for t in tokenizer.plain(doc))
    ordered = sorted(set(tokenizer.tokens.values()) - EOS, key=lambda i: (-counts[i], i))
    return sorted(EOS) + ordered, {
        "method": "C23 multilingual calibration plus C27 frozen source corpus",
        "corpus_sha256": sha256("\0".join(corpus).encode()).hexdigest(),
        "calibration_tokens": sum(counts.values()), "unique": len(counts), "sources": CAL_SOURCES,
        "rank": "count descending, then official BPE id", "forced_ids": sorted(EOS),
    }


def images(c26, image, source, destination):
    destination.mkdir()
    tok = Tokenizer(source / "tokenizer.json")
    try:
        ranking, policy = rankings(tok)
    finally:
        tok.close()
    ref = json.loads((image / "wimage.json").read_text())
    old = json.loads(c26.with_suffix(".json").read_text())
    layer = {n: r for n, r in ref["matrices"].items() if n.startswith("mtp.")}
    aux = {n: r for n, r in ref["aux"].items() if n.startswith("mtp.")}
    body = {}
    with ((image / "w4.bin").open("rb") as w, (image / "scale-zp.bin").open("rb") as m,
          (image / "aux.bin").open("rb") as a, (destination / "body.w4").open("wb") as bw,
          (destination / "body.meta").open("wb") as bm, (destination / "body.aux").open("wb") as ba):
        for n, r in layer.items():
            q = dict(r)
            for src, dst, off, size in ((w, bw, "weight_offset", "weight_span_bytes"),
                                        (m, bm, "meta_offset", "metadata_bytes")):
                src.seek(r[off])
                q[off] = dst.tell()
                dst.write(src.read(r[size]))
            body[n] = q
        for n, r in aux.items():
            a.seek(r["offset"])
            at = ba.tell()
            ba.write(a.read(r["bytes"]))
            ba.write(bytes(align_length(ba.tell(), 64)))
            body[n] = dict(r, offset=at)
    heads = {}
    r = old["matrices"][HEAD]
    n, k, g = r["rows"], r["columns"], r["group"]
    if n != WIDTHS[-1] or g != 64 or old["format"] != 1:
        raise ValueError("expected tied W4 G64 head")
    with c26.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as bank:
        w = np.ndarray((k//g,n,g//2), "u1", bank, r["packed"])
        scale = np.ndarray((k//g,n), "<u2", bank, r["scale"])
        zero = np.ndarray((k//g,n), "u1", bank, r["zero"])
        for count in WIDTHS:
            sub = destination / str(count)
            sub.mkdir()
            ids = np.asarray(sorted(ranking[:count]) if count != n else range(n), dtype="<u4")
            if count != n:
                ids.tofile(sub / "global-id.u32")
                with (sub / "head.w4").open("wb") as sw, (sub / "head.meta").open("wb") as sm:
                    for start in range(0, count, 2048):
                        tile = ids[start:start+2048]
                        native = record_chunk(w[:,tile], scale[:,tile], zero[:,tile], g)
                        payload, metadata = compact(native, len(tile), k)
                        sw.write(payload.tobytes())
                        sm.write(metadata.tobytes())
            else:
                # The full head is already present at the C42 offsets. Reuse it.
                (sub / "reuse-c42.json").write_text(json.dumps(ref["matrices"][HEAD])+"\n")
            heads[count] = {"n": count, "k": k, "head_bytes": count * k//64 * 552//16,
                            "global_id_sha256": sha256(ids.tobytes()).hexdigest()}
        del w, scale, zero
    sizes = {f.name:f.stat().st_size for f in (destination / x for x in ("body.w4","body.meta","body.aux"))}
    for count in WIDTHS[:-1]:
        sub = destination / str(count)
        assert sum((sub / name).stat().st_size for name in ("head.w4","head.meta")) == heads[count]["head_bytes"]
    ledger = {"origin": ref["checkpoint_source_sha256"], "wimage_files": ref["files"],
              "selection": policy, "body_files": sizes, "body": body, "heads": heads}
    (destination / "image.json").write_text(json.dumps(ledger,indent=2)+"\n")
    return ledger


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for n in ("source","c26","image","out"):
        p.add_argument("--"+n, type=Path,required=True)
    a = p.parse_args()
    b = images(a.c26,a.image,a.source,a.out)
    print(json.dumps({"body":b["body_files"],"heads":b["heads"]},indent=2))
