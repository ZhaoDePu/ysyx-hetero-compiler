"""Decode Qwen byte-level BPE token IDs from valence_gen2_e2e JSON lines."""
import argparse
import json
from pathlib import Path


def decode(tokenizer, records):
    codec=json.loads(tokenizer.read_text(encoding="utf-8"))
    vocab={v:k for k,v in codec["model"]["vocab"].items()}
    extras={t["id"]:t for t in codec["added_tokens"]}
    direct=list(range(33,127))+list(range(161,173))+list(range(174,256))
    rest=sorted(set(range(256))-set(direct))
    order=direct+list(range(256,256+len(rest)))
    byte={chr(c):b for c,b in zip(order,direct+rest)}
    ids=[]
    for line in records.read_text(encoding="utf-8").splitlines():
        if not line.startswith("{"):
            continue
        row=json.loads(line)
        if row.get("event")=="commit":
            ids.append(row["token"])
    if not ids:
        raise ValueError("no committed tokens in the JSONL input")
    out=bytearray()
    for token in ids:
        if token in extras:
            if not extras[token].get("special"):
                out.extend(extras[token]["content"].encode("utf-8"))
        else:
            out.extend(byte[c] for c in vocab[token])
    return out.decode("utf-8",errors="replace")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tokenizer",type=Path)
    parser.add_argument("records",type=Path)
    a=parser.parse_args()
    print(decode(a.tokenizer,a.records))
