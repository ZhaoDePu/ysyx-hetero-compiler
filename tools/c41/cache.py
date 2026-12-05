"""Fit six private decoded-KV views beside the existing native cache."""
import json
from pathlib import Path
import struct

from tools.c36.pool import LOW_LIMIT

MIB = 1 << 20
VIEWS = 6 * 4 * 128 * 1024


def enable(case: Path):
    path = case/"case.json"
    data = json.loads(path.read_bytes())
    if not data.get("context_ready") or data.get("cached_history"):
        raise ValueError("a fresh context-enabled C40 plan is required")
    scratch, hidden, peak = (data[k] for k in ("scratch", "second_hidden", "pool_bytes"))
    if hidden != scratch+4*MIB or data.get("context_capacity")!=128:
        raise ValueError("unexpected context arena")
    if hidden-peak not in (-4096,-8192):
        raise ValueError("invalid second hidden slot")
    new_hidden = scratch+3*MIB+VIEWS
    new_peak = new_hidden+(peak-hidden)
    if new_peak > (LOW_LIMIT if peak-hidden==4096 else 1280*MIB):
        raise ValueError("decoded history makes the model exceed its pool limit")
    board = bytearray((case/"board.bin").read_bytes())
    if struct.unpack_from("<I",board,16)!=(hidden,) or struct.unpack_from("<I",board,4)!=(peak,):
        raise ValueError("board metadata differs from case layout")
    struct.pack_into("<I",board,4,new_peak)
    struct.pack_into("<I",board,16,new_hidden)
    data.update(cached_history=True, history_view=scratch+3*MIB,
                history_view_bytes=VIEWS, second_hidden=new_hidden,pool_bytes=new_peak)
    (case/"board.bin").write_bytes(board)
    path.write_text(json.dumps(data,indent=2)+"\n")
