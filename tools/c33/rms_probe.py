"""A13/P2C integrated RMS register and input-line probe for the C32 mismatch."""
from collections import Counter
import argparse
from pathlib import Path

import numpy as np

from firmware.gen2_npc.build import link_text
from tools.c27.waits import Access, Command, encode_firmware
from tools.c28.plan import make_image
from tools.c30.schedule import transfer
from tools.c31.layers import ROOT
from tools.c32.g64_tile import B3, VC
from tools.c33.quant_case import DDR, OUTPUT, fixture, vc_descriptor
from tools.vc_asm import assemble

LABELS = ("sum", "inv_n", "mean", "eps", "mean_eps", "inv_rms",
          "dot_rows", "hidden_rows", "gamma_rows", "normed")


def make(c32, c31, obj, out):
    case = c32 / "g64-full-qkv"
    init = (case / "ddr_init.bin").read_bytes()[:0x6000]
    slot = 4096
    local = VC-B3
    hidden = np.frombuffer(init[local:local+slot], "<f4")
    gamma = np.frombuffer(init[local+slot:local+2*slot], "<f4")
    inv = np.frombuffer(init[local+4*slot:local+4*slot+4], "<f4")[0]
    eps = np.frombuffer(init[local+3*slot:local+3*slot+4], "<f4")[0]
    dots = (hidden*hidden).reshape(64, 16)
    while dots.shape[1] > 1:
        dots = dots[:, ::2]+dots[:, 1::2]
    dot = dots.ravel()
    total = np.float32(0)
    for x in dot:
        total = np.float32(total+x)
    mean = np.float32(total*inv)
    normed = (c31 / "layer-stages/l0-rms/vc-oracle-slot2.bin").read_bytes()
    # Only the RSQRT result needs the frozen C99 nonlinear reference.
    # The requested C99 binary32 result bits for this frozen input
    # are obtained from the capture frontend when constructing the case.
    extra = out.parent / "rms-inv.f32"
    inv_rms = np.fromfile(extra, "<f4")[0]

    code = (ROOT / "tools/c31/rms.vcs").read_text()
    code = code.replace("EXEC s1 v0 v0 v0 9 0 0",
                        "STORE v0 12\nEXEC s1 v0 v0 v0 9 0 0\nSTORE s1 11")
    code = code.replace("AGAIN\nLOAD s1 4", "AGAIN\nSTORE s0 5\nLOAD s1 4\nSTORE s1 6")
    code = code.replace("LOAD s1 3", "STORE s0 7\nLOAD s1 3\nSTORE s1 8")
    code = code.replace("EXEC s0 s0 v0 v0 6 1 0", "STORE s0 9\nEXEC s0 s0 v0 v0 6 1 0\nSTORE s0 10")
    code = code.replace("LOAD v1 1", "LOAD v1 1\nSTORE v1 13")
    micro, _ = assemble(code)
    ld = transfer("inputs", 0, DDR, B3, len(init))
    desc = vc_descriptor(0, 64, VC, 6)
    use = (Access("sram", B3, len(init)), Access("sram", VC+2*slot, 12*slot, True))
    commands = [ld.cmd, Command("rms-register-trace", 4, use)]
    descs = [ld.descriptor, desc]

    def scalar(values):
        return b"".join(x.tobytes().ljust(64, b"\0") for x in values)

    parts = [scalar([x]) for x in (total, inv, mean, eps, np.float32(mean+eps), inv_rms)]
    parts += [scalar(dot), hidden.tobytes(), gamma.tobytes(), normed]
    slots = [5, 6, 7, 8, 9, 10, 11, 12, 13, 2]
    cursor = OUTPUT
    for j, data in enumerate(parts):
        wr = transfer(f"output-{j}", 2, DDR+cursor, VC+slots[j]*slot, len(data))
        commands.append(wr.cmd)
        descs.append(wr.descriptor)
        cursor += len(data)
    image = make_image(link_text(obj), encode_firmware(commands, descs))
    fixture(out, image, micro, init, b"".join(parts),
            Counter(c.queue for c in commands), parts=dict(zip(LABELS, map(len, parts))))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("c32", "c31", "obj", "out"):
        p.add_argument(name, type=Path)
    make(**vars(p.parse_args()))


if __name__ == "__main__":
    main()
