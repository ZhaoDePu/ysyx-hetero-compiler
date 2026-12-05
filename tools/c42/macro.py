"""Semantic Gen3 schedule and explicitly provisional 32-byte transport."""
from argparse import ArgumentParser
from collections import Counter
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import struct

from .wimage import HEAD

OPCODES = ("GEMV_MACRO", "DNE_MACRO", "LM_HEAD_TOPK", "VOP_VLOOP",
           "GQA_MACRO", "BARRIER")
ACTIVATION_LAYOUT = {
    "hidden": (0x4000, 0x10000),
    "norm_a8": (0x10000, 0x20000),
    "projection_outputs": (0x20000, 0x60000),
    "ffn": (0x60000, 0xc0000),
    "staged_gqa": (0xc0000, 0x140000),
    "stream_scratch": (0x140000, 0x200000),
}
NULL = (1 << 32) - 1
RECORD = struct.Struct("<HHHHIIIIII")
HEADER = struct.Struct("<8s14I")


@dataclass(frozen=True)
class Macro:
    op: str
    name: str
    layer: int
    n: int
    k: int
    matrix: tuple[str, ...]
    epilogue_mask: int
    waits: tuple[int, ...]
    slot: int
    m: int


def program(wimage, m=1, pair=True):
    if m not in (1, 2, 3, 4):
        raise ValueError("supports M=1..4")
    cmds = []
    mats = wimage["matrices"]
    hidden = mats[HEAD]["k"]

    def emit(op, name, layer, *matrix, ep=0, shape=None):
        if matrix:
            n, k = mats[matrix[0]]["n"], mats[matrix[0]]["k"]
            if any((mats[x]["n"], mats[x]["k"]) != (n, k) for x in matrix):
                raise ValueError("paired GEMV requires equal geometry")
        else:
            n, k = shape or (hidden, 0)
        index = len(cmds)
        cmds.append(Macro(op, name, layer, n, k, matrix, ep,
                          ((index - 1) % 16,) if index else (), index % 16, m))

    for layer in range(24):
        base = f"model.language_model.layers.{layer}."
        is_dn = layer % 4 != 3

        def gemv(name, projection, ep=0):
            emit("GEMV_MACRO", name, layer, base + projection + ".weight", ep=ep)

        emit("VOP_VLOOP", "input_rms_quant", layer, ep=4)
        if is_dn:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a"):
                gemv(proj, "linear_attn." + proj)
            emit("VOP_VLOOP", "conv_silu_l2_alpha_beta", layer)
            emit("DNE_MACRO", "dne_state_prefix", layer, shape=(16, 128))
            emit("VOP_VLOOP", "gated_rms_quant", layer, ep=4)
            gemv("attention_out", "linear_attn.out_proj", ep=3)
        else:
            for proj in ("q_proj", "k_proj", "v_proj"):
                gemv(proj, "self_attn." + proj)
            emit("VOP_VLOOP", "qk_norm", layer)
            emit("GQA_MACRO", "rope_kv8_gqa_gate_quant", layer, ep=20)
            gemv("attention_out", "self_attn.o_proj", ep=3)
        emit("VOP_VLOOP", "post_rms_quant", layer, ep=4)
        if pair:
            emit("GEMV_MACRO", "gate_up_swiglu_quant", layer,
                 base + "mlp.gate_proj.weight", base + "mlp.up_proj.weight", ep=12)
        else:
            gemv("gate", "mlp.gate_proj")
            gemv("up_swiglu_quant", "mlp.up_proj", ep=12)
        gemv("down_residual", "mlp.down_proj", ep=1)
    emit("VOP_VLOOP", "final_rms_quant", 24, ep=4)
    emit("LM_HEAD_TOPK", "tied_vocab_top1", 24, HEAD, ep=32)
    emit("BARRIER", "commit_prefix_and_publish", 24)
    validate(cmds, mats)
    return cmds


def validate(cmds, mats):
    if not cmds or cmds[-1].op != "BARRIER":
        raise ValueError("missing completion barrier")
    pending = {}
    visited = []
    for index, c in enumerate(cmds):
        if not (c.op in OPCODES and 0 <= c.slot < 16 and 0 <= c.layer <= 24
                and c.m in (1, 2, 3, 4) and 0 <= c.epilogue_mask < 64):
            raise ValueError("schema or capability violation")
        if len(set(c.waits)) != len(c.waits):
            raise ValueError("duplicate wait")
        parents = []
        for slot in c.waits:
            if slot not in pending:
                raise ValueError("unbound dependency or forward reference")
            parents.append(pending.pop(slot))
        if parents != ([index - 1] if index else []):
            raise ValueError("prototype requires ordered state dependencies")
        if c.slot in pending:
            raise ValueError("producer overwrites live dependency slot")
        pending[c.slot] = index
        for key in c.matrix:
            if key not in mats:
                raise ValueError("unknown W-image tensor")
            visited.append(key)
    if Counter(visited) != Counter(key for key in mats if not key.startswith("mtp.")):
        raise ValueError("missing or repeated target projection")
    previous_end = 0x4000
    for begin, end in ACTIVATION_LAYOUT.values():
        if begin < previous_end or begin % 64 or end % 64 or not begin < end <= 0x200000:
            raise ValueError("invalid SRAM reservation")
        previous_end = end


def emit_proposal(cmds, wimage, contract):
    """Versioned C42 transport. It is deliberately incompatible with hardware MMIO."""
    if contract != "c42-proposal":
        raise ValueError("ABI-final opcode and field positions are unpublished")
    mats = wimage["matrices"]
    validate(cmds, mats)
    keys = list(mats)
    key_id = {key: index for index, key in enumerate(keys)}
    entry_id = {name: index + 1 for index, name in enumerate(sorted({c.name for c in cmds}))}
    records = bytearray()
    for c in cmds:
        ids = [key_id[key] for key in c.matrix]
        ids += [NULL] * (2 - len(ids))
        op_entry = (entry_id[c.name] << 8) | (OPCODES.index(c.op) + 1)
        records += RECORD.pack(op_entry, c.layer,
                               sum(1 << j for j in c.waits), c.slot,
                               c.m, c.epilogue_mask, c.n, c.k, *ids)
    # The image holds plan data and tensor pointers. NPC code and the external
    # entry table have separate budgets until the final ABI lands.
    table = bytearray()
    for record in mats.values():
        table += struct.pack("<4I", record["weight_offset"], record["meta_offset"],
                             record["n"], record["k"])
    pointer_at = HEADER.size + len(records)
    tcm = HEADER.pack(b"C42MACR1", 1, len(cmds), RECORD.size, len(mats), pointer_at,
                      len(entry_id), len(table), 0, 0, 0, 0, 0, 0, 0) + records + table
    if len(tcm) > 16384:
        raise ValueError("TCM data image exceeds capacity")
    return bytes(tcm), dict(entries=entry_id, matrix_order=keys,
                            header_bytes=HEADER.size, record_bytes=len(records),
                            tensor_table_bytes=len(table), tcm_plan_bytes=len(tcm),
                            tcm_unallocated_bytes=16384-len(tcm))


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("wimage", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--wire", choices=("c42-proposal", "abi-final"))
    args = p.parse_args()
    wimage = json.loads(args.wimage.read_bytes())
    result = {"wire": "semantic only", "programs": {}, "sram_reservations": ACTIVATION_LAYOUT}
    for m in (1, 2, 3, 4):
        cmds = program(wimage, m)
        metadata = {
            "macros": len(cmds),
            "split_gate_up_macros": len(program(wimage, m, pair=False)),
            "opcodes": Counter(c.op for c in cmds),
            "commands": [asdict(c) for c in cmds],
        }
        if args.wire:
            image, info = emit_proposal(cmds, wimage, args.wire)
            args.output.mkdir(exist_ok=True)
            (args.output / f"m{m}.proposal.bin").write_bytes(image)
            metadata.update(info)
            result["wire"] = "C42 transport proposal; not RTL wire ABI"
        result["programs"][m] = metadata
    args.output.mkdir(exist_ok=True)
    (args.output / "macro.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
