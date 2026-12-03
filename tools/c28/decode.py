"""Single-Tile Qwen3.5 decode plan, traffic ledger, and host commit reference."""
import argparse
from collections import Counter
from dataclasses import dataclass
import json
import math
from pathlib import Path

from tools.c26.ledger import tc_projection
from tools.c27.tma_model import costs, draft_cost, stat_inputs, wall

VOCAB = 248320
TOP_WINDOW = 65536
CONV_BYTES = 6144 * 3 * 4
DN_ROWS = 16 * 128
DN_ROW_BYTES = 128 * 4
KV_BYTES = 1088
POOL_BYTES = 1536 * 2**20
WORK_BYTES = 128 * 2**20
BODY = "model.language_model."
HEAD = BODY + "embed_tokens.weight"
QUEUE_NAMES = ("LD0", "LD1", "ST", "TC", "VC", "SC", "NET")
LINEAR = (
    "linear_attn.in_proj_a", "linear_attn.in_proj_b", "linear_attn.in_proj_qkv",
    "linear_attn.in_proj_z", "linear_attn.out_proj")
ATTN = ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj")
MLP = ("mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")
TCM_RECORDS = (16384 - 1024 - 128) // 64
LIMITATIONS = (
    "Wave4 a12_tc_job.sv uses first_group=last_group=1 and slot=0; the frozen full-Tile adapter emits one group's results and needs a validated cross-group reduction/packing program.",
    "The compact C26 weight image is row/group packed and not a native TC B-panel layout. The bring-up samples reblock weights (C25 stage_tile.py); steady-state direct-ingest or packing overhead is unresolved.",
    "Wave4 a12_npc_tcm.sv exposes template reads only below 0x4000, private stack and VQ MMIO. Arbitrary VC SRAM result reads and host publication are not NPC instructions.",
    "firmware/gen2_npc/npc.S runs static record ranges and a host-selected prefix. A dynamic model layer loop and MTP acceptance path are absent from the frozen image.",
    "VC has 16-bit local TopK IDs. Cross-window score/ID and last-B/IRQ transaction are verified as host reference contracts. There is no autonomous ON_BOARD_FULL_DECODE certificate.")


def align64(size):
    return (size + 63) & ~63


def divide(size, block):
    return (size + block - 1) // block


class Top1:
    """Merge each VC window's FP32 score and uint16 local candidate."""
    windows = tuple((lo, min(lo + TOP_WINDOW, VOCAB)) for lo in range(0, VOCAB, TOP_WINDOW))

    def __init__(self):
        self.seen = set()
        self.winner = None

    def offer(self, window, local_id, score):
        if not 0 <= window < len(self.windows) or window in self.seen:
            raise ValueError("unknown or duplicate Top1 window")
        start, end = self.windows[window]
        if not 0 <= local_id < end - start:
            raise ValueError("Top1 index exceeds its window")
        self.seen.add(window)
        key = (score, -(start + local_id))
        if not math.isnan(score) and (self.winner is None or key > self.winner):
            self.winner = key

    def result(self):
        if len(self.seen) != len(self.windows) or self.winner is None:
            raise ValueError("Top1 window result incomplete")
        score, index = self.winner
        return -index, score


@dataclass(frozen=True)
class Visible:
    generation: int
    dn_page: int
    conv_page: int
    kv_tail: int
    draft_tail: int | None


class Publication:
    """Publish one immutable state only after all expected stores and success IRQ."""
    def __init__(self, old, epoch, steps, store_tickets, *, draft_advance=None):
        if epoch <= old.generation or steps <= 0 or not store_tickets or min(store_tickets) < 1:
            raise ValueError("invalid transaction identity")
        if draft_advance is not None and (old.draft_tail is None or not 0 <= draft_advance <= steps):
            raise ValueError("invalid draft repair size")
        self.old = old
        self.epoch = epoch
        self.steps = steps
        self.draft_advance = draft_advance
        self.pending = set(store_tickets)
        self.irq = None
        self.closed = False

    def check(self, epoch):
        if self.closed or epoch != self.epoch:
            raise ValueError("stale or closed transaction")

    def retire(self, epoch, store_ticket):
        self.check(epoch)
        if store_ticket not in self.pending:
            raise ValueError("unknown or duplicate store ticket")
        self.pending.remove(store_ticket)

    def interrupt(self, epoch, success):
        self.check(epoch)
        if self.irq is not None:
            raise ValueError("duplicate completion IRQ")
        self.irq = bool(success)

    def publish(self, accepted_steps):
        self.check(self.epoch)
        if self.pending or self.irq is not True:
            raise ValueError("transaction lacks successful IRQ or store retirement")
        if accepted_steps != self.steps:
            raise ValueError("proposal mismatch requires replay from the original pages")
        if self.old.draft_tail is not None and self.draft_advance is None:
            raise ValueError("draft tail must be repaired before state publication")
        old = self.old
        draft = None if old.draft_tail is None else old.draft_tail+self.draft_advance
        self.closed = True
        return Visible(self.epoch, 1 - old.dn_page, 1 - old.conv_page, old.kv_tail + self.steps, draft)

    def abort(self, *, drain_confirmed=False):
        self.check(self.epoch)
        if self.pending and not drain_confirmed:
            raise ValueError("drain an unretired transaction before reusing shadow pages")
        self.closed = True
        return self.old


def architecture(config):
    expected = {
        "vocab_size": VOCAB, "head_dim": 256, "num_attention_heads": 8,
        "num_key_value_heads": 2, "linear_num_value_heads": 16, "linear_num_key_heads": 16,
        "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_value_head_dim": 128,
        "num_hidden_layers": 24, "mtp_num_hidden_layers": 1, "tie_word_embeddings": True}
    for key, value in expected.items():
        if config.get(key) != value:
            raise ValueError(f"unsupported architecture: {key}")
    h, i = config["hidden_size"], config["intermediate_size"]
    if (h, i) not in ((1024, 3584), (2048, 6144)):
        raise ValueError("unsupported hidden/intermediate dimensions")
    nodes = config["layer_types"]
    if nodes != ["linear_attention", "linear_attention", "linear_attention", "full_attention"] * 6:
        raise ValueError("unsupported layer map")
    return nodes


def layout(weights_bytes, linear, attention, context, k1):
    """Plan 1.5 GiB DDR at a relocatable base. Return relative half-open extents."""
    if min(weights_bytes,linear,attention,context) <= 0:
        raise ValueError("invalid DDR layout dimensions")
    regions = {}
    offset = 0

    def place(name, size):
        nonlocal offset
        end = offset + align64(size)
        regions[name] = [offset, end]
        offset = end

    place("weights", weights_bytes)
    for page in (0,1):
        place(f"dn_{page}", linear * DN_ROWS * DN_ROW_BYTES)
        place(f"conv_{page}", linear * CONV_BYTES)
    # Two extra append positions make the input K=1 verification round safe at the live tail.
    place("target_kv", attention * (context + (2 if k1 else 1)) * KV_BYTES)
    if k1:
        place("draft_kv", (context + 2) * KV_BYTES)
    place("work", WORK_BYTES)
    return dict(regions=regions,used_bytes=offset,pool_bytes=POOL_BYTES,margin_bytes=POOL_BYTES-offset,
                fits=offset<=POOL_BYTES,bank_stride_bytes=KV_BYTES,relative_to_ddr_base=True)


def projection(key, record, m):
    g, n, k = (record[x] for x in ("group", "rows", "columns"))
    if k % g or not 1 <= m <= 8 or g not in (32,64):
        raise ValueError(f"unsupported fork shape {key}")
    nt, kg = divide(n,32), k//g
    return dict(
        tensor=key, rows=n, columns=k, group=g, fold=2, m=m, pack_spans=record,
        repeats={"output_tiles":nt,"k_groups":kg}, compact_bytes=record["end"]-record["packed"],
        # Real Wave4 B lines carry 4-bit payload in half each 64-byte line.
        # Separate config lines, activation and physical TMA setup are additional.
        padded_native_b_bytes=nt*kg*2*(g//4)*64,tc_cycles=tc_projection(record,m),
        queue_counts=dict(LD0=divide(nt*kg,2),LD1=(nt*kg)//2,TC=nt*kg,VC=nt*kg))


def queue_total(ops):
    counts = Counter({q:0 for q in QUEUE_NAMES})
    for op in ops:
        counts.update(op["queue_counts"])
    return dict(counts)


def step(name, queue_counts=None, **params):
    return dict(op=name, queue_counts=queue_counts or {}, **params)


def layer(meta, prefix, kind, m, ctx):
    mats = meta["matrices"]
    p = lambda x: projection(prefix+x+".weight",mats[prefix+x+".weight"],m)
    seq = [step("RMS + A8", {"VC":1})]
    if kind == "linear_attention":
        seq.extend(p(x) for x in LINEAR[:-1])
        seq.extend((
            step("conv history read/write", {"LD0":1,"ST":1}, bytes_each=CONV_BYTES),
            step("conv_silu + history window", {"VC":divide(6144,16)}),
            step("L2 q/k + alpha_beta", {"VC":33}, vector_elements=128),
            step("DN row loop", {"LD0":DN_ROWS,"ST":DN_ROWS,"VC":DN_ROWS*(m+1)},
                 rows=DN_ROWS, bytes_per_row=DN_ROW_BYTES,
                 body=["load committed row","DN_STEP for each token","FLUSH","store shadow row"]),
            step("RMSNormGated + A8", {"VC":16}, heads=16)))
        seq.append(p(LINEAR[-1]))
        state = CONV_BYTES+DN_ROWS*DN_ROW_BYTES
        kv_read = kv_write = 0
    else:
        seq.extend(p(x) for x in ATTN[:-1])
        chunks = divide(ctx,240)
        seq.extend((
            step("per-head RMS and partial M-RoPE", {"VC":10}, rotated_dims=64),
            step("KV8 encode and tail append", {"VC":1,"ST":1}, bytes=m*KV_BYTES),
            step("history KV read plus QK + online softmax/PV", {"LD1":chunks,"TC":chunks,"VC":chunks},
                 history_chunks=chunks, chunk_tokens=240, history_bytes=ctx*KV_BYTES,
                 source="committed history plus current local rows"),
            step("sigmoid output gate + A8", {"VC":1})))
        seq.append(p(ATTN[-1]))
        state = 0
        kv_read,kv_write = ctx*KV_BYTES, m*KV_BYTES
    seq.append(step("residual + post-attention RMS + A8", {"VC":2}))
    seq.extend(p(x) for x in MLP[:-1])
    seq.append(step("SwiGLU + A8", {"VC":1}))
    seq.extend((p(MLP[-1]), step("residual", {"VC":1})))
    extras = sum(r["end"]-r["offset"] for key,r in meta["extras"].items() if key.startswith(prefix))
    traffic = dict(weight_reads=extras+sum(op.get("compact_bytes",0) for op in seq),
                   native_b_panel_reads=sum(op.get("padded_native_b_bytes",0) for op in seq),
                   state_reads=state,state_writes=state,kv_reads=kv_read,kv_writes=kv_write)
    return dict(kind=kind,weights_prefix=prefix,steps=seq,queue_counts=queue_total(seq),traffic=traffic)


def lm_head(meta,m):
    r = meta["matrices"][HEAD]
    job = projection(HEAD,r,m)
    nt, kg = job["repeats"]["output_tiles"],job["repeats"]["k_groups"]
    counts = Counter(job["queue_counts"])
    # One logical Top1 input reducer per 32-output block, plus four writes.
    counts["VC"] += nt
    counts["ST"] += 4
    return dict(head=job, windows=Top1.windows, queue_counts=dict(counts),
                reducer="VC local score + uint16 ID, host FP32 merge with tie on lowest global ID",
                writes=4*64,window_work_items=[divide(hi-lo,32) for lo,hi in Top1.windows])


def program(meta,config,ctx,k):
    nodes = architecture(config)
    if ctx <= 0 or k not in (0,1):
        raise ValueError("expected positive context and M=1 or native MTP K=1")
    m = k+1
    body = [layer(meta,f"{BODY}layers.{i}.",kind,m,ctx) for i,kind in enumerate(nodes)]
    head = lm_head(meta,m)
    ledger = Counter()
    for stage in body:
        ledger.update(stage["traffic"])
    head_bytes = head["head"]["compact_bytes"]
    emb = divide(head_bytes,config["vocab_size"])
    counts = Counter(queue_total([*body,head]))
    counts.update(LD0=1,VC=2)
    norm_bytes=meta["extras"][BODY+"norm.weight"]["end"]-meta["extras"][BODY+"norm.weight"]["offset"]
    ledger.update(weight_reads=m*emb+norm_bytes,head_reads=head_bytes,head_native_b_panel_reads=head["head"]["padded_native_b_bytes"],
                  head_window_writes=head["writes"],draft_reads=0,
                  draft_writes=0,draft_native_b_panel_reads=0,draft_repair_reads_per_token=0,
                  draft_repair_writes_per_token=0,draft_repair_native_b_per_token=0)
    draft = None
    if k:
        draft_layer = layer(meta,"mtp.layers.0.","full_attention",1,ctx)
        draft_fc = projection("mtp.fc.weight",meta["matrices"]["mtp.fc.weight"],1)
        compute = queue_total([draft_layer,draft_fc])
        repair = Counter(compute)
        repair.update(LD0=1,VC=3)
        counts.update(repair)
        counts.update(lm_head(meta,1)["queue_counts"])
        draft_b=draft_layer["traffic"]["native_b_panel_reads"]+draft_fc["padded_native_b_bytes"]
        ledger.update(draft_reads=meta["payload"]["mtp"]+head_bytes+ctx*KV_BYTES+emb,
                      draft_native_b_panel_reads=draft_b+head["head"]["padded_native_b_bytes"],
                      draft_repair_native_b_per_token=draft_b,
                      draft_writes=KV_BYTES+4*64,
                      draft_repair_reads_per_token=meta["payload"]["mtp"]+ctx*KV_BYTES+emb,
                      draft_repair_writes_per_token=KV_BYTES)
        draft = dict(fc=draft_fc,layer=draft_layer,head=lm_head(meta,1),repair_queue_counts_per_input=dict(repair),
                     repair="after verification discard tentative draft tail and rebuild from committed target hidden states")
    active_bytes = meta["bytes"] if k else min(r["packed"] for key,r in meta["matrices"].items() if key.startswith("mtp."))
    regions=layout(active_bytes,18,6,ctx,bool(k))
    native=layout(active_bytes+sum(b_padding(r) for key,r in meta["matrices"].items()
                                  if k or not key.startswith("mtp.")),18,6,ctx,bool(k))
    return dict(m=m,k=k,context_tokens=ctx,runnable_firmware=False,execution="host-readable loop plan",
                limitations=LIMITATIONS,queue_counts_per_attempt=dict(counts),traffic_bytes_per_attempt=dict(ledger),
                ddr=regions,native_prepack_ddr=native,target=head,draft=draft,layers=body,
                templates=dict(
                    tcm_record_capacity=TCM_RECORDS, host_chunk_capacity=TCM_RECORDS-1,
                    layer_loop={"repeat":24,"kind_sequence":nodes,"order":"strict increasing index"},
                    projection_loop=["tile output dimension by 32","iterate aligned K groups","alternate bank buffers 1/2","reduce K groups"],
                    attention_loop={"read_kv_block_tokens":240,"pass_order":["QK","online max/sum","PV"]},
                    final_record="reserve one 64 B all-queue fence per uploaded chunk",
                    publication=["target stores to inactive DN/conv bank and invisible KV tail",
                                 "TMA-ST completes after AXI B, then wait for success IRQ",
                                 "if K=1 rejects, replay accepted prefix and repair draft tail",
                                 "publish page, tails and generation together"]))


def b_padding(record):
    rows, columns = record["rows"], record["columns"]
    return divide(rows,32)*columns*32 - rows*columns//2


def add_read(stages,extra):
    return [(r+padding,w,t,v) for (r,w,t,v),padding in zip(stages,extra,strict=True)]


def traffic_per_token(native, attempt, accepted, replay, draft_head_saved=0, draft_write_saved=0):
    """Amortize projected K=1 bytes per delivered token, including reject replay."""
    layout = {"weights":("weight_reads",None), "state":("state_reads","state_writes"),
              "KV":("kv_reads","kv_writes"),"LM_head":("head_reads","head_window_writes")}
    result = {name: dict(read=(attempt[read]+native[read]*replay)/accepted,
                         write=(attempt[write]+native[write]*replay)/accepted if write else 0)
              for name,(read,write) in layout.items()}
    if "draft_repair_reads_per_token" in attempt:
        result["draft"] = dict(
            read=(attempt["draft_reads"]-draft_head_saved)/accepted+attempt["draft_repair_reads_per_token"],
            write=(attempt["draft_writes"]-draft_write_saved)/accepted+attempt["draft_repair_writes_per_token"])
    return result


def rates(meta, c26, c27, model, fmt, ctx, settings, summary):
    baseline,_,_,_ = costs(meta, f"Q35-{model}",ctx,1)
    tasks,head,stride,width = costs(meta,f"Q35-{model}",ctx,2)
    matrix=meta["matrices"]
    padding=[sum(b_padding(r) for key,r in matrix.items() if key.startswith(f"{BODY}layers.{i}."))
             for i in range(24)]+[b_padding(head)]
    draft_padding=sum(b_padding(r) for key,r in matrix.items() if key.startswith("mtp."))
    native_ledger=summary["K0"]["traffic"]
    spec_ledger=summary["K1"]["traffic"]
    extra=[sum(r["end"]-r["offset"] for key,r in meta["extras"].items()
               if key.startswith(f"{BODY}layers.{i}.")) for i in range(24)]
    norm=meta["extras"][BODY+"norm.weight"]
    emb=divide(native_ledger["head_reads"],VOCAB)
    norm_size=norm["end"]-norm["offset"]
    base_out=native_ledger["head_window_writes"]
    baseline=add_read(baseline,extra+[norm_size+emb])
    tasks=add_read(tasks,extra+[norm_size+2*emb])
    baseline[-1]=(baseline[-1][0],base_out,*baseline[-1][2:])
    tasks[-1]=(tasks[-1][0],base_out,*tasks[-1][2:])
    native_base=add_read(baseline,padding)
    results = []
    observed = stat_inputs(c27,c26,model,fmt)
    short = json.loads((c27/"shortlist"/model/f"f{fmt}"/"shortlist.json").read_text())["bytes"]
    for mode, rb, wb in settings:
        candidates=[("M1",baseline,1,0)]
        for path in ("full","shortlist32k"):
            tau,replay=observed[path,1]["tau"],observed[path,1]["replay"]
            active,repair=draft_cost(meta,head,stride,width,ctx,1,tau,short if path=="shortlist32k" else 0)
            d_out=64 if path=="shortlist32k" else 256
            active=(active[0]+emb,active[1]+d_out,*active[2:])
            repair=(repair[0]+math.ceil(tau*emb),*repair[1:])
            candidates.append((path,tasks+[active,repair],tau,replay))
        for path,stages,tau,replay in candidates:
            lo,hi = wall(stages,rb,wb)
            bl,bh = wall(baseline,rb,wb)
            tail_pad=[]
            if path != "M1":
                draft_head={**head,"rows":32768} if path=="shortlist32k" else head
                tail_pad=[draft_padding+b_padding(draft_head),math.ceil(draft_padding*tau)]
            nlo,nhi = wall(add_read(stages,padding+tail_pad),rb,wb)
            nbl,nbh = wall(native_base,rb,wb)
            traffic = (traffic_per_token(native_ledger,native_ledger,1,0) if path=="M1" else
                       traffic_per_token(native_ledger,spec_ledger,tau,replay,
                                         spec_ledger["head_reads"]-short if path=="shortlist32k" else 0,
                                         192 if path=="shortlist32k" else 0))
            results.append(dict(case=path,scenario=mode,read_gbs=rb,write_gbs=wb,accepted_per_round=tau,
                                rounds_replay_tokens=replay,compact_bytes_per_delivered_token=traffic,lower_tps=tau*2e8/(hi+math.ceil(bh*replay)),
                                upper_tps=tau*2e8/(lo+math.ceil(bl*replay)),
                                native_b_only_lower_tps=tau*2e8/(nhi+math.ceil(nbh*replay)),
                                native_b_only_upper_tps=tau*2e8/(nlo+math.ceil(nbl*replay))))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("c26",type=Path);p.add_argument("c27",type=Path);p.add_argument("out", type=Path)
    p.add_argument("--contexts",type=int,nargs="+",default=[128,2048,32768])
    p.add_argument("--tma",action="append",nargs=3,metavar=("SCENARIO","READ_GBPS","WRITE_GBPS"),default=[])
    a = p.parse_args()
    (a.out/"plans").mkdir(parents=True,exist_ok=True)
    model_rates = [("Z15_85pct_assumption",8.16,8.16),("Z15_physical_ceiling",9.6,9.6)]
    model_rates.extend((case,float(r),float(w)) for case,r,w in a.tma)
    data = []
    for model in ("0.8B","2B"):
        folder = a.c26/"models"/model
        index = json.loads((folder/"inventory.json").read_text())
        config = index["config"]
        for fmt in (1,2):
            meta = json.loads((folder/f"f{fmt}.json").read_text())
            meta["config"] = config
            row = dict(model=model,format="W4+zp" if fmt==1 else "MXFP4",
                       pack_sha256=meta["sha256"],pack_bytes=meta["bytes"],
                       hidden=config["hidden_size"],ffn=config["intermediate_size"],contexts=[])
            for ctx in a.contexts:
                summary = {}
                for k in (0,1):
                    path = a.out/"plans"/f"{model}-f{fmt}-ctx{ctx}-k{k}.json"
                    pr = program(meta,config,ctx,k)
                    path.write_text(json.dumps(pr,indent=2)+"\n")
                    summary[f"K{k}"] = dict(queues=pr["queue_counts_per_attempt"],traffic=pr["traffic_bytes_per_attempt"],
                                             ddr=pr["ddr"],native_prepack_ddr=pr["native_prepack_ddr"],program=str(path.relative_to(a.out)))
                row["contexts"].append(dict(context=ctx,programs=summary,
                                             rates=rates(meta,a.c26,a.c27,model,fmt,ctx,model_rates,summary)))
            data.append(row)
    precision = json.loads((a.c27/"metrics.json").read_text())["smoothing"]
    summary = dict(
        schema="c28-checkup-v0",plans=data,precision=precision,
        scope="Generated loop estimates and C27 compact-weight performance model; no board or full-Tile throughput claim",
        queue_scope="Counts per planned attempt, before target rejection replay and draft repair; symbolic VC dispatch by macro. TMA batching and TC reblocking can alter realized counts.",
        traffic_scope="Compact payload plus state/KV, plus native padded B bytes as a separate cost. Host staging, row gathering and DMA padding are not assumed equivalent to packed bytes.",
        limitations=LIMITATIONS)
    (a.out/"checkup-input.json").write_text(json.dumps(summary,indent=2)+"\n")
    print(f"C28_DECODE_PLANS_PASS plans={len(data)*len(a.contexts)*2} tcm_capacity={TCM_RECORDS}")


if __name__ == "__main__":
    main()
