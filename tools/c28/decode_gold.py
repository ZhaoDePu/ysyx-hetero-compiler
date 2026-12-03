"""Replay C28 layer/step plans against the official C26 CPU reference."""
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import numpy as np

from tools.c26.reference import Model, State, Weight, PREFIX
from tools.c28.decode import Publication, Top1, Visible


def digest(value):
    return hashlib.sha256(np.ascontiguousarray(value,dtype="<f4").tobytes()).hexdigest()


def state_bytes(st):
    # The plan's board row ordering is [head,value,key].
    result = {"position": st.pos}
    for name, pair in st.linear.items():
        conv, dn = pair
        result[name] = dict(conv=digest(conv),dn=digest(dn.transpose(0,2,1)))
    for name, rows in st.kv.items():
        result[name] = [[digest(k),digest(v)] for k,v in rows]
    return result


def greedy(logits):
    windows = Top1()
    for i,(lo,hi) in enumerate(windows.windows):
        sub = logits[lo:hi]
        ix = int(np.argmax(sub))
        windows.offer(i,ix,float(sub[ix]))
    got = windows.result()[0]
    if got != int(np.argmax(logits)):
        raise AssertionError("cross-window Top1 mismatch")
    return got


def layer_plan(model, program, token, state, capture=False):
    """Materialize each requested layer in its declared order through C26 kernels."""
    residual = model.w.embed(token)
    rows = {}
    for i, op in enumerate(program["layers"]):
        name = op["weights_prefix"]
        local = {}
        if name != f"{PREFIX}layers.{i}.":
            raise ValueError("weight mapping does not match execution order")
        trace = local if (capture and i in (0,3)) else None
        if trace is not None:
            trace["residual_in"] = residual.copy()
        residual = model.layer(name,residual,state,op["kind"],trace)
        if trace is not None:
            trace["residual_out"] = residual.copy()
            if i == 0:
                for key in ("state_before","state_after"):
                    trace[key] = trace[key].transpose(0,2,1)
            rows[f"L{i}"] = trace
    state.pos += 1
    hidden = model.norm(PREFIX+"norm",residual)
    logits = model.lin(program["target"]["head"]["tensor"].removesuffix(".weight"),hidden)
    return hidden,logits,rows


def archive_anchors(anchors, folder):
    facts = {}
    for layer,name_arrays in anchors.items():
        path = folder/f"{layer}.npz"
        named = {name: np.ascontiguousarray(x,dtype="<f4") for name,x in name_arrays.items()}
        np.savez_compressed(path,**named)
        facts[layer] = dict(file=path.name,archive_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                            arrays={n:{"shape":x.shape,"dtype":"f32-le","sha256":digest(x)} for n,x in named.items()})
    return facts


def checked(a,b):
    if np.ascontiguousarray(a).tobytes() != np.ascontiguousarray(b).tobytes():
        raise AssertionError("layer-plan CPU reference not byte exact")


def run(model, plan0, plan1, directory):
    got,cpu = State(),State()
    task = [248045,872]  # Same official token IDs as the C26 real projection/DN bench.
    draft_cache = State()
    draft_cache.pos = 1
    draft_cursor = None
    data = []
    for index,token in enumerate(task):
        if draft_cursor is not None:
            model.draft(token,draft_cursor,draft_cache,False)
        hidden,scores,anchors = layer_plan(model,plan0,token,got,capture=index==1)
        draft_cursor = hidden
        expect_h,expect_s = model.step(token,cpu)
        checked(hidden,expect_h)
        checked(scores,expect_s)
        if state_bytes(got) != state_bytes(cpu):
            raise AssertionError("persistent state mismatch")
        data.append(dict(token=token,hidden_sha256=digest(hidden),logits_sha256=digest(scores),
                         top1=greedy(scores),layers=archive_anchors(anchors,directory)))
    x0 = greedy(scores)
    base = got.snapshot()
    draft_base = draft_cache.snapshot()
    _,proposed_logits = model.draft(x0,hidden,draft_cache)
    x1 = greedy(proposed_logits)
    steps = []
    # Measure native acceptance and also force one reject to exercise rollback in every pack.
    for scenario,proposal in (("native",x1),("force_reject",(x1+1)%len(scores))):
        got.restore(base)
        draft_cache.restore(draft_base)
        _,token_logits,_ = layer_plan(model,plan1,x0,got)
        wanted = greedy(token_logits)
        if scenario == "force_reject":
            proposal = (wanted+1)%len(scores)
        accepted = proposal == wanted
        layer_plan(model,plan1,proposal,got)
        visible = Visible(1,0,0,len(task),draft_cache.pos)
        epoch = 2
        stores = {1,2,3}
        trial = Publication(visible,epoch,2,stores,draft_advance=2)
        for ticket in (3,1,2):
            trial.retire(epoch,ticket)
        trial.interrupt(epoch,True)
        if accepted:
            published = trial.publish(2)
        else:
            visible = trial.abort()
            got.restore(base)
            replay = Publication(visible,epoch+1,1,stores,draft_advance=1)
            for ticket in stores:
                replay.retire(epoch+1,ticket)
            replay.interrupt(epoch+1,True)
            _,sub_logits,_ = layer_plan(model,plan0,x0,got)
            checked(sub_logits,token_logits)
            published = replay.publish(1)
        gold = State()
        for token in task + ([x0,proposal] if accepted else [x0]):
            model.step(token,gold,False)
        if state_bytes(got) != state_bytes(gold):
            raise AssertionError("MTP state drift after acceptance/replay")
        # The production script repairs the draft cache from target hidden inputs.
        committed = [x0,proposal] if accepted else [x0]
        gold.pos = 0
        gold.linear = {}
        gold.kv = {}
        for token in task:
            previous,_ = model.step(token,gold,False)
        for token in committed:
            model.draft(token,previous,draft_cache,False)
            previous,_ = model.step(token,gold,False)
        if draft_cache.pos != published.draft_tail or published.kv_tail != got.pos:
            raise AssertionError("published target/draft tails drift")
        steps.append(dict(scenario=scenario,proposal=proposal,target_next=wanted,accepted=accepted,
                          visible=asdict(published),committed_tokens=committed))
    summary = dict(cpu_only=True,plan_logits_byte_exact=True,plan_state_byte_exact=True,
                   reference="C26 Q16/ScaleMAC C99 projections + FP32/Numpy layer reference",
                   prompt_ids=task,decode_steps=data,mtp=steps)
    (directory/"golden.json").write_text(json.dumps(summary,indent=2)+"\n")
    print("C28_DECODE_GOLD_PASS",directory,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("c26","plans","library","out"):
        p.add_argument(name,type=Path)
    p.add_argument("--only",choices=("0.8B","2B"),nargs="+",default=["0.8B","2B"])
    p.add_argument("--formats",type=int,choices=(1,2),nargs="+",default=[1,2])
    a=p.parse_args()
    for size in a.only:
        for fmt in a.formats:
            model=Model(Weight(a.c26/"source"/size,a.c26/"models"/size/f"f{fmt}.vpack",a.library))
            plans=[json.loads((a.plans/f"{size}-f{fmt}-ctx128-k{k}.json").read_text()) for k in (0,1)]
            out=a.out/size/f"f{fmt}"
            out.mkdir(parents=True,exist_ok=True)
            run(model,*plans,out)


if __name__ == "__main__":
    main()
