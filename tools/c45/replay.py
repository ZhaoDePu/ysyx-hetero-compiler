"""Drive the C session via frozen C44 MMIO and actual Wave2 model weights."""
import argparse
import ctypes as ct
import hashlib
import json
import os
from pathlib import Path
import subprocess
import threading

from tools.c26.reference import State
from tools.c28.decode_gold import state_bytes
from tools.c32.model import AuditedDense, Wave2
from tools.c36.speculation import fork
from tools.c42.replay import WImage
from tools.c44.replay import MMIO, Mail, U, load_library, program
from tools.c45.official_bpe import prompts
from tools.c11_qwen_tokenizer import bytes_to_chars

EOS, IM_END = 248044, 248046


def run(a):
    official = json.loads(a.fixtures.read_bytes())
    out_ids = official["prompts"]
    spec = json.loads((a.source/"tokenizer.json").read_bytes())
    byte = {char:value for value,char in bytes_to_chars().items()}
    pieces = {id_: bytes(byte[c] for c in word) for word,id_ in spec["model"]["vocab"].items()}
    pieces.update({row["id"]: row["content"].encode() for row in spec["added_tokens"]
                   if not row["special"]})
    baseline = Wave2(AuditedDense(a.source,a.weights,a.native),a.wave)
    executable = Wave2(WImage(a.source,a.weights,a.native,a.wimage,a.golden),a.wave)
    lib = load_library(a.host)
    plan, storage = program(lib,a.program)

    def start_model():
        active = State()
        reference = State()

        def evaluate(commands, tokens, prefix):
            if {d.layer for d in commands} != set(range(24)) | {255} or prefix != 1:
                raise AssertionError("full M1 coverage")
            shadow = fork(active)
            h, scores = executable.step(tokens[0],shadow)
            expected_h, expected_scores = baseline.step(tokens[0],reference)
            if (h.tobytes()!=expected_h.tobytes() or scores.tobytes()!=expected_scores.tobytes()
                    or state_bytes(shadow)!=state_bytes(reference)):
                raise AssertionError(f"Wave2 golden drift at {reference.pos}")
            top = int(scores.argmax())
            return [(top, int(float(scores[top])*65536))], shadow

        def commit(state):
            nonlocal active
            active = state

        return MMIO(lib,1024,0,0,evaluate,commit),reference

    requests, query = os.pipe()
    reply, answers = os.pipe()
    stderr = a.output.with_suffix(".stderr")
    with stderr.open("wb") as err:
        proc = subprocess.Popen([a.cli,"--mock","--tokenizer",a.tokenizer,"--max-new-tokens",
                                 str(a.max_new),"--mode","chat"],stdin=subprocess.PIPE,
                                stdout=subprocess.PIPE,stderr=err,pass_fds=(query,reply),
                                env=os.environ|{"CHAT_ORACLE_QUERY":str(query),
                                                "CHAT_ORACLE_REPLY":str(reply)})
        os.close(query)
        os.close(reply)
        data = []
        collected = threading.Thread(target=lambda:data.append(proc.stdout.read()),daemon=True)
        collected.start()
        proc.stdin.write(("\n".join([*prompts()[:2],"/reset",prompts()[2],"/quit"])+"\n").encode())
        proc.stdin.close()
        mm, ref = start_model()
        starts, output = 0, []
        with os.fdopen(requests,"r") as request, os.fdopen(answers,"w",buffering=1) as answer:
            def push(expected):
                nonlocal starts
                line = request.readline()
                if line != f"S {expected}\n":
                    raise AssertionError((line,expected,ref.pos))
                mm.dev.next = expected
                ret, count, mail = (U*4)(), U(), Mail()
                if lib.g44_step(ct.byref(mm.dev),ct.byref(plan),None,0,ret,ct.byref(count),ct.byref(mail)):
                    raise AssertionError(mm.errors)
                assert count.value == 1
                starts += 1
                print(ret[0],file=answer)
                return ret[0]

            for i,prompt in enumerate(prompts()):
                if i == 2:
                    assert request.readline() == "R\n"
                    mm, ref = start_model()
                    print(1,file=answer)
                begin = ref.pos
                for token in out_ids[i]:
                    predicted = push(token)
                generated = []
                for _ in range(a.max_new):
                    if predicted in (EOS,IM_END):
                        break
                    generated.append(predicted)
                    predicted = push(predicted)
                push(IM_END)
                decoded = b"".join(pieces.get(t,b"") for t in generated).decode("utf-8","replace")
                output.append({"input":prompt,"input_ids":out_ids[i],"generated":generated,
                               "text":decoded,"reset_before":i==2,"start_pos":begin,"end_pos":ref.pos,
                               "state_sha256":hashlib.sha256(json.dumps(state_bytes(ref),sort_keys=True).encode()).hexdigest(),
                               "hidden_logits_state_byte_diffs":0})
                print(json.dumps(output[-1],ensure_ascii=False),flush=True)
            assert request.readline() == ""
        assert proc.wait(timeout=10) == 0
        collected.join(timeout=5)
        wire = data[0].decode("utf-8")
        for item in output:
            if item["text"] not in wire:
                raise AssertionError("chat stdout differs from reference response")
        assert wire.count("gen3 perf ")==3 and wire.count("user> ")==5
        a.output.write_text(json.dumps({"turns":output,"starts":starts,"status":"PASS"},
                                       ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
        a.output.with_suffix(".wire").write_text(wire,encoding="utf-8")
    assert storage


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("source","weights","native","wave","wimage","golden","host","program","cli",
                 "tokenizer","fixtures","output"):
        p.add_argument(f"--{name}",type=Path,required=True)
    p.add_argument("--max-new",type=int,default=16)
    run(p.parse_args())
