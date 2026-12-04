
"""Re-run the 2B native CPU Fibonacci prompt from its frozen tokenizer IDs."""
import argparse
import json
from pathlib import Path

import numpy as np

from tools.c26.evaluate import pick, prefill
from tools.c26.reference import Model
from tools.c28.decode_gold import checked
from tools.c30.cpu import Dense, safe_fib


def run(c26,c30,pack,lib,output):
    golden=c30/"cpu"/"2B-fib"
    model=Model(Dense(c26/"source"/"2B",pack,lib))
    old=json.loads((golden/"fib.json").read_bytes())
    wanted=[int(x) for x in (golden/"fib.ids").read_text().split()]
    st,_,_,logits=prefill(model,old["prompt_ids"])
    checked(logits,np.load(c26/"eval"/"2B"/"f1"/"fib.first.npy",allow_pickle=False))
    eos=(248044,248046)
    actual=[]
    for index,expected in enumerate(wanted):
        # The frozen expectation records max/min stopping, including EOS.
        # Nothing from that expectation is used as the next model input.
        token=pick(logits,eos,index>=64)
        if token!=expected:
            raise ValueError(f"fib token mismatch at {index}: got {token}, expected {expected}")
        actual.append(token)
        if index+1<len(wanted):
            _,logits=model.step(token,st)
    text=(golden/"fib.txt").read_text(encoding="utf-8")
    tests=safe_fib(text)
    passed=sum(t["actual"]==t["expected"] for t in tests)
    if passed!=6:
        raise AssertionError("Fibonacci recurrence check failed")
    output.mkdir(parents=True,exist_ok=True)
    (output/"fib.txt").write_text(text,encoding="utf-8")
    (output/"fib.ids").write_text("\n".join(map(str,actual))+"\n")
    (output/"fib.json").write_text(json.dumps(dict(scope="native CPU replay",tokens_match=len(actual),
                                              frozen_prompt=old["prompt_ids"],passed=passed,tests=tests),indent=2)+"\n")
    print(f"C31_FIB_CPU_PASS tokens={len(actual)} fib={passed}/6",flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("c26","c30","pack","lib","output"):
        p.add_argument(name,type=Path)
    args=p.parse_args()
    run(**vars(args))


if __name__=="__main__":
    main()
