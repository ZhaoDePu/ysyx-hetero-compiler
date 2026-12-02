"""Paired C25 PV and calibration runs using frozen prompts and teacher corpus."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import re

import numpy as np

from tools.c24.attention import table
from tools.c25.quality import quantized
from tools.c23_qwen15b_eval import Integer, compare
from tools.c23_qwen15b_eval import decode


class Reference(Integer):
    def __init__(self, lib, weights, mode=0, layers=0, wide=False):
        super().__init__(lib, weights)
        configure = self.lib.c25b_configure
        configure.argtypes = [ct.c_void_p, ct.c_uint, ct.c_uint, ct.c_uint]
        configure.restype = ct.c_int
        if configure(self.state, mode, layers, int(wide)):
            self.lib.q15_close(self.state)
            raise ValueError("invalid PV or draft configuration")


def extend(driver, prompt, length, dest, bpe):
    ids = driver.generate(prompt, 1, length, dest.with_suffix(".first-logits"))
    dest.write_text(decode(bpe, ids), encoding="utf-8")
    dest.with_suffix(".ids").write_text("".join(f"{i}\n" for i in ids))


def chinese(name, text):
    text = re.sub(r"\s+", "", text).split("<|im_end|>")[0]
    answer = text.rstrip("。！.!")[-34:]
    if name == "amphibian":
        return "两栖" in text and ("蝌蚪" in text or ("水" in text and "陆" in text))
    if name == "dry":
        # A repeated premise (three towels dried in three hours) or a
        # sentence cut before its conclusion is not the six-towel answer.
        duration = r"(?:3|三)个?小时"
        six = r"(?:6|六)条毛巾"
        if re.fullmatch(duration, text.rstrip("。！.!")):
            return True
        return bool(re.search(six+r"[^。！？.]{0,36}(?:需要|只需|用时)"+duration+
                              r"(?:[。！.!]|$|(?:便|就|即可|来|左右))", text)
                    or re.search(six+r"[^。！？.]{0,24}"+duration+
                                 r"内[^。！？.]{0,12}(?:干燥|晾干|干了)", text))
    if name == "chairs":
        if re.fullmatch(r"10|十", text.rstrip("。！.!")):
            return True
        return bool(re.search(r"(?:剩|还有|余下|最后|=|＝)[^。！？0-9]{0,8}(?:10|十)把", text)
                    or re.search(r"(?:10|十)把椅子$", answer))
    raise ValueError(name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for k in ("prompts", "reference", "out", "weights", "library", "tokenizer", "fib-check"):
        parser.add_argument("--"+k, type=Path, required=True)
    parser.add_argument("--mode", type=int, choices=range(4), default=0)
    parser.add_argument("--wide", action="store_true")
    parser.add_argument("--no-cross-model", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--screen", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    prompts = json.loads(args.prompts.read_text())
    if not args.quick and not args.screen:
        def driver_factory(lib, weight):
            return Reference(lib, weight, args.mode, wide=args.wide)
        quantized(args, prompts, driver_factory)
    driver = Reference(args.library, args.weights, args.mode, wide=args.wide)
    bpe = args.tokenizer.read_bytes()
    if args.screen:
        scores=[]
        for p in prompts:
            name = p["name"]
            driver.lib.q15_reset(driver.state)
            for t in p["ids"][:-1]:
                driver.step(t,False)
            driver.step(p["ids"][-1],True)
            temp=args.out/f"{name}.first-logits"
            driver.score.tofile(temp)
            scores.append(dict(prompt=name,**compare(temp,args.reference/temp.name)))
        table(args.out/"screen.csv",scores)

    rows = []
    if args.screen and not args.quick:
        driver.lib.q15_close(driver.state)
        return
    for p in prompts:
        key = p["name"]
        if key not in ("amphibian", "dry", "chairs"):
            continue
        for n in ((48,) if args.quick else (96, 48)):
            path = args.out / f"{key}-{n}.txt"
            if n == 48 and not args.quick:
                path.write_text((args.out / f"{key}.txt").read_text(encoding="utf-8"), encoding="utf-8")
            else:
                extend(driver, p["ids"], n, path, bpe)
            rows.append(dict(prompt=key, limit=n, correct=int(chinese(key, path.read_text(encoding="utf-8")))))
            print(rows[-1], flush=True)
    driver.lib.q15_close(driver.state)
    table(args.out / "chinese.csv", rows)


if __name__ == "__main__":
    main()
