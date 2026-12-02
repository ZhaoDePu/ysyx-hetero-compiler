"""Apply the same 96-token follow-up limit to the three drying answers."""
import argparse
import json
from pathlib import Path
from tools.c14_qwen_quality import decode
from tools.c24.attention import model

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "weights", "tokenizer", "prompts", "out"):
        p.add_argument("--" + key, type=Path, required=True)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    dry = next(p for p in json.loads(args.prompts.read_text()) if p["name"] == "dry")
    bpe = args.tokenizer.read_bytes()
    for block in (0,8192,128):
        driver = model(args, block)
        ids = driver.generate(dry["ids"], dry["minimum"], 96, args.out / f"{block}.first-logits")
        driver.lib.q15_close(driver.state)
        (args.out / f"{block}.txt").write_text(decode(bpe, ids), encoding="utf-8")

if __name__ == "__main__":
    main()
