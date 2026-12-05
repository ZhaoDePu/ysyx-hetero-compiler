"""Generate deterministic reference cases using Hugging Face tokenizers."""
import argparse
import json
import random
from pathlib import Path


def prompts():
    return ["地球有几颗天然卫星？", "What is 2 plus 2? Answer briefly.", "你好，请用一句话介绍 FPGA。"]


def template(text, think=False, continued=False):
    return (("\n" if continued else "") + "<|im_start|>user\n" + text +
            "<|im_end|>\n<|im_start|>assistant\n" +
            ("" if think else "<think>\n\n</think>\n"))


def create(source, output):
    from tokenizers import Tokenizer, __version__

    tokenizer = Tokenizer.from_file(str(source))
    rng = random.Random(45)
    texts = [
        "", "Hello, world! 321", "你好，世界！", "مرحبا بالعالم", "¿Dónde está?",
        "a\u0301 C\u0327 a\u0301\u0327 \u1100\u1161\u11a8", "İıſ 'ſ 'RE 'll 've",
        "\t  \r\n \n\t   x   ", "a\u001fb\u2028c\u2000d\u0085e", "⁰¹²½Ⅷ🐈‍⬛🇨🇳",
        "def fib(n):\n    a, b = 0, 1  # 迭代\n    return a\n",
        "<|endoftext|><|im_start|><|im_end|><think></think><tool_call>",
        "<|im_start|>user\n中文<|im_end|>\n<|im_start|>assistant\nGood.\n<|im_end|>\n"
        + template("Why?"),
    ]
    texts.extend(template(p, think, retry) for p in prompts()
                 for think in (False, True) for retry in (False, True))
    groups = ["abc XYZ'name123", "中国😀，！？", "Καλημέρα", "أهلاً", "a\u0327\u0302\u0306",
              "\r\n   \t😃", "한글KſⅦ", "\U00020000\U0001f9ea", "\u2028\u0085\u2003"]
    for _ in range(640):
        texts.append("".join(rng.choice(rng.choice(groups)) for _ in range(rng.randint(1, 160))))
    fixtures = []
    for text in texts:
        ids = tokenizer.encode(text).ids
        fixtures.append(["A"+text.encode().hex(), ids, tokenizer.decode(ids, skip_special_tokens=False)])
    for _ in range(128):
        ids = [rng.randrange(248320) for _ in range(rng.randrange(1, 33))]
        for skip, tag in ((False, "D"), (True, "S")):
            fixtures.append([tag+(",".join(map(str, ids))), ids, tokenizer.decode(ids, skip_special_tokens=skip)])
    # Explicit UTF-8 split across the three independent byte tokens.
    ids = [tokenizer.token_to_id(s) for s in "ä½ł"]  # ByteLevel encodes E4 BD A0.
    fixtures.append(["D"+",".join(map(str, ids)), ids, tokenizer.decode(ids, skip_special_tokens=False)])
    output.write_text(json.dumps({"tokenizers": __version__, "cases": fixtures,
                                  "prompts": [tokenizer.encode(template(p, continued=i==1)).ids
                                              for i,p in enumerate(prompts())]},ensure_ascii=True),
                      encoding="utf-8")
    print(f"Hugging Face tokenizers {__version__}: {len(fixtures)} cases")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    create(a.source, a.output)
