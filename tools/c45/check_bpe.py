"""Compare the compiled tokenizer with independent official fixtures."""
import argparse
import json
from pathlib import Path
import subprocess


def check(executable, tokenizer, fixture):
    rows = fixture["cases"]
    proc = subprocess.run([executable, tokenizer],
                          input="".join(x[0]+"\n" for x in rows), encoding="ascii",
                          capture_output=True, check=True)
    lines = proc.stdout.splitlines()
    assert len(lines) == len(rows), (len(lines), len(rows))
    for i, (line, (argument, ids, wanted)) in enumerate(zip(lines, rows)):
        encoded, output = line.split("\t")
        actual = bytes.fromhex(output).decode()
        got = list(map(int, encoded.split(","))) if encoded else []
        if got != ids or actual != wanted:
            prompt = bytes.fromhex(argument[1:]).decode() if argument[0]=="A" else argument
            raise AssertionError((i, prompt, got, ids, actual, wanted))
    print(f"PASS {len(rows)}/{len(rows)} exact encode/decode, Hugging Face tokenizers {fixture['tokenizers']}")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("executable", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("fixtures", type=Path)
    a = p.parse_args()
    check(a.executable, a.tokenizer, json.loads(a.fixtures.read_bytes()))
