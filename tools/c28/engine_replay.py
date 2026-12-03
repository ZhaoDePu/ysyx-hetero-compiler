"""Translate C28 engine JSON to the standalone, frozen adapter replay files."""
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cases", type=Path)
    parser.add_argument("out", type=Path)
    a = parser.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for case in json.loads(a.cases.read_text()):
        inp, gold = case["sram_init"], case["sram_expected"]
        jobs, code = case["jobs"], case["ucode"]
        engine = jobs[0]["queue"] - 3
        if engine not in (0, 1) or any(job["queue"] != engine + 3 for job in jobs):
            raise ValueError("mixed engines need an integrated VQ replay")
        rows = [f"{engine} {len(inp)} {len(gold)} {len(jobs)} {len(code)}"]
        for address, blob in inp + gold:
            image = bytes.fromhex(blob)
            if len(image) != 64 or address & 63 or not 0 <= address < 1 << 21:
                raise ValueError("malformed SRAM vector line")
            rows.append(f"{address >> 6:x} {image[::-1].hex()}")
        rows.extend(code)
        rows.extend(job["descriptor"].removeprefix("0x") for job in jobs)
        (a.out / (case["name"] + ".vec")).write_text("\n".join(rows) + "\n")


if __name__ == "__main__":
    main()
