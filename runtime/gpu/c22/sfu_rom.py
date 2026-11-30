"""Extract only the frozen SFU coefficient ROM, without modifying hardware."""
import re
import sys
from pathlib import Path

coeff = {}
for path in sys.argv[2:]:
    for index, value in re.findall(r"\d+'d\s*(\d+):\s*coefficients\s*=\s*44'h([0-9a-fA-F]+)",
                                   Path(path).read_text()):
        i, v = int(index), int(value, 16)
        if i in coeff and coeff[i] != v:
            raise ValueError(f"conflicting RTL ROM entry {i}")
        coeff[i] = v
if set(coeff) != set(range(768)):
    raise ValueError(f"unexpected SFU coefficient table: {len(coeff)} entries")
body = "".join(f"    UINT64_C(0x{coeff[i]:011x}),\n" for i in range(768))
Path(sys.argv[1]).write_text("static const uint64_t c22_rom[] = {\n" + body + "};\n")
