"""Exercise the P2C host contract without accessing devices."""
import json
from pathlib import Path
import subprocess
import tempfile
import unittest

from tools.c30 import loader_ladder


class LoaderTests(unittest.TestCase):
    def test_strict_host_contract(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "loader-test"
            subprocess.run(
                ["cc", "-std=c99", "-pedantic", "-Wall", "-Wextra", "-Werror",
                 "-Itools/c30", "-Itools/c29", "tools/c30/loader_core.c",
                 "tools/c29/ps_relay.c", "tools/c30/loader_probe_test.c",
                 "-o", str(path)], check=True)
            result = subprocess.check_output([str(path)], text=True)
            self.assertIn("C30_LOADER_CONTRACT_PASS", result)

    def test_case_materialization_rejects_tampered_optional_sram(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            sram = bytearray(68)
            sram[2] = 1
            (case / "sram.bin").write_bytes(sram)
            m = {"sram_sha256": loader_ladder.digest(sram)}
            self.assertEqual(loader_ladder.sram_file(case, m), case / "sram.bin")
            sram[-1] = 1
            (case / "sram.bin").write_bytes(sram)
            with self.assertRaisesRegex(ValueError, "SHA"):
                loader_ladder.sram_file(case, m)

    def test_c30_oracle_rejects_writes_outside_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            case = Path(tmp)
            (case / "ddr_init.bin").write_bytes(b"a" * 64)
            (case / "ddr_expected.bin").write_bytes(b"b" * 4)
            meta = {"c30_step": 5, "ddr_aperture_bytes": 128, "ddr_output_offset": 64,
                    "ddr_expected_sha256": loader_ladder.digest(b"b" * 4)}
            good = b"a" * 64 + b"b" * 4 + bytes(60)
            loader_ladder.check_result(case, meta, good)
            with self.assertRaisesRegex(ValueError, "outside"):
                loader_ladder.check_result(case, meta, b"x" + good[1:])

    def test_clock_and_rung_ladder(self):
        self.assertEqual(loader_ladder.CLOCKS, ("145", "149.976", "150", "166.665", "200"))
        for i in range(1, 7):
            self.assertEqual(loader_ladder.rung({"c30_step": i}, "arbitrary"), i)
        self.assertEqual(loader_ladder.rung({}, "vc-rms"), 4)
        self.assertEqual(json.loads(loader_ladder.plan_json()[0])["step"], 1)


if __name__ == "__main__":
    unittest.main()
