
from pathlib import Path
import json
import tempfile
import unittest

from tools.c30.loader_ladder import digest, read_case
from tools.c32.cast import program


class C32Package(unittest.TestCase):
    def test_three_cast_entries_and_width(self):
        for mode,words in (("fast",10),("wide",40),("guarded",58)):
            micro,entries=program(mode)
            self.assertEqual(len(micro),4*words)
            self.assertEqual(list(entries.values()),[0])

    def test_sc_requires_declared_whole_word_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            meta=dict(c30_step=5,ddr_aperture_bytes=256,ddr_output_offset=64,ddr_read_bytes=0,ddr_write_bytes=64)
            for entry,blob in (("ddr_init",bytes(64)),("ddr_expected",bytes(64)),
                               ("npc",bytes(4)),("vc",bytes(4)),("sc",bytes(4))):
                (p/f"{entry}.bin").write_bytes(blob)
                meta[entry+"_sha256"]=digest(blob)
            def save():
                (p/"case.json").write_text(json.dumps(meta))
            save()
            self.assertEqual(read_case(p)[0],meta)
            (p/"sc.bin").write_bytes(b"bad")
            with self.assertRaisesRegex(ValueError,"SHA-256"):
                read_case(p)
            meta["sc_sha256"]=digest(b"bad")
            save()
            with self.assertRaisesRegex(ValueError,"extent"):
                read_case(p)
            del meta["sc_sha256"]
            save()
            with self.assertRaisesRegex(ValueError,"undeclared"):
                read_case(p)


if __name__=="__main__":
    unittest.main()
