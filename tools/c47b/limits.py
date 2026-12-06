"""Drive 512/1024 output tokens independently of model EOS."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile


def run(binary,tokenizer,count):
    incoming,queries=os.pipe()
    replies,outgoing=os.pipe()
    try:
        with tempfile.TemporaryFile() as output:
            p=subprocess.Popen([binary,"--mock","--tokenizer",tokenizer,"--mtp","1",
                                "--prefill-chunk","auto","--max-ctx","2048","--max-new-tokens",str(count)],
                stdin=subprocess.PIPE,stdout=output,pass_fds=(queries,replies),
                env=os.environ|{"CHAT_ORACLE_QUERY":str(queries),"CHAT_ORACLE_REPLY":str(replies)})
            os.close(queries);os.close(replies)
            p.stdin.write(b"Write bubble sort.\n/quit\n");p.stdin.close()
            seen=[]
            with os.fdopen(incoming) as req,os.fdopen(outgoing,"w",buffering=1) as ans:
                for line in req:
                    assert line.startswith(("S ","P ")),line
                    seen.append(line.strip())
                    print(19,file=ans)
            assert p.wait(timeout=10)==0
            output.seek(0);text=output.read().decode()
            assert "4"*count+"\n" in text
            assert f"({count} tokens," in text and "prefill_chunk=4" in text
            assert seen[-1]=="S 248046"
            print(f"PASS max-new-tokens {count}: full output and a single closing token")
    finally:
        for fd in (incoming,queries,replies,outgoing):
            try: os.close(fd)
            except OSError: pass


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("binary",type=Path);p.add_argument("tokenizer",type=Path)
    a=p.parse_args()
    for limit in (512,1024): run(a.binary,a.tokenizer,limit)
