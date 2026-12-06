"""Compute replay-aware sensitivity estimates from the real chat runs."""
import argparse
import json
from pathlib import Path
import re


BOARDS = {"0.8B":24.47,"2B":11.77}


def report(scratch, historical):
    output=[]
    for model, tps in BOARDS.items():
        rows=json.loads((scratch/f"replay-{model}.json").read_bytes())["ngram"]
        old=json.loads((historical/f"bench-{model}.json").read_bytes())["prompts"]
        draft=json.loads((scratch/f"draft-{model}.json").read_bytes())
        baseline=1000/tps
        weights=draft["block_projection_w4_g64_bytes"]+draft["head_w4_g64_bytes"]
        for row in rows:
            m=row["m"]
            rounds=row["rounds"]
            acc=row["accepted"]
            replays=row["replays"]
            wire=(scratch/f"{model}-m{m}.wire").read_text()
            total=sum(map(int,re.findall(r"\(([0-9]+) tokens, gen3-",wire)))
            singles=total-acc
            assert singles>=0 and total>0
            # Vary same-weight verification and replay job costs. No claim
            # that P5 has already measured these ratios.
            low=1000*total/(baseline*(singles+1.25*(rounds+replays))+rounds*0.1)
            high=total*tps/(singles+rounds+replays)
            ref=[]
            for value in old.values():
                ref.extend(next((x["accepted_prefix"] for x in value["mtp"] if x["k"]==m-1),[]))
            result={**row,"model":model,"decode_tokens":total,"single_jobs":singles,
                    "tps_at_1x_jobs":high,"tps_at_1_25x_jobs":low,
                    "replay_rate":replays/rounds if rounds else None}
            if ref:
                tau=1+sum(ref)/len(ref)
                replay=sum(x!=m-1 for x in ref)/len(ref)
                result.update(official_c42_tau=tau,official_c42_replay_rate=replay,
                              official_pl_optimistic_tps=1000*tau/(baseline*(1+replay)+(m-1)*weights/14.124e6),
                              official_xu_cpu_est_tps=1000*tau/(baseline*(1+replay)+(m-1)*draft["median"]["full_head_ms"]))
            output.append(result)
    return output


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("scratch",type=Path)
    p.add_argument("historical",type=Path)
    a=p.parse_args()
    print(json.dumps(report(a.scratch,a.historical),indent=2))
