"""Real-weight draft/target proxy for MTP acceptance. No board access."""
import argparse
import ctypes as ct
import json
from pathlib import Path
import time

import numpy as np
from tools.c24.attention import model, table
from tools.c23_qwen15b_eval import V

EOS = (151643, 151645)

class Draft:
    def __init__(self, lib, weights):
        self.lib = ct.CDLL(str(lib))
        signatures = dict(open=([ct.c_char_p], ct.c_void_p),
                          close=([ct.c_void_p], None), reset=([ct.c_void_p], None),
                          step=([ct.c_void_p, ct.c_uint], ct.POINTER(ct.c_int32)))
        for name, (args, result) in signatures.items():
            fn = getattr(self.lib, "qwen_reference_" + name)
            fn.argtypes, fn.restype = args, result
            setattr(self, name, fn)
        self.rewind = self.lib.c24_draft_rewind
        self.rewind.argtypes = [ct.c_void_p, ct.c_uint]
        self.rewind.restype = ct.c_int
        self.state = self.open(bytes(weights))
        if not self.state:
            raise ValueError("draft model did not load")

    def logits(self, token):
        result = self.step(self.state, token)
        if not result:
            raise ValueError("draft step failed")
        return np.ctypeslib.as_array(result, shape=(V,)).copy()

def probability(logits, vocab):
    score = logits[:vocab].astype(np.float64) / (65536 * 0.8)
    score -= score.max()
    np.exp(score, out=score)
    for i in EOS:
        if i < vocab:
            score[i] = 0
    return score / score.sum()

def pick(logits, vocab):
    scores = logits[:vocab].copy()
    for i in EOS:
        if i < vocab:
            scores[i] = np.iinfo(scores.dtype).min
    return int(scores.argmax())

def replay(draft, target, context, mode, m, vocab, rounds, rng):
    draft.reset(draft.state)
    target.lib.q15_reset(target.state)
    for token in context[:-1]:
        draft.logits(token)
        target.step(token, False)
    current = context[-1]
    cursor = len(context) - 1
    delivery, prefixes, times = [], [], []

    def target_scores(token):
        target.step(token, True)
        return target.score

    draft_count = m - 1
    for _ in range(rounds):
        started = time.monotonic()
        proposals = []
        token = current
        for _ in range(draft_count):
            logits = draft.logits(token)
            q = probability(logits, vocab) if mode == "sample" else None
            token = int(rng.choice(vocab, p=q)) if q is not None else pick(logits, vocab)
            proposals.append((token, q))
        token = current
        accepted = []
        for proposal, q in proposals:
            logits = target_scores(token)
            if mode == "greedy":
                alt = pick(logits, V)
                accept = proposal == alt
            else:
                p = probability(logits, V)
                accept = rng.random() < min(1, p[proposal] / q[proposal])
                if not accept:
                    p[:vocab] = np.maximum(p[:vocab] - q, 0)
                    p /= p.sum()
                    alt = int(rng.choice(V, p=p))
            if not accept:
                token = alt
                break
            accepted.append(proposal)
            token = proposal
        if len(accepted) == draft_count:
            last = token
            logits = target_scores(last)
            token = pick(logits, V) if mode == "greedy" else int(rng.choice(V, p=probability(logits, V)))
            draft.logits(last)
        cursor += len(accepted) + 1
        if draft.rewind(draft.state, cursor):
            raise ValueError("draft prefix rewind failed")
        # Target evaluated only the accepted prefix and one correction/bonus position.
        prefixes.append(len(accepted))
        delivery.extend(accepted + [token])
        current = token
        times.append(time.monotonic() - started)
    return delivery, prefixes, times

def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("library", "weights", "draft_library", "draft_weights", "prompts", "out"):
        p.add_argument("--" + key.replace("_", "-"), type=Path, required=True)
    p.add_argument("--rounds", type=int, default=6)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    draft = Draft(args.draft_library, args.draft_weights)
    target = model(args, 0)
    inputs = {row["name"]: row["ids"] for row in json.loads(args.prompts.read_text())}
    rows, detail = [], []
    try:
        for i, (task, name) in enumerate((("zh", "p1"), ("code", "fib"), ("en", "p2"))):
            greedy = {}
            for mode in ("greedy", "sample"):
                for vocab in (V, 32768):
                    for m in (2, 4, 8):
                        start = time.monotonic()
                        rng = np.random.default_rng(241220 + 1000*i + 100*(mode=="sample") + m)
                        ids, counts, times = replay(draft, target, inputs[name], mode, m, vocab, args.rounds, rng)
                        if mode == "greedy":
                            for baseline in greedy.values():
                                overlap = min(len(ids), len(baseline))
                                if ids[:overlap] != baseline[:overlap]:
                                    raise ValueError("greedy output changed with speculation")
                            greedy[m, vocab] = ids
                        rows.append(dict(task=task, prompt=name, sampling=mode,
                                         draft_vocab=vocab, target_vocab=V, m=m, proposals_per_round=m-1, rounds=len(counts),
                                         accepted=sum(counts), delivered=len(ids), tau=len(ids)/len(counts),
                                         elapsed_s=time.monotonic()-start,
                                         decode_s=sum(times), p95_round_s=float(np.quantile(times,.95)),
                                         p95_amortized_token_s=float(np.quantile(
                                             [d/(n+1) for d,n in zip(times,counts)],[.95])[0])))
                        detail.append(dict(**rows[-1], prefixes=counts, round_seconds=times, ids=ids))
                        table(args.out / "speculation.csv", rows)
                        (args.out / "rounds.json").write_text(json.dumps(detail, indent=2) + "\n")
                        print(rows[-1], flush=True)
    finally:
        draft.close(draft.state)
        target.lib.q15_close(target.state)

if __name__ == "__main__":
    main()
