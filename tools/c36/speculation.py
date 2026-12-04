"""Exercise C36's reference commit checkpoints with real MTP and the C99 relay."""
import ctypes as ct

import numpy as np

from tools.c26.reference import Model, State
from tools.c28.decode_gold import state_bytes
from tools.c29.ps_trace import Relay, Visible, candidates, failing_write


def fork(state):
    result = State()
    result.pos = state.pos
    result.linear = state.linear.copy()
    result.kv = {key: list(rows) for key, rows in state.kv.items()}
    return result


class Replay:
    def __init__(self, model, library, steps):
        self.model = model
        self.library = library
        self.steps = steps
        self.draft = State()
        self.draft.pos = 1
        self.last_hidden = None
        self.pending = {}
        self.results = []

    def observe(self, pos, token, next_token, hidden, state):
        current = state_bytes(state)
        for expect in self.pending.pop(pos, ()):
            if current != expect:
                raise ValueError("verified MTP prefix differs from the C36 sequential checkpoint")
        if self.last_hidden is not None:
            self.model.draft(token, self.last_hidden, self.draft, output=False)
        self.last_hidden = hidden.copy()
        if pos+2 >= self.steps:
            return
        _, draft_logits = self.model.draft(next_token, hidden, fork(self.draft))
        proposal = int(np.argmax(draft_logits))
        self.verify(pos, next_token, proposal, state, current)
        if pos == 0:
            self.verify(pos, next_token, proposal, state, current, force_reject=True)

    def verify(self, pos, first, proposal, state, current, force_reject=False):
        relay = Relay(self.library)
        relay.epoch = pos+1
        relay.vis = Visible(relay.epoch, (pos+1)&1, (pos+1)&1, state.pos, self.draft.pos)
        before = relay.vis.values()
        shadow = fork(state)
        _, logits = Model.step(self.model, first, shadow)
        expected = relay.top(candidates(logits))[0]
        if force_reject:
            proposal = (expected+1) % len(logits)
        one = state_bytes(shadow)
        Model.step(self.model, proposal, shadow)
        verified = state_bytes(shadow)
        tx = relay.tx(2)
        accepted = proposal == expected
        if accepted:
            relay.complete(tx, 2, 2)
            self.pending.setdefault(pos+2, []).append(verified)
        else:
            for ticket in (1, 2, 3):
                if relay.lib.c29_retire(ct.byref(tx), tx.epoch, ticket, 1):
                    raise ValueError("C99 relay failed to retire a verification write")
            if relay.lib.c29_irq(ct.byref(tx), tx.epoch, 1):
                raise ValueError("C99 relay failed to acknowledge completion")
            relay.publish(tx, 1, 1, expect=-2)
            if relay.vis.values() != before:
                raise ValueError("rejected MTP advanced the visible state")
            retry = relay.tx(1)
            if relay.lib.c29_retire(ct.byref(retry), tx.epoch, 1, 1) == 0:
                raise ValueError("stale completion was accepted")
            restored = fork(state)
            _, retried = Model.step(self.model, first, restored)
            if not np.array_equal(retried.view("<u4"), logits.view("<u4")) or state_bytes(restored) != one:
                raise ValueError("one-token replay differs after rejection")
            relay.complete(retry, 1, 1)
            self.pending.setdefault(pos+1, []).append(one)
        if not failing_write(relay) or state_bytes(state) != current:
            raise ValueError("failed or speculative write changed the committed checkpoint")
        self.results.append(dict(position=pos, proposed=proposal, target=expected,
                                 forced_reject=force_reject, accepted=accepted,
                                 committed_prefix=2 if accepted else 1,
                                 committed_state_unchanged_until_publish=True))

    def finish(self):
        if self.pending or not any(r["accepted"] for r in self.results):
            raise ValueError("missing accepted MTP branch or sequential suffix")
        return self.results
