"""Test 64: exact half-batch gradient accumulation (SC_ACCUM=k, default 1 = off). fastsc.StreamProducer.produce draws the
update's rows exactly as before (same generator, same stream, same 9-10 GeV actual-row check), then, on the non-chunked
path, splits them into k contiguous parts finished separately (fastsc.finish, natural trim). The trainer already sums every
chunk's loss / B and backpropagates per chunk, so the gradient is the full-batch gradient (float summation order only).
Process-local and idempotent; install in the training process and in the builder process."""
from __future__ import annotations

import os

import torch

_done = {}


def install(FS):
    k = int(os.environ.get('SC_ACCUM', '1'))
    if k <= 1 or _done.get(id(FS)):
        return
    base = FS.StreamProducer.produce

    @torch.no_grad()
    def produce(self):
        if self.chunked:
            return base(self)
        rows = self.stream.draw(self.batch, self.gen)
        e0 = float(rows['initial_p4'][:, 0, 0].max())        # actual-row support check, every update (as fastsc)
        if not e0 < 9.0:
            raise RuntimeError(f'streamed row with projectile energy {e0} GeV >= 9: the 9-10 GeV exclusion is violated')
        n = next(iter(rows.values())).shape[0]
        edges = [n * i // k for i in range(k + 1)]
        out = []
        for a, b in zip(edges[:-1], edges[1:]):
            r = {kk: v[a:b] for kk, v in rows.items()}
            out.append(FS.finish(self.m, self.table, r, None, self.rule, self.switch, trim_natural=True))
        return out
    FS.StreamProducer.produce = produce
    _done[id(FS)] = True
