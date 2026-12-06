"""UQ front E: open-catalog remnants in TRAINING, as the open-remnant scoring adapter (open_remnant91.integration) treats them.

The G4 trainer builds K's slot identity from the stock 277-class V12 table (FS.enc_inputs_mb: table[classes]), so a row whose
remnant is an open-catalog nucleus (class >= 277) cannot enter as is. The adapter (k_input_builder) gives K the PHYSICAL
nucleus's V12 identity row (v12_identity_table) and the stock PROXY class everywhere else in K, and gives C the physical
class. Same here, without touching the builder process:
  shards (to_proxy):   classes of the remnant slot (the last valid slot) -> proxy class; zp_rem_phys [N] = physical class,
                       -1 for stock remnants. Mass fields of the slot stay physical (as in the adapter).
  trainer (main loop): enc[0][r, n-1] = ext[phys] + support projection (as enc_inputs_mb)   (open_identity)
                       C rows: classes[r, n-1] = phys                (c_rows)
"""
from __future__ import annotations

import torch

STOCK = 277


def to_proxy(d, proxy):
    """Ragged or padded shard dict in place: remnant classes >= STOCK -> proxy; adds zp_rem_phys. Returns the count.
    Idempotent: a dict that already carries zp_rem_phys is left as it is (a second pass would erase the physical classes)."""
    if 'zp_rem_phys' in d:
        return int((d['zp_rem_phys'] >= 0).sum())
    if 'off' in d and d['classes'].dim() == 1:                     # ragged: slot keys flat, offsets per row
        off = d['off']; last = off[1:] - 1
        c = d['classes'].long()
        phys = c[last].clone()
        isopen = phys >= STOCK
        d['zp_rem_phys'] = torch.where(isopen, phys, torch.full_like(phys, -1)).to(torch.int32)
        c[last[isopen]] = proxy[phys[isopen]]
        d['classes'] = c.to(d['classes'].dtype)
        return int(isopen.sum())
    n = d['slot_mask'].sum(1)
    ar = torch.arange(len(n))
    c = d['classes'].long()
    phys = c[ar, n - 1].clone()
    isopen = phys >= STOCK
    d['zp_rem_phys'] = torch.where(isopen, phys, torch.full_like(phys, -1)).to(torch.int32)
    c[ar[isopen], (n - 1)[isopen]] = proxy[phys[isopen]]
    d['classes'] = c.to(d['classes'].dtype)
    return int(isopen.sum())


class OpenRows:
    def __init__(self, m, table, catalog):
        from open_remnant91.integration import v12_identity_table
        self.ext = v12_identity_table(m, table, catalog).detach()  # [n_open_catalog, W]: stock rows + appended nuclei
        self.m = m
        self.n = int(table.shape[0])

    def open_identity(self, enc, bt):
        if 'zp_rem_phys' not in bt:
            return enc
        ph = bt['zp_rem_phys'].long()
        rows = (ph >= 0).nonzero().flatten()
        if not len(rows):
            return enc
        n = bt['slot_mask'].sum(1).long()
        j = n[rows] - 1
        ident = enc[0].clone()
        # exactly fastsc.enc_inputs_mb's identity for these slots, with the physical nucleus's V12 row (as the adapter)
        fixed = bt['fixed_mass'][rows, j].float()
        var = bt['variable'][rows, j]
        sup = self.m.support_projection(torch.stack((torch.log1p(fixed), var.to(fixed)), -1).to(self.ext))
        ident[rows, j] = (self.ext[ph[rows]] + sup).to(ident)
        return (ident,) + tuple(enc[1:])

    @staticmethod
    def c_rows(bt):
        if 'zp_rem_phys' not in bt:
            return bt
        ph = bt['zp_rem_phys'].long()
        rows = (ph >= 0).nonzero().flatten()
        if not len(rows):
            return bt
        n = bt['slot_mask'].sum(1).long()
        c = bt['classes'].clone()
        c[rows, n[rows] - 1] = ph[rows].to(c.dtype)
        return dict(bt, classes=c)
