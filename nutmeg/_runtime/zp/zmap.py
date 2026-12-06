"""UQ front E (22 Nov 2026): the theory coordinate z' for a multi-world G4. New file; the stock G4 source is unchanged.

z' = e_name[n] + e_release[r] + e_tune[t] + D(d) - D(0)          (training worlds: labels + GIVEN dial vector d)
z' = a free vector                                                  (adaptation: no label)

Injections (last layer zero at start, so an installed model computes stock G4 exactly):
  C: zc(z') [B, 256] added to every input position of TopoModel76 (i1, i2, s, species tokens, EOS);
  K: zk(z') [B, 128] added to K's per-event vector s (BRCEncoder forward and chooser63.count_encode, k85's hook).
The label tables and D start random and small; only the injections' last layers start at zero (a zero table times a zero
layer would have zero gradient for both, for ever).

Per-row batch data (never module state; every row rebuild keeps them):
  zp_world [B] int64    index into the world registry (zp.worlds), -1 = no label (free z' row)
  zp_dial  [B, 1, D]    dial vector in units of each dial's 1 sigma (3-D on purpose: t29.trim cuts any 2-D per-row
                         tensor whose width equals the slot capacity M)
  zp_free  [B, 1, Z]    free z' (used where zp_world == -1)
"""
from __future__ import annotations

import torch
import torch.nn as nn

VERSION = 'zp-v1'


class Injection(nn.Module):
    """z' [B, Z] -> [B, width]; MLP with a zero last layer."""

    def __init__(self, zdim, width, hidden=None):
        super().__init__()
        hidden = hidden or width
        self.net = nn.Sequential(nn.Linear(zdim, hidden), nn.GELU(), nn.Linear(hidden, width))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z):
        return self.net(z)


class ZMap(nn.Module):
    """Labels + dial vector -> z'. Each label part has its own table; a world picks one row of each.

    names, releases, tunes: lists of strings (the vocabularies); world_parts: LongTensor [n_worlds, 3] of indices into them.
    """

    def __init__(self, names, releases, tunes, world_parts, ndial, zdim=16, dial_hidden=64, init_std=0.1):
        super().__init__()
        self.vocab = dict(name=list(names), release=list(releases), tune=list(tunes))
        self.zdim, self.ndial = int(zdim), int(ndial)
        self.e_name = nn.Embedding(len(names), zdim)
        self.e_release = nn.Embedding(len(releases), zdim)
        self.e_tune = nn.Embedding(len(tunes), zdim)
        for e in (self.e_name, self.e_release, self.e_tune):
            nn.init.normal_(e.weight, 0.0, init_std)
        self.dial = nn.Sequential(nn.Linear(ndial, dial_hidden), nn.GELU(), nn.Linear(dial_hidden, zdim))
        wp = torch.as_tensor(world_parts, dtype=torch.long)
        assert wp.ndim == 2 and wp.shape[1] == 3, wp.shape
        self.register_buffer('world_parts', wp, persistent=True)

    def label_z(self, world):
        """world [B] int64 >= 0 -> [B, Z] (labels only)."""
        p = self.world_parts[world]
        return self.e_name(p[:, 0]) + self.e_release(p[:, 1]) + self.e_tune(p[:, 2])

    def dial_z(self, dial):
        """dial [B, D] -> D(d) - D(0) [B, Z]; exactly zero rows where d == 0."""
        out = self.dial(dial) - self.dial(torch.zeros_like(dial[:1]))
        return torch.where((dial != 0).any(-1, keepdim=True), out, torch.zeros_like(out))

    def forward(self, world, dial, free=None):
        """world [B] (-1 = free row), dial [B, 1, D] or [B, D], free [B, 1, Z] / [B, Z] or None -> z' [B, Z]."""
        dial = dial.reshape(len(world), self.ndial).to(self.e_name.weight)
        assert dial.shape[1] == self.ndial, (dial.shape, self.ndial)
        lab = world >= 0
        z = self.label_z(world.clamp_min(0)) + self.dial_z(dial)
        if free is not None:
            free = free.reshape(len(world), self.zdim).to(z)
            z = torch.where(lab[:, None], z, free)
        else:
            assert bool(lab.all()), 'rows without a label need a free z'
        return z


def n_params(mod):
    return sum(p.numel() for p in mod.parameters())
