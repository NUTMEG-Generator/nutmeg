"""Test 90 (18 Nov 2026): install the non-recurrent trunk (trunk90.CausalTrunk90) in K. New file; source76 / source85 unchanged.

install(mdl) switches a built K instance (cfg65.PRET65B = arm B / O65B, optionally with G3's k89 / k128 installed first) to a
subclass whose mixin K90 sits first in the MRO, and replaces mdl.gru (the 2-layer GRU) by CausalTrunk90 with the same input
and output widths. Nothing else in K changes: the GRU input vector x_j (pret31.gru_inputs + rec49 + en50 columns), every head,
the attention pool, the router (and k89's offsets), the chooser, S0P groups, the object order, the exact-closure chart and
every likelihood term are G2's / G3's. The module keeps the attribute name `gru`, so every call site (teacher forcing through
_rec_gru_seq, sampling through _g50_step), the optimiser's muP groups, the guard's module groups and the probes find it.

The mixin overrides exactly three call sites:
  nll(enc, geo, ...)        puts the context memory (k90_memory(enc)) into geo['_k90m'], geo['_k90mm'] for the trunk's prefix
  _rec_gru_seq(x, geo)      pret50's teacher-forced trunk call (x + rec49 / en50 columns), with the memory passed on; aux65's
                            heads-only second pass (geo['_a65']) is kept exactly
  _c63_encode_smp / _g50_step   the sampler: memory stashed at the encoder call, pret50's one-step call with the memory
Interfaces for later K88 pieces (not used in the first K90 runs, DESIGN in RESULTS90):
  k90_memory(enc)  -> (memory [B, K, W], mask [B, K]); G2 / G3: the frozen V12 memory rows enc[3], enc[4]. K88's genuine
                      memory tokens enter by returning them here (they are also what K's slot encoder cross-attends).
  per-slot identity   enters through K's encoder inputs enc[0] (V12 rows); K88's attr_net replaces enc[0] upstream (K88Ctx)
                      without touching the trunk.
With mode='mixin' the GRU is kept and only the call sites are rerouted: then K's losses and draws must be bitwise G2's (the
check of the call sites, check90.py)."""
from __future__ import annotations

import os

import torch
import torch.nn as nn

import trunk90 as T90

VERSION = T90.VERSION
E = os.environ.get


def env_opts():
    """SC_K90_* switches (recorded in the contract): layers, heads, MLP multiplier, output gain (learned unless fixed),
    memory prefix on / off."""
    return dict(layers=int(E('SC_K90_L', '4')), heads=int(E('SC_K90_H', '8')), ff_mult=int(E('SC_K90_FF', '4')),
                out_gain=float(E('SC_K90_GAIN', '0.35')), learn_gain=E('SC_K90_GAINFIX', '0') != '1',
                mem=E('SC_K90_MEM', '1') == '1')


class K90:
    """Mixin, first in the MRO."""
    k90 = True
    k90_mem = True

    # ---------------------------------------------------------------------------------------------- interfaces
    def k90_memory(self, enc):
        if not self.k90_mem:
            return None, None
        return enc[3], enc[4]

    def _k90_call(self, xin, hx, m, mm):
        if isinstance(self.gru, nn.GRU):                # mode 'mixin': the original GRU through the K90 call sites
            return self.gru(xin, hx)
        return self.gru(xin, hx, m, mm)

    # ---------------------------------------------------------------------------------------------- teacher forcing
    def nll(self, enc, geo, aux=0.0, diag=False):
        m, mm = self.k90_memory(enc)
        had = '_k90m' in geo
        if m is not None:
            geo['_k90m'], geo['_k90mm'] = m, mm
        try:
            return super().nll(enc, geo, aux=aux, diag=diag)
        finally:
            if not had:
                geo.pop('_k90m', None); geo.pop('_k90mm', None)

    def _rec_gru_seq(self, x, geo):
        a = geo.get('_a65')
        if a is not None:                               # aux65 heads-only pass: the detached trunk outputs, as aux65.AuxHeads
            return a[2], None
        F = torch.cat((geo['rec'].double(), self._x50_tf(geo).double()), -1)       # pret50.PRET._rec_gru_seq's columns
        return self._k90_call(torch.cat((x, F.to(self.dt)), -1), None, geo.get('_k90m'), geo.get('_k90mm'))

    # ---------------------------------------------------------------------------------------------- sampler
    def _c63_encode_smp(self, enc, chart):
        self._k90_smp = self.k90_memory(enc)
        return super()._c63_encode_smp(enc, chart)

    def _g50_step(self, x, hidden, p, j, mask, n, W, kmag, b, chart):
        import en50
        import rec49
        F = [rec49.step_rec(p, j, mask, n, W, kmag)]              # pret50.PRET._g50_step's columns, in its order
        if self.e50:
            F.append(en50.b_fourier(b.double()))
        if self.w50:
            ls, ok = self._lep_smp
            F.append(en50.step_wl(p, j, W, kmag, ls, ok))
        F64 = torch.cat(F, -1)
        m, mm = getattr(self, '_k90_smp', None) or (None, None)
        return self._k90_call(torch.cat((x, F64.to(self.dt)), -1)[:, None], hidden, m, mm)


def build_trunk(mdl, opts=None, seed=9001):
    """CausalTrunk90 with mdl.gru's input / output widths (own forked RNG: the global stream is untouched)."""
    o = dict(env_opts() if opts is None else opts)
    o.pop('mem', None)
    g = mdl.gru
    W = int(mdl.step.embedding_dim)
    mem_w = int(mdl.encoder.memory_proj.in_features)
    assert g.input_size >= 3 * W, (g.input_size, W)
    dev = g.weight_ih_l0.device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        t = T90.CausalTrunk90(g.input_size, g.hidden_size, s_cols=(2 * W, 3 * W), s_width=W, mem_width=mem_w, n_mem=3, **o)
    return t.to(dev)


def install(mdl, opts=None, mode='trunk', seed=9001):
    """mode 'trunk': replace the GRU by CausalTrunk90; mode 'mixin': keep the GRU (call-site check). Returns the contract
    record."""
    assert not getattr(mdl, 'k90', False), 'k90 already installed'
    assert mode in ('trunk', 'mixin')
    for need in ('_x50_tf', '_c63_encode_smp', 'e50', 'w50', 'rec'):
        assert hasattr(mdl, need), ('k90: K lacks', need, '(expected cfg65.PRET65B / O65B)')
    assert isinstance(mdl.gru, nn.GRU)
    o = dict(env_opts() if opts is None else opts)
    gru_params = sum(p.numel() for p in mdl.gru.parameters())
    if mode == 'trunk':
        mdl.gru = build_trunk(mdl, o, seed=seed)
    base = type(mdl)
    mdl.__class__ = type(base.__name__ + 'K90', (K90, base), dict(__module__=__name__))
    mdl.k90_mem = bool(o.get('mem', True))
    rec = dict(version=VERSION, mode=mode, seed=int(seed), mem=mdl.k90_mem, gru_params=int(gru_params),
               trunk_params=int(sum(p.numel() for p in mdl.gru.parameters())))
    if mode == 'trunk':
        rec['trunk'] = mdl.gru.cfg
    mdl._k90_rec = rec
    return rec


def contract_record(mdl):
    return getattr(mdl, '_k90_rec', None)
