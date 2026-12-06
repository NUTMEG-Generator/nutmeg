"""Test 88 one-component ladder (16-17 Nov 2026): K88's four replaced inputs switchable one at a time on top of G2's K.
Beside k88.py; k88.py, source76 and the existing arms (SC_K88=1) are not edited and behave as before.

    SC_K88_PARTS = comma list out of  id, mem, xcls, ch   ('' or 'none' = G2's K, nothing installed)

  id    per-slot identity = attr_net(attributes, support) (k88.K88Ctx.attr_net) instead of V12's frozen table row + support
        projection. Memory tokens, memory mask and scalars stay V12's.
  mem   the three memory tokens = init_net / s_net of the invariant initial-state inputs, the scalars (log p*, log W), the
        K88 memory mask, and init_tok added to the per-event vector s (k88._forward88, k88._count_encode88). Identity rows
        stay V12's.
  xcls  mdl.xcls62 = k88.XCls88 (deep-set composite-class embedding) instead of the nn.Embedding.
  ch    mdl.ch63 = k88.Chooser88 (attribute-scored chooser) instead of chooser63.Chooser.

Construction (install): K88Ctx (attr_net, init_net, s_net), InitTok88 and XCls88 are ALWAYS built, in k88.install's order
under the same forked RNG and seed, and Chooser88 under its own seed, so every selected component starts with exactly the
weights it has in K88; unselected ones are dropped before registration (no parameter, no state-dict key, no Adam entry).
All four parts = k88.install bitwise (same modules, key order, class PRET65BK88, initial weights); no part = G2 (the
function returns the model untouched and install_data leaves the batch builder alone).

Data (install_data): the hybrid batch builder returns
    (slot attributes [B, M, 44] if id else V12 identity [B, M, cw],  modes,  slot mask,
     initial raw [B, 2, 47] if mem else V12 memory [B, 3, cw],  K88 memory mask if mem else V12's,
     s raw [B, 12] if mem else V12 scalars [B, 2])
and K88CtxP maps each element by its input width inside the model class's nll / sample (k88.k88_class). xcls / ch need
no data change. Contract: contract['k88parts'] = k88.contract_record() + parts (only when a part is on). Evaluation tools
(eval88) are not wired for partial models: the ladder reads training-side records only."""
from __future__ import annotations

import os
import types

import torch

import k88

ALL = ('id', 'mem', 'xcls', 'ch')


def canon(parts):
    """Parts as a tuple in the canonical order (id, mem, xcls, ch) from a string / iterable; '' / 'none' / None = ()."""
    if parts is None:
        return ()
    if isinstance(parts, str):
        parts = [x.strip() for x in parts.replace('+', ',').split(',') if x.strip() and x.strip().lower() != 'none']
    bad = [p for p in parts if p not in ALL]
    assert not bad, f'SC_K88_PARTS: unknown part(s) {bad} (allowed: {ALL})'
    return tuple(p for p in ALL if p in parts)


def env_parts():
    """Parts from SC_K88_PARTS (unset = the switch is off: (), and the caller keeps SC_K88's behaviour)."""
    v = os.environ.get('SC_K88_PARTS')
    if v is None:
        return ()
    assert os.environ.get('SC_K88', '0') != '1', 'SC_K88_PARTS and SC_K88=1 are exclusive (all four parts = SC_K88=1)'
    return canon(v)


class K88CtxP(k88.K88Ctx):
    """k88.K88Ctx with only the selected nets kept (attr_net for id; init_net and s_net for mem). All three are built first,
    in K88Ctx's order, so the kept ones start as in K88. forward maps each encoder input by its width: raw K88 inputs for
    the selected parts, V12 inputs (passed through) for the others. With both parts it is K88Ctx.forward exactly."""

    def __init__(self, cw, hidden=128, affine=True, parts=ALL):
        super().__init__(cw, hidden=hidden, affine=affine)
        self.has_id, self.has_mem = 'id' in parts, 'mem' in parts
        assert self.cw not in (k88.F_SLOT, k88.F_INIT), 'V12 width equals a raw K88 width: inputs cannot be told apart'
        if not self.has_id:
            del self.attr_net
        if not self.has_mem:
            del self.init_net
            del self.s_net

    def forward(self, enc):
        if isinstance(enc, k88.Mapped88):                             # already mapped (a nested nll / sample call)
            return enc
        x, modes, slot, mem, mm, sc = enc
        want = (k88.F_SLOT if self.has_id else self.cw, k88.F_INIT if self.has_mem else self.cw, k88.F_S if self.has_mem else 2)
        got = (x.shape[-1], mem.shape[-1], sc.shape[-1])
        if got != want:
            raise RuntimeError(f'K88 parts (id={self.has_id}, mem={self.has_mem}) got encoder inputs of widths {got} (slot, '
                               f'memory, scalars); expected {want}: this process does not build the hybrid inputs; call '
                               'k88parts.install_data(fastsc, t29) with the same SC_K88_PARTS before building batches')
        if self.has_id:
            identity = self.attr_net(x.to(self.attr_net[0].weight.dtype))
        else:
            identity = x
        if self.has_mem:
            dt = self.init_net[0].weight.dtype
            memory = torch.cat((self.init_net(mem.to(dt)), self.s_net(sc.to(dt))[:, None]), 1)
            scalars = sc[:, :2].to(dt)
        else:
            memory, scalars = mem, sc
        return k88.Mapped88((identity, modes, slot, memory, mm, scalars))


def install(mdl, catalog, seed=k88.SEED, parts=None, ln=None):
    """The selected K88 components on a built O65B K (before stab70 / the optimiser), as k88.install does for all four.
    parts None = SC_K88_PARTS. Returns the model; with no part it is returned untouched (G2's K)."""
    parts = env_parts() if parts is None else canon(parts)
    if not parts:
        return mdl
    k88.set_table(k88.catalog_table(catalog))
    enc = mdl.encoder
    cw, width = enc.memory_proj.in_features, enc.memory_proj.out_features
    dev = enc.memory_proj.weight.device
    gs = k88.group_structure('cpu')
    with torch.random.fork_rng(devices=[]):                       # k88.install's block: same seed, same construction order
        torch.manual_seed(int(seed))
        ln = ln or k88.ln_mode()
        ctx = K88CtxP(cw, affine=(ln == 'affine'), parts=parts)
        tok = k88.InitTok88(cw, width)
        xo = mdl.xcls62.weight.shape[1] if hasattr(mdl, 'xcls62') else None
        xc = k88.XCls88(gs, xo) if xo else None
    mapped = ('id' in parts) or ('mem' in parts)
    if mapped:
        mdl.add_module('k88ctx', ctx.to(dev))
    if 'mem' in parts:
        enc.add_module('init_tok', tok.to(dev))
        enc.forward = types.MethodType(k88._forward88, enc)
        k88._patch_count_encode()
    n_tok = int(enc.norm.normalized_shape[0])
    if 'ch' in parts:
        mdl.ch63 = k88.Chooser88(mdl.ch63, n_tok, gs)
    if 'xcls' in parts:
        assert xc is not None, 'part xcls needs a model with xcls62 (SC_XSCLS62=1)'
        mdl.xcls62 = xc.to(dev)
    if mapped:
        mdl.__class__ = k88.k88_class(type(mdl))                  # nll / sample map the hybrid inputs at the class level
    if parts == ALL:
        mdl.k88 = k88.VERSION
    mdl.k88parts = parts
    mdl.k88_ln = ln
    return mdl


def mix(e0, raw, parts):
    """Hybrid encoder inputs from V12's (e0, may be None when unused) and K88's raw ones (raw)."""
    i, m_ = 'id' in parts, 'mem' in parts
    return ((raw if i else e0)[0], (raw if i else e0)[1], (raw if i else e0)[2],
            (raw if m_ else e0)[3], (raw if m_ else e0)[4], (raw if m_ else e0)[5])


def make_builders(parts, enc_mb0, enc0, trim):
    """(enc_inputs_mb, enc_inputs) replacements for fastsc.enc_inputs_mb / t29.enc_inputs given the ORIGINAL (V12)
    functions. With id and mem both on they are k88.install_data's functions (raw inputs only, V12 never evaluated)."""
    parts = canon(parts)
    both = 'id' in parts and 'mem' in parts

    @torch.no_grad()
    def enc_inputs_mb(m, table_, bt, Mb):
        M = bt['slot_mask'].shape[1]
        if both:
            return trim(bt, Mb, M), k88.raw_enc(bt, Mb), Mb
        btt, e0, Mb0 = enc_mb0(m, table_, bt, Mb)
        assert Mb0 == Mb
        return btt, mix(e0, k88.raw_enc(bt, Mb), parts), Mb

    @torch.no_grad()
    def enc_inputs(m, table_, tab, idx):
        bt = {k: v[idx] for k, v in tab.items() if torch.is_tensor(v)}
        M = bt['slot_mask'].shape[1]
        Mb = int(bt['slot_mask'].sum(1).max())
        if both:
            return trim(bt, Mb, M), k88.raw_enc(bt, Mb), Mb
        btt, e0, Mb0 = enc0(m, table_, tab, idx)
        assert Mb0 == Mb
        return btt, mix(e0, k88.raw_enc(bt, Mb), parts), Mb
    enc_inputs_mb._k88 = enc_inputs._k88 = True
    enc_inputs_mb._k88parts = enc_inputs._k88parts = parts
    return enc_inputs_mb, enc_inputs


def install_data(FS=None, t29=None, parts=None):
    """Route fastsc.enc_inputs_mb and t29.enc_inputs through the hybrid builder in this process. Only id / mem change the
    data; with neither the builder is left untouched (G2's). Idempotent for the same parts."""
    parts = env_parts() if parts is None else canon(parts)
    if not ('id' in parts or 'mem' in parts):
        return
    T = t29 or __import__('t29')
    for mod, name in ((FS, 'enc_inputs_mb'), (t29, 'enc_inputs')):
        if mod is None:
            continue
        cur = getattr(mod, name)
        if getattr(cur, '_k88parts', None) is not None:
            assert cur._k88parts == parts, (cur._k88parts, parts)
            continue
        assert not getattr(cur, '_k88', False), f'{name} already carries the full K88 hook (SC_K88=1)'
    mb0 = FS.enc_inputs_mb if FS is not None else None
    e0 = T.enc_inputs
    if FS is not None and getattr(mb0, '_k88parts', None) is None:
        FS.enc_inputs_mb = make_builders(parts, mb0, e0, T.trim)[0]
    if t29 is not None and getattr(e0, '_k88parts', None) is None:
        t29.enc_inputs = make_builders(parts, mb0, e0, T.trim)[1]


def contract_record(parts=None):
    """contract['k88parts']: k88's record (attribute table hash, widths, K88s switches when set) + the parts."""
    parts = env_parts() if parts is None else canon(parts)
    return dict(k88.contract_record(), parts=list(parts))


def new_modules(mdl):
    """Top-level parameter prefixes that belong to the installed parts (for readouts and checks)."""
    parts = getattr(mdl, 'k88parts', ())
    out = []
    if 'id' in parts:
        out.append('k88ctx.attr_net')
    if 'mem' in parts:
        out += ['k88ctx.init_net', 'k88ctx.s_net', 'encoder.init_tok']
    if 'xcls' in parts:
        out.append('xcls62')
    if 'ch' in parts:
        out.append('ch63')
    return out
