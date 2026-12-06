"""Speed study (test33_speed): cfg33.geometry with the SAME numerics and fewer kernel launches / host syncs.

Bitwise contract: every entry of geometry() equals cfg33.geometry()'s on the same batch (checked key by key in eq33.py).
Changes (each one exact by construction):
 1. cluster candidates (geom31.rule_nodes, rules nnX / nn2X / nn3X) for ALL splits in one pass instead of a Python loop over
    j (~30 iterations x ~30 kernels per call). The distance matrix of the prefix 0..j-1 is the [j, j] block of the full
    matrix (same elementwise formula on the same inputs), the per-split top-k runs over the full row with +inf outside the
    prefix, and the per-split sorted / deduplicated candidate list is the LAST L_j entries of the full sorted row (the extra
    entries are all zero bitmasks, which sort first). Other rules fall back to geom31.rule_nodes.
 2. the candidates are computed ONCE per batch and shared by geom31.tf_clusters and geom32.tf_switch (both called
    rule_nodes(p, m, mask, rule) on identical inputs). The two functions are geom31 / geom32's own source with one line
    each patched (an optional precomputed `_nodes` argument; patch33-style exact source patching).
 3. constant tensors that the original code rebuilt from Python lists on every call (one pageable host->device copy, i.e.
    a device synchronisation, each): brc.inverse_boost_matrix's sign flip, geom29's +z default direction, inv33's
    Fourier frequencies, the shared fourier() frequencies. Same values, cached per (device, dtype).
install() applies 3 to the imported modules (process-local; the files on disk are untouched)."""
from __future__ import annotations

import inspect
import math
import textwrap

import torch

import cfg32 as C32
import geom29 as G
import geom31 as G31
import geom32 as G32
import inv33
from pdc29 import mass_of, brc

_CONST = {}


def const(key, values, device, dtype):
    k = (key, str(device), dtype)
    t = _CONST.get(k)
    if t is None:
        t = torch.tensor(values, device=device, dtype=dtype)
        _CONST[k] = t
    return t


# ------------------------------------------------------------------------------------------------ exact source patching
def patched_fn(module, name, replacements, extra=None):
    """Module-level function `name` of `module` with exact anchored replacements (each anchor occurs exactly once),
    compiled in the module's namespace."""
    src = inspect.getsource(getattr(module, name))
    for old, new in replacements:
        k = src.count(old)
        assert k == 1, f'{module.__name__}.{name}: anchor found {k} times: {old[:80]!r}'
        src = src.replace(old, new)
    src = textwrap.dedent(src)
    ns = dict(vars(module))
    ns.update(extra or {})
    exec(compile(src, f'<patched {module.__name__}.{name}>', 'exec'), ns)
    return ns[name]


tf_clusters = patched_fn(G31, 'tf_clusters', [
    ('def tf_clusters(p, mask, geo, W, rule):', 'def tf_clusters(p, mask, geo, W, rule, _nodes=None):'),
    ('    nodes = rule_nodes(p, m, mask, rule)', '    nodes = _nodes if _nodes is not None else rule_nodes(p, m, mask, rule)')])
tf_switch = patched_fn(G32, 'tf_switch', [
    ('def tf_switch(p, mask, geo, W, kmag, rule=None, b_side=True):', 'def tf_switch(p, mask, geo, W, kmag, rule=None, b_side=True, _nodes=None):'),
    ('        nodes = G31.rule_nodes(p, m, mask, rule)', '        nodes = _nodes if _nodes is not None else G31.rule_nodes(p, m, mask, rule)')])
tf_geometry = patched_fn(G, 'tf_geometry', [
    ('torch.tensor([0.0, 0, 1], dtype=p.dtype, device=dev)', '_const_ez(dev, p.dtype)')],
    extra=dict(_const_ez=lambda dev, dt: const('ez', [0.0, 0, 1], dev, dt)))


# ------------------------------------------------------------------------------------------------ cluster candidates
NN_K = {'nnX': 1, 'nn2X': 2, 'nn3X': 3}


@torch.no_grad()
def rule_nodes(p, mslot, valid, rule):
    """geom31.rule_nodes(p, mslot, valid, rule) [B, M, K] without the loop over splits (rules nnX / nn2X / nn3X)."""
    if rule not in NN_K:
        return G31.rule_nodes(p, mslot, valid, rule)
    Kn = NN_K[rule]
    B, M, _ = p.shape
    dev = p.device
    Ls = [j * min(Kn, max(j - 1, 1)) for j in range(2, M)]          # per-split list length of geom31.nn_pairs
    Kout = max(Ls + [1])
    if M < 3:
        return torch.zeros(B, M, Kout, dtype=torch.int64, device=dev)
    mp = mass_of(p)
    d = G31.merge_distance(p[:, :, None], mp[:, :, None], mslot[:, :, None], p[:, None, :], mp[:, None, :], mslot[:, None, :], 'excess')
    ok = valid[:, :, None] & valid[:, None, :] & ~torch.eye(M, dtype=torch.bool, device=dev)[None]
    d = torch.where(ok, d, torch.full_like(d, math.inf))                      # [B, i, k]
    jj = torch.arange(M, device=dev)
    pre = jj[None, :] < jj[:, None]                                          # [j, i]: i in the prefix of split j
    Dj = torch.where((pre[:, :, None] & pre[:, None, :])[None], d[:, None], torch.full((), math.inf, dtype=d.dtype, device=dev))
    kv = min(Kn, M)
    dv, nn = Dj.topk(kv, 3, largest=False)                                   # [B, j, i, kv]
    one = torch.ones_like(nn)
    bits = torch.where(torch.isfinite(dv), (one << jj[None, None, :, None]) | (one << nn), torch.zeros_like(one))
    s, _ = bits.reshape(B, M, M * kv).sort(-1)
    rep = torch.zeros_like(s, dtype=torch.bool)
    rep[..., 1:] = s[..., 1:] == s[..., :-1]
    s = torch.where(rep, torch.zeros_like(s), s)
    # split j keeps the LAST L_j entries of its sorted row (geom31 sorted only L_j entries; the rest here are zeros)
    L = torch.tensor([0, 0] + Ls, device=dev)
    c = torch.arange(Kout, device=dev)
    src = (M * kv - L[:, None] + c[None]).clamp(0, M * kv - 1)               # [j, c]
    keep = (c[None] < L[:, None]) & (jj[:, None] >= 2)
    out = s.gather(2, src[None].expand(B, -1, -1))
    return torch.where(keep[None], out, torch.zeros_like(out))


# ------------------------------------------------------------------------------------------------ geometry
def geometry(bt, Mb, rule=None, switch=False):
    """cfg33.geometry(bt, Mb, rule, switch), bitwise."""
    c = C32.chart(bt, Mb)
    p = bt['p'][:, :Mb]
    geo = tf_geometry(p, c['slot_mask'], c['fixed'], c['lower'], c['variable'], c['reference'], c['kmag'], W=c['W'])
    nodes = None
    if rule:
        nodes = rule_nodes(p.double(), geo['cst']['m'], c['slot_mask'].bool(), rule)
        geo.update(tf_clusters(p, c['slot_mask'], geo, c['W'], rule, _nodes=nodes))
    if switch:
        geo.update(tf_switch(p, c['slot_mask'], geo, c['W'], c['kmag'], rule, _nodes=nodes))
    geo.update(inv33.tf_inv(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb].bool(), bt['W'], bt['kmag'], bt['fixed_mass64'][:, :Mb],
                            bt['variable'][:, :Mb]))
    return geo


# ------------------------------------------------------------------------------------------------ cached constants
_installed = False


def install(model_modules=()):
    """Process-local, value-identical replacements of the per-call host->device constants (see module docstring).
    model_modules: modules / functions whose global `fourier` should use the cached frequencies."""
    global _installed
    if _installed:
        return
    _installed = True
    bm = brc.boost_matrix

    def inverse_boost_matrix(system, mass):
        return bm(system * const('flip', [1.0, -1.0, -1.0, -1.0], system.device, system.dtype), mass)
    brc.inverse_boost_matrix = inverse_boost_matrix          # brc.frame and every brc.inverse_boost_matrix caller

    wf = inv33.W_FREQ

    def enc_W(Wv):
        f = 2 * math.pi * const('wfreq', wf.tolist(), Wv.device, wf.dtype)
        a = Wv[..., None] * f
        return torch.cat(((Wv / 4)[..., None], torch.sin(a), torch.cos(a)), -1)
    inv33.enc_W = enc_W

    from nutmeg._runtime._brc import full_event_cm_invariants_first as IF
    F0 = IF.FREQUENCIES

    def fourier(x, frequencies=F0):
        f = const(('fourier', tuple(frequencies)), list(frequencies), x.device, x.dtype)
        a = x[..., None] * f
        return torch.cat((x[..., None], torch.sin(a), torch.cos(a)), -1)
    for mod in model_modules:
        ns = vars(mod)
        if ns.get('fourier') is IF.fourier:
            ns['fourier'] = fourier
