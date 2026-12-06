"""UQ front E, M2 (24 Nov 2026): the ONE construction of z' on C and K for the M2 trainer (trainzp_m2.py), the evaluation
build (zp.evalzp_m2.load_zp_m2) and the injection-site test (tests/test_injection_sites.py, M2 part). New file; M1's
trainzp91.py, zp/install.py and zp/trainer_hooks.py are not changed, so M1 stays reproducible.

Decisions implemented (RUNCARD_M2.md, superintendent's go of 24 Nov):
  D10  C gets z' at the PREFIX only (i1, i2, s; ZTopoM2.embed_prefix), as M1 trained. ZTopoM2 has NO forward override, so no
       route can add z' at the token / EOS positions; the remnant-mode term is dropped (c_mode 'drop', pilot arm B's switch:
       conly._install_nll with c._c_mode_drop). The trainer's install order is M1's: TopoModel76 -> exact_topology ->
       conly._install_nll (term capture, mode switch) -> cbucket91 -> composition -> z' (ZTopoM2) -> open rows.
  zp_sel is ABSENT (RUNCARD (b): option 3, no selection token in the generator). Worlds under a selection enter C through
       option 3 (c_loss): -log p(list | s, z') + log P(CC | s, z'), P(CC) by the exact prefix sum (conly.p_cc /
       pcc_backward, CPU test t3), a row entering only when its pruned bound <= tol x P(CC) (else masked, counted).
  s term: zp/sterm.py (the DATA side's P3, interface in its docstring): C keeps M1's per-row factor zp_sfac on its own
       stock s term (ZTopoM2.s_logpdf, = zp.install.ZTopo.s_logpdf), and c_loss ADDS sterm.STerms.s_extra(world, E_row,
       zp_scell, logp_nodes, log_pcc) per row (flux_tilt: log Z_phi - log phi(E); grid / grid_cc: c_i (-log P_i)); logp_nodes
       = C's log p(s_q | z') at the quadrature nodes, one prefix pass per label, WITH gradient (c_logp_nodes); log_pcc (grid_cc)
       = log P(CC | s, z') per grid cell by conly.p_cc, no gradient, refreshed every `s_every` updates (pcc_cells; an
       approximation recorded in the contract: d log P_i / dz' through P(CC) is not taken); while the cells are not certified
       (pruned bound > tol x P at any cell, e.g. near init) the grid_cc rows train without an s term (M1's rule), counted.
  K: unchanged from M1 (ZScalar on encoder.scalar; zp.install.install_k; z' map registered on K).
Contract (P8): contract() builds the snapshot's zp_contract from the registry (flux, s_term, residual and dial fields are
copied from worlds.json, never from the environment; refuse_registry() raises when they are missing) and the trainer
settings (c_mode, selection, metric); validate_contract() is what load_zp / evalgate require."""
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

import torch

from . import install as ZI
from .trainer_hooks import ZPContext

VERSION = 'zp-m2-v1'
CONTRACT_FIELDS = ('c_bucket91', 'c_injection', 'c_mode', 'k_injection', 'selection', 'dial', 'metric', 'flux', 'residual',
                   's_term')
S_MODES = ('off', 'stock', 'weighted', 'flux_tilt', 'grid', 'grid_cc')            # = zp.sterm.MODES
K_CALLERS = ('BRCEncoder.forward', 'chooser63.count_encode', 'pret65f.prefix_encode', 'pret65f._f65_encode_smp')
PCC = dict(prune=1e-7, beam=64, tol=1e-3, chunk=4096, start=0, s_every=50, s_tol=1e-3, grad='enum', sub=1.0, warmup=0)   # = zp.conly.PCC (pilot arm D) + the s-term refresh
C_PREFIX = ('i1', 'i2', 's')


def _sha(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


# ============================================================================================== s terms (zp/sterm.py)
def sterms(reg, m2_mass, dev):
    """(zp.sterm.STerms of the registry, record with the file's sha256 and its contract)."""
    from . import sterm as ST
    here = os.path.dirname(os.path.abspath(__file__))
    T = ST.STerms.from_registry(reg, m2_mass, device=dev)
    return T, dict(impl='zp/sterm.py', version=ST.VERSION, sha256=file_sha(os.path.join(here, 'sterm.py')), contract=T.contract())


# ============================================================================================== registry
def trained(w):
    return not w.get('held_out') and float(w.get('share', 0) or 0) > 0


def world_flux(w):
    """The world's flux declaration: w['flux'], else the s_term's flux (flux_tilt) / grid (grid, grid_cc) summary; None if
    undeclared (refused)."""
    if isinstance(w.get('flux'), dict):
        return w['flux']
    st = w.get('s_term') or {}
    if isinstance(st.get('flux'), dict):
        f = st['flux']
        return {k: f.get(k) for k in ('kind', 'support', 'source', 'sha256_full', 'n_bins_full', 'n_bins_support')}
    if isinstance(st.get('grid'), dict):
        g = st['grid']
        return dict(kind='grid', support=g.get('support'), cells=len(g.get('E', [])), sigma_source=g.get('sigma_source'))
    return None


def world_sigma_source(w):
    return w.get('sigma_source') or ((w.get('s_term') or {}).get('grid') or {}).get('sigma_source')


def world_support(w):
    """s_support_constrained: declared, else the flux / grid support (marked derived)."""
    if w.get('s_support_constrained') is not None or (w.get('s_term') or {}).get('mode') == 'off':
        return w.get('s_support_constrained'), 'declared'
    f = world_flux(w) or {}
    return f.get('support'), 'derived from the flux / grid support'


def refuse_registry(reg):
    """Raise unless the registry carries every M2 field: per trained world s_term.mode (zp.sterm.MODES), a flux declaration
    (world_flux), sigma_source (world_sigma_source); top level: residual; dial when a dial world is trained."""
    bad = []
    if 'residual' not in reg:
        bad.append('top-level residual (remnant smear contract) missing')
    for w in reg['worlds']:
        if not trained(w):
            continue
        m = (w.get('s_term') or {}).get('mode')
        if m not in S_MODES:
            bad.append(f"{w['tag']}: s_term.mode {m!r} not in {S_MODES}")
        if world_flux(w) is None:
            bad.append(f"{w['tag']}: no flux declaration (flux, s_term.flux or s_term.grid)")
        if world_sigma_source(w) is None and m != 'off':
            bad.append(f"{w['tag']}: sigma_source missing")
        if w.get('dial_world') and 'dial' not in reg:
            bad.append(f"{w['tag']}: dial world but no top-level dial contract (zp.dialbank)")
        if w.get('selection', 'incl') not in ('incl', 'cc'):
            bad.append(f"{w['tag']}: selection {w.get('selection')!r}")
    if bad:
        raise ValueError('M2 registry refused: ' + '; '.join(bad))
    return True


class ZPContextM2(ZPContext):
    def __init__(self, path, dev, seed):
        super().__init__(path, dev, seed)
        self.reg_path = os.path.abspath(path)
        self.reg_sha = file_sha(path)
        refuse_registry(self.cfg)
        self.sterms = self.sterm_rec = None             # set by build_c (needs C's target mass)
        self.dial_world = torch.tensor([bool(w.get('dial_world')) for w in self.worlds], dtype=torch.bool)
        self.mds = None


def setup_k(mdl, path, dev, seed):
    """M1's setup_k (zp.trainer_hooks.setup_k) with the M2 registry context."""
    zc = ZPContextM2(path, dev, seed)
    zc.inj_k = ZI.install_k(mdl, zc.zmap, seed=71000 + int(seed))
    ZI.patch_builders(zc.zmap)
    return zc


# ============================================================================================== C: prefix-only z', no zp_sel
class ZTopoM2:
    """Mixin, first in the MRO of the C instance's class. z' at the prefix only; no forward override; no selection embedding;
    the s term through the hook."""
    zp = True
    zp_m2 = True

    def _zp_call(self, init, fn, scoring=False):
        zm = self.__dict__['_zp_map']
        if 'zp_world' not in init:
            return fn()
        dev = self.cls.weight.device
        p = ZI.pack(init, zm).to(dev)
        zc = self.zp_inj(ZI.z_of_payload(zm, p).to(self.cls.weight))
        saved = {k: self.__dict__.get(k) for k in ('_zp_now', '_zp_sfac')}
        self.__dict__['_zp_now'] = zc
        self.__dict__['_zp_sfac'] = init['zp_sfac'].to(dev).double() if (scoring and 'zp_sfac' in init) else None
        try:
            return fn()
        finally:
            for k, v in saved.items():
                if v is None:
                    self.__dict__.pop(k, None)
                else:
                    self.__dict__[k] = v

    def s_logpdf(self, hs, s):
        """M1's (zp.install.ZTopo.s_logpdf): C's stock s term x the row's zp_sfac in scoring calls; zp.sterm's extras are
        added outside (c_loss)."""
        lps, inside = super().s_logpdf(hs, s)
        f = self.__dict__.get('_zp_sfac')
        if f is None:
            return lps, inside
        assert f.shape[0] == lps.shape[0], ("s factor batch != C batch", f.shape, lps.shape)
        return lps * f.to(lps), inside

    def nll(self, init, *a, **kw):
        return self._zp_call(init, lambda: super(ZTopoM2, self).nll(init, *a, **kw), scoring=True)

    def sample(self, init, *a, **kw):
        return self._zp_call(init, lambda: super(ZTopoM2, self).sample(init, *a, **kw))

    def embed_prefix(self, cls_i, s, m):
        prefix, cf = super().embed_prefix(cls_i, s, m)
        zc = self.__dict__.get('_zp_now')
        if zc is None:
            return prefix, cf
        assert zc.shape[0] == prefix.shape[0], ("z' batch != C prefix batch", zc.shape, prefix.shape)
        return prefix + zc[:, None].to(prefix), cf


def install_c(c, zc, seed):
    """z' on C (M2): zp_inj (seed 72000 + seed, as M1), the ZTopoM2 class swap, instance nll / sample wrapped. No zp_sel."""
    from .zmap import Injection
    assert not getattr(c, 'zp', False), "z' already installed on C"
    zmap = zc.zmap
    d = int(c.cls.embedding_dim)
    dev = c.cls.weight.device
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(72000 + int(seed))
        inj = Injection(zmap.zdim, d).to(dev)
    c.add_module('zp_inj', inj)
    c.__dict__['_zp_map'] = zmap
    base = type(c)
    c.__class__ = type(base.__name__ + 'ZM2', (ZTopoM2, base), dict(__module__=__name__))
    for name in ('nll', 'sample'):
        inst = c.__dict__.get(name)
        if inst is not None:
            def wrapped(init, *a, _f=inst, _sc=(name == 'nll'), **kw):
                return c._zp_call(init, lambda: _f(init, *a, **kw), scoring=_sc)
            c.__dict__[name] = wrapped
    c._zp_rec = dict(version=VERSION, zdim=zmap.zdim, c_width=d, wrapped_instance=[n for n in ('nll', 'sample') if n in c.__dict__])
    zc.inj_c = inj
    return inj


def build_c(tcfg, sup76, s_loss, dev, seed, zc, *, c_mode, serial_prefix, c_bucket=True, open_remnant=True, m=None, table=None,
            route='prefix'):
    """THE M2 construction of C (trainer, evaluation and test call this). Returns tmdl (train mode not set here).
    route 'prefix' (M2, D10); 'legacy_all_positions' builds M1's all-position function (zp.install.install_c without
    cbucket) and exists ONLY as the positive control of the injection-site test."""
    import topo76
    from night_draws import exact_topology
    from . import conly
    assert c_mode in ('full', 'drop') and route in ('prefix', 'legacy_all_positions'), (c_mode, route)
    with torch.random.fork_rng(devices=[dev] if torch.device(dev).type == 'cuda' else []):   # = trainzp91 (B's streams untouched)
        torch.manual_seed(6700 + seed)
        tmdl = topo76.TopoModel76(**tcfg, support=sup76, s_loss=s_loss, dev=dev)
    exact_topology.install(tmdl, train_serial_prefix=serial_prefix)
    conly._install_nll(tmdl)                       # term capture + the mode switch (bitwise M1's nll with the switch off)
    tmdl._c_mode_drop = c_mode == 'drop'
    tmdl._c_film = False
    if route == 'prefix':
        assert c_bucket, 'M2 C is trained with cbucket91 (M1 order)'
        from cbucket91 import install as install_c_bucket91
        install_c_bucket91(tmdl)
    if open_remnant:
        from open_remnant91 import composition, integration
        composition.install(tmdl, integration.resolve_catalog(tmdl))
    if route == 'prefix':
        install_c(tmdl, zc, seed)
    else:                                          # control only: M1's mixin (z' at every position), M1's zp_sel
        zc.inj_c = ZI.install_c(tmdl, zc.zmap, seed=72000 + int(seed))
    if m is not None and open_remnant:
        from .trainer_hooks import setup_open
        setup_open(zc, m, table, tmdl)
    zc.sterms, zc.sterm_rec = sterms(zc.cfg, float(sup76['m2']), dev)
    zc.pcc_cache = {}
    return tmdl


# ============================================================================================== s-term inputs (zp.sterm)
def _one_init(c, rows, wi, s=None):
    """C init dict(s) for world wi from one row of `rows` (a row of world wi when present): sid / mass of that row, the row's
    s (or the given s [Q]), W = sqrt(s), z' payload of wi at d = 0 (label point)."""
    import topo76
    w = rows['zp_world']
    j = (w == wi).nonzero().flatten()
    j = int(j[0]) if len(j) else 0
    sub = {k: v[j:j + 1] for k, v in rows.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == len(w)}
    init = topo76.init_features(sub)
    n = 1 if s is None else len(s)
    init = {k: v.expand(n, *v.shape[1:]).contiguous() for k, v in init.items()}
    if s is not None:
        init['s'] = s.to(init['s'])
        init['W'] = init['s'].sqrt()
    dev = init['s'].device
    zm = c.__dict__['_zp_map']
    init.update(zp_world=torch.full((n,), int(wi), dtype=torch.long, device=dev), zp_dial=torch.zeros(n, 1, zm.ndial, device=dev),
                zp_free=torch.zeros(n, 1, zm.zdim, device=dev))
    return init


def c_logp_nodes(c, rows, T, worlds_needed):
    """{world: [Q] log p(s_q | z'_world)} at the STerms nodes, with gradient; one prefix pass per label (mono and DUNE ND
    entries of a label share z' at d = 0), mapped to every needed world of that label."""
    import topo76
    out = {}
    for _, ws in T.node_labels().items():
        need = [w for w in ws if w in worlds_needed]
        if not need:
            continue
        init = _one_init(c, rows, need[0])

        def fn(init=init):
            cls_i, m, _ = c.initial(init)
            prefix, cf = c.embed_prefix(cls_i, init['s'].double(), m)
            x_tok = torch.zeros(1, 0, dtype=torch.long, device=prefix.device)
            feats = torch.zeros(1, 1, topo76.NF, device=prefix.device)
            return c.forward(prefix, cf, x_tok, feats)[:, 1]
        hs = c._zp_call(init, fn)                                          # not a scoring call: no zp_sfac
        lp, _ = c.s_logpdf(hs.expand(len(T.s_nodes), -1), T.s_nodes)
        for w in need:
            out[w] = lp
    return out


@torch.no_grad()
def pcc_cells(c, rows, T, wi, pcc):
    """[C] log P(CC | s_i, z'_wi) at the grid energies of a grid_cc world (conly.p_cc, no gradient); None if not certified."""
    from . import conly
    s = (T.m2 * T.m2 + 2.0 * T.pcc_E * T.m2).to(T.s_nodes)
    init = _one_init(c, rows, wi, s=s)
    res = conly.p_cc(c, init, prune=pcc['prune'], beam=pcc['beam'])
    cert = (res['bound'] <= pcc.get('s_tol', pcc['tol']) * res['logP'].exp()) & torch.isfinite(res['logP'])
    return res['logP'].double() if bool(cert.all()) else None


def assert_structure_c(c):
    """The built C is the M2 function: ZTopoM2 first in the MRO, no forward override in the mixin, cbucket's instance forward
    wrapping the native TopoModel76.forward, no zp_sel module, the mode switch set."""
    import topo76
    mro = type(c).__mro__
    assert mro[1] is ZTopoM2 and issubclass(type(c), topo76.TopoModel76), mro
    assert 'forward' not in ZTopoM2.__dict__, 'ZTopoM2 must not override forward (prefix-only contract)'
    fwd = c.__dict__.get('forward')
    assert fwd is not None and getattr(getattr(fwd, '__wrapped__', None), '__func__', None) is topo76.TopoModel76.forward, \
        "cbucket91's instance forward does not wrap the native TopoModel76.forward"
    assert 'zp_sel' not in c._modules, 'M2 C has no selection embedding'
    assert hasattr(c, '_c_mode_drop'), 'mode switch not installed (conly._install_nll)'
    return True


# ============================================================================================== option 3 (P4)
def p_cc_grad(c, init, prune=1e-7, beam=64, max_paths=400000):
    """zp.conly.p_cc with the gradient KEPT through the enumeration (24 Nov speed fix). Same prefixes, same masks, same
    pruning and beam decisions (taken on detached values), same returned values (bitwise: the same operations); logP [B]
    carries the graph of the enumeration's own forward passes, so d log P(CC) / d theta comes from ONE backward through them
    instead of conly.pcc_backward's teacher-forced recompute of every terminal sequence (the pilot's two-pass gradient; equal
    in exact arithmetic, tested at tolerance in tests/test_m2.py p10). Additive C only (no FiLM)."""
    import lb67
    import topo76
    from night_draws.exact_topology import _eager_mass_prefix, _strict_prefix
    from . import conly
    LB = c.tables()
    dev = LB.dev
    mu = conly.mu_token(LB)
    init = {k: v.to(dev) for k, v in init.items()}

    def run():
        cls_i, m, X0 = c.initial(init)
        B = len(cls_i)
        s_ = init['s'].double()
        with torch.no_grad():
            empty = torch.full((B, lb67.S_MAX), -1, dtype=torch.long, device=dev)
            _, _, _, _, _, W, E = _strict_prefix(c, empty, torch.zeros(B, dtype=torch.long, device=dev), init,
                                                 mass_prefix=_eager_mass_prefix)
        prefix, cf = c.embed_prefix(cls_i, s_, m)
        rid = torch.arange(B, device=dev)
        X, M = X0.clone(), torch.zeros(B, dtype=torch.float64, device=dev)
        jl = torch.zeros(B, dtype=torch.long, device=dev)
        sl = torch.full((B,), lb67.S_MAX, dtype=torch.long, device=dev)
        lp = torch.zeros(B, dtype=torch.float64, device=dev)
        x_tok = torch.full((B, lb67.S_MAX + 2), lb67.NTOK, dtype=torch.long, device=dev)
        feats = torch.zeros(B, lb67.S_MAX + 2, topo76.NF, device=dev)
        bound = torch.zeros(B, dtype=torch.float64, device=dev)
        T_r, T_l, T_x, T_n = [], [], [], []
        for t in range(lb67.S_MAX):
            if not len(rid):
                break
            if len(rid) > max_paths:
                raise AssertionError(f'P(CC) enumeration: {len(rid)} live prefixes')
            with torch.no_grad():
                al, lcs = LB.masks(jl, sl, X, M, W[rid], E[rid])
                feats[:, t] = c.state_features(X, sl, M, W[rid], lcs, X0[rid])
            h = c.forward(prefix[rid], cf[rid], x_tok[:, :t], feats)
            lg = c.head(h[:, 2 + t]).float().masked_fill(~al, float('-inf'))
            lsm = torch.log_softmax(lg, -1).double()
            hit = al[:, mu].nonzero().flatten()
            if len(hit):
                T_r.append(rid[hit]); T_l.append(lp[hit] + lsm[hit, mu])
                T_n.append(torch.full((len(hit),), t + 1, device=dev))
            pi, tk = al[:, :mu].nonzero(as_tuple=True)
            nlp = lp[pi] + lsm[pi, tk]
            nd = nlp.detach()
            keep = nd >= math.log(prune)
            if beam and bool(keep.any()):
                kk = keep.nonzero().flatten()
                o1 = torch.argsort(nd[kk], descending=True, stable=True)
                o2 = torch.argsort(rid[pi[kk[o1]]], stable=True)
                ordr = kk[o1[o2]]
                rr = rid[pi[ordr]]
                first = torch.ones_like(rr, dtype=torch.bool); first[1:] = rr[1:] != rr[:-1]
                start = torch.cummax(torch.where(first, torch.arange(len(rr), device=dev), torch.zeros_like(rr)), 0)[0]
                rank = torch.arange(len(rr), device=dev) - start
                keep = torch.zeros_like(keep); keep[ordr[rank < beam]] = True
            bound.index_add_(0, rid[pi[~keep]], nd[~keep].exp())
            pi, tk, nlp = pi[keep], tk[keep], nlp[keep]
            rid, lp = rid[pi], nlp
            X = X[pi] - LB.qtok[tk]
            M = M[pi] + LB.mtok[tk]
            jl, sl = tk, sl[pi] - 1
            x_tok = x_tok[pi].clone()
            x_tok[:, t] = tk
            feats = feats[pi].clone()
        if len(rid):
            bound.index_add_(0, rid, lp.detach().exp())
        r_, l_ = torch.cat(T_r), torch.cat(T_l)
        with torch.no_grad():
            mx = torch.full((B,), -math.inf, dtype=torch.float64, device=dev).scatter_reduce(0, r_, l_.detach(), 'amax')
            mx0 = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        acc = torch.zeros(B, dtype=torch.float64, device=dev).index_add(0, r_, (l_ - mx0[r_]).exp())
        return dict(logP=torch.log(acc) + mx0, bound=bound, rid=r_, n=torch.cat(T_n), l=l_.detach())

    return conly._zcall(c, init, run)



def c_weight(bt, zc):
    """M1's C weight (zp_w; 0 for rows of worlds under a selection): the option-3 rows get their weight back in c_loss."""
    from .trainer_hooks import c_weight as cw
    return cw(bt, zc)


def c_loss(c, zc, bt, B, sel, pcc=None, step=None):
    """C's training term for one chunk (port of zp.conly.c_loss, the pilot's arm D, + a guard on the enumeration):
    sum over finite, unmasked rows of w_i * nll_i / B. sel 'option3': rows of selected worlds enter with weight zp_w and term
    nll_i + log P(CC | s, z') when their P(CC) is certified (pruned bound <= tol x P); the gradient of log P(CC) is accumulated
    HERE by conly.pcc_backward (chunked teacher-forced passes, w_i / B), the returned loss carries the rest. An enumeration
    that exceeds conly's path limit (AssertionError) certifies no row of the chunk (counted in pcc_fail), never stops the run.
    sel 'mask': M1's rule (selected rows weight 0). Returns (loss, stats)."""
    from . import conly
    from .open_rows import OpenRows
    pcc = dict(PCC, **(pcc or {}))
    rows = OpenRows.c_rows(bt)
    sel_rows = zc.selected.to(bt['zp_world'].device)[bt['zp_world']]
    tl, info = c.nll_rows(rows)
    ok = torch.isfinite(tl) & ~info['masked_truth']
    cm = c_mask_rows(zc, bt)                                         # SC_ZP_C_MASK_WORLDS (option b1, 25 Nov): these worlds'
    if cm is not None:                                                # rows are OUT of C entirely (no list term, no s term, no
        ok = ok & ~cm                                                 # log P(CC), no enumeration); K is untouched
        sel_rows = sel_rows & ~cm
    w = c_weight(bt, zc).to(tl)
    st = dict(rows=int(ok.sum()), masked=int(info['masked_truth'].sum()), sel_rows=0, sel_cert=0, pcc_fail=0, pcc_seqs=0,
              pruned_max=0.0, log_pcc=None, s_extra=0.0, s_extra_rows=0)
    # WARM-UP (24 Nov ruling, SC_ZP_PCC_WARMUP = N): for updates 1..N the log P(CC) term and the grid_cc P(CC) cells are OFF
    # (no enumeration while C is near uniform, where it costs ~20x the trained-C cost); rows of selected worlds keep their
    # list term at weight zp_w, and grid_cc rows train without an s term (M1's rule). From update N + 1: option 3 in full.
    # This changes the path of the first N updates, not the objective (recorded in the contract: selection.pcc.warmup).
    warm = sel == 'option3' and step is not None and step <= int(pcc.get('warmup', 0) or 0)
    if warm:
        w = torch.where(sel_rows, bt['zp_w'].to(w), w)
        st['warmup'] = True
    T = zc.sterms
    if T is not None and T.tab:                                    # zp.sterm: flux tilt / grid / grid_cc rows
        wv = rows['zp_world']
        need = sorted(int(x) for x in torch.unique(wv[ok]).tolist() if int(x) in T.tab)
        if need:
            lpn = c_logp_nodes(c, rows, T, need)
            lpc = {}
            for wi in need:
                if T.tab[wi]['mode'] == 'grid_cc' and warm:
                    lpc[wi] = None                                  # warm-up: no cells (s term off for these rows)
                elif T.tab[wi]['mode'] == 'grid_cc':
                    every = int(pcc.get('s_every', 50))
                    key = (wi, (step or 0) // every)
                    if key not in zc.pcc_cache:
                        zc.pcc_cache = {k_: v_ for k_, v_ in zc.pcc_cache.items() if k_[0] != wi}
                        zc.pcc_cache[key] = pcc_cells(c, rows, T, wi, pcc)
                    lpc[wi] = zc.pcc_cache[key]
            good_w = [wi for wi in need if not (T.tab[wi]['mode'] == 'grid_cc' and lpc.get(wi) is None)]
            okx = ok & torch.isin(wv, torch.tensor(good_w, dtype=wv.dtype, device=wv.device))
            # rows the s term cannot score (flux_tilt: phi(E) = 0; grid: no valid cell) get no s term this update, counted
            # (zp.sterm.s_extra would raise on them; one bad row must not end a run)
            valid = torch.ones_like(okx)
            Er, sc = rows['initial_p4'][:, 0, 0], rows['zp_scell'] if 'zp_scell' in rows else torch.full_like(wv, -1)
            for wi in need:
                mw = okx & (wv == wi)
                if not bool(mw.any()):
                    continue
                t_ = T.tab[wi]
                if t_['mode'] == 'flux_tilt':
                    good = torch.isfinite(T.log_phi(wi, Er.to(T.E_nodes.device))).to(ok.device)
                else:
                    good = ((sc >= 0) & (sc < t_['C'])).to(ok.device)
                valid = valid & ~(mw & ~good)
            st['s_bad_rows'] = int((okx & ~valid).sum())
            okx = okx & valid
            if bool(okx.any()):
                ix = okx.nonzero().flatten()
                ext = T.s_extra(wv[ix], rows['initial_p4'][ix, 0, 0], rows['zp_scell'][ix], lpn, lpc)
                tl = tl.index_add(0, ix, ext.to(tl))
                st.update(s_extra=float(ext.detach().sum()), s_extra_rows=len(ix))
            # grid_cc rows whose P(CC) cells are not certified: no s term this update (M1's rule for GiBUU, s off), the list
            # term still trains; counted
            bad = ok & ~okx & torch.isin(wv, torch.tensor(need, dtype=wv.dtype, device=wv.device))
            st['s_uncert_rows'] = int(bad.sum())
    if sel == 'option3' and warm:
        st['sel_rows'] = int((sel_rows & ok).sum())
    elif sel == 'option3':
        idx = (sel_rows & ok).nonzero().flatten()
        st['sel_rows'] = len(idx)
        if len(idx) and (step is None or step >= pcc['start']):
            import topo76
            n_all = len(idx)
            frac = float(pcc.get('sub', 1.0))
            idx_all = idx
            if frac < 1.0:                       # unbiased subsample of the log P(CC) term (24 Nov speed fix): m of the n
                m_ = max(1, int(math.ceil(frac * n_all)))      # rows, chosen by hash(row id, step) (rank / resume safe),
                from .dialbank import row_hash                  # carry n / m x log P; the list term stays on all n rows
                hv = row_hash(int(step or 0) + 76001, bt['source_row_id'][idx].detach().cpu().numpy().astype('int64'))
                order = torch.from_numpy(hv.astype('float64').argsort(kind='stable')).to(idx.device)
                idx = idx[order[:m_]]
                scale = n_all / m_
            else:
                scale = 1.0
            sub = {k: v[idx] for k, v in rows.items() if torch.is_tensor(v) and v.ndim and len(v) == len(tl)}
            init = topo76.init_features(sub)
            try:
                if pcc.get('grad', 'enum') == 'enum':                      # one backward through the enumeration (24 Nov)
                    res = p_cc_grad(c, init, prune=pcc['prune'], beam=pcc['beam'])
                else:                                                       # the pilot's two-pass gradient (conly)
                    res = conly.p_cc(c, init, prune=pcc['prune'], beam=pcc['beam'])
            except AssertionError as e:                                   # conly's live-prefix limit: no row certified
                res = None
                st['pcc_fail'] = len(idx)
                st['pcc_error'] = str(e)[:200]
            if res is not None:
                lP = res['logP']
                cert = (res['bound'] <= pcc['tol'] * lP.detach().exp()) & torch.isfinite(lP.detach())
                wsel = torch.where(cert, bt['zp_w'][idx].to(tl), torch.zeros_like(tl[idx]))
                if pcc.get('grad', 'enum') != 'enum' and bool(cert.any()):
                    conly.pcc_backward(c, init, res, wsel * scale / B, chunk=pcc['chunk'])
                    lP = lP.detach()
                if scale != 1.0:                 # rows outside the subsample: list term at weight zp_w when the whole
                    allc = bool(cert.all())      # subsample certified (else masked, as uncertified rows)
                    w_all = torch.where(torch.full_like(tl[idx_all], allc, dtype=torch.bool), bt['zp_w'][idx_all].to(tl),
                                        torch.zeros_like(tl[idx_all]))
                    w = w.index_copy(0, idx_all, w_all)
                    st['pcc_sub'] = dict(n=n_all, m=len(idx), scale=scale, all_certified=allc)
                w = w.index_copy(0, idx, wsel)
                tl = tl.index_add(0, idx, (torch.where(cert, lP, torch.zeros_like(lP)) * scale).to(tl))
                st.update(sel_cert=int(cert.sum()), pruned_max=float(res['bound'].max()),
                          log_pcc=float(lP.detach()[cert].mean()) if bool(cert.any()) else None, pcc_seqs=int(len(res['rid'])))
    elif sel != 'mask':
        raise ValueError(sel)
    if cm is not None:
        w = torch.where(cm, torch.zeros_like(w), w)
        st['c_masked_rows'] = int(cm.sum())
    tz = torch.where(ok, tl * w, torch.zeros_like(tl))
    st.update(info=info, tl=tl.detach(), ok=ok, ok_w=ok & (w > 0), w=w.detach(), nll_list=info['nll_list'])
    return tz.sum() / B, st


def c_mask_worlds(zc):
    """[n_worlds] bool from SC_ZP_C_MASK_WORLDS (comma-separated tags; default 'gibuu_mono' for this contract, '' = none):
    worlds whose rows C does not train on (M1's rule for a selected sample whose selection C does not model)."""
    if getattr(zc, '_c_mask_w', None) is None:
        spec = os.environ.get('SC_ZP_C_MASK_WORLDS', 'gibuu_mono')
        tags = [t for t in spec.split(',') if t]
        bad = [t for t in tags if t not in zc.tags]
        if bad:
            raise ValueError(f'SC_ZP_C_MASK_WORLDS: unknown worlds {bad} (registry {zc.tags})')
        zc._c_mask_w = torch.tensor([t in tags for t in zc.tags], dtype=torch.bool)
    return zc._c_mask_w


def c_mask_rows(zc, bt):
    m = c_mask_worlds(zc)
    if not bool(m.any()) or 'zp_world' not in bt:
        return None
    return m.to(bt['zp_world'].device)[bt['zp_world']]


class WorldLogM2:
    """zp.trainer_hooks.WorldLog with the C weight that was actually used (option 3) and the option-3 counters."""

    def __init__(self, zc, dev):
        from .trainer_hooks import WorldLog
        self.base = WorldLog(zc, dev)
        self.zc = zc
        z = lambda: torch.zeros(len(zc.tags), dtype=torch.float64, device=dev)  # noqa: E731
        self.sel_rows, self.sel_cert, self.pcc_fail = z(), z(), z()
        self.stats = {}

    def add_k(self, bt, tot, ok):
        self.base.add_k(bt, tot, ok)

    @torch.no_grad()
    def add_c(self, bt, st):
        if 'zp_world' not in bt:
            return
        b = self.base
        wi = bt['zp_world']
        b.c.index_add_(0, wi, torch.where(st['ok'], st['tl'].double(), torch.zeros_like(st['tl'].double())))
        b.c_rows.index_add_(0, wi, st['ok_w'].double())
        sel = self.zc.selected.to(wi.device)[wi] & st['ok']
        self.sel_rows.index_add_(0, wi, sel.double())
        self.sel_cert.index_add_(0, wi, (sel & (st['w'] > 0)).double())
        if st.get('pcc_fail'):
            self.pcc_fail.index_add_(0, wi, sel.double())
        for k in ('s_extra_rows', 's_uncert_rows', 's_bad_rows', 'pcc_seqs', 'pcc_fail', 'sel_rows', 'sel_cert'):
            self.stats[k] = self.stats.get(k, 0) + int(st.get(k, 0) or 0)
        self.stats['s_extra_sum'] = self.stats.get('s_extra_sum', 0.0) + float(st.get('s_extra', 0.0) or 0.0)
        self.stats['pruned_max'] = max(self.stats.get('pruned_max', 0.0), float(st.get('pruned_max', 0.0) or 0.0))

    def flush_stats(self):
        out, self.stats = dict(self.stats), {}
        return out

    def flush(self):
        out = self.base.flush()
        for i, t in enumerate(self.zc.tags):
            if self.sel_rows[i] > 0 and t in out:
                out[t].update(sel_rows=int(self.sel_rows[i]), sel_certified=int(self.sel_cert[i]), pcc_fail=int(self.pcc_fail[i]))
        for x in (self.sel_rows, self.sel_cert, self.pcc_fail):
            x.zero_()
        return out


def stop_rules(rec, zc, step, nonfinite, say, sel):
    """M1's stop rules (zp.trainer_hooks.stop_rules) with option 3: a selected world's rows reach C's loss ONLY as certified
    option-3 rows (sel 'option3'); under 'mask' any selected C row stops the run as in M1. Rows that reach C uncertified are
    impossible by construction (weight 0); the certified / uncertified counts are logged per world (ZPWORLD)."""
    from .trainer_hooks import stop_rules as m1_rules
    if sel == 'option3':
        rec2 = {}
        for t, r in rec.items():
            w = zc.worlds[zc.tags.index(t)]
            if w.get('selection', 'incl') != 'incl':
                if r.get('c_rows', 0) > r.get('sel_certified', 0):
                    raise RuntimeError(f'ZP STOP at update {step}: {t}: {r["c_rows"]} C rows but only {r.get("sel_certified")} '
                                       'certified option-3 rows')
                r = dict(r, c_rows=0)                   # certified option-3 rows are allowed; M1's rule checks the rest
            rec2[t] = r
        rec = rec2
    return m1_rules(rec, zc, step, nonfinite, say)


# ============================================================================================== contract (P8)
def contract(zc, *, c_mode, sel, pcc, metric, c_bucket91, serial_prefix, valn, val_draws, trainer_path, seed):
    reg = zc.cfg
    worlds = reg['worlds']
    tw = [w for w in worlds if trained(w)]
    ct = dict(
        version=VERSION, trainer=os.path.basename(trainer_path), trainer_sha256=file_sha(trainer_path), seed=int(seed),
        registry=dict(path=zc.reg_path, sha256=zc.reg_sha, plan_sha256=reg.get('plan_sha256'), tags=zc.tags,
                      trained=[w['tag'] for w in tw], held_out=[w['tag'] for w in worlds if w.get('held_out')],
                      val_world=zc.tags[zc.val_world]),
        zdim=zc.zdim, ndial=zc.ndial,
        builder=dict(gf_order=os.environ.get('SC_ZP_GF_ORDER', 'builder'), installer='zp.gfchain.install_wrappers',
                     tf32=os.environ.get('SC_ZP_BUILDER_TF32', '1') == '1',
                     cudnn_tf32=os.environ.get('SC_ZP_BUILDER_TF32', '1') == '1' or os.environ.get('SC_ZP_BUILDER_CUDNN_TF32', '0') == '1',
                     deterministic=os.environ.get('SC_ZP_DETERMINISTIC', '0') == '1',
                     note='M2 training inputs pass the frozen encoder in TF32 (matmul + cuDNN), unlike M1 (TF32 off in the '
                          'builder child): encodings differ by ~1e-3 relative between the conventions'),
        c_bucket91=bool(c_bucket91), c_serial_prefix91=bool(serial_prefix),
        c_injection=dict(route='prefix', positions=list(C_PREFIX), token_eos='inactive', prefix_additive='on',
                         module='zp_inj', seed=72000 + int(seed), mixin='zp.m2.ZTopoM2'),
        c_mode=c_mode,
        k_injection=dict(site='encoder.scalar (zp.install.ZScalar)', callers=list(K_CALLERS), module='zp_inj', seed=71000 + int(seed),
                         zmap='K.zp_map (seed 70000 + seed)'),
        selection=dict(rule='option3_prefix_sum' if sel == 'option3' else 'mask', zp_sel='absent',
                       pcc=dict(pcc) if sel == 'option3' else None,
                       worlds={w['tag']: w.get('selection', 'incl') for w in tw if w.get('selection', 'incl') != 'incl'},
                       c_masked_worlds=[t for t in os.environ.get('SC_ZP_C_MASK_WORLDS', 'gibuu_mono').split(',') if t],
                       c_masked_note="rows of these worlds are out of C entirely (option b1, 25 Nov): GiBUU's CC selection is "
                                     "not modelled in C; C does not train on GiBUU; K does"),
        dial=dict(reg.get('dial') or dict(active=None, note='no dial world in this registry'),
                  worlds=[w['tag'] for w in worlds if w.get('dial_world')]),
        metric=dict(metric),
        flux={w['tag']: world_flux(w) for w in tw},
        s_term={w['tag']: dict(mode=w['s_term']['mode'], quadrature=reg.get('s_quadrature'), sigma_source=world_sigma_source(w),
                               s_support_constrained=world_support(w)[0], s_support_source=world_support(w)[1],
                               rate_total=w.get('rate_total'),
                               validation=('UNVALIDATED (GiBUU s density: weighted, CC-only, P(CC) cells detached; read-outs '
                                           'carry this flag)' if w['s_term']['mode'] == 'grid_cc' else 'not yet read out'))
                for w in tw},
        s_term_impl=dict(zc.sterm_rec, pcc_cells=dict(rule='per-cell P(CC) by conly.p_cc, no gradient, refreshed every '
                                                           's_every updates', s_every=int(pcc.get('s_every', 50)))
                         if any(w['s_term']['mode'] == 'grid_cc' for w in tw) else None),
        residual=reg['residual'],
        valn=int(valn), val_draws=int(val_draws))
    validate_contract(ct)
    ct['sha256'] = _sha({k: v for k, v in ct.items() if k != 'sha256'})
    return ct


def validate_contract(ct):
    """Raise unless ct is a complete M2 contract (the fields load_zp / evalgate require)."""
    if not isinstance(ct, dict):
        raise ValueError('M2 snapshot without zp_contract: refusing to build from logs')
    miss = [k for k in CONTRACT_FIELDS + ('version', 'registry', 'zdim', 'ndial') if k not in ct]
    if miss:
        raise ValueError(f'M2 zp_contract incomplete: missing {miss}')
    if ct['version'] != VERSION:
        raise ValueError(f"M2 zp_contract version {ct['version']!r} != {VERSION!r}")
    ci = ct['c_injection']
    if not (isinstance(ci, dict) and ci.get('route') == 'prefix' and list(ci.get('positions', [])) == list(C_PREFIX)
            and ci.get('token_eos') == 'inactive'):
        raise ValueError(f'M2 zp_contract: unknown C injection {ci} (this build knows prefix-only, D10)')
    if ct['c_mode'] not in ('full', 'drop'):
        raise ValueError(f"M2 zp_contract: c_mode {ct['c_mode']!r}")
    if ct['c_bucket91'] is not True:
        raise ValueError('M2 zp_contract: c_bucket91 must be true')
    if (ct['selection'] or {}).get('zp_sel') != 'absent' or ct['selection'].get('rule') not in ('option3_prefix_sum', 'mask'):
        raise ValueError(f"M2 zp_contract: selection {ct['selection']}")
    for k in ('flux', 's_term'):
        if not isinstance(ct[k], dict) or not ct[k]:
            raise ValueError(f'M2 zp_contract: {k} must list every trained world')
    if set(ct['flux']) != set(ct['s_term']) or set(ct['flux']) != set(ct['registry']['trained']):
        raise ValueError('M2 zp_contract: flux / s_term worlds != trained worlds')
    if 'sha256' in ct and ct['sha256'] != _sha({k: v for k, v in ct.items() if k != 'sha256'}):
        raise ValueError('M2 zp_contract: sha256 does not match its fields (edited contract)')
    return True


def is_m2_snapshot(ck, start_records=()):
    """Discriminator independent of zp_contract: the resume contract's zp_m2 marker, a START record of the M2 trainer, or a C
    state dict with z' (zp_inj) and no zp_sel (M1 always has zp_sel)."""
    if isinstance(ck.get('contract'), dict) and 'zp_m2' in ck['contract']:
        return True
    if 'zp_contract' in ck:
        return True
    if any(isinstance(r, dict) and 'zp_m2' in r for r in start_records):
        return True
    tm = ck.get('topo_model')
    if isinstance(tm, dict) and any(k.startswith('zp_inj.') for k in tm) and 'zp_sel.weight' not in tm:
        return True
    return False


# ============================================================================================== canonical K inputs (24 Nov night)
def _geo_dims(g):
    return {k: int(v.shape[0]) for k, v in g.items() if torch.is_tensor(v) and v.ndim >= 1 and not k.startswith('_d')}


class Canary:
    """SC_ZP_CANARY: CANONICAL inputs for K's compiled nll. Every K chunk gets fixed, geometry-valid validation rows appended
    (one set per padded width W), chosen so that every geometry tensor's leading dim that ANY candidate makes non-empty sums to
    >= 2, and every geometry key any candidate produces is present. K's loss and gradient use the real rows only (outputs
    sliced to the first n rows), so the canaries change no row's likelihood and add no gradient. Removes the data-dependent
    guards of diag4 / smoke4 / the CPU runs (geometry dims 0 vs 1, optional keys '_i_cv' / '_i_sv', the r2b-is-r2C aliasing,
    the 1-row branches). Top-level geometry tensors only: tuple-valued entries (e.g. _i_hp) are not padded.
    Selection (night 24 Nov, v2): ONE seeded order of all validation rows (seed 20261124), the same for every width and rank;
    for width W the candidates are the rows of that order with <= W slots (first `pool`); a row's geometry dims are built ONCE
    (at the full width) and shared by every width; a row is taken while it reduces a deficit; stop when every key seen non-empty
    has >= 2 and >= min_scan candidates were seen. precompute(widths) runs every width's selection once (before the builder
    process starts); `scans` counts selections (the trainer alarms on any after the warm-up). Producer-side build: canon_build."""

    def __init__(self, val, m, table, FS, GF, rule, switch, t29, ZT, mdl, zc, pool=96):
        self.val = {k: v for k, v in val.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == len(val['slot_mask'])}
        self.m, self.table, self.FS, self.GF, self.rule, self.switch, self.t29 = m, table, FS, GF, rule, switch, t29
        self.ZT, self.mdl, self.zc, self.pool = ZT, mdl, zc, int(pool)
        self.min_scan = 256                                                # see this many rows before stopping (keys that are rare)
        self.cache, self.rec = {}, {}
        self.scans, self.builds = 0, 0
        self._dims = {}
        vr = self.val
        self.Mv = int(vr['slot_mask'].shape[1])
        self.n = vr['slot_mask'].sum(1).cpu()
        g_ = torch.Generator().manual_seed(20261124)
        self.order = torch.randperm(len(self.n), generator=g_)

    def _build(self, rows, W):
        with builder_numeric():                                            # the builder child's numeric settings
            b, e, M = self.FS.enc_inputs_mb(self.m, self.table, rows, W)
            e = self.ZT.enc_payload(e, b, self.mdl, self.zc)
            e = self.zc.open.open_identity(e, b) if self.zc.open is not None else e
            return b, e, self.GF.geometry(b, M, self.rule, switch=self.switch)

    def _row_dims(self, i):
        """(valid, dims) of validation row i alone, built once at the full width Mv."""
        if i not in self._dims:
            r1 = self.t29.trim({k: v[i:i + 1] for k, v in self.val.items()}, self.Mv, self.Mv)
            with builder_numeric():
                b, _, M = self.FS.enc_inputs_mb(self.m, self.table, r1, self.Mv)
                g1 = self.GF.geometry(b, M, self.rule, switch=self.switch)
            self._dims[i] = (bool(g1['row_ok'].all()), _geo_dims(g1))
            self.builds += 1
        return self._dims[i]

    def widths(self):
        """Every width a chunk can have (1..Mv) for which a candidate row exists."""
        return [W for W in range(1, self.Mv + 1) if bool((self.n <= W).any())]

    def precompute(self, widths=None):
        for W in (self.widths() if widths is None else widths):
            self.rows(W)
        return dict(widths=len(self.cache), scans=self.scans, row_builds=self.builds)

    def rows(self, W):
        W = int(W)
        if W in self.cache:
            return self.cache[W]
        self.scans += 1
        vr = self.val
        cand = self.order[self.n[self.order] <= W][:self.pool].tolist()
        need, chosen, scanned, keys = {}, [], 0, set()
        for i in cand:                                                     # greedy cover over the shared seeded order
            ok1, d = self._row_dims(i)
            scanned += 1
            if not ok1:
                continue
            for k, v in d.items():
                keys.add(k)
                if v > 0 and k not in need:
                    need[k] = 2
            if len(chosen) < 2 or any(need.get(k, 0) > 0 and v > 0 for k, v in d.items()):
                chosen.append(i)
                for k, v in d.items():
                    if k in need:
                        need[k] -= v
            if len(chosen) >= 2 and all(v <= 0 for v in need.values()) and scanned >= self.min_scan:
                break
        keys = sorted(keys)
        sel = torch.tensor(chosen, dtype=torch.long, device=vr['slot_mask'].device)
        rows = self.t29.trim({k: v[sel] for k, v in vr.items()}, W, self.Mv)
        _, _, gC = self._build(rows, W)
        dC = _geo_dims(gC)
        self.rec[W] = dict(rows=len(chosen), candidates=scanned, keys=len(keys), short={k: v for k, v in dC.items() if v < 2},
                           missing=[k for k in keys if k not in dC], valid=bool(gC['row_ok'].all()))
        self.cache[W] = rows
        return rows

    def cpu_rows(self):
        """{W: canary rows on the CPU} for the builder process (cfg of procbuild_m2.ProcPrefetchM2)."""
        return {W: {k: v.cpu() for k, v in r.items()} for W, r in self.cache.items()}

    def chunk(self, bt, Mb):
        """(bt_C, enc_C, geo_C, n): the real rows first, then the canaries of width Mb (built in the update: warm-up, checks)."""
        can = self.rows(Mb)
        rows, n = canon_rows(bt, can)
        b, e, g = self._build(rows, Mb)
        return b, e, g, n

    @staticmethod
    def slice(tot, out, n):
        nC = tot.shape[0]
        return tot[:n], {k: (v[:n] if (torch.is_tensor(v) and v.ndim and v.shape[0] == nC) else v) for k, v in out.items()}


def canon_rows(bt, can):
    """The canonical row dict: every per-row field of bt, then the canaries' (absent / differently shaped fields: 0, -1 for
    zp_rem_phys). Returns (rows, n_real)."""
    n = len(bt['slot_mask'])
    nc = len(can['slot_mask'])
    rows = {}
    for k, v in bt.items():
        if not (torch.is_tensor(v) and v.ndim and v.shape[0] == n):
            continue
        c = can.get(k)
        if c is None or tuple(c.shape[1:]) != tuple(v.shape[1:]):
            c = torch.full((nc,) + tuple(v.shape[1:]), -1 if k == 'zp_rem_phys' else 0, dtype=v.dtype, device=v.device)
        rows[k] = torch.cat((v, c.to(v.device, v.dtype)))
    return rows, n


def canon_build(FS, GF, m, table, rule, switch, rows_by_w, bt, Mb):
    """PRODUCER side (builder process or the inline producer): the canonical chunk's (bt_C, raw enc_C, geo_C, n) for a produced
    chunk (bt, Mb), from the precomputed canaries rows_by_w[Mb]. No selection runs here (a width without canaries raises).
    The trainer finishes enc_C with canon_finish (payload + open identity), exactly what Canary._build does in the update."""
    can = rows_by_w.get(int(Mb))
    if can is None:
        raise KeyError(f'canary rows missing for width {int(Mb)} (precompute covers {sorted(rows_by_w)})')
    rows, n = canon_rows(bt, can)
    b, e, M = FS.enc_inputs_mb(m, table, rows, Mb)
    return b, e, GF.geometry(b, M, rule, switch=switch), n


def canon_finish(e, b, ZT, mdl, zc):
    e = ZT.enc_payload(e, b, mdl, zc)
    return zc.open.open_identity(e, b) if zc.open is not None else e


def wrap_producer(prod, FS, GF, rows_by_w):
    """Inline producer: every produced chunk (bt, enc, Mb, geo) gains a 5th element, canon_build's tuple (same code as the
    builder process). Consumes no generator or stream state."""
    base = prod.produce

    box = {}

    def produce():
        out = base()
        with builder_numeric():
            if 'fp' not in box:                                            # the producer side's fingerprint (as the child sends)
                box['fp'] = fingerprint(FS, GF)[0]
            return [tuple(ch) + (canon_build(FS, GF, prod.m, prod.table, prod.rule, prod.switch, rows_by_w, ch[0], ch[2]), box['fp'])
                    for ch in out]
    prod.produce = produce
    return prod


def same(a, b):
    """Bitwise equality of nested tensors / tuples / lists / dicts / scalars (dtype, shape and values)."""
    if torch.is_tensor(a) or torch.is_tensor(b):
        return torch.is_tensor(a) and torch.is_tensor(b) and a.dtype == b.dtype and a.shape == b.shape and \
            bool(torch.equal(a, b) if not a.is_floating_point() else torch.equal(torch.nan_to_num(a, 7.0), torch.nan_to_num(b, 7.0))
                 and torch.equal(torch.isnan(a), torch.isnan(b)))
    if isinstance(a, dict):
        return isinstance(b, dict) and set(a) == set(b) and all(same(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return isinstance(b, (tuple, list)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b or (a != a and b != b)


class SpikeLog:
    """SC_ZP_SPIKE (default 1): per-rank component times without host syncs (CUDA events on the GPU, perf_counter on the CPU:
    'wait' is host time of pf.get; 'k', 'c', 'sync' are device spans). Every `every` updates each rank reports its largest
    single component time of the window (update, component, seconds) and the ranks are gathered (all_gather_object, at the
    same update on every rank); rank 0 prints ZPSPIKE. Reads clocks only: no numerics change."""

    def __init__(self, dev, rank, world, every=50, ddp=False):
        self.dev, self.rank, self.world, self.every, self.ddp = dev, rank, world, int(every), ddp
        self.cuda = dev.type == 'cuda'
        self.open, self.done = {}, []
        self.cur = {}
        self._gc0 = None
        import gc as _gc                                                  # gen-2 garbage-collection pauses (host time), as 'gc2'

        def _cb(phase, info, self=self):
            if info.get('generation') != 2:
                return
            t = __import__('time').perf_counter()
            if phase == 'start':
                self._gc0 = t
            elif self._gc0 is not None:
                self.cur.setdefault('gc2', []).append((True, self._gc0, t))
                self._gc0 = None
        _gc.callbacks.append(_cb)

    def _mark(self):
        import time as _t
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record()
            return e
        return _t.perf_counter()

    def start(self, name, host=False):
        self.open[name] = (host, (__import__('time').perf_counter() if host else self._mark()))

    def stop(self, name):
        host, t0 = self.open.pop(name, (None, None))
        if t0 is None:
            return
        t1 = __import__('time').perf_counter() if host else self._mark()
        self.cur.setdefault(name, []).append((host, t0, t1))

    def end_update(self, step):
        self.done.append((int(step), self.cur))
        self.cur = {}

    def _sec(self, host, t0, t1):
        if host or not self.cuda:
            return t1 - t0
        t1.synchronize()
        return t0.elapsed_time(t1) / 1000.0

    def report(self, step, dist=None):
        """At step % every == 0 (every rank): returns rank 0's line (or None)."""
        if not self.every or step % self.every:
            return None
        best = (0.0, None, None)
        med = {}
        for s_, comp in self.done:
            for name, spans in comp.items():
                t = sum(self._sec(*sp) for sp in spans)
                med.setdefault(name, []).append(t)
                if t > best[0]:
                    best = (t, s_, name)
        mine = dict(rank=self.rank, update=best[1], component=best[2], seconds=round(best[0], 4),
                    median={k: round(sorted(v)[len(v) // 2], 4) for k, v in med.items()})
        self.done = []
        allr = [mine]
        if self.ddp and dist is not None and self.world > 1:
            allr = [None] * self.world
            dist.all_gather_object(allr, mine)
        if self.rank != 0:
            return None
        top = max(allr, key=lambda r: r['seconds'])
        return json.dumps(dict(step=int(step), window=self.every, max=dict(rank=top['rank'], update=top['update'],
                                                                            component=top['component'], seconds=top['seconds']),
                               per_rank=allr))


def diff(a, b, path='', out=None, limit=12):
    """Where two nested structures differ (for the ZPCANON line): [(path, reason)], reason in missing / type / len / dtype /
    shape / device / values; at most `limit` entries."""
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if torch.is_tensor(a) or torch.is_tensor(b):
        if not (torch.is_tensor(a) and torch.is_tensor(b)):
            out.append((path, 'type'))
        elif a.dtype != b.dtype:
            out.append((path, f'dtype {a.dtype} vs {b.dtype}'))
        elif a.shape != b.shape:
            out.append((path, f'shape {tuple(a.shape)} vs {tuple(b.shape)}'))
        elif a.device != b.device:
            out.append((path, 'device'))
        elif not same(a, b):
            out.append((path, 'values'))
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append((f'{path}/{k}', 'missing in ' + ('first' if k not in a else 'second')))
            else:
                diff(a[k], b[k], f'{path}/{k}', out, limit)
        return out
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            out.append((path, f'len {len(a)} vs {len(b)}'))
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            diff(x, y, f'{path}[{i}]', out, limit)
        return out
    if not (a == b or (a != a and b != b)):
        out.append((path, f'value {a!r} vs {b!r}'[:80]))
    return out


# ------------------------------------------------------------------------------------------------ numeric settings, chain fingerprint
def numeric_settings(dev=None):
    """Every setting that can change float results of a build (printed by the trainer AND the builder child)."""
    b = torch.backends
    out = dict(matmul_tf32=bool(b.cuda.matmul.allow_tf32), cudnn_tf32=bool(b.cudnn.allow_tf32),
               fp32_matmul_precision=torch.get_float32_matmul_precision(), cudnn_benchmark=bool(b.cudnn.benchmark),
               cudnn_deterministic=bool(b.cudnn.deterministic), deterministic=bool(torch.are_deterministic_algorithms_enabled()),
               default_dtype=str(torch.get_default_dtype()), device=str(dev) if dev is not None else None,
               autocast_cuda=bool(torch.is_autocast_enabled('cuda')) if hasattr(torch, 'is_autocast_enabled') else None,
               cublas_workspace=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))
    try:
        out['grad_enabled'] = bool(torch.is_grad_enabled())
    except Exception:
        pass
    return out


def _chain(f, depth=0, seen=None):
    """Qualified names along a wrapper chain (closure cells holding functions), depth first."""
    seen = set() if seen is None else seen
    if f is None or id(f) in seen or depth > 40:
        return []
    seen.add(id(f))
    f0 = getattr(f, '__func__', f)
    name = f'{getattr(f0, "__module__", "?")}.{getattr(f0, "__qualname__", type(f0).__name__)}'
    out = [name]
    for c in (getattr(f0, '__closure__', None) or ()):
        try:
            v = c.cell_contents
        except ValueError:
            continue
        if callable(v) and hasattr(getattr(v, '__func__', v), '__code__'):
            out += _chain(v, depth + 1, seen)
    return out


def fingerprint(FS, GF, dev=None):
    """(sha256[:16], record) of the installed builder chain: GF.geometry, FS.enc_inputs_mb, FS.finish wrappers + the numeric
    settings that the build runs under. Trainer and builder child must agree (SC_ZP_FP_STRICT)."""
    rec = dict(geometry=_chain(GF.geometry),                              # the trainer's z' payload wrapper (zp.install) is
               enc_inputs_mb=[n for n in _chain(FS.enc_inputs_mb) if not n.startswith('zp.')],   # trainer-only by design
               numeric={k: v for k, v in numeric_settings(None).items() if k not in ('device', 'grad_enabled')})
    return hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()[:16], rec


class builder_numeric:
    """Context: the numeric settings of every batch build, the SAME in the builder child (apply()) and in the trainer's own
    builds (context). SC_ZP_BUILDER_TF32 (default '1', superintendent's ruling (A) of 25 Nov): matmul AND cuDNN TF32 on, the
    trainer's SC_TF32=1 settings; the 1-GPU diagnostic (job 61946184) showed the canonical chunk bitwise equal across processes
    only in this setting. '0': matmul off, cuDNN off (SC_ZP_BUILDER_CUDNN_TF32=1: cuDNN on) = the stock child's settings
    (M1: TF32 off in the child). SC_ZP_DETERMINISTIC=1 adds deterministic algorithms.
    apply() sets them for good (the child); as a context (trainer-side builds) they are restored on exit."""

    def __init__(self):
        tf = os.environ.get('SC_ZP_BUILDER_TF32', '1') == '1'           # ruling (A), 25 Nov: TF32 ON in both processes for M2
        self.want = dict(matmul=tf, cudnn=tf or os.environ.get('SC_ZP_BUILDER_CUDNN_TF32', '0') == '1',
                         det=os.environ.get('SC_ZP_DETERMINISTIC', '0') == '1')
        self.off = os.environ.get('SC_ZP_BUILDER_NUMERIC', '1') == '0'    # 0: no settings (the trainer's own: check 2's behaviour)

    def _set(self, matmul, cudnn, det):
        torch.backends.cuda.matmul.allow_tf32 = matmul
        torch.backends.cudnn.allow_tf32 = cudnn
        if det != torch.are_deterministic_algorithms_enabled():
            torch.use_deterministic_algorithms(det, warn_only=True)


    def apply(self):
        if not self.off:
            self._set(self.want['matmul'], self.want['cudnn'], self.want['det'])

    def __enter__(self):
        self.old = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32, torch.are_deterministic_algorithms_enabled())
        self.apply()
        return self

    def __exit__(self, *a):
        if not self.off:
            self._set(*self.old)
        return False


def field_diff(a, b, path='', out=None):
    """Per differing field: path, dtype, n differing, max abs, max rel (floats); integer / bool fields: n differing."""
    out = [] if out is None else out
    if torch.is_tensor(a) and torch.is_tensor(b):
        if a.dtype != b.dtype or a.shape != b.shape:
            out.append(dict(path=path, kind='meta', a=f'{a.dtype}{tuple(a.shape)}', b=f'{b.dtype}{tuple(b.shape)}'))
            return out
        if a.is_floating_point():
            x, y = a.double(), b.double()
            fin = torch.isfinite(x) & torch.isfinite(y)
            nd = int(((x != y) & fin).sum()) + int((torch.isfinite(x) != torch.isfinite(y)).sum())
            if nd:
                ad = (x - y).abs().where(fin, torch.zeros_like(x))
                rd = ad / torch.maximum(x.abs(), y.abs()).clamp_min(1e-300)
                out.append(dict(path=path, kind='float', dtype=str(a.dtype), n_diff=nd, n=int(a.numel()),
                                max_abs=float(ad.max()), max_rel=float(rd.max())))
        else:
            nd = int((a != b).sum())
            if nd:
                out.append(dict(path=path, kind='int', dtype=str(a.dtype), n_diff=nd, n=int(a.numel())))
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                out.append(dict(path=f'{path}/{k}', kind='missing'))
            else:
                field_diff(a[k], b[k], f'{path}/{k}', out)
        return out
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        if len(a) != len(b):
            out.append(dict(path=path, kind='len', a=len(a), b=len(b)))
            return out
        for i, (x, y) in enumerate(zip(a, b)):
            field_diff(x, y, f'{path}[{i}]', out)
        return out
    if torch.is_tensor(a) or torch.is_tensor(b) or type(a) is not type(b):
        out.append(dict(path=path, kind='type'))
    elif not (a == b or (a != a and b != b)):
        out.append(dict(path=path, kind='value', a=repr(a)[:40], b=repr(b)[:40]))
    return out


def canon_verdict(diffs, floor):
    """ZPCANON rule (superintendent, 25 Nov): integer / index / bool fields exact; float fields <= 1e-6 relative, or <= 3x
    the in-process floor of that field when the floor itself is > 1e-6. Returns (pass, reasons)."""
    fl = {d['path']: d.get('max_rel', 0.0) for d in floor if d.get('kind') == 'float'}
    bad = []
    for d in diffs:
        if d.get('kind') != 'float':
            bad.append(d['path'] + ':' + d.get('kind', '?'))
            continue
        lim = 1e-6 if fl.get(d['path'], 0.0) <= 1e-6 else 3.0 * fl[d['path']]
        if d['max_rel'] > lim:
            bad.append(f"{d['path']}:rel {d['max_rel']:.2e} > {lim:.2e}")
    return not bad, bad[:20]


def canon_check(can, bt, Mb, enc_p, geo_p, n_p, mdl, aux, dev, source='producer'):
    """ZPCANON record: the producer's canonical chunk (enc_p, geo_p, n_p) vs a fresh in-update build of the same chunk, the
    in-process FLOOR (the in-update build made twice), the per-row K nll of the real rows from both builds (the class nll,
    grad ENABLED and detached so the compiled inner frames keep training's grad mode, RNG forked, the Test 70 health list left
    untouched) and the verdict of canon_verdict + K <= 1e-6 relative."""
    _, e1, g1, n1 = can.chunk(bt, Mb)
    _, e2, g2, _ = can.chunk(bt, Mb)
    floor = field_diff((e1, g1), (e2, g2))
    diffs = field_diff((e1, g1, n1), (enc_p, geo_p, n_p))
    h = mdl.__dict__.get('_h70')
    hn = None if h is None else len(h)
    with torch.enable_grad(), torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):   # grad ON: the inner
        t1, _ = type(mdl).nll(mdl, e1, g1, aux=aux)          # compiled frames see training's grad mode (no grad_mode recompile)
        t2, _ = type(mdl).nll(mdl, enc_p, geo_p, aux=aux)
        t3, _ = type(mdl).nll(mdl, e1, g1, aux=aux)          # K FLOOR: the same call on the same inputs, twice more
        t4, _ = type(mdl).nll(mdl, e1, g1, aux=aux)
        e1c, g1c = _contig((e1, g1))                          # LAYOUT reference: the in-update inputs as the IPC hand-over
        t5, _ = type(mdl).nll(mdl, e1c, g1c, aux=aux)        # delivers them (every tensor a fresh contiguous copy)
        t1, t2, t3, t4, t5 = t1.detach(), t2.detach(), t3.detach(), t4.detach(), t5.detach()
    if hn is not None:
        del mdl.__dict__['_h70'][hn:]
    a, b, c = t1[:n1].double(), t2[:n_p].double(), t3[:n1].double()
    fin = torch.isfinite(a) & torch.isfinite(b) & torch.isfinite(c)
    rel = lambda x, y: float(((x - y).abs() / x.abs().clamp_min(1e-300))[fin].max()) if bool(fin.any()) else None   # noqa: E731
    absd = lambda x, y: float((x - y).abs()[fin].max()) if bool(fin.any()) else None                                  # noqa: E731
    d4 = t4[:n1].double()
    d5 = t5[:n1].double()
    lay = layout_diff((e1, g1), (enc_p, geo_p))
    fin = fin & torch.isfinite(d4)
    k_rel, k_floor = rel(a, b), max(rel(a, c) or 0.0, rel(a, d4) or 0.0)
    k_abs, k_floor_abs = absd(a, b), max(absd(a, c) or 0.0, absd(a, d4) or 0.0)
    ok, why = canon_verdict(diffs, floor)
    # rule of 25 Nov (superintendent): inputs bitwise equal on every field AND the K nll difference <= the K floor measured in
    # the same run (the same call on one identical input), per row in absolute nats; 1e-6 relative if that floor is 0
    k_ok = (k_abs is not None and bool(torch.equal(torch.isfinite(a), torch.isfinite(b))) and
            (k_abs <= k_floor_abs if (k_floor_abs or 0.0) > 0 else k_rel <= 1e-6))
    if not k_ok:
        why = why + [f'K abs {k_abs} > floor {k_floor_abs} (rel {k_rel})']
    top = lambda L: sorted(L, key=lambda d: -d.get('max_rel', 1.0))[:12]                     # noqa: E731
    return dict(source=source, width=int(Mb), equal=not diffs, passed=bool(ok and k_ok), reasons=why, k_rel_max=k_rel,
                rule='inputs bitwise on every field + K |diff| <= K floor (same run, same call twice on one input)',
                k_vs_layout_ref_abs=absd(d5, b), k_layout_effect_abs=absd(a, d5), layout=lay,
                passed_layout_rule=bool(not diffs and absd(d5, b) is not None and absd(d5, b) <= max(k_floor_abs or 0.0, 0.0)),
                inputs_bitwise=not diffs, k_abs_max=k_abs, k_floor_rel=k_floor, k_floor_abs=k_floor_abs,
                k_floor_bitwise=bool(torch.equal(a, c) and torch.equal(a, d4)), nll_abs_median=float(a[fin].abs().median()) if bool(fin.any()) else None,
                k_bitwise=bool(torch.equal(a, b)), n_diff_fields=len(diffs), diff=top(diffs), floor=top(floor),
                n_floor_fields=len(floor))


def struct_sig(enc, geo):
    """The structure dynamo guards on, without sizes >= 2 (dynamic): geo key ORDER; per entry the type, tuple / list lengths,
    tensor dtype, ndim and per-dim size class (0, 1, >=2); ints by class (0, 1, >=2, negative); bools / None / strings by
    value, floats by type. enc likewise.
    Returns a short sha256 and the record."""
    def one(v):
        if torch.is_tensor(v):
            return ('T', str(v.dtype), tuple(min(int(x), 2) for x in v.shape))
        if isinstance(v, (tuple, list)):
            return (type(v).__name__, len(v), tuple(one(x) for x in v))
        if isinstance(v, dict):
            return ('D', tuple((k, one(x)) for k, x in v.items()))
        if v is None or isinstance(v, (bool, str)):
            return ('V', repr(v))
        if isinstance(v, int):                                            # dynamic ints: 0 / 1 specialised, others symbolic
            return ('I', v if v in (0, 1) else ('neg' if v < 0 else '>=2'))
        return ('S', type(v).__name__)
    rec = (('geo', tuple((k, one(x)) for k, x in geo.items())), ('enc', one(tuple(enc))))
    return hashlib.sha256(repr(rec).encode()).hexdigest()[:16], rec


def struct_diff(rec_a, rec_b, limit=20):
    """Entries where two struct_sig records differ: [(where, a, b)] (geo keys by name, position when the key ORDER differs)."""
    out = []
    ga, gb = dict(rec_a[0][1]), dict(rec_b[0][1])
    ka, kb = [k for k, _ in rec_a[0][1]], [k for k, _ in rec_b[0][1]]
    if ka != kb:
        out.append(('geo key order', [k for k in ka if k not in kb][:5] or 'same set', [k for k in kb if k not in ka][:5] or 'same set'))
        if set(ka) == set(kb):
            first = next(i for i, (x, y) in enumerate(zip(ka, kb)) if x != y)
            out.append(('first order difference at', (first, ka[first]), (first, kb[first])))
    for k in ka:
        if k in gb and ga[k] != gb[k]:
            out.append((f'geo/{k}', repr(ga[k])[:120], repr(gb[k])[:120]))
        if len(out) >= limit:
            break
    if rec_a[1] != rec_b[1]:
        out.append(('enc', repr(rec_a[1][1])[:160], repr(rec_b[1][1])[:160]))
    return out[:limit]


def _contig(x):
    if torch.is_tensor(x):
        return x.detach().clone(memory_format=torch.contiguous_format) if x.layout == torch.strided else x
    if isinstance(x, dict):
        return {k: _contig(v) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(_contig(v) for v in x)
    if isinstance(x, list):
        return [_contig(v) for v in x]
    return x


def layout_diff(a, b, path='', out=None):
    """Tensors whose strides / contiguity / storage sharing differ between two equal-valued structures (counts + examples)."""
    out = dict(n=0, stride=0, contig=0, examples=[]) if out is None else out
    if torch.is_tensor(a) and torch.is_tensor(b):
        out['n'] += 1
        if a.stride() != b.stride():
            out['stride'] += 1
            if len(out['examples']) < 8:
                out['examples'].append((path, tuple(a.shape), a.stride(), b.stride(), a.is_contiguous(), b.is_contiguous()))
        if a.is_contiguous() != b.is_contiguous():
            out['contig'] += 1
        return out
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b:
                layout_diff(a[k], b[k], f'{path}/{k}', out)
        return out
    if isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        for i, (x, y) in enumerate(zip(a, b)):
            layout_diff(x, y, f'{path}[{i}]', out)
    return out


def c62_class(geo):
    """The class signature of geo['c62']: every int / bool entry by class (0, 1, >=2), the sorted key set's sha (keys such as
    id_* exist only when NI > 0), and the leading-dim class of every tensor entry. None without c62."""
    c = geo.get('c62') if isinstance(geo, dict) else None
    if not isinstance(c, dict):
        return None
    ints = {k: (v if v in (0, 1) else '>=2') for k, v in c.items() if isinstance(v, int) and not isinstance(v, bool)}
    dims = {k: min(int(v.shape[0]), 2) for k, v in c.items() if torch.is_tensor(v) and v.ndim}
    keys = hashlib.sha256(','.join(sorted(map(str, c))).encode()).hexdigest()[:8]
    full = hashlib.sha256(json.dumps(c62_struct(geo), sort_keys=False).encode()).hexdigest()[:8]   # dtypes, devices, order too
    return json.dumps(dict(ints=ints, keys=keys, n_keys=len(c), dims01={k: d for k, d in dims.items() if d < 2}, struct=full), sort_keys=True)


def to_device(x, dev):
    if torch.is_tensor(x):
        return x.to(dev)
    if isinstance(x, dict):
        return {k: to_device(v, dev) for k, v in x.items()}
    if isinstance(x, tuple):
        return tuple(to_device(v, dev) for v in x)
    if isinstance(x, list):
        return [to_device(v, dev) for v in x]
    return x


def c62_struct(geo):
    """{entry: structure} of geo['c62'] as dynamo sees it: tensors (dtype, per-dim class 0/1/>=2, device type), ints by class,
    bools / strings / None by value, nested containers recursively. None without c62."""
    c = geo.get('c62') if isinstance(geo, dict) else None
    if not isinstance(c, dict):
        return None

    def one(v):
        if torch.is_tensor(v):
            return f'T {str(v.dtype)[6:]} {tuple(min(int(x), 2) for x in v.shape)} {v.device.type}'
        if isinstance(v, bool) or v is None or isinstance(v, str):
            return f'V {v!r}'
        if isinstance(v, int):
            return f"I {v if v in (0, 1) else ('neg' if v < 0 else '>=2')}"
        if isinstance(v, dict):
            return {str(k): one(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [one(x) for x in v]
        return f'S {type(v).__name__}'
    return {str(k): one(v) for k, v in c.items()}


def c62_struct_diff(a, b, limit=30):
    """Entries where two c62_struct records differ (missing keys, different structure), and whether the key order differs."""
    if a is None or b is None:
        return ['no c62']
    out = []
    if list(a) != list(b) and set(a) == set(b):
        out.append('key order differs')
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            out.append(f'{k}: only in {"second" if k not in a else "first"}')
        elif a[k] != b[k]:
            out.append(f'{k}: {str(a[k])[:80]} vs {str(b[k])[:80]}')
        if len(out) >= limit:
            break
    return out


# ------------------------------------------------------------------------------------------------ per-class example chunks (25 Nov)
def example_key(geo):
    """The class key of a canonical chunk: c62_class (ints / keys / 0-1 dims / full structure with dtypes and devices)."""
    return c62_class(geo)


def save_example(dirpath, bC, eC, gC, n, info):
    """One stored producer-built canonical chunk per class (atomic: tmp + rename; an existing class is not rewritten).
    Returns the file name if written, else None."""
    k = example_key(gC)
    h = hashlib.sha256(str(k).encode()).hexdigest()[:8]
    path = os.path.join(dirpath, f'c62g_{h}.pt')
    if os.path.exists(path):
        return None
    os.makedirs(dirpath, exist_ok=True)
    tmp = f'{path}.tmp{os.getpid()}'
    torch.save(dict(cls=k, struct=c62_struct(gC), canon=_contig(to_device((bC, eC, gC), 'cpu')), n=int(n), info=info), tmp)
    os.replace(tmp, path)
    return os.path.basename(path)


def ni_probe(FS, m, table, rule, switch, spaths, dseed, Bl, chunk, dev, spec):
    """The deliberate NI >= 2 batch: SC_ZP_NI_PROBE = 'world:rank:pool:batch' (default '1:0:4:1', the CPU scan's batch 1,
    which carries inner decisions). A SEPARATE stream (the training stream is untouched); returns the produced chunks of that
    batch. bld65.STEP is set to the batch index for the parse draw and restored."""
    import bld65
    w, r, pool, nb = (int(x) for x in spec.split(':'))
    st = FS.ShardStream(spaths, r, w, dev, dseed, K=pool)
    gen = torch.Generator(device=dev).manual_seed(1000 + dseed + 7919 * r)
    pr = FS.StreamProducer(m, table, st, rule, switch, Bl, gen, chunked=chunk)
    old = bld65.STEP[0]
    out = None
    try:
        for b in range(1, nb + 1):
            bld65.STEP[0] = b
            out = pr.produce()
    finally:
        bld65.STEP[0] = old
    del pr, st
    return out
