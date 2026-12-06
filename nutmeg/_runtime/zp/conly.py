"""UQ front E, C-only pilot (23 Nov 2026). New file: M1's composition block C (topo76.TopoModel76 + z') built, scored,
trained and loaded WITHOUT K. Nothing in the stock or zp sources is edited; every switch defaults to M1's C.

M1's C, as TRAINED (trainzp91 order, read from its source and the run's START / contract):
  TopoModel76(d=256, L=6, H=8, ff=4, nfreq=8, support(m1=0, m2=37.2155..., E 0.2-9 GeV), s_loss) under fork_rng +
  manual_seed(6700 + seed) (built on the CPU RNG, then moved: the init is device independent);
  night_draws.exact_topology.install(train_serial_prefix=True); cbucket91.install; open_remnant91.composition.install;
  zp.trainer_hooks.setup_c (z' injection, seed 72000 + seed). The z' map (ZMap, seed 70000 + seed) is registered on K in M1.
  FINDING (23 Nov, tests/probe_cb.py): cbucket91 puts `forward` in C's INSTANCE dict before setup_c swaps C's class to the
  ZTopo mixin, so ZTopo.forward (which adds zc to the token / EOS positions) never runs in training: M1's C saw z' at the
  three prefix positions only (i1, i2, s; ZTopo.embed_prefix). zp.evalzp.load_zp installs no cbucket, so every load_zp
  score / sample of M1's C added zc at positions 3.. as well: a function the network was never trained with.
  Here: inj='add' (default) = the trained function (prefix only, cbucket kept); path='eval' reproduces load_zp's OLD function.
  FIXED 23 Nov: load_zp now installs cbucket91 in the trainer's order (its old function: c_path='legacy_all_positions') and
  is gated by zp.evalgate (the trainer's logged C / K validation reproduced; results/evalgate/).

Switches (opts; env names in trainc.py):
  mode  'full' | 'drop'      drop: the remnant-mode term (log p of the mode token after EOS) is not counted, for every world;
                             rows are not masked for a mode-mask failure. Sampling then fixes the mode (sample_c).
  inj   'add' | 'film'       film: h <- h * (1 + g(z')) + b(z') on EVERY input position before the transformer; b = M1's
                             injection (zp_inj + zp_sel, the same modules and seeds), g = a new zero-last-layer Injection
                             (zp_film, seed 73000 + seed); the additive prefix term is off. At init g = b = 0 exactly, so the
                             function equals the additive one bitwise. The length bucketing is cbucket91's logic, copied, with
                             the per-row (g, b) subset with the rows.
        'add_all'            additive b(z') on EVERY input position (the FiLM path with g = 0 and no zp_film module): separates
                             WHERE z' enters (A: prefix only) from HOW (C: scale and shift). Default off.
  sel   'mask' | 'option3'   option3: rows of worlds declared under a selection (GiBUU, CC) enter C's loss with their own
                             weight as -log p(list | s, z') + log P(CC | s, z') at the INCLUSIVE selection (zp_sel = 0:
                             the selection embedding and the division would condition twice); P(CC) = exact prefix sum (p_cc).
  worlds None | [tags]       train on these registry entries only (the stream draws from their rows only).
"""
from __future__ import annotations

import math
import os
import sys
from contextvars import ContextVar
from types import MethodType

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---- every input path comes from the environment (defaults: the NERSC layout). Source trees: SC_T (test46 fastsc), SC_T52,
# SC_T59, SC_S76 (test76 source76: topo76, lb67, topo67, fact67, ...), SC_S88, SC_S90, ZP_EXTRA_PATH (os.pathsep list, e.g.
# the nutmeg source and the open-remnant pin), ZP_EVAL76 (eval76, appended). Data: ZP_ROOT (front E run tree) and
# ZP_TABLES (mixed shards dir, = SC_SHARDS), ZP_WORLDS (registry json), ZP_HELDOUT (held-out dir), ZP_M1_SNAP (M1 snapshot),
# ZP_M1_LOG (M1 train json, test t1), ZP_VAL (val.pt for t1), ZP_CCHECK (c_check.json, test t6), ZP_OUT (test outputs).
# Read by imported stock modules: LB67_CACHE (lb67's 0.99 GB DP tables, its own env), ZP_LB65_CATALOG (lb65 / lb67 class catalog,
# patched here), T21C_DIR (nutmeg source parent; t29's env), T24_DIR, SC_T33, SC_CF (fastsc's env).
GV_ROOT = os.environ.get('GV_ROOT', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}')          # the one prefix of every default path
R = os.environ.get('ZP_RUNS', f'{GV_ROOT}/runs')
M1_PATHS = dict(SC_T=f'{R}/test46_scaling_speed', SC_T52=f'{R}/test52_trainer_speed', SC_T59=f'{R}/test59_recursive_subsystems/source',
                SC_S76=f'{R}/test76_initial_tokens/source76', SC_S88=f'{R}/test88_k_redesign/source88',
                SC_S90=f'{R}/test90k_transformer/source90')


def zroot():
    return os.environ.get('ZP_ROOT', f'{R}/zprime_front_e')


def data_path(key):
    E = os.environ.get
    z = zroot()
    d = dict(ZP_TABLES=E('SC_SHARDS') or f'{z}/m1_tables', ZP_HELDOUT=f'{z}/m1_heldout_spread2',
             ZP_M1_SNAP=f'{z}/runs/m1/arms/G4zp.snap_52000.pt', ZP_M1_LOG=f'{z}/runs/m1/results/train_G4zp.json',
             ZP_CCHECK=f'{z}/results/c_check.json', ZP_OUT=f'{z}/cpilot')
    if key == 'ZP_WORLDS':
        return E('ZP_WORLDS') or E('SC_ZP_WORLDS') or os.path.join(data_path('ZP_TABLES'), 'worlds.json')
    return E(key) or d[key]


def heldout_file(tag):
    return os.path.join(data_path('ZP_HELDOUT'), f'heldout_{tag}.pt')
M1_SWITCHES = dict(SC_EXACT_TOPOLOGY91='1', SC_OPEN_REMNANT91='1', OPEN_REMNANT_FAST_COMPLETION='1')
# M1's C recipe (runs/m1 START line, contract t76; SC_* of nersc/train_zp.sh + the paired91 V0 broad_clip_v1 env)
T76 = dict(d=256, L=6, H=8, ff=4, nfreq=8)
SUPPORT = (0.0, 37.21552658081055, 0.2, 9.0)                 # SC_T76_M1, SC_T76_M2, SC_T76_ELO, SC_T76_EHI
C_LR, ZMAP_LR, BETA2, EPS = 1e-3, 2e-3, 0.95, 1e-8            # SC_TOPO67_LR; z' map: K's base LR (muP multiplier 1); SC_BETA2
CLIP_K, CLIP_WIN, EMA, WARMUP = 3.0, 256, 0.999, 156          # SC_CLIP_ADAPT, SC_CLIP_WIN, SC_EMA, SC_WARMUP
SNAP_AT, SNAP_EVERY = (1, 300, 2500, 5000, 12500, 30000), 2500
B_M1, RANKS_M1, POOL_M1, DSEED_M1 = 4096, 4, 8, 1
CONTINUUM, GROUND = 1, 0                                      # lb67.mode_masks columns (ground, continuum)
MU_PDG = 13
OPTS0 = dict(mode='full', inj='add', sel='mask', worlds=None)

_FILM = ContextVar('conly_film', default=None)
_BUCKET = ContextVar('conly_bucket', default=False)


# ============================================================================================== environment
def prelude():
    """sys.path in trainzp91's order (its first lines + trainsc header), without K's installs; M1's switches."""
    zps = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    stock = dict(LB67_CACHE=f'{R}/test67_factorised_topology/results/lb67_tables_v2.pt',
                 ZP_LB65_CATALOG=f'{R}/test59_recursive_subsystems/data/catalog_cache.pt',
                 T21C_DIR=f'{R}/test21c_brc_stage_a_gpu', T24_DIR=f'{R}/test24_pair_lines', T29_DATA=f'{R}/test29_pre_t_combined/data',
                 T29_V3=f'{R}/test21c_brc_stage_a_gpu/stage_a_selected_v3.pt', SC_T33=f'{R}/test33_speed', SC_CF=f'{R}/compile_fix_c2f')
    for k, v in {**M1_PATHS, **M1_SWITCHES, **stock}.items():   # stock modules' own env names, all under GV_ROOT by default
        os.environ.setdefault(k, v)
    os.environ.setdefault('T29_DEVICE', 'cuda' if torch.cuda.is_available() and os.environ.get('CUDA_VISIBLE_DEVICES', 'x') != '' else 'cpu')
    E = os.environ.get
    for p in [q for q in E('ZP_EXTRA_PATH', '').split(os.pathsep) if q][::-1] + [zps, E('SC_S90'), E('SC_S88')]:
        if p not in sys.path:
            sys.path.insert(0, p)
    if E('SC_T') not in sys.path:
        sys.path.insert(0, E('SC_T'))
    if E('SC_T52') not in sys.path:
        sys.path.insert(1, E('SC_T52'))
    import fastsc  # noqa: F401  (test33_speed and compile_fix_c2f onto sys.path, as in the trainer)
    for p in (E('SC_T59'), E('SC_S76'), zps):
        if p in sys.path:
            sys.path.remove(p)
        sys.path.insert(0, p)
    ev = E('ZP_EVAL76') or os.path.join(os.path.dirname(E('SC_S76')), 'eval76')
    if ev not in sys.path:
        sys.path.append(ev)
    cat = E('ZP_LB65_CATALOG')                     # lb65 / lb67 hard-code the NERSC catalog_cache.pt path (no env of their own)
    if cat and os.path.realpath(cat) != os.path.realpath(getattr(__import__('lb65'), 'CATALOG')):
        import lb65
        lb65.CATALOG = cat
        lb65.Tables.__init__.__defaults__ = (cat,) + lb65.Tables.__init__.__defaults__[1:]
        import lb67
        lb67.CATALOG = cat
    return zps


def parse_opts(env=os.environ):
    o = dict(OPTS0)
    o['mode'] = env.get('SC_C_MODE', 'full') or 'full'
    o['inj'] = env.get('SC_C_INJ', 'add') or 'add'
    o['sel'] = env.get('SC_C_SEL', 'mask') or 'mask'
    w = env.get('SC_C_WORLDS', '')
    o['worlds'] = sorted(t for t in w.replace(':', ',').split(',') if t) or None
    assert o['mode'] in ('full', 'drop') and o['inj'] in ('add', 'film', 'add_all') and o['sel'] in ('mask', 'option3'), o
    return o


# ============================================================================================== patched nll (term capture)
def _install_nll(c):
    """exact_topology's strict score (same prefix replacement, same mass prefix) with the list and mode terms kept apart.
    nll_list = (-sum lp) + (-lpm) is bitwise -(sum lp + lpm) (IEEE rounding is sign symmetric); with c._c_mode_drop the mode
    term and the mode-mask exclusion are dropped. Extra info keys: nll_tok, nll_mode, lp_tok [B, T], y_tok [B, T]."""
    import topo76
    from night_draws.exact_topology import _eager_mass_prefix, _patch, _strict_prefix, _verified_cuda_prefix
    mass_prefix = _verified_cuda_prefix() if c.cls.weight.is_cuda else _eager_mass_prefix

    def score_prefix(model, lists, n, init):
        return _strict_prefix(model, lists, n, init, mass_prefix=mass_prefix)

    score = _patch(topo76.TopoModel76.nll, [
        ("topo67.TopoModel.prefix_states(self, lists, n, init)", "_strict_prefix(self, lists, n, init)"),
        ("    masked_truth = ~tgt_ok.all(1) | ~mode_ok | ~inside",
         "    _drop = bool(getattr(self, '_c_mode_drop', False))\n"
         "    masked_truth = (~tgt_ok.all(1) | ~inside) if _drop else (~tgt_ok.all(1) | ~mode_ok | ~inside)"),
        ("    nll_list = -(lp.double().sum(1) + lpm.double())",
         "    _ntok = -lp.double().sum(1)\n    _nmode = -lpm.double()\n    nll_list = _ntok if _drop else _ntok + _nmode"),
        ("    return nll, dict(masked_truth=masked_truth, n=n, nll_s=nll_s.detach(), nll_list=nll_list.detach(), s_inside=inside)",
         "    return nll, dict(masked_truth=masked_truth, n=n, nll_s=nll_s.detach(), nll_list=nll_list.detach(), s_inside=inside,\n"
         "                     nll_tok=_ntok.detach(), nll_mode=_nmode.detach(), lp_tok=lp.detach(), y_tok=y, mode_ok=mode_ok)"),
    ], {"_strict_prefix": score_prefix})
    assert 'nll' in c.__dict__, 'exact_topology must be installed first'
    c.nll = MethodType(score, c)


# ============================================================================================== FiLM + bucketing
def _apply_film(h):
    f = _FILM.get()
    if f is None:
        return h
    g, b = f
    assert g.shape[0] == h.shape[0] == b.shape[0], ("FiLM rows != C rows", g.shape, b.shape, h.shape)
    return h * (1 + g[:, None].to(h)) + b[:, None].to(h)


def _install_film_bucket(model, short_max=12):
    """cbucket91.install's length bucketing (same logic, same short_max) around a native forward with FiLM before the
    transformer. The per-row (g, b) are read from the instance (_cz_g, _zp_now) and subset with the rows."""
    import lb67
    import topo76
    from night_draws.exact_topology import _patch, validate
    validate(getattr(model, "exact_topology91", None))
    if "nll_rows" in model.__dict__ or "forward" in model.__dict__:
        raise ValueError("Conflicting C76 length bucketing installation")
    fwd = _patch(topo76.TopoModel76.forward, [
        ("    h = self.tr(h, mask=self.causal[:L, :L], is_causal=True)",
         "    h = _film(h)\n    h = self.tr(h, mask=self.causal[:L, :L], is_causal=True)")], {"_film": _apply_film})
    native = MethodType(fwd, model)
    original_rows = model.nll_rows
    short_tokens = short_max + 1

    def call(film, *a):
        tok = _FILM.set(film)
        try:
            return native(*a)
        finally:
            _FILM.reset(tok)

    def sub(film, idx):
        return None if film is None else (film[0][idx], film[1][idx])

    def nll_rows(self, rows):
        token = _BUCKET.set(True)
        try:
            return original_rows(rows)
        finally:
            _BUCKET.reset(token)

    def forward(self, prefix, cf, x_tok, feats):
        g, b = self.__dict__.get('_cz_g'), self.__dict__.get('_zp_now')
        film = None if g is None else (g, b)
        tokens = x_tok.size(1)
        if not _BUCKET.get() or tokens <= short_tokens or x_tok.size(0) == 0:
            return call(film, prefix, cf, x_tok, feats)
        long = x_tok[:, short_max] < lb67.NTOK
        short_count = int((~long).sum())
        if short_count == 0:
            return call(film, prefix, cf, x_tok, feats)
        pad = (0, 0, 0, tokens - short_tokens)
        if short_count == x_tok.size(0):
            short = call(film, prefix, cf, x_tok[:, :short_tokens], feats[:, :short_tokens + 1])
            return F.pad(short, pad)
        order = long.to(torch.int32).argsort(stable=True)
        short_idx, long_idx = order.split((short_count, len(order) - short_count))
        sh = call(sub(film, short_idx), prefix[short_idx], cf[short_idx], x_tok[short_idx, :short_tokens],
                  feats[short_idx, :short_tokens + 1])
        lh = call(sub(film, long_idx), prefix[long_idx], cf[long_idx], x_tok[long_idx], feats[long_idx])
        hidden = torch.cat((F.pad(sh, pad), lh))
        return torch.empty_like(hidden).index_copy_(0, order, hidden)

    model.nll_rows = MethodType(nll_rows, model)
    model.forward = MethodType(forward, model)


def _film_g(c, init):
    """g(z') [B, d] of a FiLM C (zeros for 'add_all')."""
    from . import install as ZI
    zm = c.__dict__['_zp_map']
    if 'zp_film' not in c._modules:
        return torch.zeros(len(init['zp_world']), int(c.cls.embedding_dim), device=c.cls.weight.device, dtype=c.cls.weight.dtype)
    return c.zp_film(ZI.z_of_payload(zm, ZI.pack(init, zm).to(c.cls.weight.device)).to(c.cls.weight))


def _install_film_z(c, seed, with_g=True):
    """FiLM: register zp_film (zero last layer), turn the additive prefix term off, compute g(z') per call. with_g False
    ('add_all'): no zp_film, g = 0 (the shift b alone on every position)."""
    import topo76
    from .zmap import Injection
    d = int(c.cls.embedding_dim)
    zm = c.__dict__['_zp_map']
    if with_g:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73000 + int(seed))
            film = Injection(zm.zdim, d)
        c.add_module('zp_film', film.to(c.cls.weight.device))
    c.__dict__['embed_prefix'] = MethodType(topo76.TopoModel76.embed_prefix, c)
    for name in ('nll', 'sample'):
        inner = c.__dict__[name]

        def outer(init, *a, _f=inner, **kw):
            if 'zp_world' not in init:
                return _f(init, *a, **kw)
            g = _film_g(c, init)
            saved = c.__dict__.get('_cz_g')
            c.__dict__['_cz_g'] = g
            try:
                return _f(init, *a, **kw)
            finally:
                if saved is None:
                    c.__dict__.pop('_cz_g', None)
                else:
                    c.__dict__['_cz_g'] = saved
        c.__dict__[name] = outer


# ============================================================================================== build / load
def build_c(dev, seed, worlds_json, opts=None, path='train'):
    """M1's C in trainzp91's install order (+ the switches). Returns (c, zc); zc.zmap is NOT a parameter of c (as in M1:
    registered on K): optimise list(c.parameters()) and list(zc.zmap.parameters()).
    path='eval' reproduces zp.evalzp.load_zp's function for an additive C (zc also at the token positions)."""
    opts = dict(OPTS0, **(opts or {}))
    dev = torch.device(dev)
    import topo76
    import cbucket91
    from night_draws import exact_topology
    from open_remnant91 import composition, integration
    from . import install as ZI
    from . import trainer_hooks as ZT
    sup = topo76.support_record(*SUPPORT)
    with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
        torch.manual_seed(6700 + int(seed))
        c = topo76.TopoModel76(**T76, support=sup, s_loss=True, dev=dev)
    exact_topology.install(c, train_serial_prefix=True)
    _install_nll(c)
    if opts['inj'] in ('film', 'add_all'):
        _install_film_bucket(c)
    else:
        cbucket91.install(c)
    composition.install(c, integration.resolve_catalog(c))
    zc = ZT.ZPContext(worlds_json, dev, seed)
    zc.zmap.to(dev)
    ZI.patch_builders(zc.zmap)
    ZT.setup_c(c, zc, seed)
    if opts['inj'] in ('film', 'add_all'):
        _install_film_z(c, seed, with_g=opts['inj'] == 'film')
    if path == 'eval':
        assert opts['inj'] == 'add', "the eval path is load_zp's additive function"
        del c.__dict__['forward']                   # ZTopo.forward (zc at positions 3..) -> native forward
    c._c_mode_drop = opts['mode'] == 'drop'
    c._c_film = opts['inj'] in ('film', 'add_all')
    c._c_opts = dict(opts, path=path)
    c.tables()
    return c, zc


def zmap_param_count(zc):
    return len(list(zc.zmap.parameters()))


def load_m1(c, zc, ck, which='raw'):
    """M1 snapshot (trainzp91 format) -> C and the z' map. raw: topo_model + model['zp_map.*']; ema: topo_ema_list (C's
    parameter order) + the z' map's entries of K's EMA list (its tail, before K's zp_inj: zp.evalzp's layout)."""
    if which == 'raw':
        miss, unexp = c.load_state_dict(ck['topo_model'], strict=False)
        assert not unexp and all(k.startswith('zp_film') for k in miss), (miss, unexp)
        sd = {k[len('zp_map.'):]: v for k, v in ck['model'].items() if k.startswith('zp_map.')}
        zc.zmap.load_state_dict(sd)
    else:
        cp = [p for n, p in c.named_parameters() if not n.startswith('zp_film')]
        tl = ck['topo_ema_list']
        assert len(tl) == len(cp), (len(tl), len(cp))
        zp = list(zc.zmap.parameters())
        tail = ck['ema'][-(len(zp) + 4):-4]
        with torch.no_grad():
            for p, t in zip(cp, tl):
                assert p.shape == t.shape
                p.copy_(t.to(p))
            for p, t in zip(zp, tail):
                assert p.shape == t.shape, (p.shape, t.shape)
                p.copy_(t.to(p))
        wp = ck['model'].get('zp_map.world_parts')
        assert wp is None or torch.equal(wp.to(zc.zmap.world_parts), zc.zmap.world_parts)
    return c, zc


# ============================================================================================== loss
C_KEYS = ('classes', 'slot_mask', 'variable', 'W', 'initial_p4', 'kmag', 'initial_species_id', 'initial_mask',
          'zp_world', 'zp_dial', 'zp_free', 'zp_sel', 'zp_sfac', 'zp_w', 'zp_rem_phys')


PCC = dict(prune=1e-7, beam=64, tol=1e-3, chunk=4096, start=0)     # option 3 settings (SC_C_PCC_* in trainc.py)


def c_loss(c, zc, bt, B, opts, pcc=None, step=None):
    """C's training term for one batch: sum over finite, unmasked rows of w_i * nll_i, / B (trainzp91: tmdl.nll_rows(
    ZT.c_rows(bt)), ZT.c_weight). Returns (loss, stats).
    option3 (opts['sel']): rows of selected worlds at zp_sel 0, weight zp_w, term nll_i + log P(CC | s, z'). P(CC) by p_cc
    (no-grad enumeration); its gradient w_i / B * grad log P(CC) is accumulated HERE by pcc_backward (chunked teacher-forced
    passes), the returned loss carries the rest. A row enters only when its P(CC) is CERTIFIED (pruned bound <= tol x P) and
    step >= pcc['start']; other selected rows stay masked, as in M1 (counted)."""
    from . import trainer_hooks as ZT
    from .open_rows import OpenRows
    pcc = dict(PCC, **(pcc or {}))
    rows = OpenRows.c_rows(bt)
    sel_rows = zc.selected.to(bt['zp_world'].device)[bt['zp_world']]
    op3 = opts['sel'] == 'option3'
    if op3:
        rows = dict(rows, zp_sel=torch.where(sel_rows, torch.zeros_like(rows['zp_sel']), rows['zp_sel']))
    tl, info = c.nll_rows(rows)
    ok = torch.isfinite(tl) & ~info['masked_truth']
    w = ZT.c_weight(bt, zc).to(tl)
    st = dict(rows=int(ok.sum()), masked=int(info['masked_truth'].sum()))
    if op3:
        idx = (sel_rows & ok).nonzero().flatten()
        st.update(sel_rows=len(idx), sel_cert=0, pruned_max=0.0, log_pcc=None)
        if len(idx) and (step is None or step >= pcc['start']):
            import topo76
            sub = {k: v[idx] for k, v in rows.items() if torch.is_tensor(v) and v.ndim and len(v) == len(tl)}
            init = topo76.init_features(sub)
            res = p_cc(c, init, prune=pcc['prune'], beam=pcc['beam'])
            cert = (res['bound'] <= pcc['tol'] * res['logP'].exp()) & torch.isfinite(res['logP'])
            wsel = torch.where(cert, bt['zp_w'][idx].to(tl), torch.zeros_like(tl[idx]))
            if bool(cert.any()):
                pcc_backward(c, init, res, wsel / B, chunk=pcc['chunk'])
            w = w.index_copy(0, idx, wsel)
            tl = tl.index_add(0, idx, torch.where(cert, res['logP'], torch.zeros_like(res['logP'])).to(tl))
            st.update(sel_cert=int(cert.sum()), pruned_max=float(res['bound'].max()),
                      log_pcc=float(res['logP'][cert].mean()) if bool(cert.any()) else None, pcc_seqs=int(len(res['rid'])))
    tz = torch.where(ok, tl * w, torch.zeros_like(tl))
    return tz.sum() / B, dict(st, nll_sum=float(torch.where(ok, tl, torch.zeros_like(tl)).detach().sum()),
                              ws=float(w[ok].sum()), info=info, tl=tl.detach(), ok=ok & (w > 0) if op3 else ok)


# ============================================================================================== P(CC) prefix sum
def mu_token(LB):
    cls = (LB.pdg.cpu() == MU_PDG).nonzero().flatten()
    assert len(cls) == 1
    t = int(LB.tok_of_class.cpu()[int(cls[0])])
    assert t >= 0
    return t


def _zcall(c, init, fn):
    """fn() inside the rows' z' context (C's own _zp_call; + g(z') for a FiLM C)."""
    if 'zp_world' not in init:
        return fn()
    if not getattr(c, '_c_film', False):
        return c._zp_call(init, fn)
    c.__dict__['_cz_g'] = _film_g(c, init)
    try:
        return c._zp_call(init, fn)
    finally:
        c.__dict__.pop('_cz_g', None)


@torch.no_grad()
def p_cc(c, init, prune=1e-7, beam=64, max_paths=400000):
    """P(a mu- in the list | s, z') per row by exact enumeration over C's canonical order (no gradient; pcc_backward gives it).
    A list with a mu- has a unique prefix of tokens before the mu- token (every token of smaller index: the classes before mu-),
    so P(CC) = sum_prefix P(prefix) P(next = mu- | prefix). Prefixes are grown depth by depth with C's own masks and state
    features (as C.sample); a prefix is dropped when its probability is < prune or it falls outside the row's `beam` most
    probable live prefixes, and its probability is added to the row's bound (the CC mass it could still carry is at most
    that). Returns dict(logP [B], bound [B], rid / lists / n / l [Q] = the terminal sequences prefix + mu- and log P of each)."""
    import lb67
    import topo76
    LB = c.tables()
    dev = LB.dev
    mu = mu_token(LB)
    init = {k: v.to(dev) for k, v in init.items()}
    film = bool(getattr(c, '_c_film', False))

    def run():
        from night_draws.exact_topology import _eager_mass_prefix, _strict_prefix
        cls_i, m, X0 = c.initial(init)
        B = len(cls_i)
        s = init['s'].double()
        empty = torch.full((B, lb67.S_MAX), -1, dtype=torch.long, device=dev)
        _, _, _, _, _, W, E = _strict_prefix(c, empty, torch.zeros(B, dtype=torch.long, device=dev), init, mass_prefix=_eager_mass_prefix)
        prefix, cf = c.embed_prefix(cls_i, s, m)
        g_rows, b_rows = (c.__dict__.get('_cz_g'), c.__dict__.get('_zp_now')) if film else (None, None)
        rid = torch.arange(B, device=dev)
        X, M = X0.clone(), torch.zeros(B, dtype=torch.float64, device=dev)
        jl = torch.zeros(B, dtype=torch.long, device=dev)
        sl = torch.full((B,), lb67.S_MAX, dtype=torch.long, device=dev)
        lp = torch.zeros(B, dtype=torch.float64, device=dev)
        x_tok = torch.full((B, lb67.S_MAX + 2), lb67.NTOK, dtype=torch.long, device=dev)
        feats = torch.zeros(B, lb67.S_MAX + 2, topo76.NF, device=dev)
        bound = torch.zeros(B, dtype=torch.float64, device=dev)
        T_r, T_x, T_n, T_l = [], [], [], []
        for t in range(lb67.S_MAX):
            if not len(rid):
                break
            assert len(rid) <= max_paths, f'P(CC) enumeration: {len(rid)} live prefixes'
            al, lcs = LB.masks(jl, sl, X, M, W[rid], E[rid])
            feats[:, t] = c.state_features(X, sl, M, W[rid], lcs, X0[rid])
            if film:
                c.__dict__['_cz_g'], c.__dict__['_zp_now'] = g_rows[rid], b_rows[rid]
            h = c.forward(prefix[rid], cf[rid], x_tok[:, :t], feats)
            if film:
                c.__dict__['_cz_g'], c.__dict__['_zp_now'] = g_rows, b_rows
            lg = c.head(h[:, 2 + t]).float().masked_fill(~al, float('-inf'))
            lsm = torch.log_softmax(lg, -1).double()
            hit = al[:, mu].nonzero().flatten()
            if len(hit):
                xt = x_tok[hit, :lb67.S_MAX].clone()
                xt[:, t] = mu
                xt[:, t + 1:] = -1
                T_r.append(rid[hit]); T_x.append(xt); T_n.append(torch.full((len(hit),), t + 1, device=dev)); T_l.append(lp[hit] + lsm[hit, mu])
            pi, tk = al[:, :mu].nonzero(as_tuple=True)          # prefix tokens: every token before mu- (masks: >= last)
            nlp = lp[pi] + lsm[pi, tk]
            keep = nlp >= math.log(prune)
            if beam and bool(keep.any()):
                # the row's `beam` most probable children (rank within the row by descending log P)
                kk = keep.nonzero().flatten()
                o1 = torch.argsort(nlp[kk], descending=True, stable=True)
                o2 = torch.argsort(rid[pi[kk[o1]]], stable=True)
                ordr = kk[o1[o2]]
                rr = rid[pi[ordr]]
                first = torch.ones_like(rr, dtype=torch.bool); first[1:] = rr[1:] != rr[:-1]
                start = torch.cummax(torch.where(first, torch.arange(len(rr), device=dev), torch.zeros_like(rr)), 0)[0]
                rank = torch.arange(len(rr), device=dev) - start
                keep = torch.zeros_like(keep); keep[ordr[rank < beam]] = True
            bound.index_add_(0, rid[pi[~keep]], nlp[~keep].exp())
            pi, tk, nlp = pi[keep], tk[keep], nlp[keep]
            rid, lp = rid[pi], nlp
            X = X[pi] - LB.qtok[tk]
            M = M[pi] + LB.mtok[tk]
            jl, sl = tk, sl[pi] - 1
            x_tok = x_tok[pi].clone()
            x_tok[:, t] = tk
            feats = feats[pi].clone()
        if len(rid):
            bound.index_add_(0, rid, lp.exp())                  # prefixes still live at the slot limit (not reached in practice)
        r_, l_ = torch.cat(T_r), torch.cat(T_l)
        mx = torch.full((B,), -math.inf, dtype=torch.float64, device=dev).scatter_reduce(0, r_, l_, 'amax')
        mx0 = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
        acc = torch.zeros(B, dtype=torch.float64, device=dev).index_add(0, r_, (l_ - mx0[r_]).exp())
        return dict(logP=torch.log(acc) + mx0, bound=bound, rid=r_, lists=torch.cat(T_x), n=torch.cat(T_n), l=l_)

    return _zcall(c, init, run)


def seq_logp(c, init, lists, n):
    """sum_{j<n} log p(t_j | t_<j, s, z') [P] float64 for ascending token lists [P, S_MAX] (-1 pad) of n tokens: C's masks,
    state features and forward exactly as teacher forcing (TopoModel76.nll on the strict prefix), without EOS, mode and s
    terms. Call inside the rows' z' context (_zcall)."""
    import lb67
    from night_draws.exact_topology import _eager_mass_prefix, _strict_prefix
    LB = c.tables()
    dev = LB.dev
    lists = lists.to(dev).long()
    P = lists.shape[0]
    cls_i, m, X0 = c.initial(init)
    s = init['s'].double()
    Xc, Mc, jl, sl, live, W, E = _strict_prefix(c, lists, n, init, mass_prefix=_eager_mass_prefix)
    Xc = X0[:, None] - (torch.tensor(LB.INIT, device=dev)[None, None] - Xc)
    T = int(n.max())
    tgt = torch.arange(T, device=dev)[None] < n[:, None]                  # positions 0..n-1 predict t_1..t_n
    r_, t_ = tgt.nonzero(as_tuple=True)
    with torch.no_grad():
        al, lcs = LB.masks(jl[r_, t_], sl[r_, t_], Xc[r_, t_], Mc[r_, t_], W[r_], E[r_])
        allowed = torch.zeros(P, T, lb67.NTOK + 1, dtype=torch.bool, device=dev)
        allowed[r_, t_] = al
        lcs_f = torch.full((P, T), math.inf, dtype=torch.float64, device=dev)
        lcs_f[r_, t_] = lcs
        f0 = c.state_features(Xc[:, :T], sl[:, :T], Mc[:, :T], W[:, None], lcs_f, X0)
        feats = torch.zeros(P, T + 1, f0.shape[-1], device=dev)
        feats[:, :T] = torch.where(tgt[..., None], f0, torch.zeros_like(f0))
    x_tok = torch.where(tgt, lists[:, :T].clamp_min(0), torch.full((P, T), lb67.NTOK, device=dev))
    prefix, cf = c.embed_prefix(cls_i, s, m)
    h = c.forward(prefix, cf, x_tok, feats)
    al_eff = allowed | ~tgt[..., None]                                    # as nll: no all -inf row (NaN gradients)
    lg = c.head(h[:, 2:2 + T]).float().masked_fill(~al_eff, float('-inf'))
    y = lists[:, :T].clamp_min(0)
    lp = torch.log_softmax(lg, -1).gather(2, y[..., None])[..., 0]
    return torch.where(tgt, lp, torch.zeros_like(lp)).double().sum(1)


def pcc_backward(c, init, res, coef, chunk=4096):
    """Accumulate sum_i coef_i * grad log P_i(CC) into the parameters' .grad: grad log sum_k e^{l_k} = sum_k softmax(l)_k
    grad l_k over row i's terminal sequences, the weights from the enumeration, each l_k recomputed with its gradient by a
    teacher-forced pass (seq_logp), in chunks with an immediate backward. Returns max |l_teacher - l_enumeration|."""
    keep = coef[res['rid']] != 0
    rid, lists, n, l0 = res['rid'][keep], res['lists'][keep], res['n'][keep], res['l'][keep]
    wk = (l0 - res['logP'][rid]).exp() * coef[rid].double()
    dmax = 0.0
    for a in range(0, len(rid), chunk):
        sl_ = slice(a, a + chunk)
        ini = {k: v[rid[sl_]] for k, v in init.items()}
        lt = _zcall(c, ini, lambda: seq_logp(c, ini, lists[sl_], n[sl_]))
        (lt * wk[sl_]).sum().backward()
        dmax = max(dmax, float((lt.detach() - l0[sl_]).abs().max()))
    return dmax

# ============================================================================================== sampling
@torch.no_grad()
def sample_c(c, init, gen, mode_rule=None):
    """C.sample at fixed s. mode_rule None: C's own mode head ('model'); 'continuum': the mode is fixed to continuum where
    the end state allows it, else ground (the fallback count is returned). The default follows the C's mode switch."""
    mode_rule = mode_rule or ('continuum' if getattr(c, '_c_mode_drop', False) else 'model')
    out = c.sample(init, gen, free_s=False)
    nfb = 0
    if mode_rule == 'continuum':
        LB = c.tables()
        W = out['W'].double()
        mm = LB.mode_masks(out['X'], out['M'], W, LB.energy(W))
        mode = torch.where(mm[:, CONTINUUM], torch.full_like(out['mode'], CONTINUUM), torch.full_like(out['mode'], GROUND))
        fb = ~mm[:, CONTINUUM] & ~out['dead']
        nfb = int(fb.sum())
        out = dict(out, mode=mode, mode_fallback=fb)
    return out, nfb


# ============================================================================================== snapshots
def c_record(c, zc, opts, seed):
    return dict(version='conly-v1', opts=dict(opts), seed=int(seed), t76=dict(T76), support=SUPPORT,
                c_params=[n for n, _ in c.named_parameters()], zmap_params=[n for n, _ in zc.zmap.named_parameters()],
                worlds=zc.tags)


def load_snapshot(path, worlds_json, dev='cpu', which='ema', path_mode='train'):
    """A trainc.py snapshot -> (c, zc, ck) at its EMA ('ema') or raw ('raw') weights, eval mode."""
    ck = torch.load(path, map_location='cpu', weights_only=False)
    rec = ck['record']
    c, zc = build_c(dev, rec['seed'], worlds_json, rec['opts'], path=path_mode)
    assert [n for n, _ in c.named_parameters()] == rec['c_params']
    c.load_state_dict(ck['c'])
    zc.zmap.load_state_dict(ck['zmap'])
    if which == 'ema':
        with torch.no_grad():
            for p, t in zip(list(c.parameters()) + list(zc.zmap.parameters()), ck['ema_c'] + ck['ema_z']):
                p.copy_(t.to(p))
    c.eval()
    return c, zc, ck
