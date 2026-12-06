"""SPEED52 (4 Nov 2026): pret51.PRET (config M0fRgEWT) with a TR block that does not index by boolean masks.

pret51._tr_block selects the usable TR entries with a boolean mask v = r2pok & split_ok & act and then indexes ~16 geometry
arrays with it: every x[v] is a nonzero() (a host sync and, under torch.compile, a graph break). Here the entries are taken
by ONE integer index vi = nonzero(v), or by geo['r2vi'] when the batch builder already computed it (tr52.install_geometry
adds it: v depends on geometry entries only). x[vi] == x[v] element for element and in the same order, so the block's
values are bitwise those of pret51 (same kernels on the same operands otherwise).

Same parameters, buffers and state_dict as pret51.PRET (checkpoints interchange; the evaluator keeps using pret51).
install(cfg33) makes cfg33.model_class return this class for TR configs (process-local)."""
from __future__ import annotations

import math

import torch

import pret51


class PRET(pret51.PRET):
    def _tr_block(self, Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act):
        if 'r2b' not in geo:
            raise KeyError("Test 51: the geometry lacks the TR entries (tr51/tr52.install_geometry(GF) / tr51.ENABLED in cfg33)")
        B, M = act.shape
        Kt = int(geo['r2K'])
        if Kt == 0:
            return Lg, Gg, auxsum
        dd = torch.float64
        Lt = torch.full((B, M, Kt), -math.inf, dtype=dd, device=g.device); Gt = Lt.clone()
        tb, tj = geo['r2b'], geo['r2j']
        vi = geo.get('r2vi')
        if vi is None:
            vi = (geo['r2pok'] & ok[tb, tj] & act[tb, tj]).nonzero().flatten()
        if vi.shape[0] > 0:
            b_, j_, c_ = tb[vi], tj[vi], geo['r2c'][vi]
            h = self._tr_h(g[b_, j_], sig, b_, geo['r2a'][vi], geo['r2C'][vi], j_, geo['r2G'][vi])
            lg_ptr = self.ptr_tr(h)[:, 0].double()
            lt, _ = self._tr_logf(h, geo['r2E'][vi], geo['r2p'][vi], geo['r2Xi'][vi], geo['r2XiLo'][vi], geo['r2XiHi'][vi],
                                  geo['r2Xo'][vi], geo['r2XoLo'][vi], geo['r2XoHi'][vi], geo['r2bit'][vi])
            lM = torch.where(zpres[b_, j_], lxi[b_, j_], torch.zeros_like(lt))
            lgg = torch.where(geo['r2data_ok'][vi], lM + lt - geo['r2logrho'][vi], torch.full_like(lt, -math.inf))
            lgg = torch.where(torch.isnan(lgg), torch.full_like(lgg, -math.inf), lgg)
            Lt[b_, j_, c_] = lg_ptr
            Gt[b_, j_, c_] = lgg
            auxsum = auxsum.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            if self._x50_dbg is not None:
                self._x50_dbg['tr_tf'] = dict(b=b_, j=j_, a=geo['r2a'][vi], C=geo['r2C'][vi], logit=lg_ptr.detach(), G=geo['r2G'][vi])
        return torch.cat((Lg, Lt), -1), torch.cat((Gg, Gt), -1), auxsum


def install(C):
    """cfg33.model_class -> this PRET for TR configs (process-local; cfg33.py on disk untouched). Idempotent."""
    if getattr(C.model_class, '_pret52', False):
        return
    orig = C.model_class

    def model_class(config):
        if isinstance(config, str) and C.CONFIGS[config].get('tr'):
            return PRET
        return orig(config)
    model_class._pret52 = True
    C.model_class = model_class


# ================================================================================================ index-patched likelihood
# SPEED52 SC_IDX52: pret31.nll's channel masks taken as precomputed integer indices (geoidx52.index_geometry, builder side),
# with an in-model fallback to mask.nonzero() when a batch lacks them. x[idx] == x[mask] (same elements, same order), so the
# values are bitwise those of the masked code; only the host syncs and the torch.compile graph breaks of the nonzero() go.
import re  # noqa: E402

import pret31 as P31  # noqa: E402
import pret50 as P50  # noqa: E402

# the anchors of pret50 / pret51 (their exact replacements of pret31.PRET.nll, restated; check52 compares bitwise)
_P50 = [('g, _ = self.gru(x)', 'g, _ = self._rec_gru_seq(x, geo)'),
        ("x = self.gru_inputs(tokens, s, zs, cs, zpres, act, geo['frame'], refw, geo['ref_rho'], phirel)",
         "x = self.gru_inputs(tokens, s, zs, cs, zpres, act, self._frame_tf(geo), refw, geo['ref_rho'], phirel)")]
_P51 = _P50 + [('        lse_L = torch.logsumexp(Lg, -1)\n',
                '        Lg, Gg, auxsum = self._tr_block(Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act)\n'
                '        lse_L = torch.logsumexp(Lg, -1)\n')]


def _sub(src, old, new, count=None, regex=False):
    n = len(re.findall(old, src)) if regex else src.count(old)
    assert n >= 1 and (count is None or n == count), f'SPEED52 nll patch: {old!r} found {n} times (expected {count})'
    return (re.sub(old, new, src) if regex else src.replace(old, new)), n


def index_nll(repl_once):
    """pret31.PRET.nll with the anchored replacements repl_once (each exactly once, as patch33) and then the index patch."""
    import inspect
    import textwrap
    src = inspect.getsource(P31.PRET.nll)
    for old, new in repl_once:
        assert src.count(old) == 1, f'anchor found {src.count(old)} times: {old[:80]!r}'
        src = src.replace(old, new)
    counts = {}
    # uses first (the inserted lines below contain the fallback nonzero calls)
    for m in ('hp', 'mp'):
        src, counts[f'[{m}]'] = _sub(src, rf'\[{m}\]', f'[_i{m}]', regex=True)
        src, _ = _sub(src, f'{m}.nonzero(as_tuple=True)', f'_i{m}', 1)
        src, _ = _sub(src, f'if bool({m}.any()):', f'if _i{m}[0].shape[0] > 0:', 1)
    for m in ('wv', 'kv', 'sv'):
        src, counts[f'[{m}]'] = _sub(src, rf'\[{m}\]', f'[_i{m}]', regex=True)
        src, _ = _sub(src, f'if bool({m}.any()):', f'if _i{m}.shape[0] > 0:', 1)
    src, _ = _sub(src, '            if bool(cv.any()):\n                tc = cv.nonzero().flatten()\n',
                  "            _icv = geo['_i_cv'] if '_i_cv' in geo else cv.nonzero().flatten()\n"
                  '            if _icv.shape[0] > 0:\n                tc = _icv\n', 1)
    # definitions of the indices, right after each mask
    src, _ = _sub(src, '        mp = zp & ~hp\n',
                  '        mp = zp & ~hp\n'
                  "        if '_i_hp' in geo and self.z_mode != 'c2f_all':\n"
                  "            _ihp, _imp = geo['_i_hp'], geo['_i_mp']\n"
                  '        else:\n'
                  '            _ihp, _imp = hp.nonzero(as_tuple=True), mp.nonzero(as_tuple=True)\n', 1)
    for m, line in (('wv', "        wv = geo['pwin_ok'] & ok[pb, pj]\n"),
                    ('kv', "            kv = geo['kwin_ok'] & ok[geo['kb'], geo['kj']]\n"),
                    ('sv', "            sv = geo['swin_ok'] & ok[tr[geo['st']], ta[geo['st']]]\n")):
        ind = line[:len(line) - len(line.lstrip())]
        src, _ = _sub(src, line, line + f"{ind}_i{m} = geo['_i_{m}'] if '_i_{m}' in geo else {m}.nonzero().flatten()\n", 1)
    src = textwrap.dedent(src)
    ns = dict(vars(P31))
    exec(compile(src, '<SPEED52 index-patched pret31.PRET.nll>', 'exec'), ns)
    fn = ns['nll']
    fn._speed52_counts = counts
    fn._speed52_src = src
    return fn


class PRET51I(PRET):
    """pret52.PRET (TR block by index) + the index-patched likelihood (config M0fRgEWT)."""


PRET51I.nll = index_nll(_P51)


class PRET50I(P50.PRET):
    """pret50.PRET + the index-patched likelihood (configs M0fRgE / M0fRgW / M0fRgEW)."""


PRET50I.nll = index_nll(_P50)


def install_idx(C):
    """cfg33.model_class -> PRET51I for TR configs, PRET50I for the other pret50 configs (process-local). Idempotent."""
    if getattr(C.model_class, '_idx52', False):
        return
    orig = C.model_class

    def model_class(config):
        k = orig(config)
        if k is pret51.PRET or k is PRET:
            return PRET51I
        if k is P50.PRET:
            return PRET50I
        return k
    model_class._idx52 = True
    model_class._pret52 = True
    C.model_class = model_class
