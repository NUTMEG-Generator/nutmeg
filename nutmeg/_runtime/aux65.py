"""Test 65 Change 1 (DESIGN65): the complete-component aux term trains only the channel heads (SC_AUX_HEADS=1).

Today (trainsc64): total = NLL + lambda * auxsum, where auxsum = sum of -log of every complete channel component density at the
truth (plain, partners, nn2X clusters, tail swaps, tail composite, TR; pret31.nll + pret51/52 _tr_block) is computed from the
SAME head evaluations as the NLL, so its gradient reaches the heads and the shared trunk (count encoder, GRU).

Heads-only (exact): auxsum is evaluated by a SECOND pass of the same T51 likelihood (`_nll51`, compiled or eager as the first)
in which the trunk outputs are replaced by detached copies of the first pass's own values:
    tokens, s  (count encoder: `self._c63_encode(enc, geo)`)  ->  geo['_a65'][0], geo['_a65'][1]
    g          (GRU states:   `self._rec_gru_seq(x, geo)`)   ->  geo['_a65'][2]
Everything downstream of them (the GRU-input features, pool, pair bodies, every channel head) is re-evaluated, so the aux
gradient reaches exactly the parameters downstream of the trunk outputs: every channel head (sig, plain heads, pool, pair
body, q / y / psi / dir heads, cluster and TR heads) and nothing upstream (encoder, step / role embeddings, GRU). The router
logits (ptr, ptr0, ptr_tr) are not in auxsum, so they get no aux gradient in either version. Values are those of the first
pass (detach changes no value), so the loss VALUE equals trainsc64's (to recomputation rounding).
The first pass runs with aux = 0 (the NLL only; the trunk gets the NLL gradient only). The second pass returns
total2 = -sum(lp2) + 1.0 * auxsum; auxsum = total2 + lp2.sum(1) (the lp cotangents cancel exactly: -lambda + lambda = 0).
Cost: one more forward + backward of the heads (measured in the smoke). The composite modules' own complete term (SC_AUXC0)
stays 0 as in the recipe, so the aux covers the T51 components only, as trainsc64.
With aux_heads False (or aux == 0) nll() is the base class's, unchanged."""
from __future__ import annotations

import torch

EAGER_ONLY = ('c62', 'c63o', 'c61')          # pret63.nll keeps these out of the compiled T51 call


class AuxHeads:
    """Mixin (first in the MRO, before the O1 / free model class)."""
    aux_heads = False

    def _c63_encode(self, enc, geo):
        a = geo.get('_a65')
        if a is not None:
            return a[0], a[1]
        return super()._c63_encode(enc, geo)

    def _rec_gru_seq(self, x, geo):
        a = geo.get('_a65')
        if a is not None:
            return a[2], None
        return super()._rec_gru_seq(x, geo)

    def aux65_sum(self, enc, geo, out):
        """auxsum [B] float64 of the T51 complete components on detached trunk outputs (second head pass)."""
        c = out['c63']
        ga = {k: v for k, v in geo.items() if k not in EAGER_ONLY}
        ga['_a65'] = (c['tokens'].detach(), c['s'].detach(), c['g'].detach())
        f = self.__dict__.get('_nll51c')
        if f is not None and not self.__dict__.get('_val59', False):
            ret, o2 = f(enc, ga, aux=1.0)
        else:
            ret, o2 = type(self)._nll51(self, enc, ga, aux=1.0)
        return ret + o2['lp_split'].sum(1)

    def nll(self, enc, geo, aux=0.0, diag=False):
        if not self.aux_heads or (isinstance(aux, (int, float)) and aux == 0):
            return super().nll(enc, geo, aux=aux, diag=diag)
        if getattr(self, 'aux_mode', 'pass2') == 'gate' and not self.__dict__.get('_val59', False):
            return self._nll_gate(enc, geo, aux, diag)
        total, out = super().nll(enc, geo, aux=0.0, diag=diag)
        S = self.aux65_sum(enc, geo, out)
        out['aux65'] = S.detach()
        return total + aux * S, out


# ================================================================================================ the cotangent gate (SC_AUX_HEADS=gate)
# Same gradients as the second pass (to float rounding), ONE head pass. Every head evaluation that feeds an aux component
# produces a scalar per entry e (a density term y_e), and the loss cotangent at y_e is c_tot = c_m + c_a, with
# c_a = -lambda * (number of finite aux components that contain y_e) / B known in the forward pass. The trunk input x_e of that
# evaluation must receive c_m * dy_e/dx_e = (1 - c_a / c_tot) * (c_tot * dy_e/dx_e): a per-entry factor on the gradient that
# backward already delivers, while the head parameters keep c_tot (NLL + aux). Mechanism:
#   _Gate(x) -> (x', z [entries, 2] zeros): the heads read x'; backward scales grad x' by r = 1 - z.grad[:, 0] / z.grad[:, 1]
#   _Probe(y, z[:, 1]) on the head output: z[:, 1] receives c_tot (the output's own cotangent)
#   ledger: total += sum_e z[e, 0] * sg(-lambda * count_e) (value exactly 0): z[:, 0] receives c_a
# A router logit shares the pair body with the density (ptr(h), ptr_tr(h)); it gets its own evaluation of the pair body on the
# ungated input, so the gate scales only density paths. Gates are per head group with one aux multiplicity per entry:
# xi / z heads (lxi: plain + TR), c / phi heads at (b, j), pool tokens per (b, j, i), and one per pair, cluster, swap,
# composite and TR entry. Cost: one extra pair-body evaluation per pair-type entry and the clones of the gated inputs.
class _Gate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, nlead):
        return x.clone(), torch.zeros(x.shape[:nlead] + (2,), dtype=torch.float64, device=x.device)

    @staticmethod
    def backward(ctx, gx, gz):
        num, den = gz[..., 0], gz[..., 1]
        r = torch.where(den != 0, 1.0 - num / torch.where(den != 0, den, torch.ones_like(den)), torch.zeros_like(den))
        r = r.to(gx.dtype).reshape(r.shape + (1,) * (gx.dim() - r.dim()))
        return gx * r, None


class _Probe(torch.autograd.Function):
    @staticmethod
    def forward(ctx, y, z):
        return y.clone()

    @staticmethod
    def backward(ctx, gy):
        return gy, gy.to(torch.float64)


GATE_PATCHES = [
    ('    g, _ = self._rec_gru_seq(x, geo)\n',
     '    g, _ = self._rec_gru_seq(x, geo)\n'
     '    assert self.partners and not self.force_plain, "aux65 gate: partners model only"\n'
     '    _gx, _zx = _Gate.apply(g, 2)\n'
     '    _gc, _zc = _Gate.apply(g, 2)\n'
     '    _gp, _zp = _Gate.apply(g, 2)\n'
     '    _ca, _ztk = [], None\n'),
    ("        v, valid = self.xi_head.log_prob_xi(g[_ihp], ", "        v, valid = self.xi_head.log_prob_xi(_gx[_ihp], "),
    ("*mol_split(self.head_z(g[_imp]), self.components)", "*mol_split(self.head_z(_gx[_imp]), self.components)"),
    ("    logY = geo['logY']\n", "    lxi = _Probe.apply(lxi, _zx[..., 1])\n    logY = geo['logY']\n"),
    ("*mol_split(self.head_c(self.c_input(g, zs, logY)), self.components)", "*mol_split(self.head_c(self.c_input(_gc, zs, logY)), self.components)"),
    ("    # pool over earlier particles (all i < j) for the plain azimuth\n",
     "    lc = _Probe.apply(lc, _zc[..., 1])\n    # pool over earlier particles (all i < j) for the plain azimuth\n"),
    ("        tok_d[pb, pj, pi_] = tokens[pb, pi_]\n",
     "        _tk, _ztk = _Gate.apply(tokens[pb, pi_], 1)\n        tok_d[pb, pj, pi_] = _tk\n"),
    ("    pool = self.pool(g.reshape(B * M, -1), ", "    pool = self.pool(_gp.reshape(B * M, -1), "),
    ("        lphi = self.flow_logp(g, zs, cs, ref, refw, pool, geo['phi'])\n",
     "        lphi = self.flow_logp(_gp, zs, cs, ref, refw, pool, geo['phi'])\n"),
    ("        lv, mu, kap = self.phi_params(g, zs, cs, ref, refw, pool)\n", "        lv, mu, kap = self.phi_params(_gp, zs, cs, ref, refw, pool)\n"),
    ("    logf_plain = torch.where(zpres, lxi, torch.zeros_like(lxi)) + lc + lphi\n",
     "    _zq = _zp[..., 1] if _ztk is None else \\\n"
     "        _zp[..., 1] + torch.zeros(B, M, dtype=dd, device=g.device).index_put((pb, pj), _ztk[:, 1], accumulate=True)\n"
     "    lphi = _Probe.apply(lphi, _zq)\n"
     "    logf_plain = torch.where(zpres, lxi, torch.zeros_like(lxi)) + lc + lphi\n"),
    ("    auxsum = torch.where(act & ok & torch.isfinite(logg_plain), -logg_plain, torch.zeros_like(lxi)).sum(1)\n",
     "    auxsum = torch.where(act & ok & torch.isfinite(logg_plain), -logg_plain, torch.zeros_like(lxi)).sum(1)\n"
     "    _cp = (act & ok & torch.isfinite(logg_plain)).to(dd)\n"
     "    _cx = _cp * zpres.to(dd)\n"
     "    _ca.append((None, _zc[..., 0], _cp))\n"
     "    _ca.append((None, _zp[..., 0], _cp))\n"
     "    if _ztk is not None:\n"
     "        _ca.append((pb, _ztk[:, 0], _cp[pb, pj]))\n"),
    # partners
    ("        h = self.pair_h(g[b_, j_], sig[b_, i_], sig[b_, j_], geo['pG'][_iwv])\n        lg_ptr = self.ptr(h)[:, 0].double()\n",
     "        h = self.pair_h(g[b_, j_], sig[b_, i_], sig[b_, j_], geo['pG'][_iwv])\n        lg_ptr = self.ptr(h)[:, 0].double()\n"
     "        _ge, _ze = _Gate.apply(g[b_, j_], 1)\n"
     "        h = self.pair_h(_ge, sig[b_, i_], sig[b_, j_], geo['pG'][_iwv])\n"),
    ("        lgg = torch.where(geo['pdata_ok'][_iwv], lgf - geo['plogrho'][_iwv], torch.full_like(lgf, -math.inf))\n",
     "        lgf = _Probe.apply(lgf, _ze[:, 1])\n"
     "        lgg = torch.where(geo['pdata_ok'][_iwv], lgf - geo['plogrho'][_iwv], torch.full_like(lgf, -math.inf))\n"
     "        _ca.append((b_, _ze[:, 0], torch.isfinite(lgg).to(dd)))\n"),
    # clusters
    ("            h = self.pair_h_cl(g[b_, j_], self.sig_cluster(sig[b_], geo['kbits'][_ikv]), sig[b_, j_], geo['kG'][_ikv])\n"
     "            lg_ptr = self.ptr(h)[:, 0].double()\n",
     "            h = self.pair_h_cl(g[b_, j_], self.sig_cluster(sig[b_], geo['kbits'][_ikv]), sig[b_, j_], geo['kG'][_ikv])\n"
     "            lg_ptr = self.ptr(h)[:, 0].double()\n"
     "            _ge, _ze = _Gate.apply(g[b_, j_], 1)\n"
     "            h = self.pair_h_cl(_ge, self.sig_cluster(sig[b_], geo['kbits'][_ikv]), sig[b_, j_], geo['kG'][_ikv])\n"),
    ("            lgg = torch.where(geo['kdata_ok'][_ikv], lgf - geo['klogrho'][_ikv], torch.full_like(lgf, -math.inf))\n",
     "            lgf = _Probe.apply(lgf, _ze[:, 1])\n"
     "            lgg = torch.where(geo['kdata_ok'][_ikv], lgf - geo['klogrho'][_ikv], torch.full_like(lgf, -math.inf))\n"
     "            _ca.append((b_, _ze[:, 0], torch.isfinite(lgg).to(dd)))\n"),
    # TR (block with gated density pair body; returns its ledger entry and the xi multiplicity)
    ("    Lg, Gg, auxsum = self._tr_block(Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act)\n",
     "    Lg, Gg, auxsum, _trx = self._tr_block65(Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act)\n"
     "    if _trx is not None:\n"
     "        _ca.append((_trx[0], _trx[1], _trx[2]))\n"
     "        _cx = _cx + _trx[3]\n"),
    # tail swaps
    ("            h = self.pair_h(g[bb, aa], sig[bb, si], sig[bb, aa + 1], geo['sG'][_isv])\n            lg_ptr = self.ptr(h)[:, 0].double()\n",
     "            h = self.pair_h(g[bb, aa], sig[bb, si], sig[bb, aa + 1], geo['sG'][_isv])\n            lg_ptr = self.ptr(h)[:, 0].double()\n"
     "            _ge, _ze = _Gate.apply(g[bb, aa], 1)\n"
     "            h = self.pair_h(_ge, sig[bb, si], sig[bb, aa + 1], geo['sG'][_isv])\n"),
    ("            lgg = torch.where(geo['sdata_ok'][_isv], lgf - geo['slogrho'][_isv], torch.full_like(lgf, -math.inf))\n",
     "            lgf = _Probe.apply(lgf, _ze[:, 1])\n"
     "            lgg = torch.where(geo['sdata_ok'][_isv], lgf - geo['slogrho'][_isv], torch.full_like(lgf, -math.inf))\n"
     "            _ca.append((bb, _ze[:, 0], torch.isfinite(lgg).to(dd)))\n"),
    # tail composite
    ("            h = self.pair_h(g[bb, aa], sig[bb, aa], sig[bb, aa + 1], geo['cG'][tc])\n            lg_ptr = self.ptr(h)[:, 0].double()\n",
     "            h = self.pair_h(g[bb, aa], sig[bb, aa], sig[bb, aa + 1], geo['cG'][tc])\n            lg_ptr = self.ptr(h)[:, 0].double()\n"
     "            _ge, _ze = _Gate.apply(g[bb, aa], 1)\n"
     "            h = self.pair_h(_ge, sig[bb, aa], sig[bb, aa + 1], geo['cG'][tc])\n"),
    ("            lgg = torch.where(geo['cok'][tc], lq + lC + lD - geo['clogrho'][tc], torch.full_like(lq, -math.inf))\n",
     "            _lsum = _Probe.apply(lq + lC + lD, _ze[:, 1])\n"
     "            lgg = torch.where(geo['cok'][tc], _lsum - geo['clogrho'][tc], torch.full_like(lq, -math.inf))\n"
     "            _ca.append((bb, _ze[:, 0], torch.isfinite(lgg).to(dd)))\n"),
    # the ledger (value exactly 0) into the per-row total, then the usual return
    ("    return (total + aux * auxsum if aux else total), out\n",
     "    _ca.append((None, _zx[..., 0], _cx))\n"
     "    _ex = torch.zeros(B, dtype=dd, device=g.device)\n"
     "    for _r, _z0, _cnt in _ca:\n"
     "        _t = _z0 * (-(aux * _cnt)).detach()\n"
     "        _ex = _ex + (_t.sum(1) if _r is None else torch.zeros_like(_ex).index_add(0, _r, _t))\n"
     "    return total + aux * auxsum + _ex, out\n"),
]


def gate_nll(fn):
    """The gate variant of a T51 likelihood built by pret52.index_nll (its final source fn._speed52_src) -> function."""
    import textwrap
    import pret31 as P31
    src = fn._speed52_src
    for old, new in GATE_PATCHES:
        n = src.count(old)
        if old.startswith('    return (total + aux * auxsum if aux else total), out\n'):
            assert n >= 1, 'aux65 gate: return line missing'
            i = src.rindex(old)                     # the partners path's return (the last one)
            src = src[:i] + new + src[i + len(old):]
            continue
        assert n == 1, f'aux65 gate anchor found {n} times: {old[:90]!r}'
        src = src.replace(old, new)
    ns = dict(vars(P31))
    ns.update(_Gate=_Gate, _Probe=_Probe)
    exec(compile(textwrap.dedent(src), '<aux65 gate nll>', 'exec'), ns)
    f = ns['nll']
    f._aux65_src = src
    return f


class AuxGate:
    """Methods for the gate variant (mixed in with AuxHeads). _tr_block65 = pret52.PRET._tr_block with the TR density read from
    a gated copy of the split's GRU state and its own pair body (the router ptr_tr keeps the ungated one); returns the ledger
    entry and the TR multiplicity of lxi."""
    aux_mode = 'pass2'

    def _tr_block65(self, Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act):
        import math
        if getattr(self, 'no_tr', False):
            return Lg, Gg, auxsum, None
        if 'r2b' not in geo:
            raise KeyError("Test 51: the geometry lacks the TR entries")
        B, M = act.shape
        Kt = int(geo['r2K'])
        if Kt == 0:
            return Lg, Gg, auxsum, None
        dd = torch.float64
        Lt = torch.full((B, M, Kt), -math.inf, dtype=dd, device=g.device); Gt = Lt.clone()
        tb, tj = geo['r2b'], geo['r2j']
        vi = geo.get('r2vi')
        if vi is None:
            vi = (geo['r2pok'] & ok[tb, tj] & act[tb, tj]).nonzero().flatten()
        extra = None
        if vi.shape[0] > 0:
            b_, j_, c_ = tb[vi], tj[vi], geo['r2c'][vi]
            h = self._tr_h(g[b_, j_], sig, b_, geo['r2a'][vi], geo['r2C'][vi], j_, geo['r2G'][vi])
            lg_ptr = self.ptr_tr(h)[:, 0].double()
            ge, ze = _Gate.apply(g[b_, j_], 1)
            h = self._tr_h(ge, sig, b_, geo['r2a'][vi], geo['r2C'][vi], j_, geo['r2G'][vi])
            lt, _ = self._tr_logf(h, geo['r2E'][vi], geo['r2p'][vi], geo['r2Xi'][vi], geo['r2XiLo'][vi], geo['r2XiHi'][vi],
                                  geo['r2Xo'][vi], geo['r2XoLo'][vi], geo['r2XoHi'][vi], geo['r2bit'][vi])
            lt = _Probe.apply(lt, ze[:, 1])
            lM = torch.where(zpres[b_, j_], lxi[b_, j_], torch.zeros_like(lt))
            lgg = torch.where(geo['r2data_ok'][vi], lM + lt - geo['r2logrho'][vi], torch.full_like(lt, -math.inf))
            lgg = torch.where(torch.isnan(lgg), torch.full_like(lgg, -math.inf), lgg)
            Lt[b_, j_, c_] = lg_ptr
            Gt[b_, j_, c_] = lgg
            auxsum = auxsum.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            fin = torch.isfinite(lgg).to(dd)
            xadd = torch.zeros(B, M, dtype=dd, device=g.device).index_put((b_, j_), fin * zpres[b_, j_].to(dd), accumulate=True)
            extra = (b_, ze[:, 0], fin, xadd)
        return torch.cat((Lg, Lt), -1), torch.cat((Gg, Gt), -1), auxsum, extra

    def _nll_gate(self, enc, geo, aux, diag):
        """The base nll (O1 / F wrapper: composites, chooser) with its T51 call routed to the gate likelihood."""
        d = self.__dict__
        saved = d.get('_nll51c', None)
        fg = d.get('_nll65gc')
        ensure_gate(type(self))
        if fg is None:
            fg = lambda enc_, geo_, aux=0.0, diag=False, _s=self: type(_s)._nll65g(_s, enc_, geo_, aux=aux, diag=diag)  # noqa: E731
        d['_nll51c'] = fg
        try:
            return super().nll(enc, geo, aux=aux, diag=diag)
        finally:
            if saved is None:
                d.pop('_nll51c', None)
            else:
                d['_nll51c'] = saved


def ensure_gate(cls):
    """cls._nll65g (the gate likelihood of cls's own T51 function), built once per class."""
    if '_nll65g' not in cls.__dict__:
        cls._nll65g = gate_nll(cls._nll51)
    return cls._nll65g
