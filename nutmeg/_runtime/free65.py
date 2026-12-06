"""Test 65 free chooser (arms C, D): builder-side teacher-forcing geometry (FREE65_AUDIT.md, PREREG65 amendment 1).

install_geometry(GF)   BEFORE bld62 / bld63 (cfg65.install_geometry_pre). Three exact patches:
  1. a GF.geometry wrapper that sets the per-call context (slot ledgers, object ends from bt['g61_top'], E) for this bt;
  2. geofast33.tf_geometry (re-derived from geom29 with geofast33's own constant patch): right after the suffix sums, every
     split q of an object with k >= 2 non-remnant slots after it (object end e) gets
        lo_q = sum_{q < l <= e} m_min_l + LC2(X_e, 31 - e, E)        (exact lower bound: lb65.Bounds.LC2)
        an_q = sum_{q < l <= e} m_anchor_l + AC2(X_e, 31 - e)        (anchor completion, U3)
     X_e = ledger of everything after slot e (remnant included). Splits of objects with k <= 1 keep T51's suffix sums (the
     look-ahead pick and the remnant mode make that suffix known), so their values are bitwise O1's. Everything the
     geometry derives from lo / an (kappa, windows, xi, z, Jacobians, partner / tail / cluster tables, frame col 0, the Test 50
     budget read from geo) is then the free-mode value;
  3. bld59.term_fields (and every module that imported it): a group TOP opening whose rest (the slots after the group, plus
     the remnant) holds >= 2 non-remnant slots gets lo / A = LC2 / AC2 after the group and the nrest feature 2 (U5).
  geo['f65_k'] [B, Mb] = k class of the object holding each split (0, 1, 2 = '>= 2'; -1 inactive); geo['f65_inf'] = number of
  splits whose free bound was not finite (must be 0: S0-3).
install_objects(GF)    AFTER bld63.install (cfg65.install_geometry): geo['c63o']['f65'] = per object step targets and
  features of the free chooser (kept inside c63o so every 'eager-only' rule for c63o covers it).
"""
from __future__ import annotations

import math
import sys
import threading

import torch

import lb65

S_LAST = lb65.S_MAX - 1          # 31: slots left after slot e = 31 - e
_TLS = threading.local()
_installed = {}


def ctx():
    return getattr(_TLS, 'c', None)


def obj_end(bt, Mb, n):
    """[B, Mb] long: the last slot of the object each slot belongs to (a group of bt['g61_top'] is contiguous in bld63's
    object order; any other slot is its own object)."""
    dev = n.device
    B = n.shape[0]
    ar = torch.arange(Mb, device=dev)
    e = ar[None].expand(B, Mb).clone()
    if 'g61_top' in bt:
        T = bt['g61_top'].to(dev).long()
        bits = ((T[..., None] >> ar) & 1).bool() & (T != 0)[..., None]            # [B, NT, Mb]
        last = torch.where(bits, ar, torch.full_like(ar, -1)).amax(-1)             # [B, NT]
        for k in range(T.shape[1]):
            e = torch.where(bits[:, k], last[:, k:k + 1].expand(B, Mb), e)
    return e


def setup(bt, Mb):
    dev = bt['p'].device
    BD = lb65.bounds(dev)
    sm = bt['slot_mask'][:, :Mb].bool()
    n = sm.sum(1)
    ar = torch.arange(Mb, device=dev)[None]
    free = sm & (ar < (n - 1)[:, None])
    cls = bt['classes'][:, :Mb].long().clamp_min(0)
    q = BD.q[cls] * free[..., None]
    Xa = BD.init - q.cumsum(1)                                                    # ledger after slot l
    e = obj_end(bt, Mb, n)
    kobj = n[:, None] - 2 - e
    c = dict(BD=BD, n=n, free=free, cls=cls, q=q, Xa=Xa, e=e, kobj=kobj, E=BD.energy(bt['W']), Mb=Mb,
             inf=torch.zeros((), dtype=torch.int64, device=dev), bad_kind=torch.zeros((), dtype=torch.int64, device=dev))
    _TLS.c = c
    return c


def _f65_bounds(lo, an, st, mask):
    c = ctx()
    if c is None:
        return lo, an
    B, M = mask.shape
    assert c['Mb'] == M and c['n'].shape[0] == B, 'free65: geometry context does not match this batch'
    sel = c['free'] & (c['kobj'] >= 2)
    bi, qi = sel.nonzero(as_tuple=True)
    if len(bi) == 0:
        return lo, an
    e = c['e'][bi, qi]
    Xe = c['Xa'][bi, e]
    s = S_LAST - e
    LC = c['BD'].LC2(Xe, s, c['E'][bi])
    AC = c['BD'].AC2(Xe, s)
    ar = torch.arange(M, device=mask.device)
    win = ((ar[None] > qi[:, None]) & (ar[None] <= e[:, None])).to(lo.dtype)
    lo = lo.clone()
    an = an.clone()
    lo[bi, qi] = (st['m_min'][bi] * win).sum(1) + LC
    an[bi, qi] = (st['m_anchor'][bi] * win).sum(1) + AC
    st['lo'], st['an'] = lo, an
    c['inf'] = c['inf'] + (~torch.isfinite(LC)).sum() + (~torch.isfinite(AC)).sum()
    return lo, an


def _f65_rest(tb, kind, objb, restb, restdep, nrest, lo, A, Mb):
    c = ctx()
    if c is None or len(tb) == 0:
        return lo, A, nrest
    import cmp62 as CM
    sel = restdep & (nrest >= 2)
    c['bad_kind'] = c['bad_kind'] + (sel & (kind != CM.K_OT)).sum()
    sel = sel & (kind == CM.K_OT)
    i = sel.nonzero().flatten()
    if len(i) == 0:
        return lo, A, nrest
    ar = torch.arange(Mb, device=objb.device)
    ob = ((objb[i, None] >> ar) & 1).bool()
    e = torch.where(ob, ar, torch.full_like(ar, -1)).amax(1)
    b = tb[i]
    Xe = c['Xa'][b, e]
    s = S_LAST - e
    lo, A, nrest = lo.clone(), A.clone(), nrest.clone()
    lo[i] = c['BD'].LC2(Xe, s, c['E'][b])
    A[i] = c['BD'].AC2(Xe, s)
    nrest[i] = 2
    c['inf'] = c['inf'] + (~torch.isfinite(lo[i])).sum()
    return lo, A, nrest


def install_geometry(GF):
    """Before bld62 / bld63. Idempotent per GF module."""
    if _installed.get(('geo', id(GF))):
        return
    import geom29 as G
    import geofast33 as GF33
    import bld59
    # (2) tf_geometry with geofast33's constant patch and the free-mode bounds line
    GF.tf_geometry = GF33.patched_fn(G, 'tf_geometry', [
        ('torch.tensor([0.0, 0, 1], dtype=p.dtype, device=dev)', '_const_ez(dev, p.dtype)'),
        ("    m, lo, an, m_anchor = st['m'], st['lo'], st['an'], st['m_anchor']\n",
         "    m, lo, an, m_anchor = st['m'], st['lo'], st['an'], st['m_anchor']\n"
         "    lo, an = _f65_bounds(lo, an, st, mask)\n")],
        extra=dict(_const_ez=lambda dev, dt: GF33.const('ez', [0.0, 0, 1], dev, dt), _f65_bounds=_f65_bounds))
    # (3) the composite term geometry
    if not _installed.get('b59'):
        old = bld59.term_fields
        new = GF33.patched_fn(bld59, 'term_fields', [
            ("    A = srest + restdep.to(p.dtype) * rc['adep'][tb]\n",
             "    A = srest + restdep.to(p.dtype) * rc['adep'][tb]\n"
             "    lo, A, nrest = _f65_rest(tb, kind, objb, restb, restdep, nrest, lo, A, Mb)\n")],
            extra=dict(_f65_rest=_f65_rest))
        for mod in list(sys.modules.values()):
            if getattr(mod, 'term_fields', None) is old:
                mod.term_fields = new
        _installed['b59'] = True
    # (1) the context wrapper
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        c = setup(bt, Mb)
        geo = base(bt, Mb, rule, switch)
        geo['f65_k'] = torch.where(c['free'], c['kobj'].clamp(0, 2), torch.full_like(c['kobj'], -1))
        geo['f65_inf'] = c['inf']
        return geo
    GF.geometry = geometry
    _installed[('geo', id(GF))] = True


# ================================================================================================ object steps (TF)
def objects(bt, Mb, geo, o):
    """Per object step t of geo['c63o'] (row-major, ascending slot): the free chooser's targets and inputs.
      kopt   joint k-option target: 0 STOP-ground, 1 STOP-continuum, 2 k = 1, 3 k >= 2
      look   the step is the look-ahead pick (the previous object of the row had k = 1): scored with that step's features
      kprev  previous step's kopt in the row (-1 for the first)
      Xb, Xo ledger before / after the object; e last slot; mobj its rest mass; Mj invariant mass left before it; E
      cnt    log1p-ready emitted counts per catalog class before the object [NO, NT] (float32)"""
    c = ctx()
    assert c is not None and c['Mb'] == Mb
    BD = c['BD']
    dev = bt['p'].device
    b, j, L = o['o_b'], o['o_j'], o['o_len']
    NO = int(o['o_n'])
    n = c['n']
    e = j + L - 1
    kobj = n[b] - 2 - e
    r = torch.arange(len(n), device=dev)
    cont = bt['variable'][:, :Mb].bool()[r, (n - 1).clamp_min(0)]
    kopt = torch.where(kobj == 0, torch.where(cont[b], 1, 0), torch.where(kobj == 1, 2, 3))
    same = torch.zeros(NO, dtype=torch.bool, device=dev)
    if NO > 1:
        same[1:] = b[1:] == b[:-1]
    kprev = torch.full_like(kopt, -1)
    if NO > 1:
        kprev[1:] = torch.where(same[1:], kopt[:-1], torch.full_like(kopt[1:], -1))
    look = kprev == 2
    Xb = torch.where((j > 0)[:, None], c['Xa'][b, (j - 1).clamp_min(0)], BD.init[None].expand(NO, 4))
    Xo = c['Xa'][b, e]
    NT = BD.q.shape[0]
    oh = torch.zeros(len(n), Mb, NT, dtype=torch.float32, device=dev)
    oh.scatter_(-1, c['cls'][..., None], c['free'][..., None].float())
    cum = oh.cumsum(1) - oh                                                        # counts at positions < l
    cnt = cum[b, j]
    mmin = geo['cst']['m_min'][:, :Mb].double()
    ar = torch.arange(Mb, device=dev)
    inobj = ((ar[None] >= j[:, None]) & (ar[None] <= e[:, None])).double()
    mobj = (mmin[b] * inobj).sum(1)
    Mj = geo['Mj'][b, j].double()
    return dict(kopt=kopt, look=look, kprev=kprev, Xb=Xb, Xo=Xo, e=e, mobj=mobj, Mj=Mj, E=c['E'][b], cnt=cnt, n=NO)


def install_objects(GF):
    """After bld63.install. Idempotent per GF module."""
    if _installed.get(('obj', id(GF))):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        o = geo.get('c63o')
        if o is not None:
            o['f65'] = objects(bt, Mb, geo, o)
        return geo
    GF.geometry = geometry
    _installed[('obj', id(GF))] = True


def fingerprint():
    return lb65.fingerprint()
