"""SPEED52 (4 Nov 2026): tr51.tf_tr (Test 51 two-reference teacher forcing) without the Python loop over splits.

Same chart, same candidates, same order, same values: every r2* entry equals tr51.tf_tr's BITWISE on the same batch (eq52.py
checks it key by key). Everything except the candidate enumeration is tr51's own code, called unchanged (frame, encode,
features), so the sampler (tr51.candidates_at / frame / features / decode, untouched) keeps its consistency with teacher
forcing.

tr51.tf_tr runs, for every split j (~31 per batch), tr51.ranked on ALL rows: ~60 small kernels and 2 host syncs per split
(~2 000 launches, ~60 syncs per batch; 77 ms of the ~130 ms builder on one A100-PCIe). Here:
  1. one flat list of the (row b, split j, cluster C) entries that tr51 would rank: C a nonzero nn3X node of split j, j >= 2,
     act[b, j] (tr51 zeroes the other rows' clusters, which then yield no candidate);
  2. per entry, the excess d(C, a) = m(P_C + p_a) - S_C - m_a for every slot a (masked to a < j, valid, a not in C), with the
     SAME floating-point operations as tr51._nearest_a (P_C = p_u + p_v, exact as in cluster_p4's 0/1 einsum, plus the row's
     0 * p sum, which is exactly zero unless the row holds a non-finite momentum, as there; S_C likewise; mass_of on a
     [..., 4] tensor; (m - S_C) - m_a). The 3 nearest a per entry: stable sort over a, first 3 finite (tr51: stable sort over
     a < j, first min(3, j) finite);
  3. the canonical order: the (a, C) pairs of one (row, split) are unique, so tr51's three stable sorts (by C, a, then d)
     followed by the cap are the 16 smallest keys (d, a, C) of the group. Here: the same three stable sorts on the flat list
     of finite candidates, then a stable sort by the group key b * M + j, then the cap by the position within the group.
     (+0.0 / -0.0 excess ties order by (a, C) in both, as torch's sort treats them as equal.)
  4. the encoding part of tr51.tf_tr, verbatim except P_C, S_B (from the pair members, the same single rounding as the 0/1
     einsums, as in 2) and the highest member of C (an integer). eq52.py checks every output key bitwise.
Host syncs per batch: 3 (tr51: ~2 per active split). Memory: [entries, M, 4] float64 (~150 k entries x 33 slots at 1 024 rows,
~160 MB transient)."""
from __future__ import annotations

import math

import torch

import tr51
from tr51 import G31, mass_of, frame, encode, features, prefix_ok, TR_RULE, TR_KA, TR_KMAX  # noqa: F401


def _rowpad(x):
    """sum over slots of 0 * x[b, m] (float64): exactly 0 unless the row holds a non-finite value (then NaN), i.e. the
    contribution of the non-member slots to cluster_p4's / the S_C einsum's 0/1-weighted sums."""
    return (x * 0).sum(1)


@torch.no_grad()
def ranked_all(p, mslot, mask, nodes, act):
    """All TR candidates of all active splits, in tr51.tf_tr's order: (tb, tj, ta, tC, tc, tu, tv) flat [N] (sorted by row,
    split, then the canonical (d, a, C) rank tc < TR_KMAX; tu < tv the members of the pair C). p [B, M, 4] float64, mslot [B, M] float64, mask [B, M] bool,
    nodes [B, M, K] int64, act [B, M] bool."""
    B, M, _ = p.shape
    dev = p.device
    jj = torch.arange(M, device=dev)
    sel = (nodes != 0) & act[..., None] & (jj >= 2)[None, :, None]
    eb, ej, ek = sel.nonzero(as_tuple=True)                                     # host sync 1
    z = torch.zeros(0, dtype=torch.long, device=dev)
    if len(eb) == 0:
        return z, z, z, z, z, z, z
    C = nodes[eb, ej, ek]                                                        # [E] pair bitmasks
    inC = G31.bits_to_mask(C, M)                                                 # [E, M]
    # P_C and S_C exactly as tr51._nearest_a (cluster_p4 / einsum of a 0/1 mask: one rounding p_u + p_v)
    ar = torch.arange(M, device=dev)
    u = torch.where(inC, ar, torch.full_like(ar, M)).amin(1)
    v = torch.where(inC, ar, torch.full_like(ar, -1)).amax(1)
    PC = (p[eb, u] + p[eb, v]) + _rowpad(p)[eb]                                  # [E, 4]
    SC = (mslot[eb, u] + mslot[eb, v]) + _rowpad(mslot[..., None])[eb, 0]       # [E]
    m = mass_of(PC[:, None] + p[eb])                                             # [E, M]
    d = m - SC[:, None] - mslot[eb]
    okq = (ar[None] < ej[:, None]) & mask[eb] & ~inC
    d = torch.where(okq, d, torch.full_like(d, math.inf))
    ds, order = torch.sort(d, dim=-1, stable=True)
    a3 = torch.where(torch.isfinite(ds[:, :TR_KA]), order[:, :TR_KA], torch.full_like(order[:, :TR_KA], -1))   # [E, 3]
    d3 = ds[:, :TR_KA]
    # flat finite candidates (b, j, a, C, d)
    fe, fk = (a3 >= 0).nonzero(as_tuple=True)                                    # host sync 2
    tb, tj, ta, tC, td, tu, tv = eb[fe], ej[fe], a3[fe, fk], C[fe], d3[fe, fk], u[fe], v[fe]
    # canonical order within each (row, split): (d, a, C); then group by (row, split)
    for name in ('C', 'a', 'd'):                     # minor keys first; each sort uses the CURRENT (already permuted) key
        key = dict(C=tC, a=ta, d=td)[name]
        o = torch.argsort(key, stable=True)
        tb, tj, ta, tC, td, tu, tv = tb[o], tj[o], ta[o], tC[o], td[o], tu[o], tv[o]
    g = tb * M + tj
    o = torch.argsort(g, stable=True)
    tb, tj, ta, tC, g, tu, tv = tb[o], tj[o], ta[o], tC[o], g[o], tu[o], tv[o]
    first = torch.searchsorted(g, g, right=False)
    tc = torch.arange(len(g), device=dev) - first
    keep = tc < TR_KMAX
    ki = keep.nonzero().flatten()                                                 # host sync 3
    return tb[ki], tj[ki], ta[ki], tC[ki], tc[ki], tu[ki], tv[ki]


@torch.no_grad()
def tf_tr(p, slot_mask, mslot, W, geo, nodes=None):
    """tr51.tf_tr, bitwise (see module docstring)."""
    import geofast33 as GF
    p = p.double()
    mask = slot_mask.bool()
    B, M, _ = p.shape
    dev = p.device
    if nodes is None:
        nodes = GF.rule_nodes(p, mslot.double(), mask, TR_RULE)
    act = geo['act']
    tb, tj, ta, tC, tc, tu, tv = ranked_all(p, mslot.double(), mask, nodes, act)
    if len(tb) == 0:
        z = torch.zeros(0, dtype=torch.long, device=dev)
        return dict(r2b=z, r2j=z, r2a=z, r2C=z, r2c=z, r2K=0)
    # ---- tr51.tf_tr from here on, with three exact shortcuts (marked; same bits, see the module docstring item 2):
    #      P_C and the member mass sum from the pair members instead of [N, M] gathers + 0/1 einsums, top = max(a, v)
    pm = p.masked_fill(~mask[..., None], 0)
    Ptot = torch.zeros(B, 4, dtype=p.dtype, device=dev); Ptot[:, 0] = W.double()
    R = Ptot[:, None] - (torch.cumsum(pm, 1) - pm)                                  # R_j = P - sum_{l<j} p_l
    Rj, Mj = R[tb, tj], geo['Mj'][tb, tj].double()
    pa = p[tb, ta]
    ms64 = mslot.double()
    PC = (p[tb, tu] + p[tb, tv]) + _rowpad(p)[tb]                                   # == cluster_p4(p[tb], tC[:, None])[:, 0]
    PB = PC + pa
    ma = mslot[tb, ta].double()
    SB = ((ms64[tb, tu] + ms64[tb, tv]) + _rowpad(ms64[..., None])[tb, 0]) + ma        # == einsum(bits_to_mask(tC), mslot[tb]) + ma
    MB = mass_of(PB)
    xiB = (MB - SB).clamp_min(0)
    mj = mslot[tb, tj].double()
    f = frame(Rj, Mj, pa, PB)
    qj = torch.einsum('nxy,ny->nx', f['L'], p[tb, tj])
    fixed = geo['fixedE'][tb, tj]
    Mp = geo['Mnext'][tb, tj].double()
    e = encode(f, Mj, Mp, fixed, qj, mj, ma, MB, xiB)
    top = torch.maximum(ta, tv)                                                        # tv = highest member of C
    gap = (tj - top).to(p.dtype)
    F = features(f, Mj, mj, ma, MB, xiB, gap)
    return dict(r2b=tb, r2j=tj, r2a=ta, r2C=tC, r2c=tc, r2K=int(tc.max()) + 1, r2G=F, r2pok=prefix_ok(f), r2E=e['E'], r2p=e['p'],
                r2Xi=e['xi_in'], r2XiLo=e['ilo'], r2XiHi=e['ihi'], r2Xo=e['xi_out'], r2XoLo=e['olo'], r2XoHi=e['ohi'], r2bit=e['b'],
                r2logrho=e['logrho'], r2data_ok=e['ok'])


def valid_index(geo):
    """Indices of the TR entries pret51._tr_block uses (r2pok & split_ok & act at the entry's split), in entry order: a
    function of the geometry only, so the builder can compute it once (pret52 then indexes by it, no mask in the step)."""
    tb, tj = geo['r2b'], geo['r2j']
    if len(tb) == 0:
        return tb
    return (geo['r2pok'] & geo['split_ok'][tb, tj] & geo['act'][tb, tj]).nonzero().flatten()


_installed = {}


def install_geometry(GF, rule=None, vi=True):
    """As tr51.install_geometry, with this module's tf_tr (+ geo['r2vi'] = valid_index(geo) when vi). Process-local; at most
    one TR wrapper per GF (raises if tr51's is already installed)."""
    if _installed.get(id(GF)):
        return
    assert not tr51._installed.get(id(GF)), 'tr51.install_geometry already wrapped this geometry'
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        geo.update(tf_tr(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb], geo['cst']['m'], bt['W'], geo))
        if vi:
            geo['r2vi'] = valid_index(geo)
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True
