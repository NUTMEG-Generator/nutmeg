"""SPEED52: the likelihood's channel-selection masks as precomputed integer indices (builder side).

pret31.nll selects the entries of every channel with boolean masks built from geometry entries only:
    hp = zpres & split_ok & last & var_dep (z_mode 'mol_dep_c2f'),   mp = zpres & split_ok & ~hp,
    wv = pwin_ok & split_ok[pb, pj],   kv = kwin_ok & split_ok[kb, kj],
    sv = swin_ok & split_ok[trow[st], ta[st]],   cv = cwin & split_ok[trow, ta]
and indexes 3-14 arrays with each (every x[mask] is a nonzero(): a host sync and a torch.compile graph break; ~60 per
update). index_geometry(geo) adds their nonzero() indices as geo['_i_hp'], '_i_mp' (row, split tuples) and '_i_wv', '_i_kv',
'_i_sv', '_i_cv' (flat), once per batch in the builder process; pret52's index-patched nll uses them (x[idx] == x[mask],
same elements in the same order). install_geometry(GF) wraps geofast33.geometry (install it LAST, after the rec / wl50 / TR
wrappers)."""
from __future__ import annotations

import torch


def index_geometry(geo):
    ok = geo['split_ok']
    zp = geo['zpres'] & ok
    hp = zp & geo['last'] & geo['var_dep'][:, None]           # pret31.nll for z_mode 'mol_dep_c2f' (checked by the model)
    mp = zp & ~hp
    out = {'_i_hp': hp.nonzero(as_tuple=True), '_i_mp': mp.nonzero(as_tuple=True),
           '_i_wv': (geo['pwin_ok'] & ok[geo['pb'], geo['pj']]).nonzero().flatten()}
    if 'kb' in geo:
        out['_i_kv'] = (geo['kwin_ok'] & ok[geo['kb'], geo['kj']]).nonzero().flatten()
    tr, ta = geo['trow'], geo['ta']
    if len(tr):
        out['_i_sv'] = (geo['swin_ok'] & ok[tr[geo['st']], ta[geo['st']]]).nonzero().flatten()
        out['_i_cv'] = (geo['cwin'] & ok[tr, ta]).nonzero().flatten()
    return out


_installed = {}


def install_geometry(GF):
    if _installed.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        geo = base(bt, Mb, rule, switch)
        geo.update(index_geometry(geo))
        return geo
    GF.geometry = geometry
    _installed[id(GF)] = True
