"""Test 32 configs, model construction and teacher-forcing geometry (copy of Test 31's common31.py + the tail switch).

Arms (Phase 1; every arm = PRE-T partners + Test 31 cluster partners, rule nn2X, the Test 30 fixed heads):
  M0  momentum order, no switch   (= Test 31 'pfixcl')            E0  energy order, no switch  (order-matched control)
  M1  momentum order + switch                                     E1  energy order + switch    (PRIMARY)
  suffix 'f' (M0f, E0f, E1f, M1f): the Test 30 circular spline-flow azimuth instead of vM12 (= Test 31 'pflowcl' base); the
  T-direction azimuth heads follow the same choice. The emission ORDER is a property of the data tables; every config
  binds the order it must be trained / evaluated on (train32 / eval32 refuse a mismatch).
"""
from __future__ import annotations

import torch

import t29
from t29 import t21c  # noqa: F401
import pdc29 as pdc
import geom29 as G
import geom31 as G31
import geom32 as G32
from pret32 import PRET

DEC = ('radial_t', 'direction_t', 'mass_coordinate_t', 'fixed_mass64', 'mass_lower', 'P', 'basis', 'reference', 'variable', 'slot_mask')
TAB_KEYS = t29.INIT_KEYS + ('classes', 'modes', 'fixed_mass', 'variable', 'slot_mask', 'scalars', 'weight', 'lead', 'lep_ok',
                            'lep_slot', 'fixed_mass64', 'mass_lower', 'reference', 'kmag', 'W', 'P', 'basis', 'beam')


@torch.no_grad()
def decode_truth(t, chunk=8192):
    ok_all, p_all = [], []
    for s in range(0, len(t['slot_mask']), chunk):
        bt = {k: t[k][s:s + chunk] for k in DEC}
        d = pdc.brc.decode(bt['radial_t'], bt['direction_t'], bt['mass_coordinate_t'], bt['fixed_mass64'], bt['mass_lower'],
                           bt['variable'], bt['slot_mask'], bt['P'], bt['basis'], reference_mass=bt['reference'])
        ok_all.append(d['valid']); p_all.append(d['p4_cm'])
    return torch.cat(p_all), torch.cat(ok_all)


def table_from_parts(paths, keep_extra=()):
    ts = [torch.load(p, map_location='cpu', weights_only=False) for p in paths]
    keys = TAB_KEYS + tuple(keep_extra)
    t = {k: torch.cat([x[k] for x in ts]) for k in keys if k in ts[0]}
    for k in DEC:
        if k not in t:
            t[k] = torch.cat([x[k] for x in ts])
    p, ok = decode_truth(t)
    out = {k: v[ok] for k, v in t.items() if k not in ('radial_t', 'direction_t', 'mass_coordinate_t')}
    out['p'] = p[ok]
    return out, int((~ok).sum())


def chart(bt, Mb):
    return dict(fixed=bt['fixed_mass64'][:, :Mb], lower=bt['mass_lower'][:, :Mb], variable=bt['variable'][:, :Mb],
                reference=bt['reference'][:, :Mb], slot_mask=bt['slot_mask'][:, :Mb], W=bt['W'], kmag=bt['kmag'])


def geometry(bt, Mb, rule=None, switch=False):
    """geom29 teacher forcing (+ geom31 cluster channels with a rule, + geom32 switch / T channels with switch=True)."""
    c = chart(bt, Mb)
    p = bt['p'][:, :Mb]
    geo = G.tf_geometry(p, c['slot_mask'], c['fixed'], c['lower'], c['variable'], c['reference'], c['kmag'], W=c['W'])
    if rule:
        geo.update(G31.tf_clusters(p, c['slot_mask'], geo, c['W'], rule))
    if switch:
        geo.update(G32.tf_switch(p, c['slot_mask'], geo, c['W'], c['kmag'], rule))
    return geo


_FIX = dict(partners=True, z_mode='mol_dep_c2f', c2f_v2=True, phi_flow=False, clusters=True, cluster_rule='nn2X')
_FLOW = dict(_FIX, phi_flow=True)
CONFIGS = {
    # Test 30 / 31 configs (momentum order)
    'cfix': dict(partners=False, z_mode='mol_dep_c2f', c2f_v2=True, phi_flow=False, order='momentum'),
    'pfix': dict(partners=True, z_mode='mol_dep_c2f', c2f_v2=True, phi_flow=False, order='momentum'),
    'cflow': dict(partners=False, z_mode='mol_dep_c2f', c2f_v2=True, phi_flow=True, order='momentum'),
    'pflow': dict(partners=True, z_mode='mol_dep_c2f', c2f_v2=True, phi_flow=True, order='momentum'),
    'pfixcl': dict(_FIX, order='momentum'),
    'pflowcl': dict(_FLOW, order='momentum'),
    # Test 32 arms
    'M0': dict(_FIX, order='momentum'),
    'E0': dict(_FIX, order='energy'),
    'M1': dict(_FIX, switch=True, order='momentum'),
    'E1': dict(_FIX, switch=True, order='energy'),
    'M0f': dict(_FLOW, order='momentum'),
    'E0f': dict(_FLOW, order='energy'),
    'M1f': dict(_FLOW, switch=True, order='momentum'),
    'E1f': dict(_FLOW, switch=True, order='energy'),
}


def rule_of(config):
    c = CONFIGS[config] if isinstance(config, str) else {}
    return c.get('cluster_rule') if c.get('clusters') else None


def switch_of(config):
    return bool(CONFIGS[config].get('switch', False)) if isinstance(config, str) else False


def order_of(config):
    return CONFIGS[config].get('order', 'momentum') if isinstance(config, str) else 'momentum'


def build(m, config, seed=0, warm=True, opts=None):
    ck = t29.load_v3()
    o = dict(ck['options'])
    o.update({k: v for k, v in CONFIGS[config].items() if k != 'order'})
    o.update(opts or {})
    torch.manual_seed(seed)
    mdl = PRET(m.generator.context_width, m.generator.capacity, m.catalog.mode_value.shape[1], **o)
    loaded = mdl.load_v3(ck) if warm else []
    return mdl, loaded
