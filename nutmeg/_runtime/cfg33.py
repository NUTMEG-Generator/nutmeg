"""Test 33 configs (Phase 1 of ARCH_REVIEW_33.md section 6.1 as amended by RO32.md): cfg32 + two new model families.

  M0fI  Test 33': the M0f model (momentum order, PRE-T + nn2X cluster partners, spline-flow azimuth, no switch) + the
        per-particle beam invariants at the GRU input and at every head (pret33i / inv33). Trained from scratch with the
        M0f recipe (train33 'scratch').
  M1fG  the switch fine-tune: M0f + pret32's S1-T tail switch with the untangled EM-fitted gate (pret33s). Fine-tuned
        from a trained M0f arm (train33 'finetune'); its matched control is config M0f continued with the same schedule.
Every cfg32 config still builds (pret32), so cfg33 can evaluate the Test 32 arms too. geometry() always adds the inv33
teacher-forcing entries (cheap; unused by models without them).
"""
from __future__ import annotations

import torch

import cfg32 as _C32
from cfg32 import DEC, TAB_KEYS, decode_truth, table_from_parts  # noqa: F401
import t29
import inv33
import pret32
import pret33i
import pret33s

CONFIGS = dict(_C32.CONFIGS)
CONFIGS['M0fI'] = dict(_C32._FLOW, inv=True, order='momentum')
CONFIGS['M1fG'] = dict(_C32._FLOW, switch=True, gate='em', order='momentum')
CONFIGS['M0fR'] = dict(_C32._FLOW, rec=True, order='momentum')      # Test 49: M0f + running-recoil input (pret49r / rec49)
CONFIGS['M0fRg'] = dict(_C32._FLOW, rec=True, rec_head=False, order='momentum')   # Test 49 rerun: GRU input only
CONFIGS['M0fRgE'] = dict(_C32._FLOW, rec=True, rec_head=False, e50=True, order='momentum')  # Test 50 E: physical budget
CONFIGS['M0fRgW'] = dict(_C32._FLOW, rec=True, rec_head=False, w50=True, order='momentum')  # Test 50 W: lepton W
CONFIGS['M0fRgEW'] = dict(_C32._FLOW, rec=True, rec_head=False, e50=True, w50=True, order='momentum')  # Test 51 base: E + W
CONFIGS['M0fRgEWT'] = dict(_C32._FLOW, rec=True, rec_head=False, e50=True, w50=True, tr=True, order='momentum')  # Test 51 TR arm


def rule_of(config):
    c = CONFIGS[config] if isinstance(config, str) else {}
    return c.get('cluster_rule') if c.get('clusters') else None


def switch_of(config):
    return bool(CONFIGS[config].get('switch', False)) if isinstance(config, str) else False


def order_of(config):
    return CONFIGS[config].get('order', 'momentum') if isinstance(config, str) else 'momentum'


def chart(bt, Mb):
    """cfg32.chart + the species classes (Test 50 W arm: the sampler finds the lepton slot from the species list)."""
    c = _C32.chart(bt, Mb)
    if 'classes' in bt:
        c['classes'] = bt['classes'][:, :Mb]
    return c


def geometry(bt, Mb, rule=None, switch=False):
    geo = _C32.geometry(bt, Mb, rule, switch)
    geo.update(inv33.tf_inv(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb].bool(), bt['W'], bt['kmag'], bt['fixed_mass64'][:, :Mb],
                            bt['variable'][:, :Mb]))
    import rec49                                          # Test 49 recoil features (cheap; unused by other models)
    geo.update(rec49.tf_rec(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb], bt['W'], bt['kmag']))
    if 'classes' in bt:                                   # Test 50 lepton-W features (unused by other models)
        import en50
        geo.update(en50.tf_wl(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb], bt['W'], bt['kmag'], bt['classes'][:, :Mb]))
    import tr51                                           # Test 51 two-reference entries, once a TR model exists in the process
    if tr51.ENABLED and rule:
        geo.update(tr51.tf_tr(bt['p'][:, :Mb], bt['slot_mask'][:, :Mb], geo['cst']['m'], bt['W'], geo))
    return geo


def model_class(config):
    c = CONFIGS[config]
    if c.get('tr'):
        import pret51
        return pret51.PRET
    if c.get('e50') or c.get('w50'):
        import pret50
        return pret50.PRET
    if c.get('rec'):
        import pret49r
        return pret49r.PRET
    if c.get('inv'):
        return pret33i.PRET
    if c.get('gate'):
        return pret33s.PRET
    return pret32.PRET


def build(m, config, seed=0, warm=True, opts=None):
    ck = t29.load_v3()
    o = dict(ck['options'])
    o.update({k: v for k, v in CONFIGS[config].items() if k not in ('order', 'inv', 'rec', 'rec_head')})
    if 'rec_head' in CONFIGS[config]:
        o['rec_head'] = CONFIGS[config]['rec_head']      # pret49r constructor switch (M0fRg)
    o.update(opts or {})
    torch.manual_seed(seed)
    mdl = model_class(config)(m.generator.context_width, m.generator.capacity, m.catalog.mode_value.shape[1], **o)
    loaded = mdl.load_v3(ck) if warm else []
    return mdl, loaded
