"""Test 29 shared setup: paths, frozen V12 context model (test21c build), encoder inputs, v3 warm start.

Env (NERSC defaults): T21C_DIR (test21c harness + copied test23 source), T23_INV (runs root holding the CC parent),
T29_V3 (v3 Stage-A checkpoint), T29_DATA (assembled training/validation tables), T24_DIR (test24 harness, read-only).
"""
from __future__ import annotations

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LOCAL = not os.path.exists('/pscratch')
_CT = os.path.dirname(HERE)
RUNS = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
T21C = os.environ.get('T21C_DIR', os.path.join(_CT, 'test21c_brc_stage_a_gpu') if LOCAL else RUNS + '/test21c_brc_stage_a_gpu')
T24 = os.environ.get('T24_DIR', os.path.join(_CT, 'test24_pair_lines') if LOCAL else RUNS + '/test24_pair_lines')
V3 = os.environ.get('T29_V3', os.path.join(_CT, 'test27_head_pair_lines', 'localdata', 'stage_a_selected_v3.pt') if LOCAL
                    else RUNS + '/test21c_brc_stage_a_gpu/stage_a_selected_v3.pt')
DATA = os.environ.get('T29_DATA', os.path.join(HERE, 'data') if LOCAL else RUNS + '/test29_pre_t_combined/data')
for p_ in (T21C, os.path.join(HERE, 'source'), HERE):
    if p_ not in sys.path:
        sys.path.insert(0, p_)
import torch  # noqa: E402

import t21c  # noqa: E402  (asserts the copied test23 source tree)

INIT_KEYS = t21c.INIT_KEYS
SCALAR_KEYS = ('P', 'basis', 'beam', 'kmag', 'W', 'initial_p4', 'initial_mask', 'initial_species_id', 'initial_properties',
               'initial_masses', 'projectile_index', 'scalars', 'weight', 'lead', 'lep_ok', 'lep_slot', 'source_row_id',
               'row', 'true_ok', 'enriched', 'v12_ok_s11', 'v12_ok_s22')


def build_m(dev='cpu'):
    """Frozen V12 context model (catalog on CPU) and the class identity table on dev."""
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    m = t21c.build()
    with torch.no_grad():
        table = m._identity(torch.arange(m.catalog.size)).to(dev)
    return m.to(dev), table


def trim(bt, Mb, M):
    return {k: (v[:, :Mb] if (torch.is_tensor(v) and v.dim() >= 2 and v.shape[1] == M and k not in SCALAR_KEYS) else v)
            for k, v in bt.items()}


@torch.no_grad()
def enc_inputs(m, table, tab, idx):
    """Rows idx of a (device) table -> (batch dict trimmed to the batch's largest slot count, encoder inputs, Mb)."""
    bt = {k: v[idx] for k, v in tab.items() if torch.is_tensor(v)}
    M = bt['slot_mask'].shape[1]
    Mb = int(bt['slot_mask'].sum(1).max())
    init = {k: bt[k] for k in INIT_KEYS}
    init['projectile_index'] = init['projectile_index'].long()
    init['initial_species_id'] = init['initial_species_id'].long()
    memory, memory_mask, _ = m._context(init)
    classes = bt['classes'][:, :Mb].long()
    fixed = bt['fixed_mass'][:, :Mb].float()
    variable = bt['variable'][:, :Mb]
    identity = table[classes] + m.support_projection(torch.stack((torch.log1p(fixed), variable.to(fixed)), -1).to(table))
    enc = (identity, bt['modes'][:, :Mb].long(), bt['slot_mask'][:, :Mb], memory, memory_mask, bt['scalars'].float())
    return trim(bt, Mb, M), enc, Mb


def load_v3():
    return torch.load(V3, map_location='cpu', weights_only=False)
