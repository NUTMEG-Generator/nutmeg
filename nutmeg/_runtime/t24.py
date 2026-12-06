"""Test 24 (2026-10-26): agnostic narrow pair lines in the BRC generator. Shared helpers.

Geometry (exact, verified by count_verify.py). Split j takes R_j to packed slot j + R_{j+1}; slot j's direction in R_j's
rest frame is n = (sin th cos phi, sin th sin phi, cos th) in the BRC basis (e_z = beam seen from R_j). With everything
but phi_j fixed, any particle i < j is unchanged and, in R_j's rest frame, p_i' = (E_i', v). For k = slot j (s = +1) or,
at the last split, the dependent (s = -1, back to back):
    m_ik^2 = C_ik - 2 s p* sin th rho_i cos(phi_j - phi*_i),  C_ik = m_i^2 + m_k^2 + 2 E_i' E_k - 2 s p* v_z cos th,
rho_i = |v_perp|, phi*_i = atan2(v_y, v_x). So m_ik^2 is monotone in |phi_j - phi*| on [0, pi]: an exact window
[C - 2B, C + 2B] (B = p* sin th rho) plus one sign bit.
Code reuses test21c (t21c.py, common.py, source/ = test23 source tree); no species logic anywhere.
"""
from __future__ import annotations
import os, sys
T21C = os.environ.get('T21C_DIR', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'test21c_brc_stage_a_gpu'))
if T21C not in sys.path:
    sys.path.insert(0, T21C)
import torch
import t21c  # noqa: E402  (asserts the copied test23 source)
from nutmeg._runtime._brc import full_event_cm_brc as brc  # noqa: E402
from nutmeg._runtime._brc.full_event_cm_angular_chart import mercator_from_direction, direction_from_mercator  # noqa: E402


def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


@torch.no_grad()
def decode_truth(bt, direction=None):
    d = bt['direction_t'] if direction is None else direction
    return brc.decode(bt['radial_t'], d, bt['mass_coordinate_t'], bt['fixed_mass64'], bt['mass_lower'], bt['variable'],
                      bt['slot_mask'], bt['P'], bt['basis'], reference_mass=bt['reference'])


def split_frames(p_cm, slot_mask):
    """Per split j: R_j (CM chart frame), M_j, rest-frame boost L_j (CM -> R_j rest) and BRC basis B_j. [B, M, ...]"""
    Bn, M = slot_mask.shape
    W = p_cm.masked_fill(~slot_mask[..., None], 0).sum(1)  # total = (W, 0) up to rounding
    cum = torch.cumsum(p_cm.masked_fill(~slot_mask[..., None], 0), 1) - p_cm.masked_fill(~slot_mask[..., None], 0)
    R = W[:, None] - cum
    Mj = mdot(R, R).clamp_min(1e-300).sqrt()
    Rf, Mf = R.reshape(-1, 4), Mj.reshape(-1)
    L = brc.inverse_boost_matrix(Rf, Mf).reshape(Bn, M, 4, 4)
    Bas = brc.frame(Rf, Mf).reshape(Bn, M, 3, 3)
    return R, Mj, L, Bas


def pair_geometry(p_cm, masses, slot_mask, L, Bas, i, j, k):
    """Window geometry of pair (i, k) under phi_j (k = j or the dependent at the last split). Index tensors [N] over a
    flattened (row) batch: returns C, Bw (>= 0), phi_star, s, phi_j (truth), m2 (truth)."""
    r = torch.arange(len(i), device=p_cm.device)
    Lj, Bj = L[r, j], Bas[r, j]
    pj = torch.einsum('bij,bj->bi', Lj, p_cm[r, j]); pi_ = torch.einsum('bij,bj->bi', Lj, p_cm[r, i])
    pk = torch.einsum('bij,bj->bi', Lj, p_cm[r, k])
    pstar = pj[:, 1:].norm(dim=-1)
    n = torch.einsum('bji,bj->bi', Bj, pj[:, 1:]) / pstar[:, None]   # basis^T p / |p|
    v = torch.einsum('bji,bj->bi', Bj, pi_[:, 1:])
    s = torch.where(k == j, 1.0, -1.0).to(p_cm)
    cth, sth = n[:, 2], n[:, :2].norm(dim=-1)
    rho = v[:, :2].norm(dim=-1)
    C = masses[r, i] ** 2 + masses[r, k] ** 2 + 2 * pi_[:, 0] * pk[:, 0] - 2 * s * pstar * v[:, 2] * cth
    Bw = 2 * pstar * sth * rho
    phi_star = torch.atan2(v[:, 1], v[:, 0]) + torch.where(s > 0, 0.0, torch.pi)  # m2 = C - Bw cos(phi - phi_star)
    phi = torch.atan2(n[:, 1], n[:, 0])
    m2 = mdot(p_cm[r, i] + p_cm[r, k], p_cm[r, i] + p_cm[r, k])
    return dict(C=C, Bw=Bw, phi_star=phi_star, phi=phi, m2=m2, cth=cth, pstar=pstar)


# --- copy of t21c.prep_part that also keeps the source row index (row) of every kept row ---
INIT_KEYS = t21c.INIT_KEYS
@torch.no_grad()
def prep_part_rows(m, part, rows=None, *, eval_extras=False, chunk=1024, check_memory=False):
    from nutmeg._runtime._brc import full_event_cm_brc as brc
    from nutmeg._runtime._brc import full_event_cm_peel as peel
    from nutmeg._runtime._brc.full_event_cm_brc_stage_a import block_targets
    t_all = part['target']; b_all = part['batch']
    N = len(b_all['initial_p4'])
    rows = torch.arange(N) if rows is None else rows
    tabs, dropped, mem_err = [], 0, 0.0
    for s in range(0, len(rows), chunk):
        rr = rows[s:s + chunk]
        ts = {k: v[rr] for k, v in t_all.items() if torch.is_tensor(v)}
        ok = ts['valid'].bool()
        proj = peel.project_truth(ts['p4'], ts['masses'], ts['slot_mask'], ts['P'], ts['basis'])
        e = brc.encode(proj['p4_cm'], ts['masses'], ts['slot_mask'], proj['W'], ts['fixed_mass'], ts['mass_lower'],
                       ts['variable'], m.catalog.reference_mass[ts['classes']])
        ok &= e['valid'] & proj['converged']
        dropped += int((~ok).sum())
        rr = rr[ok]
        if not len(rr):
            continue
        b, target, identity, memory, memory_mask = t21c.common.stage_a_inputs(m, part, rr)
        given = m.generator.stage_a_given(target)
        bt = block_targets(target, given, target['peel_reference_mass'], target['brc_kmag'], None)
        frame = m.generator.stage_a._frame_features(bt['scalars'])
        pdg = m.catalog.pdg[target['classes']].abs()
        role0 = m.catalog.role[target['classes']] == 0
        lep = ((pdg == 13) | (pdg == 14)) & target['slot_mask'].bool() & role0
        d = dict(**{k: b[k] for k in INIT_KEYS},
                 classes=target['classes'].to(torch.int16), modes=target['modes'].to(torch.int16),
                 fixed_mass=target['fixed_mass'].float(), variable=target['variable'].bool(),
                 slot_mask=target['slot_mask'].bool(), scalars=target['p2a_context'].float(),
                 z=bt['z'].float(), c=bt['c'].float(), present=bt['present'], frame=frame.float(), logY=bt['logY'].float(),
                 weight=b['event_loss_weight'].float(), lead=lep[:, 0], lep_ok=lep.sum(1) == 1,
                 lep_slot=lep.long().argmax(1).to(torch.int8), row=rr.to(torch.int64))
        d['initial_species_id'] = d['initial_species_id'].to(torch.int32)
        d['projectile_index'] = d['projectile_index'].to(torch.int8)
        d['initial_masses'] = d['initial_masses'].float()
        if check_memory:
            mem2, mm2, _ = m._context({k: d[k] for k in INIT_KEYS})
            mem_err = max(mem_err, float((mem2 - memory).abs().max()))
        if eval_extras:
            r = torch.arange(len(rr))
            fixed_s, var_s = m.catalog.mass_support(target['classes'], target['modes'], target['W'])
            d.update(radial_t=target['radial'].double(), direction_t=target['direction'].double(),
                     mass_coordinate_t=target['mass_coordinate'].double(), mass_lower=target['mass_lower'].double(),
                     fixed_mass64=target['fixed_mass'].double(), P=target['P'].double(), basis=target['basis'].double(),
                     reference=m.catalog.reference_mass[target['classes']].double(), kmag=target['brc_kmag'].double(),
                     W=target['W'].double(), u_t=bt['u'].double(), radial_mask=target['radial_mask'].bool(),
                     direction_mask=target['direction_mask'].bool(), mass_mask=target['mass_mask'].bool(),
                     beam=b['initial_p4'][r, b['projectile_index']].double(),
                     sampler_fixed=fixed_s.double(), sampler_variable=var_s.bool())
        tabs.append(d)
    tab = {k: torch.cat([x[k] for x in tabs]) for k in tabs[0]}
    return tab, dropped, mem_err


