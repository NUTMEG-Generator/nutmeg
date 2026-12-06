"""Test 32 audit changes 1-2 (2026-10-28, audit_narrow_lines_20261028/AUDIT.md section 2), shared by train32.py and check32.py.

1. HAZARD FREEZE. The switch hazard parameters (sw_in, sw_net, hz) form their own Adam group. Its LR is exactly 0 through
   step round(freeze_frac x U) (freeze_frac = 0.3 = the end of the complete-component warm-up, where the aux weight reaches
   0); from the next step on it follows the normal schedule of the other freshly initialised parameters (base LR x
   1k-update warm-up x cosine), with no jump and no restart. With LR 0 Adam leaves the parameters bitwise unchanged but
   keeps accumulating its moments, so the first released step is an ordinary, warm Adam step. Every other parameter --
   the T heads included -- trains from step 1 and receives gradient through the switch posterior (and the warm-up aux).
2. 30% LOOK. At step round(freeze_frac x U), after that step and BEFORE the release, on OPENED rows only (the validation
   table and a fixed subset of the opened train_enr rows): every truth-peak gamma-gamma-nested eta combination that is the
   tail T = {s*..n-2} in the arm's emission order (PDG codes / masses define these evaluation rows only) gives
     post   = teacher-forced P(switch at s* | event),
     hazard = h_{s*},
     dNLL   = NLL(T path at s*) - NLL(plain path), both WITHOUT the hazard factors:
              NLL(plain) = -sum_j log q_j;  NLL(T, s*) = -(sum_{j<s*} log q_j + log g_sw(s*) + sum_{j>=s*} log q^T_j).
   Pre-registered stop rule for the switch arms: STOP if mean post < 0.1 AND mean dNLL >= 0 (the T path is not ahead),
   pooled over all look combinations of the arm. The readout is written to results/LOOK30_<tag>.json either way.
"""
from __future__ import annotations

import math

import numpy as np
import torch

HAZARD_PREFIX = ('sw_in.', 'sw_net.', 'hz.')
NESTED = ('eta_pipipi0_gg', 'eta_3pi0_gg')
POST_MIN = 0.1


def param_groups(mdl, loaded, lr, freeze=True):
    """Adam groups: warm-started tensors (LR/3), fresh tensors (LR), and -- for switch models with the freeze -- the hazard."""
    warm = set(loaded)
    hz, pw, pf = [], [], []
    for n, p in mdl.named_parameters():
        if freeze and getattr(mdl, 'switch', False) and n.startswith(HAZARD_PREFIX):
            hz.append(p)
        elif n in warm:
            pw.append(p)
        else:
            pf.append(p)
    groups = [dict(params=pw, lr=lr / 3, base=lr / 3, name='warm'), dict(params=pf, lr=lr, base=lr, name='fresh')]
    if hz:
        groups.append(dict(params=hz, lr=0.0, base=lr, name='hazard'))
    return groups


def release_step(U, freeze_frac):
    return int(round(freeze_frac * U))


def set_lrs(opt, step, U, freeze_frac):
    """Train31 schedule (1k warm-up x cosine to 0) for every group; the hazard group is 0 through release_step."""
    f = min(1.0, step / 1000) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / U)))
    rel = release_step(U, freeze_frac)
    for gr in opt.param_groups:
        gr['lr'] = 0.0 if (gr.get('name') == 'hazard' and step <= rel) else gr['base'] * f
    return f


# ================================================================================================== 30% look
def tail_start(bits, n):
    S = [i for i in range(62) if (int(bits) >> i) & 1]
    if S and max(S) == n - 2 and len(S) == max(S) - min(S) + 1 and min(S) >= 1:
        return min(S)
    return -1


@torch.no_grad()
def look_rows(tab, pdg_tab, name, max_rows=2048, scan=200000, chunk=20000):
    """Rows of an opened table whose truth holds a gamma-gamma-nested eta peak combination that is the tail (in the table's
    own order). Returns a list of (name, row index, s*, line id) -- one entry per combination."""
    import line_stats31 as L31
    mask = tab['slot_mask'].bool().cpu()
    pdg = pdg_tab.cpu()[tab['classes'].long().cpu()].masked_fill(~mask, 0)
    cand = (((pdg == 22) & mask).sum(1) >= 2).nonzero().flatten()[:scan]
    out = []
    for s0 in range(0, len(cand), chunk):
        ii = cand[s0:s0 + chunk]
        rec = L31.multi_records(tab['p'][ii.to(tab['p'].device)].double().cpu(), mask[ii], pdg[ii], lines=NESTED)
        rec = rec[rec[:, 3] == 0]
        nn = mask[ii].sum(1)
        for x in rec:
            s = tail_start(int(x[5]), int(nn[int(x[0])]))
            if s >= 1:
                out.append((name, int(ii[int(x[0])]), s, int(x[1])))
        if len(out) >= max_rows:
            break
    return out[:max_rows]


@torch.no_grad()
def look30(mdl, m, table, tabs, rows, rule, geometry, enc_inputs, chunk=256):
    """rows: [(table name, row, s*, line id)]; tabs: {name: table}. Returns (summary dict, decision dict, per-entry arrays)."""
    was = mdl.training
    mdl.eval()
    rec = []
    for name in sorted({r[0] for r in rows}):
        sub = [r for r in rows if r[0] == name]
        for s0 in range(0, len(sub), chunk):
            part = sub[s0:s0 + chunk]
            dev = tabs[name]['p'].device
            idx = torch.tensor([r[1] for r in part], device=dev)
            ss = torch.tensor([r[2] for r in part], device=dev)
            bt, enc, Mb = enc_inputs(m, table, tabs[name], idx)
            geo = geometry(bt, Mb, rule, switch=True)
            _, out = mdl.nll(enc, geo, diag=True)
            k = torch.arange(len(idx), device=dev)
            lp = out['lp_split']
            A0 = torch.cumsum(lp, 1) - lp
            plain = lp.sum(1)
            tpath = A0[k, ss] + out['sw_lg'][k, ss] + out['Bsuf'][k, ss]
            post = out['sw_post'][k, 1 + ss]
            pany = out['sw_post'][:, 1:].sum(1)
            hz = torch.exp(out['sw_logh'][k, ss])
            ok = geo['row_ok'] & geo['sw_win'][k, ss]
            for i in range(len(part)):
                rec.append((name, part[i][3], float(post[i]), float(pany[i]), float(hz[i]), float(plain[i] - tpath[i]), bool(ok[i])))
    mdl.train(was)
    if not rec:
        return dict(entries=0), dict(stop=False, reason='no look rows'), []
    post = np.array([r[2] for r in rec]); pany = np.array([r[3] for r in rec]); hz = np.array([r[4] for r in rec])
    dn = np.array([r[5] for r in rec]); okv = np.array([r[6] for r in rec])
    fin = okv & np.isfinite(dn) & np.isfinite(post)
    rng = np.random.default_rng(30)

    def summ(sel):
        sel = sel & fin
        if not sel.any():
            return dict(n=0)
        b = [np.mean(dn[sel][rng.integers(0, sel.sum(), sel.sum())]) for _ in range(400)]
        return dict(n=int(sel.sum()), post_mean=float(post[sel].mean()), post_median=float(np.median(post[sel])),
                    post_gt_half=float((post[sel] > 0.5).mean()), post_any_mean=float(pany[sel].mean()), hazard_mean=float(hz[sel].mean()),
                    hazard_median=float(np.median(hz[sel])), dNLL_mean=float(dn[sel].mean()), dNLL_median=float(np.median(dn[sel])),
                    dNLL_mean_ci95=[float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5))], T_path_ahead_frac=float((dn[sel] < 0).mean()))
    import line_stats31 as L31
    names = np.array([r[0] for r in rec]); lids = np.array([r[1] for r in rec])
    summary = dict(entries=len(rec), finite=int(fin.sum()), pooled=summ(np.ones(len(rec), bool)),
                   by_line={ln: summ(lids == L31.LINE_IDS[ln]) for ln in NESTED},
                   by_rows={nm: summ(names == nm) for nm in sorted(set(names.tolist()))})
    P = summary['pooled']
    stop = bool(P.get('n', 0) > 0 and P['post_mean'] < POST_MIN and P['dNLL_mean'] >= 0)
    decision = dict(rule=f'stop iff pooled mean post(s*) < {POST_MIN} AND pooled mean dNLL >= 0 (T path not ahead)', stop=stop,
                    post_mean=P.get('post_mean'), dNLL_mean=P.get('dNLL_mean'))
    return summary, decision, rec
