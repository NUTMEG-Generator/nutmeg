"""Test 24 evaluation on the 131k conditional cohort (one prep piece per call).
  python eval24.py PIECE A_TAG A0_TAG B_TAG      -> results/eval/<piece>.pt  (observable arrays per variant)
  python eval24.py diag PIECE TAG               -> results/diag/<TAG>_<piece>.pt (partner weights per signature)
Variants: truth; V12 s11/s22 (pass-1 raw, v3 Stage A, as surveyed); A_s11/A_s22 (AR azimuths on the V12 block of the
same draw); A0_s11 (no partner channels); A_or (AR on the TRUE block); B_s11_k (k Gibbs sweeps from the V12 s11 draw,
k = 1, 2, 4); B_s22_2. Observables are computed in the lab frame (target at rest, beam +z) from exact CM configurations."""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'source'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
import t24
from t24 import t21c, brc, mdot
from train24 import enc_inputs, build_model
MN = 0.9382720813
CH = int(os.environ.get('T24_CHUNK', '1024'))


def to_lab(p, P, basis):
    W = (P[:, 0] ** 2 - P[:, 1:].square().sum(-1)).sqrt()
    rot = torch.cat((p[..., :1], torch.einsum('bij,bkj->bki', basis, p[..., 1:])), -1)
    return torch.einsum('bij,bkj->bki', brc.boost_matrix(P, W), rot)


def minv(q):
    m2 = mdot(q, q)
    return m2.sign() * m2.abs().sqrt()


def observables(p_cm, bt, pdg_tab):
    msk = bt['slot_mask']
    lab = to_lab(p_cm, bt['P'], bt['basis']).masked_fill(~msk[..., None], 0)
    pdg = pdg_tab[bt['classes'].long()].masked_fill(~msk, 0)
    a = pdg.abs(); ion = a >= 1000000000
    B, M = msk.shape; r = torch.arange(B)
    fin = msk & ~ion
    out = {}
    k = bt['beam']; pl = lab[r, bt['lep_slot'].long()]; L = bt['lep_ok']
    q = k - pl; Q2 = -mdot(q, q); W2 = MN ** 2 + 2 * MN * q[:, 0] - Q2
    Wl = W2.sign() * W2.abs().sqrt()
    out['W'] = Wl[L]; out['Q2'] = Q2[L]
    out['W_lead'] = Wl[L & bt['lead']]; out['W_nonlead'] = Wl[L & ~bt['lead']]
    out['Q2_lead'] = Q2[L & bt['lead']]; out['Q2_nonlead'] = Q2[L & ~bt['lead']]
    pair = minv(lab[:, :, None] + lab[:, None, :])
    tri = torch.triu(torch.ones(M, M, dtype=torch.bool), 1)
    g = (pdg == 22) & fin
    out['m_gam_gam'] = pair[g[:, :, None] & g[:, None, :] & tri]
    lam = (pdg == 3122) & fin
    out['m_Lam_gam'] = pair[(lam[:, :, None] & g[:, None, :]) | (g[:, :, None] & lam[:, None, :])]
    pmag = lab[..., 1:].norm(dim=-1)
    def top(sel, kk=4):
        s = torch.where(sel, pmag, torch.full_like(pmag, -1.0)); v, i = s.topk(min(kk, M), 1); return i, v >= 0
    (ip, vp), (im, vm), (i0, v0) = top((pdg == 211) & fin), top((pdg == -211) & fin), top((pdg == 111) & fin)
    t3 = lab[r[:, None, None, None], ip[:, :, None, None]] + lab[r[:, None, None, None], im[:, None, :, None]] + lab[r[:, None, None, None], i0[:, None, None, :]]
    ok3 = vp[:, :, None, None] & vm[:, None, :, None] & v0[:, None, None, :]
    out['m_pip_pim_pi0'] = minv(t3)[ok3]
    prot = (pdg == 2212) & fin; neu = (pdg == 2112) & fin
    pion = ((a == 211) | (pdg == 111)) & fin
    def lead(sel):
        return torch.where(sel, pmag, torch.full_like(pmag, -1.0)).argmax(1)
    ipr = lead(prot)
    one = prot.any(1) & (pion.sum(1) == 1)
    out['m_Npi_val'] = minv(lab[r, ipr] + lab[r, pion.long().argmax(1)])[one]
    meson = fin & ((a == 211) | (a == 111) | (a == 321) | (a == 311) | (a == 130) | (a == 310) | ((a > 400) & (a < 500)))
    s0 = L & ~meson.any(1) & prot.any(1)
    pp = lab[r, ipr]
    dpt = pp[:, 1:3] + pl[:, 1:3]
    out['dpt_0m'] = dpt.norm(dim=-1)[s0]
    ptl = pl[:, 1:3]
    cosa = -(ptl * dpt).sum(-1) / (ptl.norm(dim=-1) * dpt.norm(dim=-1)).clamp_min(1e-12)
    out['dat_0m'] = torch.arccos(cosa.clamp(-1, 1))[s0]
    out['pmiss_0m'] = (pp[:, 1:] - q[:, 1:]).norm(dim=-1)[s0]
    rem = bt['P'] - lab.masked_fill(~fin[..., None], 0).sum(1)
    out['rem_p'] = rem[:, 1:].norm(dim=-1)
    out['rem_m'] = minv(rem)
    cos_lp = (pl[:, 1:] * pp[:, 1:]).sum(-1) / (pl[:, 1:].norm(dim=-1) * pp[:, 1:].norm(dim=-1)).clamp_min(1e-12)
    out['open_lp'] = torch.arccos(cos_lp.clamp(-1, 1))[L & prot.any(1)]
    slow = (prot | neu) & (pmag < 0.5) & (pmag > 0)
    cb = lab[..., 3] / pmag.clamp_min(1e-12)
    qh = q[:, 1:] / q[:, 1:].norm(dim=-1, keepdim=True).clamp_min(1e-12)
    cq = (lab[..., 1:] * qh[:, None]).sum(-1) / pmag.clamp_min(1e-12)
    out['slowN_cos_beam'] = cb[slow]
    out['slowN_cos_q'] = cq[slow & L[:, None]]
    out['p_all_p'] = pmag[prot]
    return {kk: v.float() for kk, v in out.items()}


def load_piece(piece):
    t = torch.load(os.path.join(HERE, 'prep', f'{piece}.pt'), weights_only=False)
    ok = t['true_ok'] & t['v12_ok_s11'] & t['v12_ok_s22']
    nmax = int(os.environ.get('T24_MAXROWS', '0'))
    return {k: (v[ok][:nmax] if nmax else v[ok]) for k, v in t.items()}


def main_eval(piece, tags):
    m = t21c.build(); pdg_tab = m.catalog.pdg
    with torch.no_grad():
        table = m._identity(torch.arange(m.catalog.size))
    t = load_piece(piece)
    models = {}
    for key, tag in tags.items():
        ck = torch.load(os.path.join(HERE, 'arms', f'{tag}.pt'), weights_only=False)
        az = build_model(m, ck['mode'], ck['opts']); az.load_state_dict(ck['state']); az.eval(); models[key] = az
    N = len(t['p_true']); res = {}; lines = {}; t0 = time.time()
    for c0 in range(0, N, CH):
        idx = torch.arange(c0, min(c0 + CH, N))
        bt, enc, Mb = enc_inputs(m, table, t, idx)
        bt = {k: (v[:, :Mb] if (v.dim() >= 2 and v.shape[1] == t['slot_mask'].shape[1] and k not in ('P', 'basis', 'beam', 'initial_p4', 'initial_mask', 'initial_species_id', 'initial_properties', 'initial_masses')) else v) for k, v in bt.items()}
        mask = bt['slot_mask']
        gen = torch.Generator().manual_seed(5000 + c0)
        var = {'truth': bt['p_true'], 'V12_s11': bt['p_v12_s11'], 'V12_s22': bt['p_v12_s22']}
        with torch.no_grad():
            if 'A' in models:
                for sd in (11, 22):
                    var[f'A_s{sd}'], st = models['A'].sample(enc, bt[f'p_v12_s{sd}'], mask, gen)
                    lines[f'A_s{sd}'] = lines.get(f'A_s{sd}', 0) + int(st['line'].sum())
                var['A_or'], _ = models['A'].sample(enc, bt['p_true'], mask, gen)
                for sd in (11, 22):
                    var[f'Asnap_s{sd}'], _ = models['A'].sample(enc, bt[f'p_v12_s{sd}'], mask, gen, p_init=bt[f'p_v12_s{sd}'], keep_smooth=True)
            if 'A0' in models:
                var['A0_s11'], _ = models['A0'].sample(enc, bt['p_v12_s11'], mask, gen)
            if 'B' in models:
                cur = bt['p_v12_s11']
                for k in (1, 2, 4):
                    cur, st = models['B'].sample(enc, cur, mask, gen, p_init=cur, sweeps=1 if k == 1 else (1 if k == 2 else 2))
                    var[f'B_s11_{k}'] = cur
                var['Bsnap_s11'], _ = models['B'].sample(enc, bt['p_v12_s11'], mask, gen, p_init=bt['p_v12_s11'], sweeps=1, keep_smooth=True)
                var['B_s22_2'], _ = models['B'].sample(enc, bt['p_v12_s22'], mask, gen, p_init=bt['p_v12_s22'], sweeps=2)
        for name, p in var.items():
            o = observables(p, bt, pdg_tab)
            fin = torch.isfinite(p.masked_fill(~mask[..., None], 0)).all((1, 2))
            closure = (p.masked_fill(~mask[..., None], 0).sum(1) - bt['p_true'].masked_fill(~mask[..., None], 0).sum(1)).abs().amax(1)
            o['_nonfinite'] = (~fin).sum().reshape(1).float(); o['_closure_max'] = closure.max().reshape(1).float()
            for kk, v in o.items():
                res.setdefault(name, {}).setdefault(kk, []).append(v)
        print(piece, c0, round(time.time() - t0, 1), flush=True)
    res = {n: {k: torch.cat(v) for k, v in d.items()} for n, d in res.items()}
    os.makedirs(os.path.join(HERE, 'results', os.environ.get('T24_EVALDIR', 'eval')), exist_ok=True)
    torch.save(dict(obs=res, lines=lines, rows=N, seconds=time.time() - t0), os.path.join(HERE, 'results', os.environ.get('T24_EVALDIR', 'eval'), f'{piece}.pt'))


def main_diag(piece, tag):
    m = t21c.build(); pdg_tab = m.catalog.pdg
    with torch.no_grad():
        table = m._identity(torch.arange(m.catalog.size))
    t = load_piece(piece)
    ck = torch.load(os.path.join(HERE, 'arms', f'{tag}.pt'), weights_only=False)
    az = build_model(m, ck['mode'], ck['opts']); az.load_state_dict(ck['state']); az.eval()
    agg = {}; N = len(t['p_true']); nll_sum = 0.0
    for c0 in range(0, N, CH):
        idx = torch.arange(c0, min(c0 + CH, N))
        bt, enc, Mb = enc_inputs(m, table, t, idx)
        mask = bt['slot_mask'][:, :Mb]; p = bt['p_true'][:, :Mb]
        pdg = pdg_tab[bt['classes'][:, :Mb].long()].masked_fill(~mask, 0)
        n = mask.sum(1); dep = (n - 1).clamp_min(0)
        with torch.no_grad():
            tot, terms = az.nll(enc, p, mask, return_terms=True)
        nll_sum += float(tot.sum())
        for j, rows, g, tt in terms:
            if 'den' not in tt:
                continue
            I = max(j, 1)
            prior = torch.exp(tt['den'] - torch.logsumexp(tt['den'], 1, keepdim=True))[:, 1:]
            post = torch.exp(tt['num'] - torch.logsumexp(tt['num'], 1, keepdim=True))[:, 1:]
            mu_w = torch.softmax(tt['la'] + tt['logZ'], -1)
            mu_eff = (mu_w * tt['mu']).sum(-1)
            e_idx = torch.nonzero(g['valid'])
            for (bi, e) in e_idx.tolist():
                rr = int(rows[bi]); i = e if e < I else e - I; kk = j if e < I else int(dep[rr])
                sig = tuple(sorted((int(pdg[rr, i]), int(pdg[rr, kk]))))
                a = agg.setdefault(sig, [0, 0.0, 0.0, 0.0, 0.0])
                a[0] += 1; a[1] += float(prior[bi, e]); a[2] += float(post[bi, e]); a[3] += float(prior[bi, e]) * float(mu_eff[bi, e]); a[4] += float(prior[bi, e] > 0.05)
    os.makedirs(os.path.join(HERE, 'results', 'diag'), exist_ok=True)
    torch.save(dict(agg=agg, nll=nll_sum, rows=N, s=float(az.s_now)), os.path.join(HERE, 'results', 'diag', f'{tag}_{piece}.pt'))
    print('diag', piece, tag, len(agg), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == 'diag':
        main_diag(sys.argv[2], sys.argv[3])
    else:
        tags = {}
        for k, v in zip(('A', 'A0', 'B'), sys.argv[2:5]):
            if v != '-':
                tags[k] = v
        main_eval(sys.argv[1], tags)
