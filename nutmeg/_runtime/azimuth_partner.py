"""Test 24: azimuth model with an agnostic partner (pair-line) mixture for the BRC chart (2026-10-26).

For split j (slot j emitted from R_j; j <= n-2), the conditional density of its azimuth phi_j is

  p(phi_j | .) = [ e^{l0} vM_mix(phi_j) + sum_e e^{l_e} sum_a w_ea k_a(m_e(phi_j)) |dm_e/dphi_j| / 2 ]
                 / [ e^{l0} + sum_e e^{l_e} sum_a w_ea Z_ea ]

over partner entries e = (i, k): i < j any earlier slot, k = j (always) or k = the dependent (only at the last split).
m_e(phi)^2 = C_e - B_e cos(phi - phi*_e) (exact; see t24.py), window [m_lo, m_hi]; k_a = logistic atoms of width s
(annealed to 1e-4 GeV) at LEARNED locations mu_ea = f(signature_i, signature_k) (identity embeddings only), weights
w_ea and channel logits l_e from the network (context, prefix, block, window geometry); Z_ea = in-window atom mass.
This is an exactly normalized density on the circle (each atom integrates to 2 Z over the two branches). No species
rules: every pair of slots is a candidate; the model must learn which carry lines and stay at e^{l0} otherwise.

Modes: 'A'  fully autoregressive (prefix + full block; backward GRU over block-only features of later splits)
       'A0' as A without partner channels (smooth von Mises mixture only) -- ablation
       'B'  single-site conditional p(phi_j | phi_{-j}, block) for Gibbs refinement (backward GRU also sees phi_{>j})
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nutmeg._runtime._brc import full_event_cm_brc as brc
from nutmeg._runtime._brc.full_event_cm_brc_stage_a import BRCEncoder
import pair_line_density as pld

TWO_PI = 2 * math.pi
N_BLK = 6     # per-split block features: log p*, log E*, log M_j, cos th, is_last, is_first
N_PRE = 5     # prefix features: ref cos, ref sin (scaled), log ref rho, prev phi cos, prev phi sin
N_CH = 8      # channel geometry features


def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def mlp(i, h, o):
    return nn.Sequential(nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o))


def log_vm_mix(phi, logit, mu, kappa):
    lw = torch.log_softmax(logit, -1)
    return torch.logsumexp(lw + kappa * torch.cos(phi[..., None] - mu) - math.log(TWO_PI)
                           - torch.log(torch.special.i0e(kappa)) - kappa, -1)


# ------------------------------------------------------------------------------------------------- geometry
def block_quantities(p, mask):
    """Azimuth-invariant per-split quantities of a configuration (CM chart frame): M_j, E*_j, p*_j, cos th_j and the
    azimuth phi_j (all [B, M]; split j <= n-2 only, finite defaults elsewhere); also the split frames."""
    from t24 import split_frames
    R, Mj, L, Bas = split_frames(p, mask)
    B, M = mask.shape
    n = mask.sum(1)
    act = torch.arange(M, device=p.device)[None] <= (n - 2)[:, None]
    eye4 = torch.eye(4, dtype=p.dtype, device=p.device).expand_as(L)
    eye3 = torch.eye(3, dtype=p.dtype, device=p.device).expand_as(Bas)
    L = torch.where(act[..., None, None], torch.nan_to_num(L), eye4)
    Bas = torch.where(act[..., None, None], torch.nan_to_num(Bas), eye3)
    Mj = torch.where(act, Mj, torch.ones_like(Mj))
    unit = torch.zeros_like(R); unit[..., 0] = 1
    R = torch.where(act[..., None], R, unit)
    own = torch.einsum('bjxy,bjy->bjx', L, p)                      # slot j in R_j's rest frame
    v = torch.einsum('bjyx,bjy->bjx', Bas, own[..., 1:])
    ps = v.norm(dim=-1).clamp_min(1e-300)
    nrm = v / ps[..., None]
    one = torch.ones_like(Mj)
    return dict(R=R, Mj=Mj, L=L, Bas=Bas, act=act, Es=torch.where(act, own[..., 0], one), ps=torch.where(act, ps, one),
                cth=torch.where(act, nrm[..., 2].clamp(-1, 1), 0 * one), phi=torch.where(act, torch.atan2(nrm[..., 1], nrm[..., 0]), 0 * one))


def partner_entries(Pp_v, Ei, msq_i, valid_i, Es, ps, cth, Mj, m2k_dep, last):
    """Partner window geometry for ONE split per row. Pp_v [B, I, 3] earlier momenta in R_j's BRC basis, Ei [B, I]
    their R_j-frame energies, msq_i [B, I], valid_i [B, I]; split scalars [B]; last [B] (dependent channel active).
    Returns dict of [B, 2I] (first I: k = j, next I: k = dependent)."""
    sth = (1 - cth.square()).clamp_min(0).sqrt()
    rho = Pp_v[..., :2].norm(dim=-1)
    phis = torch.atan2(Pp_v[..., 1], Pp_v[..., 0])
    m2j = (Es.square() - ps.square()).clamp_min(0)
    Ed = Mj - Es
    Bw = 2 * ps[:, None] * sth[:, None] * rho
    C1 = msq_i + m2j[:, None] + 2 * Ei * Es[:, None] - 2 * ps[:, None] * Pp_v[..., 2] * cth[:, None]
    C2 = msq_i + m2k_dep[:, None] + 2 * Ei * Ed[:, None] + 2 * ps[:, None] * Pp_v[..., 2] * cth[:, None]
    ok = valid_i & (Bw > 1e-12)
    return dict(C=torch.cat((C1, C2), 1), Bw=torch.cat((Bw, Bw), 1), phis=torch.cat((phis, phis + math.pi), 1),
                valid=torch.cat((ok, ok & last[:, None]), 1), isdep=torch.cat((torch.zeros_like(ok), torch.ones_like(ok)), 1))


def channel_features(g, ref_phi):
    lo = (g['C'] - g['Bw']).clamp_min(0).sqrt()
    hi = (g['C'] + g['Bw']).clamp_min(0).sqrt()
    d = g['phis'] - ref_phi[..., None]
    return torch.stack((torch.log(g['Bw'].clamp_min(1e-12)), lo, hi, torch.log((hi - lo).clamp_min(1e-9)),
                        torch.cos(d), torch.sin(d), g['isdep'].to(lo), torch.log(g['C'].clamp_min(1e-9))), -1), lo, hi


# ---------------------------------------------------------------------------------------------------- model
class AzimuthPartner(nn.Module):
    def __init__(self, context_width, capacity, n_modes, *, mode='A', width=64, gru=192, hidden=256, vm=12, atoms=4,
                 enc_layers=1, s_start=0.08, s_end=1e-4):
        super().__init__()
        self.mode, self.vm, self.atoms = mode, vm, atoms
        self.partners = mode in ('A', 'B')
        self.encoder = BRCEncoder(context_width, capacity, n_modes, width=width, layers=enc_layers)
        self.fwd = nn.GRU(width + N_BLK + N_PRE, gru, batch_first=True)
        self.bwd = nn.GRU(width + N_BLK + (2 if mode == 'B' else 0), gru, batch_first=True)
        hd = 2 * gru + width
        self.head_vm = mlp(hd, hidden, vm * 8)
        self.att_q = nn.Linear(hd, width)
        self.att_k = nn.Linear(width + N_CH, width)
        self.sig = nn.Linear(context_width, width)
        if self.partners:
            self.ch_h = nn.Linear(hd, hidden)
            self.ch_i = nn.Linear(width, hidden, bias=False)
            self.ch_k = nn.Linear(width, hidden, bias=False)
            self.ch_g = nn.Linear(N_CH, hidden, bias=False)
            self.ch_out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, 1 + atoms))
            self.loc = mlp(2 * width, hidden, atoms)
            self.l0 = mlp(hd, hidden, 1)
            with torch.no_grad():   # atoms start spread over 0.1..1.5 GeV, channels start nearly off
                self.loc[-1].weight.mul_(0.01)
                self.loc[-1].bias.copy_(torch.log(torch.expm1(torch.linspace(0.1, 1.5, atoms))))
                self.ch_out[-1].bias[0] = -4.0
        self.s_start, self.s_end = s_start, s_end
        self.register_buffer('s_now', torch.tensor(s_start, dtype=torch.float64))

    # -------------------------------------------------------------------------------- shared per-split terms
    def _vm_params(self, hcat, ref_phi, ref_w, pool):
        o = self.head_vm(hcat).unflatten(-1, (self.vm, 8))
        logit, kraw, c = o[..., 0], o[..., 1], o[..., 2:]
        e1 = torch.stack((ref_w * torch.cos(ref_phi), ref_w * torch.sin(ref_phi)), -1)[..., None, :]
        e2 = pool[..., None, :]
        re = c[..., 0] * e1[..., 0] - c[..., 1] * e1[..., 1] + c[..., 2] * e2[..., 0] - c[..., 3] * e2[..., 1] + c[..., 4]
        im = c[..., 0] * e1[..., 1] + c[..., 1] * e1[..., 0] + c[..., 2] * e2[..., 1] + c[..., 3] * e2[..., 0] + c[..., 5]
        mu = torch.atan2(im, re)
        kappa = (F.softplus(kraw) + 0.05).clamp_max(3000.0)
        return logit, mu, kappa

    def _pool(self, hcat, chf, sig_i, valid):
        """Attention-pooled unit complex direction of earlier partners (k = j entries)."""
        I = sig_i.shape[-2]
        q = self.att_q(hcat)
        k = self.att_k(torch.cat((sig_i, chf[..., :I, :]), -1))
        a = (k * q[..., None, :]).sum(-1) / math.sqrt(q.shape[-1])
        a = a.masked_fill(~valid[..., :I], -1e9)
        w = torch.softmax(a, -1) * valid[..., :I].any(-1, keepdim=True)
        cs = torch.stack((chf[..., :I, 4], chf[..., :I, 5]), -1)    # relative to ref; rotate back below
        return (w[..., None] * cs).sum(-2)

    def _terms(self, hcat, ref_phi, ref_w, chf, lo, hi, g, sig_i, sig_k, phi=None):
        """Numerator/normalizer terms for one split per row. hcat [B, hd]; channel tensors [B, E]. phi [B] or None.
        Returns dict with smooth params, channel logits, atom params, and (if phi) log p."""
        pool_rel = self._pool(hcat, chf, sig_i, g['valid'])
        c, s_ = torch.cos(ref_phi), torch.sin(ref_phi)
        pool = torch.stack((pool_rel[..., 0] * c - pool_rel[..., 1] * s_, pool_rel[..., 0] * s_ + pool_rel[..., 1] * c), -1)
        vl, vmu, vk = self._vm_params(hcat, ref_phi, ref_w, pool)
        out = dict(vl=vl, vmu=vmu, vk=vk)
        if not self.partners:
            if phi is not None:
                out['logp'] = log_vm_mix(phi, vl, vmu, vk)
            return out
        l0 = self.l0(hcat)[..., 0]
        z = self.ch_h(hcat)[:, None] + self.ch_i(sig_i.repeat(1, 2, 1)) + self.ch_k(sig_k) + self.ch_g(chf)
        o = self.ch_out(z)
        lc = o[..., 0].double().masked_fill(~g['valid'], -math.inf)
        la = torch.log_softmax(o[..., 1:].double(), -1)
        sym = torch.cat((sig_i.repeat(1, 2, 1) + sig_k, sig_i.repeat(1, 2, 1) * sig_k), -1)
        mu = F.softplus(self.loc(sym).double())
        s = self.s_now.to(mu).expand_as(mu)
        _, logZ = pld.component_terms(None, mu, s, lo.double(), hi.double())
        norm_e = lc + torch.logsumexp(la + logZ, -1)
        norm_e = torch.where(g['valid'], norm_e, torch.full_like(norm_e, -math.inf))
        out.update(l0=l0.double(), lc=lc, la=la, mu=mu, s=s, logZ=logZ, norm_e=norm_e)
        if phi is not None:
            d = phi.double()[:, None] - g['phis'].double()
            m2 = (g['C'].double() - g['Bw'].double() * torch.cos(d)).clamp_min(1e-30)
            m = m2.sqrt()
            log_k = pld.logistic_log_kernel(m[..., None], mu, s)
            jac = torch.log((g['Bw'].double() * torch.sin(d).abs()).clamp_min(1e-300)) - torch.log(2 * m) - math.log(2)
            num_e = lc + torch.logsumexp(la + log_k, -1) + jac
            num_e = torch.where(g['valid'], num_e, torch.full_like(num_e, -math.inf))
            num0 = out['l0'] + log_vm_mix(phi, vl, vmu, vk).double()
            num = torch.cat((num0[:, None], num_e), 1)
            den = torch.cat((out['l0'][:, None], norm_e), 1)
            out['logp'] = torch.logsumexp(num, 1) - torch.logsumexp(den, 1)
            out['num'] = num; out['den'] = den
        return out

    # ----------------------------------------------------------------------------------------- training
    def split_inputs(self, enc, p, mask, phi_override=None):
        """Teacher-forcing features for every split from a full configuration p (CM chart frame)."""
        tokens, s = self.encoder(*enc)
        sig = self.sig(enc[0])
        B, M = mask.shape
        n = mask.sum(1)
        q = block_quantities(p, mask)
        Mj, Es, ps, cth, phi = q['Mj'], q['Es'], q['ps'], q['cth'], q['phi']
        jj = torch.arange(M, device=p.device)
        split = (jj[None] <= (n - 2)[:, None])
        blk = torch.stack((torch.log(ps.clamp_min(1e-9)), torch.log(Es.clamp_min(1e-9)), torch.log(Mj.clamp_min(1e-9)), cth,
                           (jj[None] == (n - 2)[:, None]).to(p), (jj[None] == 0).expand(B, -1).to(p)), -1).float()
        Ptot = p.masked_fill(~mask[..., None], 0).sum(1)
        Pr = torch.einsum('bjxy,by->bjx', q['L'], Ptot)
        vr = torch.einsum('bjyx,bjy->bjx', q['Bas'], Pr[..., 1:])
        ref_phi = torch.atan2(vr[..., 1], vr[..., 0])
        ref_rho = vr[..., :2].norm(dim=-1)
        ref_w = torch.tanh(ref_rho / 0.05)
        prev = torch.cat((torch.zeros_like(phi[:, :1]), phi[:, :-1]), 1)
        pre = torch.stack((ref_w * torch.cos(ref_phi), ref_w * torch.sin(ref_phi), torch.log(ref_rho + 1e-6),
                           torch.where(jj[None] > 0, torch.cos(prev), 0), torch.where(jj[None] > 0, torch.sin(prev), 0)), -1).float()
        h, _ = self.fwd(torch.cat((tokens, blk, pre), -1))
        bin_ = [tokens, blk]
        if self.mode == 'B':
            bin_.append(torch.stack((torch.cos(phi), torch.sin(phi)), -1).float() * split[..., None])
        g_next = self._backward(torch.cat(bin_, -1), n)
        hcat = torch.cat((h, g_next, s[:, None].expand(-1, M, -1)), -1)
        return dict(tokens=tokens, sig=sig, q=q, split=split, hcat=hcat, ref_phi=ref_phi, ref_w=ref_w, phi=phi, n=n)

    def _backward(self, x, n):
        """Summary of splits j+1 .. n-2 for every j (zero at the last split)."""
        B, M, _ = x.shape
        ns = (n - 1).clamp_min(0)
        t = torch.arange(M, device=x.device)[None].expand(B, -1)
        rev = torch.where(t < ns[:, None], ns[:, None] - 1 - t, t)
        out, _ = self.bwd(torch.gather(x, 1, rev[..., None].expand(-1, -1, x.shape[-1])))
        back = torch.gather(out, 1, rev[..., None].expand(-1, -1, out.shape[-1]))  # summary of splits j .. n-2
        nxt = torch.cat((back[:, 1:], torch.zeros_like(back[:, :1])), 1)
        return nxt * (t + 1 < ns[:, None])[..., None]

    def nll(self, enc, p, mask, return_terms=False):
        f = self.split_inputs(enc, p, mask)
        B, M = mask.shape
        q, n = f['q'], f['n']
        msq = mdot(p, p).clamp_min(0)
        dep = (n - 1).clamp_min(0)
        r = torch.arange(B, device=p.device)
        m2dep = msq[r, dep]
        Pall = torch.einsum('bjxy,biy->bjix', q['L'], p)
        Vall = torch.einsum('bjyx,bjiy->bjix', q['Bas'], Pall[..., 1:])
        ii = torch.arange(M, device=p.device)
        total = p.new_zeros(B)
        terms = []
        for j in range(int((n - 1).max())):
            act = f['split'][:, j]
            if not act.any():
                continue
            rows = torch.nonzero(act).flatten()
            I = max(j, 1)
            valid_i = (ii[None, :I] < j) & mask[rows, :I]
            g = partner_entries(Vall[rows, j, :I], Pall[rows, j, :I, 0], msq[rows, :I], valid_i, q['Es'][rows, j], q['ps'][rows, j],
                                q['cth'][rows, j], q['Mj'][rows, j], m2dep[rows], (n[rows] - 2) == j)
            chf, lo, hi = channel_features(g, f['ref_phi'][rows, j])
            sig_i = f['sig'][rows, :I]
            sig_k = torch.cat((f['sig'][rows, j:j + 1].expand(-1, I, -1), f['sig'][rows, dep[rows]][:, None].expand(-1, I, -1)), 1)
            t = self._terms(f['hcat'][rows, j], f['ref_phi'][rows, j].float(), f['ref_w'][rows, j].float(), chf.float(), lo, hi, g,
                            sig_i, sig_k, phi=q['phi'][rows, j])
            total = total.index_add(0, rows, -t['logp'].double())
            if return_terms:
                terms.append((j, rows, g, t))
        return (total, terms) if return_terms else total

    # ----------------------------------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(self, enc, p_block, mask, generator=None, p_init=None, sweeps=1, keep_smooth=False):
        """Mode A/A0: ancestral draw of every azimuth given the block of p_block. Mode B: `sweeps` Gibbs sweeps in
        cascade order starting from p_init (single-site conditionals). keep_smooth (with p_init): 'snap' refinement --
        the channel is drawn from the conditional, but when the smooth channel is drawn the incoming azimuth coordinate
        is kept (only partner-line draws move phi_j). Returns new CM configurations and line stats."""
        tokens, s = self.encoder(*enc)
        sig = self.sig(enc[0])
        B, M = mask.shape
        n = mask.sum(1)
        dep = (n - 1).clamp_min(0)
        r = torch.arange(B, device=mask.device)
        q = block_quantities(p_block, mask)
        Mj, Es, ps, cth = q['Mj'], q['Es'], q['ps'], q['cth']
        Ptot = p_block.masked_fill(~mask[..., None], 0).sum(1)
        msq_blk = mdot(p_block, p_block).clamp_min(0)
        jj = torch.arange(M, device=mask.device)
        split = (jj[None] <= (n - 2)[:, None])
        blk = torch.stack((torch.log(ps.clamp_min(1e-9)), torch.log(Es.clamp_min(1e-9)), torch.log(Mj.clamp_min(1e-9)), cth,
                           (jj[None] == (n - 2)[:, None]).to(Mj), (jj[None] == 0).expand(B, -1).to(Mj)), -1).float()
        phi_cur = block_quantities(p_init, mask)['phi'] if p_init is not None else torch.zeros_like(Mj)
        stats = dict(line=torch.zeros(B, M, dtype=torch.bool))
        n_sweeps = sweeps if self.mode == 'B' else 1
        p = p_block.clone()
        for sw in range(n_sweeps):
            bin_ = [tokens, blk]
            if self.mode == 'B':
                bin_.append(torch.stack((torch.cos(phi_cur), torch.sin(phi_cur)), -1).float() * split[..., None])
            g_next = self._backward(torch.cat(bin_, -1), n)
            p = torch.zeros_like(p_block)
            R = Ptot.clone()
            hstate = None
            prev = torch.zeros(B, dtype=Mj.dtype)
            for j in range(max(int((n - 1).max()), 0)):
                act = split[:, j]
                unit = torch.zeros_like(R); unit[:, 0] = 1
                Ru = torch.where(act[:, None], R, unit)
                Lj = brc.inverse_boost_matrix(Ru, Mj[:, j])
                Bj = brc.frame(Ru, Mj[:, j])
                Pr = torch.einsum('bxy,by->bx', Lj, Ptot)
                vr = torch.einsum('byx,by->bx', Bj, Pr[:, 1:])
                ref_phi = torch.atan2(vr[:, 1], vr[:, 0]); ref_rho = vr[:, :2].norm(dim=-1); ref_w = torch.tanh(ref_rho / 0.05)
                pre = torch.stack((ref_w * torch.cos(ref_phi), ref_w * torch.sin(ref_phi), torch.log(ref_rho + 1e-6),
                                   torch.cos(prev) * (j > 0), torch.sin(prev) * (j > 0)), -1).float()
                x = torch.cat((tokens[:, j], blk[:, j], pre), -1)[:, None]
                h, hstate = self.fwd(x, hstate)
                hcat = torch.cat((h[:, 0], g_next[:, j], s), -1)
                I = max(j, 1)
                Pi = torch.einsum('bxy,biy->bix', Lj, p[:, :I])
                Vi = torch.einsum('byx,biy->bix', Bj, Pi[..., 1:])
                valid_i = (jj[None, :I] < j) & mask[:, :I] & act[:, None]
                g = partner_entries(Vi, Pi[..., 0], msq_blk[:, :I], valid_i, Es[:, j], ps[:, j], cth[:, j], Mj[:, j],
                                    msq_blk[r, dep], (n - 2) == j)
                chf, lo, hi = channel_features(g, ref_phi)
                sig_k = torch.cat((sig[:, j:j + 1].expand(-1, I, -1), sig[r, dep][:, None].expand(-1, I, -1)), 1)
                t = self._terms(hcat, ref_phi.float(), ref_w.float(), chf.float(), lo, hi, g, sig[:, :I], sig_k)
                phi_new = self._draw(t, g, lo, hi, generator)
                if self.partners:
                    stats['line'][:, j] = t['picked'] > 0
                if keep_smooth and self.partners:
                    phi_new = torch.where(t['picked'] > 0, phi_new, phi_cur[:, j])
                phi_new = torch.where(act, phi_new, phi_cur[:, j])
                # emit slot j
                st = (1 - cth[:, j].square()).clamp_min(0).sqrt()
                nv = torch.stack((st * torch.cos(phi_new), st * torch.sin(phi_new), cth[:, j]), -1)
                rest = torch.cat((Es[:, j, None], ps[:, j, None] * torch.einsum('bij,bj->bi', Bj, nv)), -1)
                pj = torch.einsum('bij,bj->bi', brc.boost_matrix(Ru, Mj[:, j]), rest)
                p[:, j] = torch.where(act[:, None], pj, p[:, j])
                R = torch.where(act[:, None], R - pj, R)
                phi_cur[:, j] = phi_new
                prev = phi_new
            p[r, dep] = torch.where((n >= 2)[:, None], R, Ptot)
            p = p.masked_fill(~mask[..., None], 0)
        return p, stats

    def _draw(self, t, g, lo, hi, generator):
        B = t['vl'].shape[0]
        comp = torch.multinomial(torch.softmax(t['vl'].double(), -1), 1, generator=generator)[:, 0]
        mu = t['vmu'][torch.arange(B), comp].double(); k = t['vk'][torch.arange(B), comp].double()
        phi = torch.distributions.VonMises(mu, k).sample() if generator is None else _vm_sample(mu, k, generator)
        t['picked'] = torch.zeros(B, dtype=torch.long)
        if not self.partners:
            return phi
        E = g['C'].shape[1]
        logits = torch.cat((t['l0'][:, None], (t['lc'][..., None] + t['la'] + t['logZ']).reshape(B, -1)), 1)
        logits = torch.where(torch.isfinite(logits), logits, torch.full_like(logits, -1e300))
        pick = torch.multinomial(torch.softmax(logits, -1), 1, generator=generator)[:, 0]
        line = pick > 0
        e = ((pick - 1).clamp_min(0) // self.atoms).clamp_max(E - 1)
        a = (pick - 1).clamp_min(0) % self.atoms
        rr = torch.arange(B)
        mline = pld.truncated_logistic_sample(t['mu'][rr, e, a], t['s'][rr, e, a], lo[rr, e].double(), hi[rr, e].double(), generator)
        cosd = ((g['C'][rr, e] - mline.square()) / g['Bw'][rr, e].clamp_min(1e-300)).clamp(-1, 1)
        sign = torch.where(torch.rand(B, generator=generator, dtype=torch.float64) < 0.5, -1.0, 1.0)
        phi_line = g['phis'][rr, e] + sign * torch.arccos(cosd)
        t['picked'] = torch.where(line, pick, torch.zeros_like(pick))
        out = torch.where(line, phi_line, phi)
        return torch.remainder(out + math.pi, TWO_PI) - math.pi


def _vm_sample(mu, kappa, generator):
    """Best-Fisher von Mises rejection sampler with an explicit generator (vectorized; float64)."""
    out = torch.empty_like(mu)
    todo = torch.ones_like(mu, dtype=torch.bool)
    tau = 1 + (1 + 4 * kappa.square()).sqrt()
    rho = (tau - (2 * tau).sqrt()) / (2 * kappa)
    rr = (1 + rho.square()) / (2 * rho)
    for _ in range(200):
        if not todo.any():
            break
        u1, u2, u3 = (torch.rand(mu.shape, generator=generator, dtype=mu.dtype) for _ in range(3))
        z = torch.cos(math.pi * u1)
        f = (1 + rr * z) / (rr + z)
        c = kappa * (rr - f)
        acc = (c * (2 - c) - u2 > 0) | (torch.log(c / u2) + 1 - c >= 0)
        th = torch.sign(u3 - 0.5) * torch.arccos(f.clamp(-1, 1))
        new = todo & acc
        out = torch.where(new, th, out)
        todo = todo & ~acc
    out = torch.where(todo, torch.zeros_like(out), out)
    return torch.remainder(out + mu + math.pi, TWO_PI) - math.pi
