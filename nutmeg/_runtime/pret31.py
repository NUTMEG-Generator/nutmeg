"""Test 31 (2026-10-27): copy of Test 30's pret30.py + CLUSTER-PARTNER channels (switch clusters=True; identical otherwise).
  clusters=True: at every split j >= 2 the channel set gains {cluster C} for the prefix-only cluster candidates of
      geom31 (rule 'online' | 'onlineX' | 'dendro' | 'dendroX'); emitting j as partner of C is PRE with P_C, M_C; head
      variable xi = m(C u j) - sum of constituent masses on the pair coarse-to-fine head (shared with partners); own input
      layer pair_in_cl (cluster features geom31.cluster_features, member-mean species embedding). Channel layout per
      split: [plain | partners i<j | (tail) swaps i<a | (tail) composite | clusters]. clusters=False reproduces pret30
      bitwise (cluster modules are created after every pret30 module, so pret30's initialisation is unchanged too).
Test 30 docstring: copy of Test 29's pret29.py with three switches (identical otherwise):
  z_mode='mol_dep_c2f': v3's z MoL (warm) on every non-dependent recoil mass, the coarse-to-fine head only at the
      variable dependent's split (Test 26 'Hdep'); z_mode='c2f_all' = Test 29.
  c2f_v2=True: Test 26 v2 window-edge fix (overlap offset + edge features) in EVERY coarse-to-fine head (dependent xi,
      pair / composite Q).
  phi_flow=True: the plain azimuth is a conditional circular rational-quadratic spline flow (flow30) instead of vM12.

Test 29 docstring:
per-particle autoregressive BRC generator with PRE-T partner channels and coarse-to-fine heads.

One GRU over the BRC splits (warm-started from the v3 Stage A: encoder, step/role embeddings, GRU, plain c MoL; the
GRU input gains 4 zero-initialised columns so the warm start is exact). Per split j the emission p_j is drawn from an
exact local mixture over channels {plain} U {partner i < j} (PRE, test28 DESIGN 2.2), plus at the 3-body tail of rows
with a fixed-mass dependent {swap(i), i < a} U {composite} (PRE-T, DESIGN 2.3). Every channel is a complete normalised
density in its own chart, converted to the split's common measure with an analytic Jacobian (geom29), so
    log p(event) = sum_j log sum_c pi_c(prefix) g_c(p_j | prefix)            (tail: one 5-dof term at split a).
GRU inputs are functions of the realised prefix only (never of the latent channel), which keeps the marginalisation
exact. Heads:
  plain    : xi = M_{j+1} - A_{j+1} ~ coarse-to-fine (c2f29.C2FHead, grid [-40, 10] GeV); c ~ v3 MoL (t-code, warm);
             phi ~ von Mises mixture with beam-rotation-equivariant means (test24 style: total-momentum reference and
             an attention pool of earlier particles' transverse directions).
  partner  : shared pair trunk h(g_j, species emb of i and j, prefix/window geometry) ->
             pointer logit; Q = m_ij - m_i - m_j ~ coarse-to-fine (grid [0, 10] GeV); logit y_E ~ MoL; psi ~ vM mixture.
  tail     : swap(i) re-uses the pair trunk/heads (swap flag) for b, then a direction head for a in R' -> a + dep;
             composite: Q_C ~ the pair coarse-to-fine (comp flag), C and decay directions ~ direction heads.
No species rules, line lists, anchors, offsets or floors: physics only fixes which coordinates are invariant masses.
partners=False is the CONTROL: identical plain heads and trunk, no partner/tail channels.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from nutmeg._runtime._brc.full_event_cm_brc_stage_a import BRCEncoder
from nutmeg._runtime._brc.full_event_cm_invariants_first import _mlp, fourier, mol_log_prob, mol_sample, mol_split
import geom29 as G
import geom31 as G31
import pdc29 as pdc
from pdc29 import brc, direction_from_mercator, mercator_from_direction
from c2f30 import C2FHead, eps_to_z
import flow30

TWO_PI = 2 * math.pi
N_EXTRA = 4


def log_vm_mix(phi, logit, mu, kappa):
    lw = torch.log_softmax(logit, -1)
    return torch.logsumexp(lw + kappa * torch.cos(phi[..., None] - mu) - math.log(TWO_PI)
                           - torch.log(torch.special.i0e(kappa)) - kappa, -1)


def vm_sample(mu, kappa, generator):
    """Best-Fisher von Mises rejection sampler (float64); returns (draw, exhausted mask)."""
    out = torch.zeros_like(mu)
    todo = torch.ones_like(mu, dtype=torch.bool)
    tau = 1 + (1 + 4 * kappa.square()).sqrt()
    rho = (tau - (2 * tau).sqrt()) / (2 * kappa)
    rr = (1 + rho.square()) / (2 * rho)
    for _ in range(200):
        if not bool(todo.any()):
            break
        u1, u2, u3 = (torch.rand(mu.shape, generator=generator, dtype=mu.dtype, device=mu.device) for _ in range(3))
        z = torch.cos(math.pi * u1)
        f = (1 + rr * z) / (rr + z)
        c = kappa * (rr - f)
        acc = (c * (2 - c) - u2 > 0) | (torch.log(c / u2) + 1 - c >= 0)
        th = torch.sign(u3 - 0.5) * torch.arccos(f.clamp(-1, 1))
        new = todo & acc
        out = torch.where(new, th, out)
        todo = todo & ~acc
    return torch.remainder(out + mu + math.pi, TWO_PI) - math.pi, todo


def vm_mix_sample(logit, mu, kappa, generator):
    k = torch.multinomial(torch.softmax(logit.double(), -1), 1, generator=generator)[:, 0]
    r = torch.arange(len(k), device=k.device)
    return vm_sample(mu[r, k].double(), kappa[r, k].double(), generator)


def equivariant_vm(o, e1, e2=None):
    """o [..., K, 8] -> (logit, mu, kappa); means are complex-linear in the reference directions e1, e2 [..., 2]."""
    logit, kraw, c = o[..., 0], o[..., 1], o[..., 2:]
    e1 = e1[..., None, :]
    e2 = torch.zeros_like(e1) if e2 is None else e2[..., None, :]
    re = c[..., 0] * e1[..., 0] - c[..., 1] * e1[..., 1] + c[..., 2] * e2[..., 0] - c[..., 3] * e2[..., 1] + c[..., 4]
    im = c[..., 0] * e1[..., 1] + c[..., 1] * e1[..., 0] + c[..., 2] * e2[..., 1] + c[..., 3] * e2[..., 0] + c[..., 5]
    return logit, torch.atan2(im, re), (F.softplus(kraw) + 0.05).clamp_max(3000.0)


def free_vm(o):
    logit, kraw, mx, my = o.unbind(-1)
    return logit, torch.atan2(my, mx + 1e-12), (F.softplus(kraw) + 0.05).clamp_max(3000.0)


def ref_vec(phi, rho):
    w = torch.tanh(rho / 0.05)
    return torch.stack((w * torch.cos(phi), w * torch.sin(phi)), -1), w


def qfeat(Q, Qlo, Qhi):
    x, _, fo = G.q_feature(Q)
    rel = ((Q - Qlo) / (Qhi - Qlo).clamp_min(1e-12)).clamp(0, 1)
    return torch.cat((x[..., None], fo, rel[..., None], torch.log((Qhi - Qlo).clamp_min(1e-9))[..., None] / 5), -1)


N_QF = 1 + 2 * G.N_FREQ_Q + 2


class PRET(nn.Module):
    def __init__(self, context_width, capacity, n_modes, *, partners=True, components=64, width=64, hidden=512, gru=128,
                 encoder_layers=1, loc=(0.0, 0.0), scale=(1.0, 1.0), xi_hidden=512, pair_hidden=256, q_hidden=384,
                 vm=12, y_comp=16, psi_comp=8, dir_comp=16, dir_vm=8, ptr_init=0.0, z_mode='mol_dep_c2f', c2f_v2=True,
                 phi_flow=False, flow_bins=16, flow_layers=2, clusters=False, cluster_rule='online', **_):
        super().__init__()
        self.partners = bool(partners)
        assert z_mode in ('mol_dep_c2f', 'c2f_all')
        self.z_mode, self.c2f_v2, self.phi_flow_on = z_mode, bool(c2f_v2), bool(phi_flow)
        self.flow_K, self.flow_L = int(flow_bins), int(flow_layers)
        self.force_plain = False
        self.components, self.vm, self.y_comp, self.psi_comp, self.dir_comp, self.dir_vm = components, vm, y_comp, psi_comp, dir_comp, dir_vm
        self.register_buffer('loc', torch.tensor(loc, dtype=torch.float32))
        self.register_buffer('scale', torch.tensor(scale, dtype=torch.float32))
        # ---- v3 trunk (warm start)
        self.encoder = BRCEncoder(context_width, capacity, n_modes, width=width, layers=encoder_layers)
        self.step = nn.Embedding(capacity, width)
        self.role = nn.Embedding(3, width)
        self.n_in_v3 = 3 * width + 4 + 3
        self.gru = nn.GRU(self.n_in_v3 + N_EXTRA, gru, batch_first=True)
        Fz = 1 + 2 * 6
        self.head_c = _mlp(gru + Fz + 2, hidden, 3 * components)
        self.head_z = _mlp(gru, hidden, 3 * components)          # v3 z MoL (warm loaded)
        # ---- plain heads (both arms)
        self.xi_head = C2FHead(gru, K=32, D=3, s=1e-3, xi_min=-40.0, xi_max=10.0, hidden=xi_hidden,
                               edge_features=self.c2f_v2, overlap_offset=self.c2f_v2)
        self.att_q = nn.Linear(gru, 32)
        self.att_k = nn.Linear(width + 3, 32)
        self.phi_head = _mlp(gru + Fz + 1 + 1, 256, vm * 8)
        with torch.no_grad():
            self.phi_head[-1].weight.mul_(0.1)
        if self.phi_flow_on:
            self.phi_flow = _mlp(gru + Fz + 1 + 1, 256, 6 + flow30.n_params(self.flow_K, self.flow_L))
            with torch.no_grad():
                self.phi_flow[-1].weight.mul_(0.01); self.phi_flow[-1].bias.zero_()
                self.phi_flow[-1].bias[4] = 1.0          # reference angle starts at 0 in the BRC basis
        if self.partners:
            self.sig = nn.Linear(context_width, width)
            self.pair_in = nn.Linear(gru + 3 * width + G.N_G, pair_hidden)
            self.pair_net = nn.Sequential(nn.SiLU(), nn.Linear(pair_hidden, pair_hidden), nn.SiLU())
            self.ptr = nn.Linear(pair_hidden, 1)
            self.ptr0 = _mlp(gru, 128, 1)
            with torch.no_grad():
                for lin in (self.ptr, self.ptr0[-1]):
                    lin.weight.mul_(0.01); lin.bias.fill_(0.0)
                self.ptr0[-1].bias.fill_(ptr_init)
            self.q_head = C2FHead(pair_hidden, K=32, D=3, s=1e-3, xi_min=0.0, xi_max=G.QMAX, hidden=q_hidden,
                                  edge_features=self.c2f_v2, overlap_offset=self.c2f_v2)
            self.y_head = _mlp(pair_hidden + N_QF, 256, 3 * y_comp)
            self.psi_head = _mlp(pair_hidden + N_QF + 1, 256, 4 * psi_comp)
            self.dir_role = nn.Embedding(3, 16)
            self.dir_c = _mlp(pair_hidden + 16 + 2 + 3, 256, 3 * dir_comp)
            self.dir_phi = _mlp(pair_hidden + 16 + 2 + 3 + Fz, 256, dir_vm * 8)
            for head in (self.y_head, self.dir_c):
                with torch.no_grad():
                    k = head[-1].bias.shape[0] // 3
                    head[-1].weight.mul_(0.01); head[-1].bias.zero_()
                    head[-1].bias[k:2 * k] = torch.linspace(-3.0, 3.0, k)
                    head[-1].bias[2 * k:] = math.log(0.5)
        self.clusters = bool(clusters) and self.partners
        self.cluster_rule = cluster_rule
        if self.clusters:
            self.pair_in_cl = nn.Linear(gru + 3 * width + G.N_G + G31.N_CL, pair_hidden)

    @property
    def dt(self):
        return self.step.weight.dtype

    # ------------------------------------------------------------------------------------------------- warm start
    def load_v3(self, ck):
        sd = ck['stage_a']
        own = self.state_dict()
        loaded = []
        for k, v in sd.items():
            if not k.startswith('inner.'):
                continue
            kk = k[len('inner.'):]
            if kk == 'gru.weight_ih_l0':
                w = torch.zeros_like(own[kk]); w[:, :v.shape[1]] = v
                own[kk] = w
            elif kk in own and own[kk].shape == v.shape:
                own[kk] = v.clone()
            else:
                continue
            loaded.append(kk)
        self.load_state_dict(own)
        return loaded

    # --------------------------------------------------------------------------------------------- shared features
    def std_z(self, z):
        return (z - self.loc[0].double()) / self.scale[0].double()

    def std_c(self, c):
        return (c - self.loc[1].double()) / self.scale[1].double()

    def absent(self):
        return float(-self.loc[0] / self.scale[0]), float(-self.loc[1] / self.scale[1])

    def gru_inputs(self, tokens, s, zs, cs, zpres, cpres, frame, ref_w, ref_rho, phirel):
        """v3 inputs (tokens, step, s, previous split's (zs, cs, flags), frame) + 4 extra prefix features."""
        B, M, _ = tokens.shape
        prev = torch.stack((zs, cs, zpres.to(zs), cpres.to(zs)), -1)
        prev = torch.cat((torch.zeros_like(prev[:, :1]), prev[:, :-1]), 1)
        step = self.step(torch.arange(M, device=tokens.device))[None].expand(B, -1, -1)
        pr = torch.stack((torch.cos(phirel), torch.sin(phirel)), -1).to(zs)
        pr = torch.cat((torch.zeros_like(pr[:, :1]), pr[:, :-1]), 1)
        extra = torch.cat((ref_w[..., None].to(zs), (torch.log(ref_rho + 1e-6) / 5)[..., None].to(zs), pr), -1)
        x = torch.cat((tokens + self.role(torch.zeros(B, M, dtype=torch.long, device=tokens.device)), step,
                       s[:, None].expand(-1, M, -1), prev.to(self.dt), frame.to(self.dt)), -1)
        return torch.cat((x, extra.to(self.dt)), -1)

    def c_input(self, g, zs, logY):
        return torch.cat((g, fourier(zs.to(self.dt)), logY.to(self.dt)[..., None], torch.zeros_like(logY).to(self.dt)[..., None]), -1)

    def pool(self, g, tok_i, feats_i, dir_i, valid):
        """Attention-pooled unit transverse direction of earlier particles: g [N, H], tok_i [N, I, W], feats [N, I, 3],
        dir_i [N, I, 2], valid [N, I] -> [N, 2]."""
        q = self.att_q(g)
        k = self.att_k(torch.cat((tok_i, feats_i.to(self.dt)), -1))
        a = (k * q[:, None]).sum(-1) / math.sqrt(q.shape[-1])
        a = a.masked_fill(~valid, -1e9)
        w = torch.softmax(a, -1) * valid.any(-1, keepdim=True)
        return (w[..., None] * dir_i.to(self.dt)).sum(-2)

    def phi_params(self, g, zs, cs, ref, refw, pool):
        o = self.phi_head(torch.cat((g, fourier(zs.to(self.dt)), cs.to(self.dt)[..., None], refw.to(self.dt)[..., None]), -1))
        return equivariant_vm(o.unflatten(-1, (self.vm, 8)), ref.to(self.dt), pool.to(self.dt))

    def flow_raw(self, g, zs, cs, ref, refw, pool):
        o = self.phi_flow(torch.cat((g, fourier(zs.to(self.dt)), cs.to(self.dt)[..., None], refw.to(self.dt)[..., None]), -1))
        c = o[..., :6]
        e1, e2 = ref.to(self.dt), pool.to(self.dt)
        re = c[..., 0] * e1[..., 0] - c[..., 1] * e1[..., 1] + c[..., 2] * e2[..., 0] - c[..., 3] * e2[..., 1] + c[..., 4]
        im = c[..., 0] * e1[..., 1] + c[..., 1] * e1[..., 0] + c[..., 2] * e2[..., 1] + c[..., 3] * e2[..., 0] + c[..., 5]
        return o[..., 6:], torch.atan2(im, re)

    def flow_logp(self, g, zs, cs, ref, refw, pool, phi):
        raw, alpha = self.flow_raw(g, zs, cs, ref, refw, pool)
        sh = phi.shape
        return flow30.log_prob(phi.reshape(-1), raw.reshape(-1, raw.shape[-1]), alpha.reshape(-1), self.flow_K, self.flow_L).view(sh)

    def pair_h(self, g, sig_i, sig_k, Gf):
        return self.pair_net(self.pair_in(torch.cat((g, sig_i, sig_k, sig_i * sig_k, Gf.to(self.dt)), -1)))

    def pair_h_cl(self, g, sig_c, sig_k, Gf):
        return self.pair_net(self.pair_in_cl(torch.cat((g, sig_c, sig_k, sig_c * sig_k, Gf.to(self.dt)), -1)))

    def sig_cluster(self, sig_rows, bits):
        """Member-mean species embedding of clusters: sig_rows [N, M, W], bits [N] -> [N, W]."""
        mk = G31.bits_to_mask(bits, sig_rows.shape[1]).to(sig_rows.dtype)
        return torch.einsum('nm,nmw->nw', mk, sig_rows) / mk.sum(1, keepdim=True).clamp_min(1)

    def y_params(self, h, qf):
        return mol_split(self.y_head(torch.cat((h, qf.to(self.dt)), -1)), self.y_comp)

    def psi_params(self, h, qf, t):
        o = self.psi_head(torch.cat((h, qf.to(self.dt), (t / 10).to(self.dt)[..., None]), -1))
        return free_vm(o.unflatten(-1, (self.psi_comp, 4)))

    def dir_params(self, h, role, logY, refw, extra, ref, cs=None):
        """Tail direction heads: MoL over standardized c, then vM over phi (needs cs for the phi head)."""
        r = self.dir_role(torch.full(h.shape[:-1], role, dtype=torch.long, device=h.device))
        base = torch.cat((h, r, (logY / 5).to(self.dt)[..., None], refw.to(self.dt)[..., None], extra.to(self.dt)), -1)
        cpar = mol_split(self.dir_c(base), self.dir_comp)
        if cs is None:
            return cpar, None
        o = self.dir_phi(torch.cat((base, fourier(cs.to(self.dt))), -1))
        return cpar, equivariant_vm(o.unflatten(-1, (self.dir_vm, 8)), ref.to(self.dt))

    # ============================================================================================== training NLL
    def nll(self, enc, geo, aux=0.0, diag=False):
        """Per-row negative log-likelihood (common invariant measure) [+ aux * complete-component warm-up]."""
        tokens, s = self.encoder(*enc)
        B, M, _ = tokens.shape
        act, zpres, fixedE = geo['act'], geo['zpres'], geo['fixedE']
        ok = geo['split_ok']
        az, ac = self.absent()
        zs = torch.where(zpres, self.std_z(geo['z']), torch.full_like(geo['z'], az))
        cs = torch.where(act, self.std_c(geo['c']), torch.full_like(geo['c'], ac))
        ref, refw = ref_vec(geo['ref_phi'], geo['ref_rho'])
        phirel = geo['phi'] - geo['ref_phi']
        x = self.gru_inputs(tokens, s, zs, cs, zpres, act, geo['frame'], refw, geo['ref_rho'], phirel)
        g, _ = self.gru(x)
        dd = torch.float64
        # ---------------- plain
        lxi = torch.zeros(B, M, dtype=dd, device=g.device)
        zp = zpres & ok
        hp = zp if self.z_mode == 'c2f_all' else (zp & geo['last'] & geo['var_dep'][:, None])
        mp = zp & ~hp
        if bool(hp.any()):
            v, valid = self.xi_head.log_prob_xi(g[hp], geo['xi'][hp], geo['xlo'][hp], geo['xhi'][hp])
            lxi = lxi.index_put(hp.nonzero(as_tuple=True), torch.where(valid, v, torch.full_like(v, -math.inf)))
        if bool(mp.any()):
            # v3 z MoL, converted to the xi density with the exact chart Jacobian dz/dxi
            lzs = mol_log_prob(zs[mp].to(self.dt), *mol_split(self.head_z(g[mp]), self.components)).double()
            w_ = brc.mass_window(geo['kap'][mp].clamp_min(0), geo['lo'][mp], geo['A'][mp])
            _, dz, okz = eps_to_z(geo['xi'][mp], w_, geo['lo'][mp], geo['A'][mp])
            v = lzs - torch.log(self.scale[0].double()) + torch.log(torch.where(okz, dz, torch.ones_like(dz)))
            lxi = lxi.index_put(mp.nonzero(as_tuple=True), torch.where(okz, v, torch.full_like(v, -math.inf)))
        logY = geo['logY']
        lc = mol_log_prob(cs.to(self.dt), *mol_split(self.head_c(self.c_input(g, zs, logY)), self.components)).double() \
            - torch.log(self.scale[1].double())
        # pool over earlier particles (all i < j) for the plain azimuth
        pb, pj, pi_ = geo['pb'], geo['pj'], geo['pi']
        P = len(pb)
        feats = torch.stack((geo['pG'][:, 0], geo['pG'][:, 2], geo['pG'][:, 1]), -1)
        tok_d = torch.zeros(B, M, M, tokens.shape[-1], device=g.device, dtype=tokens.dtype)
        f_d = torch.zeros(B, M, M, 3, device=g.device, dtype=dd)
        dir_d = torch.zeros(B, M, M, 2, device=g.device, dtype=dd)
        v_d = torch.zeros(B, M, M, dtype=torch.bool, device=g.device)
        if P:
            tok_d[pb, pj, pi_] = tokens[pb, pi_]
            f_d[pb, pj, pi_] = feats
            dir_d[pb, pj, pi_] = torch.stack((torch.cos(geo['ptphi']), torch.sin(geo['ptphi'])), -1)
            v_d[pb, pj, pi_] = geo['ptrho'] > 1e-9
        pool = self.pool(g.reshape(B * M, -1), tok_d.reshape(B * M, M, -1), f_d.reshape(B * M, M, 3),
                         dir_d.reshape(B * M, M, 2), v_d.reshape(B * M, M)).reshape(B, M, 2)
        c_ = torch.cos(geo['ref_phi']); s_ = torch.sin(geo['ref_phi'])
        if self.phi_flow_on:
            lphi = self.flow_logp(g, zs, cs, ref, refw, pool, geo['phi'])
        else:
            lv, mu, kap = self.phi_params(g, zs, cs, ref, refw, pool)
            lphi = log_vm_mix(geo['phi'].to(self.dt), lv, mu, kap).double()
        logf_plain = torch.where(zpres, lxi, torch.zeros_like(lxi)) + lc + lphi
        logg_plain = torch.where(act & ok, logf_plain - geo['logrho_plain'], torch.full_like(lxi, -math.inf))
        out = dict(lc=lc, lxi=lxi, lphi=lphi)
        auxsum = torch.where(act & ok & torch.isfinite(logg_plain), -logg_plain, torch.zeros_like(lxi)).sum(1)
        if not self.partners or self.force_plain:
            lp = torch.where(act, logg_plain, torch.zeros_like(lxi))
            total = -lp.sum(1)
            out.update(lp_split=lp)
            return (total + aux * auxsum if aux else total), out
        # ---------------- partners
        sig = self.sig(enc[0])
        Lg = torch.full((B, M, 1 + M), -math.inf, dtype=dd, device=g.device)
        Gg = torch.full((B, M, 1 + M), -math.inf, dtype=dd, device=g.device)
        Lg[..., 0] = torch.where(act & ok, self.ptr0(g)[..., 0].double(), torch.full_like(lxi, -math.inf))
        Gg[..., 0] = logg_plain
        wv = geo['pwin_ok'] & ok[pb, pj]
        if bool(wv.any()):
            b_, j_, i_ = pb[wv], pj[wv], pi_[wv]
            h = self.pair_h(g[b_, j_], sig[b_, i_], sig[b_, j_], geo['pG'][wv])
            lg_ptr = self.ptr(h)[:, 0].double()
            lgf, aux_pair = self._pair_logf(h, geo['pQ'][wv], geo['pQlo'][wv], geo['pQhi'][wv], geo['pyE'][wv],
                                            geo['ppsi'][wv], geo['pfixed'][wv])
            lgg = torch.where(geo['pdata_ok'][wv], lgf - geo['plogrho'][wv], torch.full_like(lgf, -math.inf))
            Lg[b_, j_, 1 + i_] = lg_ptr
            Gg[b_, j_, 1 + i_] = lgg
            auxsum = auxsum.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
        if self.clusters and 'kb' in geo:
            Kc = int(geo['kK'])
            Lk = torch.full((B, M, Kc), -math.inf, dtype=dd, device=g.device); Gk = Lk.clone()
            kv = geo['kwin_ok'] & ok[geo['kb'], geo['kj']]
            if bool(kv.any()):
                b_, j_, c_ = geo['kb'][kv], geo['kj'][kv], geo['kc'][kv]
                h = self.pair_h_cl(g[b_, j_], self.sig_cluster(sig[b_], geo['kbits'][kv]), sig[b_, j_], geo['kG'][kv])
                lg_ptr = self.ptr(h)[:, 0].double()
                lgf, _ = self._pair_logf(h, geo['kQ'][kv], geo['kQlo'][kv], geo['kQhi'][kv], geo['kyE'][kv], geo['kpsi'][kv],
                                         geo['kfixed'][kv])
                lgg = torch.where(geo['kdata_ok'][kv], lgf - geo['klogrho'][kv], torch.full_like(lgf, -math.inf))
                Lk[b_, j_, c_] = lg_ptr
                Gk[b_, j_, c_] = lgg
                auxsum = auxsum.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            Lg = torch.cat((Lg, Lk), -1); Gg = torch.cat((Gg, Gk), -1)
        lse_L = torch.logsumexp(Lg, -1)
        lp = torch.where(act & ok, torch.logsumexp(Lg + Gg, -1) - lse_L, torch.zeros_like(lxi))
        # ---------------- tail (fixed dependent, n >= 3): one 5-dof mixture at split a
        tr, ta = geo['trow'], geo['ta']
        if len(tr):
            T = len(tr)
            tb = ta + 1
            lp_b = lp[tr, tb]
            LA, GA = Lg[tr, ta], Gg[tr, ta] + lp_b[:, None]
            LS = torch.full((T, M), -math.inf, dtype=dd, device=g.device); GS = LS.clone()
            sv = geo['swin_ok'] & ok[tr[geo['st']], ta[geo['st']]]
            if bool(sv.any()):
                st_, si = geo['st'][sv], geo['si'][sv]
                bb, aa = tr[st_], ta[st_]
                h = self.pair_h(g[bb, aa], sig[bb, si], sig[bb, aa + 1], geo['sG'][sv])
                lg_ptr = self.ptr(h)[:, 0].double()
                lgf, _ = self._pair_logf(h, geo['sQ'][sv], geo['sQlo'][sv], geo['sQhi'][sv], geo['syE'][sv], geo['spsi'][sv],
                                         torch.zeros_like(geo['sQ'][sv], dtype=torch.bool))
                qf = qfeat(geo['sQ'][sv], geo['sQlo'][sv], geo['sQhi'][sv])
                ex = torch.stack((qf[:, 0], geo['syE'][sv], torch.zeros_like(qf[:, 0])), -1)
                lgf = lgf + self._dir_logf(h, 0, geo['su'][sv], geo['sphi'][sv], geo['sc'][sv], geo['slogY'][sv],
                                           geo['sref'][0][sv], geo['sref'][1][sv], ex)
                lgg = torch.where(geo['sdata_ok'][sv], lgf - geo['slogrho'][sv], torch.full_like(lgf, -math.inf))
                LS[st_, si] = lg_ptr; GS[st_, si] = lgg
                auxsum = auxsum.index_add(0, bb, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            LC = torch.full((T, 1), -math.inf, dtype=dd, device=g.device); GC = LC.clone()
            cv = geo['cwin'] & ok[tr, ta]
            if bool(cv.any()):
                tc = cv.nonzero().flatten()
                bb, aa = tr[tc], ta[tc]
                h = self.pair_h(g[bb, aa], sig[bb, aa], sig[bb, aa + 1], geo['cG'][tc])
                lg_ptr = self.ptr(h)[:, 0].double()
                QC, Qhi = geo['cQ'][tc], geo['cQhi'][tc]
                lq, val = self.q_head.log_prob_xi(h, QC, torch.zeros_like(QC), Qhi)
                lq = torch.where(val, lq, torch.full_like(lq, -math.inf))
                qf = qfeat(QC, torch.zeros_like(QC), Qhi)
                exC = torch.stack((qf[:, 0], torch.zeros_like(QC), torch.zeros_like(QC)), -1)
                lC = self._dir_logf(h, 1, geo['cu'][tc], geo['cphi'][tc], geo['cc'][tc], geo['clogY'][tc],
                                    geo['crefC'][0][tc], geo['crefC'][1][tc], exC)
                csC = self.std_c(geo['cc'][tc])
                exD = torch.stack((csC, torch.cos(geo['cphi'][tc] - geo['crefC'][0][tc]), torch.sin(geo['cphi'][tc] - geo['crefC'][0][tc])), -1)
                lD = self._dir_logf(h, 2, geo['cuD'][tc], geo['cphiD'][tc], geo['ccD'][tc], geo['clogYD'][tc],
                                    geo['crefD'][0][tc], geo['crefD'][1][tc], exD)
                lgg = torch.where(geo['cok'][tc], lq + lC + lD - geo['clogrho'][tc], torch.full_like(lq, -math.inf))
                LC[tc, 0] = lg_ptr; GC[tc, 0] = lgg
                auxsum = auxsum.index_add(0, bb, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))
            Lt = torch.cat((LA, LS, LC), 1); Gt = torch.cat((GA, GS, GC), 1)
            lp_tail = torch.logsumexp(Lt + Gt, 1) - torch.logsumexp(Lt, 1)
            lp = lp.index_put((tr, ta), lp_tail).index_put((tr, tb), torch.zeros_like(lp_tail))
            if diag:
                out.update(tail_L=Lt, tail_G=Gt)
        total = -lp.sum(1)
        out.update(lp_split=lp, Lg=Lg, Gg=Gg, logg_plain=logg_plain)
        return (total + aux * auxsum if aux else total), out

    def _pair_logf(self, h, Q, Qlo, Qhi, yE, psi, fixed):
        lq, val = self.q_head.log_prob_xi(h, Q, Qlo, Qhi.clamp_max(G.QMAX))
        lq = torch.where(val, lq, torch.full_like(lq, -math.inf))
        qf = qfeat(Q, Qlo, Qhi)
        y = yE.clamp(1e-15, 1 - 1e-15)
        t = torch.log(y) - torch.log1p(-y)
        ly = mol_log_prob(t.to(self.dt), *self.y_params(h, qf)).double() + F.softplus(-t) + F.softplus(t)
        ly = torch.where(fixed, torch.zeros_like(ly), ly)
        lpsi = log_vm_mix(psi.to(self.dt), *self.psi_params(h, qf, torch.where(fixed, torch.zeros_like(t), t))).double()
        return lq + ly + lpsi, None

    def _dir_logf(self, h, role, u, phi, c, logY, refp, refr, extra):
        ref, refw = ref_vec(refp, refr)
        cs = self.std_c(c)
        cpar, ppar = self.dir_params(h, role, logY, refw, extra, ref, cs=cs)
        lc = mol_log_prob(cs.to(self.dt), *cpar).double() - torch.log(self.scale[1].double())
        return lc + log_vm_mix(phi.to(self.dt), *ppar).double()

    # ================================================================================================ sampling
    @torch.no_grad()
    def sample(self, enc, chart, gen_ch, gen_x, prefix_p=None, prefix_J=None, force_ch=None, stop_after=False):
        """Ancestral draw of whole events (one GRU step per split). chart: fixed, lower, variable, reference,
        slot_mask (trimmed to the encoder's slot count), W, kmag. Optional prefix forcing (checks): for rows with
        prefix_J = J, splits j < J copy the emission of prefix_p; split J is drawn (channel force_ch if given: index
        into [plain | partners i < J | swaps i < a | composite]); later splits are drawn unless stop_after.
        Returns p [B, M, 4] (CM chart frame) and per-split/per-row stats."""
        tokens, s = self.encoder(*enc)
        dev = tokens.device
        B, M, _ = tokens.shape
        dd = torch.float64
        mask = chart['slot_mask'].bool()
        n = mask.sum(1)
        r = torch.arange(B, device=dev)
        dep = (n - 1).clamp_min(0)
        st = pdc.setup(chart['fixed'].double(), chart['lower'].double(), chart['variable'].bool(), chart['reference'].double(), mask)
        m, lo, an, var = st['m'], st['lo'], st['an'], st['variable']
        var_dep = var[r, dep] & (n > 1)
        W, kmag = chart['W'].double(), chart['kmag'].double()
        Ptot = torch.zeros(B, 4, dtype=dd, device=dev); Ptot[:, 0] = W
        p = torch.zeros(B, M, 4, dtype=dd, device=dev)
        p[:, 0] = torch.where((n == 1)[:, None], Ptot, p[:, 0])
        R = Ptot.clone(); Mc = W.clone()
        done = n <= 1
        PJ = torch.full((B,), -1, dtype=torch.long, device=dev) if prefix_J is None else prefix_J.to(dev)
        sig = self.sig(enc[0]) if self.partners else None
        az, ac = self.absent()
        prev = torch.zeros(B, 4, device=dev, dtype=self.dt)
        prevphi = torch.zeros(B, device=dev, dtype=dd)
        hidden = None
        Qmat = torch.full((B, M, M), math.inf, dtype=dd, device=dev)
        stats = dict(channel=torch.full((B, M), -1, dtype=torch.long, device=dev),
                     partner=torch.full((B, M), -1, dtype=torch.long, device=dev),
                     win_lo=torch.full((B, M), math.nan, dtype=dd, device=dev),
                     win_hi=torch.full((B, M), math.nan, dtype=dd, device=dev),
                     fail=torch.zeros(B, dtype=torch.bool, device=dev),
                     vm_exhausted=torch.zeros(B, dtype=torch.long, device=dev),
                     tail=torch.full((B,), -1, dtype=torch.long, device=dev),
                     fail_split=torch.full((B,), -1, dtype=torch.long, device=dev),
                     fail_kind=torch.zeros(B, dtype=torch.long, device=dev),
                     cluster_bits=torch.zeros(B, M, dtype=torch.int64, device=dev))
        onodes = torch.zeros(B, M, dtype=torch.int64, device=dev)          # online-rule clusters (prefix-only bookkeeping)
        jj = torch.arange(M, device=dev)

        def note(mask_, kind_, j_):          # bookkeeping only: first failing split and its kind (no RNG use)
            new = mask_ & (stats['fail_split'] < 0)
            stats['fail_split'] = torch.where(new, torch.full_like(stats['fail_split'], j_), stats['fail_split'])
            stats['fail_kind'] = torch.where(new, torch.full_like(stats['fail_kind'], kind_), stats['fail_kind'])
        stats['_note'] = note
        for j in range(max(int((n - 1).max()), 0)):
            act = (j <= n - 2) & ~done
            if not bool(act.any()):
                break
            last = j == n - 2
            fixedE = last & ~var_dep
            zpres = act & ~fixedE
            forced = act & (j < PJ)
            drawn = act & ~forced
            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]
            Ru = torch.where(act[:, None], R, Ptot)
            Mu = torch.where(act, Mc, W)
            Lj = brc.inverse_boost_matrix(Ru, Mu); Bj = brc.frame(Ru, Mu); Lb = brc.boost_matrix(Ru, Mu)
            kap = Mu - mj - loj
            Ek = G.kdot(kmag, Ru) / Mu
            frame = torch.stack((torch.log(kap.clamp_min(1e-9)), torch.log(Ek.clamp_min(1e-9)), torch.log(Mu.clamp_min(1e-9))), -1)
            refp, refr = G.ref_dir(Lj, Bj, Ptot)
            ref, refw = ref_vec(refp, refr)
            extra = torch.cat((refw[:, None], (torch.log(refr + 1e-6) / 5)[:, None],
                               torch.stack((torch.cos(prevphi), torch.sin(prevphi)), -1) * (j > 0)), -1).to(self.dt)
            x = torch.cat((tokens[:, j] + self.role.weight[0], self.step.weight[j].expand(B, -1), s, prev,
                           frame.to(self.dt), extra), -1)
            h_, hidden = self.gru(x[:, None], hidden)
            g = h_[:, 0]
            E = torch.zeros(B, dtype=dd, device=dev); ps = torch.zeros_like(E)
            nb = torch.zeros(B, 3, dtype=dd, device=dev); nb[:, 2] = 1
            Mnext = torch.where(fixedE, m[r, dep], torch.ones_like(E))
            fail = torch.zeros(B, dtype=torch.bool, device=dev)
            # ---- forced (prefix) emissions: copy the given momenta; chart recoil mass as in teacher forcing
            if bool(forced.any()):
                fq = forced.nonzero().flatten()
                q = torch.einsum('nxy,ny->nx', Lj[fq], prefix_p[fq, j].double())
                v = torch.einsum('nyx,ny->nx', Bj[fq], q[:, 1:])
                pn = v.norm(dim=-1)
                E[fq] = q[:, 0]; ps[fq] = pn; nb[fq] = v / pn.clamp_min(G.TINY)[:, None]
                span = (kap[fq] * (kap[fq] + 2 * loj[fq])).clamp_min(0)
                up = 2 * Mu[fq] * pn.square() / (q[:, 0] + mj[fq]).clamp_min(G.TINY)
                Mnext[fq] = torch.where(zpres[fq], (loj[fq].square() + (span - up).clamp_min(0)).sqrt(), m[fq, dep[fq]])
                stats['channel'][fq, j] = -2
            # ---- candidate channels for drawn rows
            I = j
            cand = [self.ptr0(g).double() if self.partners else torch.zeros(B, 1, dtype=dd, device=dev)]
            pairs = swaps = comp = None
            if self.partners and I > 0:
                pr = (jj[None, :I] < j) & mask[:, :I] & drawn[:, None]
                bi, ii = pr.nonzero(as_tuple=True)
                gm = pdc.partner_geometry(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi], fixedE[bi])
                thr = m[bi, ii] + mj[bi]
                Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)
                Qmin = Qmat[bi, ii, :I].masked_fill(jj[None, :I] == ii[:, None], math.inf).amin(1)
                Gf = G.pair_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], mj[bi], Mu[bi],
                                     kap[bi], fixedE[bi], 0.0, 0.0, (j - ii).to(dd), Qmin, m[bi, ii] > 0, mj[bi] > 0)
                win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
                h = self.pair_h(g[bi], sig[bi, ii], sig[bi, j], Gf)
                lp_ = torch.full((B, I), -math.inf, dtype=dd, device=dev)
                lp_[bi, ii] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                cand.append(lp_)
                pairs = dict(bi=bi, ii=ii, Qlo=Qlo, Qhi=Qhi, h=h)
            else:
                cand.append(torch.full((B, I), -math.inf, dtype=dd, device=dev))
            tailrow = drawn & (~var_dep) & (n >= 3) & (j == n - 3)
            if self.partners and bool(tailrow.any()):
                a = j
                Ls = torch.full((B, a), -math.inf, dtype=dd, device=dev)
                if a > 0:
                    pr = (jj[None, :a] < a) & mask[:, :a] & tailrow[:, None]
                    bi, ii = pr.nonzero(as_tuple=True)
                    if len(bi):
                        b_, d_ = n[bi] - 2, n[bi] - 1
                        mb, md, ma = m[bi, b_], m[bi, d_], m[bi, a]
                        gm = pdc.partner_geometry(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mb, ma + md, torch.zeros_like(mb, dtype=torch.bool))
                        thr = m[bi, ii] + mb
                        Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)
                        Qmin = Qmat[bi, ii, :a].masked_fill(jj[None, :a] == ii[:, None], math.inf).amin(1)
                        Gf = G.pair_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], mb, Mu[bi],
                                             kap[bi], torch.zeros_like(mb, dtype=torch.bool), 1.0, 0.0, (b_ - ii).to(dd), Qmin,
                                             m[bi, ii] > 0, mb > 0)
                        win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)
                        h = self.pair_h(g[bi], sig[bi, ii], sig[bi, b_], Gf)
                        Ls[bi, ii] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                        swaps = dict(bi=bi, ii=ii, Qlo=Qlo, Qhi=Qhi, h=h)
                cand.append(Ls)
                tb = tailrow.nonzero().flatten()
                b_, d_ = n[tb] - 2, n[tb] - 1
                ma, mb = m[tb, j], m[tb, b_]
                kapa = kap[tb]
                h = self.pair_h(g[tb], sig[tb, j], sig[tb, b_], G.comp_features(Mu[tb], kapa, ma, mb))
                Lc = torch.full((B, 1), -math.inf, dtype=dd, device=dev)
                Lc[tb, 0] = torch.where((kapa > 0) & (kapa < G.QMAX), self.ptr(h)[:, 0].double(), torch.full_like(kapa, -math.inf))
                cand.append(Lc)
                comp = dict(tb=tb, h=h, kapa=kapa)
            clus = None
            if self.clusters and j >= 2:
                off_cl = sum(c_.shape[1] for c_ in cand)
                if self.cluster_rule in ('online', 'onlineX'):
                    cbits = onodes[:, 1:j]
                else:
                    cbits = G31.candidates_at(p, m, mask, j, self.cluster_rule)
                Kc = cbits.shape[1]
                Lk = torch.full((B, Kc), -math.inf, dtype=dd, device=dev)
                bi, ci = (drawn[:, None] & (cbits != 0)).nonzero(as_tuple=True)
                if len(bi):
                    bb = cbits[bi, ci]
                    PC, MC, xiC = G31.cluster_state(p[bi], m[bi], bb[:, None])
                    PC, MC, xiC = PC[:, 0], MC[:, 0], xiC[:, 0]
                    wnd = G31.cluster_window(Ru[bi], Mu[bi], PC, MC, xiC, mj[bi], loj[bi], fixedE[bi])
                    gm = wnd['g']
                    Qlo, Qhi = wnd['xi_lo'], wnd['xi_hi']
                    size = G31.popcount(bb, M)
                    top = torch.where(G31.bits_to_mask(bb, M), jj[None], torch.full((len(bb), M), -1, device=dev)).amax(1)
                    Gf = G31.cluster_features(gm['w'], gm['Ep'], gm['v'][:, 2] / gm['w'].clamp_min(G.TINY), Qlo, Qhi, gm['Emax'], mj[bi],
                                              Mu[bi], kap[bi], fixedE[bi], (j - top).to(dd), size, xiC, MC)
                    win = G31.window_valid(gm['w'], Qlo, Qhi)
                    h = self.pair_h_cl(g[bi], self.sig_cluster(sig[bi], bb), sig[bi, j], Gf)
                    Lk[bi, ci] = torch.where(win, self.ptr(h)[:, 0].double(), torch.full_like(Qlo, -math.inf))
                    clus = dict(bi=bi, ci=ci, bits=bb, PC=PC, MC=MC, xiC=xiC, Qlo=Qlo, Qhi=Qhi, h=h, off=off_cl)
                cand.append(Lk)
            Lall = torch.cat(cand, 1)
            nch = Lall.shape[1]
            idx = torch.arange(nch, device=dev)[None]
            if force_ch is not None:
                Lall = torch.where(idx == force_ch[:, None].to(dev), torch.zeros_like(Lall), torch.full_like(Lall, -math.inf))
            Lall = torch.where(drawn[:, None], Lall, torch.where(idx == 0, 0.0, -math.inf).to(dd))
            if not bool(torch.isfinite(torch.softmax(Lall, -1)).all()):
                bad = (~torch.isfinite(torch.softmax(Lall, -1)).all(1)).nonzero().flatten()
                raise RuntimeError(f'nonfinite channel logits split {j} rows {bad[:8].tolist()} {Lall[bad[:2]].tolist()}')
            ch = torch.multinomial(torch.softmax(Lall, -1), 1, generator=gen_ch)[:, 0]
            is_plain = drawn & (ch == 0)
            is_pair = drawn & (ch >= 1) & (ch <= I)
            if comp is not None:          # [plain | partners (I) | swaps (I) | composite]
                is_swap = drawn & (ch > I) & (ch <= 2 * I)
                is_comp = drawn & (ch == 2 * I + 1)
            else:
                is_swap = torch.zeros_like(act); is_comp = torch.zeros_like(act)
            if clus is not None:
                is_cl = drawn & (ch >= clus['off'])
                is_swap = is_swap & ~is_cl; is_comp = is_comp & ~is_cl
            else:
                is_cl = torch.zeros_like(act)
            code = torch.where(is_plain, 0, torch.where(is_pair, 1, torch.where(is_swap, 2, torch.where(is_cl, 4, 3))))
            stats['channel'][:, j] = torch.where(drawn, code, stats['channel'][:, j])
            # ---- plain draws
            if bool(is_plain.any()):
                ip = is_plain.nonzero().flatten()
                zp = zpres[ip]
                hpm = zp if self.z_mode == 'c2f_all' else (zp & (last & var_dep)[ip])
                mpm = zp & ~hpm
                okx = torch.ones(len(ip), dtype=torch.bool, device=dev)
                span = (kap[ip] * (kap[ip] + 2 * loj[ip])).clamp_min(0)
                w_ = brc.mass_window(kap[ip].clamp_min(0), loj[ip], Aj[ip])
                above = torch.zeros(len(ip), dtype=dd, device=dev)
                up = torch.where(zp, torch.zeros_like(span), kap[ip] * (kap[ip] + 2 * m[ip, dep[ip]]))
                zmol = torch.zeros(len(ip), dtype=dd, device=dev)
                if bool(hpm.any()):
                    iz = ip[hpm]
                    xs, _, _, okk = self.xi_head.sample_xi(g[iz], loj[iz] - Aj[iz], loj[iz] + kap[iz].clamp_min(0) - Aj[iz], generator=gen_x)
                    Mh = Aj[iz] + xs
                    ab = (Mh - loj[iz]) * (Mh + loj[iz])
                    above[hpm] = ab; up[hpm] = span[hpm] - ab; okx[hpm] = okk
                if bool(mpm.any()):
                    im_ = ip[mpm]
                    zsd = mol_sample(*mol_split(self.head_z(g[im_]), self.components), generator=gen_x).double()
                    zraw = zsd * self.scale[0].double() + self.loc[0].double()
                    ab, upm = brc.coord_to_above_up(zraw, {k_: v_[mpm] for k_, v_ in w_.items()})
                    above[mpm] = ab; up[mpm] = upm; zmol[mpm] = zraw
                    okx[mpm] = w_['feasible'][mpm] & torch.isfinite(ab) & (ab > 0) & (upm > 0)
                Mn = torch.where(zp, (loj[ip].square() + above.clamp_min(0)).sqrt(), m[ip, dep[ip]])
                Es, pss = brc.two_body(Mu[ip], mj[ip], up.clamp_min(0))
                zc, zok = brc.above_up_to_coord(above, up, w_, hpm)
                zc = torch.where(mpm, zmol, zc); zok = torch.where(mpm, torch.ones_like(zok), zok)
                zsj = torch.where(zp, self.std_z(zc), torch.full_like(zc, az))
                Y = (4 * Ek[ip] * pss / G.LAM).clamp_min(G.TINY)
                csj = mol_sample(*mol_split(self.head_c(self.c_input(g[ip], zsj, torch.log(Y))), self.components), generator=gen_x).double()
                u = brc.u_from_tlin(csj * self.scale[1].double() + self.loc[1].double(), Y)
                pool = self._pool_sample(g[ip], tokens[ip], p[ip], Lj[ip], Bj[ip], j, mask[ip])
                if self.phi_flow_on:
                    raw_, alpha_ = self.flow_raw(g[ip], zsj, csj, ref[ip], refw[ip], pool)
                    ph = flow30.sample(raw_, alpha_, self.flow_K, self.flow_L, gen_x)
                    exh = torch.zeros(len(ip), dtype=torch.bool, device=dev)
                else:
                    ph, exh = vm_mix_sample(*self.phi_params(g[ip], zsj, csj, ref[ip], refw[ip], pool), gen_x)
                stats['vm_exhausted'][ip] += exh.long()
                E[ip] = Es; ps[ip] = pss; nb[ip] = direction_from_mercator(u, ph); Mnext[ip] = Mn
                fail[ip] = ~okx | (zp & ~zok) | ~(pss > 0) | ~torch.isfinite(u)
                for kind_, bad_ in ((1, ~okx), (2, zp & ~zok), (3, ~(pss > 0)), (4, ~torch.isfinite(u))):
                    mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[ip] = bad_; note(mk, kind_, j)
            # ---- partner draws
            if bool(is_pair.any()):
                sel = (is_pair[pairs['bi']] & (ch[pairs['bi']] - 1 == pairs['ii'])).nonzero().flatten()
                bi, ii = pairs['bi'][sel], pairs['ii'][sel]
                Q, yE, psi, exh, okq = self._draw_pair(pairs['h'][sel], pairs['Qlo'][sel], pairs['Qhi'][sel], fixedE[bi], gen_x)
                stats['vm_exhausted'][bi] += exh.long()
                dec = pdc.partner_decode(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi], fixedE[bi], Q + m[bi, ii] + mj[bi], yE, psi)
                q = torch.einsum('nxy,ny->nx', Lj[bi], dec['pj'])
                v = torch.einsum('nyx,ny->nx', Bj[bi], q[:, 1:])
                E[bi] = dec['E']; ps[bi] = dec['p']; nb[bi] = v / v.norm(dim=-1).clamp_min(G.TINY)[:, None]
                Mnext[bi] = torch.where(fixedE[bi], m[bi, dep[bi]], (loj[bi].square() + dec['above'].clamp_min(0)).sqrt())
                fail[bi] = ~dec['ok'] | ~okq
                for kind_, bad_ in ((5, ~dec['ok']), (6, ~okq)):
                    mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[bi] = bad_; note(mk, kind_, j)
                stats['partner'][bi, j] = ii
                stats['win_lo'][bi, j] = dec['m_lo']; stats['win_hi'][bi, j] = dec['m_hi']
            # ---- cluster-partner draws
            if bool(is_cl.any()):
                sel = (is_cl[clus['bi']] & (ch[clus['bi']] - clus['off'] == clus['ci'])).nonzero().flatten()
                bi = clus['bi'][sel]
                Q, yE, psi, exh, okq = self._draw_pair(clus['h'][sel], clus['Qlo'][sel], clus['Qhi'][sel], fixedE[bi], gen_x)
                stats['vm_exhausted'][bi] += exh.long()
                dec = G31.cluster_decode(Ru[bi], Mu[bi], clus['PC'][sel], clus['MC'][sel], clus['xiC'][sel], mj[bi], loj[bi], fixedE[bi],
                                         Q, yE, psi)
                q = torch.einsum('nxy,ny->nx', Lj[bi], dec['pj'])
                v = torch.einsum('nyx,ny->nx', Bj[bi], q[:, 1:])
                E[bi] = dec['E']; ps[bi] = dec['p']; nb[bi] = v / v.norm(dim=-1).clamp_min(G.TINY)[:, None]
                Mnext[bi] = torch.where(fixedE[bi], m[bi, dep[bi]], (loj[bi].square() + dec['above'].clamp_min(0)).sqrt())
                fail[bi] = ~dec['ok'] | ~okq
                for kind_, bad_ in ((11, ~dec['ok']), (12, ~okq)):
                    mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[bi] = bad_; note(mk, kind_, j)
                stats['partner'][bi, j] = -3
                stats['cluster_bits'][bi, j] = clus['bits'][sel]
                stats['win_lo'][bi, j] = dec['m_lo']; stats['win_hi'][bi, j] = dec['m_hi']
            # ---- emit slot j and the recoil (plain, partner and forced rows)
            em = forced | is_plain | is_pair | is_cl
            if bool(em.any()):
                pj, rec = G.emit(Lb, Bj, Mu, mj, Mnext, E, ps, nb)
                p[:, j] = torch.where(em[:, None], pj, p[:, j])
                p[r, dep] = torch.where((em & last)[:, None], rec, p[r, dep])
                above = (Mnext - loj) * (Mnext + loj)
                span = (kap * (kap + 2 * loj)).clamp_min(0)
                zc, _ = brc.above_up_to_coord(above, span - above, brc.mass_window(kap.clamp_min(0), loj, Aj), zpres)
                u_, ph_ = mercator_from_direction(nb)
                Y = (4 * Ek * ps / G.LAM).clamp_min(G.TINY)
                feat = torch.stack((torch.where(zpres, self.std_z(zc), torch.full_like(zc, az)), self.std_c(G.tcode(u_, Y)),
                                    zpres.to(dd), torch.ones_like(zc)), -1).to(self.dt)
                prev = torch.where(em[:, None], feat, prev)
                prevphi = torch.where(em, ph_ - refp, prevphi)
                # fail closed (counted, never clamped): a nonfinite emission or a recoil with no mass left
                bad = em & (fail | ~torch.isfinite(pj).all(1) | ~torch.isfinite(rec).all(1) | (~last & ~(Mnext > 1e-9)))
                note(em & (~torch.isfinite(pj).all(1) | ~torch.isfinite(rec).all(1)), 7, j)
                note(em & ~last & ~(Mnext > 1e-9), 8, j)
                R = torch.where((em & ~bad)[:, None], rec, R)
                Mc = torch.where(em & ~bad, Mnext, Mc)
                stats['fail'] |= bad
                done = done | bad
                if j > 0:
                    Qn, _ = G.pair_excess(p[:, j:j + 1], p[:, :j], m[:, j:j + 1], m[:, :j])
                    upd = em[:, None] & mask[:, :j]
                    Qmat[:, j, :j] = torch.where(upd, Qn, Qmat[:, j, :j])
                    Qmat[:, :j, j] = torch.where(upd, Qn, Qmat[:, :j, j])
                if self.clusters and self.cluster_rule in ('online', 'onlineX') and j >= 1:
                    cb_ = torch.cat((torch.ones(B, j, dtype=torch.int64, device=dev) << jj[:j], onodes[:, 1:j]), 1)
                    cv_ = torch.cat((mask[:, :j], onodes[:, 1:j] != 0), 1)
                    PC_ = G31.cluster_p4(p, cb_)
                    SC_ = torch.einsum('bkm,bm->bk', G31.bits_to_mask(cb_, M).to(dd), m)
                    d_ = G31.merge_distance(PC_, pdc.mass_of(PC_), SC_, p[:, j:j + 1], m[:, j:j + 1], m[:, j:j + 1],
                                            'merge' if self.cluster_rule == 'online' else 'excess')
                    d_ = torch.where(cv_, d_, torch.full_like(d_, math.inf))
                    kk_ = d_.argmin(1)
                    okn = em & mask[:, j] & torch.isfinite(d_.min(1).values)
                    nb_ = cb_[r, kk_] | (torch.ones(B, dtype=torch.int64, device=dev) << j)
                    onodes[:, j] = torch.where(okn, nb_, onodes[:, j])
            # ---- tail channels complete the event
            if comp is not None and bool((is_swap | is_comp).any()):
                self._emit_tail(is_swap, is_comp, ch, I, swaps, comp, g, p, Ru, Mu, Ek, refp, refr, m, n, kmag, Ptot, stats, gen_x, j)
                done = done | is_swap | is_comp
            if stop_after:
                done = done | (drawn & (j >= PJ) & (PJ >= 0))
        stats.pop('_note')
        p = p.masked_fill(~mask[..., None], 0)
        return p, stats

    def _pool_sample(self, g, tokens, p, Lj, Bj, j, mask):
        if j == 0:
            return torch.zeros(len(g), 2, device=g.device, dtype=self.dt)
        q = torch.einsum('bxy,biy->bix', Lj, p[:, :j])
        v = torch.einsum('byx,biy->bix', Bj, q[..., 1:])
        w = v.norm(dim=-1)
        feats = torch.stack((torch.log(w.clamp_min(1e-9)), v[..., 2] / w.clamp_min(G.TINY), torch.log(q[..., 0].clamp_min(1e-9))), -1)
        tphi = torch.atan2(v[..., 1], v[..., 0]); trho = v[..., :2].norm(dim=-1)
        dirs = torch.stack((torch.cos(tphi), torch.sin(tphi)), -1)
        return self.pool(g, tokens[:, :j], feats, dirs, mask[:, :j] & (trho > 1e-9))

    def _draw_pair(self, h, Qlo, Qhi, fixed, gen):
        Qs, _, _, okq = self.q_head.sample_xi(h, Qlo, Qhi.clamp_max(G.QMAX), generator=gen)
        qf = qfeat(Qs, Qlo, Qhi)
        t = mol_sample(*self.y_params(h, qf), generator=gen).double()
        t = torch.where(fixed, torch.zeros_like(t), t)
        psi, exh = vm_mix_sample(*self.psi_params(h, qf, t), gen)
        return Qs, torch.sigmoid(t), psi, exh, okq

    def _draw_dir(self, h, role, logY, refp, refr, extra, gen):
        ref, refw = ref_vec(refp, refr)
        cpar, _ = self.dir_params(h, role, logY, refw, extra, ref)
        cs = mol_sample(*cpar, generator=gen).double()
        _, ppar = self.dir_params(h, role, logY, refw, extra, ref, cs=cs)
        ph, exh = vm_mix_sample(*ppar, gen)
        u = brc.u_from_tlin(cs * self.scale[1].double() + self.loc[1].double(), torch.exp(logY))
        return u, ph, cs, exh

    def _emit_tail(self, is_swap, is_comp, ch, I, swaps, comp, g, p, Ru, Mu, Ek, refp, refr, m, n, kmag, Ptot, stats, gen, j):
        a = j
        if bool(is_swap.any()):
            sel = (is_swap[swaps['bi']] & (ch[swaps['bi']] - 1 - I == swaps['ii'])).nonzero().flatten()
            bi, ii = swaps['bi'][sel], swaps['ii'][sel]
            b_, d_ = n[bi] - 2, n[bi] - 1
            ma, mb, md = m[bi, a], m[bi, b_], m[bi, d_]
            Q, yE, psi, exh, okq = self._draw_pair(swaps['h'][sel], swaps['Qlo'][sel], swaps['Qhi'][sel],
                                                   torch.zeros_like(ma, dtype=torch.bool), gen)
            f = G.swap_first(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], ma, mb, md, Q, yE, psi)
            Lp, Bp = brc.inverse_boost_matrix(f['Rp'], f['Mp']), brc.frame(f['Rp'], f['Mp'])
            Y = (4 * G.kdot(kmag[bi], f['Rp']) / f['Mp'] * G.pstar2(f['Mp'], ma, md) / G.LAM).clamp_min(G.TINY)
            rp, rr = G.ref_dir(Lp, Bp, Ptot[bi])
            qf = qfeat(Q, swaps['Qlo'][sel], swaps['Qhi'][sel])
            u, ph, _, exh2 = self._draw_dir(swaps['h'][sel], 0, torch.log(Y), rp, rr, torch.stack((qf[:, 0], yE, torch.zeros_like(yE)), -1), gen)
            pa, pd, psa = G.decode_two_body(f['Rp'], f['Mp'], ma, md, u, ph)
            p[bi, b_] = f['pb']; p[bi, a] = pa; p[bi, d_] = pd
            stats['vm_exhausted'][bi] += exh.long() + exh2.long()
            stats['fail'][bi] |= ~f['ok'] | ~okq | ~(psa > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pd).all(-1)
            mk = torch.zeros_like(stats['fail']); mk[bi] = ~f['ok'] | ~okq | ~(psa > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pd).all(-1)
            stats['_note'](mk, 9, a)
            stats['partner'][bi, b_] = ii; stats['tail'][bi] = 1
            stats['win_lo'][bi, b_] = f['m_lo']; stats['win_hi'][bi, b_] = f['m_hi']
        if bool(is_comp.any()):
            k_ = is_comp[comp['tb']].nonzero().flatten()
            bi = comp['tb'][k_]
            b_, d_ = n[bi] - 2, n[bi] - 1
            ma, mb, md = m[bi, a], m[bi, b_], m[bi, d_]
            h, kapa = comp['h'][k_], comp['kapa'][k_]
            QC, _, _, okq = self.q_head.sample_xi(h, torch.zeros_like(kapa), kapa, generator=gen)
            MC = ma + mb + QC
            YC = (4 * Ek[bi] * G.pstar2(Mu[bi], MC, md) / G.LAM).clamp_min(G.TINY)
            qf = qfeat(QC, torch.zeros_like(QC), kapa)
            uC, phC, csC, e1 = self._draw_dir(h, 1, torch.log(YC), refp[bi], refr[bi],
                                              torch.stack((qf[:, 0], torch.zeros_like(QC), torch.zeros_like(QC)), -1), gen)
            C, pd, psC = G.decode_two_body(Ru[bi], Mu[bi], MC, md, uC, phC)
            LC, BC = brc.inverse_boost_matrix(C, MC), brc.frame(C, MC)
            YD = (4 * G.kdot(kmag[bi], C) / MC * G.pstar2(MC, ma, mb) / G.LAM).clamp_min(G.TINY)
            rp, rr = G.ref_dir(LC, BC, Ptot[bi])
            exD = torch.stack((csC, torch.cos(phC - refp[bi]), torch.sin(phC - refp[bi])), -1)
            uD, phD, _, e2 = self._draw_dir(h, 2, torch.log(YD), rp, rr, exD, gen)
            pa, pb_, psD = G.decode_two_body(C, MC, ma, mb, uD, phD)
            p[bi, a] = pa; p[bi, b_] = pb_; p[bi, d_] = pd
            stats['vm_exhausted'][bi] += (e1 | e2).long()
            stats['fail'][bi] |= ~okq | ~(psC > 0) | ~(psD > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pb_).all(-1)
            mk = torch.zeros_like(stats['fail']); mk[bi] = ~okq | ~(psC > 0) | ~(psD > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pb_).all(-1)
            stats['_note'](mk, 10, a)
            stats['partner'][bi, b_] = a; stats['tail'][bi] = 2
            stats['win_lo'][bi, b_] = ma + mb; stats['win_hi'][bi, b_] = ma + mb + kapa
