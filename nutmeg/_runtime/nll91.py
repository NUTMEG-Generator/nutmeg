"""Checked K91 edits to the source functions actually compiled by the K90 trainer."""
import torch

import pret31 as P
import pret52
import pret62
import pret63
from patch33 import patched


def finite_logsumexp(x, dim):
    """logsumexp with zero derivative for an entirely absent channel set."""
    present = (~torch.isneginf(x)).any(dim=dim)
    safe = torch.where(present.unsqueeze(dim), x, 0.0)
    return torch.where(present, torch.logsumexp(safe, dim), -torch.inf)


def chain():
    patches = [
        ("self.xi_head.log_prob_xi(g[hp], geo['xi'][hp], geo['xlo'][hp], geo['xhi'][hp])",
         "self._grid91(self.xi_head, g[hp], geo['xi'][hp], geo['xlo'][hp], geo['xhi'][hp], "
         "geo['xleft'][hp], geo['xright'][hp], geo['xwidth'][hp])"),
        ("cs = torch.where(act, self.std_c(geo['c']), torch.full_like(geo['c'], ac))",
         "cs = torch.where(act & ok, self.std_c(geo['c']), torch.zeros_like(geo['c']))"),
        ("zs = torch.where(zpres, self.std_z(geo['z']), torch.full_like(geo['z'], az))",
         "zs = torch.where(zpres & ok, self.std_z(geo['z']), torch.where(act & ok, az, torch.zeros_like(geo['z'])))"),
        ("""lzs = mol_log_prob(zs[mp].to(self.dt), *mol_split(self.head_z(g[mp]), self.components)).double()
            w_ = brc.mass_window(geo['kap'][mp].clamp_min(0), geo['lo'][mp], geo['A'][mp])
            _, dz, okz = eps_to_z(geo['xi'][mp], w_, geo['lo'][mp], geo['A'][mp])
            v = lzs - torch.log(self.scale[0].double()) + torch.log(torch.where(okz, dz, torch.ones_like(dz)))""",
         """v = self._z91(g[mp], geo['z91'][mp], geo['zorigin'][mp], geo['zlo'][mp], geo['zhi'][mp])
            okz = torch.isfinite(v)"""),
        ("mol_log_prob(cs.to(self.dt), *mol_split(self.head_c(self.c_input(g, zs, logY)), self.components)).double() "
         "\\\n            - torch.log(self.scale[1].double())",
         "self._c91(g, zs, cs, logY, geo['clo'], geo['chi'], act & ok)"),
        ("log_vm_mix(geo['phi'].to(self.dt), lv, mu, kap).double()",
         "self._vm_log91(geo['phi'], lv, mu, kap)"),
        ("geo['pyE'][wv],\n                                            geo['ppsi'][wv], geo['pfixed'][wv]",
         "geo['pt91'][wv],\n                                            geo['ppsi'][wv], geo['pfixed'][wv], geo['pylo'][wv], geo['pyhi'][wv],"
         "\n                                            geo['pQphys'][wv], geo['pQphyslo'][wv], geo['pQphyshi'][wv],"
         "\n                                            geo['pQleft'][wv], geo['pQright'][wv], geo['pQwidth'][wv]"),
        ("geo['syE'][sv], geo['spsi'][sv],\n                                         torch.zeros_like(geo['sQ'][sv], dtype=torch.bool)",
         "geo['st91'][sv], geo['spsi'][sv],\n                                         torch.zeros_like(geo['sQ'][sv], dtype=torch.bool), geo['sylo'][sv], geo['syhi'][sv],"
         "\n                                         geo['sQphys'][sv], geo['sQphyslo'][sv], geo['sQphyshi'][sv],"
         "\n                                         geo['sQleft'][sv], geo['sQright'][sv], geo['sQwidth'][sv]"),
        ("self.q_head.log_prob_xi(h, QC, torch.zeros_like(QC), Qhi)",
         "self._grid91(self.q_head, h, QC, torch.zeros_like(QC), Qhi, geo['cQleft'][tc], geo['cQright'][tc], geo['cQwidth'][tc])"),
        ("qfeat(geo['sQ'][sv], geo['sQlo'][sv], geo['sQhi'][sv])",
         "qfeat(geo['sQphys'][sv], geo['sQphyslo'][sv], geo['sQphyshi'][sv])"),
        ("qfeat(QC, torch.zeros_like(QC), Qhi)", "qfeat(geo['cQphys'][tc], torch.zeros_like(QC), geo['cQphyshi'][tc])"),
        ("lse_L = torch.logsumexp(Lg, -1)", "lse_L = self._lse91(Lg, -1)"),
        ("torch.logsumexp(Lg + Gg, -1) - lse_L", "self._lse91(Lg + Gg, -1) - torch.where(act & ok, lse_L, 0.0)"),
        ("torch.logsumexp(Lt + Gt, 1) - torch.logsumexp(Lt, 1)",
         "self._lse91(Lt + Gt, 1) - torch.where(torch.isfinite(Lt).any(1), self._lse91(Lt, 1), 0.0)"),
    ]
    return pret52.index_nll(pret63._P63O + patches)


def groups():
    patches = [
        ("self.xi_head.log_prob_xi(gt[ih], c['t_xi'][vi][ih], c['t_xlo'][vi][ih], c['t_xhi'][vi][ih])",
         "self._grid91(self.xi_head, gt[ih], c['t_xi'][vi][ih], c['t_xlo'][vi][ih], c['t_xhi'][vi][ih], "
         "c['t_xleft'][vi][ih], c['t_xright'][vi][ih], c['t_xwidth'][vi][ih])"),
        ("""lzs = mol_log_prob(zs[im].to(self.dt), *mol_split(self.head_z(gt[im]), self.components)).double()
                w_ = brc.mass_window(c['t_kap'][k_].clamp_min(0), c['t_lo'][k_], c['t_A'][k_])
                _, dz, okz = eps_to_z(c['t_xi'][k_], w_, c['t_lo'][k_], c['t_A'][k_])
                v = lzs - torch.log(self.scale[0].double()) + torch.log(torch.where(okz, dz, torch.ones_like(dz)))""",
         """v = self._z91(gt[im], c['t_z91'][k_], c['t_zorigin'][k_], c['t_zlo'][k_], c['t_zhi'][k_])
                okz = torch.isfinite(v)"""),
        ("(zpres & ~hp).nonzero()", "(zpres & ~hp & ~c['t_remx'][vi]).nonzero()"),
        ("self.xs_head.log_prob_xi(hR, c['t_xs2'][k_], torch.zeros_like(c['t_xs2'][k_]), c['t_xshi2'][k_])",
         "self._grid91(self.xs_head, hR, c['t_xs2'][k_], torch.zeros_like(c['t_xs2'][k_]), c['t_xshi2'][k_], "
         "c['t_xs2left'][k_], c['t_xs2right'][k_], c['t_xs2width'][k_])"),
        ("self.xs_head.log_prob_xi(hX, c['t_xs'][k_], torch.zeros_like(c['t_xs'][k_]), c['t_xshi'][k_])",
         "self._grid91(self.xs_head, hX, c['t_xs'][k_], torch.zeros_like(c['t_xs'][k_]), c['t_xshi'][k_], "
         "c['t_xsleft'][k_], c['t_xsright'][k_], c['t_xswidth'][k_])"),
        ("~hp[ir], lr_.double(),", "~hp[ir], lr_.double() + c['t_xlogjac2'][k_],"),
        ("- torch.log(2 * c['t_Mo'][k_])", "+ c['t_xlogjac'][k_] - torch.log(2 * c['t_Mo'][k_])"),
        ("c['t_phi'][vi]) - c['t_logrho'][vi]",
         "c['t_phi'][vi], c['t_clo'][vi], c['t_chi'][vi]) - c['t_logrho'][vi]"),
    ]
    return patched(pret62, pret62.PRET, '_terms61', patches)


def angular_params(method, old, replacement):
    return patched(P, P.PRET, method, [(old, replacement)])
