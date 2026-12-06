"""Test 90 D3: backward-only bound on d(angle)/dz at the two atan2 call sites of G2's azimuth (switch SC_ATB90=eps).
Forward unchanged (bitwise): theta = atan2(b, a) is returned as theta.detach() + (theta - theta.detach()) * f, whose value is
theta + 0 * f = theta; its gradient is f * d theta with f = r^2 / (r^2 + eps^2), r^2 = a^2 + b^2 (f carries no gradient),
so |d theta / d(a, b)| = r / (r^2 + eps^2) <= 1 / (2 eps) instead of 1 / r.
Sites (the reference source tree is not edited; the functions are replaced at run time by copies that differ only in the atan2):
  test33_speed/source/pret31.py:103  equivariant_vm: von Mises mixture means mu = atan2(im, re), complex-linear in e1, e2
  test33_speed/source/pret31.py:254  PRET.flow_raw: azimuth-flow rotation alpha = atan2(im, re) (pret59.flow_raw calls it)
install(eps) patches pret31.equivariant_vm (and every loaded module holding that function) and pret31.PRET.flow_raw."""
import sys

import torch

SITES = ('test33_speed/source/pret31.py:103 equivariant_vm', 'test33_speed/source/pret31.py:254 PRET.flow_raw')


def bounded_atan2(b, a, eps):
    th = torch.atan2(b, a)
    with torch.no_grad():
        r2 = a.detach().double() ** 2 + b.detach().double() ** 2
        f = (r2 / (r2 + eps * eps)).to(th.dtype)
    return th.detach() + (th - th.detach()) * f


def install(eps):
    import pret31 as P
    import torch.nn.functional as F
    old_vm = P.equivariant_vm

    def equivariant_vm(o, e1, e2=None):
        """o [..., K, 8] -> (logit, mu, kappa); means are complex-linear in the reference directions e1, e2 [..., 2]."""
        logit, kraw, c = o[..., 0], o[..., 1], o[..., 2:]
        e1 = e1[..., None, :]
        e2 = torch.zeros_like(e1) if e2 is None else e2[..., None, :]
        re = c[..., 0] * e1[..., 0] - c[..., 1] * e1[..., 1] + c[..., 2] * e2[..., 0] - c[..., 3] * e2[..., 1] + c[..., 4]
        im = c[..., 0] * e1[..., 1] + c[..., 1] * e1[..., 0] + c[..., 2] * e2[..., 1] + c[..., 3] * e2[..., 0] + c[..., 5]
        return logit, bounded_atan2(im, re, eps), (F.softplus(kraw) + 0.05).clamp_max(3000.0)

    n = 0
    for m in list(sys.modules.values()):
        if m is not None and getattr(m, 'equivariant_vm', None) is old_vm:
            m.equivariant_vm = equivariant_vm
            n += 1
    fourier = P.fourier

    def flow_raw(self, g, zs, cs, ref, refw, pool):
        o = self.phi_flow(torch.cat((g, fourier(zs.to(self.dt)), cs.to(self.dt)[..., None], refw.to(self.dt)[..., None]), -1))
        c = o[..., :6]
        e1, e2 = ref.to(self.dt), pool.to(self.dt)
        re = c[..., 0] * e1[..., 0] - c[..., 1] * e1[..., 1] + c[..., 2] * e2[..., 0] - c[..., 3] * e2[..., 1] + c[..., 4]
        im = c[..., 0] * e1[..., 1] + c[..., 1] * e1[..., 0] + c[..., 2] * e2[..., 1] + c[..., 3] * e2[..., 0] + c[..., 5]
        return o[..., 6:], bounded_atan2(im, re, eps)
    P.PRET.flow_raw = flow_raw
    print(f'[atb90] backward bound eps {eps} at {SITES}; equivariant_vm replaced in {n} modules', flush=True)
    return n
