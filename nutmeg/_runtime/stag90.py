"""Test 90 R2 (coordinator 10:20, 19 Nov): start offset of the plain azimuth flow, switch SC_STAG90="a:s" or "a:s:init".
Reference (pret31.py:152-155, flow30.py:80): the conditioner phi_flow ends in a Linear with weight x 0.01 and bias 0 except
bias[4] = 1, so at the start alpha = arg(A e1 + B pool + C) = arg(1) = 0 and every inter-layer shift
s_l = atan2(raw_{o+1}, raw_o + 1) = 0: the data mode of y = wrap(phi - alpha) sits on the seam knot of every layer.
  "a:s"       (function offset, the ordered form) PRET.flow_raw returns alpha - a and the shift pair of every inter-layer
              rotation turned by s, so that y = wrap(phi - alpha + a) and s_l -> s_l + s, in the NLL and in the sampler (both
              go through flow_raw: pret31.py:257, 683; pret59.py:187, 431; pret61.py:302). The model's FUNCTION changes: the
              run's contract carries stag90 = {a, s, mode}, and every evaluation must install the same offsets
              (trainsc90d.build_model does when SC_STAG90 is set; cfg65.build_eval of the reference tree does NOT know it).
  "a:s:init"  (initialisation only, not ordered, not used in R3) the same start written into phi_flow's last bias:
              C = exp(-i a) (bias[4], bias[5] = cos a, -sin a) and the shift pairs (cos s - 1, sin s). The model's function is
              the reference's; nothing else needs to know.
a = s = 0 installs nothing (bitwise the reference). Only the plain flow (phi_flow) is touched; it is the only azimuth spline
flow of G2 / K90 (their state has no t_flow: the T-channel flow of pret32.py:74-114 belongs to the Test 32 / 33 switch class,
which is not in G2's class chain). The pair-partner / composite direction azimuths (pret31.py:171, 279-286: dir_phi) are
von Mises mixtures with no seam."""
import math
import os

import torch

_STATE = {}


def parse(v):
    p = v.split(':')
    return float(p[0]), float(p[1]), (p[2] if len(p) > 2 else 'fn')


def active():
    v = os.environ.get('SC_STAG90', '')
    if not v:
        return False
    a, s, _ = parse(v)
    return a != 0.0 or s != 0.0


def contract_record():
    a, s, mode = parse(os.environ['SC_STAG90'])
    return dict(a=a, s=s, mode=mode)


def install(a, s):
    """Function offset on pret31.PRET.flow_raw (every subclass reaches it through super())."""
    if _STATE.get('fn') is not None:
        assert _STATE['fn'] == (a, s), (_STATE['fn'], a, s)
        return
    import pret31 as P
    old = P.PRET.flow_raw
    ca, sa = math.cos(s), math.sin(s)

    def flow_raw(self, g, zs, cs, ref, refw, pool):
        raw, alpha = old(self, g, zs, cs, ref, refw, pool)
        if s != 0.0:
            o = self.flow_L * 3 * self.flow_K
            parts = [raw[..., :o]]
            for l in range(self.flow_L - 1):                 # the pair (raw_o + 1, raw_{o+1}) turned by s: s_l -> s_l + s
                re, im = raw[..., o + 2 * l] + 1.0, raw[..., o + 2 * l + 1]
                parts.append((ca * re - sa * im - 1.0)[..., None]); parts.append((sa * re + ca * im)[..., None])
            raw = torch.cat(parts, -1)
        if a != 0.0:
            alpha = alpha - a
        return raw, alpha
    P.PRET.flow_raw = flow_raw
    _STATE['fn'] = (a, s)
    print(f'[stag90] function offset a {a} s {s} on pret31.PRET.flow_raw', flush=True)


def init_offsets(mdl, a, s):
    """Initialisation-only form: the same start in phi_flow's last bias."""
    lin = mdl.phi_flow[-1]
    o = 6 + mdl.flow_L * 3 * mdl.flow_K
    with torch.no_grad():
        lin.bias[4] = math.cos(a); lin.bias[5] = -math.sin(a)
        for l in range(mdl.flow_L - 1):
            lin.bias[o + 2 * l] = math.cos(s) - 1.0; lin.bias[o + 2 * l + 1] = math.sin(s)
    print(f'[stag90] initial offsets a {a} s {s} in phi_flow[-1].bias', flush=True)
