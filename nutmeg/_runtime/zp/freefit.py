"""Free-z′ fit support (front E, 23 Nov 2026; separate from base G4 and from the trainer).

attach_free(zmap, z0): registers a 16-number parameter zmap.free_u (initial value z0) and routes every FREE row
(zp_world == -1) through it: z′ = free_u for those rows; labelled rows are unchanged. With zmap registered on K only
(install_k) and held unregistered by C (install_c), K's parameter list gains exactly free_u and C's gains nothing.
freeze_all_but_free(ctx): requires_grad False on every K and C parameter except free_u (the solver collects requires_grad).
free_rows(rows, zmap): rows + payload columns for free rows (world -1, dials 0, free 0 placeholder; no zp_sel: inclusive;
no zp_sfac: the stock s term).
label_mean(zmap, worlds): mean of the label points of the given registry entries (the default start)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .install import add_payload


def attach_free(zmap, z0):
    assert not hasattr(zmap, 'free_u'), 'free_u already attached'
    z0 = torch.as_tensor(z0, dtype=zmap.e_name.weight.dtype, device=zmap.e_name.weight.device).reshape(-1).clone()
    assert z0.numel() == zmap.zdim, (z0.shape, zmap.zdim)
    zmap.register_parameter('free_u', nn.Parameter(z0))
    cls_forward = type(zmap).forward

    def forward(world, dial, free=None):
        B = len(world)
        return cls_forward(zmap, world, dial, zmap.free_u[None, :].expand(B, -1))

    zmap.forward = forward                 # instance attribute: nn.Module.__call__ dispatches to it
    return zmap.free_u


def freeze_all_but_free(ctx):
    for m in (ctx.k, ctx.c):
        for n, p in m.named_parameters():
            p.requires_grad_(n.endswith('free_u'))
    kp = [n for n, p in ctx.k.named_parameters() if p.requires_grad]
    cp = [n for n, p in ctx.c.named_parameters() if p.requires_grad]
    assert kp == ['zp_map.free_u'] and cp == [], (kp, cp)
    return kp


def free_rows(rows, zmap):
    return add_payload(rows, -1, zmap.ndial, zmap.zdim)


@torch.no_grad()
def label_mean(zmap, worlds):
    w = torch.as_tensor(list(worlds), dtype=torch.long, device=zmap.e_name.weight.device)
    return zmap.label_z(w).mean(0)


_LIFTED = {}


def lift_chooser_detach():
    """FREE-z′ FIT PROCESSES ONLY (never training): the order chooser's feature builders (chooser63.features, used by pret63c,
    and pret65f.features) detach every upstream input, so autograd misses how K's per-event vector (where z′ enters) moves the
    order term ce63. Replace both module attributes by exact copies without .detach(): identical forward values, exact
    gradient to z′. Returns the patched names. Idempotent."""
    import chooser63 as CH
    import pret65f as P65
    en50 = CH.en50
    if _LIFTED:
        return sorted(_LIFTED)

    def features63(g_prev, prev4, rec, logMu, b, cnt, t, nrem, tok_dep, s, dt):
        b = b.double()
        x = (g_prev.to(dt), prev4.to(dt), rec.to(dt), logMu.to(dt)[:, None],
             en50.b_scalar(b).to(dt)[:, None], en50.b_fourier(b).to(dt), torch.log1p(cnt.to(dt)),
             (t.to(dt) / 10)[:, None], (nrem.to(dt) / 10)[:, None], tok_dep.to(dt), s.to(dt))
        return torch.cat(x, -1)

    fin = P65._fin
    en50f = P65.en50

    def features65(g_prev, prev4, rec, logMu, bA, bL, cnt, t, X, s_left, look, s, dt):
        bA, bL = fin(bA.double()), fin(bL.double())
        x = (g_prev.to(dt), prev4.to(dt), rec.to(dt), logMu.to(dt)[:, None],
             en50f.b_scalar(bA).to(dt)[:, None], en50f.b_fourier(bA).to(dt), en50f.b_scalar(bL).to(dt)[:, None],
             en50f.b_fourier(bL).to(dt), torch.log1p(cnt.to(dt)), (t.to(dt) / 10)[:, None],
             torch.stack((X[:, 0].to(dt) / 20, X[:, 1].to(dt) / 40, X[:, 2].to(dt), X[:, 3].to(dt)), -1),
             (s_left.to(dt) / 32)[:, None], look.to(dt)[:, None], s.to(dt))
        return torch.cat(x, -1)

    _LIFTED['chooser63.features'] = CH.features; CH.features = features63
    _LIFTED['pret65f.features'] = P65.features; P65.features = features65
    return sorted(_LIFTED)


def restore_chooser_detach():
    import chooser63 as CH
    import pret65f as P65
    if _LIFTED:
        CH.features = _LIFTED.pop('chooser63.features'); P65.features = _LIFTED.pop('pret65f.features')
