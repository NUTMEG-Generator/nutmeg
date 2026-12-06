"""Test 21c follow-up (2026-10-26): all-step BRC Stage A with a different POLAR code -- a NEW file; test23's modules
are unchanged and only imported.

``PolarStageABRC`` wraps one test23 ``StageABRC`` (``inner``; same constructor kwargs, same encoder/GRU/MoL heads, same
z coordinate and frame features) and changes only the second block coordinate of every split:
  polar="mercator"  c_i = u_i, the Mercator polar of slot i about the projectile direction in R_i's rest frame
                    (log resolution at the forward pole, like the V10 chart);
  polar="tlin"      c_i = log Y' + 2u + Y' sigmoid(2u) with Y' = Y * LAMBDA_T / lam (test23's t-code at another lambda).
The c-head still receives log Y' (log Y for "mercator") as a feature. Sampling is ``StageABRC.sample`` with the inverse
polar map swapped in. Standardization (loc/scale) lives in ``inner``'s buffers. No species logic.
Checkpoint: {"model_class": "PolarStageABRC", "options": <StageABRC kwargs>, "polar": {"polar": ..., "lam": ...}}.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from . import full_event_cm_brc as brc
from .full_event_cm_brc_stage_a import StageABRC
from .full_event_cm_invariants_first import mol_sample, mol_split


class PolarStageABRC(nn.Module):
    kind = "brc_mol_polar"

    def __init__(self, context_width, capacity, n_modes, *, polar="mercator", lam=None, **options):
        super().__init__()
        if polar not in ("mercator", "tlin"):
            raise ValueError("unknown polar code")
        if polar == "tlin" and not (lam and lam > 0):
            raise ValueError("tlin polar code needs a positive lambda")
        self.polar, self.lam = polar, (float(lam) if lam else None)
        self.inner = StageABRC(context_width, capacity, n_modes, **options)
        self.K_steps = self.inner.K_steps

    def log_y_scale(self):
        return 0.0 if self.polar == "mercator" else math.log(brc.LAMBDA_T / self.lam)

    def to_c(self, u, logY):
        """Block polar code from the Mercator polar u and test23's log Y (lambda = LAMBDA_T)."""
        if self.polar == "mercator":
            return u
        logYp = logY + self.log_y_scale()
        return logYp + 2 * u + torch.exp(logYp) * torch.sigmoid(2 * u)

    def to_u(self, c, Y):
        if self.polar == "mercator":
            return c
        return brc.u_from_tlin(c, Y * math.exp(self.log_y_scale()))

    def nll(self, enc_inputs, roles, z, u, present, frame, logY):
        """Per-row NLL and per-split parts; u = Mercator polar per split (truth, teacher forcing)."""
        tokens, s = self.inner.encoder(*enc_inputs)
        c = self.to_c(u.double(), logY.double()).masked_fill(~present[..., 1], 0)   # absent: raw zero, as test23
        return self.inner.nll(tokens, s, roles, z, c, present, frame, (logY.double() + self.log_y_scale()).float())

    @torch.no_grad()
    def sample(self, enc_inputs, roles, present, chart, generator=None):
        """``StageABRC.sample`` with this wrapper's polar code."""
        sh = self.inner
        tokens, s = sh.encoder(*enc_inputs)
        B, M, _ = tokens.shape
        dev = tokens.device
        z = torch.zeros(B, M, dtype=torch.float64, device=dev)
        u = torch.zeros(B, M, dtype=torch.float64, device=dev)
        c = torch.zeros(B, M, dtype=torch.float64, device=dev)
        hidden = None
        K = sh.components
        steps = min(sh.K_steps, M)
        last_present = int(present.any(-1).any(0).nonzero().max()) + 1 if bool(present.any()) else 0
        steps = min(steps, last_present)
        # absent block values fed as in training (standardized raw zero; see full_event_cm_brc_stage_a_fixed.py)
        absent_z = float(-sh.loc[0] / sh.scale[0]); absent_c = float(-sh.loc[1] / sh.scale[1])
        zs_all = torch.full((B, M), absent_z, device=dev); cs_all = torch.full((B, M), absent_c, device=dev)
        for i in range(steps):
            sc = brc.block_scalars(z, u, chart["fixed_mass"], chart["mass_lower"], chart["variable"], chart["reference"],
                                   chart["slot_mask"], chart["W"], chart["kmag"], chart.get("s_pair"), upto=i + 1)
            frame = sh._frame_features(sc)
            x = sh._inputs(tokens, s, roles, zs_all, cs_all, present, frame)[:, i:i + 1]
            g, hidden = sh.gru(x, hidden)
            g = g[:, 0]
            zi = mol_sample(*mol_split(sh.head_z(g), K), generator=generator)
            zi = torch.where(present[:, i, 0], zi, torch.full_like(zi, absent_z))
            zs_all[:, i] = zi
            z[:, i] = torch.where(present[:, i, 0], zi.double() * sh.scale[0].double() + sh.loc[0].double(), z[:, i])
            sc = brc.block_scalars(z, u, chart["fixed_mass"], chart["mass_lower"], chart["variable"], chart["reference"],
                                   chart["slot_mask"], chart["W"], chart["kmag"], chart.get("s_pair"), upto=i + 1)
            Yi = sc["Y"][:, i].clamp_min(1e-300)
            logY = torch.log(Yi) + self.log_y_scale()
            ci = mol_sample(*mol_split(sh.head_c(sh._c_input(g, zi, logY, roles[:, i])), K), generator=generator)
            ci = torch.where(present[:, i, 1], ci, torch.full_like(ci, absent_c))
            cs_all[:, i] = ci
            craw = ci.double() * sh.scale[1].double() + sh.loc[1].double()
            u[:, i] = torch.where(present[:, i, 1], self.to_u(craw, Yi), u[:, i])
            c[:, i] = torch.where(present[:, i, 1], craw, c[:, i])
        return z, u, c
