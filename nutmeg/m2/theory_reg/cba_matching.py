"""Matched cross-channel LFU and Charge-Symmetry CBA loss helpers for T2 regularization."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import torch
import torch.nn.functional as F

from nutmeg.theory import multichan_priors as _multichan_priors

from .config import MUON_MASS_GEV, TheoryRegularizerConfig, _huber_sq


class _CBAMatchingMixin:
    """Mixin providing matched LFU and charge-symmetry CBA losses for M2TheoryRegularizerManager."""

    cfg: TheoryRegularizerConfig

    def _matched_lfu_cba_loss(self, b_mu: Mapping[str, Any], b_e: Mapping[str, Any], *, has_abs: bool) -> torch.Tensor:
        """Exact matched-cell (C, B, A) LFU penalty between nu_mu and nu_e."""
        dev = b_mu["cba"].device
        if b_mu.get("kind") == "tc" and b_e.get("kind") == "tc":
            ia, ib = _multichan_priors.match_born_cells(b_mu["op"], b_e["op"])
            if int(ia.numel()) == 0:
                return torch.zeros((), dtype=torch.float64, device=dev)
            loss, _ = _multichan_priors.lfu_cba_penalty(
                b_mu["cba"][ia],
                b_mu["cov_cba"][ia],
                b_e["cba"][ib],
                b_e["cov_cba"][ib],
                b_mu["op"].cell_q[ia],
                b_mu["op"].cell_w[ia],
                profile_scale=(not has_abs),
                huber_delta=float(self.cfg.t2_huber_delta),
                reduction="mean",
            )
            return loss.double()

        k_mu = b_mu.get("key_to_idx", {})
        k_e = b_e.get("key_to_idx", {})
        shared = sorted(set(k_mu.keys()) & set(k_e.keys()))
        if not shared:
            return torch.zeros((), dtype=torch.float64, device=dev)
        ia = torch.tensor([k_mu[k] for k in shared], dtype=torch.long, device=dev)
        ib = torch.tensor([k_e[k] for k in shared], dtype=torch.long, device=dev)
        cba_mu, cov_mu = b_mu["cba"][ia], b_mu["cov_cba"][ia]
        cba_e, cov_e = b_e["cba"][ib], b_e["cov_cba"][ib]
        if not has_abs:
            s = (cba_e[:, 0].detach().sum() / cba_mu[:, 0].detach().sum().clamp_min(1e-12)).clamp(0.5, 2.0)
            cba_mu = cba_mu * s
            cov_mu = cov_mu * (s * s)
        # Exact C equality + O(m_mu^2 / (Q^2 + m_mu^2)) slack on B, A
        q = b_mu["q_t"][ia]
        w = b_mu["w_t"][ia]
        q2 = (q * q - w * w).clamp_min(0.05)
        m2 = MUON_MASS_GEV * MUON_MASS_GEV
        sl_ba = m2 / (q2 + m2)
        diff = cba_mu - cba_e
        std = (cov_mu[:, [0, 1, 2], [0, 1, 2]] + cov_e[:, [0, 1, 2], [0, 1, 2]]).clamp_min(1e-18).sqrt()
        scale = 0.5 * (cba_mu.detach().abs() + cba_e.detach().abs())
        margin = torch.stack([0.02 * scale[:, 0], sl_ba * scale[:, 1], sl_ba * scale[:, 2]], dim=-1)
        z = F.relu(diff.abs() - margin) / std
        return _huber_sq(z, float(self.cfg.t2_huber_delta)).mean()

    def _matched_csym_cba_loss(
        self,
        b_nu: Mapping[str, Any],
        b_nb: Mapping[str, Any],
        *,
        isospin_asym: float,
        has_abs: bool,
    ) -> torch.Tensor:
        """Exact finite-m_l Charge Symmetry penalty on (C, B, A) between nu and nubar.

        Enforces exact finite-m_l identities:
          1. C_nu == alpha * C_nubar
          2. (A_nu - alpha * A_nubar) + [w (Q^2 + m_l^2) / (2 Q^2)] * (B_nu - alpha * B_nubar) == 0
          3. |B_nu - alpha * B_nubar| <= 2 |q| C_avg
        with alpha = 1.0 when ``has_abs=True`` and a single profiled global ratio ``alpha in [1/3, 3]``
        on normalized-only banks!
        """
        dev = b_nu["cba"].device
        if b_nu.get("kind") == "tc" and b_nb.get("kind") == "tc":
            ia, ib = _multichan_priors.match_born_cells(b_nu["op"], b_nb["op"])
            if int(ia.numel()) == 0:
                return torch.zeros((), dtype=torch.float64, device=dev)
            # Group by scalar lepton mass m_l (CC vs NC) since charge_symmetry_cba_penalty takes scalar m_l
            ml_vec = b_nu["op"].cell_m_l[ia]
            uniq_ml = torch.unique(ml_vec)
            sub_losses = []
            for m_u in uniq_ml:
                sel = (ml_vec - m_u).abs() <= 1e-9
                ia_s, ib_s = ia[sel], ib[sel]
                if int(ia_s.numel()) == 0:
                    continue
                l_s, _ = _multichan_priors.charge_symmetry_cba_penalty(
                    b_nu["cba"][ia_s],
                    b_nu["cov_cba"][ia_s],
                    b_nb["cba"][ib_s],
                    b_nb["cov_cba"][ib_s],
                    b_nu["op"].cell_q[ia_s],
                    b_nu["op"].cell_w[ia_s],
                    m_l=float(m_u.item()),
                    isospin_asym=float(isospin_asym),
                    profile_scale=(not has_abs),
                    huber_delta=float(self.cfg.t2_huber_delta),
                    reduction="mean",
                )
                sub_losses.append(l_s.double())
            return torch.stack(sub_losses).mean() if sub_losses else torch.zeros((), dtype=torch.float64, device=dev)

        k_nu = b_nu.get("key_to_idx", {})
        k_nb = b_nb.get("key_to_idx", {})
        shared = sorted(set(k_nu.keys()) & set(k_nb.keys()))
        if not shared:
            return torch.zeros((), dtype=torch.float64, device=dev)
        ia = torch.tensor([k_nu[k] for k in shared], dtype=torch.long, device=dev)
        ib = torch.tensor([k_nb[k] for k in shared], dtype=torch.long, device=dev)
        cba_nu, cov_nu = b_nu["cba"][ia], b_nu["cov_cba"][ia]
        cba_nb, cov_nb = b_nb["cba"][ib], b_nb["cov_cba"][ib]
        if not has_abs:
            alpha = (cba_nu[:, 0].detach().sum() / cba_nb[:, 0].detach().sum().clamp_min(1e-12)).clamp(1.0 / 3.0, 3.0)
            cba_nb = cba_nb * alpha
            cov_nb = cov_nb * (alpha * alpha)

        q = b_nu["q_t"][ia]
        w = b_nu["w_t"][ia]
        ml = b_nu["ml_t"][ia]
        q2 = (q * q - w * w).clamp_min(1e-6)
        coeff = w * (q2 + ml * ml) / (2.0 * q2)

        d_cba = cba_nu - cba_nb
        cov_d = cov_nu + cov_nb
        # Identity 1: C_nu == C_nubar
        r1 = d_cba[:, 0]
        s1 = cov_d[:, 0, 0].clamp_min(1e-18).sqrt()
        sl1 = float(isospin_asym) * 0.5 * (cba_nu[:, 0].detach().abs() + cba_nb[:, 0].detach().abs())
        z1 = F.relu(r1.abs() - sl1) / s1

        # Identity 2: dA + coeff * dB == 0
        r2 = d_cba[:, 2] + coeff * d_cba[:, 1]
        v2 = (
            cov_d[:, 2, 2]
            + 2.0 * coeff * cov_d[:, 1, 2]
            + coeff * coeff * cov_d[:, 1, 1]
        ).clamp_min(1e-18)
        sl2 = float(isospin_asym) * 0.5 * (
            (cba_nu[:, 2] + coeff * cba_nu[:, 1]).detach().abs()
            + (cba_nb[:, 2] + coeff * cba_nb[:, 1]).detach().abs()
        )
        z2 = F.relu(r2.abs() - sl2) / v2.sqrt()

        # Identity 3: |B_nu - B_nubar| <= 2 |q| C_avg
        c_avg = 0.5 * (cba_nu[:, 0] + cba_nb[:, 0]).clamp_min(0.0)
        r3 = F.relu(d_cba[:, 1].abs() - (2.0 * q + 2.0 * float(isospin_asym) * q) * c_avg)
        s3 = cov_d[:, 1, 1].clamp_min(1e-18).sqrt()
        z3 = r3 / s3

        d = float(self.cfg.t2_huber_delta)
        return (_huber_sq(z1, d).mean() + _huber_sq(z2, d).mean() + _huber_sq(z3, d).mean()) / 3.0

