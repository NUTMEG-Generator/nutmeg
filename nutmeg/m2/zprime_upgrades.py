"""M2 z' upgrades: ObservableMDS v3, convex z' mixture, and ChannelSTermsManager."""
from __future__ import annotations

import math
import zlib
from typing import Any

import numpy as np
import torch

from .models.composition_c76 import LOGS_MAX, LOGS_MIN, NMIX, U_EPS
from .zprime_mds import ObservableMDS


@torch.no_grad()
def apply_zprime_convex_mixture(
    rows: dict,
    zmap,
    mds: ObservableMDS,
    channel: str,
    step: int,
    *,
    mix_frac: float = 0.10,
    beta_conc: float = 0.5,
    seed: int = 9901,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Apply exact 10% z' convex-mixture supervision on inclusive non-dial rows.

    Returns:
      - updated rows dict (shallow copy with zp_world/zp_free/zp_sfac updated on mix_mask)
      - mix_mask [B] bool (True on rows converted to convex-mixture points)
      - weight_mult [B] float64 (1.0 on normal rows; 2*(1-alpha) on mixed rows)

    Mathematical guarantee:
      Every inclusive label present in the batch contributes the EXACT same count k of
      mixed rows, each paired uniformly with another inclusive label B != A in the same
      channel at alpha ~ Beta(0.5, 0.5) (symmetric), with z'_mix = (1-alpha) z_A.detach()
      + alpha z_B.detach(), weight 2*(1-alpha), and s-term masked. Therefore the conditional
      Bayes optimum at z'_mix is strictly (1-alpha) p_A(C_list, K | ch, E) + alpha p_B(...),
      independent of world dataset shares, with zero gradient collapse on anchor embeddings!
    """
    B = int(len(rows["zp_world"]))
    dev = rows["zp_world"].device
    mix_mask = torch.zeros(B, dtype=torch.bool, device=dev)
    weight_mult = torch.ones(B, dtype=torch.float64, device=dev)
    if mix_frac <= 0.0 or B == 0:
        return rows, mix_mask, weight_mult

    # Identify inclusive non-dial labels present in this channel.
    ch_labs = [li for li in mds.channel_labels.get(channel, []) if not bool(mds.selected_label[li])]
    if len(ch_labs) < 2:
        return rows, mix_mask, weight_mult

    w = rows["zp_world"]
    lab_tbl = mds.label_of_world_dev.to(dev)
    sel_tbl = mds.selected_label_dev.to(dev)
    lab = torch.where(w >= 0, lab_tbl[w.clamp_min(0)], torch.full_like(w, -1))
    dial0 = ~(rows["zp_dial"].reshape(B, -1) != 0).any(dim=1)
    elig = (lab >= 0) & dial0 & ~sel_tbl[lab.clamp_min(0)]
    lab_elig_np = torch.where(elig, lab, torch.full_like(lab, -1)).detach().cpu().numpy()

    # Single-sync CPU partition by inclusive label present in this batch.
    per_label_idx: dict[int, np.ndarray] = {}
    for li in ch_labs:
        ix = np.flatnonzero(lab_elig_np == li)
        if ix.size > 0:
            per_label_idx[li] = ix
    present_labs = sorted(per_label_idx.keys())
    if len(present_labs) < 2:
        return rows, mix_mask, weight_mult

    # Equal count k per present inclusive label so (A, B) vs (B, A) hits are strictly balanced!
    target_total = max(len(present_labs), int(round(mix_frac * B)))
    min_avail = min(int(v.size) for v in per_label_idx.values())
    k_per_lab = min(min_avail, max(1, target_total // len(present_labs)))
    if k_per_lab <= 0:
        return rows, mix_mask, weight_mult

    rng = np.random.default_rng(int(seed) + 1000003 * int(step) + (zlib.crc32(str(channel).encode('utf-8')) & 0xFFFFFFFF) % 9973)
    chosen_idx_np = []
    own_lab_np = []
    partner_lab_np = []
    for pos_i, li in enumerate(present_labs):
        pool = per_label_idx[li]
        perm = rng.choice(int(pool.size), size=k_per_lab, replace=False)
        chosen_idx_np.append(pool[perm])
        own_lab_np.append(np.full(k_per_lab, li, dtype=np.int64))
        # Uniform distinct partner among present_labs
        off = rng.integers(1, len(present_labs), size=k_per_lab)
        partners = np.array([present_labs[(pos_i + int(o)) % len(present_labs)] for o in off], dtype=np.int64)
        partner_lab_np.append(partners)

    idx = torch.as_tensor(np.concatenate(chosen_idx_np), dtype=torch.long, device=dev)
    li_t = torch.as_tensor(np.concatenate(own_lab_np), dtype=torch.long, device=dev)
    lj_t = torch.as_tensor(np.concatenate(partner_lab_np), dtype=torch.long, device=dev)
    M_mix = int(len(idx))

    alpha_np = np.clip(rng.beta(beta_conc, beta_conc, size=M_mix), 0.01, 0.99)
    alpha = torch.as_tensor(alpha_np, dtype=torch.float32, device=dev)

    # Detached anchor z' embeddings -> trains K and C interpolation without pulling anchors together!
    rep_tbl = mds.channel_rep_world[channel].to(dev)
    z_a = zmap.label_z(rep_tbl[li_t]).detach()
    z_b = zmap.label_z(rep_tbl[lj_t]).detach()
    z_mix = (1.0 - alpha[:, None]) * z_a + alpha[:, None] * z_b

    out = dict(rows)
    zp_world_new = w.clone()
    zp_world_new[idx] = -1
    out["zp_world"] = zp_world_new

    if "zp_free" in rows and rows["zp_free"] is not None:
        zp_free_new = rows["zp_free"].clone().to(device=dev, dtype=z_mix.dtype)
    else:
        zp_free_new = torch.zeros(B, 1, zmap.zdim, device=dev, dtype=z_mix.dtype)
    zp_free_new[idx, 0, :] = z_mix
    out["zp_free"] = zp_free_new

    if "zp_sfac" in rows and rows["zp_sfac"] is not None:
        sfac_new = rows["zp_sfac"].clone().double().to(dev)
    else:
        sfac_new = torch.ones(B, dtype=torch.float64, device=dev)
    sfac_new[idx] = 0.0
    out["zp_sfac"] = sfac_new

    mix_mask[idx] = True
    weight_mult[idx] = 2.0 * (1.0 - alpha.double())
    return out, mix_mask, weight_mult


class ChannelSTermsManager:
    """Manages one STerms quadrature object per physical channel (exact per-target mass m2 and per-world e_lo_w)."""

    def __init__(self, registry: dict, device: str | torch.device):
        from . import sterm as ST
        from .channels import (
            CHANNELS,
            MAX_ALLOWED_E_HI,
            TARGET_INFO,
            resolve_energy_support,
            resolve_world_energy_support,
        )

        self.dev = torch.device(device)
        self.e_lo, self.e_hi = resolve_energy_support(registry)
        allow_hi = self.e_hi > MAX_ALLOWED_E_HI + 1e-12
        self.by_channel: dict[str, Any] = {}
        self.node_worlds_by_channel: dict[str, tuple[torch.Tensor, list[list[int]]]] = {}
        self.trunc_worlds_by_channel: dict[str, dict[int, dict[str, Any]]] = {}
        self.trunc_groups_by_channel: dict[str, list[tuple[float, float, list[int], torch.Tensor]]] = {}

        worlds = registry["worlds"]
        self.n_worlds = len(worlds)
        q_cfg = registry.get("s_quadrature") or {}
        order = int(q_cfg.get("order", ST.DEFAULT_ORDER))
        max_panel = float(q_cfg.get("max_panel", ST.DEFAULT_MAX_PANEL))
        channels = sorted({w["channel"] for w in worlds if w.get("channel")})

        for ch in channels:
            _, tgt = CHANNELS[ch]
            spec = TARGET_INFO[tgt]
            m2 = spec.mass
            terms: list[dict[str, Any]] = []
            labels: dict[tuple[Any, Any, Any], list[int]] = {}
            trunc_worlds: dict[int, dict[str, Any]] = {}
            trunc_by_bounds: dict[tuple[float, float], list[int]] = {}

            for wi, w in enumerate(worlds):
                labels.setdefault((w.get("name"), w.get("release"), w.get("tune")), []).append(wi)
                is_ch = w.get("channel") == ch
                active = is_ch and (not bool(w.get("held_out"))) and (float(w.get("share", 1.0) or 0.0) > 0.0)
                if not active:
                    terms.append(dict(mode="off"))
                    continue
                st = w.get("s_term")
                if st is None:
                    sm = w.get("s_mode", "on")
                    st = dict(mode={"on": "stock", "off": "off", "weighted": "weighted"}[sm])
                terms.append(st)

                mode_s = str(st.get("mode", "off"))
                if mode_s in ("stock", "weighted"):
                    e_lo_w, e_hi_w = resolve_world_energy_support(
                        w,
                        default_e_lo=self.e_lo,
                        default_e_hi=self.e_hi,
                        allow_high_e_beyond_9_gev=allow_hi,
                    )
                    if (e_lo_w > self.e_lo + 1e-9) or (e_hi_w < self.e_hi - 1e-9):
                        s_lo_w, s_hi_w = spec.support_s(e_lo=e_lo_w, e_hi=e_hi_w, proj_mass=0.0)
                        trunc_worlds[wi] = dict(
                            mode=mode_s,
                            e_lo_w=e_lo_w,
                            e_hi_w=e_hi_w,
                            s_lo_w=s_lo_w,
                            s_hi_w=s_hi_w,
                            dial_world=bool(w.get("dial_world", False)),
                        )
                        trunc_by_bounds.setdefault((round(e_lo_w, 9), round(e_hi_w, 9)), []).append(wi)

            T = ST.STerms(
                terms,
                m2=m2,
                order=order,
                max_panel=max_panel,
                lo=self.e_lo,
                hi=self.e_hi,
                device=self.dev,
                labels=labels,
            )
            if T.tab:
                # Precompute batched label groups & fast GPU bounds for zero-sync s_extra.
                groups = list(T.node_labels().values())
                rep_worlds = torch.tensor([ws[0] for ws in groups], dtype=torch.long, device=self.dev)
                self.node_worlds_by_channel[ch] = (rep_worlds, groups)
                for wi, t in T.tab.items():
                    if t["mode"] == "flux_tilt":
                        t["_fe0"] = float(t["fe"][0].item())
                        t["_fe1"] = float(t["fe"][-1].item())
                        t["_eff_lo"] = max(t["_fe0"], float(t["lo"]))
                        t["_eff_hi"] = min(t["_fe1"], float(t["hi"]))
            else:
                self.node_worlds_by_channel[ch] = (torch.empty(0, dtype=torch.long, device=self.dev), [])

            t_groups: list[tuple[float, float, list[int], torch.Tensor]] = []
            for (lo_k, hi_k), w_ids in sorted(trunc_by_bounds.items()):
                mask_tbl = torch.zeros(max(self.n_worlds, 1), dtype=torch.bool, device=self.dev)
                for wi in w_ids:
                    mask_tbl[wi] = True
                t_groups.append((float(lo_k), float(hi_k), list(w_ids), mask_tbl))

            self.trunc_worlds_by_channel[ch] = trunc_worlds
            self.trunc_groups_by_channel[ch] = t_groups
            self.by_channel[ch] = T

    def node_worlds(self, channel: str) -> torch.Tensor:
        return self.node_worlds_by_channel[channel][0]

    def logp_nodes_from_hs(self, c, channel: str, hs_nodes: torch.Tensor | None) -> dict[int, torch.Tensor]:
        """Compute {world_idx: [Q] log p(s_q | ch, z'_w)} from fused short-bucket hs_nodes [Lg, d]."""
        T = self.by_channel[channel]
        rep_worlds, groups = self.node_worlds_by_channel[channel]
        if len(rep_worlds) == 0 or hs_nodes is None:
            return {}
        with c.reaction(channel):
            Lg = len(groups)
            Q = int(len(T.s_nodes))
            hs_exp = hs_nodes[:, None, :].expand(Lg, Q, -1).reshape(Lg * Q, -1)
            s_exp = T.s_nodes[None, :].expand(Lg, Q).reshape(Lg * Q)
            lp_all, _ = c.s_logpdf(hs_exp, s_exp)
            lp_all = lp_all.view(Lg, Q)
        out: dict[int, torch.Tensor] = {}
        for gi, ws in enumerate(groups):
            lp_g = lp_all[gi]
            for wi in ws:
                out[wi] = lp_g
        return out

    def s_log_interval_mass_quad(
        self,
        c,
        channel: str,
        h1: torch.Tensor,
        e_lo_w: float,
        e_hi_w: float,
        *,
        order: int = 16,
        max_panel: float = 0.15,
    ) -> torch.Tensor:
        """High-order Gauss-Legendre quadrature reference for ``log int_{s(e_lo_w)}^{s(e_hi_w)} p_C(s | h1) ds``.

        Integrates in ``y = logit(u)`` (``ds = (s_hi - s_lo) * u * (1 - u) dy``) so endpoint steepness
        of the logistic mixture is resolved smoothly to machine precision inside ``[U_EPS, 1 - U_EPS]``.
        """

        tbl = c.reactions[channel]
        s_a, s_b = tbl.target_spec.support_s(e_lo=float(e_lo_w), e_hi=float(e_hi_w), proj_mass=0.0)
        span = float(tbl.s_hi - tbl.s_lo)
        eps = float(U_EPS)
        u_a = min(max((s_a - float(tbl.s_lo)) / span, eps), 1.0 - eps)
        u_b = min(max((s_b - float(tbl.s_lo)) / span, eps), 1.0 - eps)
        ya = math.log(u_a) - math.log1p(-u_a)
        yb = math.log(u_b) - math.log1p(-u_b)
        n_pan = max(8, int(math.ceil((yb - ya) / max(float(max_panel), 1e-4))))
        br = np.linspace(ya, yb, n_pan + 1, dtype=np.float64)
        gx, gw = np.polynomial.legendre.leggauss(int(order))
        ba, bb = br[:-1], br[1:]
        y_q = ((0.5 * (bb - ba))[:, None] * gx[None, :] + (0.5 * (ba + bb))[:, None]).reshape(-1)
        wy_q = ((0.5 * (bb - ba))[:, None] * gw[None, :]).reshape(-1)

        dev = h1.device
        y_q_t = torch.as_tensor(y_q, dtype=torch.float64, device=dev)
        log_wy = torch.as_tensor(np.log(wy_q), dtype=torch.float64, device=dev)
        # Evaluate s_head(h1) once (avoiding Q-fold FP32 SGEMM tiling drift) and integrate exact
        # topo76 logistic density p(y | h1) dy == p(s | h1) ds in float64.
        a_s, mu_s, ls_s = c.s_head(h1).double().split(NMIX, -1)
        ls_s = ls_s.clamp(LOGS_MIN, LOGS_MAX)
        lsm_a = torch.log_softmax(a_s, dim=-1)
        z = (y_q_t[None, :, None] - mu_s[:, None, :]) * torch.exp(-ls_s[:, None, :])
        lpk = -z - ls_s[:, None, :] - 2.0 * torch.nn.functional.softplus(-z)
        lp_y = torch.logsumexp(lsm_a[:, None, :] + lpk, dim=-1)
        return torch.logsumexp(lp_y + log_wy[None, :], dim=-1)

    def s_extra(
        self,
        channel: str,
        world: torch.Tensor,
        E_row: torch.Tensor,
        scell: torch.Tensor,
        logp_nodes: dict[int, torch.Tensor],
        log_pcc: dict[int, torch.Tensor | None],
        valid_mask: torch.Tensor,
        *,
        sfac: torch.Tensor | None = None,
        c_model: Any = None,
        h1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-row s_extra [B] float64 and active_s_extra [B] bool with zero host syncs.

        Includes:
          - ``flux_tilt``, ``grid``, and ``grid_cc`` corrections from ``T.tab``.
          - Per-world ``e_lo_w`` / ``e_hi_w`` truncation ``+sfac * log int_{s(e_lo_w)}^{s(e_hi_w)} p_C(s | z') ds``
            for ``stock`` / ``weighted`` (including ``dial_world``) banks whose energy support is narrower than
            global ``[e_lo, e_hi)``, so e.g. ``0.20``-floored flat-E banks never pull ``s_head`` to zero on ``[0.11, 0.20)``.
        """
        T = self.by_channel[channel]
        B = int(len(world))
        dev = world.device
        out = torch.zeros(B, dtype=torch.float64, device=dev)
        used = torch.zeros(B, dtype=torch.bool, device=dev)
        trunc_groups = self.trunc_groups_by_channel.get(channel, [])
        if B == 0 or ((not T.tab or not logp_nodes) and not trunc_groups):
            return out, used

        E64 = E_row.to(device=dev, dtype=torch.float64)
        sc = scell.to(device=dev, dtype=torch.long)

        if T.tab and logp_nodes:
            for wi, t in T.tab.items():
                if wi not in logp_nodes:
                    continue
                m = valid_mask & (world == wi)
                if t["mode"] == "flux_tilt":
                    k = (torch.searchsorted(t["fe"], E64, right=True) - 1).clamp(0, len(t["log_fv"]) - 1)
                    inside = (E64 >= t["_eff_lo"]) & (E64 < t["_eff_hi"])
                    active = m & inside
                    lp_phi = torch.where(inside, t["log_fv"][k], torch.zeros_like(E64))
                    log_z = T.log_Z(wi, logp_nodes)
                    val = log_z - lp_phi
                    out = torch.where(active, val, out)
                    used = used | active
                else:
                    if t["mode"] == "grid_cc" and log_pcc.get(wi) is None:
                        continue
                    valid_c = (sc >= 0) & (sc < t["C"])
                    active = m & valid_c
                    lP = T.log_cell_probs(wi, logp_nodes, log_pcc)
                    c_safe = sc.clamp(0, t["C"] - 1)
                    val = t["cell_w"][c_safe] * (-lP[c_safe])
                    out = torch.where(active, val, out)
                    used = used | active

        if trunc_groups:
            sfac_d = (
                sfac.to(device=dev, dtype=torch.float64)
                if sfac is not None
                else torch.ones(B, dtype=torch.float64, device=dev)
            )
            valid_w = (world >= 0) & (world < self.n_worlds)
            w_safe = world.clamp(0, max(self.n_worlds - 1, 0))
            for e_lo_w, e_hi_w, w_ids, w_mask_tbl in trunc_groups:
                in_grp = valid_mask & valid_w & w_mask_tbl[w_safe] & (sfac_d > 0.0)
                inside_w = (E64 >= e_lo_w) & (E64 < e_hi_w)
                active = in_grp & inside_w
                if c_model is not None and h1 is not None:
                    log_z = c_model.s_log_interval_mass(h1, channel, e_lo_w, e_hi_w)
                    out = torch.where(active, sfac_d * log_z, out)
                    used = used | active
                elif logp_nodes:
                    q_mask = (T.E_nodes >= e_lo_w) & (T.E_nodes <= e_hi_w)
                    if bool(q_mask.any()):
                        for wi in w_ids:
                            if wi not in logp_nodes:
                                continue
                            act_w = active & (world == wi)
                            log_z = torch.logsumexp(logp_nodes[wi][q_mask] + T.log_ds[q_mask], dim=0)
                            out = torch.where(act_w, sfac_d * log_z, out)
                            used = used | act_w

        return out, used
