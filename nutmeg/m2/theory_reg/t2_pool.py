"""Auxiliary generated-event pool cache for T2/T4 Born + positivity-cone regularization."""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn

from nutmeg.theory import born_basis as _born_basis

from ..brc import brc_kmag, scalar_context
from ..channels import CHANNELS, TARGET_INFO
from ..models.composition_c76 import init_features
from .config import (
    TheoryRegularizerConfig,
    _to_device,
    channel_target_a,
    collect_born_eligible_worlds,
    collect_trained_vertex_worlds,
    resolve_channel_has_abs_rate,
    sample_theory_z_probes,
    world_born_energy_support,
)
from .t2_positivity import (
    _eval_log_sigma_respecting_abs_rate,
    extract_lepton_q_kinematics,
    safe_cuda_multinomial_ctx,
)


class TheoryPoolCache:
    """Periodic EMA-drawn unweighted event pool cache for continuous-z' interior probes (T2/T4)."""

    def __init__(
        self,
        cfg: TheoryRegularizerConfig,
        registry: Mapping[str, Any],
        active_channels: Sequence[str],
        c_model: nn.Module | None = None,
    ):
        self.cfg = cfg
        self.registry = registry
        self.active_channels = list(active_channels)
        self.ch_has_abs_rate = resolve_channel_has_abs_rate(registry, self.active_channels, c_model=c_model)
        # T4-only (azimuthal harmonics) is 100% flux-independent; T2 Born/Cone requires flux-free worlds!
        if cfg.has_mode("interior_born_cone"):
            self.vertex_worlds = collect_born_eligible_worlds(
                registry, has_abs_rate=any(self.ch_has_abs_rate.values())
            )
        else:
            self.vertex_worlds = collect_trained_vertex_worlds(registry)
        self.channels = [ch for ch in cfg.t2_channels if ch in set(self.active_channels)]
        if not self.channels:
            self.channels = list(self.active_channels[: min(2, len(self.active_channels))])
        self.last_refresh_step: int = -10**9
        self.entries: list[dict[str, Any]] = []

    def needs_refresh(self, step: int) -> bool:
        return (not self.entries) or (int(step) - self.last_refresh_step >= int(self.cfg.t2_pool_refresh_every))

    @staticmethod
    def _make_initial_rows_for_energies(
        channel: str,
        tbl,
        e_draws: np.ndarray,
        z_vec_cpu: torch.Tensor,
        ndial: int,
    ) -> dict[str, torch.Tensor]:
        proj, tgt = CHANNELS[channel]
        spec = TARGET_INFO[tgt]
        mt = float(spec.mass)
        e_f64 = np.asarray(e_draws, dtype=np.float64)
        bsz = int(len(e_f64))

        ip4 = np.zeros((bsz, 2, 4), dtype=np.float32)
        ip4[:, 0, 0] = e_f64.astype(np.float32)
        ip4[:, 0, 3] = e_f64.astype(np.float32)
        ip4[:, 1, 0] = np.float32(mt)
        ip4_t = torch.from_numpy(ip4)
        pf64 = ip4_t.double()

        # Match topo76.rows_with_s exact initial-state contract (beam [B, 4], P [B, 4], kmag [B], scalars [B, 2]).
        beam64 = pf64[:, 0, :]
        p_tot64 = pf64.sum(dim=1)
        w64 = (p_tot64[:, 0].square() - p_tot64[:, 1:].square().sum(dim=-1)).clamp_min(1e-12).sqrt()
        basis = np.broadcast_to(np.eye(3, dtype=np.float64)[None, :, :], (bsz, 3, 3)).copy()

        # brc_kmag & scalar_context imported cleanly from nutmeg.m2.brc

        kmag_t = brc_kmag(beam64, p_tot64, w64).float()
        scal_t = scalar_context(pf64[:, 0, 0], w64).float()
        if scal_t.ndim != 2 or int(scal_t.shape[1]) != 2:
            raise ValueError(f"Expected 2-col scalar_context(E_beam, W), got shape {tuple(scal_t.shape)}")

        init_pdg = np.tile(np.array([int(proj), int(tgt)], dtype=np.int64), (bsz, 1))
        init_cls = tbl.initial_classes.detach().cpu().long().unsqueeze(0).expand(bsz, 2).clone()
        init_m = np.tile(np.array([0.0, mt], dtype=np.float32), (bsz, 1))
        init_mask = np.ones((bsz, 2), dtype=bool)
        mg = int(getattr(tbl, "slot_cap", 33))

        z_f = z_vec_cpu.detach().cpu().float().view(1, 1, -1).expand(bsz, 1, -1).clone()
        return dict(
            initial_p4=ip4_t,
            initial_pdg=torch.from_numpy(init_pdg),
            initial_species_id=init_cls,
            initial_masses=torch.from_numpy(init_m),
            initial_mask=torch.from_numpy(init_mask),
            W=w64.float(),
            P=p_tot64.float(),
            basis=torch.from_numpy(basis.astype(np.float32)),
            beam=beam64.float(),
            kmag=kmag_t,
            projectile_index=torch.zeros(bsz, dtype=torch.long),
            scalars=scal_t,
            classes=torch.zeros((bsz, mg), dtype=torch.long),
            modes=torch.zeros((bsz, mg), dtype=torch.long),
            slot_mask=torch.zeros((bsz, mg), dtype=torch.bool),
            variable=torch.zeros((bsz, mg), dtype=torch.bool),
            p=torch.zeros((bsz, mg, 4), dtype=torch.float32),
            zp_world=torch.full((bsz,), -1, dtype=torch.long),
            zp_dial=torch.zeros((bsz, 1, int(ndial)), dtype=torch.float32),
            zp_free=z_f,
            zp_sfac=torch.zeros(bsz, dtype=torch.float64),
        )

    @torch.no_grad()
    def sample_channel_pool(
        self,
        channel: str,
        z_vec: torch.Tensor,
        *,
        c_model,
        k_model,
        context,
        zmap,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        n_events: int,
        seed: int,
        e_lo: float | None = None,
        e_hi: float | None = None,
    ) -> dict[str, Any] | None:
        """Draw ``n_events`` unweighted flat-E events at ``(channel, z_vec)`` preserving exact K91 tree."""
        from ..brc import to_lab
        from ..charts.recoil91 import signed_mass_margin
        from ..geometry.teacher_forcing import SLOT_KEYS
        from ..kinematics import (
            build_sampled_rows_multichan,
            k_compile_policy,
            pack_k_encoded,
            set_lepton_chart,
        )

        tbl = c_model.reactions[channel]
        ndial = int(getattr(zmap, "ndial", 0))
        rng = np.random.default_rng(int(seed))
        eff_lo = float(self.cfg.e_lo if e_lo is None else e_lo)
        eff_hi = float(self.cfg.e_hi if e_hi is None else e_hi)
        e_draws = rng.uniform(eff_lo, eff_hi - 1e-4, size=int(n_events))
        # Decouple high-throughput no_grad sampling chunk (default 16384 -> ~10x faster on A100!)
        # from memory-safe backward scoring chunk (default 512)!
        sample_chunk = max(1, min(int(n_events), int(self.cfg.t2_sample_chunk)))
        score_chunk = max(1, int(self.cfg.t2_score_chunk))
        mg = int(getattr(tbl, "slot_cap", 33))

        proxy_tbl = ucat["proxy_class"].to(device).long()
        pdg_tbl = ucat["pdg"].to(device).long()
        q_tbl = ucat["q"].to(device).long()
        slot_keys = (
            "classes",
            "slot_mask",
            "modes",
            "variable",
            "fixed_mass",
            "fixed_mass64",
            "mass_lower",
            "reference",
            "p",
            "p_true",
        )
        keep_keys = (
            "P",
            "W",
            "basis",
            "beam",
            "initial_mask",
            "initial_masses",
            "initial_p4",
            "initial_pdg",
            "initial_species_id",
            "kmag",
            "lep_ok",
            "lep_slot",
            "projectile_index",
            "scalars",
            "classes",
            "slot_mask",
            "modes",
            "variable",
            "fixed_mass",
            "fixed_mass64",
            "mass_lower",
            "reference",
        )

        p4_parts, pdg_parts, mask_parts, init_parts = [], [], [], []
        packed_chunks: list[dict[str, torch.Tensor]] = []

        with k_compile_policy(k_model, eager=True), safe_cuda_multinomial_ctx():
            for off in range(0, int(n_events), sample_chunk):
                end = min(off + sample_chunk, int(n_events))
                rows_cpu = self._make_initial_rows_for_energies(channel, tbl, e_draws[off:end], z_vec, ndial)
                rows_d = _to_device(rows_cpu, device)
                bsz = int(len(rows_d["W"]))
                gen = torch.Generator(device=device).manual_seed(int(seed) + off * 17 + 3)

                init_d = init_features(rows_d)
                for kk in ("zp_world", "zp_dial", "zp_free"):
                    init_d[kk] = rows_d[kk]
                with c_model.reaction(channel):
                    top = c_model.sample(init_d, gen, free_s=False)

                live = (~top["dead"].bool()).nonzero().flatten()
                if len(live) == 0:
                    continue
                before = {kk: vv[live] for kk, vv in rows_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == bsz}
                created = {kk: vv[live] for kk, vv in top.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == bsz}
                phys_d = build_sampled_rows_multichan(tbl, ucat, channel, before, created, Mg=mg)

                n_slots = phys_d["slot_mask"].sum(1)
                mask_d = phys_d["slot_mask"].bool()
                min_m_d = torch.where(
                    phys_d["variable"].bool(), phys_d["mass_lower"].double(), phys_d["fixed_mass64"].double()
                )
                w_avail_d = phys_d["W"].double() - (min_m_d * mask_d.double()).sum(1)
                good_n = (n_slots >= 2) & (w_avail_d > 1e-5)
                if not bool(good_n.all()):
                    keep_g = good_n.nonzero().flatten()
                    if len(keep_g) == 0:
                        continue
                    phys_d = {
                        kk: vv[keep_g]
                        for kk, vv in phys_d.items()
                        if torch.is_tensor(vv) and vv.ndim and len(vv) == len(n_slots)
                    }
                    n_slots = n_slots[keep_g]

                m_max = int(n_slots.max().item())
                phys_m = dict(phys_d)
                for sk in slot_keys:
                    if sk in phys_m and phys_m[sk].ndim >= 2 and phys_m[sk].shape[1] >= m_max:
                        phys_m[sk] = phys_m[sk][:, :m_max].contiguous()

                set_lepton_chart(ucat, channel, device)
                physical_cls = phys_m["classes"].long()
                mask = phys_m["slot_mask"].bool()
                bt_proxy = dict(phys_m, classes=proxy_tbl[physical_cls].to(phys_m["classes"].dtype))
                enc = pack_k_encoded(context(channel, tbl, phys_m), phys_m, zmap)

                g_k = [torch.Generator(device=device).manual_seed(int(seed) + off * 31 + 100 + i) for i in range(3)]
                chart = k_trainer.C.chart(bt_proxy, m_max)
                p_cm, st = k_model.sample(enc, chart, g_k[0], g_k[1], gen_c63=g_k[2])

                b_cur = int(len(p_cm))
                n = mask.sum(1)
                ar = torch.arange(b_cur, device=device)
                perm = st["c63_perm"].long()
                safe = perm.clamp(0, m_max - 1)
                placed = torch.arange(m_max, device=device)[None].expand(b_cur, m_max)
                roster = (perm.sort(1).values == placed).all(1) & (perm[ar, n - 1] == n - 1)
                cls = physical_cls.gather(1, safe)
                pdg = pdg_tbl[cls].masked_fill(~mask, 0)
                remm = p_cm[ar, n - 1].double()
                var_last = phys_m["variable"].gather(1, safe).bool()[ar, n - 1]
                floor_last = phys_m["mass_lower"].gather(1, safe).double()[ar, n - 1]
                support = (~var_last | (signed_mass_margin(remm, floor_last) > 0)) & (remm[:, 0] > 0)
                finite = (torch.isfinite(p_cm).all(2) | ~mask).all(1)
                positive = ((p_cm[..., 0] > 0) | ~mask).all(1)
                ledger = (q_tbl[cls] * mask[..., None]).sum(1)
                ledger_ok = (ledger == tbl.init_tensor.to(device)[None]).all(1)
                p_lab = to_lab(p_cm.double(), phys_m["P"].double(), phys_m["basis"].double()).masked_fill(
                    ~mask[..., None], 0.0
                )
                lab_close = (p_lab.sum(1) - phys_m["initial_p4"].double().sum(1)).abs().amax(1) <= 1e-6
                valid = (
                    ~st["fail"].bool()
                    & finite
                    & positive
                    & roster
                    & support
                    & ledger_ok
                    & lab_close
                    & (st["vm_exhausted"] <= 0)
                ).nonzero().flatten()
                if len(valid) == 0:
                    continue

                p4_parts.append(p_lab[valid].cpu().numpy())
                pdg_parts.append(pdg[valid].cpu().numpy())
                mask_parts.append(mask[valid].cpu().numpy())
                init_parts.append(phys_m["initial_p4"][valid].double().cpu().numpy())

                p_cm_v = p_cm[valid].double()
                perm_v = safe[valid]
                p_canon = torch.zeros_like(p_cm_v)
                p_canon.scatter_(1, perm_v.unsqueeze(-1).expand_as(p_cm_v), p_cm_v)

                packed: dict[str, torch.Tensor] = {}
                for kk in keep_keys:
                    t = phys_m[kk][valid].detach().cpu()
                    if kk in slot_keys and t.ndim >= 2 and t.shape[1] < mg:
                        pad_shape = list(t.shape)
                        pad_shape[1] = mg - t.shape[1]
                        t = torch.cat((t, torch.zeros(pad_shape, dtype=t.dtype)), dim=1)
                    packed[kk] = t
                pc = p_canon.detach().cpu()
                p63 = p_cm_v.detach().cpu()
                pm = perm_v.detach().cpu().long()
                if pc.shape[1] < mg:
                    pad_p = torch.zeros((pc.shape[0], mg - pc.shape[1], 4), dtype=pc.dtype)
                    pc = torch.cat((pc, pad_p), dim=1)
                    p63 = torch.cat((p63, pad_p.clone()), dim=1)
                    tail_idx = torch.arange(pm.shape[1], mg, dtype=torch.long)[None, :].expand(pm.shape[0], -1)
                    pm = torch.cat((pm, tail_idx), dim=1)
                packed["p"] = pc
                packed["p_c63"] = p63
                packed["c63_perm"] = pm
                packed_chunks.append(packed)

        if not packed_chunks:
            return None

        rows_all = {kk: torch.cat([ch_d[kk] for ch_d in packed_chunks], dim=0) for kk in packed_chunks[0]}
        m_out = max(a.shape[1] for a in p4_parts)

        def _pad_cat(arrs, fill=0):
            res = []
            for arr in arrs:
                if arr.shape[1] < m_out:
                    pw = [(0, 0), (0, m_out - arr.shape[1])] + [(0, 0)] * (arr.ndim - 2)
                    arr = np.pad(arr, pw, constant_values=fill)
                res.append(arr)
            return np.concatenate(res, axis=0)

        p4_all = _pad_cat(p4_parts, 0.0)
        pdg_all = _pad_cat(pdg_parts, 0)
        mask_all = _pad_cat(mask_parts, False)
        init_all = np.concatenate(init_parts, axis=0)

        n_tot = int(rows_all["W"].shape[0])
        proxy_cpu = ucat["proxy_class"].long().cpu()
        geo_chunks = []
        chunk_slices: list[slice] = []
        for off in range(0, n_tot, score_chunk):
            end = min(off + score_chunk, n_tot)
            r_sub = {kk: vv[off:end] for kk, vv in rows_all.items()}
            b = end - off
            mb = int(r_sub["slot_mask"].sum(1).max())
            set_lepton_chart(ucat, channel, "cpu")
            physical = r_sub["classes"][:, :mb].long()
            perm = r_sub["c63_perm"][:, :mb].long().clamp(0, mb - 1)
            pr = {
                kk: (vv[:, :mb] if (kk in SLOT_KEYS and vv.ndim >= 2 and vv.shape[1] >= mb) else vv)
                for kk, vv in r_sub.items()
                if kk not in ("p_c63", "c63_perm")
            }
            pr["classes"] = proxy_cpu[physical].to(r_sub["classes"].dtype)
            for sk in SLOT_KEYS:
                if sk in pr and sk != "p":
                    v = pr[sk]
                    ix = perm.view(perm.shape + (1,) * (v.dim() - 2)).expand_as(v)
                    pr[sk] = v.gather(1, ix)
            pr["p"] = r_sub["p_c63"][:, :mb].double()
            if "lep_slot" in pr:
                inv = torch.argsort(perm, 1)
                ls = r_sub["lep_slot"].long().clamp(0, mb - 1)
                pr["lep_slot"] = inv.gather(1, ls[:, None])[:, 0].to(r_sub["lep_slot"].dtype)
            pr["g61_top"] = torch.zeros((b, 1), dtype=torch.int64)
            pr["g61_sub"] = torch.zeros((b, 1), dtype=torch.int64)
            pr["o63_perm"] = perm
            geo = k_trainer.GF.geometry(
                pr, mb, k_trainer.C.rule_of("O65B"), k_trainer.C.switch_of("O65B")
            )
            phys = dict(pr, classes=physical.gather(1, perm).to(r_sub["classes"].dtype))
            geo_chunks.append((r_sub, phys, geo))
            chunk_slices.append(slice(off, end))

        kin = extract_lepton_q_kinematics(init_all, p4_all, pdg_all, mask_all, channel)
        return dict(
            channel=channel,
            z_anchor=z_vec.detach().cpu().clone(),
            n_events=n_tot,
            geo_chunks=geo_chunks,
            chunk_slices=chunk_slices,
            kin=kin,
            e_nu=torch.from_numpy(kin["e_nu"].astype(np.float64)),
        )

    @staticmethod
    def eval_single_chunk_conditional_logp(
        channel: str,
        r_sub: Mapping[str, torch.Tensor],
        phys: Mapping[str, torch.Tensor],
        geo: Mapping[str, Any],
        z_vec: torch.Tensor,
        *,
        c_model,
        k_model,
        context,
        zmap,
        ucat: dict[str, Any],
        device: torch.device,
        include_k_grad: bool,
        include_c_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score exact conditional ``log p(x_i | E_i, channel, z') = -nll_{C,list} - nll_K`` (``zp_sfac = 0``) on 1 chunk."""
        from ..kinematics import k_compile_policy, pack_k_encoded, set_lepton_chart

        tbl = c_model.reactions[channel]
        ndial = int(getattr(zmap, "ndial", 0))
        zdim = int(z_vec.numel())
        set_lepton_chart(ucat, channel, device)
        rows_d = _to_device(r_sub, device)
        phys_d = _to_device(phys, device)
        geo_d = _to_device(geo, device)
        bsz = int(rows_d["W"].shape[0])

        rows_d["zp_world"] = torch.full((bsz,), -1, dtype=torch.long, device=device)
        rows_d["zp_dial"] = torch.zeros((bsz, 1, ndial), dtype=torch.float32, device=device)
        rows_d["zp_free"] = z_vec.view(1, 1, zdim).expand(bsz, 1, zdim)
        rows_d["zp_sfac"] = torch.zeros((bsz,), dtype=torch.float64, device=device)

        with k_compile_policy(k_model, eager=True):
            if include_k_grad:
                enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()
            else:
                with torch.no_grad():
                    enc = pack_k_encoded(context(channel, tbl, phys_d), rows_d, zmap)
                    _, k_out = k_model.nll(enc, geo_d, aux=0.0)
                    knll = (k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)).double()

        if include_c_grad:
            cnll, c_info = c_model.fast_score_channel(channel, rows_d, node_worlds=None, want_mds_cache=False)
            cnll_d = cnll.double()
        else:
            with torch.no_grad():
                cnll, c_info = c_model.fast_score_channel(channel, rows_d, node_worlds=None, want_mds_cache=False)
                cnll_d = cnll.double()

        ok = geo_d["row_ok"].bool() & torch.isfinite(knll) & torch.isfinite(cnll_d) & ~c_info["masked_truth"]
        lp = torch.where(ok, -(knll + cnll_d), torch.zeros_like(knll))
        return lp, ok

    def eval_pool_conditional_logp_nograd(
        self,
        channel: str,
        geo_chunks: Sequence[tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, torch.Tensor]]],
        z_vec: torch.Tensor,
        *,
        c_model,
        k_model,
        context,
        zmap,
        ucat: dict[str, Any],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        lp_parts, ok_parts = [], []
        with torch.no_grad():
            for r_sub, phys, geo in geo_chunks:
                lp, ok = self.eval_single_chunk_conditional_logp(
                    channel,
                    r_sub,
                    phys,
                    geo,
                    z_vec,
                    c_model=c_model,
                    k_model=k_model,
                    context=context,
                    zmap=zmap,
                    ucat=ucat,
                    device=device,
                    include_k_grad=False,
                    include_c_grad=False,
                )
                lp_parts.append(lp)
                ok_parts.append(ok)
        return torch.cat(lp_parts, dim=0), torch.cat(ok_parts, dim=0)

    def refresh(
        self,
        step: int,
        *,
        network: nn.ModuleDict,
        ema,
        k_trainer,
        ucat: dict[str, Any],
        device: torch.device,
        rank: int = 0,
    ) -> None:
        """Refresh EMA-drawn auxiliary continuous-z' pools and precompute anchor Born operators."""
        c_model = network["composition"]
        k_model = network["kinematics"]
        context = network["context"]
        zmap = network["zmap"]

        was_train = network.training
        network.eval()
        backup = ema.swap_into(network) if ema is not None else None
        try:
            # Ensure >= t2_extrap_frac (default 50%) out-of-hull extrapolated z' probes in [t2_extrap_lo, t2_extrap_hi]!
            n_tot_p = max(1, int(self.cfg.t2_n_probes))
            n_ext = min(n_tot_p, int(math.ceil(float(self.cfg.t2_extrap_frac) * n_tot_p)))
            if float(self.cfg.t2_extrap_frac) > 0.0 and n_ext == 0:
                n_ext = 1
            n_int = max(0, n_tot_p - n_ext)
            probes = sample_theory_z_probes(
                zmap,
                self.vertex_worlds,
                n_interior=n_int,
                n_extrap=n_ext,
                extrap_min_scale=self.cfg.t2_extrap_lo,
                extrap_scale=self.cfg.t2_extrap_hi,
                detach_anchors=True,
                step=step,
                seed=self.cfg.seed + 503 + int(rank) * 1009,
                device=device,
            )
            # Keep interior + extrapolated recipes (fallback to vertex if only 1 world)
            non_vert_recipes = [r for r in probes["recipes"] if r.region != "vertex"]
            if not non_vert_recipes:
                non_vert_recipes = probes["recipes"][: max(1, int(self.cfg.t2_n_probes))]

            new_entries: list[dict[str, Any]] = []
            worlds_reg = list(self.registry.get("worlds", []))
            for p_i, rec in enumerate(non_vert_recipes):
                z_p = rec.eval_z(zmap, device, detach=True)
                for ch_i, ch in enumerate(self.channels):
                    use_rh = bool(self.ch_has_abs_rate.get(ch, False))
                    e_lo_p, e_hi_p = float(self.cfg.e_lo), float(self.cfg.e_hi)
                    if (not use_rh) and worlds_reg:
                        if 0 <= int(rec.world_a) < len(worlds_reg) and 0 <= int(rec.world_b) < len(worlds_reg):
                            lo_a, hi_a = world_born_energy_support(
                                worlds_reg[int(rec.world_a)],
                                default_e_lo=self.cfg.e_lo,
                                default_e_hi=self.cfg.e_hi,
                                has_abs_rate=False,
                            )
                            lo_b, hi_b = world_born_energy_support(
                                worlds_reg[int(rec.world_b)],
                                default_e_lo=self.cfg.e_lo,
                                default_e_hi=self.cfg.e_hi,
                                has_abs_rate=False,
                            )
                            cand_lo, cand_hi = max(lo_a, lo_b), min(hi_a, hi_b)
                            if cand_hi > cand_lo + 0.5:
                                e_lo_p, e_hi_p = cand_lo, cand_hi

                    pool = self.sample_channel_pool(
                        ch,
                        z_p,
                        c_model=c_model,
                        k_model=k_model,
                        context=context,
                        zmap=zmap,
                        k_trainer=k_trainer,
                        ucat=ucat,
                        device=device,
                        n_events=int(self.cfg.t2_pool_size),
                        seed=self.cfg.seed + step * 97 + p_i * 31 + ch_i * 13 + int(rank) * 7919,
                        e_lo=e_lo_p,
                        e_hi=e_hi_p,
                    )
                    if pool is None:
                        continue
                    lp0, ok0 = self.eval_pool_conditional_logp_nograd(
                        ch,
                        pool["geo_chunks"],
                        z_p,
                        c_model=c_model,
                        k_model=k_model,
                        context=context,
                        zmap=zmap,
                        ucat=ucat,
                        device=device,
                    )
                    e_t = pool["e_nu"].to(device)
                    with torch.no_grad():
                        _, sig0 = _eval_log_sigma_respecting_abs_rate(
                            c_model, ch, e_t, z_p, use_rate_head=use_rh
                        )
                        sig0_t = torch.where(ok0, sig0, torch.zeros_like(sig0))
                        # On normalized-only banks (has_abs_rate=False), C.s_head outputs PDF p_C(E) with mean ~0.11,
                        # so rescale by a fixed anchor constant to mean=1.0 (keeps BornFreeMultiChannel sum(bw) == N_cell
                        # while remaining 100% invariant under normalize_cell_mass=True and profile_scale=True!).
                        if (not use_rh) and bool(ok0.any()):
                            sig_scale = 1.0 / max(float(sig0_t[ok0].mean().item()), 1e-12)
                        else:
                            sig_scale = 1.0
                        sig0_t = sig0_t * float(sig_scale)
                        sig0_np = sig0_t.cpu().numpy()

                    proj, _ = CHANNELS[ch]
                    if True:
                        born_obj = _born_basis.BornFreeMultiChannel(
                            pool["kin"]["e_nu"],
                            pool["kin"]["q_mag"],
                            pool["kin"]["omega"],
                            proj_pdg=int(proj),
                            target_A=channel_target_a(ch),
                            is_cc=pool["kin"]["is_cc"],
                            flux="flat",
                            base_weights=sig0_np,
                            k_max=int(self.cfg.t2_k_max),
                            dq_fine=float(self.cfg.t2_dq_fine),
                            dw_fine=float(self.cfg.t2_dw_fine),
                            parent_factor=int(self.cfg.t2_parent_factor),
                            n_min=float(self.cfg.t2_born_n_min),
                            e_min=float(e_lo_p),
                            e_max=float(e_hi_p),
                            mode="rate_coupled",
                            allow_high_e_beyond_9_gev=bool(self.cfg.allow_high_e_beyond_9_gev),
                            device=device,
                        )
                        n_cells_built = int(born_obj.n_cells)


                    if n_cells_built == 0:
                        warnings.warn(
                            f"T2 BornFree operator built 0 active cells for ch={ch} region={rec.region} "
                            f"(n_events={pool['n_events']}, n_min={self.cfg.t2_born_n_min}, "
                            f"dq_fine={self.cfg.t2_dq_fine}, dw_fine={self.cfg.t2_dw_fine}); "
                            "increase t2_pool_size or relax t2_born_n_min / dq_fine / dw_fine.",
                            RuntimeWarning,
                            stacklevel=2,
                        )

                    pool["logp0_cond"] = lp0.detach().cpu()
                    pool["ok0"] = ok0.detach().cpu()
                    pool["sig0_anchor"] = sig0_t.detach().cpu()
                    pool["sig_scale"] = float(sig_scale)
                    pool["n_cells"] = n_cells_built
                    pool["born_obj"] = born_obj
                    pool["probe_idx"] = p_i
                    pool["recipe"] = rec
                    pool["is_extrap"] = rec.region == "extrap"
                    new_entries.append(pool)
            self.entries = new_entries
            self.last_refresh_step = int(step)
        finally:
            if backup is not None:
                ema.restore_from(network, backup)
            if was_train:
                network.train()


# ---------------------------------------------------------------------------
# T3: Binning-Free 4-Point Full-Born Twin Stencil on Real Mini-Batch Events
# ---------------------------------------------------------------------------
