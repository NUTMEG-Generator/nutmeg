#!/usr/bin/env python3
"""High-stat end-to-end physics validation for multi-channel M2 (m2_multichan).

Samples fresh events using the exact native C.sample + MultiKinematicsContext + K91.sample
pipeline (EMA weights, temperature=1.0, m2-multichan-inference-v1 fast inference on CUDA, fixed incoming E_nu matched
1:1 to held-out validation shards), audits all exact physical conservation laws and closure
invariants, and generates:
  - master_plots.pdf (executive scorecard, 6-channel physics overlays, topology/multiplicity
    comparisons, conservation/closure diagnostics, and per-generator z' differentiation
    including GiBUU CC-only)
  - plots/*.png
  - plot_data/manifest.csv + per-plot CSV sidecars
  - summary.json
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from nutmeg.physics.constants import (
    DEFAULT_NUCLEON_MASS_GEV,
    PION_CHARGED_MASS_GEV,
    PROTON_MASS_GEV,
)
from nutmeg.physics.lorentz import boost_from_rest_frame

if TYPE_CHECKING:
    import torch


# --------------------------------------------------------------------------- Self-contained kinematics & shard helpers


def _init_features(rows: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Build C input feature dict from table rows without legacy _runtime imports."""
    import torch

    p = rows["initial_p4"].double()
    m = rows["initial_mask"].bool() if "initial_mask" in rows else torch.ones(p.shape[:2], dtype=torch.bool, device=p.device)
    P = (p * m[..., None]).sum(1)
    s = P[:, 0].square() - P[:, 1:].square().sum(-1)
    m2 = (p[..., 0].square() - p[..., 1:].square().sum(-1)).clamp_min(0.0)
    return dict(
        sid=rows["initial_species_id"].long(),
        mass=m2.sqrt(),
        s=s,
        W=rows["W"].double(),
    )


def _to_lab(p_cm: torch.Tensor, P: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Rotate CM 4-vectors from the beam-aligned basis and boost to the lab frame."""
    import torch

    rot = torch.cat((p_cm[..., :1], torch.einsum("bij,bkj->bki", basis, p_cm[..., 1:])), dim=-1)
    return boost_from_rest_frame(rot, P).p4


def _signed_mass_margin(p: torch.Tensor, floor: torch.Tensor) -> torch.Tensor:
    """Error-compensated E^2 - |p|^2 - floor^2 using Dekker two-product and two-sum."""
    import torch

    values = torch.cat((p, floor[:, None]), dim=1)
    squares = values.square()
    split = (2**27 + 1.0) * values
    high = split - (split - values)
    low = values - high
    residuals = ((high.square() - squares) + 2.0 * high * low) + low.square()
    total = squares[:, 0].clone()
    error = residuals[:, 0].clone()
    for j in range(1, values.shape[1]):
        item = -squares[:, j]
        rounded = total + item
        other = rounded - total
        lost = (total - (rounded - other)) + (item - other)
        error = error + (lost - residuals[:, j])
        total = rounded
    return total + error


# --------------------------------------------------------------------------- Physics helpers
def _safe_w1(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or len(b) < 5:
        return float("nan")
    from scipy.stats import wasserstein_distance

    return float(wasserstein_distance(a, b))


def _safe_ks(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 5 or len(b) < 5:
        return float("nan")
    from scipy.stats import ks_2samp

    return float(ks_2samp(a, b).statistic)


def _cat_tvd(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    keys = np.union1d(np.unique(a), np.unique(b))
    pa = np.array([(a == k).mean() for k in keys], dtype=np.float64)
    pb = np.array([(b == k).mean() for k in keys], dtype=np.float64)
    return float(0.5 * np.abs(pa - pb).sum())


def _build_sampled_rows_multichan(
    tbl,
    ucat: dict,
    channel: str,
    before_rows: dict[str, torch.Tensor],
    top_out: dict[str, torch.Tensor],
    Mg: int | None = None,
) -> dict[str, torch.Tensor]:
    """Rebuild physical K-input rows dict from C.sample output for any channel (nuclear or free nucleon).

    Delegates to the canonical ``m2_multichan.kinematics.build_sampled_rows_multichan`` implementation,
    which enforces training-canonical closure-slot placement (argmax of ``(is_nuc, ref_mass, pdg)`` in
    slot ``n - 1``) across nuclear, complete-breakup, and free-nucleon channels.
    """
    from nutmeg.m2.kinematics import build_sampled_rows_multichan

    return build_sampled_rows_multichan(tbl, ucat, channel, before_rows, top_out, Mg=Mg)


def sample_multichan_chunk(
    c,
    k,
    context,
    zmap,
    k_trainer,
    ucat: dict,
    channel: str,
    rows_cpu: dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    *,
    k_max_slots: int = 450_000,
) -> dict[str, Any]:
    """Run exact C.sample (fixed E_nu) + MultiKinematicsContext + K.sample + invariant audit on one chunk."""
    import torch

    with torch.no_grad():
        return _sample_multichan_chunk_impl(
            c,
            k,
            context,
            zmap,
            k_trainer,
            ucat,
            channel,
            rows_cpu,
            device,
            seed,
            k_max_slots=k_max_slots,
        )


def _sample_multichan_chunk_impl(
    c,
    k,
    context,
    zmap,
    k_trainer,
    ucat: dict,
    channel: str,
    rows_cpu: dict[str, torch.Tensor],
    device: torch.device,
    seed: int,
    *,
    k_max_slots: int = 450_000,
) -> dict[str, Any]:
    import torch

    from nutmeg.m2.fast_inference import (
        configure_cpu_inference_threads,
        pad_slot_dim,
        partition_sorted_k_buckets,
    )
    from nutmeg.m2.kinematics import pack_k_encoded, set_lepton_chart
    from nutmeg.m2.trainer import _to_device

    if device.type == "mps":
        device = torch.device("cpu")
    if device.type == "cpu":
        configure_cpu_inference_threads()

    rows_d = _to_device(rows_cpu, device)
    B = int(len(rows_d["W"]))
    tbl = c.reactions[channel]
    gen = torch.Generator(device=device).manual_seed(int(seed))

    # 1. Sample composition C (fixed incoming s = init['s'], conditioning on exact z' world/dial/free!)
    init_d = _init_features(rows_d)
    for kk in ("zp_world", "zp_dial", "zp_free"):
        if kk in rows_d:
            init_d[kk] = rows_d[kk]
    with c.reaction(channel):
        top = c.sample(init_d, gen, free_s=False)

    c_dead = top["dead"].bool()
    live = (~c_dead).nonzero().flatten()

    out_empty = dict(
        n_total=B,
        n_c_dead=int(c_dead.sum().item()),
        n_k_fail=0,
        n_valid=0,
        flags={},
        valid_src=torch.empty(0, dtype=torch.long),
        p4_lab=torch.empty(0, 1, 4, dtype=torch.float64),
        pdg=torch.empty(0, 1, dtype=torch.int64),
        slot_mask=torch.empty(0, 1, dtype=torch.bool),
        variable=torch.empty(0, 1, dtype=torch.bool),
        initial_p4=torch.empty(0, 2, 4, dtype=torch.float64),
        lab_closure=torch.empty(0, dtype=torch.float64),
        cm_closure=torch.empty(0, dtype=torch.float64),
        on_shell_max=torch.empty(0, dtype=torch.float64),
        ledger_ok=torch.empty(0, dtype=torch.bool),
    )
    if len(live) == 0:
        return out_empty

    before = {kk: vv[live] for kk, vv in rows_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == B}
    created = {kk: vv[live] for kk, vv in top.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == B}
    phys_d = _build_sampled_rows_multichan(tbl, ucat, channel, before, created)

    # Filter out any degenerate n < 2 rows (impossible for 2-to-N except numerical dead)
    n_slots = phys_d["slot_mask"].sum(1)
    good_n = n_slots >= 2
    if not bool(good_n.all()):
        keep_g = good_n.nonzero().flatten()
        live = live[keep_g]
        phys_d = {kk: vv[keep_g] for kk, vv in phys_d.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == len(n_slots)}
        n_slots = n_slots[keep_g]
    if len(live) == 0:
        return out_empty

    B_live = int(len(n_slots))
    M_global = int(n_slots.max().item())
    slot_keys = ("classes", "slot_mask", "modes", "variable", "fixed_mass", "fixed_mass64", "mass_lower", "reference", "p", "p_true")

    # 2. Sample kinematics K91 (exact channel lepton chart + proxy classes for K91 internals)
    set_lepton_chart(ucat, channel, device)
    proxy_tbl = ucat["proxy_class"].to(device).long()
    pdg_tbl = ucat["pdg"].to(device).long()
    q_tbl = ucat["q"].to(device).long()
    expected_ledger = tbl.init_tensor.to(device)[None]

    buckets = partition_sorted_k_buckets(n_slots, int(k_max_slots))
    flag_names = (
        "native", "nonfinite", "roster", "remnant_support", "positive_energy",
        "on_shell", "ledger", "cm_closure", "lab_closure", "lab_positive_energy", "vm_exhausted",
    )
    flag_counts: dict[str, int] = {fn: 0 for fn in flag_names}
    n_k_fail_tot = 0
    n_valid_tot = 0
    valid_src_parts: list[torch.Tensor] = []
    p4_lab_parts: list[torch.Tensor] = []
    pdg_parts: list[torch.Tensor] = []
    mask_parts: list[torch.Tensor] = []
    var_parts: list[torch.Tensor] = []
    init_p4_parts: list[torch.Tensor] = []
    lc_parts: list[torch.Tensor] = []
    cc_parts: list[torch.Tensor] = []
    os_parts: list[torch.Tensor] = []
    ledger_ok_parts: list[torch.Tensor] = []

    for bi, b_idx in enumerate(buckets):
        if len(buckets) == 1:
            phys_b = phys_d
            M = M_global
        else:
            phys_b = {
                kk: (vv[b_idx] if torch.is_tensor(vv) and vv.ndim >= 1 and len(vv) == B_live else vv)
                for kk, vv in phys_d.items()
            }
            M = int(n_slots[b_idx].max().item())

        phys_m = dict(phys_b)
        for sk in slot_keys:
            if sk in phys_m and phys_m[sk].ndim >= 2 and phys_m[sk].shape[1] >= M:
                phys_m[sk] = phys_m[sk][:, :M].contiguous()

        physical_cls = phys_m["classes"].long()
        mask = phys_m["slot_mask"].bool()
        bt_proxy = dict(phys_m, classes=proxy_tbl[physical_cls].to(phys_m["classes"].dtype))
        enc = pack_k_encoded(context(channel, tbl, phys_m), phys_m, zmap)

        g = [torch.Generator(device=device).manual_seed(int(seed) + 100 + bi * 17 + i) for i in range(3)]
        chart = k_trainer.C.chart(bt_proxy, M)
        p_cm, st = k.sample(enc, chart, g[0], g[1], gen_c63=g[2])

        b = int(len(p_cm))
        n = mask.sum(1)
        a = torch.arange(b, device=device)
        perm = st["c63_perm"].long()
        safe = perm.clamp(0, M - 1)
        placed = torch.arange(M, device=device)[None].expand(b, M)
        roster = (perm.sort(1).values == placed).all(1) & (perm[a, n - 1] == n - 1)
        roster &= ((proxy_tbl[physical_cls.gather(1, safe)] == st["c63_cls"].long()) | ~mask).all(1)

        cls = physical_cls.gather(1, safe)
        pdg = pdg_tbl[cls].masked_fill(~mask, 0)
        fixed = phys_m["fixed_mass64"].gather(1, safe).double()
        var_all = phys_m["variable"].gather(1, safe).bool()
        floor_all = phys_m["mass_lower"].gather(1, safe).double()

        remm = p_cm[a, n - 1].double()
        var_last = var_all[a, n - 1]
        floor_last = floor_all[a, n - 1]
        support = (~var_last | (_signed_mass_margin(remm, floor_last) > 0)) & (remm[:, 0] > 0)

        finite = (torch.isfinite(p_cm).all(2) | ~mask).all(1)
        positive = ((p_cm[..., 0] > 0) | ~mask).all(1)
        shell_err = (p_cm[..., 0].double().square() - p_cm[..., 1:].double().square().sum(2) - fixed.square()).abs()
        shell_err = shell_err.masked_fill(~mask | var_all, 0.0)
        shell_max = shell_err.amax(1)
        on_shell = shell_max <= 2e-6

        ledger = (q_tbl[cls] * mask[..., None]).sum(1)
        ledger_ok = (ledger == expected_ledger).all(1)

        cm_total = p_cm.double().masked_fill(~mask[..., None], 0.0).sum(1)
        cm_res = cm_total.clone()
        cm_res[:, 0] -= phys_m["W"].double()
        cm_close = cm_res.abs().amax(1)

        p_lab = _to_lab(p_cm.double(), phys_m["P"].double(), phys_m["basis"].double()).masked_fill(~mask[..., None], 0.0)
        incoming = phys_m["initial_p4"].double().sum(1)
        lab_close = (p_lab.sum(1) - incoming).abs().amax(1)
        lab_pos = ((p_lab[..., 0] > 0) | ~mask).all(1)

        flags_b = dict(
            native=st["fail"].bool(),
            nonfinite=~finite,
            roster=~roster,
            remnant_support=~support,
            positive_energy=~positive,
            on_shell=~on_shell,
            ledger=~ledger_ok,
            cm_closure=~(cm_close <= 1e-6),
            lab_closure=~(lab_close <= 1e-6),
            lab_positive_energy=~lab_pos,
            vm_exhausted=st["vm_exhausted"] > 0,
        )
        fail_b = torch.stack(tuple(flags_b.values())).any(0)
        valid_b = (~fail_b).nonzero().flatten()

        for fk, fv in flags_b.items():
            flag_counts[fk] += int(fv.sum().item())
        n_k_fail_tot += int(fail_b.sum().item())
        nv_b = int(len(valid_b))
        n_valid_tot += nv_b
        if nv_b > 0:
            valid_src_parts.append(live[b_idx[valid_b]].cpu())
            p4_lab_parts.append(pad_slot_dim(p_lab[valid_b], M_global).cpu())
            pdg_parts.append(pad_slot_dim(pdg[valid_b], M_global).cpu())
            mask_parts.append(pad_slot_dim(mask[valid_b], M_global).cpu())
            var_parts.append(pad_slot_dim(var_all[valid_b], M_global).cpu())
            init_p4_parts.append(phys_m["initial_p4"][valid_b].double().cpu())
            lc_parts.append(lab_close[valid_b].cpu())
            cc_parts.append(cm_close[valid_b].cpu())
            os_parts.append(shell_max[valid_b].cpu())
            ledger_ok_parts.append(ledger_ok[valid_b].cpu())

    if n_valid_tot == 0:
        return dict(
            n_total=B,
            n_c_dead=int(c_dead.sum().item()),
            n_k_fail=n_k_fail_tot,
            n_valid=0,
            flags=flag_counts,
            valid_src=torch.empty(0, dtype=torch.long),
            p4_lab=torch.empty(0, M_global, 4, dtype=torch.float64),
            pdg=torch.empty(0, M_global, dtype=torch.int64),
            slot_mask=torch.empty(0, M_global, dtype=torch.bool),
            variable=torch.empty(0, M_global, dtype=torch.bool),
            initial_p4=torch.empty(0, 2, 4, dtype=torch.float64),
            lab_closure=torch.empty(0, dtype=torch.float64),
            cm_closure=torch.empty(0, dtype=torch.float64),
            on_shell_max=torch.empty(0, dtype=torch.float64),
            ledger_ok=torch.empty(0, dtype=torch.bool),
        )

    return dict(
        n_total=B,
        n_c_dead=int(c_dead.sum().item()),
        n_k_fail=n_k_fail_tot,
        n_valid=n_valid_tot,
        flags=flag_counts,
        valid_src=torch.cat(valid_src_parts, dim=0),
        p4_lab=torch.cat(p4_lab_parts, dim=0),
        pdg=torch.cat(pdg_parts, dim=0),
        slot_mask=torch.cat(mask_parts, dim=0),
        variable=torch.cat(var_parts, dim=0),
        initial_p4=torch.cat(init_p4_parts, dim=0),
        lab_closure=torch.cat(lc_parts, dim=0),
        cm_closure=torch.cat(cc_parts, dim=0),
        on_shell_max=torch.cat(os_parts, dim=0),
        ledger_ok=torch.cat(ledger_ok_parts, dim=0),
    )


# --------------------------------------------------------------------------- Observable extraction
def extract_observables(
    p4_lab: np.ndarray,
    pdg: np.ndarray,
    mask: np.ndarray,
    initial_p4: np.ndarray,
    cc_lep_pdg: int,
    nc_lep_pdg: int,
    target_mass: float,
    nuc_ref_mass_map: dict[int, float] | None = None,
) -> dict[str, np.ndarray]:
    """Compute inclusive, multiplicity, topology, hadron, and TKI observables in lab frame."""
    N, M, _ = p4_lab.shape
    E_nu = initial_p4[:, 0, 0]
    p_nu = initial_p4[:, 0, 1:4]
    p_nu_hat = p_nu / np.clip(np.linalg.norm(p_nu, axis=-1, keepdims=True), 1e-12, None)

    E = p4_lab[..., 0]
    px, py, pz = p4_lab[..., 1], p4_lab[..., 2], p4_lab[..., 3]
    pmag = np.sqrt(np.clip(px * px + py * py + pz * pz, 0.0, None))
    # cos(theta) relative to incoming neutrino direction
    p_dot_hat = (p4_lab[..., 1:4] * p_nu_hat[:, None, :]).sum(axis=-1)
    cos_th = np.clip(p_dot_hat / np.clip(pmag, 1e-12, None), -1.0, 1.0)
    mass = np.sqrt(np.clip(E * E - pmag * pmag, 0.0, None))

    is_nuc = mask & (pdg >= 1000000000)
    is_vis = mask & ~is_nuc

    is_cc_lep = mask & (pdg == cc_lep_pdg)
    has_cc = is_cc_lep.any(axis=1)

    # Leading CC lepton (highest energy if multiple)
    E_cc = np.where(is_cc_lep, E, -1.0)
    idx_cc = np.argmax(E_cc, axis=1)
    ar = np.arange(N)
    lep_p4 = p4_lab[ar, idx_cc]
    E_lep = np.where(has_cc, lep_p4[:, 0], np.nan)
    p_lep = np.where(has_cc, pmag[ar, idx_cc], np.nan)
    cos_lep = np.where(has_cc, cos_th[ar, idx_cc], np.nan)

    # 4-momentum transfer q = p_nu - p_lep (for CC events)
    q4 = initial_p4[:, 0, :] - lep_p4
    q2 = q4[:, 0] ** 2 - (q4[:, 1] ** 2 + q4[:, 2] ** 2 + q4[:, 3] ** 2)
    Q2 = np.where(has_cc, np.clip(-q2, 0.0, None), np.nan)
    omega = np.where(has_cc, E_nu - E_lep, np.nan)
    # Free-nucleon W and x_Bj using canonical isoscalar nucleon mass
    mN = DEFAULT_NUCLEON_MASS_GEV
    W2 = mN * mN + 2.0 * mN * omega - Q2
    W_had = np.where(has_cc & (W2 > 0), np.sqrt(np.clip(W2, 0.0, None)), np.nan)
    x_Bj = np.where(has_cc & (omega > 1e-4), Q2 / (2.0 * mN * np.clip(omega, 1e-4, None)), np.nan)
    y_inel = np.where(has_cc & (E_nu > 1e-4), omega / np.clip(E_nu, 1e-4, None), np.nan)

    # Multiplicities
    n_vis = is_vis.sum(axis=1).astype(np.int32)
    n_p = (mask & (pdg == 2212)).sum(axis=1).astype(np.int32)
    n_n = (mask & (pdg == 2112)).sum(axis=1).astype(np.int32)
    n_pip = (mask & (pdg == 211)).sum(axis=1).astype(np.int32)
    n_pim = (mask & (pdg == -211)).sum(axis=1).astype(np.int32)
    n_pi0 = (mask & (pdg == 111)).sum(axis=1).astype(np.int32)
    n_gam = (mask & (pdg == 22)).sum(axis=1).astype(np.int32)
    n_pi_tot = n_pip + n_pim + n_pi0

    # Exclusive topology code:
    # 0=CC0pi0p, 1=CC0pi1p, 2=CC0piNp(N>=2), 3=CC1pi+, 4=CC1pi0, 5=CCother, 6=NC
    topo = np.full(N, 5, dtype=np.int32)
    topo[~has_cc] = 6
    cc0pi = has_cc & (n_pi_tot == 0)
    topo[cc0pi & (n_p == 0)] = 0
    topo[cc0pi & (n_p == 1)] = 1
    topo[cc0pi & (n_p >= 2)] = 2
    topo[has_cc & (n_pip == 1) & (n_pim == 0) & (n_pi0 == 0)] = 3
    topo[has_cc & (n_pi0 == 1) & (n_pip == 0) & (n_pim == 0)] = 4

    # Leading proton (guard directional observables against |p|=0 rest-frame de-excitation protons)
    is_p = mask & (pdg == 2212)
    p_p_arr = np.where(is_p, pmag, -1.0)
    idx_p = np.argmax(p_p_arr, axis=1)
    has_p = n_p > 0
    p_p1 = np.where(has_p, pmag[ar, idx_p], np.nan)
    cos_p1 = np.where(has_p & (pmag[ar, idx_p] > 1e-4), cos_th[ar, idx_p], np.nan)
    p4_p1 = p4_lab[ar, idx_p]

    # Leading charged pion (guard directional angle against |p|=0)
    is_pic = mask & ((pdg == 211) | (pdg == -211))
    p_pi_arr = np.where(is_pic, pmag, -1.0)
    idx_pi = np.argmax(p_pi_arr, axis=1)
    has_pic = (n_pip + n_pim) > 0
    p_pi1 = np.where(has_pic, pmag[ar, idx_pi], np.nan)
    cos_pi1 = np.where(has_pic & (pmag[ar, idx_pi] > 1e-4), cos_th[ar, idx_pi], np.nan)

    # Available energy (DUNE/MINERvA-style E_avail: proton KE + charged pion KE + pi0/gamma/e total E)
    ke_p = np.where(is_p, np.clip(E - PROTON_MASS_GEV, 0.0, None), 0.0).sum(axis=1)
    ke_pic = np.where(is_pic, np.clip(E - PION_CHARGED_MASS_GEV, 0.0, None), 0.0).sum(axis=1)
    e_em = np.where(mask & ((pdg == 111) | (pdg == 22)), E, 0.0).sum(axis=1)
    E_avail = np.where(has_cc, ke_p + ke_pic + e_em, np.nan)

    # TKI observables on CC0pi + >=1p (transverse to incoming neutrino p_nu_hat)
    tki_mask = cc0pi & has_p
    p_l_vec = lep_p4[:, 1:4]
    p_p_vec = p4_p1[:, 1:4]
    p_l_T = p_l_vec - (p_l_vec * p_nu_hat).sum(axis=-1, keepdims=True) * p_nu_hat
    p_p_T = p_p_vec - (p_p_vec * p_nu_hat).sum(axis=-1, keepdims=True) * p_nu_hat
    dp_T_vec = p_l_T + p_p_T
    dp_T = np.linalg.norm(dp_T_vec, axis=-1)
    plT_raw = np.linalg.norm(p_l_T, axis=-1)
    ppT_raw = np.linalg.norm(p_p_T, axis=-1)
    plT_mag = np.clip(plT_raw, 1e-12, None)
    ppT_mag = np.clip(ppT_raw, 1e-12, None)
    dpT_mag = np.clip(dp_T, 1e-12, None)
    cos_dalpha = np.clip((-p_l_T * dp_T_vec).sum(axis=-1) / (plT_mag * dpT_mag), -1.0, 1.0)
    cos_dphi = np.clip((-p_l_T * p_p_T).sum(axis=-1) / (plT_mag * ppT_mag), -1.0, 1.0)
    delta_pT = np.where(tki_mask, dp_T, np.nan)
    delta_alpha_T = np.where(tki_mask & (plT_raw > 1e-4) & (dp_T > 1e-4), np.degrees(np.arccos(cos_dalpha)), np.nan)
    delta_phi_T = np.where(tki_mask & (plT_raw > 1e-4) & (ppT_raw > 1e-4), np.degrees(np.arccos(cos_dphi)), np.nan)

    # Remnant mass excess (for nuclear targets)
    has_nuc = is_nuc.any(axis=1)
    idx_nuc = np.argmax(np.where(is_nuc, 1, 0), axis=1)
    rem_mass = np.where(has_nuc, mass[ar, idx_nuc], np.nan)
    rem_pdg = np.where(has_nuc, pdg[ar, idx_nuc], 0)
    rem_exc = np.full(N, np.nan, dtype=np.float64)
    if nuc_ref_mass_map is not None:
        refs = np.array([nuc_ref_mass_map.get(int(p_), np.nan) for p_ in rem_pdg], dtype=np.float64)
        rem_exc = np.where(has_nuc & np.isfinite(refs), (rem_mass - refs) * 1e3, np.nan)  # MeV

    return dict(
        E_nu=E_nu,
        has_cc=has_cc.astype(np.int32),
        E_lep=E_lep,
        p_lep=p_lep,
        cos_lep=cos_lep,
        Q2=Q2,
        omega=omega,
        W_had=W_had,
        x_Bj=x_Bj,
        y_inel=y_inel,
        n_vis=n_vis,
        n_p=n_p,
        n_n=n_n,
        n_pip=n_pip,
        n_pim=n_pim,
        n_pi0=n_pi0,
        n_gam=n_gam,
        topo=topo,
        p_p1=p_p1,
        cos_p1=cos_p1,
        p_pi1=p_pi1,
        cos_pi1=cos_pi1,
        E_avail=E_avail,
        delta_pT=delta_pT,
        delta_alpha_T=delta_alpha_T,
        delta_phi_T=delta_phi_T,
        rem_exc_MeV=rem_exc,
    )


# --------------------------------------------------------------------------- Plotting + CSV sidecars
def _write_hist_csv(
    csv_path: Path,
    edges: np.ndarray,
    h_t: np.ndarray,
    h_g: np.ndarray,
    c_t: np.ndarray,
    c_g: np.ndarray,
    w1: float,
    ks: float,
    *,
    underflow_truth: int = 0,
    overflow_truth: int = 0,
    underflow_gen: int = 0,
    overflow_gen: int = 0,
):
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow([
            "bin_lo",
            "bin_hi",
            "truth_density",
            "gen_density",
            "truth_count",
            "gen_count",
            "ratio_gen_over_truth",
            "w1",
            "ks",
            "underflow_truth",
            "overflow_truth",
            "underflow_gen",
            "overflow_gen",
        ])
        for i in range(len(h_t)):
            rat = (h_g[i] / h_t[i]) if h_t[i] > 0 else float("nan")
            w.writerow([
                f"{edges[i]:.6g}",
                f"{edges[i + 1]:.6g}",
                f"{h_t[i]:.6g}",
                f"{h_g[i]:.6g}",
                int(c_t[i]),
                int(c_g[i]),
                f"{rat:.6g}" if math.isfinite(rat) else "",
                f"{w1:.6g}" if i == 0 and math.isfinite(w1) else "",
                f"{ks:.6g}" if i == 0 and math.isfinite(ks) else "",
                underflow_truth if i == 0 else "",
                overflow_truth if i == 0 else "",
                underflow_gen if i == 0 else "",
                overflow_gen if i == 0 else "",
            ])


def _plot_panel_grid(
    title: str,
    obs_t: dict[str, np.ndarray],
    obs_g: dict[str, np.ndarray],
    specs: list[tuple[str, str, tuple[float, float], int, bool]],
    png_path: Path,
    plot_data_dir: Path,
    plot_slug: str,
    manifest_rows: list[dict[str, Any]],
    pdf,
    gen_label: str = "M2",
    *,
    keep_pngs: bool = False,
):
    import matplotlib.pyplot as plt

    from nutmeg.plotting import PALETTE, theme_colors

    theme = theme_colors()
    truth_col = theme["ink"]
    gen_col = PALETTE[0]
    n_tot_truth = int(len(next(iter(obs_t.values())))) if obs_t else 0
    n_tot_gen = int(len(next(iter(obs_g.values())))) if obs_g else 0

    ncols = 4
    nrows = int(math.ceil(len(specs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.4 * nrows), constrained_layout=True)
    axes = np.atleast_1d(axes).reshape(-1)
    fig.suptitle(
        f"{title}\nSampled events: Truth N={n_tot_truth:,}  |  {gen_label} N={n_tot_gen:,}",
        fontsize=12.5,
        fontweight="bold",
        color=truth_col,
    )

    metrics: dict[str, dict[str, Any]] = {}
    for idx, (key, xlabel, (lo, hi), nbins, is_int) in enumerate(specs):
        ax = axes[idx]
        vt = obs_t[key]
        vg = obs_g[key]
        vt = vt[np.isfinite(vt)]
        vg = vg[np.isfinite(vg)]
        if is_int:
            edges = np.arange(lo - 0.5, hi + 1.5, 1.0)
        else:
            edges = np.linspace(lo, hi, nbins + 1)

        if len(vt) > 0 and len(vg) > 0:
            # Unclipped histograms: never pile underflow/overflow tails into edge bins!
            under_t = int(np.sum(vt < edges[0]))
            over_t = int(np.sum(vt > edges[-1]))
            under_g = int(np.sum(vg < edges[0]))
            over_g = int(np.sum(vg > edges[-1]))
            ct, _ = np.histogram(vt, bins=edges)
            cg, _ = np.histogram(vg, bins=edges)
            widths = np.diff(edges)
            ht = ct / max(len(vt), 1) / widths
            hg = cg / max(len(vg), 1) / widths
            w1 = _safe_w1(vt, vg)
            ks = _safe_ks(vt, vg)
            tvd = _cat_tvd(vt, vg) if is_int else float("nan")

            centers = 0.5 * (edges[:-1] + edges[1:])
            ax.step(edges[:-1], ht, where="post", color=truth_col, lw=1.6, label=f"Truth (n={len(vt):,})")
            ax.fill_between(edges[:-1], ht, step="post", color=theme["faint"], alpha=0.85)
            err_t = np.sqrt(np.maximum(ct, 0)) / max(len(vt), 1) / widths
            ax.errorbar(centers, ht, yerr=err_t, fmt="none", ecolor=truth_col, elinewidth=0.8, alpha=0.7)
            ax.step(edges[:-1], hg, where="post", color=gen_col, lw=1.6, ls="--", label=f"{gen_label} (n={len(vg):,})")
            err_g = np.sqrt(np.maximum(cg, 0)) / max(len(vg), 1) / widths
            ax.errorbar(centers, hg, yerr=err_g, fmt="none", ecolor=gen_col, elinewidth=0.8, alpha=0.75)

            stat_txt = f"TVD={tvd:.3f}" if is_int else f"W1={w1:.3g}, KS={ks:.3f}"
            ax.set_title(f"{xlabel}\n{stat_txt}", fontsize=9.5)
            metrics[key] = dict(
                w1=round(w1, 5) if math.isfinite(w1) else None,
                ks=round(ks, 5) if math.isfinite(ks) else None,
                tvd=round(tvd, 5) if math.isfinite(tvd) else None,
                truth_mean=round(float(np.mean(vt)), 4),
                gen_mean=round(float(np.mean(vg)), 4),
                n_truth=int(len(vt)),
                n_gen=int(len(vg)),
                underflow_truth=under_t,
                overflow_truth=over_t,
                underflow_gen=under_g,
                overflow_gen=over_g,
            )

            csv_name = f"{plot_slug}__{key}.csv"
            _write_hist_csv(
                plot_data_dir / csv_name,
                edges,
                ht,
                hg,
                ct,
                cg,
                w1,
                ks,
                underflow_truth=under_t,
                overflow_truth=over_t,
                underflow_gen=under_g,
                overflow_gen=over_g,
            )
            manifest_rows.append(dict(
                plot_png=str(png_path.relative_to(png_path.parent.parent)),
                csv_file=f"plot_data/{csv_name}",
                panel=plot_slug,
                observable=key,
                w1=metrics[key]["w1"],
                ks=metrics[key]["ks"],
                tvd=metrics[key]["tvd"],
            ))
        else:
            ax.text(0.5, 0.5, "No events", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(xlabel, fontsize=9.5)
        ax.set_xlabel(xlabel, fontsize=8.5)
        ax.grid(alpha=0.25)
        if idx == 0:
            ax.legend(fontsize=7.5, frameon=True)

    for j in range(len(specs), len(axes)):
        axes[j].axis("off")

    if keep_pngs:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=150)
    pdf.savefig(fig)
    plt.close(fig)
    return metrics


def _plot_topology_and_closure(
    channel_summaries: dict[str, dict],
    gen_summaries: dict[str, dict],
    png_path: Path,
    plot_data_dir: Path,
    manifest_rows: list[dict[str, Any]],
    pdf,
    gen_label: str = "M2",
    *,
    keep_pngs: bool = False,
):
    import matplotlib.pyplot as plt

    from nutmeg.plotting import PALETTE, theme_colors

    theme = theme_colors()
    truth_col = theme["ink"]
    gen_col = PALETTE[0]
    topo_labels = ["CC0pi0p", "CC0pi1p", "CC0piNp", "CC1pi+", "CC1pi0", "CCother", "NC"]
    chs = list(channel_summaries.keys())
    tot_valid = sum(int(channel_summaries[c].get("n_valid", 0)) for c in chs)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), constrained_layout=True)
    axes = axes.reshape(-1)
    fig.suptitle(
        f"Exclusive Topology Breakdown Across Channels (Truth vs {gen_label} — N={tot_valid:,} matched events)",
        fontsize=13,
        fontweight="bold",
        color=truth_col,
    )

    x = np.arange(len(topo_labels))
    w = 0.38
    for i, ch in enumerate(chs[:6]):
        ax = axes[i]
        ft = np.array(channel_summaries[ch]["topo_frac_truth"])
        fg = np.array(channel_summaries[ch]["topo_frac_gen"])
        n_ch = int(channel_summaries[ch].get("n_valid", 0))
        tvd = 0.5 * np.abs(ft - fg).sum()
        ax.bar(x - w / 2, ft, width=w, color=truth_col, alpha=0.85, label="Truth")
        ax.bar(x + w / 2, fg, width=w, color=gen_col, alpha=0.85, label=gen_label)
        ax.set_xticks(x)
        ax.set_xticklabels(topo_labels, rotation=30, ha="right", fontsize=8)
        ax.set_ylabel("Fraction")
        ax.set_title(
            f"{ch} (N={n_ch:,}, Topo TVD={tvd:.3f}, CC: {channel_summaries[ch]['cc_frac_truth']:.3f} vs {channel_summaries[ch]['cc_frac_gen']:.3f})",
            fontsize=9.2,
        )
        ax.grid(axis="y", alpha=0.25)
        if i == 0:
            ax.legend(fontsize=8)

        csv_name = f"topology__{ch}.csv"
        with (plot_data_dir / csv_name).open("w", newline="") as f:
            cw = csv.writer(f)
            cw.writerow(["topology", "truth_frac", "gen_frac", "abs_diff"])
            for tl, a_, b_ in zip(topo_labels, ft, fg):
                cw.writerow([tl, f"{a_:.6f}", f"{b_:.6f}", f"{abs(a_ - b_):.6f}"])
        manifest_rows.append(dict(
            plot_png=str(png_path.relative_to(png_path.parent.parent)),
            csv_file=f"plot_data/{csv_name}",
            panel="topology",
            observable=ch,
            w1=None,
            ks=None,
            tvd=round(float(tvd), 5),
        ))
    for j in range(len(chs[:6]), len(axes)):
        axes[j].axis("off")

    if keep_pngs:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=150)
    pdf.savefig(fig)
    plt.close(fig)


def _plot_scorecard_page(
    step: int,
    ckpt_path: str,
    channel_summaries: dict[str, dict],
    gen_summaries: dict[str, dict],
    png_path: Path,
    pdf,
    val_contract: dict[str, Any] | None = None,
    weight_tag: str = "EMA",
    *,
    keep_pngs: bool = False,
):
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(15, 9.5), gridspec_kw={"height_ratios": [1.1, 1.0]})
    if val_contract is not None:
        cap = int(val_contract.get("slot_cap", 33))
        e_lo = float(val_contract.get("e_lo", 0.2))
        e_hi = float(val_contract.get("e_hi", 9.0))
        contract_tag = f" | slot_cap={cap}, E_nu in [{e_lo:g}, {e_hi:g}) GeV"
    else:
        contract_tag = ""
    fig.suptitle(
        f"M2 Multi-Channel Step-{step:,} High-Stat Physics Validation Scorecard ({weight_tag}, T=1.0{contract_tag})",
        fontsize=14,
        fontweight="bold",
    )

    ax1.axis("off")
    cols1 = ["Channel", "N_gen", "Valid%", "Max |dP_lab| (GeV)", "Ledger%", "CC frac (T/G)", "Topo TVD", "E_lep KS", "Q2 KS", "cos_lep KS", "p_p1 KS", "dpT KS"]
    rows1 = []
    for ch, s in channel_summaries.items():
        m = s["metrics"]
        rows1.append([
            ch,
            f"{s['n_valid']:,}",
            f"{100.0 * s['valid_frac']:.2f}%",
            f"{s['max_lab_closure_GeV']:.2e}",
            f"{100.0 * s['ledger_exact_frac']:.2f}%",
            f"{s['cc_frac_truth']:.3f} / {s['cc_frac_gen']:.3f}",
            f"{s['topo_tvd']:.3f}",
            f"{m.get('E_lep', {}).get('ks', float('nan')):.3f}",
            f"{m.get('Q2', {}).get('ks', float('nan')):.3f}",
            f"{m.get('cos_lep', {}).get('ks', float('nan')):.3f}",
            f"{m.get('p_p1', {}).get('ks', float('nan')):.3f}",
            f"{m.get('delta_pT', {}).get('ks', float('nan')):.3f}",
        ])
    t1 = ax1.table(cellText=rows1, colLabels=cols1, loc="center", cellLoc="center")
    t1.auto_set_font_size(False)
    t1.set_fontsize(8.5)
    t1.scale(1.0, 1.55)
    ax1.set_title("Per-Channel Invariants & Physics Agreement (6 Validation Channels)", fontsize=11, pad=6)

    ax2.axis("off")
    cols2 = ["nu14_Ar40 Generator", "Mode", "N_truth / N_gen", "CC frac (T/G)", "Topo TVD", "E_lep KS", "Q2 KS", "cos_lep KS", "p_p1 KS", "E_avail KS", "dpT KS"]
    rows2 = []
    for gname, s in gen_summaries.items():
        m = s["metrics"]
        rows2.append([
            gname,
            s["mode"],
            f"{s['n_truth']:,} / {s['n_gen']:,}",
            f"{s['cc_frac_truth']:.3f} / {s['cc_frac_gen']:.3f}",
            f"{s['topo_tvd']:.3f}",
            f"{m.get('E_lep', {}).get('ks', float('nan')):.3f}",
            f"{m.get('Q2', {}).get('ks', float('nan')):.3f}",
            f"{m.get('cos_lep', {}).get('ks', float('nan')):.3f}",
            f"{m.get('p_p1', {}).get('ks', float('nan')):.3f}",
            f"{m.get('E_avail', {}).get('ks', float('nan')):.3f}",
            f"{m.get('delta_pT', {}).get('ks', float('nan')):.3f}",
        ])
    t2 = ax2.table(cellText=rows2, colLabels=cols2, loc="center", cellLoc="center")
    t2.auto_set_font_size(False)
    t2.set_fontsize(8.0 if len(rows2) > 6 else 8.5)
    t2.scale(1.0, 1.32 if len(rows2) > 6 else 1.55)
    ax2.set_title(f"Per-Generator z' Differentiation on nu14_Ar40  |  Checkpoint: {Path(ckpt_path).name}", fontsize=11, pad=6)

    if keep_pngs:
        png_path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(png_path, dpi=150)
    pdf.savefig(fig)
    plt.close(fig)


DEFAULT_AR40_TARGET_GENS = [
    "GENIE/G18_10a_02_11a",
    "GENIE/G18_10a_NUISANCE",
    "GENIE/AR23_20i_00_000",
    "GENIE/G21_11a_00_000",
    "GENIE/G18_02a_02_11a",
    "GENIE/CRPA21_04a",
    "NuWro/default",
    "NEUT/default",
    "GiBUU/default",
]


HIGH_E_GE_10GEV_MIN_E_GEV = 10.0
HIGH_E_GE_10GEV_MIN_EVENTS = 50
HIGH_E_GE_10GEV_SPECS: list[tuple[str, str, tuple[float, float], int, bool]] = [
    ("E_nu", "Incoming Neutrino Energy E_nu [GeV]", (10.0, 50.0), 40, False),
    ("E_lep", "CC Lepton Energy E_lep [GeV]", (0.0, 45.0), 40, False),
    ("cos_lep", "CC Lepton cos(theta_lep)", (-1.0, 1.0), 40, False),
    ("Q2", "Four-Momentum Transfer Q^2 [GeV^2]", (0.0, 30.0), 40, False),
    ("omega", "Energy Transfer omega [GeV]", (0.0, 40.0), 40, False),
    ("W_had", "Hadronic Mass W [GeV]", (0.8, 9.0), 40, False),
    ("E_avail", "Available Energy E_avail [GeV]", (0.0, 30.0), 40, False),
    ("p_p1", "Leading Proton |p_p1| [GeV]", (0.0, 8.0), 40, False),
    ("p_pi1", "Leading Charged Pion |p_pi1| [GeV]", (0.0, 8.0), 40, False),
    ("n_vis", "Visible Multiplicity N_vis", (1, 35), 35, True),
    ("n_p", "Proton Multiplicity N_p", (0, 15), 16, True),
    ("n_n", "Neutron Multiplicity N_n", (0, 15), 16, True),
]


def extract_high_e_slice(
    obs_t: dict[str, np.ndarray],
    obs_g: dict[str, np.ndarray],
    zsel: np.ndarray,
    *,
    n_slots_truth: np.ndarray,
    n_slots_gen: np.ndarray,
    lab_closure: np.ndarray,
    ledger_ok: np.ndarray,
    e_min_gev: float = HIGH_E_GE_10GEV_MIN_E_GEV,
    min_events: int = HIGH_E_GE_10GEV_MIN_EVENTS,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]] | None:
    """Extract inclusive (zsel == 0) E_nu >= e_min_gev slice and summary invariants."""
    e_nu = np.asarray(obs_t["E_nu"], dtype=np.float64)
    sel = np.asarray(zsel) == 0
    mask = sel & np.isfinite(e_nu) & (e_nu >= float(e_min_gev))
    n_valid = int(mask.sum())
    if n_valid < int(min_events):
        return None

    ot_hi = {kk: vv[mask] for kk, vv in obs_t.items()}
    og_hi = {kk: vv[mask] for kk, vv in obs_g.items()}
    ft = np.array([(ot_hi["topo"] == k_).mean() for k_ in range(7)], dtype=np.float64)
    fg = np.array([(og_hi["topo"] == k_).mean() for k_ in range(7)], dtype=np.float64)
    topo_tvd = float(0.5 * np.abs(ft - fg).sum())

    ns_t = np.asarray(n_slots_truth)[mask]
    ns_g = np.asarray(n_slots_gen)[mask]
    lc_hi = np.asarray(lab_closure, dtype=np.float64)[mask]
    lg_hi = np.asarray(ledger_ok, dtype=np.float64)[mask]

    summary_entry: dict[str, Any] = dict(
        n_valid=n_valid,
        max_lab_closure_GeV=float(lc_hi.max()),
        ledger_exact_frac=float(lg_hi.mean()),
        max_n_slots_truth=int(ns_t.max()),
        max_n_slots_gen=int(ns_g.max()),
        cc_frac_truth=round(float(ot_hi["has_cc"].mean()), 4),
        cc_frac_gen=round(float(og_hi["has_cc"].mean()), 4),
        topo_tvd=round(topo_tvd, 4),
        metrics={},
    )
    return ot_hi, og_hi, summary_entry


def resolve_validation_contract(saved_ckpt: dict[str, Any], registry: dict[str, Any]) -> dict[str, Any]:
    """Resolve energy support (e.g. e_lo=0.11 for Stream A / e_hi=50.0 high-E), k_backbone, slot_cap, and rate_head."""
    try:
        from nutmeg.m2.channels import MAX_ALLOWED_E_HI, resolve_energy_support
        from nutmeg.m2.qmax import resolve_qmax
        from nutmeg.m2.slot_cap import resolve_slot_cap
    except ImportError:
        from nutmeg.m2.channels import MAX_ALLOWED_E_HI, resolve_energy_support
        from nutmeg.m2.qmax import resolve_qmax
        from nutmeg.m2.slot_cap import resolve_slot_cap

    ckpt_contract = saved_ckpt.get("contract") or {}
    reg_lo, reg_hi = resolve_energy_support(registry)
    allow_hi_hint = (
        bool(ckpt_contract.get("allow_high_e_beyond_9_gev", False))
        or bool(registry.get("allow_high_e_beyond_9_gev", False))
        or (reg_hi > MAX_ALLOWED_E_HI + 1e-12)
    )
    e_lo_eff, e_hi_eff = resolve_energy_support(
        ckpt_contract,
        default_e_lo=reg_lo,
        default_e_hi=reg_hi,
        allow_high_e_beyond_9_gev=True if allow_hi_hint else None,
    )
    allow_high_e_beyond_9_gev = bool(ckpt_contract.get("allow_high_e_beyond_9_gev", False)) or (
        e_hi_eff > MAX_ALLOWED_E_HI + 1e-12
    )
    k_backbone = str(ckpt_contract.get("k_backbone", "base"))
    slot_cap = resolve_slot_cap(ckpt_contract, default=resolve_slot_cap(registry))
    qmax = resolve_qmax(ckpt_contract, default=resolve_qmax(registry))
    model_sd = saved_ckpt.get("model") or {}
    has_rate_head = bool(ckpt_contract.get("rate_head", False)) or any(
        str(k_).startswith("composition.rate_head.") for k_ in model_sd
    )
    rate_knots = int(ckpt_contract.get("rate_knots", 5)) if has_rate_head else 5
    rate_mode = str(
        ckpt_contract.get(
            "rate_mode",
            "direct_log_sigma_over_e" if "composition.rate_head.out_proj.weight" in model_sd else "s_head_residual",
        )
    )
    return dict(
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
        k_backbone=k_backbone,
        slot_cap=slot_cap,
        qmax=qmax,
        rate_head=has_rate_head,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        campaign_profile=str(ckpt_contract.get("campaign_profile", registry.get("campaign_profile", "v1"))),
    )


# --------------------------------------------------------------------------- Main
def main(argv: list[str] | None = None, *, prog: str | None = None):
    t0 = time.monotonic()
    resolved_prog = prog or (Path(sys.argv[0]).name if sys.argv and sys.argv[0] else "nutmeg validate")
    ap = argparse.ArgumentParser(
        prog=resolved_prog,
        description=(
            "High-statistics multi-channel physics validation for NUTMEG M2.\n"
            "Samples matched events, audits conservation/closure invariants, and writes master_plots.pdf and CSV sidecars."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {resolved_prog} --checkpoint runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/val\n"
            f"  {resolved_prog} --checkpoint runs/m2/checkpoint.pt --data-dir data/m2 --out-dir runs/m2/val "
            "--channels nu14_Ar40,nu14_C12 --n-per-channel 20000"
        ),
    )
    ap.add_argument("--checkpoint", type=Path, required=True, help="Path to M2 checkpoint (.pt).")
    ap.add_argument("--data-dir", type=Path, required=True, help="Dataset directory containing worlds.json, shards/, and parse/.")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for master_plots.pdf, plot_data/, and summary.json.")
    ap.add_argument(
        "--channels",
        type=str,
        default="nu14_Ar40,nu-14_Ar40,nu12_Ar40,nu14_C12,nu-12_O16,nu14_p",
        help="Comma-separated validation channels (default: %(default)s).",
    )
    ap.add_argument("--n-per-channel", type=int, default=10000, help="Events to sample per channel (default: %(default)s).")
    ap.add_argument("--n-ar40-per-gen", type=int, default=4000, help="Target events per generator on nu14_Ar40 (default: %(default)s).")
    ap.add_argument("--chunk", type=int, default=16384, help="GPU sampling batch size (default: %(default)s).")
    ap.add_argument("--k-max-slots", type=int, default=450000, help="Adaptive multiplicity bucket ceiling B*M; 0 disables (default: %(default)s).")
    ap.add_argument("--seed", type=int, default=20261130, help="PRNG seed for validation sampling (default: %(default)s).")
    ap.add_argument("--use-raw", action="store_true", help="Use raw weights instead of promoted EMA weights (default: False).")
    ap.add_argument(
        "--keep-pngs",
        action="store_true",
        help="Retain standalone per-page plots/*.png files alongside vector master_plots.pdf (default: False).",
    )
    args = ap.parse_args(argv)

    import torch

    os.environ["SC_PARSE61"] = str(args.data_dir / "parse" / "parse61")
    os.environ["SC_PARSE65"] = str(args.data_dir / "parse" / "s0p")

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    from nutmeg.m2.channels import (
        CHANNELS,
        MAX_ALLOWED_E_HI,
        build_unified_open_catalog,
        cc_lepton_pdg,
    )
    from nutmeg.m2.composition import (
        load_multichan_network_state_dict,
        make_multichan_composition,
    )
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.fast_inference import enable_m2_multichan_fast_inference
    from nutmeg.m2.kinematics import build_multichan_context, build_multichan_k
    from nutmeg.m2.trainer import ParameterEMA, build_zmap_from_registry

    registry = json.loads((args.data_dir / "worlds.json").read_text())
    active_channels = sorted(registry["channels"].keys())
    saved = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    step = int(saved["step"])
    val_contract = resolve_validation_contract(saved, registry)

    ucat = build_unified_open_catalog()
    zmap = build_zmap_from_registry(registry, args.seed, device)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=active_channels,
        device=device,
        seed=args.seed,
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=val_contract["rate_head"],
        rate_knots=val_contract["rate_knots"],
        rate_mode=val_contract["rate_mode"],
        e_lo=val_contract["e_lo"],
        e_hi=val_contract["e_hi"],
        slot_cap=val_contract["slot_cap"],
        allow_high_e_beyond_9_gev=val_contract["allow_high_e_beyond_9_gev"],
    )
    k, k_trainer = build_multichan_k(
        zmap,
        seed=args.seed,
        device=device,
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone=val_contract["k_backbone"],
        slot_cap=val_contract["slot_cap"],
        qmax=val_contract["qmax"],
    )
    context = build_multichan_context(ucat, k_backbone=val_contract["k_backbone"]).to(device)
    network = torch.nn.ModuleDict({"composition": c, "kinematics": k, "context": context, "zmap": zmap})

    load_multichan_network_state_dict(network, saved["model"])
    if not args.use_raw and "ema" in saved:
        ema = ParameterEMA(network, decay=float(saved["ema"].get("decay", 0.999)))
        ema.load_state_dict(saved["ema"], device)
        ema.swap_into(network)
        weight_tag = "EMA"
    else:
        weight_tag = "RAW"
    network.eval()
    k._val59 = True
    k.cmp_eps = 0.0
    enable_m2_multichan_fast_inference(c, ucat, device=device, k_model=k)

    from nutmeg.m2.data.ragged_stream import RaggedTable as _RaggedTableCls

    pdg_tbl_np = ucat["pdg"].cpu().numpy()
    ref_tbl_np = ucat["ref"].cpu().numpy()
    nuc_ref_map = {int(pdg_tbl_np[i]): float(ref_tbl_np[i]) for i in range(len(pdg_tbl_np)) if pdg_tbl_np[i] >= 1000000000}

    args.out_dir.mkdir(parents=True, exist_ok=True)
    plots_dir = args.out_dir / "plots"
    plot_data_dir = args.out_dir / "plot_data"
    if args.keep_pngs:
        plots_dir.mkdir(parents=True, exist_ok=True)
    plot_data_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    from matplotlib.backends.backend_pdf import PdfPages

    from nutmeg.plotting.validation import validation_style

    val_channels = [ch.strip() for ch in args.channels.split(",") if ch.strip()]
    worlds = registry["worlds"]

    def _load_channel_val_rows(ch: str, n_target: int) -> dict[str, torch.Tensor]:
        pts = sorted((args.data_dir / "shards").glob(f"ar_mix_{ch}_val_*.pt"))
        if not pts:
            raise FileNotFoundError(f"No val shards for {ch}")
        parts = []
        tot = 0
        for p_ in pts:
            raw = torch.load(p_, map_location="cpu", weights_only=False)
            tab = (
                _RaggedTableCls(raw, "cpu")
                if val_contract["slot_cap"] == 33
                else _RaggedTableCls(raw, "cpu", M=val_contract["slot_cap"])
            )
            take = min(len(tab), n_target - tot)
            if take <= 0:
                break
            # Deterministic stride across shard to mix worlds evenly
            if take < len(tab):
                idx = torch.linspace(0, len(tab) - 1, take).long()
            else:
                idx = torch.arange(take, dtype=torch.long)
            parts.append(tab.gather(idx))
            tot += take
        if len(parts) == 1:
            return parts[0]
        # Concatenate matching keys
        keys = [kk for kk in parts[0].keys() if torch.is_tensor(parts[0][kk]) and parts[0][kk].ndim >= 1 and len(parts[0][kk]) == len(parts[0]["W"])]
        return {kk: torch.cat([pt_[kk] for pt_ in parts], dim=0) for kk in keys}

    def _truth_lab_arrays(rows: dict[str, torch.Tensor]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        p_cm = rows["p"].double()
        sm = rows["slot_mask"].bool()
        cls = rows["classes"].long().clamp(0, len(pdg_tbl_np) - 1)
        pdg = torch.from_numpy(pdg_tbl_np)[cls].masked_fill(~sm, 0)
        p_lab = _to_lab(p_cm, rows["P"].double(), rows["basis"].double()).masked_fill(~sm[..., None], 0.0)
        return p_lab.numpy(), pdg.numpy(), sm.numpy(), rows["initial_p4"].double().numpy()

    def _run_sampling(ch: str, rows: dict[str, torch.Tensor], seed_base: int) -> dict[str, Any]:
        N = int(len(rows["W"]))
        all_src, all_p4, all_pdg, all_sm = [], [], [], []
        all_ip4, all_lc, all_cc, all_os, all_lg = [], [], [], [], []
        n_c_dead = 0
        n_k_fail = 0
        flag_totals: dict[str, int] = {}
        for ci, s0 in enumerate(range(0, N, args.chunk)):
            s1 = min(s0 + args.chunk, N)
            sub = {kk: vv[s0:s1] for kk, vv in rows.items() if torch.is_tensor(vv) and vv.ndim and len(vv) == N}
            res = sample_multichan_chunk(
                c,
                k,
                context,
                zmap,
                k_trainer,
                ucat,
                ch,
                sub,
                device,
                seed=seed_base + ci * 997,
                k_max_slots=int(args.k_max_slots),
            )
            n_c_dead += res["n_c_dead"]
            n_k_fail += res["n_k_fail"]
            for fk, fv in res["flags"].items():
                flag_totals[fk] = flag_totals.get(fk, 0) + fv
            if res["n_valid"] > 0:
                all_src.append(res["valid_src"] + s0)
                all_p4.append(res["p4_lab"])
                all_pdg.append(res["pdg"])
                all_sm.append(res["slot_mask"])
                all_ip4.append(res["initial_p4"])
                all_lc.append(res["lab_closure"])
                all_cc.append(res["cm_closure"])
                all_os.append(res["on_shell_max"])
                all_lg.append(res["ledger_ok"])
        if not all_src:
            raise RuntimeError(f"Channel {ch} produced 0 valid samples!")
        M_max = max(x.shape[1] for x in all_p4)

        def _pad(t: torch.Tensor) -> torch.Tensor:
            if t.shape[1] == M_max:
                return t
            pad_shape = (t.shape[0], M_max - t.shape[1]) + tuple(t.shape[2:])
            return torch.cat([t, torch.zeros(pad_shape, dtype=t.dtype)], dim=1)

        return dict(
            n_total=N,
            n_c_dead=n_c_dead,
            n_k_fail=n_k_fail,
            n_valid=int(sum(len(x) for x in all_src)),
            flags=flag_totals,
            valid_src=torch.cat(all_src).numpy(),
            p4_lab=torch.cat([_pad(x) for x in all_p4]).numpy(),
            pdg=torch.cat([_pad(x) for x in all_pdg]).numpy(),
            slot_mask=torch.cat([_pad(x) for x in all_sm]).numpy(),
            initial_p4=torch.cat(all_ip4).numpy(),
            lab_closure=torch.cat(all_lc).numpy(),
            cm_closure=torch.cat(all_cc).numpy(),
            on_shell_max=torch.cat(all_os).numpy(),
            ledger_ok=torch.cat(all_lg).numpy(),
        )

    kin_specs = [
        ("E_lep", "CC Lepton Energy E_lep [GeV]", (0.0, 8.0), 40, False),
        ("p_lep", "CC Lepton Momentum |p_lep| [GeV]", (0.0, 8.0), 40, False),
        ("cos_lep", "CC Lepton cos(theta_lep)", (-1.0, 1.0), 40, False),
        ("Q2", "Four-Momentum Transfer Q^2 [GeV^2]", (0.0, 5.0), 40, False),
        ("omega", "Energy Transfer omega [GeV]", (0.0, 6.0), 40, False),
        ("W_had", "Hadronic Mass W [GeV]", (0.8, 3.8), 40, False),
        ("x_Bj", "Bjorken x", (0.0, 2.0), 40, False),
        ("y_inel", "Inelasticity y", (0.0, 1.0), 40, False),
        ("p_p1", "Leading Proton |p_p1| [GeV]", (0.0, 3.0), 40, False),
        ("cos_p1", "Leading Proton cos(theta_p1)", (-1.0, 1.0), 40, False),
        ("p_pi1", "Leading Charged Pion |p_pi1| [GeV]", (0.0, 2.5), 40, False),
        ("E_avail", "Available Energy E_avail [GeV]", (0.0, 4.5), 40, False),
    ]
    mult_tki_specs = [
        ("n_vis", "Visible Multiplicity N_vis", (1, 14), 14, True),
        ("n_p", "Proton Multiplicity N_p", (0, 8), 9, True),
        ("n_n", "Neutron Multiplicity N_n", (0, 8), 9, True),
        ("n_pip", "pi+ Multiplicity", (0, 5), 6, True),
        ("n_pim", "pi- Multiplicity", (0, 5), 6, True),
        ("n_pi0", "pi0 Multiplicity", (0, 5), 6, True),
        ("n_gam", "Photon Multiplicity", (0, 6), 7, True),
        ("delta_pT", "CC0pi+p delta_pT [GeV]", (0.0, 1.5), 35, False),
        ("delta_alpha_T", "CC0pi+p delta_alpha_T [deg]", (0.0, 180.0), 36, False),
        ("delta_phi_T", "CC0pi+p delta_phi_T [deg]", (0.0, 180.0), 36, False),
        ("cos_pi1", "Leading Charged Pion cos(theta)", (-1.0, 1.0), 35, False),
        ("rem_exc_MeV", "Remnant Mass Excess [MeV]", (-5.0, 400.0), 40, False),
    ]

    channel_summaries: dict[str, dict] = {}
    channel_obs_cache: dict[str, tuple[dict, dict, np.ndarray, np.ndarray]] = {}
    channel_inv_cache: dict[str, dict[str, np.ndarray]] = {}
    manifest_rows: list[dict[str, Any]] = []

    print(
        f"[val10k] Checkpoint={args.checkpoint} (step={step}, {weight_tag}, "
        f"slot_cap={val_contract['slot_cap']}, E_nu=[{val_contract['e_lo']:g}, {val_contract['e_hi']:g}) GeV, "
        f"rate_head={val_contract['rate_head']}, rate_knots={val_contract['rate_knots']}), device={device}",
        flush=True,
    )

    # 1. Sample all 6 validation channels
    for ch_idx, ch in enumerate(val_channels):
        t_ch = time.monotonic()
        proj, _ = CHANNELS[ch]
        cc_pdg = int(cc_lepton_pdg(proj))
        nc_pdg = int(proj)
        tbl = c.reactions[ch]

        n_req = max(args.n_per_channel, 20000 if ch == "nu14_Ar40" else args.n_per_channel)
        rows = _load_channel_val_rows(ch, n_req)
        gen = _run_sampling(ch, rows, seed_base=args.seed + ch_idx * 100003)

        # Match truth to valid sampled rows (1:1 initial energy & world match!)
        t_p4, t_pdg, t_sm, t_ip4 = _truth_lab_arrays(rows)
        vs = gen["valid_src"]
        zw = rows["zp_world"].numpy()[vs]
        zsel = rows["zp_sel"].numpy()[vs]

        obs_t = extract_observables(t_p4[vs], t_pdg[vs], t_sm[vs], t_ip4[vs], cc_pdg, nc_pdg, float(tbl.target_mass), nuc_ref_map)
        obs_g = extract_observables(gen["p4_lab"], gen["pdg"], gen["slot_mask"], gen["initial_p4"], cc_pdg, nc_pdg, float(tbl.target_mass), nuc_ref_map)

        # For channel-level aggregate: exclude GiBUU CC-only rows from inclusive CC/NC fraction comparison
        # (since truth GiBUU is CC-only while M2 models inclusive + P(CC)! We evaluate GiBUU CC-only separately!)
        incl_m = zsel == 0
        obs_t_inc = {kk: vv[incl_m] for kk, vv in obs_t.items()}
        obs_g_inc = {kk: vv[incl_m] for kk, vv in obs_g.items()}

        ft = np.array([(obs_t_inc["topo"] == k_).mean() for k_ in range(7)], dtype=np.float64)
        fg = np.array([(obs_g_inc["topo"] == k_).mean() for k_ in range(7)], dtype=np.float64)
        topo_tvd = float(0.5 * np.abs(ft - fg).sum())

        channel_summaries[ch] = dict(
            n_total=gen["n_total"],
            n_c_dead=gen["n_c_dead"],
            n_k_fail=gen["n_k_fail"],
            n_valid=gen["n_valid"],
            valid_frac=round(gen["n_valid"] / max(gen["n_total"], 1), 6),
            flags=gen["flags"],
            max_lab_closure_GeV=float(gen["lab_closure"].max()),
            p99_lab_closure_GeV=float(np.percentile(gen["lab_closure"], 99)),
            max_cm_closure_GeV=float(gen["cm_closure"].max()),
            max_on_shell_GeV2=float(gen["on_shell_max"].max()),
            ledger_exact_frac=float(gen["ledger_ok"].mean()),
            cc_frac_truth=round(float(obs_t_inc["has_cc"].mean()), 4),
            cc_frac_gen=round(float(obs_g_inc["has_cc"].mean()), 4),
            topo_tvd=round(topo_tvd, 4),
            topo_frac_truth=[round(float(x), 5) for x in ft],
            topo_frac_gen=[round(float(x), 5) for x in fg],
            metrics={},
        )
        channel_obs_cache[ch] = (obs_t, obs_g, zw, zsel)
        channel_inv_cache[ch] = dict(
            n_slots_truth=t_sm[vs].sum(axis=1),
            n_slots_gen=gen["slot_mask"].sum(axis=1),
            lab_closure=gen["lab_closure"],
            ledger_ok=gen["ledger_ok"],
        )
        print(
            f"  [{ch:10s}] valid={gen['n_valid']:,}/{gen['n_total']:,} ({100*gen['n_valid']/gen['n_total']:.2f}%), "
            f"max|dP_lab|={gen['lab_closure'].max():.2e}, ledger={100*gen['ledger_ok'].mean():.2f}%, "
            f"CC={obs_t_inc['has_cc'].mean():.3f}/{obs_g_inc['has_cc'].mean():.3f}, topo_TVD={topo_tvd:.3f} ({time.monotonic()-t_ch:.1f}s)",
            flush=True,
        )

    # 2. Render master_plots.pdf + PNGs + CSV sidecars
    pdf_path = args.out_dir / "master_plots.pdf"
    gen_summaries: dict[str, dict] = {}

    with validation_style(), PdfPages(pdf_path) as pdf:
        # First compute per-channel plot metrics (we'll put scorecard on page 1 after computing metrics!)
        # Actually, let's compute per-channel and per-generator metrics, render pages into a second pass or
        # render scorecard last? No — put scorecard on Page 1 by computing quick metrics first, then drawing all pages!
        for ch in val_channels:
            obs_t, obs_g, zw, zsel = channel_obs_cache[ch]
            incl_m = zsel == 0
            obs_t_inc = {kk: vv[incl_m] for kk, vv in obs_t.items()}
            obs_g_inc = {kk: vv[incl_m] for kk, vv in obs_g.items()}
            m_quick = {}
            for key in ("E_lep", "Q2", "cos_lep", "p_p1", "E_avail", "delta_pT"):
                vt = obs_t_inc[key][np.isfinite(obs_t_inc[key])]
                vg = obs_g_inc[key][np.isfinite(obs_g_inc[key])]
                m_quick[key] = dict(ks=_safe_ks(vt, vg), w1=_safe_w1(vt, vg))
            channel_summaries[ch]["metrics"] = m_quick

        # Per-generator breakdown on nu14_Ar40 (automatically includes Stream A AR23_20i & G21_11a SuSAv2 when present)
        target_gens = list(DEFAULT_AR40_TARGET_GENS)
        gen_obs_pairs: dict[str, tuple[dict, dict, str]] = {}
        if "nu14_Ar40" in channel_obs_cache:
            obs_t, obs_g, zw, zsel = channel_obs_cache["nu14_Ar40"]
            for gname in target_gens:
                wids = [wi for wi, w in enumerate(worlds) if f"{w['name']}/{w['tune']}" == gname and w["channel"] == "nu14_Ar40"]
                if not wids:
                    continue
                gm = np.isin(zw, wids)
                if gm.sum() < 50:
                    continue
                is_gibuu = gname.startswith("GiBUU/")
                ot_sub = {kk: vv[gm] for kk, vv in obs_t.items()}
                og_sub = {kk: vv[gm] for kk, vv in obs_g.items()}
                cc_t = float(ot_sub["has_cc"].mean())
                cc_g = float(og_sub["has_cc"].mean())
                if is_gibuu:
                    # GiBUU truth is CC-only -> condition generated GiBUU on CC for conditional physics parity!
                    mode_lbl = "CC-only cond."
                    cm_t = ot_sub["has_cc"] == 1
                    cm_g = og_sub["has_cc"] == 1
                    ot_cmp = {kk: vv[cm_t] for kk, vv in ot_sub.items()}
                    og_cmp = {kk: vv[cm_g] for kk, vv in og_sub.items()}
                else:
                    mode_lbl = "Inclusive"
                    ot_cmp, og_cmp = ot_sub, og_sub

                ft = np.array([(ot_cmp["topo"] == k_).mean() for k_ in range(7)], dtype=np.float64)
                fg = np.array([(og_cmp["topo"] == k_).mean() for k_ in range(7)], dtype=np.float64)
                m_g = {}
                for key in ("E_lep", "Q2", "cos_lep", "p_p1", "E_avail", "delta_pT"):
                    vt = ot_cmp[key][np.isfinite(ot_cmp[key])]
                    vg = og_cmp[key][np.isfinite(og_cmp[key])]
                    m_g[key] = dict(ks=_safe_ks(vt, vg), w1=_safe_w1(vt, vg))
                gen_summaries[gname] = dict(
                    mode=mode_lbl,
                    n_truth=int(len(ot_cmp["E_nu"])),
                    n_gen=int(len(og_cmp["E_nu"])),
                    cc_frac_truth=round(cc_t, 4),
                    cc_frac_gen=round(cc_g, 4),
                    topo_tvd=round(float(0.5 * np.abs(ft - fg).sum()), 4),
                    metrics=m_g,
                )
                gen_obs_pairs[gname] = (ot_cmp, og_cmp, mode_lbl)

        gen_label = f"M2 step-{step:,} {weight_tag}"
        # Page 1: Executive Scorecard
        _plot_scorecard_page(
            step,
            str(args.checkpoint),
            channel_summaries,
            gen_summaries,
            plots_dir / "00_scorecard.png",
            pdf,
            val_contract=val_contract,
            weight_tag=weight_tag,
            keep_pngs=bool(args.keep_pngs),
        )

        # Page 2: Exclusive Topology Breakdown across all 6 channels
        _plot_topology_and_closure(
            channel_summaries,
            gen_summaries,
            plots_dir / "01_topology_breakdown.png",
            plot_data_dir,
            manifest_rows,
            pdf,
            gen_label=gen_label,
            keep_pngs=bool(args.keep_pngs),
        )

        # Pages 3..14: Per-channel Kinematics + Multiplicity/TKI grids
        for ch_idx, ch in enumerate(val_channels):
            obs_t, obs_g, _, zsel = channel_obs_cache[ch]
            incl_m = zsel == 0
            ot_inc = {kk: vv[incl_m] for kk, vv in obs_t.items()}
            og_inc = {kk: vv[incl_m] for kk, vv in obs_g.items()}
            mk = _plot_panel_grid(
                f"{ch} — Lepton, Inclusive & Hadron Kinematics (Truth vs {gen_label}, T=1.0)",
                ot_inc,
                og_inc,
                kin_specs,
                plots_dir / f"{2 + 2 * ch_idx:02d}_{ch}_kinematics.png",
                plot_data_dir,
                f"{ch}_kin",
                manifest_rows,
                pdf,
                gen_label=gen_label,
                keep_pngs=bool(args.keep_pngs),
            )
            mm = _plot_panel_grid(
                f"{ch} — Multiplicities, TKI & Remnant Mass Excess (Truth vs {gen_label}, T=1.0)",
                ot_inc,
                og_inc,
                mult_tki_specs,
                plots_dir / f"{3 + 2 * ch_idx:02d}_{ch}_mult_tki.png",
                plot_data_dir,
                f"{ch}_mult_tki",
                manifest_rows,
                pdf,
                gen_label=gen_label,
                keep_pngs=bool(args.keep_pngs),
            )
            channel_summaries[ch]["metrics"] = {**mk, **mm}

        # Final Pages: Per-Generator z' Differentiation on nu14_Ar40 (including GiBUU CC-only!)
        gen_kin_specs = [
            ("E_lep", "E_lep [GeV]", (0.0, 8.0), 36, False),
            ("cos_lep", "cos(theta_lep)", (-1.0, 1.0), 36, False),
            ("Q2", "Q^2 [GeV^2]", (0.0, 4.5), 36, False),
            ("W_had", "W_had [GeV]", (0.8, 3.6), 36, False),
            ("p_p1", "Leading Proton |p_p1| [GeV]", (0.0, 2.5), 36, False),
            ("p_pi1", "Leading Pion |p_pi1| [GeV]", (0.0, 2.0), 36, False),
            ("E_avail", "E_avail [GeV]", (0.0, 4.0), 36, False),
            ("delta_pT", "CC0pi+p delta_pT [GeV]", (0.0, 1.4), 32, False),
            ("n_p", "Proton Multiplicity N_p", (0, 7), 8, True),
            ("n_n", "Neutron Multiplicity N_n", (0, 7), 8, True),
            ("n_pip", "pi+ Multiplicity", (0, 4), 5, True),
            ("n_pi0", "pi0 Multiplicity", (0, 4), 5, True),
        ]
        for gi, (gname, (ot_cmp, og_cmp, mode_lbl)) in enumerate(gen_obs_pairs.items()):
            slug = "gen_" + gname.replace("/", "_")
            mg = _plot_panel_grid(
                f"nu14_Ar40 — {gname} ({mode_lbl}; CC frac T={gen_summaries[gname]['cc_frac_truth']:.3f} vs G={gen_summaries[gname]['cc_frac_gen']:.3f})",
                ot_cmp,
                og_cmp,
                gen_kin_specs,
                plots_dir / f"{20 + gi:02d}_{slug}.png",
                plot_data_dir,
                slug,
                manifest_rows,
                pdf,
                gen_label=gen_label,
                keep_pngs=bool(args.keep_pngs),
            )
            gen_summaries[gname]["metrics"] = mg

        # Dedicated High-E (E_nu >= 10 GeV) panels when checkpoint/registry support exceeds 9.0 GeV
        high_e_summaries: dict[str, dict[str, Any]] = {}
        if val_contract["e_hi"] > MAX_ALLOWED_E_HI + 1e-12:
            hi_idx = 0
            for ch in val_channels:
                obs_t, obs_g, _, zsel = channel_obs_cache[ch]
                inv_c = channel_inv_cache[ch]
                hi_res = extract_high_e_slice(
                    obs_t,
                    obs_g,
                    zsel,
                    n_slots_truth=inv_c["n_slots_truth"],
                    n_slots_gen=inv_c["n_slots_gen"],
                    lab_closure=inv_c["lab_closure"],
                    ledger_ok=inv_c["ledger_ok"],
                )
                if hi_res is None:
                    continue
                ot_hi, og_hi, hi_entry = hi_res
                slug_hi = f"{ch}_high_e_ge10gev"
                m_hi = _plot_panel_grid(
                    f"{ch} — High-E Slice (E_nu >= 10 GeV, N={hi_entry['n_valid']:,}, "
                    f"max slots T/G={hi_entry['max_n_slots_truth']}/{hi_entry['max_n_slots_gen']}, "
                    f"max|dP|={hi_entry['max_lab_closure_GeV']:.1e} GeV) — Truth vs {gen_label}",
                    ot_hi,
                    og_hi,
                    HIGH_E_GE_10GEV_SPECS,
                    plots_dir / f"{30 + hi_idx:02d}_{slug_hi}.png",
                    plot_data_dir,
                    slug_hi,
                    manifest_rows,
                    pdf,
                    gen_label=gen_label,
                    keep_pngs=bool(args.keep_pngs),
                )
                hi_entry["metrics"] = m_hi
                high_e_summaries[ch] = hi_entry
                hi_idx += 1

    # Write plot_data/manifest.csv
    manifest_path = plot_data_dir / "manifest.csv"
    with manifest_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["plot_png", "csv_file", "panel", "observable", "w1", "ks", "tvd"])
        w.writeheader()
        w.writerows(manifest_rows)

    summary = dict(
        checkpoint=str(args.checkpoint),
        step=step,
        weights=weight_tag,
        temperature=1.0,
        e_lo_gev=val_contract["e_lo"],
        e_hi_gev=val_contract["e_hi"],
        allow_high_e_beyond_9_gev=val_contract["allow_high_e_beyond_9_gev"],
        slot_cap=val_contract["slot_cap"],
        k_backbone=val_contract["k_backbone"],
        rate_head=val_contract["rate_head"],
        rate_knots=val_contract["rate_knots"],
        campaign_profile=val_contract["campaign_profile"],
        elapsed_s=round(time.monotonic() - t0, 1),
        channels=channel_summaries,
        nu14_Ar40_by_generator=gen_summaries,
        master_plots_pdf=str(pdf_path),
        manifest_csv=str(manifest_path),
    )
    if val_contract["e_hi"] > MAX_ALLOWED_E_HI + 1e-12:
        summary["high_e_ge_10gev"] = high_e_summaries
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"[val10k] DONE in {summary['elapsed_s']:.1f}s -> {pdf_path}", flush=True)


if __name__ == "__main__":
    main()
