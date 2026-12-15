"""Multi-channel M2 shard planner and compact ``worlds.json`` registry generator."""
from __future__ import annotations

import glob
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np

from . import sterm as ST
from .builder_discovery import (
    _analytic_inv_e_flux_block,
    _exp_flux_block,
    _find_exp_bank,
    _find_first_h5_glob,
    _find_unseen_exp_banks,
    _mono_grid_block,
    _resolve_plan_energy_bounds,
)
from .builder_flux_rates import (
    audit_high_e_rate_coverage,
    stamp_world_abs_rate_metadata,
)
from .builder_rates import (
    DEFAULT_DIAL_ROOT,
    DEFAULT_DIAL_SIDECAR,
    DEFAULT_DIAL_TABLE,
    DEFAULT_GENIE_AR_ROOT,
    DEFAULT_GENIE_C_ROOT,
    DEFAULT_NUISANCE_ROOT,
    DEFAULT_STREAM_A_AR40_ROOT,
    DEFAULT_STREAM_A_NUISANCE_ROOT,
    HARMONISE_BY_GEN,
    HIGH_E_SUPPLEMENT_SPECS,
    NUISANCE_GENS,
    STREAM_A_CHANNEL_ROWS,
    STREAM_A_CHANNEL_WEIGHTS,
    STREAM_A_EXCLUDED_CORRUPTED_GENS,
    STREAM_A_EXCLUDED_OOD_TUNES,
    STREAM_A_UNSEEN_GENS,
)
from .channels import (
    CHANNELS,
    DEFAULT_CHANNEL_ROWS,
    DEFAULT_CHANNEL_WEIGHTS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    MAX_ALLOWED_E_HI,
    NUISANCE_CHANNELS,
    STREAM_A_E_LO,
)
from .slot_cap import DEFAULT_SLOT_CAP, resolve_slot_cap, validate_slot_cap


def make_multichan_plan(
    plan_out: str,
    *,
    nuis_root: str = DEFAULT_NUISANCE_ROOT,
    genie_ar_root: str = DEFAULT_GENIE_AR_ROOT,
    genie_c_root: str = DEFAULT_GENIE_C_ROOT,
    dial_root: str = DEFAULT_DIAL_ROOT,
    dial_table: str = DEFAULT_DIAL_TABLE,
    dial_sidecar: str = DEFAULT_DIAL_SIDECAR,
    stream_a_ar40_root: str = DEFAULT_STREAM_A_AR40_ROOT,
    stream_a_nuisance_root: str = DEFAULT_STREAM_A_NUISANCE_ROOT,
    campaign_profile: str = "v1",
    e_lo: float | None = None,
    e_hi: float = DEFAULT_E_HI,
    legacy_e_hi_cap: float | None = None,
    high_e_supplement_root: str | None = None,
    allow_high_e_beyond_9_gev: bool = False,
    require_high_e_abs_rate: bool = False,
    channels: list[str] | None = None,
    channel_rows: dict[str, int] | None = None,
    rows_per_shard: int = 1_000_000,
    val_rows_per_channel: int = 16_384,
    holdout_gibuu: bool = False,
    seed: int = 20261130,
    slot_cap: int = DEFAULT_SLOT_CAP,
) -> dict[str, Any]:
    """Build the complete multi-channel M2 plan JSON across all 18 NUISANCE channels + GENIE + RW.

    ``campaign_profile``:
      - ``"v1"`` (default): stock M2 multi-channel roster, default ``e_lo=0.2 GeV``.
      - ``"stream_a_v2"``: bundled Stream A roster with default ``e_lo=0.11 GeV``, per-world
        ``e_lo_w=0.20`` on legacy ``0.20``-floored GENIE banks, new ``AR23_20i_00_000`` &
        ``G21_11a_00_000`` (SuSAv2) ``nu14_Ar40`` flat-E banks (``has_abs_rate=True``), unseen
        NUISANCE tunes (``G18_02a_02_11a``, ``AR23_20i``, ``G21_11a``, ``NUWRO_SF``, Pittsburgh
        ``NEUT``/``NuWro``), and strict OOD exclusion of ``G18_10a_hf_qel``, ``NEUT592``, and
        ``NUWROv25.11.1``.

    Next-Leg High-$E_\\nu$ opt-in arguments (leave ``None`` / ``False`` for bit-identical ``v1`` / ``stream_a_v2``):
      - ``legacy_e_hi_cap`` (e.g. ``8.0``): caps legacy ``[0.2, 10]`` GeV GENIE banks at
        ``e_hi_w = legacy_e_hi_cap`` via ``s_term.support = [e_lo_w, e_hi_w]`` (reusing exact
        ``log_s_interval_mass`` clamping in ``ChannelSTermsManager`` and ``ChannelRateManager``).
      - ``high_e_supplement_root``: directory holding converted high-$E_\\nu$ supplement H5v2 banks
        (``[8, 10]`` GeV flat + ``[10, e_hi]`` GeV ``1/E`` generated with ``>= 100 GeV`` splines).
      - ``allow_high_e_beyond_9_gev``: explicit gate permitting ``e_hi in (9.0, 50.0]`` GeV ONLY when
        ``legacy_e_hi_cap <= 8.0`` is set.
    """

    if campaign_profile not in ("v1", "stream_a_v2"):
        raise ValueError(f"Unsupported campaign_profile={campaign_profile!r}; expected 'v1' or 'stream_a_v2'")
    is_stream_a = campaign_profile == "stream_a_v2"
    e_lo_eff = (STREAM_A_E_LO if is_stream_a else DEFAULT_E_LO) if e_lo is None else float(e_lo)
    e_lo_eff, e_hi_eff = _resolve_plan_energy_bounds(
        e_lo_eff,
        e_hi,
        legacy_e_hi_cap=legacy_e_hi_cap,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
    )

    chan_list = list(channels) if channels is not None else list(NUISANCE_CHANNELS.keys())
    base_rows = STREAM_A_CHANNEL_ROWS if is_stream_a else DEFAULT_CHANNEL_ROWS
    base_weights = STREAM_A_CHANNEL_WEIGHTS if is_stream_a else DEFAULT_CHANNEL_WEIGHTS
    ch_rows = dict(base_rows, **(channel_rows or {}))

    # Load dial names from existing verified dial_table.npz (graceful fallback for local unit tests)
    if dial_table and os.path.exists(dial_table):
        dt = np.load(dial_table, allow_pickle=True)
        dial_names = (
            [str(x) for x in dt["dial_names"].tolist()]
            if "dial_names" in dt
            else [f"dial_{i}" for i in range(int(dt["dial"].shape[-1]))]
        )
        ndial = int(dt["dial"].shape[-1])
    else:
        ndial = 34
        dial_names = [f"dial_{i}" for i in range(ndial)]

    worlds: list[dict[str, Any]] = []
    channel_summaries: dict[str, Any] = {}
    skipped_empty_banks: list[dict[str, Any]] = []

    def add_world(
        *,
        channel: str,
        tag: str,
        name: str,
        release: str,
        tune: str,
        share: float,
        src_glob: str,
        s_term: dict,
        harm: list[str],
        weights: str = "unit",
        selection: str = "incl",
        held: bool = False,
        kind: str = "h5",
        weight_col: str = "metadata/wght",
        source_extra: dict | None = None,
        dial_world: bool = False,
        mono_stratified: bool = False,
        normalized_only: bool = False,
        rate_total_1e38: float | None = None,
        e_lo_w: float | None = None,
        e_hi_w: float | None = None,
        note: str = "",
    ):
        proj, tgt = CHANNELS[channel]
        w_lo = e_lo_eff if e_lo_w is None else max(e_lo_eff, float(e_lo_w))
        w_hi = e_hi_eff if e_hi_w is None else min(e_hi_eff, float(e_hi_w))
        st_copy = dict(s_term)
        if st_copy.get("mode") in ("stock", "weighted"):
            st_copy.setdefault("support", [w_lo, w_hi])
        src = dict(
            kind=kind,
            glob=src_glob,
            weight_col=weight_col,
            harmonise=list(harm),
            builder="open",
            projectile=proj,
            target=tgt,
            mono_stratified=bool(mono_stratified),
            e_lo_w=w_lo,
            e_hi_w=w_hi,
            **(source_extra or {}),
        )
        w_rec = dict(
            tag=tag,
            channel=channel,
            projectile=proj,
            target=tgt,
            name=name,
            release=release,
            tune=tune,
            share=0.0 if held else float(share),
            selection=selection,
            s_mode=st_copy["mode"],
            s_term=st_copy,
            e_lo_w=w_lo,
            e_hi_w=w_hi,
            weights=weights,
            held_out=bool(held),
            dial_world=bool(dial_world),
            normalized_only=bool(normalized_only),
            rate_total_1e38=rate_total_1e38,
            source=src,
            note=note,
        )
        stamp_world_abs_rate_metadata(
            w_rec,
            inspect_h5=True,
            default_e_lo=e_lo_eff,
            default_e_hi=e_hi_eff,
        )
        worlds.append(w_rec)

    legacy_flat_e_lo = max(e_lo_eff, 0.20)
    if legacy_e_hi_cap is not None:
        legacy_flat_e_hi = min(e_hi_eff, float(legacy_e_hi_cap))
        if legacy_flat_e_hi <= legacy_flat_e_lo:
            raise ValueError(
                f"Invalid legacy_e_hi_cap={legacy_e_hi_cap}: must exceed legacy_flat_e_lo={legacy_flat_e_lo}"
            )
    else:
        legacy_flat_e_hi = e_hi_eff

    for ch in chan_list:
        proj, tgt = CHANNELS[ch]
        start_idx = len(worlds)

        # 1. Our own GENIE + RW banks on nu14_Ar40 (and tuneA on nu14_C12 if present)
        if ch == "nu14_Ar40":
            ar_recoil = "h5_shards_1M_v2_coherent_recoil_fix_20260724"
            lane = "200to10000MeV_uniformE_uniform_0p2to10GeV_autopi0off_regen_20260615"
            tune_a_glob = f"{genie_ar_root}/G18_10a_02_11a/{lane}/{ar_recoil}/train/*.h5"
            if not glob.glob(tune_a_glob):
                tune_a_glob = f"{genie_ar_root}/G18_10a_02_11a/*/{ar_recoil}/train/*.h5"
            if glob.glob(tune_a_glob) or not is_stream_a:
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__tuneA",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_02_11a",
                    share=0.15 if is_stream_a else 0.22,
                    src_glob=tune_a_glob,
                    s_term=dict(mode="stock"),
                    harm=[],
                    weight_col="rate/rate_event_weight",
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    note="Our GENIE Tune A flat-flux sigma-sampled Ar40 bank ([0.20, 9.0) GeV)",
                )
            dial_glob = f"{dial_root}/train/h5v2_zprw_numu_ar40_multidial_20261123_train_000[0-8].h5"
            if glob.glob(dial_glob) or (dial_table and os.path.exists(dial_table)):
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__tuneA_dial",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_02_11a",
                    share=0.07 if is_stream_a else 0.08,
                    src_glob=dial_glob,
                    s_term=dict(mode="stock"),
                    harm=[],
                    weights="raw",
                    kind="h5_dial",
                    weight_col="metadata/wght",
                    dial_world=True,
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    source_extra=dict(dial_table=dial_table, sidecar=dial_sidecar, reuse_passes=4),
                    note="GENIE Tune A 34 active RW dials (jobs 0-899 train, 900-999 held out; [0.20, 9.0) GeV)",
                )
            hf_glob = f"{genie_ar_root}/G18_10a_hf_qel/*/{ar_recoil}/train/*.h5"
            if glob.glob(hf_glob):
                # Stream A keeps G18_10a_hf_qel strictly held out as a clean Ar40 OOD benchmark!
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__hf_qel",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_hf_qel",
                    share=0.0 if is_stream_a else 0.05,
                    src_glob=hf_glob,
                    s_term=dict(mode="stock"),
                    harm=[],
                    held=bool(is_stream_a),
                    weight_col="rate/rate_event_weight",
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    note=(
                        "Our GENIE hf_qel Ar40 bank (STRICTLY HELD OUT as Stream A OOD benchmark)"
                        if is_stream_a
                        else "Our GENIE hf_qel Ar40 bank"
                    ),
                )
            nr_glob = f"{genie_ar_root}/G18_10a_no_res/*/{ar_recoil}/train/*.h5"
            if glob.glob(nr_glob):
                add_world(
                    channel=ch,
                    tag="nu14_Ar40__no_res",
                    name="GENIE",
                    release="ours-G18_10a_02_11a-bank",
                    tune="G18_10a_no_res",
                    share=0.04 if is_stream_a else 0.05,
                    src_glob=nr_glob,
                    s_term=dict(mode="weighted"),
                    harm=[],
                    weight_col="metadata/wght",
                    e_lo_w=legacy_flat_e_lo,
                    e_hi_w=legacy_flat_e_hi,
                    note="Our GENIE no_res flat-E weighted Ar40 bank ([0.20, 9.0) GeV)",
                )

            # New Stream A flat-E [0.11, 9.0) GeV GENIE Ar40 banks (AR23_20i & G21_11a SuSAv2, has_abs_rate=True!)
            if is_stream_a and stream_a_ar40_root:
                stream_a_ar40_specs = [
                    (
                        "nu14_Ar40__ar23_20i",
                        "AR23_20i_00_000",
                        "GENIE",
                        "3.4.0",
                        "AR23_20i_00_000",
                        0.10,
                        "Stream A GENIE AR23_20i_00_000 flat-E [0.11, 9.0) GeV Ar40 bank (has_abs_rate=True)",
                    ),
                    (
                        "nu14_Ar40__g21_11a_susa",
                        "G21_11a_00_000",
                        "GENIE",
                        "3.4.0",
                        "G21_11a_00_000",
                        0.10,
                        "Stream A GENIE G21_11a_00_000 (SuSAv2) flat-E [0.11, 9.0) GeV Ar40 bank (has_abs_rate=True)",
                    ),
                ]
                for w_tag, dir_key, g_name, g_rel, g_tune, w_share, w_note in stream_a_ar40_specs:
                    g_pat = _find_first_h5_glob(
                        [
                            f"{stream_a_ar40_root}/{dir_key}/h5_shards_1M_v2/train/*.h5",
                            f"{stream_a_ar40_root}/{dir_key}/*/h5_shards_1M_v2/train/*.h5",
                            f"{stream_a_ar40_root}/{dir_key}/train/*.h5",
                            f"{stream_a_ar40_root}/numu_Ar40/{dir_key}/*/train/*.h5",
                            f"{stream_a_ar40_root}/numu_Ar40/{dir_key}/train/*.h5",
                        ]
                    )
                    if g_pat is not None:
                        add_world(
                            channel=ch,
                            tag=w_tag,
                            name=g_name,
                            release=g_rel,
                            tune=g_tune,
                            share=w_share,
                            src_glob=g_pat,
                            s_term=dict(mode="stock"),
                            harm=[],
                            weight_col="rate/rate_event_weight",
                            e_lo_w=e_lo_eff,
                            e_hi_w=min(e_hi_eff, DEFAULT_E_HI) if allow_high_e_beyond_9_gev else e_hi_eff,
                            note=w_note,
                        )
        elif ch == "nu14_C12" and glob.glob(f"{genie_c_root}/train/*.h5"):
            add_world(
                channel=ch,
                tag="nu14_C12__tuneA",
                name="GENIE",
                release="ours-G18_10a_02_11a-bank",
                tune="G18_10a_02_11a",
                share=0.08 if is_stream_a else 0.10,
                src_glob=f"{genie_c_root}/train/*.h5",
                s_term=dict(mode="stock"),
                harm=[],
                weight_col="rate/rate_event_weight",
                e_lo_w=legacy_flat_e_lo,
                e_hi_w=legacy_flat_e_hi,
                note="Our GENIE Tune A C12 bank ([0.20, 9.0) GeV)",
            )

        # 1b. Optional High-E_nu Next-Leg supplement banks ([8, 10] flat + [10, e_hi] 1/E, >=100 GeV splines)
        if high_e_supplement_root and os.path.isdir(high_e_supplement_root):
            for (
                sup_ch,
                tag_suf,
                dir_pat,
                g_name,
                g_rel,
                g_tune,
                s_mode,
                sup_lo,
                sup_hi,
                w_col,
                sup_share,
                flux_kind,
            ) in HIGH_E_SUPPLEMENT_SPECS:
                if sup_ch != ch:
                    continue
                eff_lo_s = max(e_lo_eff, float(sup_lo))
                eff_hi_s = e_hi_eff if sup_hi is None else min(e_hi_eff, float(sup_hi))
                if eff_lo_s >= eff_hi_s - 1e-6:
                    continue
                g_pat = _find_first_h5_glob(
                    [
                        f"{high_e_supplement_root}/{dir_pat}/h5v2_cap120_1M/train/*.h5",
                        f"{high_e_supplement_root}/{dir_pat}/h5_shards_1M_v2/train/*.h5",
                        f"{high_e_supplement_root}/{dir_pat}/train/*.h5",
                    ]
                )
                if g_pat is None:
                    continue
                if s_mode == "flux_tilt" and flux_kind == "inv_e":
                    fb = _analytic_inv_e_flux_block(
                        eff_lo_s,
                        eff_hi_s,
                        source=f"high_e_nextleg:{dir_pat}:1/E",
                    )
                    st_sup: dict[str, Any] = dict(mode="flux_tilt", flux=fb)
                    # Do NOT force normalized_only=True: stamp_world_abs_rate_metadata inspects
                    # /rate/normalization/absolute_calibrated and fails closed if uncalibrated.
                    norm_only = False
                else:
                    st_sup = dict(mode=s_mode, support=[eff_lo_s, eff_hi_s])
                    norm_only = False
                # Weight contract:
                # - s_mode=="weighted" (no_res 8-10 flat): weights="unit" (matches nu14_Ar40__no_res; zp_sfac=raw/mean_w,
                #   avoiding quadratic zp_w*zp_sfac double-weighting on nll_s!).
                # - s_mode=="flux_tilt" with metadata/wght (no_res 10-50 invE): zp_sfac=1.0, so weights="raw" applies
                #   exact linear metadata/wght cross-section weighting under 1/E flux_tilt!
                # - Unweighted sigma-sampled banks (rate/rate_event_weight): weights="unit".
                add_world(
                    channel=ch,
                    tag=f"{ch}__{tag_suf}",
                    name=g_name,
                    release=g_rel,
                    tune=g_tune,
                    share=sup_share,
                    src_glob=g_pat,
                    s_term=st_sup,
                    harm=[],
                    weights="raw" if (s_mode == "flux_tilt" and w_col == "metadata/wght") else "unit",
                    weight_col=w_col,
                    normalized_only=norm_only,
                    e_lo_w=eff_lo_s,
                    e_hi_w=eff_hi_s,
                    note=f"High-E Next-Leg supplement {dir_pat} ([{eff_lo_s:g}, {eff_hi_s:g}) GeV, {flux_kind})",
                )

        # 2. All 9 core NUISANCE generator configurations (monoenergetic + experiment flux)
        #    The 9 GeV cap applied only to our problematic June-2026 GENIE banks; clean NUISANCE
        #    experiment banks (DUNE/NuMI/NOvA/T2K across GiBUU, NEUT, NuWro, GENIE) run up to full e_hi_eff.
        nuis_exp_e_hi = e_hi_eff
        nuis_mono_e_hi = min(e_hi_eff, DEFAULT_E_HI) if allow_high_e_beyond_9_gev else e_hi_eff
        mono_sub = ch  # e.g. nu14_Ar40, nu-12_O16, nu14_C12
        for gtag, name, release, tune, gdir, has_mono, weighted, selection in NUISANCE_GENS:
            is_gibuu = gtag == "gibuu"
            held = bool(holdout_gibuu and is_gibuu)
            harm = HARMONISE_BY_GEN[name]

            mb = os.path.join(nuis_root, gdir, "monoenergetic", mono_sub)
            has_this_mono = has_mono and bool(glob.glob(f"{mb}/h5_shards_1M_v2/train/*.h5"))
            eb = _find_exp_bank(nuis_root, gdir, ch, e_lo=e_lo_eff, e_hi=nuis_exp_e_hi)
            has_this_exp = eb is not None

            if not has_this_mono and not has_this_exp:
                continue

            # Split generator budget between mono (70%) and exp (30%) when both exist, else 100% on whichever exists.
            if is_stream_a:
                base_w = 0.052 if ch == "nu14_Ar40" else (0.095 if (ch.endswith("_C12") or ch.endswith("_p")) else 0.11)
            else:
                base_w = 0.065 if ch == "nu14_Ar40" else 0.11
            if has_this_mono and has_this_exp:
                s_m, s_e = base_w * 0.70, base_w * 0.30
            elif has_this_mono:
                s_m, s_e = base_w, 0.0
            else:
                s_m, s_e = 0.0, base_w

            if has_this_mono:
                blk, nf = _mono_grid_block(mb, weighted=weighted, target_pdg=tgt, e_lo=e_lo_eff, e_hi=nuis_mono_e_hi)
                smode = "grid_cc" if is_gibuu else "grid"
                add_world(
                    channel=ch,
                    tag=f"{ch}__{gtag}_mono",
                    name=name,
                    release=release,
                    tune=tune,
                    share=s_m,
                    src_glob=f"{mb}/h5_shards_1M_v2/train/*.h5",
                    s_term=dict(mode=smode, grid=blk),
                    harm=harm,
                    weights="raw" if weighted else "unit",
                    selection=selection,
                    held=held,
                    mono_stratified=True,
                    e_lo_w=e_lo_eff,
                    e_hi_w=nuis_mono_e_hi,
                    source_extra=dict(window=2000),
                    note=f"NUISANCE mono {gdir}/{mono_sub} ({nf} files, stratified round-robin)",
                )
            if has_this_exp:
                if is_gibuu:
                    # GiBUU experiment rows train K + conditional C_list (option3) over [e_lo, e_hi_eff);
                    # s_term mode stays "off" for s_head while cal_sigma_bins provides 0.25-50 GeV CC rate supervision!
                    sterm = dict(mode="off")
                else:
                    fb, nf = _exp_flux_block(eb, e_lo=e_lo_eff, e_hi=nuis_exp_e_hi)
                    sterm = dict(mode="flux_tilt", flux=fb)
                add_world(
                    channel=ch,
                    tag=f"{ch}__{gtag}_exp",
                    name=name,
                    release=release,
                    tune=tune,
                    share=s_e,
                    src_glob=f"{eb}/h5_shards_1M_v2/train/*.h5",
                    s_term=sterm,
                    harm=harm,
                    weights="raw" if weighted else "unit",
                    selection=selection,
                    held=held,
                    e_lo_w=e_lo_eff,
                    e_hi_w=nuis_exp_e_hi,
                    source_extra=dict(window=20000),
                    note=f"NUISANCE exp {gdir}/{os.path.basename(eb)}",
                )

        # 3. Stream A unseen NUISANCE converted banks (Pittsburgh_Tensions2019, T2K_NC1piplus_samples, tutorial AR23)
        #    All experiment banks enforce strict has_abs_rate=False normalized-data masking!
        #    Per Stream A §8 hygiene: Pittsburgh G18_02a is strictly CC-only (selection="cc", s_term mode="off",
        #    exact option3 CC-conditioning) and flux-corrupted NUWRO_Pittsburgh2019 is permanently skipped.
        if is_stream_a and stream_a_nuisance_root:
            unseen_budget = 0.035 if ch.endswith("_Ar40") else 0.060
            for gtag, name, release, tune, gdir, sub_kind, unseen_sel in STREAM_A_UNSEEN_GENS:
                eb_list = _find_unseen_exp_banks(
                    stream_a_nuisance_root,
                    gdir,
                    sub_kind,
                    ch,
                    e_lo=e_lo_eff,
                    e_hi=nuis_exp_e_hi,
                    skipped_out=skipped_empty_banks,
                )
                if not eb_list:
                    continue
                harm = HARMONISE_BY_GEN[name]
                per_bank_share = unseen_budget / float(len(eb_list))
                for b_idx, (bname, eb_path) in enumerate(eb_list):
                    if unseen_sel == "cc":
                        # CC-only experiment bank (like GiBUU exp): train K + option3 CC-conditioned C_list
                        # with s_term mode="off" (no sigma_CC vs sigma_tot s_head bias, has_abs_rate=False).
                        sterm_unseen: dict[str, Any] = dict(mode="off")
                        nf = len(glob.glob(f"{eb_path}/h5_shards_1M_v2/train/*.h5"))
                        mode_note = "selection=cc, option3, s_mode=off, has_abs_rate=False"
                    else:
                        fb, nf = _exp_flux_block(eb_path, e_lo=e_lo_eff, e_hi=nuis_exp_e_hi)
                        sterm_unseen = dict(mode="flux_tilt", flux=fb)
                        mode_note = "flux_tilt, has_abs_rate=False"
                    suffix = f"_{b_idx}" if len(eb_list) > 1 else ""
                    add_world(
                        channel=ch,
                        tag=f"{ch}__{gtag}_exp{suffix}",
                        name=name,
                        release=release,
                        tune=tune,
                        share=per_bank_share,
                        src_glob=f"{eb_path}/h5_shards_1M_v2/train/*.h5",
                        s_term=sterm_unseen,
                        harm=harm,
                        weights="unit",
                        selection=unseen_sel,
                        held=False,
                        normalized_only=True,
                        e_lo_w=e_lo_eff,
                        e_hi_w=nuis_exp_e_hi,
                        source_extra=dict(window=20000),
                        note=f"Stream A unseen NUISANCE {gdir}/{bname} ({nf} files, {mode_note})",
                    )

        # Normalize shares within this channel to sum == 1.0 across active (non-held-out) worlds.
        ch_worlds = worlds[start_idx:]
        tot_s = sum(w["share"] for w in ch_worlds if not w["held_out"])
        if tot_s <= 0.0:
            raise ValueError(f"Channel {ch} has zero active share!")
        for w in ch_worlds:
            if not w["held_out"]:
                w["share"] = w["share"] / tot_s
        n_rows_ch = int(ch_rows.get(ch, rows_per_shard))
        n_shards_ch = max(1, int(math.ceil(n_rows_ch / rows_per_shard)))
        rps_ch = int(math.ceil(n_rows_ch / n_shards_ch))
        channel_summaries[ch] = dict(
            projectile=proj,
            target=tgt,
            target_rows=n_rows_ch,
            shards=n_shards_ch,
            rows_per_shard=rps_ch,
            val_rows=int(val_rows_per_channel),
            channel_weight=float(base_weights.get(ch, 1.0 / len(chan_list))),
            active_worlds=[w["tag"] for w in ch_worlds if not w["held_out"]],
            held_out_worlds=[w["tag"] for w in ch_worlds if w["held_out"]],
        )

    # Hard Stream A safety assertion: never leak held-out OOD benchmark tunes or §8 corrupted Pittsburgh NuWro,
    # and never admit CC-only Pittsburgh G18_02a as selection="incl"!
    if is_stream_a:
        for w in worlds:
            if w.get("held_out") or float(w.get("share", 0.0) or 0.0) <= 0.0:
                continue
            src_glob_s = str((w.get("source") or {}).get("glob", ""))
            tokens = {str(w.get("tune", "")), str(w.get("release", "")), str(w.get("tag", "")), src_glob_s}
            for excl in STREAM_A_EXCLUDED_OOD_TUNES:
                if any(excl in tok for tok in tokens):
                    raise RuntimeError(
                        f"Stream A OOD holdout violation: active training world {w['tag']} matches excluded tune {excl!r}"
                    )
            for bad_gen in STREAM_A_EXCLUDED_CORRUPTED_GENS:
                if any(bad_gen in tok for tok in tokens):
                    raise RuntimeError(
                        f"Stream A §8 corrupted-bank violation: active training world {w['tag']} matches excluded {bad_gen!r}"
                    )
            if "pitt_g18_02a" in str(w.get("tag", "")) and w.get("selection") != "cc":
                raise RuntimeError(
                    f"Stream A §8 CC-only violation: {w['tag']} must use selection='cc', got {w.get('selection')!r}"
                )

    # Normalize channel weights across included channels
    cw_sum = sum(v["channel_weight"] for v in channel_summaries.values())
    for v in channel_summaries.values():
        v["channel_weight"] = v["channel_weight"] / cw_sum

    plan = dict(
        contract="m2_multichan_v2_stream_a" if is_stream_a else "m2_multichan_v1",
        campaign_profile=campaign_profile,
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        energy_support=dict(e_lo=e_lo_eff, e_hi=e_hi_eff),
        excluded_ood_tunes=sorted(STREAM_A_EXCLUDED_OOD_TUNES) if is_stream_a else [],
        skipped_empty_banks=skipped_empty_banks,
        zdim=16,
        ndial=ndial,
        dial_names=dial_names,
        seed=int(seed),
        cap=10.0,
        holdout_gibuu=bool(holdout_gibuu),
        remnant_smear=dict(sigma_GeV=0.0, ablation="rsmear_off"),
        s_quadrature=dict(order=ST.DEFAULT_ORDER, max_panel=ST.DEFAULT_MAX_PANEL, version=ST.VERSION),
        channels=channel_summaries,
        worlds=worlds,
    )
    if legacy_e_hi_cap is not None:
        plan["legacy_e_hi_cap"] = float(legacy_flat_e_hi)
    if high_e_supplement_root:
        plan["high_e_supplement_root"] = str(high_e_supplement_root)
    if allow_high_e_beyond_9_gev and e_hi_eff > MAX_ALLOWED_E_HI + 1e-12:
        plan["allow_high_e_beyond_9_gev"] = True
        plan["high_e_rate_coverage"] = audit_high_e_rate_coverage(plan, fail_if_missing=require_high_e_abs_rate)
    cap_eff = validate_slot_cap(slot_cap)
    if cap_eff != DEFAULT_SLOT_CAP:
        plan["slot_cap"] = cap_eff
    plan["plan_sha256"] = hashlib.sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()
    Path(plan_out).parent.mkdir(parents=True, exist_ok=True)
    Path(plan_out).write_text(json.dumps(plan, indent=1) + "\n")
    return plan


def make_registry_from_plan(plan: dict) -> dict:
    """Compact worlds.json registry stored in shard root (mirrors zp.make_mixed.registry)."""
    legacy_cap = plan.get("legacy_e_hi_cap")
    allow_hi = bool(plan.get("allow_high_e_beyond_9_gev", False)) or (
        (legacy_cap is not None) and (float(plan.get("e_hi", DEFAULT_E_HI)) > MAX_ALLOWED_E_HI + 1e-12)
    )
    e_lo_eff, e_hi_eff = _resolve_plan_energy_bounds(
        float(plan.get("e_lo", DEFAULT_E_LO)),
        float(plan.get("e_hi", DEFAULT_E_HI)),
        legacy_e_hi_cap=float(legacy_cap) if legacy_cap is not None else None,
        allow_high_e_beyond_9_gev=allow_hi,
    )
    keep = (
        "tag",
        "channel",
        "projectile",
        "target",
        "name",
        "release",
        "tune",
        "selection",
        "s_mode",
        "s_term",
        "e_lo_w",
        "e_hi_w",
        "has_abs_rate",
        "rate_total_1e38",
        "log_rate_total_1e38",
        "normalized_only",
        "weights",
        "share",
        "held_out",
        "dial_world",
        "note",
    )
    out = dict(
        contract=plan["contract"],
        campaign_profile=plan.get("campaign_profile", "v1"),
        e_lo=e_lo_eff,
        e_hi=e_hi_eff,
        energy_support=dict(e_lo=e_lo_eff, e_hi=e_hi_eff),
        excluded_ood_tunes=list(plan.get("excluded_ood_tunes", [])),
        zdim=plan["zdim"],
        ndial=plan["ndial"],
        dial_names=plan["dial_names"],
        seed=plan["seed"],
        cap=plan["cap"],
        holdout_gibuu=plan.get("holdout_gibuu", False),
        remnant_smear=plan.get("remnant_smear"),
        s_quadrature=plan.get("s_quadrature"),
        channels=plan["channels"],
        plan_sha256=plan["plan_sha256"],
        worlds=[
            {k: w.get(k) for k in keep} | dict(harmonise=w["source"].get("harmonise", []))
            for w in plan["worlds"]
        ],
    )
    if legacy_cap is not None:
        out["legacy_e_hi_cap"] = float(legacy_cap)
    if allow_hi and e_hi_eff > MAX_ALLOWED_E_HI + 1e-12:
        out["allow_high_e_beyond_9_gev"] = True
    if "slot_cap" in plan:
        out["slot_cap"] = resolve_slot_cap(plan)
    return out


# --------------------------------------------------------------------------- Multi-target row encoding
