"""Unified multi-target, multi-projectile M2 training stack.

Combines:
- Multi-target / multi-projectile support (Ar40, C12, O16, H1 proton, neutron;
  nu_mu, anti-nu_mu, nu_e, anti-nu_e, plus e- compatibility) with trainable
  KinematicsContext, SharedC76, unified open nuclear catalog, and GPU Triton
  FusedSupport completion masks.
- Verified M2_FAST_TIER=exact speedups (FastCausalTrunk90, clean compiled K
  graphs, compiled causal SDPA C, GPU ParticleGridCache, FastFlatGrad with
  async K DDP overlap, parallel geometry prefetch).
- Stable, KV-cached multi-flavor GiBUU CC-only option3 with warmup masking,
  per-row certification, and zero-bias P(CC) gauge anchor.
- z' geometry upgrades (zdim=16): observable-only MDS D_ij (stripping C
  remnant-mode and K last-split remnant-mass terms) with gentle lambda_mds,
  and exact 10% z' convex-mixture supervision on inclusive non-dial rows.
"""
from __future__ import annotations

import nutmeg._runtime  # noqa: F401  # ensure standalone kernel runtime

from .channels import (
    CHANNELS,
    NUISANCE_CHANNELS,
    TARGET_INFO,
    build_unified_open_catalog,
    cc_lepton_pdg,
    compute_closure_rank,
    lepton_family_codes,
)
from .fast_inference import (
    DEFAULT_A100_40GB_CHUNK,
    DEFAULT_FUSED_INVERSE_MODE,
    DEFAULT_INFERENCE_CHUNK,
    DEFAULT_K_MAX_SLOTS,
    DEFAULT_VM_SYNC_STRIDE,
    enable_m2_multichan_fast_inference,
    install_fast_m2_c_sample,
    install_fast_m2_k_sample,
    load_m2_multichan_inference_defaults,
    pad_slot_dim,
    partition_sorted_k_buckets,
)
from .kinematics import (
    assert_canonical_closure_slot,
    build_sampled_rows_multichan,
    canonicalize_closure_slot,
)
from .slot_cap import (
    DEFAULT_SLOT_CAP,
    SUPPORTED_SLOT_CAPS,
    TwoLevelCompletionTable,
    count_cap_out_of_scope,
    length_edges_for_slot_cap,
    mask128,
    pad_event_slots_to_cap,
    resolve_slot_cap,
    s_max_for_slot_cap,
    upcast_slot_cap_state_dict,
    uses_mask128,
    validate_slot_cap,
)

__all__ = [
    "DEFAULT_A100_40GB_CHUNK",
    "DEFAULT_FUSED_INVERSE_MODE",
    "DEFAULT_INFERENCE_CHUNK",
    "DEFAULT_K_MAX_SLOTS",
    "DEFAULT_VM_SYNC_STRIDE",
    "enable_m2_multichan_fast_inference",
    "install_fast_m2_c_sample",
    "install_fast_m2_k_sample",
    "load_m2_multichan_inference_defaults",
    "pad_slot_dim",
    "partition_sorted_k_buckets",
    "CHANNELS",
    "NUISANCE_CHANNELS",
    "TARGET_INFO",
    "cc_lepton_pdg",
    "lepton_family_codes",
    "compute_closure_rank",
    "build_unified_open_catalog",
    "canonicalize_closure_slot",
    "assert_canonical_closure_slot",
    "build_sampled_rows_multichan",
    "DEFAULT_SLOT_CAP",
    "SUPPORTED_SLOT_CAPS",
    "TwoLevelCompletionTable",
    "validate_slot_cap",
    "s_max_for_slot_cap",
    "uses_mask128",
    "length_edges_for_slot_cap",
    "resolve_slot_cap",
    "mask128",
    "count_cap_out_of_scope",
    "pad_event_slots_to_cap",
    "upcast_slot_cap_state_dict",
]
