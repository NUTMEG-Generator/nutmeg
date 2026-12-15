"""Unified multi-target, multi-projectile NUTMEG v0.1 M2 generator stack (zero ``_runtime``).

Combines:
- Multi-target / multi-projectile support (Ar40, C12, O16, H1 proton, neutron;
  nu_mu, anti-nu_mu, nu_e, anti-nu_e, plus e- compatibility) with flat
  ``CompositionGeneratorC76``, ``KinematicsGeneratorK91``, ``RateHeadM2``, ``ZMap``,
  unified open nuclear catalog, and GPU Triton FusedSupport completion masks.
- Transparent legacy v0.0 -> v0.1 checkpoint loading via ``load_m2_checkpoint``
  and ``compat_v0`` (stripping 12 dead O65B params and 3x ZMap triplication).
- Per-instance ``slot_cap`` (33/64/120) and ``qmax`` ceilings with zero process-global
  singletons so heterogeneous models coexist safely in one Python process.
"""
from __future__ import annotations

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
from .models import (
    CompositionGeneratorC76,
    KinematicsGeneratorK91,
    RateHeadM2,
    ZMap,
    load_m2_checkpoint,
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
    "CHANNELS",
    "CompositionGeneratorC76",
    "DEFAULT_A100_40GB_CHUNK",
    "DEFAULT_FUSED_INVERSE_MODE",
    "DEFAULT_INFERENCE_CHUNK",
    "DEFAULT_K_MAX_SLOTS",
    "DEFAULT_SLOT_CAP",
    "DEFAULT_VM_SYNC_STRIDE",
    "KinematicsGeneratorK91",
    "NUISANCE_CHANNELS",
    "RateHeadM2",
    "SUPPORTED_SLOT_CAPS",
    "TARGET_INFO",
    "TwoLevelCompletionTable",
    "ZMap",
    "assert_canonical_closure_slot",
    "build_sampled_rows_multichan",
    "build_unified_open_catalog",
    "canonicalize_closure_slot",
    "cc_lepton_pdg",
    "compute_closure_rank",
    "count_cap_out_of_scope",
    "enable_m2_multichan_fast_inference",
    "install_fast_m2_c_sample",
    "install_fast_m2_k_sample",
    "length_edges_for_slot_cap",
    "lepton_family_codes",
    "load_m2_checkpoint",
    "load_m2_multichan_inference_defaults",
    "mask128",
    "pad_event_slots_to_cap",
    "pad_slot_dim",
    "partition_sorted_k_buckets",
    "resolve_slot_cap",
    "s_max_for_slot_cap",
    "upcast_slot_cap_state_dict",
    "uses_mask128",
    "validate_slot_cap",
]
