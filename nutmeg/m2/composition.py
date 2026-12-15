"""Multi-channel composition generator, reaction tables, rate head, and checkpoint helpers.

Public facade over ``nutmeg.m2.models.{composition_c76, composition_kv, compat_v0,
rate_head, rate_manager, reaction_tables}`` preserving full backward compatibility
for all existing ``nutmeg.m2.composition`` imports with zero ``_runtime`` dependencies.
"""
from __future__ import annotations

from .models.compat_v0 import (
    filter_v0_ema_state,
    filter_v0_state_dict,
    load_m2_checkpoint,
    load_multichan_c_state_dict,
    load_multichan_network_state_dict,
)
from .models.composition_c76 import (
    CompositionGeneratorC76,
    _FastCPrepFeats,
    _FastMultiCBucketForward,
    _FastMultiCPostHead,
    init_features,
    init_features_from_rows,
    make_multichan_composition,
    rows_with_s,
    s_of_rows,
    support_record,
)
from .models.composition_kv import (
    p_cc,
    p_cc_grad,
    sample_composition_kv,
)
from .models.rate_head import (
    RateHeadM2,
    _build_orthonormal_log_e_bspline_transform,
    _eval_clamped_bspline_np,
    _eval_clamped_bspline_torch,
    _eval_flux_spec_np,
    _validate_cal_sigma_bins,
    _validate_flux_rate_bins,
    log_s_interval_mass,
    project_rate_head_knots_state_dict,
    resolve_world_rate_spec,
)
from .models.rate_manager import (
    ChannelRateManager,
    _huber_mse,
    _world_gen_rate_key,
)
from .models.reaction_tables import (
    MultiChannelFusedSupport,
    MultiChannelTables,
    _MultiGPUParticleGridCache,
    nucleus_energy,
    nucleus_floor,
    targets_from_rows_multichan,
)
from .slot_cap import DEFAULT_SLOT_CAP, configure_c_slot_cap  # noqa: F401

__all__ = [
    "ChannelRateManager",
    "CompositionGeneratorC76",
    "MultiChannelFusedSupport",
    "MultiChannelTables",
    "RateHeadM2",
    "_FastCPrepFeats",
    "_FastMultiCBucketForward",
    "_FastMultiCPostHead",
    "_MultiGPUParticleGridCache",
    "_build_orthonormal_log_e_bspline_transform",
    "_eval_clamped_bspline_np",
    "_eval_clamped_bspline_torch",
    "_eval_flux_spec_np",
    "_huber_mse",
    "_validate_cal_sigma_bins",
    "_validate_flux_rate_bins",
    "_world_gen_rate_key",
    "filter_v0_ema_state",
    "filter_v0_state_dict",
    "init_features",
    "init_features_from_rows",
    "load_m2_checkpoint",
    "load_multichan_c_state_dict",
    "load_multichan_network_state_dict",
    "log_s_interval_mass",
    "make_multichan_composition",
    "nucleus_energy",
    "nucleus_floor",
    "p_cc",
    "p_cc_grad",
    "project_rate_head_knots_state_dict",
    "resolve_world_rate_spec",
    "rows_with_s",
    "s_of_rows",
    "sample_composition_kv",
    "support_record",
    "targets_from_rows_multichan",
]
