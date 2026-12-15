"""Multi-channel, flux-aware soft theory constraints for ``nutmeg.m2`` training and ``nutmeg.adapt`` adaptation.

Uses PEP 562 lazy attribute loading so ``import nutmeg.theory`` incurs zero eager PyTorch/NumPy startup overhead.
"""
from __future__ import annotations

import importlib
from typing import Any

_EXPORTS: dict[str, tuple[str, str]] = {
    # born_cells / born_basis
    "M_MU_GEV": ("born_cells", "M_MU_GEV"),
    "M_E_GEV": ("born_cells", "M_E_GEV"),
    "M_TAU_GEV": ("born_cells", "M_TAU_GEV"),
    "DEFAULT_E_LO": ("born_cells", "DEFAULT_E_LO"),
    "DEFAULT_E_HI": ("born_cells", "DEFAULT_E_HI"),
    "MAX_ALLOWED_E_HI": ("born_cells", "MAX_ALLOWED_E_HI"),
    "HIGH_E_MAX_E_HI": ("born_cells", "HIGH_E_MAX_E_HI"),
    "lepton_mass_from_pdg": ("born_cells", "lepton_mass_from_pdg"),
    "helicity_sign_from_pdg": ("born_cells", "helicity_sign_from_pdg"),
    "energy_floor": ("born_cells", "energy_floor"),
    "make_flux_fn": ("born_cells", "make_flux_fn"),
    "legendre_poly": ("born_cells", "legendre_poly"),
    "compose_born_weights": ("born_cells", "compose_born_weights"),
    "BornFreeMultiChannel": ("born_basis", "BornFreeMultiChannel"),
    # positivity_cone
    "exact_polarization_rays": ("positivity_cone", "exact_polarization_rays"),
    "cba_to_helicity": ("positivity_cone", "cba_to_helicity"),
    "exact_cone_envelope": ("positivity_cone", "exact_cone_envelope"),
    "cone_violation_zscores": ("positivity_cone", "cone_violation_zscores"),
    "positivity_cone_penalty": ("positivity_cone", "positivity_cone_penalty"),
    # multichan_priors
    "match_born_cells": ("multichan_priors", "match_born_cells"),
    "lfu_cba_penalty": ("multichan_priors", "lfu_cba_penalty"),
    "lfu_rate_penalty": ("multichan_priors", "lfu_rate_penalty"),
    "charge_symmetry_cba_penalty": ("multichan_priors", "charge_symmetry_cba_penalty"),
    "charge_symmetry_rate_penalty": ("multichan_priors", "charge_symmetry_rate_penalty"),
    "q_frame_azimuth": ("multichan_priors", "q_frame_azimuth"),
    "azimuthal_harmonic_penalty": ("multichan_priors", "azimuthal_harmonic_penalty"),
    # twin_stencil
    "lab_invariants": ("twin_stencil", "lab_invariants"),
    "rotate_event_to_energy": ("twin_stencil", "rotate_event_to_energy"),
    "mirror_event_about_q": ("twin_stencil", "mirror_event_about_q"),
    "four_point_born_weights": ("twin_stencil", "four_point_born_weights"),
    "build_twin_stencil": ("twin_stencil", "build_twin_stencil"),
    "twin_stencil_penalty": ("twin_stencil", "twin_stencil_penalty"),
    # rate_priors
    "LFU_CHANNEL_PAIRS": ("rate_priors", "LFU_CHANNEL_PAIRS"),
    "CHARGE_SYMMETRY_PAIRS": ("rate_priors", "CHARGE_SYMMETRY_PAIRS"),
    "T1RateGridSpec": ("rate_priors", "T1RateGridSpec"),
    "build_t1_rate_grid": ("rate_priors", "build_t1_rate_grid"),
    "huber_sq": ("rate_priors", "huber_sq"),
    "masked_mean_per_item": ("rate_priors", "masked_mean_per_item"),
    "t1_curvature_prior_loss": ("rate_priors", "t1_curvature_prior_loss"),
    "t1_lfu_rate_prior_loss": ("rate_priors", "t1_lfu_rate_prior_loss"),
    "t1_nubar_rate_prior_loss": ("rate_priors", "t1_nubar_rate_prior_loss"),
}

__all__ = list(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    target = _EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    submod, attr = target
    mod = importlib.import_module(f".{submod}", __name__)
    val = getattr(mod, attr)
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
