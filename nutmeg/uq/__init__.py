"""Uncertainty quantification math core for NUTMEG (``nutmeg.uq``)."""
from __future__ import annotations

import importlib
import importlib.resources as pkg_resources
import json
from typing import Any

UQ_FAST_ADAPT_CONTRACT = "2026-12-08-r2fixes"


def assert_uq_fast_adapt_contract(expected: str = UQ_FAST_ADAPT_CONTRACT) -> str:
    """Fail closed if the loaded ``nutmeg.uq`` package does not match ``expected``."""
    actual = globals().get("UQ_FAST_ADAPT_CONTRACT", None)
    if actual != expected:
        raise RuntimeError(
            f"uq contract mismatch: loaded UQ_FAST_ADAPT_CONTRACT={actual!r}, expected {expected!r}."
        )
    return str(actual)


def _read_packaged_profile(configs_filename: str) -> dict[str, Any]:
    """Load UQ profile JSON from ``nutmeg.configs`` via ``importlib.resources``."""
    ref = pkg_resources.files("nutmeg.configs").joinpath(configs_filename)
    return json.loads(ref.read_text(encoding="utf-8"))


def load_eval_defaults() -> dict[str, Any]:
    """Return the registered ``uq-eval-fast-v1`` profile dictionary (wheel-safe)."""
    return _read_packaged_profile("uq_eval_defaults.json")


def load_solver_defaults() -> dict[str, Any]:
    """Return the registered ``uq-solver-fast-v1`` profile dictionary (wheel-safe)."""
    return _read_packaged_profile("uq_solver_defaults.json")


def validate_uq_defaults_record(record: dict[str, Any], profile: dict[str, Any]) -> None:
    """Validate a resolved UQ run record and declared overrides against a registered UQ profile."""
    if record["profile"] != profile["profile"]:
        raise ValueError(f"Expected profile {profile['profile']!r}, got {record['profile']!r}")
    defaults = profile["settings"]
    settings = record["settings"]
    if defaults.keys() != settings.keys():
        raise ValueError(f"Missing or unknown settings: {sorted(defaults.keys() ^ settings.keys())}")
    overrides = record.get("overrides", {})
    changed = {key for key in defaults if settings[key] != defaults[key]}
    if overrides.keys() != changed:
        raise ValueError(f"Missing or stale overrides: {sorted(changed ^ overrides.keys())}")
    for key in defaults:
        value = settings[key]
        if key == "cache_gb":
            if not (isinstance(value, str) or (isinstance(value, (int, float)) and not isinstance(value, bool))):
                raise ValueError(f"Invalid type for {key}: {type(value).__name__}")
        elif type(value) is not type(defaults[key]):
            raise ValueError(
                f"Invalid type for {key}: expected {type(defaults[key]).__name__}, got {type(value).__name__}"
            )
        if key in changed:
            entry = overrides[key]
            if entry["from"] != defaults[key] or entry["to"] != value:
                raise ValueError(f"Override values for {key} differ from the profile or resolved run")
            for field_name in ("scope", "reason"):
                if not isinstance(entry.get(field_name), str) or not entry[field_name].strip():
                    raise ValueError(f"Override for {key} needs a non-empty {field_name}")


_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    'BLogSplineRateModel': ('nutmeg.uq.rate_flux', 'BLogSplineRateModel'),
    'BNBFluxSpectrum': ('nutmeg.uq.rate_flux', 'BNBFluxSpectrum'),
    'BNBSharedFluxBasis': ('nutmeg.uq.rate_flux', 'BNBSharedFluxBasis'),
    'BinnedFluxSpectrum': ('nutmeg.uq.rate_flux', 'BinnedFluxSpectrum'),
    'C12LogSplineRateShift': ('nutmeg.uq.rate_flux', 'C12LogSplineRateShift'),
    'CANONICAL_OOD_BENCHMARKS': ('nutmeg.uq.bounds', 'CANONICAL_OOD_BENCHMARKS'),
    'Chi2Result': ('nutmeg.uq.linalg', 'Chi2Result'),
    'CustomObservableUQResult': ('nutmeg.uq.tangents', 'CustomObservableUQResult'),
    'DEFAULT_C_MASKED_EXCLUDED_WORLDS': ('nutmeg.uq.bounds', 'DEFAULT_C_MASKED_EXCLUDED_WORLDS'),
    'DEFAULT_ENU_BANDS_50GEV': ('nutmeg.uq.tangents', 'DEFAULT_ENU_BANDS_50GEV'),
    'DEFAULT_ENU_BANDS_9GEV': ('nutmeg.uq.tangents', 'DEFAULT_ENU_BANDS_9GEV'),
    'DEFAULT_LOCAL_MIN_ESS': ('nutmeg.uq.priors', 'DEFAULT_LOCAL_MIN_ESS'),
    'DEFAULT_LOCAL_VETO_DELTA_Q': ('nutmeg.uq.priors', 'DEFAULT_LOCAL_VETO_DELTA_Q'),
    'DEFAULT_PRIOR_HUBER_C': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_HUBER_C'),
    'DEFAULT_PRIOR_JITTER': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_JITTER'),
    'DEFAULT_PRIOR_KERNEL': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_KERNEL'),
    'DEFAULT_PRIOR_SCALE_FACTOR': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_SCALE_FACTOR'),
    'DEFAULT_PRIOR_WEIGHTING': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_WEIGHTING'),
    'DEFAULT_PRIOR_W_DIAL': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_W_DIAL'),
    'DEFAULT_PRIOR_W_EMP': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_W_EMP'),
    'DEFAULT_PRIOR_W_ISO': ('nutmeg.uq.priors', 'DEFAULT_PRIOR_W_ISO'),
    'DEFAULT_T1XT2_BETA2_EXPLICIT_LR4': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_BETA2_EXPLICIT_LR4'),
    'DEFAULT_T1XT2_BETA2_OPAQUE_SPLIT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_BETA2_OPAQUE_SPLIT'),
    'DEFAULT_T1XT2_V25_BETA2_CONF90_EXPLICIT_LR4': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_BETA2_CONF90_EXPLICIT_LR4'),
    'DEFAULT_T1XT2_V25_BETA2_CONF90_OPAQUE_SPLIT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_BETA2_CONF90_OPAQUE_SPLIT'),
    'DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4'),
    'DEFAULT_T1XT2_V25_BETA2_OPAQUE_SPLIT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_BETA2_OPAQUE_SPLIT'),
    'DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_DELTA0_80D_EXPLICIT_LR4'),
    'DEFAULT_T1XT2_V25_DELTA0_80D_OPAQUE_SPLIT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_DELTA0_80D_OPAQUE_SPLIT'),
    'DEFAULT_T1XT2_V25_GATE_QUANTILE': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_GATE_QUANTILE'),
    'DEFAULT_T1XT2_V25_MIN_DELTA_CAL': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_MIN_DELTA_CAL'),
    'DEFAULT_T1XT2_V25_N_REF': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_N_REF'),
    'DEFAULT_T1XT2_V25_OOD_CORR_SHRINK': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_OOD_CORR_SHRINK'),
    'DEFAULT_T1XT2_V25_OPAQUE_STUDENT_DF': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_OPAQUE_STUDENT_DF'),
    'DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_SCALE_PRIOR_WEIGHT'),
    'DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_SINGLE_BLOCK_WEIGHT'),
    'DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_T1_CORR_SHRINK_ETA1'),
    'DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_T1_ORTHO_FLOOR_TAU0'),
    'DEFAULT_T1XT2_V25_TOP_K': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V25_TOP_K'),
    'DEFAULT_T1XT2_V2_BETA2_CONF90_EXPLICIT_LR4': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_BETA2_CONF90_EXPLICIT_LR4'),
    'DEFAULT_T1XT2_V2_BETA2_CONF90_OPAQUE_SPLIT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_BETA2_CONF90_OPAQUE_SPLIT'),
    'DEFAULT_T1XT2_V2_BETA2_EXPLICIT_LR4': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_BETA2_EXPLICIT_LR4'),
    'DEFAULT_T1XT2_V2_BETA2_OPAQUE_SPLIT': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_BETA2_OPAQUE_SPLIT'),
    'DEFAULT_T1XT2_V2_DELTA0': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_DELTA0'),
    'DEFAULT_T1XT2_V2_GATE_QUANTILE': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_GATE_QUANTILE'),
    'DEFAULT_T1XT2_V2_N_REF': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_N_REF'),
    'DEFAULT_T1XT2_V2_OOD_CORR_SHRINK': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_OOD_CORR_SHRINK'),
    'DEFAULT_T1XT2_V2_TOP_K': ('nutmeg.uq.bounds', 'DEFAULT_T1XT2_V2_TOP_K'),
    'DEFAULT_T1_BETA2_1SIGMA': ('nutmeg.uq.bounds', 'DEFAULT_T1_BETA2_1SIGMA'),
    'DEFAULT_T1_D0': ('nutmeg.uq.bounds', 'DEFAULT_T1_D0'),
    'DEFAULT_T1_FIXED_ETA1': ('nutmeg.uq.bounds', 'DEFAULT_T1_FIXED_ETA1'),
    'DEFAULT_T1_FIXED_TAU0': ('nutmeg.uq.bounds', 'DEFAULT_T1_FIXED_TAU0'),
    'DEFAULT_T1_SHRINKAGE_MODE': ('nutmeg.uq.bounds', 'DEFAULT_T1_SHRINKAGE_MODE'),
    'DEFAULT_TANGENT_BASIS_RECIPE': ('nutmeg.uq.tangents', 'DEFAULT_TANGENT_BASIS_RECIPE'),
    'DEFAULT_TANGENT_DIM': ('nutmeg.uq.tangents', 'DEFAULT_TANGENT_DIM'),
    'DEFAULT_TANGENT_N_C': ('nutmeg.uq.tangents', 'DEFAULT_TANGENT_N_C'),
    'DEFAULT_TANGENT_N_K': ('nutmeg.uq.tangents', 'DEFAULT_TANGENT_N_K'),
    'DEFAULT_TANGENT_N_Z': ('nutmeg.uq.tangents', 'DEFAULT_TANGENT_N_Z'),
    'DatasetTensionResult': ('nutmeg.uq.tension', 'DatasetTensionResult'),
    'EquilibratedPartitionedWoodbury': ('nutmeg.uq.linalg', 'EquilibratedPartitionedWoodbury'),
    'ExperimentBlockSpec': ('nutmeg.uq.tension', 'ExperimentBlockSpec'),
    'ExperimentFluxAudit': ('nutmeg.uq.tension', 'ExperimentFluxAudit'),
    'ExperimentTerm1Spec': ('nutmeg.uq.priors', 'ExperimentTerm1Spec'),
    'ExternalFluxSpectrum': ('nutmeg.uq.rate_flux', 'ExternalFluxSpectrum'),
    'FisherGeometryWeights': ('nutmeg.uq.priors', 'FisherGeometryWeights'),
    'JVP_RELEASE_SCHEMA_VERSION': ('nutmeg.uq.tangents', 'JVP_RELEASE_SCHEMA_VERSION'),
    'LORA_EXCLUDE_EXPANDED_V2': ('nutmeg.uq.lora', 'LORA_EXCLUDE_EXPANDED_V2'),
    'LORA_EXCLUDE_STANDARD_V1': ('nutmeg.uq.lora', 'LORA_EXCLUDE_STANDARD_V1'),
    'LORA_PROFILES': ('nutmeg.uq.lora', 'LORA_PROFILES'),
    'LORA_PROFILE_DEFAULT': ('nutmeg.uq.lora', 'LORA_PROFILE_DEFAULT'),
    'LORA_RMS_FIX_VERSION': ('nutmeg.uq.lora', 'LORA_RMS_FIX_VERSION'),
    'LocalPriorPosteriorResult': ('nutmeg.uq.priors', 'LocalPriorPosteriorResult'),
    'LogSplineRateModel': ('nutmeg.uq.rate_flux', 'LogSplineRateModel'),
    'LogSplineRateShift': ('nutmeg.uq.rate_flux', 'LogSplineRateShift'),
    'LogfoT1Calibration': ('nutmeg.uq.bounds', 'LogfoT1Calibration'),
    'MultiExperimentLocalPriorResult': ('nutmeg.uq.priors', 'MultiExperimentLocalPriorResult'),
    'MultiExperimentRateShapeTarget': ('nutmeg.uq.tension', 'MultiExperimentRateShapeTarget'),
    'NormShapeBlockTransform': ('nutmeg.uq.tension', 'NormShapeBlockTransform'),
    'NuisanceProjectorResult': ('nutmeg.uq.bounds', 'NuisanceProjectorResult'),
    'OODLeakageError': ('nutmeg.uq.bounds', 'OODLeakageError'),
    'OODProvenanceAudit': ('nutmeg.uq.bounds', 'OODProvenanceAudit'),
    'OOD_BENCHMARK_SPECS': ('nutmeg.uq.bounds', 'OOD_BENCHMARK_SPECS'),
    'PhysicalOodGateResult': ('nutmeg.uq.bounds', 'PhysicalOodGateResult'),
    'RAW_KINEMATICS_KEYS': ('nutmeg.uq.tangents', 'RAW_KINEMATICS_KEYS'),
    'RMSFixedLoRAAdapter': ('nutmeg.uq.lora', 'RMSFixedLoRAAdapter'),
    'RankAwareShrinkageResult': ('nutmeg.uq.bounds', 'RankAwareShrinkageResult'),
    'STRIPPED_V01_LORA_PREFIXES': ('nutmeg.uq.lora', 'STRIPPED_V01_LORA_PREFIXES'),
    'SUPPORTED_T1_SHRINKAGE_MODES': ('nutmeg.uq.bounds', 'SUPPORTED_T1_SHRINKAGE_MODES'),
    'SUPPORTED_TANGENT_BASIS_RECIPES': ('nutmeg.uq.tangents', 'SUPPORTED_TANGENT_BASIS_RECIPES'),
    'ScoreBasisTiltModel': ('nutmeg.uq.tangents', 'ScoreBasisTiltModel'),
    'SharedBeamlineFluxBasis': ('nutmeg.uq.rate_flux', 'SharedBeamlineFluxBasis'),
    'StructuredPriorResult': ('nutmeg.uq.priors', 'StructuredPriorResult'),
    'T1xT2UnifiedInterval': ('nutmeg.uq.bounds', 'T1xT2UnifiedInterval'),
    'TangentBasis': ('nutmeg.uq.tangents', 'TangentBasis'),
    'TangentBasisV112': ('nutmeg.uq.tangents', 'TangentBasisV112'),
    'TangentBasisV80': ('nutmeg.uq.tangents', 'TangentBasisV80'),
    'TwoTermT1Band': ('nutmeg.uq.bounds', 'TwoTermT1Band'),
    'UQReleaseBundle': ('nutmeg.uq.tangents', 'UQReleaseBundle'),
    'WoodburyProfile': ('nutmeg.uq.linalg', 'WoodburyProfile'),
    'align_tangent_params_and_dirs': ('nutmeg.uq.tangents', 'align_tangent_params_and_dirs'),
    'apply_alpha_shift_to_model': ('nutmeg.uq.tangents', 'apply_alpha_shift_to_model'),
    'apply_whitener': ('nutmeg.uq.tangents', 'apply_whitener'),
    'assert_ood_generators_strictly_held_out': ('nutmeg.uq.bounds', 'assert_ood_generators_strictly_held_out'),
    'build_block_orthogonal_whitener': ('nutmeg.uq.tangents', 'build_block_orthogonal_whitener'),
    'build_equilibrated_whitener': ('nutmeg.uq.linalg', 'build_equilibrated_whitener'),
    'build_exp120_probes': ('nutmeg.uq.tangents', 'build_exp120_probes'),
    'build_exposure_invariant_nuisance_projector': ('nutmeg.uq.bounds', 'build_exposure_invariant_nuisance_projector'),
    'build_norm_shape_block_transform': ('nutmeg.uq.tension', 'build_norm_shape_block_transform'),
    'build_opaque_woodbury_from_split': ('nutmeg.uq.linalg', 'build_opaque_woodbury_from_split'),
    'build_opaque_woodbury_from_total': ('nutmeg.uq.linalg', 'build_opaque_woodbury_from_total'),
    'build_partitioned_woodbury_from_split': ('nutmeg.uq.linalg', 'build_partitioned_woodbury_from_split'),
    'build_physical_reference_blocks': ('nutmeg.uq.bounds', 'build_physical_reference_blocks'),
    'build_raw_enu_cells': ('nutmeg.uq.tangents', 'build_raw_enu_cells'),
    'build_structured_prior_cov': ('nutmeg.uq.priors', 'build_structured_prior_cov'),
    'build_suite_operator': ('nutmeg.uq.tangents', 'build_suite_operator'),
    'build_topo_stratified_rff': ('nutmeg.uq.tangents', 'build_topo_stratified_rff'),
    'build_universal_enu_probes': ('nutmeg.uq.tangents', 'build_universal_enu_probes'),
    'build_woodbury_nonlin_lowrank_profile': ('nutmeg.uq.linalg', 'build_woodbury_nonlin_lowrank_profile'),
    'build_woodbury_profile': ('nutmeg.uq.linalg', 'build_woodbury_profile'),
    'build_wphys_nsbd_from_var_d': ('nutmeg.uq.tension', 'build_wphys_nsbd_from_var_d'),
    'calibrate_term2_logfo': ('nutmeg.uq.bounds', 'calibrate_term2_logfo'),
    'check_lora_rms_fix_compatibility': ('nutmeg.uq.lora', 'check_lora_rms_fix_compatibility'),
    'clip_bnb_flux_support': ('nutmeg.uq.rate_flux', 'clip_bnb_flux_support'),
    'clip_flux_support': ('nutmeg.uq.rate_flux', 'clip_flux_support'),
    'compute_dataset_tension_diagnostic': ('nutmeg.uq.tension', 'compute_dataset_tension_diagnostic'),
    'compute_exact_param_deltas': ('nutmeg.uq.tangents', 'compute_exact_param_deltas'),
    'compute_exact_term1_cov': ('nutmeg.uq.bounds', 'compute_exact_term1_cov'),
    'compute_excess_ood_stat': ('nutmeg.uq.bounds', 'compute_excess_ood_stat'),
    'compute_fisher_geometry_weights': ('nutmeg.uq.priors', 'compute_fisher_geometry_weights'),
    'compute_invariant_v25_t1_cov': ('nutmeg.uq.bounds', 'compute_invariant_v25_t1_cov'),
    'compute_joint_kish_mc_cov': ('nutmeg.uq.tension', 'compute_joint_kish_mc_cov'),
    'compute_joint_same_beamline_transfer_cov': ('nutmeg.uq.tension', 'compute_joint_same_beamline_transfer_cov'),
    'compute_kish_ess': ('nutmeg.uq.tangents', 'compute_kish_ess'),
    'compute_local_data_weighted_t1_cov': ('nutmeg.uq.priors', 'compute_local_data_weighted_t1_cov'),
    'compute_loo_blended_scale': ('nutmeg.uq.bounds', 'compute_loo_blended_scale'),
    'compute_multi_experiment_local_t1_cov': ('nutmeg.uq.priors', 'compute_multi_experiment_local_t1_cov'),
    'compute_multichannel_fisher_distances': ('nutmeg.uq.priors', 'compute_multichannel_fisher_distances'),
    'compute_pure_nullspace_term1_sigma': ('nutmeg.uq.bounds', 'compute_pure_nullspace_term1_sigma'),
    'compute_rank_aware_t1_shrinkage': ('nutmeg.uq.bounds', 'compute_rank_aware_t1_shrinkage'),
    'compute_same_beamline_transfer_cov': ('nutmeg.uq.rate_flux', 'compute_same_beamline_transfer_cov'),
    'compute_shape_subspace_v25_t1_cov': ('nutmeg.uq.tension', 'compute_shape_subspace_v25_t1_cov'),
    'compute_t1xt2_joint_covariance': ('nutmeg.uq.bounds', 'compute_t1xt2_joint_covariance'),
    'compute_t1xt2_unified_interval': ('nutmeg.uq.bounds', 'compute_t1xt2_unified_interval'),
    'compute_two_term_t1_band': ('nutmeg.uq.bounds', 'compute_two_term_t1_band'),
    'compute_v25_term1_cov': ('nutmeg.uq.bounds', 'compute_v25_term1_cov'),
    'convolve_signed_boot_with_gaussian': ('nutmeg.uq.bounds', 'convolve_signed_boot_with_gaussian'),
    'corr_spd_projection': ('nutmeg.uq.linalg', 'corr_spd_projection'),
    'estimate_c_noise_analytic': ('nutmeg.uq.bounds', 'estimate_c_noise_analytic'),
    'estimate_c_noise_from_boot': ('nutmeg.uq.bounds', 'estimate_c_noise_from_boot'),
    'eval_block_ood_stats': ('nutmeg.uq.bounds', 'eval_block_ood_stats'),
    'evaluate_multi_experiment_bma_and_tension': ('nutmeg.uq.tension', 'evaluate_multi_experiment_bma_and_tension'),
    'evaluate_raw_scores_jvp': ('nutmeg.uq.tangents', 'evaluate_raw_scores_jvp'),
    'evaluate_scores_jvp_on_ctx': ('nutmeg.uq.tangents', 'evaluate_scores_jvp_on_ctx'),
    'evaluate_v25_ood_gate': ('nutmeg.uq.bounds', 'evaluate_v25_ood_gate'),
    'evaluate_v2_ood_gate': ('nutmeg.uq.bounds', 'evaluate_v2_ood_gate'),
    'extract_kinematics_from_lab_arrays': ('nutmeg.uq.tangents', 'extract_kinematics_from_lab_arrays'),
    'extract_lowrank_nonlin_factors': ('nutmeg.uq.linalg', 'extract_lowrank_nonlin_factors'),
    'filter_stripped_v01_lora_for_module': ('nutmeg.uq.lora', 'filter_stripped_v01_lora_for_module'),
    'filter_trainable_params': ('nutmeg.uq.tangents', 'filter_trainable_params'),
    'full_covariance_chi2': ('nutmeg.uq.linalg', 'full_covariance_chi2'),
    'inflate_t1_cov_for_tension': ('nutmeg.uq.tension', 'inflate_t1_cov_for_tension'),
    'inject_rms_fixed_lora': ('nutmeg.uq.lora', 'inject_rms_fixed_lora'),
    'interpolate_ar40_spline_delta_to_grid': ('nutmeg.uq.rate_flux', 'interpolate_ar40_spline_delta_to_grid'),
    'interpolate_spline_delta_to_grid': ('nutmeg.uq.rate_flux', 'interpolate_spline_delta_to_grid'),
    'is_stripped_v01_lora_layer': ('nutmeg.uq.lora', 'is_stripped_v01_lora_layer'),
    'load_lora_checkpoint_into_models': ('nutmeg.uq.lora', 'load_lora_checkpoint_into_models'),
    'load_lora_state_dict': ('nutmeg.uq.lora', 'load_lora_state_dict'),
    'load_m2_multichan_zmap_snapshot': ('nutmeg.uq.priors', 'load_m2_multichan_zmap_snapshot'),
    'lora_state_dict': ('nutmeg.uq.lora', 'lora_state_dict'),
    'map_alpha_to_raw_direction_coeffs': ('nutmeg.uq.tangents', 'map_alpha_to_raw_direction_coeffs'),
    'match_ood_benchmarks': ('nutmeg.uq.bounds', 'match_ood_benchmarks'),
    'mc_var_scale_from_bank': ('nutmeg.uq.linalg', 'mc_var_scale_from_bank'),
    'merge_and_strip_lora': ('nutmeg.uq.lora', 'merge_and_strip_lora'),
    'psd_factor': ('nutmeg.uq.linalg', 'psd_factor'),
    'regularize_stat_cov': ('nutmeg.uq.linalg', 'regularize_stat_cov'),
    'replace_target_covariance': ('nutmeg.uq.tension', 'replace_target_covariance'),
    'resolve_lora_checkpoint_spec': ('nutmeg.uq.lora', 'resolve_lora_checkpoint_spec'),
    'resolve_lora_exclude_substrings': ('nutmeg.uq.lora', 'resolve_lora_exclude_substrings'),
    'restore_model_snapshot': ('nutmeg.uq.tangents', 'restore_model_snapshot'),
    'reweight_events_exp_tilt': ('nutmeg.uq.tangents', 'reweight_events_exp_tilt'),
    'reweight_events_exp_tilt_batch': ('nutmeg.uq.tangents', 'reweight_events_exp_tilt_batch'),
    'run_exposure_invariant_v25_ood_gate': ('nutmeg.uq.bounds', 'run_exposure_invariant_v25_ood_gate'),
    'select_extreme_universes': ('nutmeg.uq.tangents', 'select_extreme_universes'),
    'select_heldout_split': ('nutmeg.uq.priors', 'select_heldout_split'),
    'shape_chi2': ('nutmeg.uq.linalg', 'shape_chi2'),
    'shape_constrained_covariance': ('nutmeg.uq.linalg', 'shape_constrained_covariance'),
    'solve_simplex_kernel_energy_weights': ('nutmeg.uq.priors', 'solve_simplex_kernel_energy_weights'),
    'stamp_lora_metadata': ('nutmeg.uq.lora', 'stamp_lora_metadata'),
    'verify_gauss_markov_excess_risk': ('nutmeg.uq.bounds', 'verify_gauss_markov_excess_risk'),
    'weighted_mean_and_cov': ('nutmeg.uq.priors', 'weighted_mean_and_cov'),
    'whiten_zmap_embeddings_by_fisher': ('nutmeg.uq.priors', 'whiten_zmap_embeddings_by_fisher'),
    'whitened_quad_nll_and_coverage': ('nutmeg.uq.linalg', 'whitened_quad_nll_and_coverage'),
}

__all__ = sorted(
    [
        "UQ_FAST_ADAPT_CONTRACT",
        "assert_uq_fast_adapt_contract",
        "load_eval_defaults",
        "load_solver_defaults",
        "validate_uq_defaults_record",
    ]
    + list(_LAZY_EXPORTS.keys())
)


def __getattr__(name: str) -> Any:
    spec = _LAZY_EXPORTS.get(name)
    if spec is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod = importlib.import_module(spec[0])
    val = getattr(mod, spec[1])
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))
