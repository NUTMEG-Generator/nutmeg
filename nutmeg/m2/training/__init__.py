"""Decomposed M2 multi-channel training stack (zero ``_runtime``)."""
from __future__ import annotations

from ..slot_cap import DEFAULT_SLOT_CAP
from .args import build_arg_parser, resolve_theory_regularizer_config
from .checkpointing import (
    ParameterEMA,
    _clone_tree,
    _extract_zmap_vocab_from_worlds_json,
    _remap_zmap_state_dict,
    _to_device,
    _upgrade_optimizer_state_for_rate_head,
    collect_wd_k_other_params,
    compute_k_weight_norms,
    extract_zmap_vocab_from_registry,
    recover_from_ema_and_reset_optimizer,
    should_step_gradients,
    warm_start_multichan_network,
)
from .eval_loop import evaluate_validation
from .logging_ckpt import run_step_logging_eval_and_ckpt
from .prefetch import (
    _from_np_tree,
    _init_prefetch_worker,
    _load_shard_in_worker,
    _prepare_microbatch_ipc,
    _prepare_microbatch_worker,
    _to_np_tree,
    _unpack_microbatch_ipc,
    side_path_65,
)
from .schedule import (
    DeterministicSchedule,
    _atomic_save,
    _resolve_ddp_env,
    build_zmap_from_registry,
    link_or_copy_checkpoint,
    rate_step_schedule,
    resolve_max_resident,
    select_diverse_ref_worlds,
    theory_step_want_stats,
    validate_trainer_slot_cap_against_registry,
)
from .setup_run import setup_training_run
from .step_loop import run_training_loop


def main(argv: list[str] | None = None, *, prog: str | None = None) -> None:
    """Entry point for ``nutmeg train`` / ``python -m nutmeg.m2.trainer``."""
    run = setup_training_run(argv, prog=prog)
    run_training_loop(run)


__all__ = [
    "DEFAULT_SLOT_CAP",
    "DeterministicSchedule",
    "ParameterEMA",
    "_atomic_save",
    "_clone_tree",
    "_extract_zmap_vocab_from_worlds_json",
    "_from_np_tree",
    "_init_prefetch_worker",
    "_load_shard_in_worker",
    "_prepare_microbatch_ipc",
    "_prepare_microbatch_worker",
    "_remap_zmap_state_dict",
    "_resolve_ddp_env",
    "_to_device",
    "_to_np_tree",
    "_unpack_microbatch_ipc",
    "_upgrade_optimizer_state_for_rate_head",
    "build_arg_parser",
    "build_zmap_from_registry",
    "collect_wd_k_other_params",
    "compute_k_weight_norms",
    "evaluate_validation",
    "extract_zmap_vocab_from_registry",
    "link_or_copy_checkpoint",
    "main",
    "rate_step_schedule",
    "recover_from_ema_and_reset_optimizer",
    "resolve_max_resident",
    "resolve_theory_regularizer_config",
    "run_step_logging_eval_and_ckpt",
    "run_training_loop",
    "select_diverse_ref_worlds",
    "setup_training_run",
    "should_step_gradients",
    "side_path_65",
    "theory_step_want_stats",
    "validate_trainer_slot_cap_against_registry",
    "warm_start_multichan_network",
]
