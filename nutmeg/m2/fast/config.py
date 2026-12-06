"""Configuration and tier presets for M2 training speed optimizations."""
from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[3] / "configs" / "m2_train_fast_defaults.json"


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    return int(raw)


@dataclass
class M2FastConfig:
    """Toggleable optimization configuration for default M2 (m2_nsm / m2_nsmP) training.

    Tiers:
      - ``off``: stock unmodified M2 training path.
      - ``exact`` (Tier 1): FP32+TF32 exact/lossless optimizations only (tight per-row NLL
        and gradient parity with stock FP32+TF32 training).
      - ``bf16`` (Tier 2): Tier 1 + selective BF16 autocast on Tensor-Core neural blocks
        (CausalTrunk90, TopoModel76 transformer, K encoder/chooser/head MLPs) while keeping
        geometry, charts, c2f91/tmol91/vm91, s_logpdf, sterm, losses, reductions, weights,
        and Adam states in FP32/FP64.
    """

    tier: str = "exact"

    # Tier 1: C model exact optimizations
    c_fast_support: bool = True
    c_batched_sterm: bool = True
    c_compile: bool = True
    c_compile_nll: bool = True
    c_nosync_checks: bool = True

    # Tier 1: K model exact optimizations
    k_fast_trunk: bool = True
    k_compile_trunk: bool = True
    k_clean_graphs: bool = True
    k_c2f52: bool = True
    k_fast_terms61: bool = True
    k_cache_chooser_live65: bool = True
    k_compile_chooser: bool = True

    # Tier 1: Builder & pipeline exact optimizations
    single_canon_build: bool = True
    builder_workers: int = 2
    builder_lowprio: bool = True

    # Tier 1: MDS, FlatGrad, DDP overlap, and trainer overhead
    mds_fast_choose: bool = True
    mds_nograd_k: bool = True
    mds_reuse_c_cache: bool = True
    skip_unused_enc_payload: bool = True
    throttle_struct_sig: bool = True
    flatgrad_fast_norm: bool = True
    ddp_overlap_k_sync: bool = True
    inductor_fx_cache: bool = True

    # Tier 2: Selective BF16 (off in 'exact', on in 'bf16')
    bf16_k_trunk: bool = False
    bf16_c_transformer: bool = False
    bf16_k_encoder: bool = False
    bf16_k_heads: bool = False

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def for_tier(cls, tier: str) -> "M2FastConfig":
        t = (tier or "exact").strip().lower()
        if t == "off":
            return cls(
                tier="off",
                c_fast_support=False,
                c_batched_sterm=False,
                c_compile=False,
                c_compile_nll=False,
                c_nosync_checks=False,
                k_fast_trunk=False,
                k_compile_trunk=False,
                k_clean_graphs=False,
                k_c2f52=False,
                k_fast_terms61=False,
                k_cache_chooser_live65=False,
                k_compile_chooser=False,
                single_canon_build=False,
                builder_workers=1,
                builder_lowprio=False,
                mds_fast_choose=False,
                mds_nograd_k=False,
                mds_reuse_c_cache=False,
                skip_unused_enc_payload=False,
                throttle_struct_sig=False,
                flatgrad_fast_norm=False,
                ddp_overlap_k_sync=False,
                inductor_fx_cache=False,
                bf16_k_trunk=False,
                bf16_c_transformer=False,
                bf16_k_encoder=False,
                bf16_k_heads=False,
            )
        if t == "exact":
            return cls(tier="exact")
        if t == "bf16":
            # Empirically tuned on A100 under MPS: CausalTrunk90 BF16 FlashAttention-2
            # wins cleanly (-4.3..-6.4 ms/step, -1.5 GiB VRAM, 0 extra graphs), whereas
            # d=256 TopoModel76.tr, BRCEncoder, and the 14 tiny K head MLPs are launch/cast-bound
            # in BF16 (all remain individually opt-in via M2_FAST_BF16_* for larger d/batch).
            return cls(
                tier="bf16",
                bf16_k_trunk=True,
                bf16_c_transformer=False,
                bf16_k_encoder=False,
                bf16_k_heads=False,
            )
        raise ValueError(f"Unknown M2_FAST_TIER={tier!r} (expected 'off', 'exact', or 'bf16')")

    @classmethod
    def from_env(cls, default_tier: str = "exact") -> "M2FastConfig":
        tier = os.environ.get("M2_FAST_TIER", default_tier).strip().lower()
        cfg = cls.for_tier(tier)
        if tier == "off":
            # Explicit off disables everything unless an individual override is explicitly set.
            pass
        cfg.c_fast_support = _env_bool("M2_FAST_C_SUPPORT", cfg.c_fast_support)
        cfg.c_batched_sterm = _env_bool("M2_FAST_C_STERM", cfg.c_batched_sterm)
        cfg.c_compile = _env_bool("M2_FAST_C_COMPILE", cfg.c_compile)
        cfg.c_compile_nll = _env_bool("M2_FAST_C_COMPILE_NLL", cfg.c_compile_nll)
        cfg.c_nosync_checks = _env_bool("M2_FAST_C_NOSYNC", cfg.c_nosync_checks)
        cfg.k_fast_trunk = _env_bool("M2_FAST_K_TRUNK", cfg.k_fast_trunk)
        cfg.k_compile_trunk = _env_bool("M2_FAST_K_COMPILE_TRUNK", cfg.k_compile_trunk)
        cfg.k_clean_graphs = _env_bool("M2_FAST_K_GRAPH", cfg.k_clean_graphs)
        cfg.k_c2f52 = _env_bool("M2_FAST_C2F52", cfg.k_c2f52)
        cfg.k_fast_terms61 = _env_bool("M2_FAST_K_TERMS61", cfg.k_fast_terms61)
        cfg.k_cache_chooser_live65 = _env_bool("M2_FAST_LIVE65_CHOOSER_CACHE", cfg.k_cache_chooser_live65)
        cfg.k_compile_chooser = _env_bool("M2_FAST_K_COMPILE_CHOOSER", cfg.k_compile_chooser)
        cfg.single_canon_build = _env_bool("M2_FAST_SINGLE_CANON", cfg.single_canon_build)
        cfg.builder_workers = _env_int("M2_FAST_BUILDER_WORKERS", cfg.builder_workers)
        cfg.builder_lowprio = _env_bool("M2_FAST_BUILDER_LOWPRIO", cfg.builder_lowprio)
        cfg.mds_fast_choose = _env_bool("M2_FAST_MDS_CHOOSE", cfg.mds_fast_choose)
        cfg.mds_nograd_k = _env_bool("M2_FAST_MDS_NOGRAD_K", cfg.mds_nograd_k)
        cfg.mds_reuse_c_cache = _env_bool("M2_FAST_MDS_REUSE_C", cfg.mds_reuse_c_cache)
        cfg.skip_unused_enc_payload = _env_bool("M2_FAST_SKIP_UNUSED_ENC", cfg.skip_unused_enc_payload)
        cfg.throttle_struct_sig = _env_bool("M2_FAST_THROTTLE_SIG", cfg.throttle_struct_sig)
        cfg.flatgrad_fast_norm = _env_bool("M2_FAST_FLATGRAD_NORM", cfg.flatgrad_fast_norm)
        cfg.ddp_overlap_k_sync = _env_bool("M2_FAST_DDP_OVERLAP", cfg.ddp_overlap_k_sync)
        cfg.inductor_fx_cache = _env_bool("M2_FAST_INDUCTOR_CACHE", cfg.inductor_fx_cache)
        cfg.bf16_k_trunk = _env_bool("M2_FAST_BF16_TRUNK", cfg.bf16_k_trunk)
        cfg.bf16_c_transformer = _env_bool("M2_FAST_BF16_C", cfg.bf16_c_transformer)
        cfg.bf16_k_encoder = _env_bool("M2_FAST_BF16_K_ENC", cfg.bf16_k_encoder)
        cfg.bf16_k_heads = _env_bool("M2_FAST_BF16_K_HEADS", cfg.bf16_k_heads)
        return cfg


def load_defaults_json(path: Path | str = DEFAULT_CONFIG_PATH) -> dict:
    p = Path(path)
    if not p.exists():
        return {}
    return json.loads(p.read_text())
