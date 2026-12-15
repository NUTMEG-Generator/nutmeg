"""Deterministic shard schedule, DDP env resolution, ZMap factory, and rate/theory cadence helpers."""
from __future__ import annotations

import os
import shutil
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..models.zmap import ZMap
from ..slot_cap import DEFAULT_SLOT_CAP, resolve_slot_cap, validate_slot_cap
from .checkpointing import extract_zmap_vocab_from_registry


def link_or_copy_checkpoint(src: Path, dst: Path) -> None:
    """Create a hardlink at ``dst`` pointing to ``src``, falling back to ``shutil.copy2`` on cross-FS/EOS/AFS."""
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def resolve_max_resident(
    spec: str | int,
    *,
    slot_cap: int = DEFAULT_SLOT_CAP,
    mem_gib: int | None = None,
) -> int:
    """Resolve ``--max-resident`` (positive int or ``"auto"``) scaled safely for ``slot_cap`` and node RAM.

    Under ``"auto"``:
      - ``slot_cap <= 64``: ``96`` on ``>= 400 GiB`` (``gpu&hbm80g``) nodes, ``48`` on ``< 400 GiB`` (``251 GiB`` fallback).
      - ``slot_cap == 120``: ``72`` on ``>= 400 GiB`` nodes, ``36`` on ``< 400 GiB`` fallback nodes (reserving extra
        RAM headroom under ``Swap: 0B`` for two-word 128-bit ``c_mask``/``c_mask_hi`` sidecars and 120-slot gather buffers).
    """
    cap = validate_slot_cap(slot_cap)
    if isinstance(spec, str) and spec.strip().lower() == "auto":
        if mem_gib is None:
            mem_gib = 0
            try:
                with open("/proc/meminfo", encoding="utf-8") as fh:
                    for line in fh:
                        if line.startswith("MemTotal:"):
                            kb = int("".join(ch for ch in line if ch.isdigit()) or "0")
                            mem_gib = kb // 1048576
                            break
            except OSError:
                mem_gib = 0
        if cap >= 120:
            return 72 if int(mem_gib) >= 400 else 36
        return 96 if int(mem_gib) >= 400 else 48
    val = int(spec)
    if val < 1:
        raise ValueError(f"--max-resident must be >= 1 or 'auto', got {spec!r}")
    return val


def validate_trainer_slot_cap_against_registry(slot_cap: int, registry: Mapping[str, Any]) -> int:
    """Fail closed if trainer ``--slot-cap`` is smaller than dataset ``worlds.json`` ``slot_cap``.

    Allows ``slot_cap >= reg_cap`` so elevated-capacity runs (e.g. ``--slot-cap 64`` or ``120``) can
    still train directly on legacy ``slot_cap=33`` datasets via automatic slot padding.
    """
    cap = validate_slot_cap(slot_cap)
    reg_cap = resolve_slot_cap(registry)
    if cap < reg_cap:
        raise ValueError(
            f"Trainer --slot-cap {cap} is smaller than dataset worlds.json slot_cap={reg_cap}; "
            f"pass --slot-cap {reg_cap} (or higher)."
        )
    return reg_cap


def _atomic_save(path: Path, payload: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".pending")
    torch.save(payload, tmp)
    tmp.replace(path)


def build_zmap_from_registry(registry: dict, seed: int, device: torch.device):
    """Instantiate native ZMap deterministically from multi-channel worlds.json."""
    worlds = registry["worlds"]
    vocab = extract_zmap_vocab_from_registry(registry)
    names, releases, tunes = vocab["name"], vocab["release"], vocab["tune"]
    parts = [
        [names.index(str(w["name"])), releases.index(str(w["release"])), tunes.index(str(w["tune"]))]
        for w in worlds
    ]
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(70000 + int(seed))
        zmap = ZMap(names, releases, tunes, parts, ndial=int(registry["ndial"]), zdim=int(registry["zdim"]))
    return zmap.to(device)


def rate_step_schedule(
    step: int,
    rate_every: int,
    *,
    rate_loss_weight: float,
    is_log_step: bool,
) -> tuple[bool, float, bool]:
    """Return ``(run_rate, ht_scale, want_stats)`` for exact Horvitz-Thompson ``--rate-every`` scheduling.

    When ``rate_loss_weight > 0`` and ``rate_every = R``:
      - Runs ``ChannelRateManager.loss_and_stats`` ONLY when ``step % R == 0`` with exact unbiased
        Horvitz-Thompson multiplier ``ht_scale = float(R)``, completely skipping its host sync and
        prefix forward/backward on the other ``R - 1`` steps.
      - Sets ``want_stats = True`` on active rate steps when ``R > 1`` (or on ``is_log_step`` when
        ``R == 1``) so windowed ``train/C_rate`` logging stays populated even if ``log_every % R != 0``.
    """
    r_ev = max(1, int(rate_every))
    if float(rate_loss_weight) > 0.0:
        do_rate = (int(step) % r_ev) == 0
        ht_scale = float(r_ev) if do_rate else 0.0
        want_stats = do_rate and (bool(is_log_step) or r_ev > 1)
        return do_rate, ht_scale, want_stats
    return bool(is_log_step), 0.0, bool(is_log_step)


def theory_step_want_stats(
    step: int,
    *,
    t1_every: int,
    log_every: int,
    goal_step: int,
    is_log_step: bool,
    has_t1: bool = True,
    is_periodic: bool = False,
) -> bool:
    """Return True iff theory regularizer should extract scalar telemetry on ``step``.

    Ensures at least one T1 stats capture per ``log_every`` logging window (even when
    ``t1_every > 1`` does not divide ``log_every``) and captures periodic ``grad_ratio_*``
    audits on active theory steps, while eliminating GPU-CPU syncs on all other steps.
    """
    st = int(step)
    t1_ev = max(1, int(t1_every))
    log_ev = max(1, int(log_every))
    is_t1 = bool(has_t1) and (st % t1_ev == 0)
    if not (is_t1 or bool(is_periodic)):
        return False
    if is_t1:
        if bool(is_log_step):
            return True
        if t1_ev > 1:
            next_log = min((((st - 1) // log_ev) + 1) * log_ev, int(goal_step))
            if (st + t1_ev) > next_log:
                return True
    if st in (1, 10, 50) or (st % 100 == 0):
        return True
    if is_t1 and t1_ev > 1 and (st == t1_ev or (st % 100) < t1_ev):
        return True
    return False


def select_diverse_ref_worlds(
    registry: dict[str, Any],
    active_channels: list[str],
    *,
    max_refs: int = 3,
) -> dict[str, list[int]]:
    """Select up to ``max_refs`` deduplicated inclusive reference worlds per channel, prioritizing family diversity."""
    out: dict[str, list[int]] = {}
    worlds = registry.get("worlds", [])
    cap = max(1, int(max_refs))
    for ch in active_channels:
        cands: list[tuple[int, str, tuple[str, str, str]]] = []
        seen_labels: set[tuple[str, str, str]] = set()
        for wi, w in enumerate(worlds):
            if (
                w.get("channel") == ch
                and not w.get("held_out")
                and w.get("selection", "incl") == "incl"
                and not w.get("dial_world")
            ):
                lab = (str(w["name"]), str(w["release"]), str(w["tune"]))
                if lab not in seen_labels:
                    seen_labels.add(lab)
                    cands.append((int(wi), str(w["name"]), lab))
        # Pass 1: 1 representative per unique generator family (e.g. GENIE, NEUT, NuWro)
        refs: list[int] = []
        used_idx: set[int] = set()
        seen_fams: set[str] = set()
        for wi, fam, _ in cands:
            if len(refs) >= cap:
                break
            if fam not in seen_fams:
                seen_fams.add(fam)
                refs.append(wi)
                used_idx.add(wi)
        # Pass 2: fill remaining slots with additional distinct tunes if fewer than cap families exist
        for wi, _, _ in cands:
            if len(refs) >= cap:
                break
            if wi not in used_idx:
                refs.append(wi)
                used_idx.add(wi)
        out[ch] = refs
    return out


def _resolve_ddp_env() -> tuple[bool, int, int, int]:
    """Resolve multi-node/single-node DDP topology from torchrun or Slurm srun env vars.

    Returns ``(ddp, rank, world_size, local_rank)`` and populates ``RANK``/``WORLD_SIZE``/``LOCAL_RANK``
    when launched directly via Slurm ``srun --ntasks=...`` without ``torchrun``.
    """
    if "RANK" in os.environ and int(os.environ.get("WORLD_SIZE", "1")) > 1:
        return True, int(os.environ["RANK"]), int(os.environ["WORLD_SIZE"]), int(os.environ.get("LOCAL_RANK", "0"))
    if "SLURM_PROCID" in os.environ and int(os.environ.get("SLURM_NTASKS", "1")) > 1:
        rank = int(os.environ["SLURM_PROCID"])
        world_size = int(os.environ["SLURM_NTASKS"])
        local_rank = int(os.environ.get("SLURM_LOCALID", str(rank % max(torch.cuda.device_count(), 1))))
        os.environ["RANK"] = str(rank)
        os.environ["WORLD_SIZE"] = str(world_size)
        os.environ["LOCAL_RANK"] = str(local_rank)
        return True, rank, world_size, local_rank
    return False, 0, 1, 0


class DeterministicSchedule:
    """Resumable weighted schedule assigning (step, rank, microbatch) -> (channel, shard_path, row_offset)."""

    def __init__(self, data_dir: Path, registry: dict, seed: int):
        self.data_dir = data_dir
        self.channels = sorted(registry["channels"].keys())
        self.weights = np.array([float(registry["channels"][ch]["channel_weight"]) for ch in self.channels], dtype=np.float64)
        self.weights /= self.weights.sum()
        self.cdf = np.cumsum(self.weights)
        self.cdf[-1] = 1.0
        self.shards: dict[str, list[str]] = {}
        for ch in self.channels:
            pts = sorted(str(p) for p in (data_dir / "shards").glob(f"ar_mix_{ch}_train_*.pt"))
            if not pts:
                raise FileNotFoundError(f"No train shards found for channel {ch} in {data_dir / 'shards'}")
            self.shards[ch] = pts
        self.seed = int(seed)

    def slot(self, step: int, rank: int, micro_idx: int, world_size: int, n_micro: int, micro_rows: int) -> tuple[str, str, int]:
        """Deterministic assignment: identical channel across all ranks per (step, micro_idx) for zero
        straggler sync wait, with a shared per-slot shard permutation guaranteeing:
          - Strictly distinct shards across all ranks whenever ``len(shards[ch]) >= world_size``.
          - Contiguous strictly disjoint row windows whenever ``len(shards[ch]) < world_size``.
        """
        ch_slot = int(step) * int(n_micro) + int(micro_idx)
        rng_ch = np.random.default_rng(self.seed * 65537 + ch_slot)
        u = float(rng_ch.random())
        ch_idx = int(np.searchsorted(self.cdf, u, side="right"))
        ch = self.channels[min(ch_idx, len(self.channels) - 1)]

        sh_list = self.shards[ch]
        n_sh = len(sh_list)
        rng_sh = np.random.default_rng(self.seed * 131071 + ch_slot)
        perm = rng_sh.permutation(n_sh)
        sh_idx = int(perm[int(rank) % n_sh])
        replica_idx = int(rank) // n_sh
        n_replicas = (int(world_size) + n_sh - 1) // n_sh
        base_blocks = ch_slot * 7919 + sh_idx * 104729
        row_offset = int((base_blocks * n_replicas + replica_idx) * int(micro_rows))
        return ch, sh_list[sh_idx], row_offset


# --------------------------------------------------------------------------- Validation
