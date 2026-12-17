"""High-level typed Python API for NUTMEG v0.1 (`nutmeg.load`, `sample`, `log_prob`, `cross_section`, `adapt`)."""
from __future__ import annotations

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import numpy as np
    import torch

    from nutmeg.adapt import AdaptationConfig, AdaptationResult, CustomExperimentalRelease

BatchSizeSpec = int | Literal["auto"]

CUDA_VRAM_32K_THRESHOLD_GIB: float = 38.0
CUDA_LARGE_BATCH_SIZE: int = 32768
CUDA_DEFAULT_BATCH_SIZE: int = 16384
CPU_DEFAULT_BATCH_SIZE: int = 1024


def resolve_auto_batch_size(
    batch_size: BatchSizeSpec | None = "auto",
    *,
    device: str | torch.device = "cpu",
) -> int:
    """Resolve ``batch_size='auto'`` to ``32768`` (>=38 GiB CUDA), ``16384`` (CUDA), or ``1024`` (CPU/MPS)."""
    if batch_size is not None and batch_size != "auto":
        bsz = int(batch_size)
        if bsz <= 0:
            raise ValueError(f"batch_size must be a positive integer or 'auto', got {batch_size!r}")
        return bsz

    import torch

    dev = torch.device(device) if not isinstance(device, torch.device) else device
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = 0 if dev.index is None else int(dev.index)
        try:
            props = torch.cuda.get_device_properties(idx)
            total_gib = float(props.total_memory) / float(1024**3)
            if total_gib >= CUDA_VRAM_32K_THRESHOLD_GIB:
                return CUDA_LARGE_BATCH_SIZE
        except Exception:
            pass
        return CUDA_DEFAULT_BATCH_SIZE
    return CPU_DEFAULT_BATCH_SIZE


@dataclass(init=False)
class EventBatch:
    """Typed batch of exclusive neutrino-nucleus events with exact 4-momentum conservation."""

    channel: str
    initial_pdg: np.ndarray
    initial_p4: np.ndarray
    final_pdg: np.ndarray
    final_p4: np.ndarray
    final_mask: np.ndarray
    final_variable: np.ndarray
    p4_residual: np.ndarray
    n_events: int
    n_valid: int
    valid_frac: float
    max_dp_lab_gev: float
    world_index: int
    world: dict[str, Any]
    world_is_default: bool
    zprime: np.ndarray | None
    zprime_norm: float

    def __init__(
        self,
        *,
        channel: str,
        initial_pdg: np.ndarray,
        initial_p4: np.ndarray,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        final_mask: np.ndarray,
        final_variable: np.ndarray | None = None,
        p4_residual: np.ndarray | None = None,
        n_events: int | None = None,
        n_valid: int | None = None,
        valid_frac: float | None = None,
        max_dp_lab_gev: float | None = None,
        world_index: int = 0,
        world: Mapping[str, Any] | None = None,
        world_is_default: bool = True,
        zprime: np.ndarray | None = None,
        zprime_norm: float = 0.0,
    ) -> None:
        import numpy as np

        self.channel = str(channel)
        self.initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
        self.initial_p4 = np.asarray(initial_p4, dtype=np.float64)
        self.final_pdg = np.asarray(final_pdg, dtype=np.int64)
        self.final_p4 = np.asarray(final_p4, dtype=np.float64)
        self.final_mask = np.asarray(final_mask, dtype=bool)
        if final_variable is None:
            self.final_variable = np.zeros_like(self.final_mask, dtype=bool)
        else:
            self.final_variable = np.asarray(final_variable, dtype=bool)
        if p4_residual is None:
            if len(self.initial_p4) > 0:
                self.p4_residual = (self.final_p4 * self.final_mask[..., None]).sum(axis=1) - self.initial_p4.sum(axis=1)
            else:
                self.p4_residual = np.empty((0, 4), dtype=np.float64)
        else:
            self.p4_residual = np.asarray(p4_residual, dtype=np.float64)
        self.n_valid = int(len(self.initial_p4)) if n_valid is None else int(n_valid)
        self.n_events = int(self.n_valid) if n_events is None else int(n_events)
        self.valid_frac = (
            float(self.n_valid) / max(self.n_events, 1) if valid_frac is None else float(valid_frac)
        )
        if max_dp_lab_gev is None:
            self.max_dp_lab_gev = float(np.abs(self.p4_residual).max()) if len(self.p4_residual) > 0 else 0.0
        else:
            self.max_dp_lab_gev = float(max_dp_lab_gev)
        self.world_index = int(world_index)
        self.world = dict(world or {})
        self.world_is_default = bool(world_is_default)
        self.zprime = np.asarray(zprime, dtype=np.float32) if zprime is not None else None
        self.zprime_norm = float(zprime_norm)

    def __len__(self) -> int:
        return int(self.initial_p4.shape[0])

    def __getitem__(self, key: str) -> Any:
        """Backward-compatible mapping lookup matching legacy ``sample_events()`` dict keys."""
        d = self.to_dict()
        if key in d:
            return d[key]
        raise KeyError(key)

    def keys(self) -> tuple[str, ...]:
        return tuple(self.to_dict().keys())

    def to_dict(self) -> dict[str, Any]:
        """Convert to the standard dictionary layout accepted by ``sampled_events_to_h5_arrays``."""
        return {
            "channel": self.channel,
            "world_index": self.world_index,
            "world": self.world,
            "world_is_default": self.world_is_default,
            "zprime": self.zprime,
            "zprime_norm": self.zprime_norm,
            "n_events": int(self.n_events or 0),
            "n_valid": int(self.n_valid or 0),
            "valid_frac": float(self.valid_frac or 0.0),
            "max_dp_lab_gev": float(self.max_dp_lab_gev or 0.0),
            "initial_pdg": self.initial_pdg,
            "initial_p4": self.initial_p4,
            "final_pdg": self.final_pdg,
            "final_p4": self.final_p4,
            "final_mask": self.final_mask,
            "final_variable": self.final_variable,
            "p4_residual": self.p4_residual,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any], *, channel: str | None = None) -> EventBatch:
        """Construct an ``EventBatch`` from a ``sample_events()`` dictionary or raw NumPy event arrays."""
        import numpy as np

        init_pdg = np.asarray(data["initial_pdg"], dtype=np.int64)
        init_p4 = np.asarray(data["initial_p4"], dtype=np.float64)
        fin_pdg = np.asarray(data["final_pdg"], dtype=np.int64)
        fin_p4 = np.asarray(data["final_p4"], dtype=np.float64)
        fin_mask = np.asarray(data["final_mask"], dtype=bool)
        fin_var = (
            np.asarray(data["final_variable"], dtype=bool)
            if "final_variable" in data and data["final_variable"] is not None
            else None
        )
        p4_res = (
            np.asarray(data["p4_residual"], dtype=np.float64)
            if "p4_residual" in data and data["p4_residual"] is not None
            else None
        )

        n_valid = int(data.get("n_valid", len(init_p4)))
        n_events = int(data.get("n_events", n_valid))
        valid_frac = float(data.get("valid_frac", float(n_valid) / max(n_events, 1)))
        max_dp = float(data["max_dp_lab_gev"]) if data.get("max_dp_lab_gev") is not None else None

        resolved_ch = str(channel or data.get("channel") or "")
        if not resolved_ch and len(init_pdg) > 0:
            from nutmeg.m2.channels import CHANNELS

            pair = (int(init_pdg[0, 0]), int(init_pdg[0, 1]))
            for ch_name, ch_pair in CHANNELS.items():
                if ch_pair == pair:
                    resolved_ch = ch_name
                    break

        z_arr = np.asarray(data["zprime"], dtype=np.float32) if data.get("zprime") is not None else None
        z_norm = float(data.get("zprime_norm", float(np.linalg.norm(z_arr)) if z_arr is not None else 0.0))
        return cls(
            channel=resolved_ch,
            initial_pdg=init_pdg,
            initial_p4=init_p4,
            final_pdg=fin_pdg,
            final_p4=fin_p4,
            final_mask=fin_mask,
            final_variable=fin_var,
            p4_residual=p4_res,
            n_events=n_events,
            n_valid=n_valid,
            valid_frac=valid_frac,
            max_dp_lab_gev=max_dp,
            world_index=int(data.get("world_index", 0)),
            world=dict(data.get("world") or {}),
            world_is_default=bool(data.get("world_is_default", True)),
            zprime=z_arr,
            zprime_norm=z_norm,
        )

    def to_npz(self, path: str | Path) -> Path:
        """Write events to a compressed ``.npz`` archive and return the output path."""
        import numpy as np

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out_p,
            initial_pdg=self.initial_pdg,
            initial_p4=self.initial_p4,
            final_pdg=self.final_pdg,
            final_p4=self.final_p4,
            final_mask=self.final_mask,
            final_variable=self.final_variable,
            p4_residual=self.p4_residual,
        )
        return out_p

    def to_h5(
        self,
        path: str | Path,
        *,
        split: str = "train",
        overwrite: bool = True,
    ) -> Path:
        """Write events to a stamped NUTMEG v2 HDF5 shard (`gst_event_shard` v2.0.0)."""
        from nutmeg.cli.sample import sampled_events_to_h5_arrays
        from nutmeg.data.h5_writer import write_generated_h5_shard

        out_p = Path(path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        h5_arr = sampled_events_to_h5_arrays(self.to_dict())
        write_generated_h5_shard(out_p, h5_arr, split=split, overwrite=overwrite)
        return out_p

    def observables(self) -> dict[str, np.ndarray]:
        """Compute standard lepton, hadronic, remnant, and TKI/STV observables for all events."""
        import importlib

        from nutmeg.cli.sample import sampled_events_to_h5_arrays

        try:
            obs_mod = importlib.import_module("nutmeg.observables")
        except ModuleNotFoundError:
            obs_mod = importlib.import_module("nutmeg.evaluation.observables")

        h5_arr = sampled_events_to_h5_arrays(self.to_dict())
        return obs_mod.observables_from_arrays(
            initial_pdg=h5_arr["initial_pdg"],
            initial_p4=h5_arr["initial_p4"],
            final_pdg=h5_arr["final_pdg"],
            final_p4=h5_arr["final_p4"],
            final_mask=h5_arr["final_mask"],
            initial_mask=h5_arr["initial_mask"],
            remnant_present=h5_arr["remnant_present"],
            remnant_A=h5_arr["remnant_A"],
            remnant_Z=h5_arr["remnant_Z"],
            remnant_N=h5_arr["remnant_N"],
            remnant_ground_mass=h5_arr["remnant_ground_mass"],
            remnant_p4=h5_arr["remnant_p4"],
            remnant_excitation=h5_arr["remnant_excitation"],
            p4_residual=h5_arr["p4_residual"],
        )


class Generator(Mapping[str, Any]):
    """Typed handle to a loaded multi-channel NUTMEG M2 event generator."""

    checkpoint: str
    step: int
    weight_tag: str
    device: torch.device
    channels: tuple[str, ...]
    e_lo: float
    e_hi: float
    contract: dict[str, Any]
    registry: dict[str, Any]
    adapted_meta: dict[str, Any] | None
    c: Any
    k: Any
    context: Any
    zmap: Any
    k_trainer: Any
    ucat: dict[str, Any]

    def __init__(
        self,
        bundle_or_checkpoint: Mapping[str, Any] | str = "",
        *,
        step: int = 0,
        weight_tag: str = "EMA",
        device: Any = None,
        channels: Sequence[str] = (),
        e_lo: float = 0.11,
        e_hi: float = 50.0,
        contract: Mapping[str, Any] | None = None,
        registry: Mapping[str, Any] | None = None,
        adapted_meta: Mapping[str, Any] | None = None,
        c: Any = None,
        k: Any = None,
        context: Any = None,
        zmap: Any = None,
        k_trainer: Any = None,
        ucat: Mapping[str, Any] | None = None,
    ) -> None:
        if isinstance(bundle_or_checkpoint, Mapping):
            b = bundle_or_checkpoint
            self.checkpoint = str(b.get("checkpoint", ""))
            self.step = int(b.get("step", 0))
            self.weight_tag = str(b.get("weight_tag", "EMA"))
            self.device = b["device"]
            self.channels = tuple(b["channels"])
            self.contract = dict(b.get("contract") or {})
            self.e_lo = float(b.get("e_lo", self.contract.get("e_lo", 0.11)))
            self.e_hi = float(b.get("e_hi", self.contract.get("e_hi", 50.0)))
            self.registry = dict(b["registry"])
            self.adapted_meta = dict(b["adapted_meta"]) if isinstance(b.get("adapted_meta"), Mapping) else None
            self.c = b["c"]
            self.k = b["k"]
            self.context = b["context"]
            self.zmap = b["zmap"]
            self.k_trainer = b["k_trainer"]
            self.ucat = dict(b["ucat"])
            self._rate_cache: dict[str, Any] = {}
        else:
            import torch

            self.checkpoint = str(bundle_or_checkpoint)
            self.step = int(step)
            self.weight_tag = str(weight_tag)
            self.device = torch.device("cpu") if device is None else (device if isinstance(device, torch.device) else torch.device(device))
            self.channels = tuple(channels)
            self.e_lo = float(e_lo)
            self.e_hi = float(e_hi)
            self.contract = dict(contract or {})
            self.registry = dict(registry or {})
            self.adapted_meta = dict(adapted_meta) if adapted_meta is not None else None
            self.c = c
            self.k = k
            self.context = context
            self.zmap = zmap
            self.k_trainer = k_trainer
            self.ucat = dict(ucat or {})
            self._rate_cache = {}

    @classmethod
    def from_bundle(cls, bundle: Mapping[str, Any]) -> Generator:
        if isinstance(bundle, cls):
            return bundle
        return cls(bundle)

    def to_bundle(self) -> dict[str, Any]:
        return {
            "checkpoint": self.checkpoint,
            "step": self.step,
            "weight_tag": self.weight_tag,
            "device": self.device,
            "registry": self.registry,
            "contract": self.contract,
            "e_lo": self.e_lo,
            "e_hi": self.e_hi,
            "ucat": self.ucat,
            "c": self.c,
            "k": self.k,
            "k_trainer": self.k_trainer,
            "context": self.context,
            "zmap": self.zmap,
            "channels": list(self.channels),
            "adapted_meta": self.adapted_meta,
        }

    def __getitem__(self, key: str) -> Any:
        b = self.to_bundle()
        if key in b:
            return b[key]
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self.to_bundle())

    def __len__(self) -> int:
        return len(self.to_bundle())

    @property
    def worlds(self) -> list[dict[str, Any]]:
        """Deduplicated generator worlds registered in ``worlds.json``."""
        from nutmeg.cli.sample import list_unique_worlds

        return list_unique_worlds(self.registry)

    def sample(
        self,
        *,
        channel: str = "nu14_Ar40",
        n_events: int = 1000,
        energy: float | tuple[float, float] | None = None,
        energy_gev: float | None = None,
        energy_min: float = 0.2,
        energy_max: float = 5.0,
        world: int | str | None = None,
        zprime: str | Path | Sequence[float] | np.ndarray | None = None,
        batch_size: BatchSizeSpec = "auto",
        seed: int = 42,
    ) -> EventBatch:
        return sample(
            self,
            channel=channel,
            n_events=n_events,
            energy=energy,
            energy_gev=energy_gev,
            energy_min=energy_min,
            energy_max=energy_max,
            world=world,
            zprime=zprime,
            batch_size=batch_size,
            seed=seed,
        )

    def log_prob(
        self,
        events: EventBatch | Mapping[str, Any],
        *,
        channel: str | None = None,
        world: int | str | None = None,
        zprime: str | Path | Sequence[float] | np.ndarray | torch.Tensor | None = None,
        include_energy_prior: bool = False,
        batch_size: int = 2048,
        as_tensor: bool = False,
    ) -> np.ndarray | torch.Tensor:
        return log_prob(
            self,
            events,
            channel=channel,
            world=world,
            zprime=zprime,
            include_energy_prior=include_energy_prior,
            batch_size=batch_size,
            as_tensor=as_tensor,
        )

    def cross_section(
        self,
        energy_gev: float | Sequence[float] | np.ndarray | torch.Tensor = 1.0,
        *,
        channel: str = "nu14_Ar40",
        world: int | str | None = None,
        zprime: str | Path | Sequence[float] | np.ndarray | torch.Tensor | None = None,
        rate_mode: Literal["auto", "adapted", "gp", "raw"] = "auto",
        as_tensor: bool = False,
    ) -> float | np.ndarray | torch.Tensor:
        return cross_section(
            self,
            energy_gev=energy_gev,
            channel=channel,
            world=world,
            zprime=zprime,
            rate_mode=rate_mode,
            as_tensor=as_tensor,
        )


def load(
    model_or_path: str | Path,
    *,
    worlds_path: str | Path | None = None,
    device: str = "auto",
    use_raw: bool = False,
    seed: int = 12345,
    revision: str | None = None,
    filename: str | None = None,
    lora_adapter: str | Path | None = None,
) -> Generator:
    """Load a NUTMEG M2 checkpoint or Hugging Face release (`NUTMEG-Generator/nutmeg-m2-50gev`)."""
    from nutmeg.cli.sample import load_m2_generator

    bundle = load_m2_generator(
        str(model_or_path),
        worlds_path=worlds_path,
        device=device,
        use_raw=use_raw,
        seed=seed,
        revision=revision,
        filename=filename,
        lora_adapter=lora_adapter,
    )
    return Generator.from_bundle(bundle)


def sample(
    generator: Generator | Mapping[str, Any],
    *,
    channel: str = "nu14_Ar40",
    n_events: int = 1000,
    energy: float | tuple[float, float] | None = None,
    energy_gev: float | None = None,
    energy_min: float = 0.2,
    energy_max: float = 5.0,
    world: int | str | None = None,
    zprime: str | Path | Sequence[float] | np.ndarray | None = None,
    batch_size: BatchSizeSpec = "auto",
    seed: int = 42,
) -> EventBatch:
    """Sample ``n_events`` exclusive neutrino-nucleus events with exact 4-momentum conservation."""
    from nutmeg.cli.sample import sample_events

    if energy is not None:
        if isinstance(energy, tuple):
            if len(energy) != 2:
                raise ValueError(f"energy tuple must be (energy_min, energy_max), got {energy!r}")
            energy_min, energy_max = float(energy[0]), float(energy[1])
        else:
            energy_gev = float(energy)

    gen = Generator.from_bundle(generator)
    resolved_bsz = resolve_auto_batch_size(batch_size, device=gen.device)
    world_str = str(world) if world is not None else None
    raw = sample_events(
        gen.to_bundle(),
        channel=channel,
        n_events=n_events,
        energy_gev=energy_gev,
        energy_min=energy_min,
        energy_max=energy_max,
        world=world_str,
        zprime=zprime,
        batch_size=resolved_bsz,
        seed=seed,
    )
    return EventBatch.from_dict(raw, channel=channel)


def _resolve_z_tensor(
    gen: Generator,
    *,
    world: int | str | None = None,
    zprime: str | Path | Sequence[float] | np.ndarray | torch.Tensor | None = None,
    default_zprime: np.ndarray | None = None,
) -> tuple[int, torch.Tensor | None, torch.Tensor]:
    """Resolve ``(world_index, z_free_or_none, z_vector_tensor)`` preserving autograd on tensor ``zprime``."""
    import numpy as np
    import torch

    from nutmeg.cli.sample import _compute_centroid_zprime, _parse_zprime_spec, _resolve_world_index

    if world is not None and zprime is not None:
        raise ValueError("Specify either world or zprime, not both.")

    zmap = gen.zmap
    z_dev = next(zmap.parameters()).device
    zdim = int(zmap.zdim)

    if zprime is not None:
        if torch.is_tensor(zprime):
            z_t = zprime.reshape(-1)
            if int(z_t.numel()) != zdim:
                raise ValueError(f"Expected z' tensor of length {zdim}, got {int(z_t.numel())}.")
            z_t = z_t.to(device=z_dev, dtype=torch.float32)
            return -1, z_t, z_t
        z_np = _parse_zprime_spec(zprime, zdim)
        z_t = torch.from_numpy(z_np).to(device=z_dev, dtype=torch.float32)
        return -1, z_t, z_t

    if world is None and default_zprime is not None:
        z_np = np.asarray(default_zprime, dtype=np.float32).reshape(-1)
        if z_np.size == zdim:
            z_t = torch.from_numpy(z_np).to(device=z_dev, dtype=torch.float32)
            return -1, z_t, z_t

    adapted_meta = gen.adapted_meta
    has_adapted_z = isinstance(adapted_meta, Mapping) and adapted_meta.get("z_cent") is not None
    eff_world = str(world) if world is not None else ("adapted" if has_adapted_z else "0")
    w_key = eff_world.strip().lower()

    if w_key == "adapted":
        if not has_adapted_z or adapted_meta is None:
            raise ValueError("world='adapted' requested, but generator has no adapted_meta['z_cent'].")
        z_np = np.asarray(adapted_meta["z_cent"], dtype=np.float32).reshape(-1)
        if z_np.size != zdim:
            raise ValueError(f"adapted_meta['z_cent'] has dim {z_np.size}, expected {zdim}")
        z_t = torch.from_numpy(z_np).to(device=z_dev, dtype=torch.float32)
        return -1, z_t, z_t
    if w_key in {"centroid", "centroid-balanced", "centroid_balanced"}:
        z_np, _ = _compute_centroid_zprime(gen.registry, zmap, family_balanced=True)
        z_t = torch.from_numpy(z_np).to(device=z_dev, dtype=torch.float32)
        return -1, z_t, z_t
    if w_key in {"centroid-uniform", "centroid_uniform"}:
        z_np, _ = _compute_centroid_zprime(gen.registry, zmap, family_balanced=False)
        z_t = torch.from_numpy(z_np).to(device=z_dev, dtype=torch.float32)
        return -1, z_t, z_t

    world_idx, _ = _resolve_world_index(gen.registry, eff_world)
    w_idx_t = torch.tensor([int(world_idx)], dtype=torch.long, device=z_dev)
    z_vec = zmap.label_z(w_idx_t)[0].to(dtype=torch.float32)
    return int(world_idx), None, z_vec


def cross_section(
    generator: Generator | Mapping[str, Any],
    energy_gev: float | Sequence[float] | np.ndarray | torch.Tensor = 1.0,
    *,
    channel: str = "nu14_Ar40",
    world: int | str | None = None,
    zprime: str | Path | Sequence[float] | np.ndarray | torch.Tensor | None = None,
    rate_mode: Literal["auto", "adapted", "gp", "raw"] = "auto",
    as_tensor: bool = False,
) -> float | np.ndarray | torch.Tensor:
    """Evaluate total cross section ``sigma_tot(E_nu | channel, z')`` in ``10^-38 cm^2 / target``.

    Args:
        rate_mode: ``"auto"`` (default) evaluates exact ``RateHeadM2`` at registered base worlds,
            honors ``adapted_meta["theta_rate"]`` (and ``BLogSplineRateModel`` when applicable) on
            adapted checkpoints, and uses hull-stabilized Matérn-3/2 GP interpolation over base
            worlds for off-hull ``zprime``/centroid queries. Use ``"raw"`` for direct uncalibrated
            ``RateHeadM2`` output, ``"gp"`` for GP interpolation without ``theta_rate``, or
            ``"adapted"`` to require ``adapted_meta["theta_rate"]``.
    """
    import torch

    if rate_mode not in {"auto", "adapted", "gp", "raw"}:
        raise ValueError(f"Unsupported rate_mode={rate_mode!r}; expected 'auto', 'adapted', 'gp', or 'raw'.")

    gen = Generator.from_bundle(generator)
    if channel not in gen.channels:
        raise ValueError(f"Channel {channel!r} not in model channels: {list(gen.channels)}")
    if getattr(gen.c, "rate_head", None) is None or not hasattr(gen.c, "predict_log_sigma_tot"):
        raise RuntimeError(
            "Loaded generator has no native RateHeadM2 (`predict_log_sigma_tot` unavailable)."
        )

    want_tensor = bool(as_tensor or torch.is_tensor(energy_gev) or torch.is_tensor(zprime))
    world_idx, _, z_vec = _resolve_z_tensor(gen, world=world, zprime=zprime)
    c_dev = next(gen.c.parameters()).device
    if torch.is_tensor(energy_gev):
        e_in: Any = energy_gev.to(device=c_dev, dtype=torch.float64)
    else:
        e_in = torch.as_tensor(energy_gev, dtype=torch.float64, device=c_dev)

    z_c = z_vec.to(c_dev)
    has_adapted_rate = isinstance(gen.adapted_meta, Mapping) and gen.adapted_meta.get("theta_rate") is not None
    is_adapted_query = (
        zprime is None
        and (world is None or str(world).strip().lower() == "adapted")
        and has_adapted_rate
    )

    def _eval_sig() -> torch.Tensor:
        if rate_mode == "raw" or (rate_mode == "auto" and world_idx >= 0):
            _, sig_raw = gen.c.predict_log_sigma_tot(channel, e_in, z_c)
            return sig_raw
        from nutmeg.m2.adapted_rate import eval_adapted_log_sigma, eval_gp_rate_head_log_sigma

        orig_shape = e_in.shape
        e_flat = e_in.reshape(-1)
        if rate_mode == "adapted" or (rate_mode == "auto" and is_adapted_query):
            log_sig = eval_adapted_log_sigma(gen, channel, e_flat, z_c)
        else:
            log_sig = eval_gp_rate_head_log_sigma(gen, channel, e_flat, z_c)
        return torch.exp(log_sig).reshape(orig_shape)

    if want_tensor:
        return _eval_sig()
    with torch.no_grad():
        sig = _eval_sig()
    if sig.ndim == 0:
        return float(sig.item())
    return sig.detach().cpu().numpy()


def _lab_to_cm(p_lab: torch.Tensor, p_tot: torch.Tensor, w_inv: torch.Tensor, basis: torch.Tensor) -> torch.Tensor:
    """Exact float64 inverse of ``to_lab(p_cm, P, basis)`` mapping lab 4-vectors into the CM frame."""
    import torch

    p64 = p_lab.double()
    pt64 = p_tot.double()
    w64 = w_inv.double().clamp_min(1e-12)
    gamma = pt64[:, 0] / w64  # [B]
    u = pt64[:, 1:4] / w64[:, None]  # [B, 3]

    e_lab = p64[..., 0]  # [B, M]
    p3_lab = p64[..., 1:4]  # [B, M, 3]
    u_dot_p = (p3_lab * u[:, None, :]).sum(dim=-1)  # [B, M]

    e_cm = gamma[:, None] * e_lab - u_dot_p
    scale = u_dot_p / (gamma[:, None] + 1.0) - e_lab  # [B, M]
    p3_boost = p3_lab + scale[..., None] * u[:, None, :]
    p3_cm = torch.einsum("bji,bmj->bmi", basis.double(), p3_boost)
    return torch.cat((e_cm.unsqueeze(-1), p3_cm), dim=-1)


def _events_to_scoring_rows_cpu(
    gen: Generator,
    batch: EventBatch,
    channel: str,
) -> dict[str, torch.Tensor]:
    """Convert an ``EventBatch`` into canonical CPU M2 scoring rows for ``C`` and ``K`` likelihoods."""
    import numpy as np
    import torch

    from nutmeg.m2.channels import CHANNELS, TARGET_INFO, lepton_family_codes
    from nutmeg.m2.kinematics import assert_canonical_closure_slot, canonicalize_closure_slot

    tbl = gen.c.reactions[channel]
    ucat = gen.ucat
    proj_pdg, tgt_pdg = CHANNELS[channel]
    m_tgt = float(TARGET_INFO[tgt_pdg].mass)

    init_p4_np = np.asarray(batch.initial_p4, dtype=np.float64)
    fin_pdg_np = np.asarray(batch.final_pdg, dtype=np.int64)
    fin_p4_np = np.asarray(batch.final_p4, dtype=np.float64)
    fin_mask_np = np.asarray(batch.final_mask, dtype=bool)
    fin_var_np = np.asarray(batch.final_variable, dtype=bool)
    has_explicit_var = bool(np.any(fin_var_np))

    bsz, m_in = fin_pdg_np.shape
    pf64 = torch.from_numpy(init_p4_np)
    beam64 = pf64[:, 0, :]
    p_tot64 = pf64.sum(dim=1)
    w64 = (p_tot64[:, 0].square() - p_tot64[:, 1:].square().sum(dim=-1)).clamp_min(1e-12).sqrt()
    basis64 = torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(bsz, 3, 3).contiguous()

    # Pure-PyTorch Lorentz-invariant |k_cm| = (k . P) / W and scalar_context = (log E_beam, log W)
    kp = beam64[:, 0] * p_tot64[:, 0] - (beam64[:, 1:] * p_tot64[:, 1:]).sum(dim=-1)
    kmag_t = (kp / w64).float()
    scal_t = torch.stack(
        (beam64[:, 0].clamp_min(1e-6).log(), w64.clamp_min(1e-6).log()),
        dim=-1,
    ).float()

    # Map signed PDGs to unified catalog class IDs (distinguishing ordinary vs nuclear-residual entries)
    pdg_tbl = ucat["pdg"].detach().cpu().numpy()
    nuc_tbl = ucat["nuc"].detach().cpu().numpy().astype(bool)
    ord_map: dict[int, int] = {}
    nuc_map: dict[int, int] = {}
    for cid in range(1, len(pdg_tbl)):
        code = int(pdg_tbl[cid])
        if nuc_tbl[cid]:
            nuc_map.setdefault(code, cid)
        else:
            ord_map.setdefault(code, cid)

    cls_np = np.zeros((bsz, m_in), dtype=np.int64)
    is_free = bool(getattr(tbl, "free", False))
    for i in range(bsz):
        active_js = np.flatnonzero(fin_mask_np[i])
        last_j = int(active_js[-1]) if active_js.size > 0 else -1
        for j in active_js.tolist():
            code = int(fin_pdg_np[i, j])
            is_rem_cand = (not is_free) and (
                abs(code) >= 1_000_000_000 or bool(fin_var_np[i, j]) or (j == last_j and code in nuc_map and abs(code) >= 2112)
            )
            if is_rem_cand and code in nuc_map:
                if abs(code) < 1_000_000_000 and not bool(fin_var_np[i, j]):
                    other_js = [jj for jj in active_js.tolist() if jj != j]
                    has_other_ion = any(abs(int(fin_pdg_np[i, jj])) >= 1_000_000_000 for jj in other_js)
                    if not has_other_ion:
                        q_tbl = ucat["q"].detach().cpu().numpy()
                        b_other = sum(
                            int(q_tbl[ord_map.get(int(fin_pdg_np[i, jj]), 0), 1])
                            for jj in other_js
                        )
                        tgt_a = int(TARGET_INFO[tgt_pdg].A)
                        if b_other == tgt_a - 1:
                            cls_np[i, j] = nuc_map[code]
                            continue
                    cls_np[i, j] = ord_map.get(code, nuc_map[code])
                else:
                    cls_np[i, j] = nuc_map[code]
            elif code in ord_map:
                cls_np[i, j] = ord_map[code]
            elif code in nuc_map:
                cls_np[i, j] = nuc_map[code]
            else:
                raise ValueError(f"Unrecognized final_pdg={code} at event {i}, slot {j} for channel {channel!r}")

    sm = torch.from_numpy(fin_mask_np)
    clc = torch.from_numpy(cls_np)
    p_lab_t = torch.from_numpy(fin_p4_np)
    p_cm64 = _lab_to_cm(p_lab_t, p_tot64, w64, basis64).masked_fill(~sm[..., None], 0.0)

    # Canonicalize closure slot n - 1 and permute p_cm & explicit variable flags identically
    clc, perm = canonicalize_closure_slot(clc, sm, ucat)
    assert_canonical_closure_slot(clc, sm, ucat, context=f"log_prob({channel})")
    p_cm64 = p_cm64.gather(1, perm.unsqueeze(-1).expand_as(p_cm64))
    var_in_t = torch.from_numpy(fin_var_np).gather(1, perm)

    n = sm.long().sum(dim=1)
    ar = torch.arange(m_in, dtype=torch.long)[None, :]
    remm = sm & (ar == (n - 1).clamp_min(0)[:, None])
    nuc_dev = ucat["nuc"].detach().cpu().bool()
    has_nuc_rem = (~torch.tensor(is_free)) & nuc_dev[clc]
    ref = ucat["ref"].detach().cpu().double()[clc]

    if has_explicit_var:
        var = remm & has_nuc_rem & var_in_t
    else:
        m2_slot = (p_cm64[..., 0].square() - p_cm64[..., 1:4].square().sum(dim=-1)).clamp_min(0.0)
        m_slot = m2_slot.sqrt()
        var = remm & has_nuc_rem & ((m_slot - ref).abs() > 1e-4)

    e_beam = tbl.energy(w64.to(tbl.dev)).detach().cpu()
    cont_fl = tbl.continuum_floor(clc.to(tbl.dev), e_beam[:, None].to(tbl.dev)).detach().cpu().double()
    lower = torch.where(var, cont_fl, ref)
    fixed64 = torch.where(sm, lower, torch.zeros_like(lower))

    pdg_canon = ucat["pdg"].detach().cpu()[clc]
    lep_codes = torch.tensor(lepton_family_codes(proj_pdg), dtype=pdg_canon.dtype)
    fam = torch.isin(pdg_canon.abs(), lep_codes) & sm & ~remm
    has_lep = fam.any(dim=1)
    first_lep = torch.where(fam, ar.expand(bsz, -1), torch.full_like(clc, m_in)).amin(dim=1)
    lep_slot = torch.where(has_lep, first_lep, torch.zeros_like(first_lep))

    init_pdg_t = torch.tensor([int(proj_pdg), int(tgt_pdg)], dtype=torch.long).unsqueeze(0).expand(bsz, 2).contiguous()
    init_cls_t = tbl.initial_classes.detach().cpu().long().unsqueeze(0).expand(bsz, 2).contiguous()
    init_m_t = torch.tensor([0.0, m_tgt], dtype=torch.float32).unsqueeze(0).expand(bsz, 2).contiguous()
    init_mask_t = torch.ones((bsz, 2), dtype=torch.bool)

    ndial = int(getattr(gen.zmap, "ndial", 0))
    zdim = int(gen.zmap.zdim)

    return {
        "initial_p4": pf64,
        "initial_pdg": init_pdg_t,
        "initial_species_id": init_cls_t,
        "initial_masses": init_m_t,
        "initial_mask": init_mask_t,
        "W": w64,
        "P": p_tot64,
        "basis": basis64,
        "beam": beam64.float(),
        "kmag": kmag_t,
        "projectile_index": torch.zeros(bsz, dtype=torch.long),
        "scalars": scal_t,
        "classes": clc,
        "modes": var.long(),
        "slot_mask": sm,
        "variable": var,
        "fixed_mass64": fixed64,
        "fixed_mass": fixed64.float(),
        "mass_lower": fixed64.clone(),
        "reference": torch.where(sm, ref, torch.zeros_like(ref)),
        "lep_slot": lep_slot,
        "lep_ok": has_lep,
        "p": p_cm64,
        "p_true": p_cm64,
        "zp_world": torch.full((bsz,), 0, dtype=torch.long),
        "zp_dial": torch.zeros((bsz, 1, ndial), dtype=torch.float32),
        "zp_free": torch.zeros((bsz, 1, zdim), dtype=torch.float32),
        "zp_sfac": torch.ones(bsz, dtype=torch.float64),
    }


def log_prob(
    generator: Generator | Mapping[str, Any],
    events: EventBatch | Mapping[str, Any],
    *,
    channel: str | None = None,
    world: int | str | None = None,
    zprime: str | Path | Sequence[float] | np.ndarray | torch.Tensor | None = None,
    include_energy_prior: bool = False,
    batch_size: int = 2048,
    as_tensor: bool = False,
) -> np.ndarray | torch.Tensor:
    """Evaluate exact, differentiable per-event log-likelihood ``log p_theta(event | E_nu, channel, z')``."""
    import contextlib

    import numpy as np
    import torch

    from nutmeg.m2.fast_inference import (
        ensure_geo_chunk_on_device,
        exact_fp32_matmul_ctx,
        fast_score_channel_cached,
    )
    from nutmeg.m2.kinematics import (
        k_compile_policy,
        k_geometry_multichan,
        pack_k_encoded,
        set_lepton_chart,
    )

    if batch_size <= 0:
        raise ValueError(f"batch_size must be positive, got {batch_size}")

    gen = Generator.from_bundle(generator)
    ev_batch = events if isinstance(events, EventBatch) else EventBatch.from_dict(events, channel=channel)
    resolved_channel = str(channel or ev_batch.channel)
    if not resolved_channel:
        raise ValueError("Could not infer reaction channel from events; pass channel='nu14_Ar40' explicitly.")
    if resolved_channel not in gen.channels:
        raise ValueError(f"Channel {resolved_channel!r} not in model channels: {list(gen.channels)}")

    want_tensor = bool(as_tensor or torch.is_tensor(zprime))
    eval_dev = torch.device("cpu") if gen.device.type == "mps" else gen.device
    if len(ev_batch) == 0:
        empty_t = torch.empty((0,), dtype=torch.float64, device=eval_dev)
        return empty_t if want_tensor else np.empty((0,), dtype=np.float64)

    default_zp = ev_batch.zprime if (world is None and zprime is None) else None
    world_idx, z_free_t, _ = _resolve_z_tensor(gen, world=world, zprime=zprime, default_zprime=default_zp)

    rows_all = _events_to_scoring_rows_cpu(gen, ev_batch, resolved_channel)
    n_tot = int(rows_all["W"].shape[0])
    proxy_tbl = gen.ucat["proxy_class"].detach().cpu().long()
    tbl = gen.c.reactions[resolved_channel]
    zdim = int(gen.zmap.zdim)
    ndial = int(getattr(gen.zmap, "ndial", 0))

    set_lepton_chart(gen.ucat, resolved_channel, eval_dev)
    lp_chunks: list[torch.Tensor] = []
    grad_ctx = contextlib.nullcontext() if want_tensor else torch.no_grad()

    with grad_ctx, exact_fp32_matmul_ctx(), k_compile_policy(gen.k, eager=True):
        for start in range(0, n_tot, int(batch_size)):
            end = min(start + int(batch_size), n_tot)
            r_sub = {k: v[start:end] for k, v in rows_all.items()}
            b_sub = end - start
            proxy_r = dict(r_sub)
            proxy_r["classes"] = proxy_tbl[r_sub["classes"].long()].to(r_sub["classes"].dtype)
            proxy_r["g61_top"] = torch.zeros((b_sub, 1), dtype=torch.int64)
            proxy_r["g61_sub"] = torch.zeros((b_sub, 1), dtype=torch.int64)
            phys, geo = k_geometry_multichan(
                gen.k_trainer,
                gen.ucat,
                resolved_channel,
                r_sub,
                0,
                parsed_proxy=proxy_r,
            )
            rows_d, phys_d, geo_d = ensure_geo_chunk_on_device(r_sub, phys, geo, eval_dev)
            rows_d["zp_dial"] = torch.zeros((b_sub, 1, ndial), dtype=torch.float32, device=eval_dev)
            rows_d["zp_sfac"] = torch.ones((b_sub,), dtype=torch.float64, device=eval_dev)
            if z_free_t is not None:
                rows_d["zp_world"] = torch.full((b_sub,), -1, dtype=torch.long, device=eval_dev)
                rows_d["zp_free"] = z_free_t.to(device=eval_dev, dtype=torch.float32).view(1, 1, zdim).expand(
                    b_sub, 1, zdim
                )
            else:
                rows_d["zp_world"] = torch.full((b_sub,), int(world_idx), dtype=torch.long, device=eval_dev)
                rows_d["zp_free"] = torch.zeros((b_sub, 1, zdim), dtype=torch.float32, device=eval_dev)

            enc = pack_k_encoded(gen.context(resolved_channel, tbl, phys_d), rows_d, gen.zmap)
            _, k_out = gen.k.nll(enc, geo_d, aux=0.0)
            knll = k_out["nll59"] if "nll59" in k_out else -k_out["lp_split"].sum(1)
            cnll, c_info = fast_score_channel_cached(
                gen.c,
                resolved_channel,
                rows_d,
                geo=geo,
                geo_d=geo_d,
                r_sub=r_sub,
                device=eval_dev,
                include_s_loss=bool(include_energy_prior),
                capture_prep=False,
            )
            ok = (
                geo_d["row_ok"].bool()
                & torch.isfinite(knll)
                & torch.isfinite(cnll)
                & (~c_info["masked_truth"].bool())
            )
            lp_sub = -(knll.double() + cnll.double())
            neg_inf = torch.full_like(lp_sub, float("-inf"))
            lp_chunks.append(torch.where(ok, lp_sub, neg_inf))

    lp_all = torch.cat(lp_chunks, dim=0)
    if want_tensor:
        return lp_all
    return lp_all.detach().cpu().numpy()


def adapt(
    model_or_path: str | Path,
    release: str | CustomExperimentalRelease,
    *,
    config: AdaptationConfig | None = None,
    holdout_releases: Sequence[str | CustomExperimentalRelease] = (),
    worlds_path: str | Path | None = None,
    data_root: str | Path | None = None,
    out_dir: str | Path | None = None,
) -> AdaptationResult:
    """Adapt a pretrained NUTMEG generator to a published or custom experimental cross-section release."""
    from nutmeg.adapt import adapt_to_experimental_release

    return adapt_to_experimental_release(
        str(model_or_path),
        release,
        config=config,
        holdout_releases=holdout_releases,
        worlds_path=Path(worlds_path) if worlds_path is not None else None,
        data_root=Path(data_root) if data_root is not None else None,
        out_dir=Path(out_dir) if out_dir is not None else None,
    )


def load_release(
    release: str | CustomExperimentalRelease,
    *,
    data_root: str | Path | None = None,
) -> Any:
    """Load a built-in published experimental release (`t2k_nd280_cc0pi_stv`, `minerva_le_cc0pi_stv`, ...) or custom release."""
    from nutmeg.adapt import load_experimental_release

    return load_experimental_release(
        release,
        data_root=Path(data_root) if data_root is not None else None,
    )


__all__ = [
    "BatchSizeSpec",
    "CPU_DEFAULT_BATCH_SIZE",
    "CUDA_DEFAULT_BATCH_SIZE",
    "CUDA_LARGE_BATCH_SIZE",
    "CUDA_VRAM_32K_THRESHOLD_GIB",
    "EventBatch",
    "Generator",
    "adapt",
    "cross_section",
    "load",
    "load_release",
    "log_prob",
    "resolve_auto_batch_size",
    "sample",
]
