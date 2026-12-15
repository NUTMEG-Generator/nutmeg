"""EMA tracking, optimizer/weight-decay helpers, ZMap vocab remapping, and warm-start loader."""
from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import torch
import torch.distributed as dist

from ..channels import DEFAULT_E_HI, DEFAULT_E_LO, resolve_energy_support
from ..composition import (
    filter_v0_ema_state,
    load_multichan_c_state_dict,
)
from ..kinematics import _RMSNorm
from ..qmax import DEFAULT_QMAX, assert_qmax_checkpoint_compatible
from ..slot_cap import (
    DEFAULT_SLOT_CAP,
    upcast_ema_state_dict,
    upcast_slot_cap_state_dict,
    validate_slot_cap,
)


class ParameterEMA:
    """FP32 exponential moving average over all trainable parameters."""

    def __init__(self, module: torch.nn.Module, decay: float = 0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {name: p.detach().float().clone() for name, p in module.named_parameters() if p.requires_grad}

    @torch.no_grad()
    def update(self, module: torch.nn.Module):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        w = 1.0 - d
        s_f32: list[torch.Tensor] = []
        p_f32: list[torch.Tensor] = []
        for name, p in module.named_parameters():
            sh = self.shadow.get(name)
            if sh is None:
                continue
            if p.dtype == torch.float32 and sh.device == p.device:
                s_f32.append(sh)
                p_f32.append(p.detach())
            else:
                sh.lerp_(p.detach().float(), w)
        if s_f32:
            torch._foreach_lerp_(s_f32, p_f32, w)

    def state_dict(self) -> dict[str, Any]:
        return dict(decay=self.decay, updates=self.updates, shadow={k: v.cpu() for k, v in self.shadow.items()})

    def load_state_dict(self, state: dict[str, Any], device: torch.device):
        self.decay = float(state["decay"])
        self.updates = int(state["updates"])
        filtered = filter_v0_ema_state(state, self.shadow)
        upgraded = upcast_ema_state_dict(filtered, self.shadow)
        loaded = {}
        for k, v in upgraded["shadow"].items():
            if "rate_head." in k and (k not in self.shadow or tuple(v.shape) != tuple(self.shadow[k].shape)):
                continue
            loaded[k] = v.to(device=device, dtype=torch.float32)
        for k, v in self.shadow.items():
            if k not in loaded and "rate_head." in k:
                loaded[k] = v.to(device=device, dtype=torch.float32)
        self.shadow = loaded

    def swap_into(self, module: torch.nn.Module) -> dict[str, torch.Tensor]:
        backup = {}
        with torch.no_grad():
            for name, p in module.named_parameters():
                if name in self.shadow:
                    backup[name] = p.detach().clone()
                    p.copy_(self.shadow[name].to(dtype=p.dtype, device=p.device))
        return backup

    def restore_from(self, module: torch.nn.Module, backup: dict[str, torch.Tensor]):
        with torch.no_grad():
            for name, p in module.named_parameters():
                if name in backup:
                    p.copy_(backup[name])


def _upgrade_optimizer_state_for_rate_head(opt_state: dict[str, Any], c_model: torch.nn.Module, n_c_params: int) -> dict[str, Any]:
    """Allow seamless optimizer resume from pre-rate-head checkpoints by appending fresh Adam slots for ``c.rate_head``."""
    pgs = opt_state.get("param_groups", [])
    rate_head = getattr(c_model, "rate_head", None)
    if rate_head is None or len(pgs) < 2:
        return opt_state
    n_rh = sum(1 for _ in rate_head.parameters())
    old_c_ids = list(pgs[1]["params"])
    if len(old_c_ids) != n_c_params - n_rh:
        return opt_state
    max_id = max((max(pg["params"]) for pg in pgs if pg["params"]), default=-1)
    new_pgs = [dict(pg, params=list(pg["params"])) for pg in pgs]
    new_pgs[1]["params"].extend(range(max_id + 1, max_id + 1 + n_rh))
    return {"state": dict(opt_state.get("state", {})), "param_groups": new_pgs}


def should_step_gradients(
    gn_k: torch.Tensor | float,
    gn_c: torch.Tensor | float,
    *,
    skip_grad_norm_k: float = 500.0,
    skip_grad_norm_c: float = 100.0,
    ddp: bool = False,
) -> tuple[bool, str]:
    """Decide whether to execute an optimizer step or skip on non-finite / exploding gradients.

    Returns ``(step_ok, status)`` where ``status`` is ``"step"``, ``"skip_nonfinite"``, or
    ``"skip_exploding"``. Thresholds ``<= 0`` disable the corresponding exploding-norm check
    while always rejecting NaN/Inf gradients. Under DDP, synchronizes both finiteness and
    threshold checks across all ranks in a single ``dist.all_reduce(..., op=ReduceOp.MIN)``.
    """
    dev = gn_k.device if torch.is_tensor(gn_k) else (gn_c.device if torch.is_tensor(gn_c) else torch.device("cpu"))
    gk = gn_k.detach().double() if torch.is_tensor(gn_k) else torch.tensor(float(gn_k), dtype=torch.float64, device=dev)
    gc_ = gn_c.detach().double() if torch.is_tensor(gn_c) else torch.tensor(float(gn_c), dtype=torch.float64, device=dev)

    fin_local = torch.isfinite(gk) & torch.isfinite(gc_)
    skip_k = float(skip_grad_norm_k)
    skip_c = float(skip_grad_norm_c)
    k_ok = torch.ones_like(fin_local) if skip_k <= 0.0 else (gk <= skip_k)
    c_ok = torch.ones_like(fin_local) if skip_c <= 0.0 else (gc_ <= skip_c)
    step_local = fin_local & k_ok & c_ok

    flags = torch.stack((fin_local.to(torch.int32), step_local.to(torch.int32)))
    if ddp:
        dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    fin_all = bool(flags[0].item() > 0)
    step_ok = bool(flags[1].item() > 0)
    if step_ok:
        return True, "step"
    return False, ("skip_nonfinite" if not fin_all else "skip_exploding")


def collect_wd_k_other_params(
    k: torch.nn.Module,
    context: torch.nn.Module | None,
    *,
    exclude_params: Iterable[Any] = (),
    zmap_params: Iterable[torch.nn.Parameter] = (),
) -> tuple[list[torch.nn.Parameter], list[torch.nn.Parameter]]:
    """Collect remaining non-embedding ``k`` + ``context`` parameters for decoupled ``--wd-k-other`` decay.

    Returns ``(zero_decay_params, norm_one_decay_params)``:
      - Excludes all parameter ``id``s in ``exclude_params`` (e.g. ``stab70.wd_params`` tuples or raw
        ``nn.Parameter`` objects for ``role59/xin59/xs_head``), all ``id``s in ``zmap_params``, and all
        ``nn.Embedding.weight`` parameters.
      - Any remaining ``requires_grad`` ``.weight`` parameter belonging to a normalization layer
        (``nn.LayerNorm``, ``nn.RMSNorm``, ``_RMSNorm``, or custom ``RMSNorm``/``LayerNorm`` such as
        ``trunk90.RMSNorm``) goes into ``norm_one_decay_params`` (decayed toward ``1.0``).
      - Every other remaining ``requires_grad`` parameter (linear/attention weights and biases, including
        norm biases) goes into ``zero_decay_params`` (decayed toward ``0.0``).
    """
    excluded_ids: set[int] = {id(p) for p in zmap_params}
    for item in exclude_params:
        if isinstance(item, torch.nn.Parameter):
            excluded_ids.add(id(item))
        elif isinstance(item, tuple) and len(item) == 2 and isinstance(item[1], torch.nn.Parameter):
            excluded_ids.add(id(item[1]))

    norm_types: tuple[type, ...] = (torch.nn.LayerNorm, _RMSNorm)
    torch_rmsnorm = getattr(torch.nn, "RMSNorm", None)
    if isinstance(torch_rmsnorm, type):
        norm_types = norm_types + (torch_rmsnorm,)

    norm_weight_ids: set[int] = set()
    mods = [m for m in (k, context) if m is not None]
    for root in mods:
        for mod in root.modules():
            if isinstance(mod, torch.nn.Embedding):
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.nn.Parameter):
                    excluded_ids.add(id(w))
                continue
            is_norm = isinstance(mod, norm_types) or type(mod).__name__.lstrip("_").lower() in ("rmsnorm", "layernorm")
            if is_norm:
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.nn.Parameter):
                    norm_weight_ids.add(id(w))

    seen: set[int] = set()
    zero_decay: list[torch.nn.Parameter] = []
    norm_one_decay: list[torch.nn.Parameter] = []
    for root in mods:
        for p in root.parameters():
            pid = id(p)
            if (not p.requires_grad) or pid in excluded_ids or pid in seen:
                continue
            seen.add(pid)
            if pid in norm_weight_ids:
                norm_one_decay.append(p)
            else:
                zero_decay.append(p)
    return zero_decay, norm_one_decay


def recover_from_ema_and_reset_optimizer(
    network: torch.nn.Module,
    ema: ParameterEMA,
    optimizer: torch.optim.Optimizer,
    *,
    k_group_idx: int = 0,
    ddp: bool = False,
) -> int:
    """Restore ``network`` parameters from ``ema.shadow``, broadcast rank 0 under DDP, and reset K Adam state.

    Returns the number of optimizer parameter states cleared from ``optimizer.param_groups[k_group_idx]``.
    Leaves all other optimizer parameter groups (e.g. ``C`` Adam moments) untouched.
    """
    with torch.no_grad():
        for name, p in network.named_parameters():
            sh = ema.shadow.get(name)
            if sh is not None:
                p.copy_(sh.to(dtype=p.dtype, device=p.device))
        if ddp:
            for p in network.parameters():
                dist.broadcast(p.data, src=0)
            for name, p in network.named_parameters():
                if name in ema.shadow:
                    ema.shadow[name].copy_(p.detach().float())
    cleared = 0
    if 0 <= int(k_group_idx) < len(optimizer.param_groups):
        for p in optimizer.param_groups[int(k_group_idx)]["params"]:
            if optimizer.state.pop(p, None) is not None:
                cleared += 1
    return cleared


@torch.no_grad()
def compute_k_weight_norms(k: torch.nn.Module) -> dict[str, float]:
    """Compute lightweight max-abs weight telemetry for ``K`` under ``no_grad``."""
    k_phi = 0.0
    k_psi = 0.0
    k_enc_norm2 = 0.0
    k_max = 0.0
    for name, p in k.named_parameters():
        if p.numel() == 0:
            continue
        v = float(p.detach().abs().max().item())
        if v > k_max:
            k_max = v
        if "phi_head" in name and v > k_phi:
            k_phi = v
        if "psi_head" in name and v > k_psi:
            k_psi = v
        if "encoder" in name and "norm2" in name and v > k_enc_norm2:
            k_enc_norm2 = v
    return dict(
        k_phi_max=round(k_phi, 4),
        k_psi_max=round(k_psi, 4),
        k_enc_norm2_max=round(k_enc_norm2, 4),
        k_max_param=round(k_max, 4),
    )


def _to_device(tree, device: torch.device):
    if torch.is_tensor(tree):
        return tree.to(device, non_blocking=True)
    if isinstance(tree, dict):
        return {k: _to_device(v, device) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_to_device(v, device) for v in tree)
    if isinstance(tree, list):
        return [_to_device(v, device) for v in tree]
    return tree


def _clone_tree(tree: Any) -> Any:
    if torch.is_tensor(tree):
        return tree.clone()
    if isinstance(tree, dict):
        return {k: _clone_tree(v) for k, v in tree.items()}
    if isinstance(tree, tuple):
        return tuple(_clone_tree(v) for v in tree)
    if isinstance(tree, list):
        return [_clone_tree(v) for v in tree]
    return tree


def extract_zmap_vocab_from_registry(registry: Mapping[str, Any]) -> dict[str, list[str]]:
    """Build exact ``{name, release, tune}`` sorted vocab lists matching ``build_zmap_from_registry`` / ``ZMap``."""
    worlds = registry.get("worlds")
    if not isinstance(worlds, (list, tuple)) or not worlds:
        raise ValueError("worlds registry must contain a non-empty 'worlds' list")
    return dict(
        name=sorted({str(w["name"]) for w in worlds}),
        release=sorted({str(w["release"]) for w in worlds}),
        tune=sorted({str(w["tune"]) for w in worlds}),
    )


def _extract_zmap_vocab_from_worlds_json(path: str | Path) -> dict[str, list[str]]:
    """Load a ``worlds.json`` registry file and return exact ``ZMap`` ``{name, release, tune}`` vocab lists."""
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(f"Source worlds.json for warm-start ZMap vocab not found: {p}")
    return extract_zmap_vocab_from_registry(json.loads(p.read_text()))


def _remap_zmap_state_dict(
    zmap_mod: torch.nn.Module,
    z_sd: dict[str, torch.Tensor],
    src_vocab: Mapping[str, Any] | None,
) -> tuple[dict[str, torch.Tensor], bool, list[str]]:
    """Preserve target ``world_parts`` buffer and remap vocab embeddings by label string (fail-closed on mismatch)."""
    cur_sd = zmap_mod.state_dict()
    out = dict(z_sd)
    if "world_parts" in cur_sd:
        out["world_parts"] = cur_sd["world_parts"].detach().clone()

    remapped = False
    remapped_fields: list[str] = []
    dst_vocab = getattr(zmap_mod, "vocab", None)
    for field, key in (("name", "e_name.weight"), ("release", "e_release.weight"), ("tune", "e_tune.weight")):
        if key not in out or key not in cur_sd:
            continue
        src_w = out[key]
        dst_w = cur_sd[key]
        if src_w.ndim != 2 or dst_w.ndim != 2 or src_w.shape[1] != dst_w.shape[1]:
            raise RuntimeError(
                f"ZMap {key} embedding dim mismatch during warm-start: src={tuple(src_w.shape)} dst={tuple(dst_w.shape)}"
            )
        s_labels = src_vocab.get(field) if isinstance(src_vocab, Mapping) else None
        d_labels = dst_vocab.get(field) if isinstance(dst_vocab, Mapping) else None
        if not isinstance(s_labels, (list, tuple)) or not isinstance(d_labels, (list, tuple)):
            if src_w.shape != dst_w.shape:
                raise ValueError(
                    f"ZMap {key} shape mismatch during warm-start: checkpoint has {tuple(src_w.shape)}, "
                    f"target model has {tuple(dst_w.shape)}, and checkpoint has no embedded zmap_vocab[{field!r}]. "
                    "Pass --init-from-worlds <path/to/source/worlds.json> so ZMap embeddings can be remapped by label string."
                )
            continue
        if len(s_labels) != int(src_w.shape[0]):
            raise ValueError(
                f"Source zmap_vocab[{field!r}] length ({len(s_labels)}) does not match checkpoint {key} rows "
                f"({int(src_w.shape[0])}); verify --init-from-worlds points to the checkpoint's training worlds.json."
            )
        if list(s_labels) == list(d_labels):
            continue
        new_w = dst_w.detach().clone()
        src_idx = {str(lbl): i for i, lbl in enumerate(s_labels)}
        for j, lbl in enumerate(d_labels):
            i = src_idx.get(str(lbl))
            if i is not None:
                new_w[j].copy_(src_w[i].to(device=new_w.device, dtype=new_w.dtype))
        out[key] = new_w
        remapped = True
        remapped_fields.append(field)
    return out, remapped, remapped_fields


def warm_start_multichan_network(
    network: torch.nn.ModuleDict,
    ema: ParameterEMA,
    src_ckpt: str | Path | Mapping[str, Any],
    *,
    target_slot_cap: int,
    target_e_lo: float,
    target_e_hi: float,
    target_qmax: float = DEFAULT_QMAX,
    weights_mode: str = "ema",
    init_from_worlds: str | Path | None = None,
) -> dict[str, Any]:
    """Warm-start ``network`` (C/K/context/zmap) and reset ``ema`` from a source checkpoint.

    Supports:
      - Selecting source ``ema`` (default) or ``raw`` weights.
      - Zero-RNG ``slot_cap`` upcasting (``33 -> 64/120``, ``64 -> 120``; fails closed on downcast).
      - Exact Galerkin ``RateHeadM2`` knot/domain projection (e.g. ``K=5 [0.11, 9.0] -> K=8 [0.11, 50.0]``)
        and clean zero-offset init when warm-starting from pre-rate-head checkpoints.
      - Preserving target ``zmap.world_parts`` (for expanded world registries) and name-based vocab remapping.
      - Re-initializing ``ema`` from the loaded weights at ``updates = 0`` (caller keeps ``step = 0`` and fresh optimizer).
    """
    if weights_mode not in ("ema", "raw"):
        raise ValueError(f"Unsupported init_from_weights={weights_mode!r}; expected 'ema' or 'raw'")
    dst_cap = validate_slot_cap(target_slot_cap)

    if isinstance(src_ckpt, (str, Path)):
        src_path = Path(src_ckpt)
        if not src_path.is_file():
            raise FileNotFoundError(f"Warm-start checkpoint not found: {src_path}")
        saved: Mapping[str, Any] = torch.load(src_path, map_location="cpu", weights_only=False)
        src_label = str(src_path)
    elif isinstance(src_ckpt, Mapping):
        saved = src_ckpt
        src_label = "<in_memory>"
    else:
        raise TypeError(f"src_ckpt must be a path or checkpoint mapping, got {type(src_ckpt).__name__}")

    if "model" not in saved or not isinstance(saved["model"], Mapping):
        raise ValueError(f"Warm-start checkpoint {src_label} is missing a 'model' state_dict")
    src_contract = dict(saved.get("contract") or {})
    src_cap = validate_slot_cap(int(src_contract.get("slot_cap", DEFAULT_SLOT_CAP)))
    if src_cap > dst_cap:
        raise ValueError(f"Refusing slot_cap downcast during warm-start: src_slot_cap={src_cap} > target_slot_cap={dst_cap}")
    assert_qmax_checkpoint_compatible(target_qmax, src_contract, context=f"warm-start ({src_label})")

    src_e_lo, src_e_hi = resolve_energy_support(src_contract, default_e_lo=DEFAULT_E_LO, default_e_hi=DEFAULT_E_HI)
    dst_e_lo, dst_e_hi = float(target_e_lo), float(target_e_hi)

    src_sd: dict[str, torch.Tensor] = {
        k: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for k, v in saved["model"].items()
    }
    if weights_mode == "ema":
        ema_state = saved.get("ema")
        if not isinstance(ema_state, Mapping) or not isinstance(ema_state.get("shadow"), Mapping):
            raise ValueError(
                f"Warm-start checkpoint {src_label} lacks ema.shadow weights (use --init-from-weights raw to override)"
            )
        shadow = ema_state["shadow"]
        for k, v in shadow.items():
            if not torch.is_tensor(v):
                continue
            if k in src_sd and torch.is_tensor(src_sd[k]):
                src_sd[k] = v.detach().cpu().to(dtype=src_sd[k].dtype).clone()
            else:
                src_sd[k] = v.detach().cpu().clone()
        # PyTorch named_parameters(remove_duplicate=True) stores shared submodules (e.g. zmap aliased at
        # composition.label_map.*, kinematics.zp_map.*, and zmap.*) once in ema.shadow under the first path.
        # Propagate the EMA tensor across every alias in src_sd so later submodule loads never overwrite EMA with raw!
        alias_groups: dict[int, list[str]] = {}
        for pname, param in network.named_parameters(remove_duplicate=False):
            alias_groups.setdefault(id(param), []).append(pname)
        for names in alias_groups.values():
            if len(names) <= 1:
                continue
            src_hit = next((nm for nm in names if nm in shadow and torch.is_tensor(shadow[nm])), None)
            if src_hit is None:
                continue
            ema_t = shadow[src_hit].detach().cpu()
            for nm in names:
                if nm in src_sd and torch.is_tensor(src_sd[nm]):
                    src_sd[nm] = ema_t.to(dtype=src_sd[nm].dtype).clone()

    # Validate top-level submodule prefixes fail-closed
    allowed_prefixes = ("composition.", "kinematics.", "context.", "zmap.")
    unexpected_top = sorted(k for k in src_sd if not k.startswith(allowed_prefixes))
    if unexpected_top:
        raise RuntimeError(f"Unexpected top-level state_dict key(s) in warm-start checkpoint: {unexpected_top}")

    # Remap shared zmap (world_parts preserved for target registry + optional label-name vocab remap) and
    # mirror onto every aliased zmap submodule (composition.label_map.*, kinematics.zp_map.*, zmap.*).
    zmap_mod = network["zmap"]
    z_sd_raw = {k[len("zmap.") :]: v for k, v in src_sd.items() if k.startswith("zmap.")}
    src_n_worlds = int(z_sd_raw["world_parts"].shape[0]) if "world_parts" in z_sd_raw else None
    cur_z_sd = zmap_mod.state_dict()
    dst_n_worlds = int(cur_z_sd["world_parts"].shape[0]) if "world_parts" in cur_z_sd else None
    # Resolve source ZMap vocab in priority order:
    #   (a) embedded saved["zmap_vocab"] or saved["contract"]["zmap_vocab"]
    #   (b) explicit init_from_worlds (--init-from-worlds path to source worlds.json)
    #   (c) auto-fallback to Path(saved["args"]["data_dir"]) / "worlds.json" if present on disk
    src_vocab = saved.get("zmap_vocab") or src_contract.get("zmap_vocab")
    src_vocab_source: str | None = "checkpoint" if isinstance(src_vocab, Mapping) else None
    if not isinstance(src_vocab, Mapping):
        worlds_spec = str(init_from_worlds).strip() if init_from_worlds is not None else ""
        if worlds_spec:
            src_vocab = _extract_zmap_vocab_from_worlds_json(worlds_spec)
            src_vocab_source = worlds_spec
        else:
            saved_args = saved.get("args")
            saved_data_dir = saved_args.get("data_dir") if isinstance(saved_args, Mapping) else None
            if saved_data_dir:
                cand_worlds = Path(str(saved_data_dir)) / "worlds.json"
                if cand_worlds.is_file():
                    src_vocab = _extract_zmap_vocab_from_worlds_json(cand_worlds)
                    src_vocab_source = str(cand_worlds)
    z_sd_ready, zmap_vocab_remapped, zmap_remapped_fields = _remap_zmap_state_dict(zmap_mod, z_sd_raw, src_vocab)
    for mname, mod in network.named_modules(remove_duplicate=False):
        if mod is zmap_mod and mname:
            pref = mname + "."
            for tail, tensor in z_sd_ready.items():
                full_key = pref + tail
                if full_key in src_sd or full_key in network.state_dict():
                    src_sd[full_key] = tensor.detach().cpu().clone()

    c_sd = {k[len("composition.") :]: v for k, v in src_sd.items() if k.startswith("composition.")}
    k_sd = {k[len("kinematics.") :]: v for k, v in src_sd.items() if k.startswith("kinematics.")}
    ctx_sd = {k[len("context.") :]: v for k, v in src_sd.items() if k.startswith("context.")}
    z_sd = {k[len("zmap.") :]: v for k, v in src_sd.items() if k.startswith("zmap.")}

    c_mod = network["composition"]
    rh_w_key = "rate_head.out_proj.weight" if "rate_head.out_proj.weight" in c_sd else "rate_head.net.2.weight"
    src_rate_knots = int(c_sd[rh_w_key].shape[0]) if rh_w_key in c_sd else 0
    dst_rh = getattr(c_mod, "rate_head", None)
    dst_rate_knots = int(dst_rh.rate_knots) if dst_rh is not None else 0

    if dst_rh is None:
        c_sd_load = {k: v for k, v in c_sd.items() if not k.startswith("rate_head.")}
        load_multichan_c_state_dict(
            c_mod,
            c_sd_load,
            allow_rate_knots_projection=False,
            allow_slot_cap_upcast=True,
        )
        rate_head_action = "dropped_target_disabled" if src_rate_knots > 0 else "disabled"
    else:
        src_is_direct = "rate_head.out_proj.weight" in c_sd
        dst_is_direct = getattr(dst_rh, "rate_mode", "s_head_residual") == "direct_log_sigma_over_e"
        mode_changed = (src_rate_knots > 0) and (src_is_direct != dst_is_direct)
        incomp = load_multichan_c_state_dict(
            c_mod,
            c_sd,
            allow_rate_knots_projection=not mode_changed,
            allow_rate_head_upgrade=mode_changed,
            src_rate_e_lo=src_e_lo,
            src_rate_e_hi=src_e_hi,
            allow_slot_cap_upcast=True,
        )
        if mode_changed:
            rate_head_action = "upgraded_zero_offset_init"
        elif src_rate_knots == 0 and getattr(incomp, "missing_keys", None):
            rate_head_action = "zero_offset_init_from_pre_rate_ckpt"
        elif (
            src_rate_knots != dst_rate_knots
            or abs(src_e_lo - dst_e_lo) > 1e-12
            or abs(src_e_hi - dst_e_hi) > 1e-12
        ):
            rate_head_action = "galerkin_projected"
        else:
            rate_head_action = "exact_copy"

    k_sd_up = upcast_slot_cap_state_dict(k_sd, network["kinematics"].state_dict())
    network["kinematics"].load_state_dict(k_sd_up, strict=True)

    ctx_sd_up = upcast_slot_cap_state_dict(ctx_sd, network["context"].state_dict())
    network["context"].load_state_dict(ctx_sd_up, strict=True)

    zmap_mod.load_state_dict(z_sd, strict=True)

    # Re-initialize EMA directly from the warm-started weights at updates = 0.
    ema.updates = 0
    ema.shadow = {name: p.detach().float().clone() for name, p in network.named_parameters() if p.requires_grad}

    return dict(
        stage="WARM_START",
        warm_start_from=src_label,
        weights_mode=weights_mode,
        src_step=int(saved.get("step", 0)),
        src_slot_cap=src_cap,
        dst_slot_cap=dst_cap,
        slot_cap_transition=f"{src_cap} -> {dst_cap}",
        src_rate_knots=src_rate_knots,
        dst_rate_knots=dst_rate_knots,
        rate_knots_transition=f"{src_rate_knots} -> {dst_rate_knots}",
        rate_head_action=rate_head_action,
        src_e_bounds=[src_e_lo, src_e_hi],
        dst_e_bounds=[dst_e_lo, dst_e_hi],
        e_bounds_transition=f"[{src_e_lo:g}, {src_e_hi:g}] -> [{dst_e_lo:g}, {dst_e_hi:g}]",
        src_n_worlds=src_n_worlds,
        dst_n_worlds=dst_n_worlds,
        zmap_vocab_remapped=bool(zmap_vocab_remapped),
        zmap_vocab_source=src_vocab_source,
        zmap_remapped_fields=zmap_remapped_fields,
        start_step=0,
    )


