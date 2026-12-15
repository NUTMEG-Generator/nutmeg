"""Layer A2 Fix 0: Exact LoRA forward hook & merge parity for stab70.RMSInLinear heads.

Root cause of the 0.07-0.11 nat/row K-merge discrepancy:
  stab70.install_rms() converts the first nn.Linear of K's g/gt readers
  (head_c.0, head_z.0, xi_head.mlp.0, phi_head.0, xin59) in-place to
  stab70.RMSInLinear (a subclass of nn.Linear with attribute `n_norm70 = 256`).
  RMSInLinear.forward(x) RMS-normalizes x[..., :n_norm70] BEFORE F.linear(x_norm, W, b).
  PyTorch forward hooks receive the raw unnormalized `inp[0] = x`, so the original
  zp.lora_zp._hook computed:
      out_hooked = x_norm @ W^T + b + (x_raw @ A^T @ B^T) * scale
  whereas merge_state folded scale * B @ A into W, producing:
      out_merged = x_norm @ (W + scale * B @ A)^T + b
                 = x_norm @ W^T + b + (x_norm @ A^T @ B^T) * scale.

Fix:
  Apply the identical RMS normalization to the first `n_norm70` features of `inp[0]`
  inside the LoRA forward hook whenever `getattr(mod, 'n_norm70', None)` is set.

Checkpoint Version Stamp (Referee Hygiene Fix):
  Use ``stamp_lora_metadata`` when saving LoRA adapters and ``check_lora_rms_fix_compatibility``
  when loading them so pre-2026-11-29 (``version=0``) and fixed (``version=1``) checkpoints
  never suffer a silent ``0.09-0.20 nat/row`` hook/merge mismatch.

Toggle:
  SC_LORA_RMS_FIX=1 (default ON) | 0 (legacy unnormalized hook for A/B reproduction).
"""
from __future__ import annotations

import math
import os
import warnings
from types import MethodType
from typing import Any, Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_RMS_FIX_VERSION: int = 1

# Explicit LoRA exclusion profiles:
#   - standard_v1: legacy Track 1 / Track 2 exclusion set (exact backwards-compatible loading).
#   - expanded_v2: Track 4 default enabling attention out_proj, K xi_head (RMSInLinear+c2f52), and K q_head.
# Note: when rate_head is frozen / external BLogSplineRateModel is used, callers pass exclude_rate_head=True
# so "rate_head" is appended on C without attaching dead adapters.
LORA_EXCLUDE_STANDARD_V1: tuple[str, ...] = ("zp_map", "label_map", "zp_inj", "out_proj", "xi_head", "q_head")
LORA_EXCLUDE_EXPANDED_V2: tuple[str, ...] = ("zp_map", "label_map", "zp_inj")
LORA_PROFILE_DEFAULT: str = "expanded_v2"
LORA_PROFILES: dict[str, tuple[str, ...]] = {
    "standard_v1": LORA_EXCLUDE_STANDARD_V1,
    "expanded_v2": LORA_EXCLUDE_EXPANDED_V2,
}


def resolve_lora_exclude_substrings(
    lora_profile: str | None = None,
    *,
    exclude_substrings: Sequence[str] | None = None,
    exclude_rate_head: bool = False,
) -> tuple[str, ...]:
    """Resolve exact LoRA exclusion substrings from a named profile or explicit sequence."""
    if exclude_substrings is not None:
        base = tuple(str(s) for s in exclude_substrings)
    else:
        prof = str(LORA_PROFILE_DEFAULT if lora_profile is None else lora_profile)
        if prof not in LORA_PROFILES:
            raise ValueError(f"Unknown lora_profile={prof!r}; expected one of {sorted(LORA_PROFILES)}")
        base = LORA_PROFILES[prof]
    if exclude_rate_head and "rate_head" not in base:
        return base + ("rate_head",)
    return base


def current_rms_fix_enabled(enable: bool | None = None) -> bool:
    """Return whether ``SC_LORA_RMS_FIX`` is active (default True)."""
    if enable is not None:
        return bool(enable)
    return os.environ.get("SC_LORA_RMS_FIX", "1") != "0"


def stamp_lora_metadata(
    meta: dict[str, Any] | None = None,
    *,
    rms_fix: bool | None = None,
    lora_profile: str | None = None,
    lora_exclude_substrings: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Stamp explicit RMS-fix version, ``lora_profile``, and ``lora_exclude_substrings`` onto checkpoint metadata."""
    out = dict(meta) if meta is not None else {}
    enabled = current_rms_fix_enabled(rms_fix)
    out["lora_rms_fix_enabled"] = bool(enabled)
    out["lora_rms_fix_version"] = int(LORA_RMS_FIX_VERSION if enabled else 0)
    if lora_profile is not None:
        prof = str(lora_profile)
        if prof not in LORA_PROFILES:
            raise ValueError(f"Unknown lora_profile={prof!r}; expected one of {sorted(LORA_PROFILES)}")
        out["lora_profile"] = prof
    if lora_exclude_substrings is not None:
        out["lora_exclude_substrings"] = [str(s) for s in lora_exclude_substrings]
    elif lora_profile is not None and "lora_exclude_substrings" not in out:
        out["lora_exclude_substrings"] = list(LORA_PROFILES[str(lora_profile)])
    return out


def check_lora_rms_fix_compatibility(
    ckpt_meta: Mapping[str, Any] | None,
    *,
    rms_fix: bool | None = None,
    strict: bool = False,
) -> bool:
    """Verify a loaded LoRA checkpoint's RMS-fix version matches the active runtime setting.

    Returns ``True`` if compatible, ``False`` if mismatched (or raises ``RuntimeError`` when
    ``strict=True``). Unstamped legacy checkpoints are treated as ``version=0`` (pre-2026-11-29
    unnormalized hook) and emit an explicit warning when evaluated under ``SC_LORA_RMS_FIX=1``.
    """
    active = current_rms_fix_enabled(rms_fix)
    expected_ver = int(LORA_RMS_FIX_VERSION if active else 0)
    if not ckpt_meta or "lora_rms_fix_version" not in ckpt_meta:
        ckpt_ver = 0
        unstamped = True
    else:
        ckpt_ver = int(ckpt_meta["lora_rms_fix_version"])
        unstamped = False

    if ckpt_ver == expected_ver:
        return True

    msg = (
        f"LoRA RMSInLinear hook version mismatch: checkpoint has lora_rms_fix_version={ckpt_ver}"
        f"{' (unstamped legacy pre-2026-11-29 checkpoint)' if unstamped else ''}, "
        f"but active runtime expects version={expected_ver} (SC_LORA_RMS_FIX={'1' if active else '0'}). "
        f"Evaluating with mismatched hook/merge semantics introduces 0.09-0.20 nat/row K error; "
        f"set SC_LORA_RMS_FIX={'0' if ckpt_ver == 0 else '1'} to match the checkpoint."
    )
    if strict:
        raise RuntimeError(msg)
    warnings.warn(msg, RuntimeWarning, stacklevel=2)
    return False


def _rms_norm_prefix(x: torch.Tensor, n: int, eps: float = 1e-6) -> torch.Tensor:
    """Exact match to stab70.RMSInLinear.forward input normalization."""
    if n >= x.shape[-1]:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)
    xn = x[..., :n]
    return torch.cat((xn * torch.rsqrt(xn.pow(2).mean(-1, keepdim=True) + eps), x[..., n:]), -1)


def lora_hook_fixed(mod, inp, out):
    """Forward hook matching merged weight semantics for both nn.Linear and stab70.RMSInLinear."""
    ad = mod.lora_ad
    x = inp[0]
    n = getattr(mod, "n_norm70", None)
    if n is not None:
        x = _rms_norm_prefix(x, int(n))
    return out + (x @ ad.A.t() @ ad.B.t()) * ad.scale


def lora_hook_legacy(mod, inp, out):
    """Original unnormalized hook (kept only for explicit SC_LORA_RMS_FIX=0 A/B repro)."""
    ad = mod.lora_ad
    return out + (inp[0] @ ad.A.t() @ ad.B.t()) * ad.scale


def merge_state(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Fold LoRA adapters into base weights in float64 and drop adapter keys."""
    out = {k: v.clone() for k, v in sd.items() if ".lora_ad." not in k}
    for k in sd:
        if k.endswith(".lora_ad.A"):
            base = k[: -len(".lora_ad.A")]
            A = sd[k]
            B = sd[base + ".lora_ad.B"]
            s = sd.get(base + ".lora_ad.scale", torch.tensor(1.0))
            out[base + ".weight"] = out[base + ".weight"] + (
                B.double() @ A.double() * float(s)
            ).to(out[base + ".weight"].dtype)
    return out


def install(enable: bool | None = None) -> bool:
    """Patch legacy ``zp.lora_zp._hook`` in-place when available (idempotent).

    In v0.1 ``_runtime``-free installs where ``zp.lora_zp`` is absent, returns the
    active RMS-fix flag without error (``RMSFixedLoRAAdapter`` applies the fix natively).
    """
    enable_b = current_rms_fix_enabled(enable)
    try:
        from zp import lora_zp
    except ImportError:
        return bool(enable_b)

    if not hasattr(lora_zp, "_hook_orig_a2"):
        lora_zp._hook_orig_a2 = lora_zp._hook
    lora_zp._hook = lora_hook_fixed if enable_b else lora_hook_legacy
    lora_zp._a2_rms_fix_enabled = bool(enable_b)
    lora_zp._a2_rms_fix_version = int(LORA_RMS_FIX_VERSION if enable_b else 0)
    return bool(enable_b)


# --------------------------------------------------------------------------- Shared RMS-fixed LoRA Runtime (Track 1/2/4/5a)
class RMSFixedLoRAAdapter(nn.Module):
    """Rank-r LoRA adapter compatible with both nn.Linear and stab70.RMSInLinear (SC_LORA_RMS_FIX=1)."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        rank: int = 8,
        alpha: float = 8.0,
        device=None,
        dtype: torch.dtype = torch.float32,
    ):
        super().__init__()
        self.rank = int(rank)
        self.scale = float(alpha) / float(rank)
        self.A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5.0))


class _RestoreMethodHandle:
    """Removable handle (same ``.remove()`` API as PyTorch hook handles) restoring an instance method override."""

    def __init__(self, target: Any, attr: str, had_own: bool, prev_val: Any):
        self._target = target
        self._attr = attr
        self._had_own = had_own
        self._prev_val = prev_val
        self._removed = False

    def remove(self) -> None:
        if self._removed:
            return
        self._removed = True
        if self._had_own:
            self._target.__dict__[self._attr] = self._prev_val
        else:
            self._target.__dict__.pop(self._attr, None)


def _wrap_mha_for_lora_out_proj(mha: nn.MultiheadAttention) -> _RestoreMethodHandle:
    """Route ``nn.MultiheadAttention.forward`` through ``self.out_proj(...)`` so LoRA hooks NEVER get bypassed.

    PyTorch's eager ``nn.MultiheadAttention.forward`` passes ``self.out_proj.weight`` directly to
    ``torch._native_multi_head_attention`` / ``F.multi_head_attention_forward`` -> ``F.linear``,
    silently skipping ``self.out_proj.forward`` and any registered forward hooks. Wrapping the
    instance method guarantees ``self.out_proj`` (and its LoRA hook + autograd graph) fires on
    EVERY forward/scoring/sampling path while matching merged weights to FP32 precision.
    """
    had_own = "forward" in mha.__dict__
    prev_val = mha.__dict__.get("forward", None)
    orig_forward = mha.forward

    def _mha_forward_hooked(
        self_mha: nn.MultiheadAttention,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        key_padding_mask: torch.Tensor | None = None,
        need_weights: bool = True,
        attn_mask: torch.Tensor | None = None,
        average_attn_weights: bool = True,
        is_causal: bool = False,
    ):
        if not hasattr(self_mha.out_proj, "lora_ad") and len(self_mha.out_proj._forward_hooks) == 0:
            return orig_forward(
                query,
                key,
                value,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
            )

        is_batched = query.dim() == 3
        if (
            is_batched
            and self_mha._qkv_same_embed_dim
            and query is key
            and key is value
            and not need_weights
            and key_padding_mask is None
            and self_mha.bias_k is None
            and self_mha.bias_v is None
            and not self_mha.add_zero_attn
            and self_mha.in_proj_weight is not None
            and not (query.is_nested or key.is_nested or value.is_nested)
        ):
            x = query if self_mha.batch_first else query.transpose(0, 1)
            bsz, seq_len, d_model = x.shape
            n_heads = self_mha.num_heads
            head_dim = d_model // n_heads
            qkv = F.linear(x, self_mha.in_proj_weight, self_mha.in_proj_bias)
            q, k, v = qkv.view(bsz, seq_len, 3, n_heads, head_dim).unbind(dim=2)
            q = q.transpose(1, 2)
            k = k.transpose(1, 2)
            v = v.transpose(1, 2)
            dropout_p = float(self_mha.dropout) if self_mha.training else 0.0
            if is_causal:
                sdpa_mask = None
                use_causal = True
            elif attn_mask is not None:
                if attn_mask.dtype == torch.bool:
                    sdpa_mask = torch.zeros_like(attn_mask, dtype=q.dtype).masked_fill(attn_mask, float("-inf"))
                else:
                    sdpa_mask = attn_mask.to(dtype=q.dtype)
                if sdpa_mask.dim() == 3:
                    sdpa_mask = sdpa_mask.view(bsz, n_heads, seq_len, seq_len)
                use_causal = False
            else:
                sdpa_mask = None
                use_causal = False
            a = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=sdpa_mask,
                dropout_p=dropout_p,
                is_causal=use_causal,
            )
            a_cat = a.transpose(1, 2).reshape(bsz, seq_len, d_model)
            out = self_mha.out_proj(a_cat)
            if not self_mha.batch_first:
                out = out.transpose(0, 1)
            return out, None

        # General fallback (need_weights=True, cross-attention, key_padding_mask, separate QKV, 2D unbatched):
        # pass identity out_proj_weight into F.multi_head_attention_forward, then invoke self.out_proj as a module!
        q_t, k_t, v_t = query, key, value
        if self_mha.batch_first and is_batched:
            if k_t is v_t:
                if q_t is k_t:
                    q_t = k_t = v_t = q_t.transpose(1, 0)
                else:
                    q_t, k_t = (x.transpose(1, 0) for x in (q_t, k_t))
                    v_t = k_t
            else:
                q_t, k_t, v_t = (x.transpose(1, 0) for x in (q_t, k_t, v_t))
        eye_w = torch.eye(self_mha.embed_dim, dtype=q_t.dtype, device=q_t.device)
        if not self_mha._qkv_same_embed_dim:
            attn_out, attn_weights = F.multi_head_attention_forward(
                q_t,
                k_t,
                v_t,
                self_mha.embed_dim,
                self_mha.num_heads,
                self_mha.in_proj_weight,
                self_mha.in_proj_bias,
                self_mha.bias_k,
                self_mha.bias_v,
                self_mha.add_zero_attn,
                self_mha.dropout,
                eye_w,
                None,
                training=self_mha.training,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                use_separate_proj_weight=True,
                q_proj_weight=self_mha.q_proj_weight,
                k_proj_weight=self_mha.k_proj_weight,
                v_proj_weight=self_mha.v_proj_weight,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
            )
        else:
            attn_out, attn_weights = F.multi_head_attention_forward(
                q_t,
                k_t,
                v_t,
                self_mha.embed_dim,
                self_mha.num_heads,
                self_mha.in_proj_weight,
                self_mha.in_proj_bias,
                self_mha.bias_k,
                self_mha.bias_v,
                self_mha.add_zero_attn,
                self_mha.dropout,
                eye_w,
                None,
                training=self_mha.training,
                key_padding_mask=key_padding_mask,
                need_weights=need_weights,
                attn_mask=attn_mask,
                average_attn_weights=average_attn_weights,
                is_causal=is_causal,
            )
        if self_mha.batch_first and is_batched:
            attn_out = attn_out.transpose(1, 0)
        attn_out = self_mha.out_proj(attn_out)
        return attn_out, attn_weights

    mha.forward = MethodType(_mha_forward_hooked, mha)
    return _RestoreMethodHandle(mha, "forward", had_own, prev_val)


def _wrap_c2f52_for_lora(c2f_mod: nn.Module) -> _RestoreMethodHandle:
    """Defense-in-depth wrapper guaranteeing ``c2f52``-style ``C2FHead._path_logp`` calls ``self.mlp[0]`` as a module.

    Stock ``c2f52.C2FHead._path_logp`` calls ``F.linear(g, lin0.weight[:, :ctx])`` directly, bypassing
    both ``RMSInLinear`` and any LoRA forward hook on ``mlp.0``. Routing through ``self.mlp(cat(feats))``
    whenever ``mlp[0]`` has a LoRA adapter guarantees exact hook-vs-merged parity for ``xi_head``, ``q_head``,
    and ``xs_head`` even if ``k_fast._install_rms_aware_c2f52`` was not installed.
    """
    had_own = "_path_logp" in c2f_mod.__dict__
    prev_val = c2f_mod.__dict__.get("_path_logp", None)
    orig_path_logp = c2f_mod._path_logp

    def _path_logp_hooked(self_h: Any, g: torch.Tensor, j: torch.Tensor, ulo: torch.Tensor, uhi: torch.Tensor):
        lin0 = self_h.mlp[0]
        if not hasattr(lin0, "lora_ad") and len(lin0._forward_hooks) == 0:
            return orig_path_logp(g, j, ulo, uhi)
        p_len = len(j)
        feats, masks, digits, offs = [], [], [], []
        k_idx = torch.arange(self_h.K, device=j.device)
        for level in range(self_h.D):
            parent = j // (self_h.K ** (self_h.D - level))
            digits.append((j // (self_h.K ** (self_h.D - 1 - level))) % self_h.K)
            feats.append(self_h._features(g, ulo, uhi, parent, level))
            span = self_h.K ** (self_h.D - 1 - level)
            start = (parent[:, None] * self_h.K + k_idx[None]) * span
            e0, e1 = self_h.edge(start), self_h.edge(start + span)
            mm = torch.minimum(e1, uhi[:, None]) - torch.maximum(e0, ulo[:, None])
            masks.append(mm > 0)
            offs.append(torch.log(torch.where(mm > 0, mm, torch.ones_like(mm)) / (e1 - e0)))
        logits = self_h.mlp(torch.cat(feats, 0)).view(self_h.D, p_len, self_h.K)
        mask = torch.stack(masks, 0)
        if self_h.overlap_offset:
            logits = logits + torch.stack(offs, 0).to(logits.dtype)
        lsm = torch.log_softmax(logits.masked_fill(~mask, -1e9), -1)
        d = torch.stack(digits, 0)
        lp = lsm.gather(-1, d[..., None])[..., 0].double().sum(0)
        return lp, mask.gather(-1, d[..., None])[..., 0].all(0)

    c2f_mod._path_logp = MethodType(_path_logp_hooked, c2f_mod)
    return _RestoreMethodHandle(c2f_mod, "_path_logp", had_own, prev_val)


def inject_rms_fixed_lora(
    root_module: nn.Module,
    *,
    rank: int = 8,
    alpha: float = 8.0,
    min_dim: int = 32,
    lora_profile: str | None = None,
    exclude_substrings: Sequence[str] | None = None,
    exclude_rate_head: bool = False,
    target_layers: Sequence[str] | None = None,
    rms_fix: bool | None = None,
) -> tuple[list[nn.Parameter], list[Any], list[str]]:
    """Attach RMSInLinear-aware LoRA hooks to eligible ``nn.Linear`` layers inside ``root_module``.

    Defaults to ``LORA_PROFILE_DEFAULT`` (``expanded_v2``: excludes ``zp_map``, ``zp_inj``, enabling
    ``out_proj``, ``xi_head``, and ``q_head``). Automatically wraps any parent ``nn.MultiheadAttention``
    whose ``out_proj`` receives LoRA and any ``c2f52``-style ``C2FHead`` whose ``mlp.0`` receives LoRA
    so NO eager/scoring/sampling forward path can silently bypass the forward hook.
    """
    hook_fn = lora_hook_fixed if current_rms_fix_enabled(rms_fix) else lora_hook_legacy
    if target_layers is not None:
        target_layers, _, _ = filter_stripped_v01_lora_for_module(root_module, target_layers, None)
    target_set = None if target_layers is None else set(str(n) for n in target_layers)
    excl = (
        ()
        if target_set is not None
        else resolve_lora_exclude_substrings(
            lora_profile,
            exclude_substrings=exclude_substrings,
            exclude_rate_head=exclude_rate_head,
        )
    )

    params: list[nn.Parameter] = []
    handles: list[Any] = []
    names: list[str] = []
    named_mods = dict(root_module.named_modules())

    for name, mod in named_mods.items():
        if not isinstance(mod, nn.Linear):
            continue
        if target_set is not None:
            if name not in target_set:
                continue
        else:
            if any(ex in name for ex in excl):
                continue
            if min(mod.in_features, mod.out_features) < min_dim:
                continue
        ad = RMSFixedLoRAAdapter(
            mod.in_features,
            mod.out_features,
            rank=rank,
            alpha=alpha,
            device=mod.weight.device,
            dtype=mod.weight.dtype,
        )
        mod.add_module("lora_ad", ad)
        h = mod.register_forward_hook(hook_fn)
        params.extend([ad.A, ad.B])
        handles.append(h)
        names.append(name)

    if target_set is not None:
        missing = sorted(target_set - set(names))
        if missing:
            for h in handles:
                h.remove()
            for nm in names:
                mod = named_mods[nm]
                if hasattr(mod, "lora_ad"):
                    delattr(mod, "lora_ad")
            raise RuntimeError(
                f"LoRA target_layers not found (or not nn.Linear) in {type(root_module).__name__}: {missing}"
            )

    # Guarantee zero silent F.linear bypasses on nn.MultiheadAttention.out_proj and c2f52 C2FHead.mlp.0!
    for _, mod in named_mods.items():
        if isinstance(mod, nn.MultiheadAttention) and hasattr(mod.out_proj, "lora_ad"):
            handles.append(_wrap_mha_for_lora_out_proj(mod))
        elif (
            hasattr(mod, "_path_logp")
            and hasattr(mod, "_features_rest")
            and hasattr(mod, "_features")
            and hasattr(mod, "mlp")
            and isinstance(mod.mlp, nn.Sequential)
            and len(mod.mlp) > 0
            and hasattr(mod.mlp[0], "lora_ad")
        ):
            handles.append(_wrap_c2f52_for_lora(mod))

    return params, handles, names


def merge_and_strip_lora(root_module: nn.Module, handles: Sequence[Any]) -> None:
    """Fold RMS-fixed LoRA deltas into base linear weights in float64 and remove all hooks/wrappers/adapters."""
    for h in handles:
        h.remove()
    for _, mod in root_module.named_modules():
        if hasattr(mod, "lora_ad"):
            ad = mod.lora_ad
            with torch.no_grad():
                delta = (ad.B.detach().double() @ ad.A.detach().double() * float(ad.scale)).to(mod.weight.dtype)
                mod.weight.data.add_(delta)
            delattr(mod, "lora_ad")


def lora_state_dict(root_module: nn.Module) -> dict[str, torch.Tensor]:
    """Extract CPU copies of all ``*.lora_ad.*`` adapter tensors from ``root_module``."""
    return {k: v.detach().cpu().clone() for k, v in root_module.state_dict().items() if ".lora_ad." in k}


def load_lora_state_dict(
    root_module: nn.Module,
    sd: Mapping[str, torch.Tensor],
    *,
    strict: bool = False,
    expected_layers: Sequence[str] | None = None,
) -> None:
    """Load saved ``*.lora_ad.*`` adapter tensors into an already-injected ``root_module``."""
    expected_layers, sd, _ = filter_stripped_v01_lora_for_module(root_module, expected_layers, sd)
    own = root_module.state_dict()
    sd_keys = set(sd.keys())
    if strict:
        if expected_layers is not None:
            expected_keys = {f"{nm}.lora_ad.{ab}" for nm in expected_layers for ab in ("A", "B")}
            missing_in_model = sorted(expected_keys - set(own.keys()))
            missing = sorted(expected_keys - sd_keys)
            unexpected = sorted(sd_keys - expected_keys)
            if missing_in_model or missing or unexpected:
                raise RuntimeError(
                    f"LoRA state_dict key mismatch on {type(root_module).__name__}: "
                    f"missing_in_model={missing_in_model}, missing={missing}, unexpected={unexpected}"
                )
        else:
            own_lora_keys = {k for k in own if ".lora_ad." in k}
            missing = sorted(own_lora_keys - sd_keys)
            unexpected = sorted(sd_keys - own_lora_keys)
            if missing or unexpected:
                raise RuntimeError(
                    f"LoRA state_dict key mismatch on {type(root_module).__name__}: "
                    f"missing={missing}, unexpected={unexpected}"
                )
    for k, v in sd.items():
        if k in own:
            own[k].copy_(v.to(own[k].device, own[k].dtype))


def _layers_from_lora_sd(sd: Mapping[str, torch.Tensor] | None) -> list[str]:
    if not sd:
        return []
    out: list[str] = []
    seen: set[str] = set()
    for k in sd.keys():
        if k.endswith(".lora_ad.A"):
            layer = k[: -len(".lora_ad.A")]
            if layer not in seen:
                seen.add(layer)
                out.append(layer)
    return out


def _is_zero_b_zmap_alias(layer_name: str, sd: Mapping[str, torch.Tensor] | None) -> bool:
    """Return True iff ``layer_name`` is a ``zp_map``/``label_map`` alias with identically zero ``B`` (exact no-op)."""
    if not sd or ("zp_map" not in layer_name and "label_map" not in layer_name):
        return False
    b_key = f"{layer_name}.lora_ad.B"
    if b_key not in sd:
        return False
    b_t = sd[b_key]
    return bool(torch.isfinite(b_t).all().item()) and float(b_t.detach().abs().max().item()) == 0.0


def _strip_lora_layers_from_sd(
    sd: Mapping[str, torch.Tensor] | None,
    drop_layers: Sequence[str],
) -> dict[str, torch.Tensor]:
    if not sd:
        return {}
    if not drop_layers:
        return dict(sd)
    drop_prefixes = tuple(f"{nm}.lora_ad." for nm in drop_layers)
    return {k: v for k, v in sd.items() if not k.startswith(drop_prefixes)}



STRIPPED_V01_LORA_PREFIXES: tuple[str, ...] = (
    "pair_in_cl",
    "pair_in_tr",
    "ptr_tr",
    "tr_e",
    "tr_o",
    "tr_bit",
    "zp_map",
    "label_map",
)


def is_stripped_v01_lora_layer(layer_name: str) -> bool:
    """Return True if ``layer_name`` belongs to a dead ``O65B`` or triplicated ``ZMap`` submodule removed in v0.1."""
    head = str(layer_name).split(".", 1)[0]
    return head in STRIPPED_V01_LORA_PREFIXES or ".zp_map" in layer_name or ".label_map" in layer_name


def filter_stripped_v01_lora_for_module(
    root_module: nn.Module,
    target_layers: Sequence[str] | None,
    sd: Mapping[str, torch.Tensor] | None = None,
) -> tuple[list[str] | None, dict[str, torch.Tensor], list[str]]:
    """Filter legacy ``O65B`` / ``ZMap`` LoRA layer names absent from a stripped v0.1 ``root_module``."""
    present_mods = set(dict(root_module.named_modules()).keys())
    dropped: list[str] = []

    def _layer_exists(nm: str) -> bool:
        if nm in present_mods:
            return True
        if nm.endswith(".out_proj") and nm[: -len(".out_proj")] in present_mods:
            return True
        return False

    new_targets: list[str] | None
    if target_layers is None:
        new_targets = None
    else:
        new_targets = []
        for nm in target_layers:
            if _layer_exists(nm):
                new_targets.append(str(nm))
            elif is_stripped_v01_lora_layer(nm):
                dropped.append(str(nm))
            else:
                new_targets.append(str(nm))

    if sd:
        for nm in _layers_from_lora_sd(sd):
            if (not _layer_exists(nm)) and is_stripped_v01_lora_layer(nm) and nm not in dropped:
                dropped.append(nm)
    filtered_sd = _strip_lora_layers_from_sd(sd, dropped)
    return new_targets, filtered_sd, dropped


def resolve_lora_checkpoint_spec(
    meta: Mapping[str, Any] | None,
    sd: Mapping[str, torch.Tensor] | None,
    *,
    module_key: str,
) -> dict[str, Any]:
    """Resolve exact ``target_layers``, ``filtered_sd``, and ``exclude_substrings`` for loading a saved LoRA checkpoint.

    Honors saved ``meta["{c,k}_lora_layers"]``, ``meta["{c,k}_lora_exclude_substrings"]``,
    ``meta["lora_exclude_substrings"]``, and ``meta["lora_profile"]`` while maintaining 100%
    backwards-compatible loading for legacy unstamped ``standard_v1`` Track 1 / Track 2 checkpoints
    (including pre-rate_head checkpoints and legacy checkpoints with zero-``B`` shared
    ``c.label_map`` / ``k.zp_map`` alias keys). Any non-zero ``B`` or non-``zp_map``/``label_map``
    metadata-vs-state_dict discrepancy still raises ``RuntimeError``.
    """
    m = meta or {}
    layers_key = f"{module_key}_lora_layers"
    excl_mod_key = f"{module_key}_lora_exclude_substrings"
    sd_layers = _layers_from_lora_sd(sd)

    meta_layers_raw = m.get(layers_key)
    meta_layers = None if meta_layers_raw is None else [str(x) for x in meta_layers_raw]
    dropped_zero_aliases: list[str] = []

    if meta_layers is not None and len(meta_layers) > 0:
        if sd_layers and set(meta_layers) != set(sd_layers):
            meta_only = sorted(set(meta_layers) - set(sd_layers))
            sd_only = sorted(set(sd_layers) - set(meta_layers))
            zero_sd_only = [nm for nm in sd_only if _is_zero_b_zmap_alias(nm, sd)]
            bad_sd_only = [nm for nm in sd_only if nm not in zero_sd_only]
            if meta_only or bad_sd_only:
                raise RuntimeError(
                    f"Checkpoint metadata {layers_key} ({len(meta_layers)} layers) disagrees with "
                    f"state_dict adapter keys ({len(sd_layers)} layers): "
                    f"meta_only={meta_only}, sd_only={sd_only}"
                )
            warnings.warn(
                f"Ignoring zero-B aliased zmap LoRA keys in {module_key}_lora state_dict "
                f"(not in {layers_key}): {zero_sd_only}",
                RuntimeWarning,
                stacklevel=2,
            )
            dropped_zero_aliases.extend(zero_sd_only)

        zero_in_meta = [nm for nm in meta_layers if _is_zero_b_zmap_alias(nm, sd)]
        if zero_in_meta:
            warnings.warn(
                f"Stripping zero-B aliased zmap LoRA layers from {module_key}_lora ({layers_key}): "
                f"{zero_in_meta}",
                RuntimeWarning,
                stacklevel=2,
            )
            for nm in zero_in_meta:
                if nm not in dropped_zero_aliases:
                    dropped_zero_aliases.append(nm)
            drop_set = set(zero_in_meta)
            target_layers: list[str] | None = [nm for nm in meta_layers if nm not in drop_set]
        else:
            target_layers = meta_layers
    elif sd_layers:
        zero_in_sd = [nm for nm in sd_layers if _is_zero_b_zmap_alias(nm, sd)]
        if zero_in_sd:
            warnings.warn(
                f"Stripping zero-B aliased zmap LoRA layers from unstamped {module_key}_lora: {zero_in_sd}",
                RuntimeWarning,
                stacklevel=2,
            )
            dropped_zero_aliases.extend(zero_in_sd)
            drop_set = set(zero_in_sd)
            target_layers = [nm for nm in sd_layers if nm not in drop_set]
        else:
            target_layers = sd_layers
    elif meta_layers is not None:
        # Explicitly empty list (no LoRA adapters on this module)
        target_layers = []
    else:
        target_layers = None

    filtered_sd = _strip_lora_layers_from_sd(sd, dropped_zero_aliases)

    has_rate_lora = any("rate_head." in k for k in filtered_sd.keys())
    if excl_mod_key in m and m[excl_mod_key] is not None:
        excl = tuple(str(s) for s in m[excl_mod_key])
    elif "lora_exclude_substrings" in m and m["lora_exclude_substrings"] is not None:
        excl = tuple(str(s) for s in m["lora_exclude_substrings"])
    elif "lora_profile" in m and m["lora_profile"] is not None:
        excl = resolve_lora_exclude_substrings(str(m["lora_profile"]))
    else:
        # Legacy Track 1 / Track 2 checkpoint without explicit lora_profile stamp -> standard_v1!
        excl = LORA_EXCLUDE_STANDARD_V1
    if module_key == "c" and not has_rate_lora and "rate_head" not in excl:
        excl = excl + ("rate_head",)

    inferred_profile = str(m.get("lora_profile") or "")
    if not inferred_profile:
        probe_layers = target_layers or []
        if any(("out_proj" in nm or "xi_head" in nm or "q_head" in nm) for nm in probe_layers):
            inferred_profile = "expanded_v2"
        else:
            inferred_profile = "standard_v1"

    return {
        "lora_profile": inferred_profile,
        "target_layers": target_layers,
        "exclude_substrings": excl,
        "filtered_sd": filtered_sd,
        "dropped_zero_aliases": dropped_zero_aliases,
    }


def load_lora_checkpoint_into_models(
    c_model: nn.Module,
    k_model: nn.Module,
    ckpt_payload: Mapping[str, Any],
    *,
    which: str = "ema",
    merge: bool = True,
    strict_rms_fix: bool = False,
) -> dict[str, Any]:
    """Load (and optionally merge) a saved Track 1 / Track 2 / Track 4 LoRA checkpoint into ``(c_model, k_model)``.

    Automatically honors ``meta["lora_profile"]``, ``meta["lora_exclude_substrings"]``,
    ``meta["c_lora_layers"]``, and ``meta["k_lora_layers"]`` for seamless backwards compatibility
    between legacy ``standard_v1`` and Track 4 ``expanded_v2`` checkpoints, safely stripping
    zero-``B`` shared ``c.label_map`` / ``k.zp_map`` alias artifacts without double-merging.
    """
    meta = ckpt_payload.get("meta") or {}
    check_lora_rms_fix_compatibility(meta, strict=strict_rms_fix)
    rank = int(meta["lora_rank"])
    alpha = float(meta["lora_alpha"])
    branch = ckpt_payload[which]
    c_sd = branch.get("c_lora") or {}
    k_sd = branch.get("k_lora") or {}

    c_spec = resolve_lora_checkpoint_spec(meta, c_sd, module_key="c")
    k_spec = resolve_lora_checkpoint_spec(meta, k_sd, module_key="k")
    c_tl, c_fsd, c_drop_v01 = filter_stripped_v01_lora_for_module(
        c_model, c_spec["target_layers"], c_spec["filtered_sd"]
    )
    k_tl, k_fsd, k_drop_v01 = filter_stripped_v01_lora_for_module(
        k_model, k_spec["target_layers"], k_spec["filtered_sd"]
    )
    c_spec["target_layers"], c_spec["filtered_sd"] = c_tl, c_fsd
    k_spec["target_layers"], k_spec["filtered_sd"] = k_tl, k_fsd
    c_spec["dropped_stripped_v01"] = c_drop_v01
    k_spec["dropped_stripped_v01"] = k_drop_v01

    _, c_h, c_names = inject_rms_fixed_lora(
        c_model,
        rank=rank,
        alpha=alpha,
        target_layers=c_spec["target_layers"],
        exclude_substrings=(None if c_spec["target_layers"] is not None else c_spec["exclude_substrings"]),
    )
    load_lora_state_dict(
        c_model,
        c_spec["filtered_sd"],
        strict=True,
        expected_layers=(c_spec["target_layers"] if c_spec["target_layers"] is not None else c_names),
    )
    if merge:
        merge_and_strip_lora(c_model, c_h)
        c_h = []

    _, k_h, k_names = inject_rms_fixed_lora(
        k_model,
        rank=rank,
        alpha=alpha,
        target_layers=k_spec["target_layers"],
        exclude_substrings=(None if k_spec["target_layers"] is not None else k_spec["exclude_substrings"]),
    )
    load_lora_state_dict(
        k_model,
        k_spec["filtered_sd"],
        strict=True,
        expected_layers=(k_spec["target_layers"] if k_spec["target_layers"] is not None else k_names),
    )
    if merge:
        merge_and_strip_lora(k_model, k_h)
        k_h = []

    return {
        "lora_profile": str(meta.get("lora_profile") or c_spec["lora_profile"]),
        "lora_rank": rank,
        "lora_alpha": alpha,
        "c_lora_layers": c_names,
        "k_lora_layers": k_names,
        "c_dropped_zero_aliases": c_spec["dropped_zero_aliases"],
        "k_dropped_zero_aliases": k_spec["dropped_zero_aliases"],
        "c_dropped_stripped_v01": c_spec.get("dropped_stripped_v01", []),
        "k_dropped_stripped_v01": k_spec.get("dropped_stripped_v01", []),
        "c_handles": c_h,
        "k_handles": k_h,
        "merged": bool(merge),
    }
