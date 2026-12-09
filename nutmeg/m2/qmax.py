"""Configurable subsystem/pair mass-excess grid ceiling (QMAX) for M2 multi-channel K91.

Legacy `<9 GeV` K91 modules (`geom29.py`, `geom91.py`, `pret31.py`, `pret51.py`, `pret59.py`,
`pret61.py`) hardcode ``geom29.QMAX = 10.0`` GeV (and ``geom29.U_Q = asinh(QMAX / S_GRID)``)
for pair/composite excess C2F heads (`q_head`, `qout_head`, `t_head`, `xs_head`). At higher
neutrino energies (`E_nu in [10, 50)` GeV), hadronic subsystem mass excess `kapa` frequently
exceeds `10.0 GeV`, clipping `cwin = (kapa > 0) & (kapa < QMAX)` and clamping `Qhi` to `10.0`.

Because `C2FHead` grid coordinates depend on `xi_max = QMAX` and `U_Q = asinh(QMAX / S_GRID)`,
`qmax` is strictly part of the model/checkpoint contract:
  - Legacy checkpoints without `contract["qmax"]` resolve to `DEFAULT_QMAX = 10.0` (100%
    bit-identical backward compatibility; `install_k_qmax(10.0)` restores stock constants).
  - New high-energy (`e_hi > 10 GeV`) runs from scratch can configure `qmax` (e.g. `50.0` or
    `resolve_qmax(..., default=recommended_qmax_for_e_hi(e_hi))`) BEFORE `build_model()`, so
    every `C2FHead` (`q_head`, `qout_head`, `t_head`, `xs_head`), `geom29.{QMAX, U_Q}`, and
    `geom91.QMAX` are constructed consistently without mutating frozen reference code trees.
"""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

DEFAULT_QMAX: float = 10.0
MIN_QMAX: float = 10.0
MAX_QMAX: float = 200.0
DEFAULT_S_GRID: float = 1e-3

_QMAX_HEAD_ATTRS: tuple[str, ...] = ("xi_head", "q_head", "qout_head", "t_head", "xs_head")


def validate_qmax(qmax: float) -> float:
    """Validate and return finite ``qmax`` in ``[MIN_QMAX, MAX_QMAX]`` GeV."""
    val = float(qmax)
    if not (math.isfinite(val) and MIN_QMAX - 1e-12 <= val <= MAX_QMAX + 1e-12):
        raise ValueError(
            f"Unsupported qmax={qmax!r} GeV; expected finite value in [{MIN_QMAX:g}, {MAX_QMAX:g}] GeV"
        )
    return val


def recommended_qmax_for_e_hi(e_hi: float) -> float:
    """Return recommended `QMAX` ceiling for an energy support upper bound `e_hi` GeV."""
    eh = float(e_hi)
    if not math.isfinite(eh) or eh <= MIN_QMAX:
        return DEFAULT_QMAX
    return validate_qmax(min(MAX_QMAX, math.ceil(eh)))


def resolve_qmax(
    mapping: Mapping[str, Any] | None,
    *,
    default: float = DEFAULT_QMAX,
) -> float:
    """Resolve ``qmax`` from a checkpoint contract, plan, or registry dict (default 10.0 GeV)."""
    if not isinstance(mapping, Mapping):
        return validate_qmax(default)
    val = mapping.get("qmax")
    if val is None:
        return validate_qmax(default)
    return validate_qmax(float(val))


def parse_qmax_arg(raw: str | float | None, *, e_hi: float, has_warm_or_resume: bool = False) -> float:
    """Resolve CLI ``--qmax`` (`auto` or float GeV).

    - Explicit numeric value: validated directly.
    - ``None`` or ``"default"``: ``DEFAULT_QMAX`` (10.0 GeV) when warm-starting/resuming a legacy
      checkpoint, or ``recommended_qmax_for_e_hi(e_hi)`` only when explicitly ``"auto"``.
    - ``"auto"``: ``recommended_qmax_for_e_hi(e_hi)`` for fresh scratch runs; fails closed if
      paired with a legacy ``qmax=10.0`` warm-start/resume checkpoint (see
      ``assert_qmax_checkpoint_compatible``).
    """
    if raw is None:
        return DEFAULT_QMAX
    if isinstance(raw, str):
        s = raw.strip().lower()
        if not s or s == "default":
            return DEFAULT_QMAX
        if s == "auto":
            return DEFAULT_QMAX if has_warm_or_resume else recommended_qmax_for_e_hi(e_hi)
        return validate_qmax(float(s))
    return validate_qmax(float(raw))


def assert_qmax_checkpoint_compatible(
    requested_qmax: float,
    ckpt_contract: Mapping[str, Any] | None,
    *,
    context: str = "checkpoint",
) -> float:
    """Fail closed if a checkpoint's ``qmax`` differs from ``requested_qmax``."""
    req = validate_qmax(requested_qmax)
    ckpt_qmax = resolve_qmax(ckpt_contract, default=DEFAULT_QMAX)
    if abs(req - ckpt_qmax) > 1e-6:
        raise ValueError(
            f"Incompatible K91 QMAX for {context}: requested qmax={req:g} GeV, "
            f"but checkpoint was trained with qmax={ckpt_qmax:g} GeV. "
            "C2F mass/excess heads (xi_head, q_head, xs_head, qout_head, t_head) depend on "
            "u1 = asinh(QMAX / S_GRID); match the checkpoint's qmax or train from scratch."
        )
    return req


def install_k_qmax(qmax: float) -> dict[str, float]:
    """Install ``QMAX`` and ``U_Q`` in process-local K91 geometry modules without editing reference trees.

    Must be called BEFORE ``build_model()`` so every `C2FHead(..., xi_max=G.QMAX)` inherits the
    exact same `qmax` ceiling. Updates `geom29.{QMAX, U_Q}` and (if importable) `geom91.QMAX`.
    """
    val = validate_qmax(qmax)
    u_q = math.asinh(val / DEFAULT_S_GRID)

    try:
        import geom29 as G  # type: ignore[import-not-found]
    except ImportError:
        return dict(qmax=val, s_grid=DEFAULT_S_GRID, u_q=u_q, patched_geom29=0.0, patched_geom91=0.0)

    s_grid = float(getattr(G, "S_GRID", DEFAULT_S_GRID))
    u_q = math.asinh(val / s_grid)
    G.QMAX = val
    G.U_Q = u_q

    patched_geom91 = 0.0
    try:
        import geom91  # type: ignore[import-not-found]

        geom91.QMAX = val
        patched_geom91 = 1.0
    except ImportError:
        pass

    return dict(qmax=val, s_grid=s_grid, u_q=u_q, patched_geom29=1.0, patched_geom91=patched_geom91)


def patch_k_model_qmax_heads(model: Any, qmax: float) -> dict[str, float]:
    """Ensure every attached C2F mass/excess head (including ``xi_head``) uses upper bound ``qmax``.

    Reference ``pret31.PRET`` passes ``G.QMAX`` to ``q_head``/``xs_head``/``qout_head``, while
    hardcoding ``xi_head = C2FHead(..., xi_min=-40.0, xi_max=10.0)``. Updating ``u1 = asinh(qmax / s)``
    and ``du = (u1 - u0) / N`` right after ``build_model()`` (and before ``torch.compile``) keeps
    frozen reference trees untouched and leaves ``qmax == 10.0`` bit-identical.
    """
    val = validate_qmax(qmax)
    patched: dict[str, float] = {}
    for attr in _QMAX_HEAD_ATTRS:
        head = getattr(model, attr, None)
        if head is None:
            continue
        if not (hasattr(head, "u0") and hasattr(head, "u1") and hasattr(head, "s") and hasattr(head, "N")):
            continue
        s_grid = float(head.s)
        cur_max = s_grid * math.sinh(float(head.u1))
        if abs(cur_max - val) > max(1e-4, 1e-6 * val):
            new_u1 = math.asinh(val / s_grid)
            head.u1 = new_u1
            head.du = (new_u1 - float(head.u0)) / float(int(head.N))
            if hasattr(head, "xi_max"):
                head.xi_max = val
        patched[attr] = s_grid * math.sinh(float(head.u1))
    return patched


def verify_k_model_qmax(model: Any, qmax: float) -> dict[str, float]:
    """Verify every attached C2F excess head on ``model`` matches ``qmax`` and record ``model._qmax``."""
    val = validate_qmax(qmax)
    checked: dict[str, float] = {}
    for attr in _QMAX_HEAD_ATTRS:
        head = getattr(model, attr, None)
        if head is None:
            continue
        xi_max = getattr(head, "xi_max", None)
        if xi_max is not None:
            xi_max_f = float(xi_max)
        elif hasattr(head, "u1") and hasattr(head, "s"):
            xi_max_f = float(head.s) * math.sinh(float(head.u1))
        else:
            continue
        if abs(xi_max_f - val) > max(1e-4, 1e-6 * val):
            raise ValueError(
                f"K91 model.{attr} upper bound={xi_max_f:g} disagrees with requested qmax={val:g} GeV. "
                "Call install_k_qmax(qmax) before build_model()."
            )
        checked[attr] = xi_max_f
    model._qmax = val
    return checked
