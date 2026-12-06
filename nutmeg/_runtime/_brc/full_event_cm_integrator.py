"""Mask-aware projected RK4 step doubling for full-event sampling only."""

from __future__ import annotations

import math

import torch

def safe_normalize_s2(v: torch.Tensor, eps: float = 1.0e-12) -> torch.Tensor:
    """Normalize 3-vectors onto the unit sphere S^2."""
    return v / v.norm(dim=-1, keepdim=True).clamp_min(eps)


def resolve_solver(value):
    value = {"adaptive": "rk4_adaptive", "rk4-adaptive": "rk4_adaptive"}.get(value, value)
    if value not in {"heun", "rk4", "rk4_adaptive"}:
        raise ValueError("full-event solver must be heun, rk4 or rk4_adaptive")
    return value


def projected_rk4(
    field,
    initial,
    masks,
    *,
    sphere_keys=(),
    steps=1,
    adaptive_config=None,
    adaptive=True,
    telemetry=None,
    stage="full_event_cm",
):
    """Integrate t=0..1; each event has its own accepted time and step size.

    Coarse/fine errors use Richardson division by15, Euclidean relative scales
    and geodesic angular error for spheres. A tolerance violation at the minimum
    step is an error, never a silently accepted endpoint.
    """
    if steps < 1:
        raise ValueError("positive integration steps required")
    state = {k: v.clone() for k, v in initial.items()}
    like = next(iter(state.values()))
    B = len(like)
    cfg = dict(adaptive_config or {})
    base_dt = 1 / steps
    values = {
        k: float(cfg.get(k, default))
        for k, default in dict(
            rtol=5e-5,
            atol=5e-6,
            min_dt=1 / 4096,
            max_dt=base_dt,
            initial_dt=base_dt,
            safety=0.9,
            min_factor=0.2,
            max_factor=2.0,
        ).items()
    }
    if (
        any(not math.isfinite(v) or v <= 0 for k, v in values.items() if k != "atol")
        or not math.isfinite(values["atol"])
        or values["atol"] < 0
    ):
        raise ValueError("invalid full-event adaptive tolerance or step configuration")
    rtol, atol = values["rtol"], values["atol"]
    min_dt, max_dt = values["min_dt"], values["max_dt"]
    if not (min_dt <= max_dt <= 1 and min_dt <= values["initial_dt"] <= max_dt):
        raise ValueError("require min_dt <= initial_dt <= max_dt <=1")
    if not (0 < values["safety"] <= 1 and 0 < values["min_factor"] <= 1 <= values["max_factor"]):
        raise ValueError("invalid adaptive controller factors")
    maximum = int(cfg.get("max_substeps", 4096))
    if maximum < 1:
        raise ValueError("max_substeps must be positive")
    sphere_keys = set(sphere_keys)

    def broadcast(v, x):
        return v.reshape(B, *([1] * (x.ndim - 1)))

    def project(s):
        result = {}
        for k, x in s.items():
            mask = masks[k]
            if k in sphere_keys:
                if not bool(torch.isfinite(x.masked_fill(~mask[..., None], 0)).all()):
                    raise RuntimeError(f"nonfinite full-event {stage} sphere integration stage")
                x = safe_normalize_s2(x)
                result[k] = torch.where(mask[..., None], x, initial[k])
            else:
                result[k] = torch.where(mask, x, initial[k])
        return result

    def evaluate(s, t):
        value = field(project(s), t)
        return {
            k: v.masked_fill(~(masks[k][..., None] if k in sphere_keys else masks[k]), 0)
            for k, v in value.items()
        }

    def rk4(s, t, dt, first=None):
        k1 = evaluate(s, t) if first is None else first
        k2 = evaluate({k: v + 0.5 * broadcast(dt, v) * k1[k] for k, v in s.items()}, t + 0.5 * dt)
        k3 = evaluate({k: v + 0.5 * broadcast(dt, v) * k2[k] for k, v in s.items()}, t + 0.5 * dt)
        k4 = evaluate({k: v + broadcast(dt, v) * k3[k] for k, v in s.items()}, t + dt)
        return project(
            {
                k: v + broadcast(dt, v) * (k1[k] + 2 * k2[k] + 2 * k3[k] + k4[k]) / 6
                for k, v in s.items()
            }
        )

    def maximum_error(coarse, fine):
        errors = []
        for k in state:
            if coarse[k].numel() == 0:
                errors.append(like.new_zeros(B))
                continue
            if k in sphere_keys:
                # Chord distance is well conditioned near coincident directions.
                chord = (fine[k] - coarse[k]).norm(dim=-1)
                delta = 2 * torch.asin((chord / 2).clamp(max=1)) / 15
                error = delta / (atol + rtol)
            else:
                scale = atol + rtol * torch.maximum(coarse[k].abs(), fine[k].abs())
                error = ((fine[k] - coarse[k]).abs() / 15) / scale.clamp_min(
                    torch.finfo(like.dtype).tiny
                )
            error = error.masked_fill(~masks[k], 0).reshape(B, -1).amax(1)
            errors.append(error)
        return torch.stack(errors).amax(0)

    accepted = torch.zeros(B, dtype=torch.long, device=like.device)
    rejected = torch.zeros_like(accepted)
    nfe = 0
    trials = 0
    largest_accepted_error = 0.0
    min_accepted_dt = 1.0
    max_accepted_dt = 0.0
    if not adaptive:
        dt = like.new_full((B,), base_dt)
        for k in range(steps):
            state = rk4(state, like.new_full((B,), k * base_dt), dt)
        accepted += steps
        trials = steps
        nfe = 4 * steps
        min_accepted_dt = max_accepted_dt = base_dt
    else:
        t = like.new_zeros(B)
        dt = like.new_full((B,), values["initial_dt"])
        for _ in range(maximum):
            active = t < 1
            if not bool(active.any()):
                break
            trials += 1
            h = torch.minimum(dt, 1 - t).masked_fill(~active, 0)
            # Both initial RK stages evaluate the identical projected state/time.
            # Opt-in only for deterministic evaluation fields, never stochastic
            # training functions. The coarse/fine arithmetic is unchanged.
            reuse_first = bool(cfg.get("reuse_first_stage", False))
            first = evaluate(state, t) if reuse_first else None
            coarse = rk4(state, t, h, first)
            mid = rk4(state, t, h / 2, first)
            fine = rk4(mid, t + h / 2, h / 2)
            nfe += 11 if reuse_first else 12
            error = maximum_error(coarse, fine).masked_fill(~active, 0)
            finite = torch.isfinite(error)
            # A floor or final remainder cannot waive the requested tolerance.
            at_floor = h <= min_dt * (1 + 1e-6)
            impossible = active & at_floor & ((error > 1) | ~finite)
            if bool(impossible.any()):
                rows = impossible.nonzero().flatten().tolist()
                raise RuntimeError(
                    f"adaptive full-event {stage} tolerance failed at min_dt; rows={rows}, max_error={float(error[impossible].max())}"
                )
            take = active & finite & (error <= 1)
            accepted += take.long()
            rejected += (active & ~take).long()
            if bool(take.any()):
                largest_accepted_error = max(largest_accepted_error, float(error[take].max()))
                min_accepted_dt = min(min_accepted_dt, float(h[take].min()))
                max_accepted_dt = max(max_accepted_dt, float(h[take].max()))
            state = {k: torch.where(broadcast(take, v), fine[k], v) for k, v in state.items()}
            t = torch.where(take, (t + h).clamp(max=1), t)
            factor = (values["safety"] * error.clamp_min(1e-16).pow(-0.2)).clamp(
                values["min_factor"], values["max_factor"]
            )
            factor = torch.where(finite, factor, torch.full_like(factor, values["min_factor"]))
            dt = (h * factor).clamp(min_dt, max_dt)
        if bool((t < 1).any()):
            raise RuntimeError(f"adaptive full-event {stage} exceeded max_substeps={maximum}")
    if any(not bool(torch.isfinite(v).all()) for v in state.values()):
        raise RuntimeError(f"nonfinite full-event {stage} integration endpoint")
    if telemetry is not None:
        sink = (
            telemetry.setdefault("integrations", []) if isinstance(telemetry, dict) else telemetry
        )
        sink.append(
            dict(
                stage=stage,
                solver="rk4_adaptive" if adaptive else "rk4",
                method="extrinsic_projected_rk4_step_doubling"
                if adaptive
                else "extrinsic_projected_rk4",
                batch_rows=B,
                trial_count=trials,
                effective_full_batch_nfe=nfe,
                reused_first_stage=bool(adaptive and cfg.get("reuse_first_stage", False)),
                accepted_substeps=accepted.tolist(),
                rejected_trials=rejected.tolist(),
                forced_tolerance_accepts=0,
                maximum_accepted_scaled_error=largest_accepted_error,
                min_accepted_dt=min_accepted_dt,
                max_accepted_dt=max_accepted_dt,
                adaptive_config=values | {"max_substeps": maximum} if adaptive else None,
            )
        )
    return state
