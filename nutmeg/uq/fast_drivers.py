"""Layer A2 Drivers: Honest EMA + raw + A4/A8 checkpointing for both LoRA and full-weight solves.

Provides clean entrypoints that install fast_gn93 (and fast_lora_zp + fast_global_blocks)
before delegating to drv93.main(), with distinct, non-overwriting checkpoint fields:
  - Full-weight mode (`--mode full`):
      Tracks M2 per-update EMA alongside raw iterate and A4/A8 averages.
      NEVER silently overwrites `_raw.pt`, `_part_ema.pt`, or `A{kq}` with EMA!
      Each saved file carries explicit `weight_kind`, `raw_k`, `raw_c`, `ema_k`, `ema_c`,
      `ema_flat`, `ema_updates` (and `avg_k`, `avg_c` for A{kq} files).
  - LoRA displacement/recovery/cadence mode (`--mode lora_l1` / `--mode lora_plain`):
      Attaches adapters via adapter_runtime + fixed RMSInLinear LoRA hook,
      runs displacement_driver (for lora_l1) or plain KL gn93 (for lora_plain),
      supports optional FISHER_CADENCE refresh, and saves explicit distinct
      `raw`, `ema`, and `avg` adapter dicts with honest `weight_kind`.
"""
from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import torch


def install_honest_full_ema():
    """Install M2 per-update EMA tracking on full-weight GN93 without overwriting raw or A8."""
    import fast_gn93
    import gn93

    previous_init = gn93.GN93.__init__
    previous_log = gn93.GN93.log
    state = {}

    def initialize(solver, *args, **kwargs):
        previous_init(solver, *args, **kwargs)
        state.update(solver=solver, ema=solver.theta0.detach().clone(), count=0)
        source = os.environ.get("SC_GN_FROM") or os.environ.get("SC_ZP_WEIGHTS_FROM")
        if source:
            checkpoint = torch.load(source, map_location="cpu", weights_only=False)
            state["count"] = 0 if (os.environ.get("SC_GN_RESET_EMA", "0") == "1" and not os.environ.get("SC_GN_FROM")) else int(checkpoint.get("ema_updates", 0))
            if os.environ.get("SC_GN_FROM") and "ema_flat" in checkpoint:
                state["ema"] = checkpoint["ema_flat"].to(solver.theta0)
        solver._get_ema_flat = lambda: state["ema"]
        solver.cfg["t2_full_weight_ema"] = "M2 per-update EMA (honest distinct keys)"

    @torch.no_grad()
    def logged(solver, kind, **record):
        if kind == "step":
            flat = torch.cat([p.detach().reshape(-1).float() for p in solver.ps])
            state["count"] += 1
            n = state["count"]
            state["ema"].lerp_(flat, 1 - min(0.999, (1 + n) / (10 + n)))
        if kind in {"start", "step", "end", "fisher"}:
            if torch.cuda.is_available():
                record["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()
            record["full_ema_updates"] = state["count"]
        return previous_log(solver, kind, **record)

    @torch.no_grad()
    def save(path, context, info, step, extra):
        solver = state["solver"]
        extra_d = dict(extra) if isinstance(extra, dict) else {}
        wk = extra_d.get("weight_kind", "part_raw" if "_part_ema.pt" in path else "ema")
        cur_theta = torch.cat([p.detach().reshape(-1).float() for p in solver.ps])
        raw_theta = getattr(solver, "theta_final", None)
        if raw_theta is None:
            raw_theta = cur_theta

        # Primary payload = EXACTLY what is currently loaded on the model (which run93 sets
        # to raw for _raw/_part, ema for _ema, and avg_A{kq} for A{kq})! NEVER overwrite A8!
        payload = gn93.arm_object(context, info, step, extra_d)

        # Also snapshot distinct raw_k/raw_c and ema_k/ema_c without disturbing caller state
        try:
            solver.set_theta(raw_theta)
            raw_k, raw_c = fast_gn93._snapshot_full_weights(context)
            solver.set_theta(state["ema"])
            ema_k, ema_c = fast_gn93._snapshot_full_weights(context)
        finally:
            solver.set_theta(cur_theta)

        payload.update(
            weight_kind=wk,
            raw_k=raw_k,
            raw_c=raw_c,
            ema_k=ema_k,
            ema_c=ema_c,
            ema_flat=state["ema"].detach().cpu().clone(),
            ema_updates=state["count"],
            coordinate_file=os.environ.get("SC_ZP_Z0", ""),
        )
        if wk.startswith("avg_"):
            payload["avg_k"] = payload["state"]
            payload["avg_c"] = payload["topo_ema"]

        temporary = Path(path + ".tmp")
        torch.save(payload, temporary)
        temporary.replace(path)

    gn93.GN93.__init__ = initialize
    gn93.GN93.log = logged
    gn93.save_arm = save


def install_honest_lora_hooks():
    """Install LoRA checkpoint hooks with honest distinct raw/ema/avg dicts and EMA watch hook."""
    import adapter_runtime as adapters
    import gn93

    log_original = gn93.GN93.log
    init_original = gn93.GN93.__init__
    state = {}
    early_arm = os.environ.get("T2_ADAPTER_EARLY_ARM")
    snapshots = {
        int(step): path
        for step, path in (
            entry.split("=", 1)
            for entry in os.environ.get("T2_ADAPTER_SNAPSHOTS", "").split(",")
            if entry
        )
    }

    def initialize(solver, *args, **kwargs):
        init_original(solver, *args, **kwargs)
        manifest = solver.ctx.t2_adapter_manifest
        state["solver"] = solver
        state["ema"] = solver.theta0.detach().clone()
        state["count"] = solver.ctx.t2_ema_updates
        resume = os.environ.get("SC_GN_FROM")
        if resume:
            checkpoint = torch.load(resume, map_location="cpu", weights_only=False)
            import fast_lora_zp
            fast_lora_zp.check_lora_rms_fix_compatibility(checkpoint, strict=False)
            if checkpoint["manifest"] != manifest:
                raise ValueError("Resume target, base, coordinate, pool or adapter placement changed")
            state["ema"] = checkpoint["ema_flat"].to(solver.theta0)
            state["count"] = checkpoint["ema_updates"]
        solver._get_ema_flat = lambda: state["ema"]
        solver.cfg["t2_lora"] = manifest
        solver.cfg["t2_lora_ema"] = "M2 per-update EMA, initialized at zero update"

    def logged(solver, kind, **record):
        if kind == "step":
            with torch.no_grad():
                flat = torch.cat([p.detach().reshape(-1).float() for p in solver.ps])
                state["count"] += 1
                n = state["count"]
                decay = min(0.999, (1 + n) / (10 + n))
                state["ema"].lerp_(flat, 1 - decay)
            if n in snapshots:
                path = snapshots[n]
                if not Path(path).exists():
                    save(path, solver.ctx, None, n, {"cfg": solver.cfg, "accepted": n, "weight_kind": "snapshot_raw_ema"})
                log_original(solver, "branch_ema_checkpoint", accepted=n, path=path)
            if early_arm and n == 8:
                save(early_arm, solver.ctx, None, n, {"cfg": solver.cfg, "accepted": n, "weight_kind": "early_raw_ema"})
                log_original(solver, "early_ema_checkpoint", accepted=n, path=early_arm)
        if kind in {"start", "fisher", "step", "end"}:
            if torch.cuda.is_available():
                record["peak_cuda_memory_bytes"] = torch.cuda.max_memory_allocated()
            record["lora_ema_updates"] = state["count"]
        return log_original(solver, kind, **record)

    @torch.no_grad()
    def save(path, context, info, step, extra):
        solver = state["solver"]
        extra_d = dict(extra) if isinstance(extra, dict) else {}
        wk = extra_d.get("weight_kind", "raw_ema")
        cur_theta = torch.cat([p.detach().reshape(-1).float() for p in solver.ps])
        raw_theta = getattr(solver, "theta_final", None)
        if raw_theta is None:
            raw_theta = cur_theta
        primary = {part: adapters.adapter_tensors(getattr(context, part)) for part in ("k", "c")}
        try:
            solver.set_theta(raw_theta)
            raw = {part: adapters.adapter_tensors(getattr(context, part)) for part in ("k", "c")}
            solver.set_theta(state["ema"])
            ema = {part: adapters.adapter_tensors(getattr(context, part)) for part in ("k", "c")}
            avgs = {}
            for kq, flat in getattr(solver, "avg_final", {}).items():
                solver.set_theta(flat)
                avgs[int(kq)] = {part: adapters.adapter_tensors(getattr(context, part)) for part in ("k", "c")}
        finally:
            solver.set_theta(cur_theta)
        record = {
            "manifest": context.t2_adapter_manifest,
            "weight_kind": wk,
            "primary": primary,
            "raw": raw,
            "ema": ema,
            "avg": avgs,
            "final_state": raw["k"],
            "topo_ema": raw["c"],
            "ema_flat": state["ema"].detach().cpu().clone(),
            "ema_updates": state["count"],
            "step": step,
            "t93": extra_d,
        }
        import fast_lora_zp
        record = fast_lora_zp.stamp_lora_metadata(record)
        tmp = Path(path + ".tmp")
        torch.save(record, tmp)
        tmp.replace(path)

    def load_k(pool, payload):
        if isinstance(payload, dict) and ("lora_rms_fix_version" in payload or "manifest" in payload):
            import fast_lora_zp
            fast_lora_zp.check_lora_rms_fix_compatibility(payload, strict=False)
        adapters.load_adapter_tensors(pool.mdl, payload, "k")

    def load_c(pool, payload):
        if isinstance(payload, dict) and ("lora_rms_fix_version" in payload or "manifest" in payload):
            import fast_lora_zp
            fast_lora_zp.check_lora_rms_fix_compatibility(payload, strict=False)
        adapters.load_adapter_tensors(pool.tmdl, payload, "c")

    gn93.GN93.__init__ = initialize
    gn93.GN93.log = logged
    gn93.Pool93.load_k = load_k
    gn93.Pool93.load_c = load_c
    gn93.save_arm = save


def install_cadence(cadence: int):
    """Install periodic diagonal Fisher refresh on the live iterate inside a solve."""
    import gn93

    cls = gn93.GN93
    live_fisher = cls.fisher_diag
    previous = cls.basis

    def basis(self, *args, **kwargs):
        index = getattr(self, "cadence_index", 0)
        self.cadence_index = index + 1
        if index and index % cadence == 0:
            assert self.metric == "fisher" and self.floorref == "abs"
            subset = self.sub
            start = time.monotonic()
            self.sub = None
            try:
                diagonal = live_fisher(self).double()
            finally:
                self.sub = subset
            assert diagonal.shape == self.minv.shape and diagonal.isfinite().all() and diagonal.mean() > 1e-12
            self.minv = ((diagonal + self.floor) ** (-self.gamma)).float()
            self.log("cadence_refresh", branch_step=index + 1, subset=subset, seconds=time.monotonic() - start)
        return previous(self, *args, **kwargs)

    cls.basis = basis


def install_fast_anchor():
    """Reuse solver.lp0 for displacement_driver.baseline_readout when start_theta == solver.theta0.

    Bitwise identical to set_theta(start_theta) + state()['H'] while saving ~35s/subset (4 forward passes).
    Toggle: SC_GN_FAST_ANCHOR=1 (default ON) | 0 (legacy full forward per subset).
    """
    if os.environ.get("SC_GN_FAST_ANCHOR", "1") == "0":
        return
    import displacement_driver
    import gn93

    orig_br = displacement_driver.baseline_readout

    def fast_baseline_readout(solver, subset, start_theta, restore_theta, anchors):
        if subset not in anchors:
            if hasattr(solver, "lp0") and torch.equal(start_theta.detach().cpu(), solver.theta0.detach().cpu()):
                prev_last = getattr(solver, "_last_S", None)
                try:
                    lp_sub = torch.where(
                        solver.submask(subset),
                        solver.lp0,
                        torch.full_like(solver.lp0, float("-inf")),
                    )
                    anchors[subset] = solver.state(lp_sub)["H"].detach().clone()
                finally:
                    solver._last_S = prev_last
                return anchors[subset]
            return orig_br(solver, subset, start_theta, restore_theta, anchors)
        return anchors[subset]

    displacement_driver.baseline_readout = fast_baseline_readout
    # Also patch the closure global inside displacement_driver-compiled GN.run
    gn93.core.GN.run.__globals__["baseline_readout"] = fast_baseline_readout


def main():
    parser = argparse.ArgumentParser(description="Layer A2 fast gn93 driver")
    parser.add_argument("--mode", choices=["full", "lora_l1", "lora_plain"], required=True)
    parser.add_argument("--preflight", action="store_true")
    args = parser.parse_args()

    if not args.preflight and os.environ.get("SC_P93_DEVICE", "cuda") == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("SC_P93_DEVICE=cuda requested, but torch.cuda.is_available() is False!")

    import fast_gn93
    import fast_lora_zp
    import woodbury_gn93

    if args.mode == "full":
        from zp import solverzp

        solverzp.install()
        import drv93

        fast_gn93.install()
        woodbury_gn93.install()
        install_honest_full_ema()
        if args.preflight:
            print("Layer A2 full-weight driver preflight OK", flush=True)
            return
        drv93.main()
    else:
        import adapter_runtime as adapters

        fast_lora_zp.install()
        adapters.register()
        import drv93

        fast_gn93.install()
        woodbury_gn93.install()
        if args.mode == "lora_l1":
            import displacement_driver

            displacement_driver.install()
            install_fast_anchor()
        install_honest_lora_hooks()
        cad = int(os.environ.get("FISHER_CADENCE", "0"))
        if cad > 0:
            install_cadence(cad)
        if args.preflight:
            print(f"Layer A2 {args.mode} driver preflight OK", flush=True)
            return
        drv93.main()


if __name__ == "__main__":
    main()
