"""Layer A1 fast UQ inference runtime overlay for G4m2 / OpenRemnant91 / LoRA / full-weight arms.

Clean, opt-outable runtime overlay that lives strictly outside existing trees and preserves
exact checkpoint provenance / SHA-256 verification via adapter_runtime + solverzp.

Opt-out environment flags:
  FAST_UQ_FUSED_INVERSE=1|0        chart91 reuse + fast91 Triton FP64 inverse kernels (both)
  OPEN_REMNANT_FAST_COMPLETION=1|0 OpenTables Triton _minimum completion kernel
  FAST_UQ_GPU_PARTICLE_GRIDS=1|0   GPU-resident LRU cache for OpenTables.particle_grid
  FAST_UQ_FAST_C_SAMPLE=1|0        Exact KV-cached, active-row-compacted C sampler (TopoModel76)
  FAST_UQ_VM_SYNC_STRIDE=8         Check vm91 todo.any() every N iters (1 = original behavior)
  FAST_UQ_MERGE_LORA=0|1           Merge frozen LoRA weights into nn.Linear (default 0: exact hooks)
  FAST_UQ_SCORE_CHECK=none|geometry|full  Validation gate after draw_k (default: none)
"""
from __future__ import annotations

import math
import os
import sys
from collections import Counter, OrderedDict
from types import MethodType

import torch

INVERSE_KERNELS = ("_run", "_run_h_inverse", "_run_inverse_difference")


def configure_runtime_paths():
    zt = os.environ.get("ZT", "${NUTMEG_WORK_DIR:-.}/runs/t2_pilot/tree")
    if not os.path.isdir(zt) and os.path.isdir("/srv/runs/t2_lora_20261127/tree"):
        zt = "/srv/runs/t2_lora_20261127/tree"
    paths = [
        os.path.dirname(os.path.abspath(__file__)),
        os.environ.get("ZPS", os.path.join(zt, "source_zp")),
        os.path.join(zt, "source_zp95"),
        os.environ.get("T2_ADAPTER_RUNTIME_DIR", "${NUTMEG_WORK_DIR:-.}/runs/t2_gn_krylov_20261128"),
        os.environ.get("REPO93", "${NUTMEG_WORK_DIR:-.}/repo"),
        "/srv/runs/t2_fullcentral_control_20261128",
        "/srv/runs/nersc_mirror/pylib",
    ]
    for p in reversed(paths):
        if p and os.path.isdir(p) and p not in sys.path:
            sys.path.insert(0, p)


def env_bool(name: str, default: bool) -> bool:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return val.strip().lower() not in ("0", "false", "no", "off")


def env_int(name: str, default: int) -> int:
    val = os.environ.get(name)
    if val is None or val == "":
        return default
    return int(val)


def install_fused_inverse(mode: str = "both", *, count_launches: bool = False):
    """Install chart91 reuse + fast91 Triton FP64 inverse kernels. Returns (restore, counter)."""
    import chart91
    import fast91

    counter = Counter()
    if mode == "native":
        return (lambda: None), counter
    if fast91.triton is None:
        raise RuntimeError("Fused K91 inverse kernels requested, but Triton is unavailable")

    originals = {}
    if count_launches:
        for name in INVERSE_KERNELS:
            fn = getattr(fast91, name)
            originals[name] = fn

            def measured(*args, _name=name, _fn=fn, **kwargs):
                counter[_name] += 1
                return _fn(*args, **kwargs)

            setattr(fast91, name, measured)

    prev_chart_mode = chart91.INVERSE_IMPLEMENTATION
    chart91.select_inverse_implementation("reuse")
    undo_fast91 = fast91.install(mode)

    def restore():
        undo_fast91()
        chart91.select_inverse_implementation(prev_chart_mode)
        for name, fn in originals.items():
            setattr(fast91, name, fn)

    return restore, counter


def install_vm_strided_sync(sync_stride: int = 8):
    """Patch vm91.vm_sample91 to check todo.any() every sync_stride iterations instead of every iter."""
    import vm91

    orig = getattr(vm91, "_vm_sample91_orig", vm91.vm_sample91)
    vm91._vm_sample91_orig = orig
    if sync_stride <= 1:
        vm91.vm_sample91 = orig
        return lambda: None

    @torch.no_grad()
    def vm_sample91_strided(mu, kappa, generator=None):
        mu, kappa = torch.broadcast_tensors(mu.double(), kappa.double())
        if mu.numel() == 0:
            return torch.empty_like(mu), torch.zeros(mu.shape, dtype=torch.bool, device=mu.device)

        def uniform():
            return torch.rand(mu.shape, device=mu.device, dtype=torch.float64, generator=generator)

        todo = kappa >= 1e-8
        out = (2 * uniform() - 1) * math.pi
        k = torch.where(todo, kappa, 1.0)
        tau = 1 + (1 + 4 * k.square()).sqrt()
        rho = 2 * k / (tau + (2 * tau).sqrt())
        inv_rr = 2 * rho / (1 + rho.square())
        stride = int(sync_stride)
        for it in range(200):
            u1, u2, u3 = uniform(), uniform(), uniform()
            z = torch.cos(math.pi * u1)
            f = (inv_rr + z) / (1 + inv_rr * z)
            c = k * (1 / inv_rr - f)
            accept = (u2 < c * (2 - c)) | (c.log() - u2.log() + 1 - c >= 0)
            angle = torch.copysign(torch.acos(f.clamp(-1, 1)), u3 - 0.5)
            out = torch.where(todo & accept, angle, out)
            todo = todo & ~accept
            if (it + 1) % stride == 0 and not bool(todo.any()):
                break
        angle = torch.remainder(out + mu + math.pi, 2 * math.pi) - math.pi
        return torch.where(todo, torch.nan, angle), todo

    vm91.vm_sample91 = vm_sample91_strided

    def restore():
        vm91.vm_sample91 = orig

    return restore


class _OpenTablesParticleGridCache:
    """GPU-resident LRU cache of OpenTables.particle_grid tensors (bitwise identical to CPU stack)."""

    def __init__(self, tables, capacity: int = 2048):
        self.tables = tables
        self.capacity = capacity
        self.slots: OrderedDict[tuple[int, int, int, int], int] = OrderedDict()
        self.storage: torch.Tensor | None = None

    def resolve(self, packed_keys: torch.Tensor, mapping: torch.Tensor):
        keys_t = torch.stack(
            (
                packed_keys >> 48,
                (packed_keys >> 32) & 65535,
                ((packed_keys >> 16) & 65535) - 32768,
                (packed_keys & 65535) - 32768,
            ),
            dim=1,
        )
        key_list = [tuple(row) for row in keys_t.tolist()]
        if len(key_list) > self.capacity:
            values = [self.tables.particle_grid(*k) for k in key_list]
            return torch.stack(values).to(self.tables.dev), mapping
        requested = set(key_list)
        ids = []
        missing_ids = []
        missing = []
        for k in key_list:
            if k in self.slots:
                self.slots.move_to_end(k)
                ids.append(self.slots[k])
                continue
            if len(self.slots) < self.capacity:
                idx = len(self.slots)
            else:
                old = next(item for item in self.slots if item not in requested)
                idx = self.slots.pop(old)
            self.slots[k] = idx
            ids.append(idx)
            missing_ids.append(idx)
            missing.append(self.tables.particle_grid(*k))
        dev = self.tables.dev
        if missing:
            block = torch.stack(missing).to(dev)
            if self.storage is None:
                self.storage = block.new_empty((self.capacity, *block.shape[1:]))
            self.storage.index_copy_(0, torch.tensor(missing_ids, device=dev, dtype=torch.long), block)
        return self.storage, torch.tensor(ids, device=dev, dtype=torch.long)[mapping]


def install_gpu_particle_grids(ctx, *, count_calls: bool = False):
    """Replace OpenTables._fused_completion with GPU-cached particle_grid lookup + exact Triton _minimum."""
    tables = ctx.c.tables()
    counter = Counter()
    if not getattr(tables, "fast_completion", False) or torch.device(tables.dev).type != "cuda":
        return (lambda: None), counter

    import triton
    from open_remnant91.fast_completion import _minimum

    cache = _OpenTablesParticleGridCache(tables, capacity=2048)
    orig = tables._fused_completion
    nucA = tables.nucA.contiguous()
    nucZ = tables.nucZ.contiguous()
    count_iso = nucA.numel()
    tile_iso = triton.next_power_of_2(count_iso)
    slots = tables.slots

    def cached_fused_completion(self, last, budget, X, E):
        if not len(X):
            return E.new_empty(0)
        if count_calls:
            counter["open_remnant_completion"] += 1
        bits = E.contiguous().view(torch.int64)
        identity = torch.cat((last[:, None], budget[:, None], X, bits[:, None]), dim=1)
        queries, restore_q = torch.unique(identity, dim=0, return_inverse=True)
        x = queries[:, 2:6].contiguous()
        packed = (
            (queries[:, 0].long() << 48)
            | (queries[:, 1].long() << 32)
            | ((x[:, 2].long() + 32768) << 16)
            | (x[:, 3].long() + 32768)
        )
        uniq_packed, group_map = torch.unique(packed, return_inverse=True)
        costs, dev_group_map = cache.resolve(uniq_packed, group_map)
        unique_e, energy_ids = torch.unique(queries[:, 6].contiguous(), return_inverse=True)
        remnant = self.minimum_remnant_mass(unique_e.view(torch.float64)).contiguous()
        output = E.new_empty(len(queries))
        rows = 2
        _minimum[(triton.cdiv(len(queries), rows),)](
            nucA,
            nucZ,
            x,
            dev_group_map,
            costs,
            energy_ids,
            remnant,
            output,
            len(queries),
            count_iso,
            slots,
            tile_iso,
            rows,
            enable_fp_fusion=False,
            num_warps=8,
        )
        return output[restore_q]

    tables._fused_completion = MethodType(cached_fused_completion, tables)

    def restore():
        tables._fused_completion = orig

    return restore, counter


def merge_lora_adapters(ctx) -> dict[str, int]:
    """Opt-in merge of frozen LoRA adapter weights directly into nn.Linear weights for read-only inference."""
    from zp import lora_zp

    counts = {"k": 0, "c": 0}
    with torch.no_grad():
        for tag, model in (("k", ctx.k), ("c", ctx.c)):
            for _, mod in model.named_modules():
                if not hasattr(mod, "lora_ad"):
                    continue
                ad = mod.lora_ad
                delta = (ad.B.detach().double() @ ad.A.detach().double() * float(ad.scale)).to(
                    dtype=mod.weight.dtype, device=mod.weight.device
                )
                mod.weight.data.add_(delta)
                for hid, hfn in list(mod._forward_hooks.items()):
                    if hfn in (lora_zp._hook, getattr(lora_zp, "_hook_orig_a2", None)):
                        del mod._forward_hooks[hid]
                delattr(mod, "lora_ad")
                counts[tag] += 1
    return counts


@torch.no_grad()
def lightweight_geometry_check(ctx, scored_rows) -> torch.Tensor:
    """Check ledger + K91 geometry validity without running C or K neural NLL forward passes."""
    from night_chart import generated_groups

    source, classes, mask, rem = ctx._row_identity(scored_rows)
    ledger = (ctx.q_table[classes] * mask[..., None]).sum(1)
    dep = classes[torch.arange(len(rem), device=ctx.device), rem]
    outgoing = ledger - ctx.q_table[dep]
    residual = ledger.new_tensor((18, 40, 0, 1)) - outgoing
    ledger_ok = ctx.c.tables().remnant(residual) == dep
    bt, _, M, _, _ = ctx._prepare_k(source)
    if "g61_top" in bt and "g61_sub" in bt:
        with generated_groups.builder_capacity(bt):
            geo = ctx.runtime.geometry(bt, M)
    else:
        geo = ctx.runtime.geometry(bt, M)
    return ledger_ok & geo["row_ok"]


def load_uq_model(
    arm: str,
    device: str = "cuda",
    *,
    fused_inverse: bool | None = None,
    vm_sync_stride: int | None = None,
    gpu_particle_grids: bool | None = None,
    fast_c_sample: bool | None = None,
    merge_lora: bool | None = None,
    count_kernels: bool = False,
):
    """Load G4m2 + V12 + optional full weights / LoRA adapter ONCE and apply Layer A1 optimizations."""
    configure_runtime_paths()
    if "OPEN_REMNANT_FAST_COMPLETION" not in os.environ:
        os.environ["OPEN_REMNANT_FAST_COMPLETION"] = "1"

    if fused_inverse is None:
        fused_inverse = env_bool("FAST_UQ_FUSED_INVERSE", True)
    if vm_sync_stride is None:
        vm_sync_stride = env_int("FAST_UQ_VM_SYNC_STRIDE", 8)
    if gpu_particle_grids is None:
        gpu_particle_grids = env_bool("FAST_UQ_GPU_PARTICLE_GRIDS", True)
    if fast_c_sample is None:
        fast_c_sample = env_bool("FAST_UQ_FAST_C_SAMPLE", True)
    if merge_lora is None:
        merge_lora = env_bool("FAST_UQ_MERGE_LORA", False)

    if str(device).startswith("cuda"):
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    lora_rms_fix = False
    try:
        import fast_lora_zp
        lora_rms_fix = fast_lora_zp.install()
        adapter_path = os.environ.get("T2_ADAPTER_ARM")
        if adapter_path and os.path.isfile(adapter_path):
            ckpt_hdr = None
            try:
                ckpt_hdr = torch.load(adapter_path, map_location="cpu", weights_only=False)
            except (OSError, EOFError, RuntimeError, ValueError):
                ckpt_hdr = None
            if isinstance(ckpt_hdr, dict):
                fast_lora_zp.check_lora_rms_fix_compatibility(
                    ckpt_hdr,
                    rms_fix=lora_rms_fix,
                    strict=env_bool("SC_LORA_RMS_FIX_STRICT", False),
                )
    except ImportError:
        pass

    import adapter_runtime

    adapter_runtime.register()
    from open_remnant91.integration import load_arm

    ctx, info = load_arm(arm, device)
    ctx.k.eval()
    ctx.c.eval()

    restores = []
    if fused_inverse and str(device).startswith("cuda"):
        r_inv, c_inv = install_fused_inverse("both", count_launches=count_kernels)
        restores.append(r_inv)
    else:
        c_inv = Counter()

    if vm_sync_stride != 1 and str(device).startswith("cuda"):
        restores.append(install_vm_strided_sync(vm_sync_stride))

    if gpu_particle_grids and str(device).startswith("cuda"):
        r_pg, c_pg = install_gpu_particle_grids(ctx, count_calls=count_kernels)
        restores.append(r_pg)
    else:
        c_pg = Counter()

    if fast_c_sample and str(device).startswith("cuda"):
        from fast_c_sample import install_fast_c_sample

        restores.append(install_fast_c_sample(ctx))

    merged_counts = {"k": 0, "c": 0}
    if merge_lora and os.environ.get("T2_ADAPTER_ARM"):
        merged_counts = merge_lora_adapters(ctx)

    def restore_all():
        for fn in reversed(restores):
            fn()

    meta = dict(
        fused_inverse=bool(fused_inverse),
        open_remnant_fast_completion=bool(getattr(ctx.c.tables(), "fast_completion", False)),
        gpu_particle_grids=bool(gpu_particle_grids),
        fast_c_sample=bool(fast_c_sample),
        vm_sync_stride=int(vm_sync_stride),
        merge_lora=bool(merge_lora),
        lora_rms_fix=bool(lora_rms_fix),
        merged_lora_modules=merged_counts,
        inverse_counter=c_inv,
        completion_counter=c_pg,
        restore=restore_all,
    )
    return ctx, info, meta
