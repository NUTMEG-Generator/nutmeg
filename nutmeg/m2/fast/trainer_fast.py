"""DDP flat-gradient overlap helper and TorchInductor configuration for M2 training."""
from __future__ import annotations

import os
from collections.abc import Iterable

import torch
import torch.distributed as dist

from .config import M2FastConfig


class FastFlatGrad:
    """Contiguous gradient buffer with race-free async DDP overlap between K and shared ZMap."""

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        world: int,
        *,
        zmap_params: Iterable[torch.nn.Parameter] = (),
        compute_noise: bool = True,
    ):
        plist = list(params)
        self.params = plist
        self.world = int(world)
        self.compute_noise = bool(compute_noise)
        zids = {id(p) for p in zmap_params}
        k_only_idx = [i for i, p in enumerate(plist) if id(p) not in zids]
        zmap_idx = [i for i, p in enumerate(plist) if id(p) in zids]

        total = sum(p.numel() for p in plist)
        self.flat = torch.zeros(total, device=plist[0].device, dtype=plist[0].dtype)
        views: list[torch.Tensor | None] = [None] * len(plist)
        offset = 0
        for i in k_only_idx:
            p = plist[i]
            views[i] = self.flat[offset : offset + p.numel()].view_as(p)
            offset += p.numel()
        self.k_only_end = offset
        for i in zmap_idx:
            p = plist[i]
            views[i] = self.flat[offset : offset + p.numel()].view_as(p)
            offset += p.numel()
        self.views = views
        self.noise: torch.Tensor | None = None
        self._async_work = None
        self._async_mode: str | None = None
        self._sl_k: torch.Tensor | None = None

    def zero(self) -> None:
        self.flat.zero_()
        for p, v in zip(self.params, self.views, strict=True):
            p.grad = v
        self._async_work = None
        self._async_mode = None
        self._sl_k = None

    def start_async_k_only(self) -> None:
        """Launch non-blocking all-reduce on the non-zmap K slice right after K backward."""
        if self.world == 1 or self.k_only_end == 0 or self._async_work is not None:
            return
        k_slice = self.flat[: self.k_only_end]
        if self.compute_noise:
            self._sl_k = torch.linalg.vector_norm(k_slice, dtype=torch.float64).square()
        self._async_work = dist.all_reduce(k_slice, async_op=True)
        self._async_mode = "k_only"

    def start_async(self) -> None:
        """Launch non-blocking all-reduce on the entire flat gradient buffer."""
        if self.world == 1 or self.flat.numel() == 0 or self._async_work is not None:
            return
        if self.compute_noise:
            self._sl_k = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square()
        self._async_work = dist.all_reduce(self.flat, async_op=True)
        self._async_mode = "full"

    def __call__(self) -> None:
        if self.world == 1:
            return
        if self._async_work is not None:
            mode = self._async_mode
            if mode == "k_only":
                z_slice = self.flat[self.k_only_end :]
                z_work = None
                sl_z = None
                if z_slice.numel() > 0:
                    if self.compute_noise:
                        sl_z = torch.linalg.vector_norm(z_slice, dtype=torch.float64).square()
                    z_work = dist.all_reduce(z_slice, async_op=True)
                self._async_work.wait()
                if z_work is not None:
                    z_work.wait()
                sl = (self._sl_k + sl_z) if (self.compute_noise and sl_z is not None and self._sl_k is not None) else self._sl_k
            else:
                self._async_work.wait()
                sl = self._sl_k
            self._async_work = None
            self._async_mode = None
            self._sl_k = None
            if self.compute_noise and sl is not None:
                sg = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square()
                self.noise = torch.stack((sl, sg))
            return

        sl = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square() if self.compute_noise else None
        dist.all_reduce(self.flat)
        if self.compute_noise and sl is not None:
            sg = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square()
            self.noise = torch.stack((sl, sg))


def configure_inductor(cfg: M2FastConfig) -> None:
    """Apply Inductor persistent cache and dynamic-shape safety settings (never disables fx_graph_cache)."""
    if cfg.inductor_fx_cache:
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    try:
        import torch._inductor.config as iconf

        if hasattr(iconf, "use_static_cuda_launcher"):
            iconf.use_static_cuda_launcher = False
        if hasattr(iconf, "triton") and hasattr(iconf.triton, "coalesce_tiling_analysis"):
            iconf.triton.coalesce_tiling_analysis = False
        if hasattr(iconf, "triton") and hasattr(iconf.triton, "mix_order_reduction"):
            iconf.triton.mix_order_reduction = False
        if os.environ.get("M2_FAST_CPP_WRAPPER", "0") == "1":
            iconf.cpp_wrapper = True
    except Exception:
        pass


__all__ = ["FastFlatGrad", "configure_inductor"]
