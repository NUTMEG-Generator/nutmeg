"""Theory-coordinate mapping (ZMap), injections, and K-encoder ZScalar wrapper."""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

VERSION = "zp-v1"
PAYLOAD_KEYS = ("zp_world", "zp_dial", "zp_free", "zp_sel", "zp_sfac")


class Injection(nn.Module):
    """Map z' ``[B, Z]`` -> ``[B, width]`` with zero-initialized output layer."""

    def __init__(self, zdim: int, width: int, hidden: int | None = None):
        super().__init__()
        h = int(hidden or width)
        self.net = nn.Sequential(nn.Linear(int(zdim), h), nn.GELU(), nn.Linear(h, int(width)))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return self.net(z)


class ZMap(nn.Module):
    """Generator-world labels + optional dial vector -> continuous theory coordinate z'.

    When ``ndial == 0``, ``self.dial`` is ``None`` so newly saved v0.1 checkpoints omit
    dead ``(64, 0)`` zero-element ``dial.*`` tensors while legacy v0.0 checkpoints with
    ``dial.*`` keys still load seamlessly with ``strict=True``.
    """

    def __init__(
        self,
        names: list[str] | tuple[str, ...],
        releases: list[str] | tuple[str, ...],
        tunes: list[str] | tuple[str, ...],
        world_parts: Any,
        ndial: int,
        zdim: int = 16,
        dial_hidden: int = 64,
        init_std: float = 0.1,
    ):
        super().__init__()
        self.vocab = dict(name=list(names), release=list(releases), tune=list(tunes))
        self.zdim = int(zdim)
        self.ndial = int(ndial)
        self.e_name = nn.Embedding(len(names), self.zdim)
        self.e_release = nn.Embedding(len(releases), self.zdim)
        self.e_tune = nn.Embedding(len(tunes), self.zdim)
        for emb in (self.e_name, self.e_release, self.e_tune):
            nn.init.normal_(emb.weight, 0.0, float(init_std))
        if self.ndial > 0:
            self.dial: nn.Sequential | None = nn.Sequential(
                nn.Linear(self.ndial, int(dial_hidden)),
                nn.GELU(),
                nn.Linear(int(dial_hidden), self.zdim),
            )
        else:
            self.dial = None
        wp = torch.as_tensor(world_parts, dtype=torch.long)
        if wp.ndim != 2 or wp.shape[1] != 3:
            raise ValueError(f"world_parts must have shape [n_worlds, 3], got {tuple(wp.shape)}")
        self.register_buffer("world_parts", wp, persistent=True)

        def _strip_empty_dial_pre_hook(
            module: "ZMap",
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: Any,
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            if module.dial is None:
                d_pref = prefix + "dial."
                for k in [key for key in state_dict if key.startswith(d_pref)]:
                    state_dict.pop(k, None)

        self._register_load_state_dict_pre_hook(_strip_empty_dial_pre_hook, with_module=True)

    def label_z(self, world: torch.Tensor) -> torch.Tensor:
        """world ``[B]`` int64 >= 0 -> ``[B, Z]`` (label embeddings only)."""
        p = self.world_parts[world]
        return self.e_name(p[:, 0]) + self.e_release(p[:, 1]) + self.e_tune(p[:, 2])

    def dial_z(self, dial: torch.Tensor) -> torch.Tensor:
        """dial ``[B, D]`` -> ``D(d) - D(0)`` ``[B, Z]``; exact zeros where ``d == 0`` or ``ndial == 0``."""
        if self.dial is None or self.ndial == 0:
            return torch.zeros((dial.shape[0], self.zdim), dtype=self.e_name.weight.dtype, device=self.e_name.weight.device)
        out = self.dial(dial) - self.dial(torch.zeros_like(dial[:1]))
        return torch.where((dial != 0).any(-1, keepdim=True), out, torch.zeros_like(out))

    def forward(
        self,
        world: torch.Tensor,
        dial: torch.Tensor,
        free: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Map ``(world [B], dial [B, 1, D]|[B, D], free [B, 1, Z]|[B, Z]|None)`` -> ``z' [B, Z]``."""
        dial_f = dial.reshape(len(world), self.ndial).to(self.e_name.weight)
        if dial_f.shape[1] != self.ndial:
            raise ValueError(f"dial width mismatch: got {dial_f.shape[1]}, expected {self.ndial}")
        lab = world >= 0
        z = self.label_z(world.clamp_min(0)) + self.dial_z(dial_f)
        if free is not None:
            free_f = free.reshape(len(world), self.zdim).to(z)
            z = torch.where(lab[:, None], z, free_f)
        elif not bool(lab.all()):
            raise ValueError("rows without a world label (zp_world < 0) require zp_free")
        return z


def payload_width(zmap: ZMap) -> int:
    return 1 + int(zmap.ndial) + int(zmap.zdim)


def pack_z_payload(rows: dict[str, Any], zmap: ZMap) -> torch.Tensor:
    """Build ``[B, 1 + D + Z]`` float32 payload from ``zp_world``, ``zp_dial``, optional ``zp_free``."""
    w = rows["zp_world"]
    b_size = int(len(w))
    ndial = int(zmap.ndial)
    zdim = int(zmap.zdim)
    if "zp_dial" in rows and rows["zp_dial"] is not None:
        dial = rows["zp_dial"].reshape(b_size, ndial).float()
    else:
        dial = torch.zeros(b_size, ndial, device=w.device, dtype=torch.float32)
    if "zp_free" in rows and rows["zp_free"] is not None:
        free = rows["zp_free"].reshape(b_size, zdim).float()
    else:
        free = torch.zeros(b_size, zdim, device=w.device, dtype=torch.float32)
    if dial.shape[1] != ndial or free.shape[1] != zdim:
        raise ValueError(f"Unexpected z' payload widths: dial={tuple(dial.shape)}, free={tuple(free.shape)}")
    return torch.cat((w.float()[:, None], dial, free), dim=1)


def unpack_z_payload(payload: torch.Tensor, zmap: ZMap) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ndial, zdim = int(zmap.ndial), int(zmap.zdim)
    if payload.shape[1] != 1 + ndial + zdim:
        raise ValueError(f"Payload width {payload.shape[1]} != {1 + ndial + zdim}")
    return payload[:, 0].round().long(), payload[:, 1 : 1 + ndial], payload[:, 1 + ndial :]


def z_of_payload(zmap: ZMap, payload: torch.Tensor) -> torch.Tensor:
    w, d, f = unpack_z_payload(payload, zmap)
    return zmap(w, d, f)


def add_z_payload(
    rows: dict[str, Any],
    world: int | torch.Tensor,
    ndial: int,
    zdim: int,
    dial: torch.Tensor | None = None,
    free: torch.Tensor | None = None,
    sel: int | torch.Tensor | None = None,
    sfac: float | torch.Tensor | None = None,
) -> dict[str, Any]:
    """Attach ``zp_world``, ``zp_dial``, ``zp_free`` (and optional ``zp_sel``, ``zp_sfac``) to a rows dict."""
    b_size = int(len(rows["W"]))
    dev = rows["W"].device
    w = (
        torch.full((b_size,), int(world), dtype=torch.long, device=dev)
        if not torch.is_tensor(world)
        else world.long().to(dev)
    )
    d = (
        torch.zeros(b_size, 1, int(ndial), device=dev)
        if dial is None
        else dial.reshape(b_size, 1, int(ndial)).float().to(dev)
    )
    f = (
        torch.zeros(b_size, 1, int(zdim), device=dev)
        if free is None
        else free.reshape(b_size, 1, int(zdim)).float().to(dev)
    )
    out = dict(rows, zp_world=w, zp_dial=d, zp_free=f)
    if sel is not None:
        out["zp_sel"] = (
            torch.full((b_size,), int(sel), dtype=torch.long, device=dev)
            if not torch.is_tensor(sel)
            else sel.long().to(dev)
        )
    if sfac is not None:
        out["zp_sfac"] = (
            torch.full((b_size,), float(sfac), dtype=torch.float64, device=dev)
            if not torch.is_tensor(sfac)
            else sfac.double().to(dev)
        )
    return out


class ZScalar(nn.Sequential):
    """K-encoder scalar MLP preserving state_dict keys while injecting ``zk(z')`` when payload is appended."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n0 = int(self[0].in_features)
        if x.shape[-1] == n0:
            return super().forward(x)
        s = super().forward(x[..., :n0])
        zmap, inj = self.__dict__["_zp"]  # unregistered tuple so ZMap is owned only once at network["zmap"]
        z = z_of_payload(zmap, x[..., n0:].float()).to(s)
        return s + inj(z)


def n_params(mod: nn.Module) -> int:
    return sum(p.numel() for p in mod.parameters())


__all__ = [
    "VERSION",
    "PAYLOAD_KEYS",
    "Injection",
    "ZMap",
    "ZScalar",
    "payload_width",
    "pack_z_payload",
    "unpack_z_payload",
    "z_of_payload",
    "add_z_payload",
    "n_params",
]
