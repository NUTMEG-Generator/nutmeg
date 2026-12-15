"""CUDA runtime compatibility checks shared by remote launch preflights."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


def capability_to_arch(capability: tuple[int, int]) -> str:
    """Return the PyTorch compiled-architecture flag for a CUDA capability."""

    major, minor = capability
    if major < 1 or minor < 0:
        raise ValueError(f"invalid CUDA capability: {capability!r}")
    return f"sm_{major}{minor}"


def compiled_arches(torch_module: Any) -> tuple[str, ...]:
    """Return the architecture flags embedded in a PyTorch CUDA build."""

    getter = getattr(torch_module._C, "_cuda_getArchFlags", None)
    if getter is None:
        return ()
    value = getter()
    return tuple(sorted(value.split())) if value else ()


def arch_supported(arch: str, arches: tuple[str, ...]) -> bool:
    """Whether a build containing ``arches`` can run on a device of ``arch``.

    CUDA kernels are binary compatible within a major capability: code built
    for sm_86 runs on sm_89.  PyTorch applies the same rule in its own device
    check (a compiled arch with the same major and a minor not above the
    device's).  No PyTorch build lists sm_89, so an exact-match test wrongly
    rejects L40S and other Ada devices.
    """

    try:
        code = int(arch.removeprefix("sm_"))
    except ValueError:
        return False
    major, minor = divmod(code, 10)
    for candidate in arches:
        try:
            other = int(candidate.removeprefix("sm_"))
        except ValueError:
            continue
        if other // 10 == major and other % 10 <= minor:
            return True
    return False


@dataclass(frozen=True)
class CudaRuntimeReport:
    torch_version: str
    torch_cuda_version: str | None
    compiled_arches: tuple[str, ...]
    cuda_available: bool
    device_count: int
    device_name: str | None
    device_capability: tuple[int, int] | None
    device_arch: str | None
    total_memory_bytes: int | None
    bf16_supported: bool | None
    representative_precision: str | None
    representative_loss: float | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _representative_kernel(torch_module: Any, precision: str) -> float:
    torch = torch_module
    if precision not in {"fp32", "fp16", "bf16"}:
        raise ValueError(f"unsupported representative precision: {precision}")
    device = torch.device("cuda")
    torch.manual_seed(170394)
    embedding = torch.nn.Embedding(64, 32, device=device)
    norm = torch.nn.LayerNorm(32, device=device)
    attention = torch.nn.MultiheadAttention(32, 4, batch_first=True, device=device)
    head = torch.nn.Linear(32, 8, device=device)
    tokens = torch.randint(0, 64, (4, 12), device=device)
    autocast_enabled = precision in {"fp16", "bf16"}
    autocast_dtype = torch.bfloat16 if precision == "bf16" else torch.float16
    with torch.autocast(
        device_type="cuda",
        dtype=autocast_dtype,
        enabled=autocast_enabled,
    ):
        hidden = norm(embedding(tokens))
        attended, _ = attention(hidden, hidden, hidden, need_weights=False)
        output = head(attended)
        loss = output.float().square().mean()
    loss.backward()
    torch.cuda.synchronize()
    if not bool(torch.isfinite(loss)):
        raise RuntimeError("representative CUDA loss is nonfinite")
    for module in (embedding, norm, attention, head):
        for parameter in module.parameters():
            if parameter.grad is None or not bool(torch.isfinite(parameter.grad).all()):
                raise RuntimeError("representative CUDA gradient is absent or nonfinite")
    return float(loss.detach().cpu())


def inspect_cuda_runtime(
    torch_module: Any,
    *,
    require_cuda: bool = False,
    require_compiled_arch: str | None = None,
    run_representative_kernel: bool = False,
    precision: str = "fp16",
) -> CudaRuntimeReport:
    """Inspect a PyTorch CUDA build and optionally execute a training-like kernel."""

    torch = torch_module
    arches = compiled_arches(torch)
    if require_compiled_arch is not None and not arch_supported(require_compiled_arch, arches):
        raise RuntimeError(
            f"PyTorch {torch.__version__} lacks {require_compiled_arch}; "
            f"compiled arches are {arches}"
        )

    available = bool(torch.cuda.is_available())
    if require_cuda and not available:
        raise RuntimeError("CUDA is required but torch.cuda.is_available() is false")

    device_count = int(torch.cuda.device_count()) if available else 0
    name = None
    capability = None
    device_arch = None
    total_memory = None
    bf16_supported = None
    representative_loss = None
    representative_precision = None
    if available:
        capability = tuple(int(value) for value in torch.cuda.get_device_capability(0))
        device_arch = capability_to_arch(capability)
        name = str(torch.cuda.get_device_name(0))
        total_memory = int(torch.cuda.get_device_properties(0).total_memory)
        # PyTorch may report an emulated/fallback BF16 path on pre-Ampere
        # devices. NUTMEG's compatibility contract requires native tensor
        # core BF16, which starts at compute capability 8.0.
        bf16_supported = capability[0] >= 8 and bool(torch.cuda.is_bf16_supported())
        if not arch_supported(device_arch, arches):
            raise RuntimeError(
                f"visible device {name} requires {device_arch}, but PyTorch "
                f"{torch.__version__} contains only {arches}"
            )
        if precision == "bf16" and not bf16_supported:
            raise RuntimeError(f"visible device {name} does not support bf16")
        if run_representative_kernel:
            representative_loss = _representative_kernel(torch, precision)
            representative_precision = precision

    return CudaRuntimeReport(
        torch_version=str(torch.__version__),
        torch_cuda_version=str(torch.version.cuda) if torch.version.cuda else None,
        compiled_arches=arches,
        cuda_available=available,
        device_count=device_count,
        device_name=name,
        device_capability=capability,
        device_arch=device_arch,
        total_memory_bytes=total_memory,
        bf16_supported=bf16_supported,
        representative_precision=representative_precision,
        representative_loss=representative_loss,
    )
