from __future__ import annotations

from types import SimpleNamespace

import pytest

from nutmeg.utils.cuda_runtime import (
    arch_supported,
    capability_to_arch,
    compiled_arches,
    inspect_cuda_runtime,
)


class _FakeCuda:
    @staticmethod
    def is_available() -> bool:
        return False

    @staticmethod
    def device_count() -> int:
        return 0


class _FakeVoltaCuda:
    @staticmethod
    def is_available() -> bool:
        return True

    @staticmethod
    def device_count() -> int:
        return 1

    @staticmethod
    def get_device_capability(_index: int) -> tuple[int, int]:
        return (7, 0)

    @staticmethod
    def get_device_name(_index: int) -> str:
        return "Fake V100"

    @staticmethod
    def get_device_properties(_index: int) -> SimpleNamespace:
        return SimpleNamespace(total_memory=32 * 1024**3)

    @staticmethod
    def is_bf16_supported() -> bool:
        return True


def _fake_torch(arch_flags: str = "sm_70 sm_75") -> SimpleNamespace:
    return SimpleNamespace(
        __version__="2.6.0+cu118",
        version=SimpleNamespace(cuda="11.8"),
        _C=SimpleNamespace(_cuda_getArchFlags=lambda: arch_flags),
        cuda=_FakeCuda(),
    )


def test_capability_to_arch() -> None:
    assert capability_to_arch((7, 0)) == "sm_70"
    assert capability_to_arch((7, 5)) == "sm_75"
    assert capability_to_arch((9, 0)) == "sm_90"


def test_compiled_arches_are_normalized() -> None:
    assert compiled_arches(_fake_torch("sm_90 sm_70 sm_75")) == ("sm_70", "sm_75", "sm_90")


def test_cpu_side_compiled_arch_preflight() -> None:
    report = inspect_cuda_runtime(_fake_torch(), require_compiled_arch="sm_70")
    assert report.cuda_available is False
    assert report.compiled_arches == ("sm_70", "sm_75")


def test_missing_compiled_arch_fails_before_device_probe() -> None:
    with pytest.raises(RuntimeError, match="lacks sm_70"):
        inspect_cuda_runtime(_fake_torch("sm_75 sm_80"), require_compiled_arch="sm_70")


def test_require_cuda_rejects_login_node() -> None:
    with pytest.raises(RuntimeError, match="CUDA is required"):
        inspect_cuda_runtime(_fake_torch(), require_cuda=True)


def test_volta_rejects_emulated_bf16_support() -> None:
    torch = _fake_torch()
    torch.cuda = _FakeVoltaCuda()
    report = inspect_cuda_runtime(torch, require_cuda=True)
    assert report.device_arch == "sm_70"
    assert report.bf16_supported is False
    with pytest.raises(RuntimeError, match="does not support bf16"):
        inspect_cuda_runtime(torch, require_cuda=True, precision="bf16")


def test_ampere_bf16_representative_kernel_succeeds() -> None:
    import torch as real_torch

    seen_autocast_dtypes: list[object] = []

    class _FakeAmpereCuda:
        @staticmethod
        def is_available() -> bool:
            return True

        @staticmethod
        def device_count() -> int:
            return 1

        @staticmethod
        def get_device_capability(_index: int) -> tuple[int, int]:
            return (8, 0)

        @staticmethod
        def get_device_name(_index: int) -> str:
            return "Fake A100-SXM4-40GB"

        @staticmethod
        def get_device_properties(_index: int) -> SimpleNamespace:
            return SimpleNamespace(total_memory=40 * 1024**3)

        @staticmethod
        def is_bf16_supported() -> bool:
            return True

        @staticmethod
        def synchronize() -> None:
            return None

    def _fake_autocast(*, device_type: str, dtype: object, enabled: bool):
        assert device_type == "cuda"
        assert enabled is True
        seen_autocast_dtypes.append(dtype)
        return real_torch.autocast(device_type="cpu", dtype=real_torch.bfloat16, enabled=True)

    fake_torch = SimpleNamespace(
        __version__="2.6.0+cu124",
        version=SimpleNamespace(cuda="12.4"),
        _C=SimpleNamespace(_cuda_getArchFlags=lambda: "sm_80 sm_90"),
        cuda=_FakeAmpereCuda(),
        device=lambda _name: real_torch.device("cpu"),
        manual_seed=real_torch.manual_seed,
        nn=real_torch.nn,
        randint=real_torch.randint,
        bfloat16=real_torch.bfloat16,
        float16=real_torch.float16,
        autocast=_fake_autocast,
        isfinite=real_torch.isfinite,
    )
    report = inspect_cuda_runtime(
        fake_torch,
        require_cuda=True,
        precision="bf16",
        run_representative_kernel=True,
    )
    assert report.device_arch == "sm_80"
    assert report.bf16_supported is True
    assert report.representative_loss is not None and report.representative_loss > 0.0
    assert seen_autocast_dtypes == [real_torch.bfloat16]


def test_arch_support_follows_binary_compatibility_within_a_major() -> None:
    cu130 = ("sm_100", "sm_120", "sm_75", "sm_80", "sm_86", "sm_90")
    assert arch_supported("sm_89", cu130)  # L40S: runs sm_86 / sm_80 kernels
    assert arch_supported("sm_86", cu130)
    assert arch_supported("sm_75", cu130)
    assert not arch_supported("sm_70", cu130)  # V100 needs the Volta environment
    assert arch_supported("sm_70", ("sm_70", "sm_75"))
    assert not arch_supported("sm_80", ("sm_86", "sm_90"))  # a lower minor cannot run higher-minor code
    report = inspect_cuda_runtime(_fake_torch("sm_75 sm_80 sm_86 sm_90"), require_compiled_arch="sm_89")
    assert report.cuda_available is False
