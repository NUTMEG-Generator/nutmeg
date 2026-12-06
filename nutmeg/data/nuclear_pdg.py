from __future__ import annotations


def ion_pdg_code_to_AZ(pdg: int) -> tuple[int, int] | None:
    """Decode a PDG nuclear ion code into ``(A, Z)``.

    GENIE stores nuclear targets as standard PDG ion codes
    ``10LZZZAAAI``.  The validation and sampling paths must understand generic
    ion codes, not only the few named nuclei in the compact species table.
    """

    apdg = abs(int(pdg))
    if apdg < 1_000_000_000:
        return None
    A = (apdg // 10) % 1000
    Z = (apdg // 10_000) % 1000
    if A <= 0 or Z < 0 or Z > A:
        return None
    return int(A), int(Z)


def ion_pdg_code_from_AZ(A: int, Z: int, *, isomer: int = 0, strange: int = 0) -> int:
    """Encode a positive nuclear identity as a standard ``10LZZZAAAI`` PDG code."""

    A = int(A)
    Z = int(Z)
    isomer = int(isomer)
    strange = int(strange)
    if A <= 0 or Z < 0 or Z > A:
        raise ValueError(f"invalid nuclear identity A={A}, Z={Z}")
    if A > 999 or Z > 999 or not 0 <= isomer <= 9 or not 0 <= strange <= 9:
        raise ValueError(
            "nuclear PDG fields require A<=999, Z<=999, and single-digit L/I values"
        )
    return 1_000_000_000 + strange * 10_000_000 + Z * 10_000 + A * 10 + isomer


def ion_pdg_tensor_from_AZ(A, Z):
    """Vectorized positive-ion PDG encoding; invalid rows are returned as zero."""

    import torch

    A = torch.as_tensor(A)
    Z = torch.as_tensor(Z, device=A.device)
    if A.shape != Z.shape:
        raise ValueError("nuclear A and Z tensors must have identical shapes")
    A_long = A.to(dtype=torch.long)
    Z_long = Z.to(dtype=torch.long)
    valid = (
        (A_long > 0)
        & (A_long <= 999)
        & (Z_long >= 0)
        & (Z_long <= 999)
        & (Z_long <= A_long)
    )
    encoded = 1_000_000_000 + Z_long * 10_000 + A_long * 10
    return encoded.masked_fill(~valid, 0)


def ion_pdg_tensor_to_AZ(pdg, *, dtype=None, device=None):
    """Decode tensor PDG ion codes using exact CPU integer arithmetic.

    Some accelerators do not preserve large int64 PDG ion codes exactly for
    elementwise arithmetic.  Decode on CPU, then move the small A/Z tensors
    back to the requested device.
    """

    import torch

    source_device = pdg.device
    out_device = source_device if device is None else device
    out_dtype = torch.float32 if dtype is None else dtype
    pdg_cpu = pdg.detach().to(device="cpu", dtype=torch.long)
    apdg = pdg_cpu.abs()
    ion_A = torch.div(apdg, 10, rounding_mode="floor").remainder(1000)
    ion_Z = torch.div(apdg, 10_000, rounding_mode="floor").remainder(1000)
    ion = (apdg >= 1_000_000_000) & (ion_A > 0) & (ion_Z >= 0) & (ion_Z <= ion_A)
    sign = torch.where(pdg_cpu < 0, -1.0, 1.0)
    signed_A = sign * ion_A.to(dtype=torch.float32)
    signed_Z = sign * ion_Z.to(dtype=torch.float32)
    return (
        ion.to(device=out_device),
        signed_A.to(device=out_device, dtype=out_dtype),
        signed_Z.to(device=out_device, dtype=out_dtype),
    )
