"""PDG 10LZZZAAAI nuclear ion codes, 118 element symbols, and AME2020 nuclear masses."""
from __future__ import annotations

import importlib.resources
import json
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, Mapping

import numpy as np

from .constants import APPROX_NUCLEON_MASS_GEV, NEUTRON_MASS_GEV, PROTON_MASS_GEV

if TYPE_CHECKING:
    import torch

ELEMENT_SYMBOLS: tuple[str, ...] = (
    "",
    "H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne",
    "Na", "Mg", "Al", "Si", "P", "S", "Cl", "Ar", "K", "Ca",
    "Sc", "Ti", "V", "Cr", "Mn", "Fe", "Co", "Ni", "Cu", "Zn",
    "Ga", "Ge", "As", "Se", "Br", "Kr", "Rb", "Sr", "Y", "Zr",
    "Nb", "Mo", "Tc", "Ru", "Rh", "Pd", "Ag", "Cd", "In", "Sn",
    "Sb", "Te", "I", "Xe", "Cs", "Ba", "La", "Ce", "Pr", "Nd",
    "Pm", "Sm", "Eu", "Gd", "Tb", "Dy", "Ho", "Er", "Tm", "Yb",
    "Lu", "Hf", "Ta", "W", "Re", "Os", "Ir", "Pt", "Au", "Hg",
    "Tl", "Pb", "Bi", "Po", "At", "Rn", "Fr", "Ra", "Ac", "Th",
    "Pa", "U", "Np", "Pu", "Am", "Cm", "Bk", "Cf", "Es", "Fm",
    "Md", "No", "Lr", "Rf", "Db", "Sg", "Bh", "Hs", "Mt", "Ds",
    "Rg", "Cn", "Nh", "Fl", "Mc", "Lv", "Ts", "Og",
)
ELEMENT_Z_BY_SYMBOL: dict[str, int] = {
    symbol.lower(): z for z, symbol in enumerate(ELEMENT_SYMBOLS) if symbol
}

FALLBACK_NUCLEAR_MASSES: dict[tuple[int, int], float] = {
    (1, 1): PROTON_MASS_GEV,
    (1, 0): NEUTRON_MASS_GEV,
    (12, 6): 11.17486323534,
    (16, 8): 14.895080644952127,
    (39, 17): 36.28978279356098,
    (39, 18): 36.28582981771221,
    (40, 18): 37.21552621572881,
}


def ion_pdg_code_to_AZ(pdg: int) -> tuple[int, int] | None:
    """Decode a PDG nuclear ion code ``10LZZZAAAI`` into ``(A, Z)``."""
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
        raise ValueError("nuclear PDG fields require A<=999, Z<=999, and single-digit L/I values")
    return 1_000_000_000 + strange * 10_000_000 + Z * 10_000 + A * 10 + isomer


def ion_pdg_array_to_AZ(pdg: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Vectorized NumPy decode of ``10LZZZAAAI`` codes -> ``(is_ion, signed_A, signed_Z)``."""
    arr = np.asarray(pdg, dtype=np.int64)
    apdg = np.abs(arr)
    ion_A = (apdg // 10) % 1000
    ion_Z = (apdg // 10_000) % 1000
    is_ion = (apdg >= 1_000_000_000) & (ion_A > 0) & (ion_Z >= 0) & (ion_Z <= ion_A)
    sign = np.where(arr < 0, -1, 1)
    signed_A = np.where(is_ion, sign * ion_A, 0)
    signed_Z = np.where(is_ion, sign * ion_Z, 0)
    return is_ion, signed_A, signed_Z


def ion_pdg_array_from_AZ(A: Any, Z: Any) -> np.ndarray:
    """Vectorized NumPy positive-ion PDG encoding; invalid rows return zero."""
    a_arr = np.asarray(A, dtype=np.int64)
    z_arr = np.asarray(Z, dtype=np.int64)
    if a_arr.shape != z_arr.shape:
        raise ValueError("nuclear A and Z arrays must have identical shapes")
    valid = (a_arr > 0) & (a_arr <= 999) & (z_arr >= 0) & (z_arr <= 999) & (z_arr <= a_arr)
    encoded = 1_000_000_000 + z_arr * 10_000 + a_arr * 10
    return np.where(valid, encoded, 0)


def ion_pdg_tensor_from_AZ(A: Any, Z: Any) -> "torch.Tensor":
    """Vectorized PyTorch positive-ion PDG encoding; invalid rows return zero."""
    import torch

    A_t = torch.as_tensor(A)
    Z_t = torch.as_tensor(Z, device=A_t.device)
    if A_t.shape != Z_t.shape:
        raise ValueError("nuclear A and Z tensors must have identical shapes")
    A_long = A_t.to(dtype=torch.long)
    Z_long = Z_t.to(dtype=torch.long)
    valid = (A_long > 0) & (A_long <= 999) & (Z_long >= 0) & (Z_long <= 999) & (Z_long <= A_long)
    encoded = 1_000_000_000 + Z_long * 10_000 + A_long * 10
    return encoded.masked_fill(~valid, 0)


def ion_pdg_tensor_to_AZ(
    pdg: "torch.Tensor",
    *,
    dtype: "torch.dtype | None" = None,
    device: "torch.device | str | None" = None,
) -> tuple["torch.Tensor", "torch.Tensor", "torch.Tensor"]:
    """Decode tensor PDG ion codes using exact CPU int64 arithmetic."""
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


def target_AZ_from_pdg(pdg: int | float | np.integer | np.floating) -> tuple[int, int] | None:
    try:
        value = abs(int(pdg))
    except (TypeError, ValueError, OverflowError):
        return None
    if value == 2212:
        return 1, 1
    if value == 2112:
        return 1, 0
    return ion_pdg_code_to_AZ(value)


def target_label_from_AZ(A: int, Z: int) -> str:
    a, z = int(A), int(Z)
    if 0 <= z < len(ELEMENT_SYMBOLS) and ELEMENT_SYMBOLS[z]:
        return f"{ELEMENT_SYMBOLS[z]}{a}"
    return f"Z{z}{a}"


def target_label_from_pdg(pdg: int | float | np.integer | np.floating) -> str:
    try:
        value = int(pdg)
    except (TypeError, ValueError, OverflowError):
        return "unknown"
    az = target_AZ_from_pdg(value)
    if az is None:
        return str(value)
    a, z = az
    if 0 <= z < len(ELEMENT_SYMBOLS) and ELEMENT_SYMBOLS[z]:
        return f"{ELEMENT_SYMBOLS[z]}{a}"
    return f"Z{z}A{a}"


def target_pdg_from_label(value: str | int | float | np.integer | np.floating) -> int | None:
    if isinstance(value, (int, float, np.integer, np.floating)):
        try:
            return int(value)
        except (TypeError, ValueError, OverflowError):
            return None
    text = str(value).strip()
    if not text:
        return None
    if re.fullmatch(r"[Hh][-_\s]*1", text):
        return 2212
    try:
        return int(text)
    except ValueError:
        pass
    match = re.fullmatch(r"([A-Za-z]{1,3})[-_\s]*([0-9]{1,3})", text)
    if match is None:
        match = re.fullmatch(r"([0-9]{1,3})[-_\s]*([A-Za-z]{1,3})", text)
        if match is None:
            return None
        a = int(match.group(1))
        symbol = match.group(2)
    else:
        symbol = match.group(1)
        a = int(match.group(2))
    z = ELEMENT_Z_BY_SYMBOL.get(symbol.lower())
    if z is None or a <= 0 or z > a:
        return None
    return ion_pdg_code_from_AZ(a, z)


def nuclear_mass_key(A: int, Z: int) -> str:
    return f"A={int(A)},Z={int(Z)}"


def parse_nuclear_mass_key(key: str) -> tuple[int, int]:
    parts = dict(part.strip().split("=", maxsplit=1) for part in key.split(","))
    return int(parts["A"]), int(parts["Z"])


@lru_cache(maxsize=None)
def load_ame2020_nuclear_masses(path: str | Path | None = None) -> dict[tuple[int, int], float]:
    if path is not None:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    else:
        resource = importlib.resources.files("nutmeg").joinpath(
            "data", "reference", "ame2020", "nuclear_masses_ame2020.json"
        )
        payload = json.loads(resource.read_text(encoding="utf-8"))
    records = payload.get("records", payload)
    masses: dict[tuple[int, int], float] = {}
    for key, record in records.items():
        A, Z = parse_nuclear_mass_key(str(key))
        masses[(A, Z)] = float(record.get("nuclear_mass_GeV", record.get("mass_GeV")))
    return masses


@lru_cache(maxsize=1)
def load_ame2020_extrapolated_az(path: str | Path | None = None) -> frozenset[tuple[int, int]]:
    """Return the set of ``(A, Z)`` entries marked ``#`` (extrapolated) in AME2020."""
    if path is not None:
        text = Path(path).read_text(encoding="utf-8")
    else:
        resource = importlib.resources.files("nutmeg.physics").joinpath(
            "data", "ame2020_extrapolated_az.csv"
        )
        text = resource.read_text(encoding="utf-8")
    pairs: set[tuple[int, int]] = set()
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        a_str, z_str = stripped.split(",", maxsplit=1)
        pairs.add((int(a_str), int(z_str)))
    return frozenset(pairs)


def default_nuclear_masses() -> dict[tuple[int, int], float]:
    try:
        return load_ame2020_nuclear_masses()
    except (FileNotFoundError, KeyError, TypeError, ValueError, json.JSONDecodeError):
        return dict(FALLBACK_NUCLEAR_MASSES)


DEFAULT_NUCLEAR_MASSES: dict[tuple[int, int], float] = default_nuclear_masses()


def nuclear_masses_to_json(
    masses: Mapping[tuple[int, int], float] | None = None,
) -> dict[str, dict[str, object]]:
    masses = default_nuclear_masses() if masses is None else masses
    return {
        nuclear_mass_key(A, Z): {"mass_GeV": float(mass), "source": "AME2020 nuclear mass table"}
        for (A, Z), mass in masses.items()
    }


def ground_state_nuclear_mass(
    A: int,
    Z: int,
    masses: Mapping[tuple[int, int], float] | None = None,
    allow_approximation: bool = False,
) -> float:
    masses = default_nuclear_masses() if masses is None else masses
    key = (int(A), int(Z))
    if key in masses:
        return float(masses[key])
    if allow_approximation:
        return APPROX_NUCLEON_MASS_GEV * float(A)
    raise KeyError(f"missing nuclear mass for {nuclear_mass_key(A, Z)}")


@dataclass(frozen=True)
class RemnantMassLookup:
    """Tensorized nuclear-mass lookup with explicit validity provenance."""

    ground_mass_GeV: "torch.Tensor"
    valid_az: "torch.Tensor"
    present: "torch.Tensor"
    known_mass: "torch.Tensor"
    approximated: "torch.Tensor"
    valid_mass: "torch.Tensor"


@lru_cache(maxsize=1)
def _nuclear_mass_table_cpu() -> tuple["torch.Tensor", "torch.Tensor"]:
    import torch

    masses = default_nuclear_masses()
    max_A = max(512, *(int(A) for A, _Z in masses))
    max_Z = max(512, *(int(Z) for _A, Z in masses))
    table = torch.zeros(max_A + 1, max_Z + 1, dtype=torch.float64)
    known = torch.zeros(max_A + 1, max_Z + 1, dtype=torch.bool)
    for (A, Z), mass in masses.items():
        if 0 <= int(A) <= max_A and 0 <= int(Z) <= max_Z:
            table[int(A), int(Z)] = float(mass)
            known[int(A), int(Z)] = True
    return table, known


def _lookup_remnant_ground_mass_impl(
    A: Any,
    Z: Any,
    *,
    dtype: Any = None,
    allow_approximation: bool = False,
    approximation_mass_per_nucleon_GeV: float = APPROX_NUCLEON_MASS_GEV,
) -> RemnantMassLookup:
    import torch

    resolved_dtype = torch.float32 if dtype is None else dtype
    A_t = torch.as_tensor(A)
    Z_t = torch.as_tensor(Z, device=A_t.device)
    if A_t.shape != Z_t.shape:
        raise ValueError("remnant A and Z must have identical shapes")
    if resolved_dtype not in {torch.float16, torch.bfloat16, torch.float32, torch.float64}:
        raise ValueError("nuclear masses require a floating-point dtype")
    A_t = A_t.to(dtype=torch.long)
    Z_t = Z_t.to(dtype=torch.long)
    valid_az = (A_t >= 0) & (Z_t >= 0) & (Z_t <= A_t)
    present = valid_az & (A_t > 0)

    table_cpu, known_cpu = _nuclear_mass_table_cpu()
    table = table_cpu.to(device=A_t.device, dtype=resolved_dtype)
    known_table = known_cpu.to(device=A_t.device)
    in_range = (A_t >= 0) & (Z_t >= 0) & (A_t < table.shape[0]) & (Z_t < table.shape[1])
    safe_A = A_t.clamp(0, table.shape[0] - 1)
    safe_Z = Z_t.clamp(0, table.shape[1] - 1)
    known_mass = in_range & known_table[safe_A, safe_Z] & present
    exact_mass = table[safe_A, safe_Z]
    fallback_mass = float(approximation_mass_per_nucleon_GeV) * A_t.to(dtype=resolved_dtype).clamp_min(0)
    approximated = present & ~known_mass & bool(allow_approximation)
    valid_mass = known_mass | approximated
    ground_mass = torch.where(known_mass, exact_mass, fallback_mass)
    ground_mass = ground_mass.masked_fill(~valid_mass, 0.0)
    return RemnantMassLookup(
        ground_mass_GeV=ground_mass,
        valid_az=valid_az,
        present=present,
        known_mass=known_mass,
        approximated=approximated,
        valid_mass=valid_mass,
    )


def lookup_remnant_ground_mass(
    A: Any,
    Z: Any,
    *,
    dtype: Any = None,
    allow_approximation: bool = False,
    approximation_mass_per_nucleon_GeV: float = APPROX_NUCLEON_MASS_GEV,
) -> RemnantMassLookup:
    """Look up AME2020 ground masses outside TorchDynamo tracing."""
    import torch

    fn = torch.compiler.disable(_lookup_remnant_ground_mass_impl)
    return fn(
        A,
        Z,
        dtype=dtype,
        allow_approximation=allow_approximation,
        approximation_mass_per_nucleon_GeV=approximation_mass_per_nucleon_GeV,
    )


__all__ = [
    "DEFAULT_NUCLEAR_MASSES",
    "ELEMENT_SYMBOLS",
    "ELEMENT_Z_BY_SYMBOL",
    "FALLBACK_NUCLEAR_MASSES",
    "RemnantMassLookup",
    "default_nuclear_masses",
    "ground_state_nuclear_mass",
    "ion_pdg_array_from_AZ",
    "ion_pdg_array_to_AZ",
    "ion_pdg_code_from_AZ",
    "ion_pdg_code_to_AZ",
    "ion_pdg_tensor_from_AZ",
    "ion_pdg_tensor_to_AZ",
    "load_ame2020_extrapolated_az",
    "load_ame2020_nuclear_masses",
    "lookup_remnant_ground_mass",
    "nuclear_mass_key",
    "nuclear_masses_to_json",
    "parse_nuclear_mass_key",
    "target_AZ_from_pdg",
    "target_label_from_AZ",
    "target_label_from_pdg",
    "target_pdg_from_label",
]
