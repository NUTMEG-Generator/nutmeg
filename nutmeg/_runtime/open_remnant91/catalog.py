"""Deterministic, opt-in residual-nucleus classes for the frozen nu_mu–Ar40 grammar."""

from dataclasses import dataclass
from functools import lru_cache
import math
from pathlib import Path

import torch

from nutmeg.data.nuclear_pdg import ion_pdg_code_from_AZ, ion_pdg_code_to_AZ
from nutmeg.data.remnant import load_ame2020_nuclear_masses

PROTON_MASS = 0.9382720745342353
NEUTRON_MASS = 0.9395654204788153
INITIAL = (18, 40, 0, 1)
MAX_TOKENS = 32


def _sums(tokens, zero, limit):
    states = {zero}
    yield states
    for _ in range(limit):
        states = {
            tuple(x + y for x, y in zip(state, token)) for state in states for token in tokens
        }
        yield states


@lru_cache(maxsize=None)
def _reachable(quanta, limit):
    # Separate exact token-count convolutions. Any such multiset can be
    # placed in the canonical token order, with the remaining slots padded.
    if any(b and (le or lm) for _, b, le, lm in quanta):
        raise ValueError("This grammar census requires baryon-free lepton tokens")
    hadrons = {(q, b) for q, b, le, lm in quanta if not (le or lm)}
    leptons = {(q, le, lm) for q, _, le, lm in quanta if le or lm}
    # charges[n] contains eligible lepton charges using AT MOST n tokens.
    charges = []
    seen = set()
    for states in _sums(leptons, (0, 0, 0), limit):
        seen.update(q for q, le, lm in states if (le, lm) == INITIAL[2:])
        charges.append(frozenset(seen))
    residuals = set()
    for n, states in enumerate(_sums(hadrons, (0, 0), limit)):
        for hadron_q, baryon in states:
            a = INITIAL[1] - baryon
            for lepton_q in charges[limit - n]:
                z = INITIAL[0] - hadron_q - lepton_q
                if a >= 0 and 0 <= z <= a:
                    residuals.add((a, z))
    return tuple(sorted(residuals))


def reachable_identities(token_quanta, max_tokens=MAX_TOKENS):
    """Enumerate quanta-only residual (A,Z) pairs before energy constraints."""
    if not 0 <= max_tokens <= MAX_TOKENS:
        raise ValueError("The native slot contract permits at most 32 ordinary particles")
    return _reachable(tuple(sorted(set(map(tuple, token_quanta)))), max_tokens)


def ame_extrapolated_identities(raw_path):
    """Read the AME atomic mass field, where '#' denotes extrapolation."""
    estimated = set()
    with open(raw_path, encoding="ascii") as source:
        for line in source:
            if len(line) >= 123 and line[9:14].strip().isdigit() and line[14:19].strip().isdigit():
                if "#" in line[106:123]:
                    estimated.add((int(line[14:19]), int(line[9:14])))
    if not estimated:
        raise ValueError("No extrapolation flags found in the AME2020 mass table")
    return frozenset(estimated)


@dataclass(frozen=True)
class OpenRemnantCatalog:
    pdg: torch.Tensor
    ref: torch.Tensor
    q: torch.Tensor
    nuc: torch.Tensor
    azcls: torch.Tensor
    nucA: torch.Tensor
    nucZ: torch.Tensor
    nucCls: torch.Tensor
    nucRef: torch.Tensor
    continuum_min: torch.Tensor
    ground_allowed: torch.Tensor
    proxy_class: torch.Tensor
    mass_source: tuple[str, ...]
    stock_size: int
    reachable: tuple[tuple[int, int], ...]


def build_catalog(stock_mapping, particle_q, *, ame_masses=None, estimated_az=None):
    """Keep old class IDs/masses; append new classes in ascending (A,Z).

    For a tabulated, non-extrapolated addition, the AME nuclear mass is its
    reference and continuum lower bound. Extrapolated and untabulated
    additions are continuum-only above the free-nucleon breakup threshold.
    Callers take the maximum with their native energy-dependent support floor.
    """
    if ame_masses is None:
        ame_masses = load_ame2020_nuclear_masses()
        if estimated_az is None:
            with Path(__file__).with_name("ame2020_extrapolated_az.csv").open() as source:
                estimated_az = {
                    tuple(map(int, line.split(","))) for line in source if not line.startswith("#")
                }
    estimated_az = set() if estimated_az is None else set(estimated_az)
    pdg = torch.as_tensor(stock_mapping["pdg"]).detach().cpu().long().tolist()
    ref = torch.as_tensor(stock_mapping["reference_mass"]).detach().cpu().double().tolist()
    if len(pdg) != len(ref):
        raise ValueError("Stock PDG and mass axes differ")
    stock_size = len(pdg)
    q = []
    az = {}
    mass_sources = ["stock"] * stock_size
    for class_id, code in enumerate(pdg):
        if code >= 1_000_000_000:
            a, z = ion_pdg_code_to_AZ(code)
            az[(a, z)] = class_id  # Preserve the stock last-ID Ar40 alias.
            q.append((z, a, 0, 0))
        else:
            q.append(tuple(particle_q[code]))
    if not az:
        raise ValueError("The stock catalog must include the original nucleus classes")
    reachable = reachable_identities(
        q[i] for i, code in enumerate(pdg) if code and code < 1_000_000_000
    )
    if not reachable or min(a for a, _ in reachable) < 2:
        raise ValueError("This grammar requires explicit light/no-remnant topology handling")

    stock_az = dict(az)
    continuum_min = [0.0] * stock_size
    ground_allowed = [code >= 1_000_000_000 for code in pdg]
    proxy = list(range(stock_size))
    for a, z in reachable:
        key = (a, z)
        if key in az:
            continue
        tabulated = key in ame_masses
        allow_ground = tabulated and key not in estimated_az
        mass = float(ame_masses[key]) if allow_ground else z * PROTON_MASS + (a - z) * NEUTRON_MASS
        if not math.isfinite(mass) or mass <= 0:
            raise ValueError(f"Invalid remnant reference mass for {key}")
        pdg.append(ion_pdg_code_from_AZ(a, z))
        ref.append(mass)
        q.append((z, a, 0, 0))
        az[key] = len(pdg) - 1
        continuum_min.append(mass)
        ground_allowed.append(allow_ground)
        mass_sources.append(
            "ame2020_tabulated"
            if allow_ground
            else "breakup_ame2020_extrapolated"
            if tabulated
            else "breakup_untabulated"
        )
        closest = min(
            stock_az, key=lambda item: (abs(item[0] - a), abs(item[1] - z), pdg[stock_az[item]])
        )
        proxy.append(stock_az[closest])

    a, z = (torch.tensor(column, dtype=torch.long) for column in zip(*az))
    classes = torch.tensor(list(az.values()), dtype=torch.long)
    azcls = torch.full((int(a.max()) + 1, int(z.max()) + 1), -1, dtype=torch.long)
    azcls[a, z] = classes
    pdg_tensor = torch.tensor(pdg, dtype=torch.long)
    ref_tensor = torch.tensor(ref, dtype=torch.double)
    return OpenRemnantCatalog(
        pdg=pdg_tensor,
        ref=ref_tensor,
        q=torch.tensor(q, dtype=torch.long),
        nuc=pdg_tensor >= 1_000_000_000,
        azcls=azcls,
        nucA=a,
        nucZ=z,
        nucCls=classes,
        nucRef=ref_tensor[classes],
        continuum_min=torch.tensor(continuum_min, dtype=torch.double),
        ground_allowed=torch.tensor(ground_allowed, dtype=torch.bool),
        proxy_class=torch.tensor(proxy, dtype=torch.long),
        mass_source=tuple(mass_sources),
        stock_size=stock_size,
        reachable=reachable,
    )
