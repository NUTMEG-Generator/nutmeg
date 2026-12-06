"""Standalone neutrino-nucleus kinematic and topology observable calculations."""
from __future__ import annotations

import re

import numpy as np

from nutmeg.data.continuation import (
    CHARGED_LEPTON_BY_NEUTRINO,
    CHARGED_LEPTON_PDGS,
    LEPTON_PDGS,
    NEUTRINO_PDGS,
    PROCESS_METADATA_KEYS,
)
from nutmeg.data.vocab import default_species_table
from nutmeg.evaluation import fine_structure as _fine_structure
from nutmeg.mockexp.schema import Thresholds as MockexpThresholds

BEAM_LEPTON_ABS_PDGS = frozenset({11, 12, 13, 14, 15, 16})


def _properties_by_pdg() -> dict[int, dict[str, float]]:
    table = default_species_table()
    props: dict[int, dict[str, float]] = {}
    for record in table.records:
        pdg = int(record.pdg)
        if record.name == "DYNAMIC_NUCLEUS":
            continue
        props[pdg] = record.properties.to_dict()
    return props

PROTON = 2212
NEUTRON = 2112
GAMMA = 22
PIONS = {211, -211, 111}
KAONS = {321, -321, 311, -311, 130, 310}
OTHER = 999999999
CHARGED_LEPTONS = set(CHARGED_LEPTON_PDGS)
LEPTONS = set(LEPTON_PDGS)
NEUTRINOS = set(NEUTRINO_PDGS)
BEAM_LEPTONS = LEPTONS
NUCLEON_MASS_GEV = 0.9382720813
GEV_MINUS2_TO_1E38_CM2 = 0.3893793721e-27 / 1.0e-38
MOCKEXP_NOMINAL_THRESHOLDS = MockexpThresholds()
REMNANT_ATOM_GROUND_TOLERANCE_GEV = 2.0e-4
CLOSURE_Q99_TOLERANCE_GEV = 1.0e-4
ELEMENT_SYMBOLS = (
    "",
    "H",
    "He",
    "Li",
    "Be",
    "B",
    "C",
    "N",
    "O",
    "F",
    "Ne",
    "Na",
    "Mg",
    "Al",
    "Si",
    "P",
    "S",
    "Cl",
    "Ar",
    "K",
    "Ca",
    "Sc",
    "Ti",
    "V",
    "Cr",
    "Mn",
    "Fe",
    "Co",
    "Ni",
    "Cu",
    "Zn",
    "Ga",
    "Ge",
    "As",
    "Se",
    "Br",
    "Kr",
    "Rb",
    "Sr",
    "Y",
    "Zr",
    "Nb",
    "Mo",
    "Tc",
    "Ru",
    "Rh",
    "Pd",
    "Ag",
    "Cd",
    "In",
    "Sn",
    "Sb",
    "Te",
    "I",
    "Xe",
    "Cs",
    "Ba",
    "La",
    "Ce",
    "Pr",
    "Nd",
    "Pm",
    "Sm",
    "Eu",
    "Gd",
    "Tb",
    "Dy",
    "Ho",
    "Er",
    "Tm",
    "Yb",
    "Lu",
    "Hf",
    "Ta",
    "W",
    "Re",
    "Os",
    "Ir",
    "Pt",
    "Au",
    "Hg",
    "Tl",
    "Pb",
    "Bi",
    "Po",
    "At",
    "Rn",
    "Fr",
    "Ra",
    "Ac",
    "Th",
    "Pa",
    "U",
    "Np",
    "Pu",
    "Am",
    "Cm",
    "Bk",
    "Cf",
    "Es",
    "Fm",
    "Md",
    "No",
    "Lr",
    "Rf",
    "Db",
    "Sg",
    "Bh",
    "Hs",
    "Mt",
    "Ds",
    "Rg",
    "Cn",
    "Nh",
    "Fl",
    "Mc",
    "Lv",
    "Ts",
    "Og",
)
ELEMENT_Z_BY_SYMBOL = {symbol.lower(): z for z, symbol in enumerate(ELEMENT_SYMBOLS) if symbol}
PDG_PROPERTIES = _properties_by_pdg()

def _projectile_energy_from_initial_arrays(
    initial_pdg: np.ndarray, initial_p4: np.ndarray, initial_mask: np.ndarray
) -> np.ndarray:
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_p4 = np.asarray(initial_p4, dtype=np.float32)
    initial_mask = np.asarray(initial_mask, dtype=np.bool_)
    beam_mask = initial_mask & np.isin(np.abs(initial_pdg), list(BEAM_LEPTON_ABS_PDGS))
    has_beam = beam_mask.any(axis=1)
    first_active = np.argmax(initial_mask, axis=1)
    beam_idx = np.argmax(beam_mask, axis=1)
    idx = np.where(has_beam, beam_idx, first_active)
    return initial_p4[np.arange(initial_p4.shape[0]), idx, 0]


def _as_bool_float(value: np.ndarray) -> np.ndarray:
    return np.asarray(value, dtype=np.float32)


def _safe_divide(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    out = np.full(np.broadcast_shapes(np.shape(num), np.shape(den)), np.nan, dtype=np.float64)
    np.divide(num, den, out=out, where=np.asarray(den) != 0)
    return out


def _norm3(vec: np.ndarray) -> np.ndarray:
    return np.sqrt(np.square(vec).sum(axis=-1))


def _angle_deg(vec: np.ndarray, axis: np.ndarray) -> np.ndarray:
    p = _norm3(vec)
    a = _norm3(axis)
    dot = np.sum(vec * axis, axis=-1)
    cos = _safe_divide(dot, p * a)
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _opening_angle_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a_norm = _norm3(a)
    b_norm = _norm3(b)
    cos = _safe_divide(np.sum(a * b, axis=-1), a_norm * b_norm)
    cos = np.clip(cos, -1.0, 1.0)
    return np.degrees(np.arccos(cos))


def _transverse_to_axis(vec: np.ndarray, axis: np.ndarray) -> np.ndarray:
    axis_norm = _norm3(axis)
    unit = _safe_divide(axis, axis_norm[:, None])
    unit[~np.isfinite(unit)] = 0.0
    longitudinal = np.sum(vec * unit, axis=-1, keepdims=True) * unit
    return vec - longitudinal


def _phi_deg(vec: np.ndarray) -> np.ndarray:
    return np.degrees(np.arctan2(vec[..., 1], vec[..., 0]))


def _mass_for_pdgs(pdgs: np.ndarray) -> np.ndarray:
    out = np.zeros_like(np.asarray(pdgs, dtype=np.float64), dtype=np.float64)
    for pdg, props in PDG_PROPERTIES.items():
        out[np.asarray(pdgs) == pdg] = float(props["mass_GeV"])
    return out


def _nuclear_ion_AZ_from_pdg_abs(value: int) -> tuple[int, int] | None:
    if value < 1_000_000_000:
        return None
    a = (value // 10) % 1000
    z = (value // 10_000) % 1000
    if a <= 0 or z < 0 or z > a:
        return None
    return int(a), int(z)


def _quantum_for_pdgs(pdgs: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    pdgs = np.asarray(pdgs)
    shape = pdgs.shape
    charge = np.zeros(shape, dtype=np.float64)
    baryon = np.zeros(shape, dtype=np.float64)
    lep_e = np.zeros(shape, dtype=np.float64)
    lep_mu = np.zeros(shape, dtype=np.float64)
    lep_tau = np.zeros(shape, dtype=np.float64)
    for pdg, props in PDG_PROPERTIES.items():
        mask = pdgs == pdg
        if not np.any(mask):
            continue
        charge[mask] = float(props["charge_e"])
        baryon[mask] = float(props["baryon_number"])
        lep_e[mask] = float(props["lepton_number_e"])
        lep_mu[mask] = float(props["lepton_number_mu"])
        lep_tau[mask] = float(props["lepton_number_tau"])
    for pdg in np.unique(pdgs):
        value = int(pdg)
        az = _nuclear_ion_AZ_from_pdg_abs(abs(value))
        if az is None:
            continue
        a, z = az
        sign = -1.0 if value < 0 else 1.0
        mask = pdgs == value
        charge[mask] = sign * float(z)
        baryon[mask] = sign * float(a)
    return charge, baryon, lep_e, lep_mu, lep_tau


def _known_charge_baryon_mask(pdgs: np.ndarray) -> np.ndarray:
    pdgs = np.asarray(pdgs)
    known = (pdgs == 0) | ((pdgs != OTHER) & np.isin(pdgs, list(PDG_PROPERTIES)))
    for pdg in np.unique(pdgs):
        value = int(pdg)
        if _nuclear_ion_AZ_from_pdg_abs(abs(value)) is None:
            continue
        known[pdgs == value] = True
    return known


def target_AZ_from_pdg(pdg: int | float | np.integer | np.floating) -> tuple[int, int] | None:
    try:
        value = abs(int(pdg))
    except (TypeError, ValueError, OverflowError):
        return None
    if value == PROTON:
        return 1, 1
    if value == NEUTRON:
        return 1, 0
    return _nuclear_ion_AZ_from_pdg_abs(value)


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
    # ``target_label_from_pdg(PROTON)`` is H1, so preserve that round trip.
    # Electron mixed-target banks encode a free proton as PDG 2212 rather than
    # the generic ion code 1000010010; resolving H1 to the latter silently
    # removes the free-proton domain from target-filtered validation.
    if re.fullmatch(r"[Hh][-_\s]*1", text):
        return PROTON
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
    return 1_000_000_000 + int(z) * 10_000 + int(a) * 10


def _target_indices(initial_pdg: np.ndarray, initial_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    active = np.asarray(initial_mask, dtype=bool)
    beam = np.isin(initial_pdg, list(BEAM_LEPTONS)) & active
    candidates = active & ~beam
    valid = candidates.any(axis=1)
    indices = np.argmax(candidates, axis=1).astype(np.int64, copy=False)
    indices = np.where(valid, indices, -1)
    return indices, valid


def _target_metadata_from_initial(initial_pdg: np.ndarray, initial_mask: np.ndarray) -> dict[str, np.ndarray]:
    indices, valid = _target_indices(initial_pdg, initial_mask)
    rows = np.arange(initial_pdg.shape[0])
    safe_indices = np.where(valid, indices, 0)
    pdg = np.where(valid, initial_pdg[rows, safe_indices], 0).astype(np.int64, copy=False)
    target_A = np.full(pdg.shape, np.nan, dtype=np.float64)
    target_Z = np.full(pdg.shape, np.nan, dtype=np.float64)
    for idx, code in enumerate(pdg.tolist()):
        az = target_AZ_from_pdg(code)
        if az is None:
            continue
        a, z = az
        target_A[idx] = float(a)
        target_Z[idx] = float(z)
    target_N = target_A - target_Z
    return {
        "target_pdg": pdg.astype(np.float64),
        "target_A": target_A,
        "target_Z": target_Z,
        "target_N": target_N,
        "target_A_over_Z": _safe_divide(target_A, target_Z),
        "target_N_over_A": _safe_divide(target_N, target_A),
        "target_neutron_excess": _safe_divide(target_N - target_Z, target_A),
    }


def p4_from_pdg_p3_numpy(pdgs: np.ndarray, p3: np.ndarray) -> np.ndarray:
    mass = _mass_for_pdgs(pdgs)
    energy = np.sqrt(np.square(p3).sum(axis=-1) + np.square(mass))
    return np.concatenate((energy[..., None], p3), axis=-1).astype(np.float32)


def _beam_indices(initial_pdg: np.ndarray, initial_p4: np.ndarray, initial_mask: np.ndarray) -> np.ndarray:
    beam_mask = np.isin(initial_pdg, list(BEAM_LEPTONS)) & initial_mask
    masked_energy = np.where(beam_mask, initial_p4[..., 0], -np.inf)
    idx = np.argmax(masked_energy, axis=1)
    missing = ~np.isfinite(masked_energy[np.arange(initial_pdg.shape[0]), idx])
    if np.any(missing):
        fallback = np.where(initial_mask, initial_p4[..., 0], -np.inf)
        idx[missing] = np.argmax(fallback[missing], axis=1)
    return idx


def _continuation_pdgs_for_beam(beam_pdg: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    beam = np.asarray(beam_pdg, dtype=np.int64)
    charged = np.zeros(beam.shape, dtype=np.int64)
    neutral = np.zeros(beam.shape, dtype=np.int64)
    for pdg in np.unique(beam):
        value = int(pdg)
        mask = beam == value
        if value in NEUTRINOS:
            charged[mask] = int(CHARGED_LEPTON_BY_NEUTRINO[value])
            neutral[mask] = value
        elif value in CHARGED_LEPTONS:
            charged[mask] = value
    return charged, neutral


def _select_outgoing_continuation(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    charged_pdg: np.ndarray,
    neutral_pdg: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if final_pdg.shape[1] == 0:
        n = final_pdg.shape[0]
        return (
            np.full((n, 4), np.nan, dtype=np.float64),
            np.ones(n, dtype=bool),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=np.int64),
            np.zeros(n, dtype=bool),
            np.zeros(n, dtype=bool),
        )
    candidate = final_mask & np.isin(final_pdg, list(LEPTONS))
    count = candidate.sum(axis=1)
    p = _norm3(final_p4[..., 1:4])
    score = np.where(candidate, p, -np.inf)
    idx = np.argmax(score, axis=1)
    selected = final_p4[np.arange(final_pdg.shape[0]), idx].astype(np.float64)
    selected_pdg = final_pdg[np.arange(final_pdg.shape[0]), idx].astype(np.int64)
    selected[count == 0] = np.nan
    selected_pdg[count == 0] = 0
    selected_charged = (charged_pdg != 0) & (selected_pdg == charged_pdg)
    selected_neutral = (neutral_pdg != 0) & (selected_pdg == neutral_pdg)
    return selected, count == 0, count > 1, selected_pdg, selected_charged, selected_neutral


def _mockexp_nominal_cc0pi1p_mask(
    beam_pdg: np.ndarray,
    continuation_cc_like: np.ndarray,
    continuation_p: np.ndarray,
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
) -> np.ndarray:
    """Return the nominal mockexp CC0pi1p selection on padded event arrays.

    Neutrino beams keep the historical definition exactly: CC-like continuation,
    a lepton above threshold, one proton and no pions above their thresholds.

    Charged-lepton beams (the electron-scattering programme) take the same
    thresholds but drop the CC-like requirement, which has no meaning in ``e,e'p``
    - the continuation is always the scattered beam lepton. Without this branch
    the selection is empty for an electron beam, so every ``cc0pi1p_*`` observable
    is all-NaN and its plots are silently skipped.
    """
    momentum = _norm3(final_p4[..., 1:4])
    proton_count = (
        final_mask
        & (final_pdg == PROTON)
        & (momentum >= MOCKEXP_NOMINAL_THRESHOLDS.proton_momentum_min)
    ).sum(axis=1)
    pion_count = (
        final_mask
        & np.isin(final_pdg, list(PIONS))
        & (momentum >= MOCKEXP_NOMINAL_THRESHOLDS.pion_momentum_min)
    ).sum(axis=1)
    beam = np.asarray(beam_pdg, dtype=np.int64)
    neutrino_beam = np.isin(beam, list(NEUTRINOS)) & np.asarray(continuation_cc_like, dtype=bool)
    charged_lepton_beam = np.isin(beam, list(CHARGED_LEPTONS))
    return (
        (neutrino_beam | charged_lepton_beam)
        & (np.asarray(continuation_p, dtype=np.float64) >= MOCKEXP_NOMINAL_THRESHOLDS.lepton_momentum_min)
        & (proton_count == 1)
        & (pion_count == 0)
    )


def _leading_p4(final_pdg: np.ndarray, final_p4: np.ndarray, final_mask: np.ndarray, pdgs: set[int]) -> tuple[np.ndarray, np.ndarray]:
    n = final_pdg.shape[0]
    out = np.full((n, 4), np.nan, dtype=np.float64)
    if final_pdg.shape[1] == 0:
        return out, np.zeros(n, dtype=bool)
    mask = final_mask & np.isin(final_pdg, list(pdgs))
    p = _norm3(final_p4[..., 1:4])
    score = np.where(mask, p, -np.inf)
    idx = np.argmax(score, axis=1)
    found = np.isfinite(score[np.arange(n), idx])
    out[found] = final_p4[np.arange(n), idx][found].astype(np.float64)
    return out, found


def _leading(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    pdgs: set[int],
    beam_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    if final_pdg.shape[1] == 0:
        n = final_pdg.shape[0]
        return np.full(n, np.nan, dtype=np.float64), np.full(n, np.nan, dtype=np.float64)
    mask = final_mask & np.isin(final_pdg, list(pdgs))
    p = _norm3(final_p4[..., 1:4])
    score = np.where(mask, p, -np.inf)
    idx = np.argmax(score, axis=1)
    found = np.isfinite(score[np.arange(final_pdg.shape[0]), idx])
    lead_p = np.full(final_pdg.shape[0], np.nan, dtype=np.float64)
    lead_theta = np.full(final_pdg.shape[0], np.nan, dtype=np.float64)
    if np.any(found):
        vec = final_p4[np.arange(final_pdg.shape[0]), idx, 1:4].astype(np.float64)
        axis = beam_axis
        lead_p[found] = _norm3(vec)[found]
        lead_theta[found] = _angle_deg(vec, axis)[found]
    return lead_p, lead_theta


def _ranked_particle_p4(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    pdgs: set[int],
    *,
    rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    if rank < 1:
        raise ValueError("rank must be >= 1")
    n = final_pdg.shape[0]
    if final_pdg.shape[1] == 0:
        return np.full((n, 4), np.nan, dtype=np.float64), np.zeros(n, dtype=bool)
    mask = final_mask & np.isin(final_pdg, list(pdgs))
    p = _norm3(final_p4[..., 1:4])
    score = np.where(mask, p, -np.inf)
    if rank > score.shape[1]:
        return np.full((n, 4), np.nan, dtype=np.float64), np.zeros(n, dtype=bool)
    order = np.argsort(-score, axis=1)
    ranked_idx = order[:, rank - 1]
    ranked_score = score[np.arange(n), ranked_idx]
    found = np.isfinite(ranked_score)
    out = np.full((n, 4), np.nan, dtype=np.float64)
    if np.any(found):
        out[found] = final_p4[np.arange(n), ranked_idx][found].astype(np.float64)
    return out, found


def _ranked_particle(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    pdgs: set[int],
    beam_axis: np.ndarray,
    *,
    rank: int,
) -> tuple[np.ndarray, np.ndarray]:
    ranked_p4, found = _ranked_particle_p4(final_pdg, final_p4, final_mask, pdgs, rank=rank)
    n = final_pdg.shape[0]
    out_p = np.full(n, np.nan, dtype=np.float64)
    out_theta = np.full(n, np.nan, dtype=np.float64)
    if np.any(found):
        vec = ranked_p4[:, 1:4]
        out_p[found] = _norm3(vec)[found]
        out_theta[found] = _angle_deg(vec, beam_axis)[found]
    return out_p, out_theta


def _top_hadron_momentum_fractions(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    *,
    max_rank: int = 3,
) -> dict[str, np.ndarray]:
    hadron_pdgs = {PROTON, NEUTRON, OTHER, *PIONS, *KAONS}
    mask = final_mask & np.isin(final_pdg, list(hadron_pdgs))
    p = np.where(mask, _norm3(final_p4[..., 1:4]), 0.0)
    ordered = np.sort(p, axis=1)[:, ::-1]
    total = p.sum(axis=1)
    out: dict[str, np.ndarray] = {}
    for rank in range(1, max_rank + 1):
        top_sum = ordered[:, :rank].sum(axis=1)
        out[f"top{rank}_hadron_momentum_fraction"] = np.divide(
            top_sum,
            total,
            out=np.full_like(total, np.nan, dtype=np.float64),
            where=total > 0.0,
        )
    out["leading_hadron_momentum_fraction"] = out.pop("top1_hadron_momentum_fraction")
    return out


def _spectra(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    final_mask: np.ndarray,
    pdgs: set[int],
    beam_axis: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    mask = final_mask & np.isin(final_pdg, list(pdgs))
    if not np.any(mask):
        return np.asarray([], dtype=np.float64), np.asarray([], dtype=np.float64)
    vec = final_p4[..., 1:4][mask].astype(np.float64)
    axis = np.broadcast_to(beam_axis[:, None, :], final_p4[..., 1:4].shape)[mask].astype(np.float64)
    return _norm3(vec), _angle_deg(vec, axis)


def observables_from_arrays(
    initial_pdg: np.ndarray,
    initial_p4: np.ndarray,
    final_pdg: np.ndarray,
    final_p4: np.ndarray | None = None,
    final_p3: np.ndarray | None = None,
    final_mask: np.ndarray | None = None,
    initial_mask: np.ndarray | None = None,
    remnant_present: np.ndarray | None = None,
    remnant_A: np.ndarray | None = None,
    remnant_Z: np.ndarray | None = None,
    remnant_N: np.ndarray | None = None,
    remnant_ground_mass: np.ndarray | None = None,
    remnant_p3: np.ndarray | None = None,
    remnant_p4: np.ndarray | None = None,
    remnant_excitation: np.ndarray | None = None,
    remnant_atom_mask: np.ndarray | None = None,
    remnant_atom_probability: np.ndarray | None = None,
    remnant_atom_eligible: np.ndarray | None = None,
    p4_residual: np.ndarray | None = None,
    remnant_valid_AZ: np.ndarray | None = None,
    remnant_valid_closure: np.ndarray | None = None,
    remnant_mass_approximated: np.ndarray | None = None,
    metadata: dict[str, np.ndarray] | None = None,
    fine_structure: bool = False,
) -> dict[str, np.ndarray]:
    initial_pdg = np.asarray(initial_pdg, dtype=np.int64)
    initial_p4 = np.asarray(initial_p4, dtype=np.float64)
    final_pdg = np.asarray(final_pdg, dtype=np.int64)
    n = int(initial_pdg.shape[0])
    if initial_mask is None:
        initial_mask = np.ones(initial_pdg.shape, dtype=bool)
    else:
        initial_mask = np.asarray(initial_mask, dtype=bool)
    if final_mask is None:
        final_mask = final_pdg != 0
    else:
        final_mask = np.asarray(final_mask, dtype=bool)
    if final_p4 is None:
        if final_p3 is None:
            final_p3 = np.zeros((*final_pdg.shape, 3), dtype=np.float32)
        final_p4 = p4_from_pdg_p3_numpy(final_pdg, np.asarray(final_p3, dtype=np.float64))
    final_p4 = np.asarray(final_p4, dtype=np.float64)

    beam_idx = _beam_indices(initial_pdg, initial_p4, initial_mask)
    beam_pdg = initial_pdg[np.arange(n), beam_idx]
    beam_p4 = initial_p4[np.arange(n), beam_idx]
    initial_sum_p4 = (initial_p4 * initial_mask[..., None]).sum(axis=1)
    target_metadata = _target_metadata_from_initial(initial_pdg, initial_mask)
    beam_axis = beam_p4[:, 1:4]
    fallback_axis = np.asarray([0.0, 0.0, 1.0], dtype=np.float64)
    beam_axis[_norm3(beam_axis) <= 1.0e-12] = fallback_axis

    charged_continuation_pdg, neutral_continuation_pdg = _continuation_pdgs_for_beam(beam_pdg)
    (
        continuation_p4,
        missing_continuation,
        extra_continuation,
        observed_continuation_pdg,
        continuation_cc_like,
        continuation_nc_like,
    ) = _select_outgoing_continuation(
        final_pdg,
        final_p4,
        final_mask,
        charged_continuation_pdg,
        neutral_continuation_pdg,
    )
    continuation_vec = continuation_p4[:, 1:4]
    lepton_p = _norm3(continuation_vec)
    lepton_pt = _norm3(continuation_vec[:, :2])
    lepton_theta = _angle_deg(continuation_vec, beam_axis)
    lepton_costheta = np.cos(np.radians(lepton_theta))
    lepton_phi = _phi_deg(continuation_vec)

    q4 = beam_p4 - continuation_p4
    omega = q4[:, 0]
    q = _norm3(q4[:, 1:4])
    Q2 = q**2 - omega**2
    W2 = NUCLEON_MASS_GEV**2 + 2.0 * NUCLEON_MASS_GEV * omega - Q2
    W_leptonic = np.where(W2 >= 0.0, np.sqrt(np.maximum(W2, 0.0)), np.nan)
    x = _safe_divide(Q2, 2.0 * NUCLEON_MASS_GEV * omega)
    y = _safe_divide(omega, beam_p4[:, 0])

    multiplicity = final_mask.sum(axis=1).astype(np.float64)
    n_p = (final_mask & (final_pdg == PROTON)).sum(axis=1).astype(np.float64)
    n_n = (final_mask & (final_pdg == NEUTRON)).sum(axis=1).astype(np.float64)
    n_pi = (final_mask & np.isin(final_pdg, list(PIONS))).sum(axis=1).astype(np.float64)
    n_gamma = (final_mask & (final_pdg == GAMMA)).sum(axis=1).astype(np.float64)
    n_k = (final_mask & np.isin(final_pdg, list(KAONS))).sum(axis=1).astype(np.float64)
    n_other = (final_mask & (final_pdg == OTHER)).sum(axis=1).astype(np.float64)
    lepton_like = final_mask & np.isin(final_pdg, list(LEPTONS))
    inferred_continuation_pdg = observed_continuation_pdg
    hadron_mask = final_mask & ~lepton_like
    h_visible_E = np.where(hadron_mask, final_p4[..., 0], 0.0).sum(axis=1)
    sum_visible_p3 = np.where(hadron_mask[..., None], final_p4[..., 1:4], 0.0).sum(axis=1)
    sum_visible_p = _norm3(sum_visible_p3)
    sum_visible_pt = _norm3(sum_visible_p3[:, :2])
    sum_visible_theta = _angle_deg(sum_visible_p3, beam_axis)
    leading_proton_p4, has_leading_proton = _leading_p4(final_pdg, final_p4, final_mask, {PROTON})
    proton_mass = _mass_for_pdgs(np.full(n, PROTON, dtype=np.int64))
    leading_proton_kinetic_E = leading_proton_p4[:, 0] - proton_mass
    missing_momentum_vec = leading_proton_p4[:, 1:4] - q4[:, 1:4]
    proton_observable_mask = has_leading_proton & np.isfinite(missing_momentum_vec).all(axis=1)
    missing_energy = np.where(proton_observable_mask, omega - leading_proton_kinetic_E, np.nan)
    missing_momentum = np.where(proton_observable_mask, _norm3(missing_momentum_vec), np.nan)

    continuation_t = _transverse_to_axis(continuation_vec, beam_axis)
    proton_t = _transverse_to_axis(leading_proton_p4[:, 1:4], beam_axis)
    delta_pT_vec = continuation_t + proton_t
    tki_norms_valid = (_norm3(continuation_t) > 1.0e-12) & (_norm3(proton_t) > 1.0e-12)
    delta_pT_norm = _norm3(delta_pT_vec)
    delta_pT = np.where(proton_observable_mask, delta_pT_norm, np.nan)
    delta_phi_T = np.where(
        proton_observable_mask & tki_norms_valid,
        _opening_angle_deg(-continuation_t, proton_t),
        np.nan,
    )
    delta_alpha_T = np.where(
        proton_observable_mask & (_norm3(continuation_t) > 1.0e-12) & (delta_pT_norm > 1.0e-12),
        _opening_angle_deg(-continuation_t, delta_pT_vec),
        np.nan,
    )
    cc0pi1p_mask = _mockexp_nominal_cc0pi1p_mask(
        beam_pdg,
        continuation_cc_like,
        lepton_p,
        final_pdg,
        final_p4,
        final_mask,
    )

    remnant_present = np.zeros(n, dtype=bool) if remnant_present is None else np.asarray(remnant_present, dtype=bool)
    remnant_A = np.zeros(n, dtype=np.float64) if remnant_A is None else np.asarray(remnant_A, dtype=np.float64)
    remnant_Z = np.zeros(n, dtype=np.float64) if remnant_Z is None else np.asarray(remnant_Z, dtype=np.float64)
    remnant_N = np.zeros(n, dtype=np.float64) if remnant_N is None else np.asarray(remnant_N, dtype=np.float64)
    remnant_ground_mass = np.zeros(n, dtype=np.float64) if remnant_ground_mass is None else np.asarray(remnant_ground_mass, dtype=np.float64)
    remnant_excitation = np.zeros(n, dtype=np.float64) if remnant_excitation is None else np.asarray(remnant_excitation, dtype=np.float64)
    remnant_p3 = np.zeros((n, 3), dtype=np.float64) if remnant_p3 is None else np.asarray(remnant_p3, dtype=np.float64)
    remnant_valid_AZ = remnant_present if remnant_valid_AZ is None else np.asarray(remnant_valid_AZ, dtype=bool)
    remnant_valid_closure = np.ones(n, dtype=bool) if remnant_valid_closure is None else np.asarray(remnant_valid_closure, dtype=bool)
    remnant_mass_approximated = (
        np.zeros(n, dtype=bool) if remnant_mass_approximated is None else np.asarray(remnant_mass_approximated, dtype=bool)
    )
    final_sum_p4 = np.where(final_mask[..., None], final_p4, 0.0).sum(axis=1)
    if remnant_p4 is None:
        remnant_energy = initial_sum_p4[:, 0] - final_sum_p4[:, 0]
        remnant_p4 = np.concatenate((remnant_energy[:, None], remnant_p3), axis=1)
    else:
        remnant_p4 = np.asarray(remnant_p4, dtype=np.float64)
        remnant_p3 = remnant_p4[:, 1:4]
    remnant_p4 = np.where(remnant_present[:, None], remnant_p4, 0.0)
    remnant_m2 = np.square(remnant_p4[:, 0]) - np.square(remnant_p4[:, 1:4]).sum(axis=1)
    remnant_missing_mass = np.sqrt(np.maximum(remnant_m2, 0.0))
    remnant_missing_mass_minus_ground = remnant_missing_mass - remnant_ground_mass
    closure = initial_sum_p4 - final_sum_p4 - remnant_p4
    if p4_residual is None:
        p4_residual = closure
    else:
        p4_residual = np.asarray(p4_residual, dtype=np.float64)
    p4_residual_norm = np.sqrt(np.square(p4_residual[:, 0]) + np.square(p4_residual[:, 1:4]).sum(axis=1))
    closure_norm = np.sqrt(np.square(closure[:, 0]) + np.square(closure[:, 1:4]).sum(axis=1))
    # ``remnant_valid_closure`` is a remnant-chart flag in stored H5 rows.  A
    # physical A=Z=0 event has no remnant chart at all, and older H5s therefore
    # store the flag as false even when the visible final state closes exactly.
    # Judge those visible-only rows by their actual four-vector residual while
    # retaining the stored physical-remnant verdict for A>0 rows.  This also
    # keeps genuinely impossible/no-hadron A=0 generations visible as failures.
    invalid_remnant_closure = np.where(
        remnant_present,
        ~remnant_valid_closure,
        closure_norm > CLOSURE_Q99_TOLERANCE_GEV,
    )

    init_q, init_b, init_le, init_lm, init_lt = _quantum_for_pdgs(initial_pdg)
    fin_q, fin_b, fin_le, fin_lm, fin_lt = _quantum_for_pdgs(final_pdg)
    init_q_sum = (init_q * initial_mask).sum(axis=1)
    init_b_sum = (init_b * initial_mask).sum(axis=1)
    init_le_sum = (init_le * initial_mask).sum(axis=1)
    init_lm_sum = (init_lm * initial_mask).sum(axis=1)
    init_lt_sum = (init_lt * initial_mask).sum(axis=1)
    fin_q_sum = (fin_q * final_mask).sum(axis=1)
    fin_b_sum = (fin_b * final_mask).sum(axis=1)
    fin_le_sum = (fin_le * final_mask).sum(axis=1)
    fin_lm_sum = (fin_lm * final_mask).sum(axis=1)
    fin_lt_sum = (fin_lt * final_mask).sum(axis=1)
    remnant_charge = np.where(remnant_present, remnant_Z, 0.0)
    remnant_baryon = np.where(remnant_present, remnant_A, 0.0)
    unknown_charge_baryon = (
        ((~_known_charge_baryon_mask(initial_pdg)) & initial_mask).any(axis=1)
        | ((~_known_charge_baryon_mask(final_pdg)) & final_mask).any(axis=1)
    )
    charge_residual = init_q_sum - fin_q_sum - remnant_charge
    baryon_residual = init_b_sum - fin_b_sum - remnant_baryon
    charge_residual = np.where(unknown_charge_baryon, np.nan, charge_residual)
    baryon_residual = np.where(unknown_charge_baryon, np.nan, baryon_residual)

    out: dict[str, np.ndarray] = {
        "lepton_p": lepton_p,
        "lepton_theta_deg": lepton_theta,
        "lepton_costheta": lepton_costheta,
        "lepton_phi_deg": lepton_phi,
        "lepton_pt": lepton_pt,
        "lepton_pz": continuation_vec[:, 2],
        "omega": omega,
        "q": q,
        "Q2": Q2,
        "W_leptonic": W_leptonic,
        "x": x,
        "y": y,
        "projectile_pdg": beam_pdg.astype(np.float64),
        "projectile_energy_GeV": beam_p4[:, 0],
        "multiplicity": multiplicity,
        "n_p": n_p,
        "n_n": n_n,
        "n_pi": n_pi,
        "n_gamma": n_gamma,
        "n_k": n_k,
        "n_other": n_other,
        "h_visible_E": h_visible_E,
        "sum_visible_p": sum_visible_p,
        "sum_visible_pt": sum_visible_pt,
        "sum_visible_pz": sum_visible_p3[:, 2],
        "sum_visible_theta_deg": sum_visible_theta,
        "missing_energy": missing_energy,
        "missing_momentum": missing_momentum,
        "delta_pT": delta_pT,
        "delta_phi_T_deg": delta_phi_T,
        "delta_alpha_T_deg": delta_alpha_T,
        "cc0pi1p_delta_pT": np.where(cc0pi1p_mask, delta_pT, np.nan),
        "cc0pi1p_delta_phi_T_deg": np.where(cc0pi1p_mask, delta_phi_T, np.nan),
        "cc0pi1p_delta_alpha_T_deg": np.where(cc0pi1p_mask, delta_alpha_T, np.nan),
        "topology_0pi": _as_bool_float(n_pi == 0),
        "topology_1pi": _as_bool_float(n_pi == 1),
        "topology_multi_pi": _as_bool_float(n_pi >= 2),
        "topology_Np": _as_bool_float(n_p >= 1),
        "topology_1p0pi": _as_bool_float((n_p == 1) & (n_pi == 0)),
        "topology_multip0pi": _as_bool_float((n_p >= 2) & (n_pi == 0)),
        "topology_qe_like": _as_bool_float((n_pi == 0) & (n_p + n_n + n_gamma <= 2) & ~missing_continuation),
        "topology_photon_rich": _as_bool_float(n_gamma >= 2),
        "topology_neutron_rich": _as_bool_float(n_n > n_p),
        "topology_other": _as_bool_float(n_other > 0),
        "charged_continuation_pdg": charged_continuation_pdg.astype(np.float64),
        "neutral_continuation_pdg": neutral_continuation_pdg.astype(np.float64),
        "observed_continuation_pdg": observed_continuation_pdg.astype(np.float64),
        "inferred_continuation_pdg": inferred_continuation_pdg.astype(np.float64),
        "valid_continuation": _as_bool_float(~missing_continuation),
        "missing_continuation": _as_bool_float(missing_continuation),
        "extra_continuation": _as_bool_float(extra_continuation),
        "continuation_cc_like": _as_bool_float(continuation_cc_like),
        "continuation_nc_like": _as_bool_float(continuation_nc_like),
        "negative_omega": _as_bool_float(omega < 0.0),
        "negative_y": _as_bool_float(y < 0.0),
        "empty_event": _as_bool_float(multiplicity == 0),
        "near_empty_event": _as_bool_float(multiplicity <= 1),
        "remnant_present": _as_bool_float(remnant_present),
        "remnant_A": np.where(remnant_present, remnant_A, np.nan),
        "remnant_Z": np.where(remnant_present, remnant_Z, np.nan),
        "remnant_N": np.where(remnant_present, remnant_N, np.nan),
        "remnant_px": np.where(remnant_present, remnant_p4[:, 1], np.nan),
        "remnant_py": np.where(remnant_present, remnant_p4[:, 2], np.nan),
        "remnant_pz": np.where(remnant_present, remnant_p4[:, 3], np.nan),
        "remnant_pt": np.where(remnant_present, _norm3(remnant_p4[:, 1:3]), np.nan),
        "remnant_E": np.where(remnant_present, remnant_p4[:, 0], np.nan),
        "remnant_mass": np.where(remnant_present, np.sqrt(np.maximum(remnant_m2, 0.0)), np.nan),
        "remnant_p": np.where(remnant_present, _norm3(remnant_p3), np.nan),
        "remnant_theta_deg": np.where(remnant_present, _angle_deg(remnant_p3, beam_axis), np.nan),
        "remnant_excitation": np.where(remnant_present, remnant_excitation, np.nan),
        "remnant_missing_mass": np.where(remnant_present, remnant_missing_mass, np.nan),
        "remnant_missing_mass_minus_ground": np.where(remnant_present, remnant_missing_mass_minus_ground, np.nan),
        "invalid_remnant_AZ": _as_bool_float(~remnant_valid_AZ),
        "invalid_remnant_closure": _as_bool_float(invalid_remnant_closure),
        "remnant_mass_approximated": _as_bool_float(remnant_mass_approximated),
        "closure_E": closure[:, 0],
        "closure_px": closure[:, 1],
        "closure_py": closure[:, 2],
        "closure_pz": closure[:, 3],
        "closure_norm": closure_norm,
        "p4_residual_E": p4_residual[:, 0],
        "p4_residual_px": p4_residual[:, 1],
        "p4_residual_py": p4_residual[:, 2],
        "p4_residual_pz": p4_residual[:, 3],
        "p4_residual_norm": p4_residual_norm,
        "charge_residual": charge_residual,
        "baryon_residual": baryon_residual,
        "lepton_e_residual": init_le_sum - fin_le_sum,
        "lepton_mu_residual": init_lm_sum - fin_lm_sum,
        "lepton_tau_residual": init_lt_sum - fin_lt_sum,
        "has_nonfinite": _as_bool_float(~np.isfinite(final_p4).all(axis=(1, 2)) | ~np.isfinite(remnant_p4).all(axis=1)),
        "has_negative_energy": _as_bool_float((np.where(final_mask, final_p4[..., 0], 0.0) < 0.0).any(axis=1) | (remnant_p4[:, 0] < 0.0)),
        **target_metadata,
    }

    # Exact ordered-CM tensor-table generation serializes the sampled Bernoulli
    # branch. Preserve it in observable caches instead of reconstructing the
    # atom decision from a continuous coordinate. Truth H5 and legacy caches do
    # not have these fields; the plotting helpers document and apply their
    # closure-mass/excitation fallback explicitly.
    if remnant_atom_mask is not None:
        atom_mask = np.asarray(remnant_atom_mask, dtype=bool).reshape(-1)
        if atom_mask.size == n:
            out["remnant_atom_mask"] = _as_bool_float(atom_mask & remnant_present)
    if remnant_atom_probability is not None:
        atom_probability = np.asarray(remnant_atom_probability, dtype=np.float64).reshape(-1)
        if atom_probability.size == n:
            out["remnant_atom_probability"] = np.where(
                remnant_present,
                atom_probability,
                np.nan,
            )
    if remnant_atom_eligible is not None:
        atom_eligible = np.asarray(remnant_atom_eligible, dtype=bool).reshape(-1)
        if atom_eligible.size == n:
            out["remnant_atom_eligible"] = _as_bool_float(atom_eligible & remnant_present)

    for prefix, pdgs in (
        ("p", {PROTON}),
        ("n", {NEUTRON}),
        ("pi", PIONS),
        ("pi_plus", {211}),
        ("pi_minus", {-211}),
        ("pi0", {111}),
        ("gamma", {GAMMA}),
        ("k", KAONS),
    ):
        lead_p, lead_theta = _leading(final_pdg, final_p4, final_mask, pdgs, beam_axis)
        lead_p4, lead_found = _leading_p4(final_pdg, final_p4, final_mask, pdgs)
        all_p, all_theta = _spectra(final_pdg, final_p4, final_mask, pdgs, beam_axis)
        out[f"leading_{prefix}_p"] = lead_p
        out[f"leading_{prefix}_theta_deg"] = lead_theta
        out[f"leading_{prefix}_px"] = np.where(lead_found, lead_p4[:, 1], np.nan)
        out[f"leading_{prefix}_py"] = np.where(lead_found, lead_p4[:, 2], np.nan)
        out[f"leading_{prefix}_pz"] = np.where(lead_found, lead_p4[:, 3], np.nan)
        out[f"p_{prefix}_all"] = all_p
        out[f"theta_{prefix}_all"] = all_theta
        sub_p, sub_theta = _ranked_particle(final_pdg, final_p4, final_mask, pdgs, beam_axis, rank=2)
        sub_p4, sub_found = _ranked_particle_p4(final_pdg, final_p4, final_mask, pdgs, rank=2)
        out[f"subleading_{prefix}_p"] = sub_p
        out[f"subleading_{prefix}_theta_deg"] = sub_theta
        out[f"subleading_{prefix}_px"] = np.where(sub_found, sub_p4[:, 1], np.nan)
        out[f"subleading_{prefix}_py"] = np.where(sub_found, sub_p4[:, 2], np.nan)
        out[f"subleading_{prefix}_pz"] = np.where(sub_found, sub_p4[:, 3], np.nan)

    out.update(_top_hadron_momentum_fractions(final_pdg, final_p4, final_mask))

    if metadata:
        for key in ("Q2", "W", "x", "y"):
            if key in metadata:
                values = np.asarray(metadata[key], dtype=np.float64).reshape(n)
                out[f"metadata_{key}"] = values
                observable_key = "W_leptonic" if key == "W" else key
                out[f"metadata_delta_{observable_key}"] = out[observable_key] - values
        for key in PROCESS_METADATA_KEYS:
            if key in metadata:
                out[f"truth_process_{key}"] = _as_bool_float(np.asarray(metadata[key], dtype=bool).reshape(n))
    if fine_structure:
        out.update(_fine_structure.event_columns(final_pdg, final_p4, final_mask))
    return out
