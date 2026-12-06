from __future__ import annotations

PDG_MASS_GEV = {
    11: 0.00051099895,
    12: 0.0,
    13: 0.1056583755,
    14: 0.0,
    16: 0.0,
    22: 0.0,
    111: 0.1349768,
    211: 0.13957039,
    321: 0.493677,
    130: 0.497611,
    310: 0.497611,
    2112: 0.93956542052,
    2212: 0.93827208816,
}


def abs_pdg(pdg: int) -> int:
    return abs(int(pdg))


def is_neutrino(pdg: int) -> bool:
    return abs_pdg(pdg) in {12, 14, 16}


def is_charged_lepton(pdg: int) -> bool:
    return abs_pdg(pdg) in {11, 13, 15}


def is_electron_or_positron(pdg: int) -> bool:
    return abs_pdg(pdg) == 11


def is_muon_or_antimuon(pdg: int) -> bool:
    return abs_pdg(pdg) == 13


def is_proton(pdg: int) -> bool:
    return abs_pdg(pdg) == 2212


def is_neutron(pdg: int) -> bool:
    return abs_pdg(pdg) == 2112


def is_charged_pion(pdg: int) -> bool:
    return abs_pdg(pdg) == 211


def is_pi0(pdg: int) -> bool:
    return abs_pdg(pdg) == 111


def is_pion(pdg: int) -> bool:
    return is_charged_pion(pdg) or is_pi0(pdg)


def is_photon(pdg: int) -> bool:
    return int(pdg) == 22


def is_kaon(pdg: int) -> bool:
    return abs_pdg(pdg) in {130, 310, 311, 321}


def particle_mass_gev(pdg: int) -> float:
    return float(PDG_MASS_GEV.get(abs_pdg(pdg), 0.0))


def particle_charge(pdg: int) -> int:
    pdg = int(pdg)
    apdg = abs_pdg(pdg)
    if apdg in {12, 14, 16, 22, 111, 2112, 130, 310}:
        return 0
    if apdg in {11, 13, 15}:
        return -1 if pdg > 0 else 1
    if apdg in {211, 321, 2212}:
        return 1 if pdg > 0 else -1
    return 0


def charged_lepton_for_projectile(projectile_pdg: int) -> int | None:
    projectile_pdg = int(projectile_pdg)
    if projectile_pdg == 12:
        return 11
    if projectile_pdg == -12:
        return -11
    if projectile_pdg == 14:
        return 13
    if projectile_pdg == -14:
        return -13
    if abs(projectile_pdg) == 11:
        return projectile_pdg
    return None
