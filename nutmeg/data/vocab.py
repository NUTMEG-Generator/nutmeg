from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import IntEnum
from math import log, log1p
from typing import TYPE_CHECKING, Iterable, Sequence

if TYPE_CHECKING:
    import torch

from .nuclear_pdg import ion_pdg_code_to_AZ
from .particle_registry import (
    PARTICLE_PROPERTY_SCHEMA_V2_VERSION,
    PARTICLE_REGISTRY_V2_VERSION,
    ParticleRegistryRecord,
    canonical_hash,
    default_particle_registry_v2,
    particle_property_schema_v2,
)


class RoleID(IntEnum):
    INITIAL_OBJECT = 0
    FINAL_EMITTED_PARTICLE = 1
    REMNANT = 2


@dataclass(frozen=True)
class SpeciesProperties:
    mass_GeV: float = 0.0
    charge_e: float = 0.0
    baryon_number: float = 0.0
    lepton_number_e: float = 0.0
    lepton_number_mu: float = 0.0
    lepton_number_tau: float = 0.0
    A: float = 0.0
    Z: float = 0.0
    N: float = 0.0
    is_nucleus: float = 0.0
    is_lepton: float = 0.0
    is_neutrino: float = 0.0
    is_baryon: float = 0.0
    is_meson: float = 0.0
    is_photon: float = 0.0
    is_antiparticle: float = 0.0
    strangeness: float = 0.0
    charm: float = 0.0
    bottomness: float = 0.0
    topness: float = 0.0
    width_GeV: float = 0.0
    spin: float = 0.0
    is_boson: float = 0.0
    is_self_conjugate: float = 0.0
    is_variable_mass: float = 0.0
    valid_mass: float = 1.0
    valid_charge: float = 1.0
    valid_baryon: float = 1.0
    valid_lepton: float = 1.0
    valid_flavor: float = 1.0
    valid_nuclear: float = 1.0
    valid_spin: float = 1.0

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    def encoded(
        self,
        mass_eps: float = 1.0e-6,
        *,
        schema_version: str = "1.0.0",
    ) -> tuple[float, ...]:
        mass = max(float(self.mass_GeV), mass_eps)
        legacy = (
            float(log(mass)),
            float(self.charge_e),
            float(self.baryon_number) / 100.0,
            float(self.lepton_number_e),
            float(self.lepton_number_mu),
            float(self.lepton_number_tau),
            float(self.A) / 100.0,
            float(self.Z) / 100.0,
            float(self.N) / 100.0,
            float(self.is_nucleus),
            float(self.is_lepton),
            float(self.is_neutrino),
            float(self.is_baryon),
            float(self.is_meson),
            float(self.is_photon),
            float(self.is_antiparticle),
        )
        if str(schema_version).startswith("1"):
            return legacy
        if str(schema_version) != PARTICLE_PROPERTY_SCHEMA_V2_VERSION:
            raise ValueError(f"unsupported particle property schema version {schema_version!r}")
        return (
            float(log(mass)),
            float(log1p(max(float(self.width_GeV), 0.0))),
            float(self.charge_e),
            float(self.baryon_number) / 100.0,
            float(self.lepton_number_e),
            float(self.lepton_number_mu),
            float(self.lepton_number_tau),
            float(self.strangeness),
            float(self.charm),
            float(self.bottomness),
            float(self.topness),
            float(self.A) / 100.0,
            float(self.Z) / 100.0,
            float(self.N) / 100.0,
            float(self.spin) / 4.0,
            float(self.is_nucleus),
            float(self.is_lepton),
            float(self.is_neutrino),
            float(self.is_baryon),
            float(self.is_meson),
            float(self.is_photon),
            float(self.is_boson),
            float(self.is_antiparticle),
            float(self.is_self_conjugate),
            float(self.is_variable_mass),
            float(self.valid_mass),
            float(self.valid_charge),
            float(self.valid_baryon),
            float(self.valid_lepton),
            float(self.valid_flavor),
            float(self.valid_nuclear),
            float(self.valid_spin),
        )


@dataclass(frozen=True)
class SpeciesRecord:
    species_id: int
    name: str
    pdg: int
    properties: SpeciesProperties
    aliases: tuple[str, ...] = ()
    closure_eligible: bool = True

    def to_dict(self) -> dict[str, object]:
        return {
            "species_id": self.species_id,
            "name": self.name,
            "pdg": self.pdg,
            "aliases": list(self.aliases),
            "closure_eligible": self.closure_eligible,
            "properties": self.properties.to_dict(),
        }


DYNAMIC_NUCLEUS = "DYNAMIC_NUCLEUS"
OTHER_SPECIES = "OTHER"

PDG_BY_NAME: dict[str, int] = {
    DYNAMIC_NUCLEUS: 0,
    "nu_e": 12,
    "anti_nu_e": -12,
    "nu_mu": 14,
    "anti_nu_mu": -14,
    "nu_tau": 16,
    "anti_nu_tau": -16,
    "e-": 11,
    "e+": -11,
    "mu-": 13,
    "mu+": -13,
    "gamma": 22,
    "p": 2212,
    "n": 2112,
    "pi+": 211,
    "pi-": -211,
    "pi0": 111,
    "K+": 321,
    "K-": -321,
    "K0": 311,
    "anti_p": -2212,
    "anti_n": -2112,
    "C12": 1000060120,
    "O16": 1000080160,
    "Ar40": 1000180400,
    OTHER_SPECIES: 999999999,
}


DEFAULT_SPECIES_NAMES: tuple[str, ...] = (
    DYNAMIC_NUCLEUS,
    "nu_e",
    "anti_nu_e",
    "nu_mu",
    "anti_nu_mu",
    "nu_tau",
    "anti_nu_tau",
    "e-",
    "e+",
    "mu-",
    "mu+",
    "gamma",
    "p",
    "n",
    "pi+",
    "pi-",
    "pi0",
    "K+",
    "K-",
    "K0",
    "anti_p",
    "anti_n",
    "C12",
    "O16",
    "Ar40",
    OTHER_SPECIES,
)


DEFAULT_ALLOWED_FINAL_NAMES: tuple[str, ...] = (
    "nu_e",
    "anti_nu_e",
    "nu_mu",
    "anti_nu_mu",
    "nu_tau",
    "anti_nu_tau",
    "e-",
    "e+",
    "mu-",
    "mu+",
    "gamma",
    "p",
    "n",
    "pi+",
    "pi-",
    "pi0",
    "K+",
    "K-",
    "K0",
    "anti_p",
    "anti_n",
    OTHER_SPECIES,
)


NUCLEAR_MASS_AME2020_GEV: dict[str, float] = {
    "C12": 11.17486323534,
    "O16": 14.895080644952127,
    "Ar40": 37.21552621572881,
}


DEFAULT_PROPERTIES_BY_NAME: dict[str, SpeciesProperties] = {
    DYNAMIC_NUCLEUS: SpeciesProperties(is_nucleus=1),
    "nu_e": SpeciesProperties(0.0, 0, 0, 1, 0, 0, is_lepton=1, is_neutrino=1),
    "anti_nu_e": SpeciesProperties(0.0, 0, 0, -1, 0, 0, is_lepton=1, is_neutrino=1, is_antiparticle=1),
    "nu_mu": SpeciesProperties(0.0, 0, 0, 0, 1, 0, is_lepton=1, is_neutrino=1),
    "anti_nu_mu": SpeciesProperties(0.0, 0, 0, 0, -1, 0, is_lepton=1, is_neutrino=1, is_antiparticle=1),
    "nu_tau": SpeciesProperties(0.0, 0, 0, 0, 0, 1, is_lepton=1, is_neutrino=1),
    "anti_nu_tau": SpeciesProperties(0.0, 0, 0, 0, 0, -1, is_lepton=1, is_neutrino=1, is_antiparticle=1),
    "e-": SpeciesProperties(0.000511, -1, 0, 1, 0, 0, is_lepton=1),
    "e+": SpeciesProperties(0.000511, 1, 0, -1, 0, 0, is_lepton=1, is_antiparticle=1),
    "mu-": SpeciesProperties(0.105658, -1, 0, 0, 1, 0, is_lepton=1),
    "mu+": SpeciesProperties(0.105658, 1, 0, 0, -1, 0, is_lepton=1, is_antiparticle=1),
    "gamma": SpeciesProperties(0.0, 0, 0, is_photon=1),
    "p": SpeciesProperties(0.938272, 1, 1, A=1, Z=1, N=0, is_baryon=1),
    "n": SpeciesProperties(0.939565, 0, 1, A=1, Z=0, N=1, is_baryon=1),
    "pi+": SpeciesProperties(0.139570, 1, 0, is_meson=1),
    "pi-": SpeciesProperties(0.139570, -1, 0, is_meson=1, is_antiparticle=1),
    "pi0": SpeciesProperties(0.134977, 0, 0, is_meson=1),
    "K+": SpeciesProperties(0.493677, 1, 0, is_meson=1),
    "K-": SpeciesProperties(0.493677, -1, 0, is_meson=1, is_antiparticle=1),
    "K0": SpeciesProperties(0.497611, 0, 0, is_meson=1),
    "anti_p": SpeciesProperties(0.938272, -1, -1, A=-1, Z=-1, is_baryon=1, is_antiparticle=1),
    "anti_n": SpeciesProperties(0.939565, 0, -1, A=-1, N=-1, is_baryon=1, is_antiparticle=1),
    "C12": SpeciesProperties(NUCLEAR_MASS_AME2020_GEV["C12"], 6, 12, A=12, Z=6, N=6, is_nucleus=1),
    "O16": SpeciesProperties(NUCLEAR_MASS_AME2020_GEV["O16"], 8, 16, A=16, Z=8, N=8, is_nucleus=1),
    "Ar40": SpeciesProperties(NUCLEAR_MASS_AME2020_GEV["Ar40"], 18, 40, A=40, Z=18, N=22, is_nucleus=1),
    OTHER_SPECIES: SpeciesProperties(),
}


class SpeciesTable:
    def __init__(
        self,
        names: Sequence[str] = DEFAULT_SPECIES_NAMES,
        *,
        records: Sequence[SpeciesRecord] | None = None,
        registry_version: str = "1.0.0",
        registry_hash: str | None = None,
        property_schema_version: str = "1.0.0",
        property_schema_hash: str | None = None,
    ) -> None:
        if records is None:
            self.names = tuple(names)
            built_records = tuple(
                SpeciesRecord(
                    species_id=idx,
                    name=name,
                    pdg=PDG_BY_NAME.get(name, 0),
                    properties=DEFAULT_PROPERTIES_BY_NAME.get(name, SpeciesProperties()),
                )
                for idx, name in enumerate(self.names)
            )
        else:
            built_records = tuple(records)
            if tuple(record.species_id for record in built_records) != tuple(range(len(built_records))):
                raise ValueError("species records must use contiguous IDs in record order")
            self.names = tuple(record.name for record in built_records)
        if DYNAMIC_NUCLEUS not in self.names:
            raise ValueError("species table must include DYNAMIC_NUCLEUS")
        if OTHER_SPECIES not in self.names:
            raise ValueError("species table must include OTHER")
        self.registry_version = str(registry_version)
        self.registry_hash = registry_hash
        self.property_schema_version = str(property_schema_version)
        self.property_schema_hash = property_schema_hash
        self.records = built_records
        self._name_to_id = {name: idx for idx, name in enumerate(self.names)}
        for record in self.records:
            for alias in record.aliases:
                self._name_to_id.setdefault(alias, record.species_id)
        self._pdg_to_id = {record.pdg: record.species_id for record in self.records if record.name != DYNAMIC_NUCLEUS}

    @property
    def size(self) -> int:
        return len(self.names)

    @property
    def property_dim(self) -> int:
        return len(
            self.records[0].properties.encoded(schema_version=self.property_schema_version)
        )

    @property
    def token_to_id(self) -> dict[str, int]:
        return dict(self._name_to_id)

    @property
    def pdg_to_id(self) -> dict[int, int]:
        return dict(self._pdg_to_id)

    def encode_name(self, name: str) -> int:
        return self._name_to_id.get(name, self._name_to_id[OTHER_SPECIES])

    def encode_pdg(self, pdg: int) -> int:
        value = int(pdg)
        species_id = self._pdg_to_id.get(value)
        if species_id is not None:
            return species_id
        if ion_pdg_code_to_AZ(value) is not None:
            return self._name_to_id[DYNAMIC_NUCLEUS]
        return self._name_to_id[OTHER_SPECIES]

    def decode_id(self, species_id: int) -> str:
        return self.names[int(species_id)]

    def pdg_for_id(self, species_id: int) -> int:
        return self.records[int(species_id)].pdg

    def properties_for_id(self, species_id: int) -> SpeciesProperties:
        return self.records[int(species_id)].properties

    def encoded_properties_for_id(self, species_id: int) -> tuple[float, ...]:
        return self.properties_for_id(species_id).encoded(
            schema_version=self.property_schema_version
        )

    def encoded_property_tensor(self) -> torch.Tensor:
        import torch

        return torch.tensor(
            [
                record.properties.encoded(schema_version=self.property_schema_version)
                for record in self.records
            ],
            dtype=torch.float32,
        )

    def raw_property_tensor(self, field: str) -> torch.Tensor:
        import torch

        return torch.tensor([float(getattr(record.properties, field)) for record in self.records], dtype=torch.float32)

    def to_records(self) -> list[dict[str, object]]:
        output: list[dict[str, object]] = []
        for record in self.records:
            payload = record.to_dict()
            payload["encoded_properties"] = list(
                record.properties.encoded(schema_version=self.property_schema_version)
            )
            output.append(payload)
        return output

    def contract_dict(self) -> dict[str, object]:
        return {
            "registry_version": self.registry_version,
            "registry_hash": self.registry_hash,
            "property_schema_version": self.property_schema_version,
            "property_schema_hash": self.property_schema_hash,
            "class_ordering": [record.pdg for record in self.records],
        }


class AllowedFinalSpecies:
    def __init__(
        self,
        species_table: SpeciesTable,
        names: Sequence[str] = DEFAULT_ALLOWED_FINAL_NAMES,
        *,
        append_other: bool = True,
    ) -> None:
        if "NULL" in names:
            raise ValueError("NULL is a decoder class, not a species")
        self.species_table = species_table
        deduped: list[str] = []
        for name in names:
            if name not in species_table.token_to_id:
                raise KeyError(f"unknown species name for allowed final state: {name}")
            if name not in deduped:
                deduped.append(name)
        if append_other and OTHER_SPECIES not in deduped:
            deduped.append(OTHER_SPECIES)
        self.names = tuple(deduped)
        self.species_ids = tuple(species_table.encode_name(name) for name in self.names)
        self._species_to_class = {species_id: idx + 1 for idx, species_id in enumerate(self.species_ids)}
        self._pdg_to_class = {species_table.pdg_for_id(species_id): idx + 1 for idx, species_id in enumerate(self.species_ids)}
        self.other_class_id = self._species_to_class.get(
            species_table.encode_name(OTHER_SPECIES), 0
        )

    @property
    def n_phys(self) -> int:
        return len(self.species_ids)

    @property
    def size(self) -> int:
        return 1 + self.n_phys

    @property
    def class_names(self) -> tuple[str, ...]:
        return ("NULL",) + self.names

    def class_id_for_species_id(self, species_id: int) -> int:
        return self._species_to_class.get(int(species_id), self.other_class_id)

    def class_id_for_pdg(self, pdg: int) -> int:
        return self._pdg_to_class.get(int(pdg), self.other_class_id)

    def species_id_for_class_id(self, class_id: int) -> int:
        if int(class_id) <= 0:
            raise ValueError("NULL class has no physical species")
        return self.species_ids[int(class_id) - 1]

    def pdg_for_class_id(self, class_id: int) -> int:
        return self.species_table.pdg_for_id(self.species_id_for_class_id(class_id))

    def species_id_tensor(self) -> torch.Tensor:
        import torch

        return torch.tensor(self.species_ids, dtype=torch.long)

    def encoded_property_tensor(self) -> torch.Tensor:
        all_props = self.species_table.encoded_property_tensor()
        return all_props[self.species_id_tensor()]

    def to_dict(self) -> dict[str, object]:
        return {
            "NULL": 0,
            "names": list(self.names),
            "classes": [
                {
                    "class_index": idx + 1,
                    "species_id": species_id,
                    "pdg": self.species_table.pdg_for_id(species_id),
                    "name": self.species_table.decode_id(species_id),
                }
                for idx, species_id in enumerate(self.species_ids)
            ],
        }


def allowed_final_species_from_names(names: Sequence[str], species_table: SpeciesTable | None = None) -> AllowedFinalSpecies:
    return AllowedFinalSpecies(species_table or default_species_table(), names)


def allowed_final_species_from_pdgs(
    pdgs: Iterable[int],
    species_table: SpeciesTable | None = None,
) -> AllowedFinalSpecies:
    table = species_table or default_species_table()
    present_ids = {table.encode_pdg(int(pdg)) for pdg in pdgs}
    if table.registry_version.startswith("1"):
        candidate_names = DEFAULT_ALLOWED_FINAL_NAMES
    else:
        candidate_names = tuple(
            record.name
            for record in table.records
            if record.name not in {DYNAMIC_NUCLEUS, OTHER_SPECIES}
        )
        if table.encode_name(DYNAMIC_NUCLEUS) in present_ids:
            candidate_names = (DYNAMIC_NUCLEUS, *candidate_names)
    names = [name for name in candidate_names if table.encode_name(name) in present_ids]
    include_other = (
        table.registry_version.startswith("1")
        or table.encode_name(OTHER_SPECIES) in present_ids
    )
    return AllowedFinalSpecies(
        table,
        (*names, *((OTHER_SPECIES,) if include_other else ())),
        append_other=include_other,
    )


def allowed_final_species_from_dict(payload: dict[str, object], species_table: SpeciesTable | None = None) -> AllowedFinalSpecies:
    if "names" in payload:
        return allowed_final_species_from_names([str(name) for name in payload["names"]], species_table)
    classes = payload.get("classes")
    if not isinstance(classes, list):
        raise ValueError("allowed-final payload must contain a names list or classes list")
    ordered = sorted(classes, key=lambda item: int(item["class_index"]))
    return allowed_final_species_from_names([str(item["name"]) for item in ordered], species_table)


def default_species_table() -> SpeciesTable:
    return SpeciesTable()


def _properties_from_registry_record(record: ParticleRegistryRecord) -> SpeciesProperties:
    flags = record.flags
    validity = record.validity
    baryon = record.baryon_number
    charge = record.charge_e
    return SpeciesProperties(
        mass_GeV=record.nominal_mass_GeV,
        charge_e=charge,
        baryon_number=baryon,
        lepton_number_e=record.lepton_e,
        lepton_number_mu=record.lepton_mu,
        lepton_number_tau=record.lepton_tau,
        A=baryon if flags.get("is_baryon", False) else 0.0,
        Z=charge if flags.get("is_baryon", False) else 0.0,
        N=(baryon - charge) if flags.get("is_baryon", False) else 0.0,
        is_nucleus=float(flags.get("is_nucleus", False)),
        is_lepton=float(flags.get("is_lepton", False)),
        is_neutrino=float(flags.get("is_neutrino", False)),
        is_baryon=float(flags.get("is_baryon", False)),
        is_meson=float(flags.get("is_meson", False)),
        is_photon=float(flags.get("is_photon", False)),
        is_antiparticle=float(flags.get("is_antiparticle", False)),
        strangeness=record.strangeness,
        charm=record.charm,
        bottomness=record.bottomness,
        topness=record.topness,
        width_GeV=record.width_GeV,
        spin=record.spin,
        is_boson=float(flags.get("is_boson", False)),
        is_self_conjugate=float(flags.get("is_self_conjugate", False)),
        is_variable_mass=float(flags.get("is_variable_mass", False)),
        valid_mass=float(validity.get("mass", False)),
        valid_charge=float(validity.get("charge", False)),
        valid_baryon=float(validity.get("baryon", False)),
        valid_lepton=float(validity.get("lepton", False)),
        valid_flavor=float(validity.get("flavor", False)),
        valid_nuclear=float(validity.get("nuclear", False)),
        valid_spin=float(validity.get("spin", False)),
    )


def particle_registry_v2_species_table() -> SpeciesTable:
    """Return the immutable v2 named-particle vocabulary.

    Ions intentionally share ``DYNAMIC_NUCLEUS``; their exact A/Z/N and mass
    live in the per-file particle-signature table. Unknown signed PDGs share
    ``OTHER`` and likewise require a valid event signature rather than a
    fabricated all-zero property vector.
    """

    registry = default_particle_registry_v2()
    property_schema = particle_property_schema_v2()
    dynamic = SpeciesProperties(
        is_nucleus=1.0,
        valid_mass=0.0,
        valid_charge=0.0,
        valid_baryon=0.0,
        valid_lepton=1.0,
        valid_flavor=0.0,
        valid_nuclear=0.0,
        valid_spin=0.0,
    )
    other = SpeciesProperties(
        valid_mass=0.0,
        valid_charge=0.0,
        valid_baryon=0.0,
        valid_lepton=0.0,
        valid_flavor=0.0,
        valid_nuclear=0.0,
        valid_spin=0.0,
    )
    records: list[SpeciesRecord] = [
        SpeciesRecord(0, DYNAMIC_NUCLEUS, 0, dynamic, closure_eligible=True)
    ]
    for registry_record in registry.records:
        records.append(
            SpeciesRecord(
                species_id=len(records),
                name=registry_record.name,
                pdg=registry_record.pdg,
                aliases=registry_record.aliases,
                properties=_properties_from_registry_record(registry_record),
                closure_eligible=registry_record.closure_eligible,
            )
        )
    records.append(
        SpeciesRecord(
            len(records),
            OTHER_SPECIES,
            PDG_BY_NAME[OTHER_SPECIES],
            other,
            closure_eligible=True,
        )
    )
    return SpeciesTable(
        records=records,
        registry_version=PARTICLE_REGISTRY_V2_VERSION,
        registry_hash=registry.hash,
        property_schema_version=PARTICLE_PROPERTY_SCHEMA_V2_VERSION,
        property_schema_hash=canonical_hash(property_schema),
    )


def species_table_for_version(version: str | int | None) -> SpeciesTable:
    normalized = "1" if version is None else str(version).strip().lower().removeprefix("v")
    if normalized.startswith("1"):
        return default_species_table()
    if normalized.startswith("2"):
        return particle_registry_v2_species_table()
    raise ValueError(f"unsupported particle contract version {version!r}")


def default_allowed_final_species(species_table: SpeciesTable | None = None) -> AllowedFinalSpecies:
    return AllowedFinalSpecies(species_table or default_species_table())


def make_dynamic_nucleus_properties(A: int, Z: int, mass_GeV: float) -> SpeciesProperties:
    return SpeciesProperties(
        mass_GeV=float(mass_GeV),
        charge_e=float(Z),
        baryon_number=float(A),
        A=float(A),
        Z=float(Z),
        N=float(A - Z),
        is_nucleus=1.0,
    )


# Compatibility shims for older callers. These now expose the shared species
# table or output class map instead of independent physics vocabularies.
def default_projectile_vocab() -> SpeciesTable:
    return default_species_table()


def default_target_vocab() -> SpeciesTable:
    return default_species_table()


def default_final_vocab() -> AllowedFinalSpecies:
    return default_allowed_final_species()


def final_phys_index(final_idx: int) -> int:
    if int(final_idx) <= 0:
        raise ValueError("NULL has no physical momentum index")
    return int(final_idx) - 1


Vocab = SpeciesTable
