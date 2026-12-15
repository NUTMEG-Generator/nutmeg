"""545-species ParticleRegistry v2, per-shard signature tables, and vectorized PDG mass/ledger helpers."""
from __future__ import annotations

import hashlib
import importlib.resources
import json
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from .nuclear import ground_state_nuclear_mass, ion_pdg_code_to_AZ
from .pdg import OTHER_PDG

PARTICLE_REGISTRY_V2_SCHEMA = "nutmeg_particle_registry_v2"
PARTICLE_REGISTRY_V2_VERSION = "2.0.0"
PARTICLE_PROPERTY_SCHEMA_V2 = "nutmeg_particle_properties_v2"
PARTICLE_PROPERTY_SCHEMA_V2_VERSION = "2.0.0"

VALIDITY_FIELDS = ("mass", "charge", "baryon", "lepton", "flavor", "nuclear", "spin")
FLAG_FIELDS = (
    "is_nucleus",
    "is_lepton",
    "is_neutrino",
    "is_baryon",
    "is_meson",
    "is_photon",
    "is_boson",
    "is_antiparticle",
    "is_self_conjugate",
    "is_variable_mass",
)


def canonical_json(payload: Any) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def canonical_hash(payload: Any) -> str:
    return hashlib.sha256(canonical_json(payload).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ParticleRegistryRecord:
    name: str
    aliases: tuple[str, ...]
    pdg: int
    genie_class: str
    nominal_mass_GeV: float
    width_GeV: float
    charge_3: int
    baryon_3: int
    lepton_e: int
    lepton_mu: int
    lepton_tau: int
    strangeness: int
    charm: int
    bottomness: int
    topness: int
    spin: float
    flags: Mapping[str, bool]
    validity: Mapping[str, bool]
    closure_eligible: bool
    provenance: Mapping[str, str]

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ParticleRegistryRecord":
        return cls(
            name=str(payload["name"]),
            aliases=tuple(str(value) for value in payload.get("aliases", ())),
            pdg=int(payload["pdg"]),
            genie_class=str(payload.get("genie_class", "")),
            nominal_mass_GeV=float(payload.get("nominal_mass_GeV", 0.0)),
            width_GeV=float(payload.get("width_GeV", 0.0)),
            charge_3=int(payload.get("charge_3", 0)),
            baryon_3=int(payload.get("baryon_3", 0)),
            lepton_e=int(payload.get("lepton_e", 0)),
            lepton_mu=int(payload.get("lepton_mu", 0)),
            lepton_tau=int(payload.get("lepton_tau", 0)),
            strangeness=int(payload.get("strangeness", 0)),
            charm=int(payload.get("charm", 0)),
            bottomness=int(payload.get("bottomness", 0)),
            topness=int(payload.get("topness", 0)),
            spin=float(payload.get("spin", 0.0)),
            flags={field: bool(payload.get("flags", {}).get(field, False)) for field in FLAG_FIELDS},
            validity={
                field: bool(payload.get("validity", {}).get(field, False)) for field in VALIDITY_FIELDS
            },
            closure_eligible=bool(payload.get("closure_eligible", False)),
            provenance={str(key): str(value) for key, value in payload.get("provenance", {}).items()},
        )

    @property
    def charge_e(self) -> float:
        return float(self.charge_3) / 3.0

    @property
    def baryon_number(self) -> float:
        return float(self.baryon_3) / 3.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "aliases": list(self.aliases),
            "pdg": self.pdg,
            "genie_class": self.genie_class,
            "nominal_mass_GeV": self.nominal_mass_GeV,
            "width_GeV": self.width_GeV,
            "charge_3": self.charge_3,
            "baryon_3": self.baryon_3,
            "lepton_e": self.lepton_e,
            "lepton_mu": self.lepton_mu,
            "lepton_tau": self.lepton_tau,
            "strangeness": self.strangeness,
            "charm": self.charm,
            "bottomness": self.bottomness,
            "topness": self.topness,
            "spin": self.spin,
            "flags": dict(self.flags),
            "validity": dict(self.validity),
            "closure_eligible": self.closure_eligible,
            "provenance": dict(self.provenance),
        }


class ParticleRegistry:
    def __init__(self, payload: Mapping[str, Any]) -> None:
        if str(payload.get("schema")) != PARTICLE_REGISTRY_V2_SCHEMA:
            raise ValueError(f"unsupported particle registry schema {payload.get('schema')!r}")
        if str(payload.get("version")) != PARTICLE_REGISTRY_V2_VERSION:
            raise ValueError(f"unsupported particle registry version {payload.get('version')!r}")
        self.payload = dict(payload)
        self.schema = str(payload["schema"])
        self.version = str(payload["version"])
        self.records = tuple(
            ParticleRegistryRecord.from_dict(record) for record in payload.get("records", ())
        )
        if not self.records:
            raise ValueError("particle registry contains no named particle records")
        self.by_pdg = {record.pdg: record for record in self.records}
        if len(self.by_pdg) != len(self.records):
            raise ValueError("particle registry contains duplicate signed PDG records")
        self.by_name: dict[str, ParticleRegistryRecord] = {}
        for record in self.records:
            for name in (record.name, *record.aliases):
                existing = self.by_name.get(name)
                if existing is None or existing.pdg == record.pdg:
                    self.by_name[name] = record
        self.hash = canonical_hash(payload)
        self.property_schema_payload = particle_property_schema_v2()
        self.property_schema_hash = canonical_hash(self.property_schema_payload)

    @classmethod
    def from_path(cls, path: str | Path) -> "ParticleRegistry":
        return cls(json.loads(Path(path).read_text(encoding="utf-8")))

    def record_for_pdg(self, pdg: int) -> ParticleRegistryRecord | None:
        return self.by_pdg.get(int(pdg))

    def require_record(self, pdg: int) -> ParticleRegistryRecord:
        record = self.record_for_pdg(pdg)
        if record is None:
            raise KeyError(f"signed PDG {int(pdg)} is not in particle registry {self.version}")
        return record

    def eligible_records(self) -> tuple[ParticleRegistryRecord, ...]:
        return tuple(record for record in self.records if record.closure_eligible)


@lru_cache(maxsize=1)
def default_particle_registry_v2() -> ParticleRegistry:
    resource = importlib.resources.files("nutmeg").joinpath(
        "data", "reference", "particle_registry_v2.json"
    )
    return ParticleRegistry(json.loads(resource.read_text(encoding="utf-8")))


def particle_property_schema_v2() -> dict[str, Any]:
    return {
        "schema": PARTICLE_PROPERTY_SCHEMA_V2,
        "version": PARTICLE_PROPERTY_SCHEMA_V2_VERSION,
        "exact_integer_fields": [
            "charge_3",
            "baryon_3",
            "lepton_e",
            "lepton_mu",
            "lepton_tau",
            "strangeness",
            "charm",
            "bottomness",
            "topness",
            "A",
            "Z",
            "N",
        ],
        "float_fields": ["mass_GeV", "width_GeV", "spin"],
        "flag_fields": list(FLAG_FIELDS),
        "validity_fields": list(VALIDITY_FIELDS),
        "encoded_fields": [
            "log_mass_GeV",
            "log1p_width_GeV",
            "charge_e",
            "baryon_number_over_100",
            "lepton_e",
            "lepton_mu",
            "lepton_tau",
            "strangeness",
            "charm",
            "bottomness",
            "topness",
            "A_over_100",
            "Z_over_100",
            "N_over_100",
            "spin_over_4",
            *FLAG_FIELDS,
            *(f"valid_{field}" for field in VALIDITY_FIELDS),
        ],
    }


@dataclass(frozen=True)
class ParticleSignature:
    signature_id: int
    raw_pdg: int
    registry_species_id: int
    mass_GeV: float
    width_GeV: float
    spin: float
    charge_3: int
    baryon_3: int
    lepton_e: int
    lepton_mu: int
    lepton_tau: int
    strangeness: int
    charm: int
    bottomness: int
    topness: int
    A: int
    Z: int
    N: int
    flags_mask: int
    validity_mask: int

    def valid(self, field: str) -> bool:
        return bool(self.validity_mask & (1 << VALIDITY_FIELDS.index(field)))

    def to_dict(self) -> dict[str, int | float]:
        return {field: getattr(self, field) for field in self.__dataclass_fields__}


def pack_bool_fields(values: Mapping[str, bool], fields: Sequence[str]) -> int:
    mask = 0
    for index, field in enumerate(fields):
        if bool(values.get(field, False)):
            mask |= 1 << index
    return mask


def unpack_bool_fields(mask: int, fields: Sequence[str]) -> dict[str, bool]:
    return {field: bool(int(mask) & (1 << index)) for index, field in enumerate(fields)}


def signature_from_registry_record(
    record: ParticleRegistryRecord,
    *,
    signature_id: int,
    registry_species_id: int,
    mass_GeV: float | None = None,
) -> ParticleSignature:
    baryon = int(record.baryon_3 // 3) if record.baryon_3 % 3 == 0 else 0
    charge = int(record.charge_3 // 3) if record.charge_3 % 3 == 0 else 0
    return ParticleSignature(
        signature_id=int(signature_id),
        raw_pdg=int(record.pdg),
        registry_species_id=int(registry_species_id),
        mass_GeV=float(record.nominal_mass_GeV if mass_GeV is None else mass_GeV),
        width_GeV=float(record.width_GeV),
        spin=float(record.spin),
        charge_3=int(record.charge_3),
        baryon_3=int(record.baryon_3),
        lepton_e=int(record.lepton_e),
        lepton_mu=int(record.lepton_mu),
        lepton_tau=int(record.lepton_tau),
        strangeness=int(record.strangeness),
        charm=int(record.charm),
        bottomness=int(record.bottomness),
        topness=int(record.topness),
        A=baryon,
        Z=charge if baryon else 0,
        N=baryon - charge if baryon else 0,
        flags_mask=pack_bool_fields(record.flags, FLAG_FIELDS),
        validity_mask=pack_bool_fields(record.validity, VALIDITY_FIELDS),
    )


def dynamic_nucleus_signature(
    pdg: int,
    *,
    signature_id: int,
    registry_species_id: int,
) -> ParticleSignature:
    az = ion_pdg_code_to_AZ(int(pdg))
    if az is None:
        raise ValueError(f"PDG {int(pdg)} is not a supported ion code")
    A, Z = az
    sign = -1 if int(pdg) < 0 else 1
    try:
        mass = ground_state_nuclear_mass(A, Z)
    except KeyError:
        mass = ground_state_nuclear_mass(A, Z, allow_approximation=True)
    flags = {field: False for field in FLAG_FIELDS}
    flags["is_nucleus"] = True
    if sign < 0:
        flags["is_antiparticle"] = True
    validity = {field: True for field in VALIDITY_FIELDS}
    validity["flavor"] = False
    validity["spin"] = False
    return ParticleSignature(
        signature_id=int(signature_id),
        raw_pdg=int(pdg),
        registry_species_id=int(registry_species_id),
        mass_GeV=float(mass),
        width_GeV=0.0,
        spin=0.0,
        charge_3=3 * sign * int(Z),
        baryon_3=3 * sign * int(A),
        lepton_e=0,
        lepton_mu=0,
        lepton_tau=0,
        strangeness=0,
        charm=0,
        bottomness=0,
        topness=0,
        A=sign * int(A),
        Z=sign * int(Z),
        N=sign * int(A - Z),
        flags_mask=pack_bool_fields(flags, FLAG_FIELDS),
        validity_mask=pack_bool_fields(validity, VALIDITY_FIELDS),
    )


PARTICLE_SIGNATURE_DATASETS: tuple[tuple[str, str], ...] = (
    ("signature_id", "u4"),
    ("raw_pdg", "i8"),
    ("registry_species_id", "i4"),
    ("mass_GeV", "f8"),
    ("width_GeV", "f8"),
    ("spin", "f4"),
    ("charge_3", "i4"),
    ("baryon_3", "i4"),
    ("lepton_e", "i2"),
    ("lepton_mu", "i2"),
    ("lepton_tau", "i2"),
    ("strangeness", "i2"),
    ("charm", "i2"),
    ("bottomness", "i2"),
    ("topness", "i2"),
    ("A", "i4"),
    ("Z", "i4"),
    ("N", "i4"),
    ("flags_mask", "u4"),
    ("validity_mask", "u4"),
)


class ParticleSignatureTable:
    """Compact per-shard mapping from raw signed PDG to exact properties."""

    def __init__(
        self,
        signatures: Sequence[ParticleSignature],
        *,
        registry_hash: str | None = None,
        property_schema_hash: str | None = None,
    ) -> None:
        self.signatures = tuple(signatures)
        expected = tuple(range(1, len(self.signatures) + 1))
        observed = tuple(signature.signature_id for signature in self.signatures)
        if observed != expected:
            raise ValueError("particle signature IDs must be contiguous and start at 1; 0 is padding")
        self.by_pdg = {signature.raw_pdg: signature for signature in self.signatures}
        if len(self.by_pdg) != len(self.signatures):
            raise ValueError("particle signature table contains duplicate raw signed PDGs")
        registry = default_particle_registry_v2()
        self.registry_hash = registry_hash or registry.hash
        self.property_schema_hash = property_schema_hash or registry.property_schema_hash

    def require(self, pdg: int) -> ParticleSignature:
        if int(pdg) == 0:
            raise KeyError("PDG 0 is padding and has no particle signature")
        try:
            return self.by_pdg[int(pdg)]
        except KeyError as exc:
            raise KeyError(f"raw signed PDG {int(pdg)} is absent from the particle signature table") from exc

    def signature_ids(self, pdgs: Any, *, mask: Any | None = None) -> np.ndarray:
        values = np.asarray(pdgs, dtype=np.int64)
        output = np.zeros(values.shape, dtype=np.uint32)
        active = values != 0 if mask is None else np.asarray(mask, dtype=np.bool_)
        for pdg in np.unique(values[active]):
            output[active & (values == pdg)] = self.require(int(pdg)).signature_id
        return output

    def ledger(self, pdgs: Any, field: str, *, mask: Any | None = None) -> np.ndarray:
        if field not in ParticleSignature.__dataclass_fields__:
            raise KeyError(f"unknown particle signature field {field!r}")
        values = np.asarray(pdgs, dtype=np.int64)
        output = np.zeros(values.shape, dtype=np.int64)
        active = values != 0 if mask is None else np.asarray(mask, dtype=np.bool_)
        for pdg in np.unique(values[active]):
            output[active & (values == pdg)] = int(getattr(self.require(int(pdg)), field))
        return output

    def to_records(self) -> list[dict[str, int | float]]:
        return [signature.to_dict() for signature in self.signatures]

    def encoded_property_matrix(self, species_table: Any) -> np.ndarray:
        from nutmeg.data.vocab import SpeciesProperties

        if str(species_table.registry_hash) != str(self.registry_hash):
            raise ValueError(
                "H5 particle registry hash does not match the active species table: "
                f"{self.registry_hash!r} != {species_table.registry_hash!r}"
            )
        if str(species_table.property_schema_hash) != str(self.property_schema_hash):
            raise ValueError(
                "H5 property schema hash does not match the active species table: "
                f"{self.property_schema_hash!r} != {species_table.property_schema_hash!r}"
            )
        matrix = np.zeros((len(self.signatures) + 1, species_table.property_dim), dtype=np.float32)
        for signature in self.signatures:
            flags = unpack_bool_fields(signature.flags_mask, FLAG_FIELDS)
            validity = unpack_bool_fields(signature.validity_mask, VALIDITY_FIELDS)
            properties = SpeciesProperties(
                mass_GeV=signature.mass_GeV,
                width_GeV=signature.width_GeV,
                charge_e=signature.charge_3 / 3.0,
                baryon_number=signature.baryon_3 / 3.0,
                lepton_number_e=signature.lepton_e,
                lepton_number_mu=signature.lepton_mu,
                lepton_number_tau=signature.lepton_tau,
                strangeness=signature.strangeness,
                charm=signature.charm,
                bottomness=signature.bottomness,
                topness=signature.topness,
                A=signature.A,
                Z=signature.Z,
                N=signature.N,
                spin=signature.spin,
                is_nucleus=float(flags["is_nucleus"]),
                is_lepton=float(flags["is_lepton"]),
                is_neutrino=float(flags["is_neutrino"]),
                is_baryon=float(flags["is_baryon"]),
                is_meson=float(flags["is_meson"]),
                is_photon=float(flags["is_photon"]),
                is_boson=float(flags["is_boson"]),
                is_antiparticle=float(flags["is_antiparticle"]),
                is_self_conjugate=float(flags["is_self_conjugate"]),
                is_variable_mass=float(flags["is_variable_mass"]),
                valid_mass=float(validity["mass"]),
                valid_charge=float(validity["charge"]),
                valid_baryon=float(validity["baryon"]),
                valid_lepton=float(validity["lepton"]),
                valid_flavor=float(validity["flavor"]),
                valid_nuclear=float(validity["nuclear"]),
                valid_spin=float(validity["spin"]),
            )
            matrix[signature.signature_id] = np.asarray(
                properties.encoded(schema_version=species_table.property_schema_version),
                dtype=np.float32,
            )
        return matrix

    def write_h5(self, handle: Any, *, group_name: str = "particle_signatures") -> None:
        if group_name in handle:
            del handle[group_name]
        group = handle.create_group(group_name)
        for field, dtype in PARTICLE_SIGNATURE_DATASETS:
            group.create_dataset(
                field,
                data=np.asarray([getattr(signature, field) for signature in self.signatures], dtype=dtype),
            )
        group.attrs["schema"] = "nutmeg_particle_signatures_v2"
        group.attrs["version"] = PARTICLE_PROPERTY_SCHEMA_V2_VERSION
        group.attrs["padding_signature_id"] = 0
        group.attrs["particle_registry_version"] = PARTICLE_REGISTRY_V2_VERSION
        group.attrs["particle_registry_hash"] = self.registry_hash
        group.attrs["particle_property_schema_version"] = PARTICLE_PROPERTY_SCHEMA_V2_VERSION
        group.attrs["particle_property_schema_hash"] = self.property_schema_hash
        group.attrs["exact_charge_unit"] = "one_third_elementary_charge"
        group.attrs["exact_baryon_unit"] = "one_third_baryon_number"

    @classmethod
    def from_h5(cls, source: Any, *, group_name: str = "particle_signatures") -> "ParticleSignatureTable":
        group = source[group_name]
        lengths = {field: int(group[field].shape[0]) for field, _dtype in PARTICLE_SIGNATURE_DATASETS}
        if len(set(lengths.values())) != 1:
            raise ValueError(f"particle signature datasets have inconsistent lengths: {lengths}")
        signatures = [
            ParticleSignature(
                **{
                    field: group[field][index].item()
                    for field, _dtype in PARTICLE_SIGNATURE_DATASETS
                }
            )
            for index in range(next(iter(lengths.values()), 0))
        ]
        return cls(
            signatures,
            registry_hash=str(group.attrs.get("particle_registry_hash", "")),
            property_schema_hash=str(group.attrs.get("particle_property_schema_hash", "")),
        )


def _signature_from_override(
    pdg: int,
    override: Mapping[str, Any],
    *,
    signature_id: int,
    registry_species_id: int,
    base: ParticleSignature | None = None,
) -> ParticleSignature:
    base_values = base.to_dict() if base is not None else {}
    flags = unpack_bool_fields(int(base_values.get("flags_mask", 0)), FLAG_FIELDS)
    flags.update({str(key): bool(value) for key, value in override.get("flags", {}).items()})
    validity = unpack_bool_fields(int(base_values.get("validity_mask", 0)), VALIDITY_FIELDS)
    validity.update({str(key): bool(value) for key, value in override.get("validity", {}).items()})
    values: dict[str, Any] = {
        **base_values,
        **{str(key): value for key, value in override.items() if key not in {"flags", "validity"}},
        "signature_id": int(signature_id),
        "raw_pdg": int(pdg),
        "registry_species_id": int(registry_species_id),
        "flags_mask": pack_bool_fields(flags, FLAG_FIELDS),
        "validity_mask": pack_bool_fields(validity, VALIDITY_FIELDS),
    }
    required = (
        "mass_GeV",
        "width_GeV",
        "spin",
        "charge_3",
        "baryon_3",
        "lepton_e",
        "lepton_mu",
        "lepton_tau",
        "strangeness",
        "charm",
        "bottomness",
        "topness",
        "A",
        "Z",
        "N",
    )
    missing = [field for field in required if field not in values]
    if missing:
        raise ValueError(f"OTHER PDG {int(pdg)} override is missing fields: {', '.join(missing)}")
    signature = ParticleSignature(**{field: values[field] for field in ParticleSignature.__dataclass_fields__})
    for field in ("mass", "charge", "baryon"):
        if not signature.valid(field):
            raise ValueError(f"PDG {int(pdg)} lacks valid closure-critical {field} metadata")
    return signature


def build_particle_signature_table(
    pdgs: Iterable[int],
    *,
    named_species_ids: Mapping[int, int] | None = None,
    dynamic_nucleus_species_id: int = 0,
    other_species_id: int | None = None,
    overrides: Mapping[int | str, Mapping[str, Any]] | None = None,
) -> ParticleSignatureTable:
    """Resolve all observed raw PDGs without silently inventing properties."""
    registry = default_particle_registry_v2()
    if named_species_ids is None:
        named_species_ids = {rec.pdg: idx + 1 for idx, rec in enumerate(registry.records)}
    if other_species_id is None:
        other_species_id = len(registry.records) + 1
    normalized_overrides = {int(key): value for key, value in (overrides or {}).items()}
    signatures: list[ParticleSignature] = []
    for signature_id, pdg in enumerate(sorted({int(value) for value in pdgs if int(value) != 0}), start=1):
        record = registry.record_for_pdg(pdg)
        override = normalized_overrides.get(pdg)
        if record is not None:
            base = signature_from_registry_record(
                record,
                signature_id=signature_id,
                registry_species_id=int(named_species_ids[pdg]),
            )
            if override is not None:
                signature = _signature_from_override(
                    pdg,
                    override,
                    signature_id=signature_id,
                    registry_species_id=int(named_species_ids[pdg]),
                    base=base,
                )
            else:
                signature = base
                for field in ("charge", "baryon"):
                    if not signature.valid(field):
                        raise ValueError(
                            f"named PDG {pdg} ({record.name}) has no valid {field}; "
                            "provide an explicit particle-property override"
                        )
        elif ion_pdg_code_to_AZ(pdg) is not None:
            signature = dynamic_nucleus_signature(
                pdg,
                signature_id=signature_id,
                registry_species_id=dynamic_nucleus_species_id,
            )
        else:
            if override is None:
                raise ValueError(
                    f"unknown signed PDG {pdg} requires an explicit OTHER property override; "
                    "raw identities are never replaced or assigned a zero property vector in H5 v2"
                )
            signature = _signature_from_override(
                pdg,
                override,
                signature_id=signature_id,
                registry_species_id=other_species_id,
            )
        signatures.append(signature)
    return ParticleSignatureTable(signatures)


def masses_for_pdgs_numpy(pdgs: Any) -> np.ndarray:
    """Resolve nominal masses [GeV] for arbitrary NumPy arrays of signed PDGs (545 species + ions)."""
    arr = np.asarray(pdgs, dtype=np.int64)
    out = np.zeros(arr.shape, dtype=np.float64)
    if arr.size == 0:
        return out
    registry = default_particle_registry_v2()
    for code in np.unique(arr):
        val = int(code)
        if val == 0:
            continue
        record = registry.record_for_pdg(val)
        if record is not None:
            out[arr == val] = float(record.nominal_mass_GeV)
            continue
        az = ion_pdg_code_to_AZ(val)
        if az is not None:
            out[arr == val] = float(ground_state_nuclear_mass(az[0], az[1], allow_approximation=True))
    return out


def p4_from_pdg_p3_numpy(pdgs: Any, p3: Any, *, dtype: Any = np.float32) -> np.ndarray:
    """Construct on-shell ``[E, px, py, pz]`` four-vectors from signed PDGs and 3-momenta."""
    p3_arr = np.asarray(p3, dtype=np.float64)
    mass = masses_for_pdgs_numpy(pdgs)
    energy = np.sqrt(np.square(p3_arr).sum(axis=-1) + np.square(mass))
    return np.concatenate((energy[..., None], p3_arr), axis=-1).astype(dtype, copy=False)


def quantum_ledger_for_pdgs_numpy(
    pdgs: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return ``(charge_e, baryon_number, lep_e, lep_mu, lep_tau, known_charge_baryon)`` across 545 species + ions."""
    arr = np.asarray(pdgs, dtype=np.int64)
    shape = arr.shape
    charge = np.zeros(shape, dtype=np.float64)
    baryon = np.zeros(shape, dtype=np.float64)
    lep_e = np.zeros(shape, dtype=np.float64)
    lep_mu = np.zeros(shape, dtype=np.float64)
    lep_tau = np.zeros(shape, dtype=np.float64)
    known = arr == 0
    if arr.size == 0:
        return charge, baryon, lep_e, lep_mu, lep_tau, known

    registry = default_particle_registry_v2()
    for code in np.unique(arr):
        val = int(code)
        if val == 0 or val == OTHER_PDG:
            continue
        mask = arr == val
        record = registry.record_for_pdg(val)
        if record is not None:
            charge[mask] = float(record.charge_e)
            baryon[mask] = float(record.baryon_number)
            lep_e[mask] = float(record.lepton_e)
            lep_mu[mask] = float(record.lepton_mu)
            lep_tau[mask] = float(record.lepton_tau)
            if bool(record.validity.get("charge", False)) and bool(record.validity.get("baryon", False)):
                known[mask] = True
            continue
        az = ion_pdg_code_to_AZ(val)
        if az is not None:
            a, z = az
            sign = -1.0 if val < 0 else 1.0
            charge[mask] = sign * float(z)
            baryon[mask] = sign * float(a)
            known[mask] = True
    return charge, baryon, lep_e, lep_mu, lep_tau, known


__all__ = [
    "FLAG_FIELDS",
    "PARTICLE_PROPERTY_SCHEMA_V2",
    "PARTICLE_PROPERTY_SCHEMA_V2_VERSION",
    "PARTICLE_REGISTRY_V2_SCHEMA",
    "PARTICLE_REGISTRY_V2_VERSION",
    "PARTICLE_SIGNATURE_DATASETS",
    "ParticleRegistry",
    "ParticleRegistryRecord",
    "ParticleSignature",
    "ParticleSignatureTable",
    "VALIDITY_FIELDS",
    "build_particle_signature_table",
    "canonical_hash",
    "canonical_json",
    "default_particle_registry_v2",
    "dynamic_nucleus_signature",
    "masses_for_pdgs_numpy",
    "p4_from_pdg_p3_numpy",
    "pack_bool_fields",
    "particle_property_schema_v2",
    "quantum_ledger_for_pdgs_numpy",
    "signature_from_registry_record",
    "unpack_bool_fields",
]
