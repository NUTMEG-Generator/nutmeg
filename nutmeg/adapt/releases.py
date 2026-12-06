"""Registry and loaders for published and custom neutrino experimental data releases."""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from nutmeg.uq.external_ch_experiments import (
    MINERvALESTVEvaluator,
    T2KND280STVEvaluator,
)
from nutmeg.uq.microboone_2402_19216 import (
    NON_REDUNDANT_1D_BLOCKS,
    MicroBooNE240219216Evaluator,
)
from nutmeg.uq.microboone_2609_40237 import (
    BNBFluxSpectrum,
    MicroBooNE260940237Operator,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_EXPERIMENTAL_DIR = REPO_ROOT / "data" / "experimental"


@dataclass(frozen=True)
class ExperimentalReleaseInfo:
    """Metadata describing a built-in published experimental cross-section release."""

    name: str
    experiment: str
    beamline: str
    channel: str
    target_label: str
    citation: str
    default_subdir: str
    observables: tuple[str, ...]
    units: str
    energy_window_gev: tuple[float, float]
    notes: str = ""


BUILTIN_RELEASES: dict[str, ExperimentalReleaseInfo] = {
    "t2k_nd280_cc0pi_stv": ExperimentalReleaseInfo(
        name="t2k_nd280_cc0pi_stv",
        experiment="T2K ND280",
        beamline="t2k_nd280_fhc",
        channel="nu14_C12",
        target_label="Hydrocarbon (CH)",
        citation="T2K Collaboration, Phys. Rev. D 98, 032003 (2018), arXiv:1802.05078",
        default_subdir="t2k_nd280_cc0pi_stv_2018",
        observables=("dpt", "dat", "dphit"),
        units="10^-38 cm^2 / nucleon / unit",
        energy_window_gev=(0.2, 9.0),
        notes="Bundled in full (unregularized ROOT covariances + T2K 2016 +250 kA flux).",
    ),
    "minerva_le_cc0pi_stv": ExperimentalReleaseInfo(
        name="minerva_le_cc0pi_stv",
        experiment="MINERvA LE",
        beamline="numi_le_fhc",
        channel="nu14_C12",
        target_label="Hydrocarbon (CH)",
        citation="MINERvA Collaboration, PRL 121, 022504 (2018) / PRD 101, 092001 (2020)",
        default_subdir="minerva_le_cc0pi_ch",
        observables=("dpt", "dalphat", "dphit", "pn", "dpTx", "dpTy"),
        units="10^-38 cm^2 / nucleon / unit",
        energy_window_gev=(0.2, 9.0),
        notes="Bundled in full (updated PRD 101 ROOT release + NuMI LE FHC flux).",
    ),
    "microboone_cc0pi_np": ExperimentalReleaseInfo(
        name="microboone_cc0pi_np",
        experiment="MicroBooNE (CC0pi Np)",
        beamline="bnb_fhc",
        channel="nu14_Ar40",
        target_label="Liquid Argon (Ar40)",
        citation="MicroBooNE Collaboration, arXiv:2609.40237 (2026)",
        default_subdir="microboone_2609_40237",
        observables=(
            "B1:(p_p1,N_p)",
            "B2:(cos_theta_mup1,N_p)",
            "B3:(E_avail,N_p)",
            "B4:(N_p,p_p1)",
            "B5..B11:(subleading protons)",
        ),
        units="10^-38 cm^2 / Ar40",
        energy_window_gev=(0.11, 9.0),
        notes="Operator & BNB flux bundled; full DataRelease.root downloaded from collaboration release for full-covariance fits.",
    ),
    "microboone_cc_incl": ExperimentalReleaseInfo(
        name="microboone_cc_incl",
        experiment="MicroBooNE (CC-inclusive 0p/Np)",
        beamline="bnb_fhc",
        channel="nu14_Ar40",
        target_label="Liquid Argon (Ar40)",
        citation="MicroBooNE Collaboration, Phys. Rev. D 110, 013006 (2024), arXiv:2402.19216",
        default_subdir="microboone_2402_19216",
        observables=NON_REDUNDANT_1D_BLOCKS,
        units="10^-36 cm^2 / Ar40",
        energy_window_gev=(0.11, 9.0),
        notes="Flux and 1D bin definitions bundled; place full cov.txt and ac.txt in data/experimental/microboone_2402_19216/ for full-covariance fits.",
    ),
}


@dataclass
class CustomExperimentalRelease:
    """User-defined experimental cross-section release for adapting NUTMEG.

    Any neutrino experiment (SBND, ICARUS, DUNE ND, NOvA, Hyper-K, etc.) can define
    an experimental adaptation target by supplying measured bin values, a total
    covariance matrix, a binned neutrino flux spectrum, and a callable mapping
    generated events into bin predictions.
    """

    name: str
    channel: str
    beamline: str
    data: np.ndarray
    covariance: np.ndarray
    flux_e_lo: np.ndarray
    flux_e_hi: np.ndarray
    flux_weights: np.ndarray
    observable_fn: Callable[[Mapping[str, np.ndarray], np.ndarray | None], np.ndarray]
    bin_labels: tuple[str, ...] = ()
    units: str = "10^-38 cm^2"
    citation: str = ""
    smearing_matrix: np.ndarray | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.data = np.asarray(self.data, dtype=np.float64).reshape(-1)
        self.covariance = np.asarray(self.covariance, dtype=np.float64)
        n = self.data.shape[0]
        if self.covariance.shape != (n, n):
            raise ValueError(f"covariance shape {self.covariance.shape} does not match data length {n}")
        self.flux_e_lo = np.asarray(self.flux_e_lo, dtype=np.float64).reshape(-1)
        self.flux_e_hi = np.asarray(self.flux_e_hi, dtype=np.float64).reshape(-1)
        self.flux_weights = np.asarray(self.flux_weights, dtype=np.float64).reshape(-1)
        if not (self.flux_e_lo.shape == self.flux_e_hi.shape == self.flux_weights.shape):
            raise ValueError("flux_e_lo, flux_e_hi, and flux_weights must have identical 1-D shapes")
        if self.smearing_matrix is not None:
            self.smearing_matrix = np.asarray(self.smearing_matrix, dtype=np.float64)
            if self.smearing_matrix.shape != (n, n):
                raise ValueError(f"smearing_matrix shape {self.smearing_matrix.shape} must match ({n}, {n})")

    @classmethod
    def from_json(
        cls,
        path: str | Path,
        *,
        observable_fn: Callable[[Mapping[str, np.ndarray], np.ndarray | None], np.ndarray],
    ) -> "CustomExperimentalRelease":
        """Load a custom experimental release from a JSON file plus a Python observable function."""
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(
            name=str(raw["name"]),
            channel=str(raw["channel"]),
            beamline=str(raw.get("beamline", raw["name"])),
            data=np.asarray(raw["data"], dtype=np.float64),
            covariance=np.asarray(raw["covariance"], dtype=np.float64),
            flux_e_lo=np.asarray(raw["flux_e_lo"], dtype=np.float64),
            flux_e_hi=np.asarray(raw["flux_e_hi"], dtype=np.float64),
            flux_weights=np.asarray(raw["flux_weights"], dtype=np.float64),
            observable_fn=observable_fn,
            bin_labels=tuple(raw.get("bin_labels", ())),
            units=str(raw.get("units", "10^-38 cm^2")),
            citation=str(raw.get("citation", "")),
            smearing_matrix=(
                np.asarray(raw["smearing_matrix"], dtype=np.float64)
                if raw.get("smearing_matrix") is not None
                else None
            ),
            metadata=dict(raw.get("metadata", {})),
        )


@dataclass
class LoadedExperimentalRelease:
    """Standardized runtime handle for a built-in or custom experimental release."""

    name: str
    experiment: str
    beamline: str
    channel: str
    citation: str
    units: str
    observable_names: tuple[str, ...]
    data: np.ndarray
    covariance: np.ndarray
    flux_e_lo: np.ndarray
    flux_e_hi: np.ndarray
    flux_weights: np.ndarray
    backend: Any
    kind: str  # "t2k" | "minerva" | "microboone_2609" | "microboone_2402" | "custom"
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def n_bins(self) -> int:
        return int(self.data.shape[0])

    def sample_flux_energies(self, n_events: int, *, rng: np.random.Generator, e_min: float, e_max: float) -> np.ndarray:
        """Sample incoming neutrino energies proportional to the release's flux spectrum."""
        lo = np.maximum(self.flux_e_lo, float(e_min))
        hi = np.minimum(self.flux_e_hi, float(e_max))
        widths = np.maximum(hi - lo, 0.0)
        full_widths = np.maximum(self.flux_e_hi - self.flux_e_lo, 1e-12)
        probs = np.maximum(self.flux_weights, 0.0) * (widths / full_widths)
        total = float(probs.sum())
        if total <= 0.0:
            raise ValueError(f"Release {self.name!r} has zero flux inside [{e_min}, {e_max}] GeV")
        probs = probs / total
        idx = rng.choice(len(probs), size=int(n_events), replace=True, p=probs)
        return lo[idx] + rng.random(int(n_events)) * widths[idx]

    def summary_dict(self) -> dict[str, Any]:
        eig = np.linalg.eigvalsh(0.5 * (self.covariance + self.covariance.T))
        return {
            "name": self.name,
            "experiment": self.experiment,
            "beamline": self.beamline,
            "channel": self.channel,
            "citation": self.citation,
            "units": self.units,
            "observables": list(self.observable_names),
            "n_bins": self.n_bins,
            "flux_bins": int(self.flux_e_lo.shape[0]),
            "flux_range_gev": [float(self.flux_e_lo.min()), float(self.flux_e_hi.max())],
            "covariance_min_eig": float(eig.min()),
            "covariance_max_eig": float(eig.max()),
        }


def list_builtin_releases() -> list[ExperimentalReleaseInfo]:
    """Return metadata for all built-in published experimental releases."""
    return list(BUILTIN_RELEASES.values())


def describe_release(name: str) -> ExperimentalReleaseInfo:
    if name not in BUILTIN_RELEASES:
        known = ", ".join(sorted(BUILTIN_RELEASES))
        raise KeyError(f"Unknown built-in release {name!r}. Known releases: {known}")
    return BUILTIN_RELEASES[name]


def _block_diag(mats: Sequence[np.ndarray]) -> np.ndarray:
    total = sum(m.shape[0] for m in mats)
    out = np.zeros((total, total), dtype=np.float64)
    offset = 0
    for m in mats:
        k = m.shape[0]
        out[offset : offset + k, offset : offset + k] = m
        offset += k
    return out


def load_experimental_release(
    release: str | CustomExperimentalRelease,
    *,
    data_root: str | Path | None = None,
    observables: Sequence[str] | None = None,
    e_min_support: float = 0.2,
    e_max_support: float = 9.0,
) -> LoadedExperimentalRelease:
    """Load a built-in published experimental release or wrap a :class:`CustomExperimentalRelease`."""
    if isinstance(release, CustomExperimentalRelease):
        return LoadedExperimentalRelease(
            name=release.name,
            experiment=release.name,
            beamline=release.beamline,
            channel=release.channel,
            citation=release.citation or "User-supplied experimental release",
            units=release.units,
            observable_names=release.bin_labels or (release.name,),
            data=release.data.copy(),
            covariance=release.covariance.copy(),
            flux_e_lo=release.flux_e_lo.copy(),
            flux_e_hi=release.flux_e_hi.copy(),
            flux_weights=release.flux_weights.copy(),
            backend=release,
            kind="custom",
        )

    info = describe_release(release)
    root = Path(data_root) if data_root is not None else DEFAULT_EXPERIMENTAL_DIR
    rel_dir = root / info.default_subdir

    if release == "t2k_nd280_cc0pi_stv":
        ev = T2KND280STVEvaluator.load(rel_dir, e_min_support=e_min_support, e_max_support=e_max_support)
        chosen = tuple(observables) if observables else ("dpt",)
        data = np.concatenate([ev.observables[k].y_data_1e38 for k in chosen])
        cov = _block_diag([ev.observables[k].cov_tot_1e38 for k in chosen])
        return LoadedExperimentalRelease(
            name=info.name,
            experiment=info.experiment,
            beamline=info.beamline,
            channel=info.channel,
            citation=info.citation,
            units=info.units,
            observable_names=chosen,
            data=data,
            covariance=cov,
            flux_e_lo=ev.flux.e_lo.copy(),
            flux_e_hi=ev.flux.e_hi.copy(),
            flux_weights=ev.flux.phi_bin.copy(),
            backend=ev,
            kind="t2k",
        )

    if release == "minerva_le_cc0pi_stv":
        ev = MINERvALESTVEvaluator.load(rel_dir, e_min_support=e_min_support, e_max_support=e_max_support)
        chosen = tuple(observables) if observables else ("dpt",)
        data = np.concatenate([ev.observables[k].y_data_1e38 for k in chosen])
        cov = _block_diag([ev.observables[k].cov_tot_1e38 for k in chosen])
        return LoadedExperimentalRelease(
            name=info.name,
            experiment=info.experiment,
            beamline=info.beamline,
            channel=info.channel,
            citation=info.citation,
            units=info.units,
            observable_names=chosen,
            data=data,
            covariance=cov,
            flux_e_lo=ev.flux.e_lo.copy(),
            flux_e_hi=ev.flux.e_hi.copy(),
            flux_weights=ev.flux.phi_bin.copy(),
            backend=ev,
            kind="minerva",
        )

    if release == "microboone_cc_incl":
        ev = MicroBooNE240219216Evaluator.load(rel_dir)
        chosen = tuple(observables) if observables else NON_REDUNDANT_1D_BLOCKS
        idx = np.concatenate([np.arange(*ev.block_slices[b]) for b in chosen])
        flux = BNBFluxSpectrum.from_txt(rel_dir / "numu_flux.txt")
        return LoadedExperimentalRelease(
            name=info.name,
            experiment=info.experiment,
            beamline=info.beamline,
            channel=info.channel,
            citation=info.citation,
            units=info.units,
            observable_names=chosen,
            data=ev.xs[idx].copy(),
            covariance=ev.cov[np.ix_(idx, idx)].copy(),
            flux_e_lo=flux.e_lo.copy(),
            flux_e_hi=flux.e_hi.copy(),
            flux_weights=flux.flux_bin.copy(),
            backend=ev,
            kind="microboone_2402",
        )

    if release == "microboone_cc0pi_np":
        op = MicroBooNE260940237Operator(rel_dir / "bin_definitions.json")
        flux = BNBFluxSpectrum.from_txt(rel_dir / "bnb_numu_flux_2402_19216.txt")
        root_file = rel_dir / "DataRelease.root"
        if not root_file.is_file():
            raise FileNotFoundError(
                f"MicroBooNE arXiv:2609.40237 DataRelease.root not found at {root_file}. "
                f"Download the official collaboration release per {rel_dir / 'README.md'} "
                f"or use one of the fully bundled releases ('t2k_nd280_cc0pi_stv', 'minerva_le_cc0pi_stv')."
            )
        target = op.build_rate_shape_target(root_file, split="full")
        return LoadedExperimentalRelease(
            name=info.name,
            experiment=info.experiment,
            beamline=info.beamline,
            channel=info.channel,
            citation=info.citation,
            units=info.units,
            observable_names=tuple(observables) if observables else info.observables,
            data=np.asarray(target["data_gof"], dtype=np.float64),
            covariance=np.asarray(target["cov_tot_gof"], dtype=np.float64),
            flux_e_lo=flux.e_lo.copy(),
            flux_e_hi=flux.e_hi.copy(),
            flux_weights=flux.flux_bin.copy(),
            backend=(op, target),
            kind="microboone_2609",
        )

    raise ValueError(f"Unhandled experimental release: {release!r}")
