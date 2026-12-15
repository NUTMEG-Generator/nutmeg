"""Declarative schema, compound-target stoichiometry, and resource resolution for ``nutmeg.experiments``.

Defines:
  - :class:`ExperimentalReleaseInfo` / :data:`ExperimentalReleaseSpec`: static metadata for
    built-in published neutrino cross-section releases.
  - :class:`CustomExperimentalRelease`: user-defined cross-section release wrapper.
  - :class:`LoadedExperimentalRelease`: uniform runtime handle for built-in and custom releases.
  - :class:`ReleasePrediction`: standardized prediction & MC-bank covariance container.
  - :class:`ExperimentalReleasePlugin`: declarative plugin descriptor (no ``if/elif`` dispatch).
  - Compound-target nucleon combiners (hydrocarbon ``CH``, water ``H2O``, general stoichiometry).
  - Package-resource & ``NUTMEG_DATA_DIR`` directory resolution (wheel-safe, zero ``parents[2]``).
"""
from __future__ import annotations

import importlib.resources as pkg_resources
import io
import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Energy-Support & Compound-Target Constants
# ---------------------------------------------------------------------------
MODEL_E_MIN_GEV: float = 0.2
MODEL_E_MAX_GEV: float = 9.0  # Strictly excludes 9-10 GeV per repository energy-support contract

CH_NUCLEONS_PER_UNIT: float = 13.0   # 12 (C12) + 1 (H1)
C12_NUCLEONS_PER_UNIT: float = 12.0
CH_PER_NUCLEON_FROM_C12: float = 1.0 / CH_NUCLEONS_PER_UNIT
C12_PER_NUCLEON_FROM_C12: float = 1.0 / C12_NUCLEONS_PER_UNIT

CH_STOICHIOMETRY: Mapping[str, float] = {"C12": 12.0, "p": 1.0}
H2O_STOICHIOMETRY: Mapping[str, float] = {"O16": 16.0, "p": 2.0}
AR40_STOICHIOMETRY: Mapping[str, float] = {"Ar40": 40.0}


# ---------------------------------------------------------------------------
# Compound-Target Nucleon-Weighted Combiners
# ---------------------------------------------------------------------------
def combine_compound_target_per_nucleon(
    per_nucleus_cross_sections: Mapping[str, np.ndarray | float],
    nucleon_weights: Mapping[str, float],
    *,
    inputs_are_per_nucleon: bool = False,
) -> np.ndarray | float:
    """Combine constituent nuclear predictions into a per-nucleon compound-target cross section.

    Parameters
    ----------
    per_nucleus_cross_sections :
        Mapping from constituent key (e.g. ``'C12'``, ``'p'``) to cross-section array or scalar.
        When ``inputs_are_per_nucleon=False`` (default), values are per-nucleus cross sections
        (e.g. ``10^{-38} cm^2 / C12`` and ``10^{-38} cm^2 / p``), summed and divided by
        ``sum(nucleon_weights.values())``. When ``inputs_are_per_nucleon=True``, values are
        already per-nucleon and weighted by ``nucleon_weights[k] / total_nucleons``.
    nucleon_weights :
        Total nucleon contribution ``n_atoms * A`` per constituent in one formula unit
        (e.g. ``{'C12': 12.0, 'p': 1.0}`` for ``CH``, ``{'O16': 16.0, 'p': 2.0}`` for ``H2O``).
    """
    total_a = float(sum(float(v) for v in nucleon_weights.values()))
    if total_a <= 0.0:
        raise ValueError(f"Total nucleon weight must be positive, got {total_a}")
    acc: Optional[np.ndarray] = None
    is_scalar = True
    for key, weight_a in nucleon_weights.items():
        if key not in per_nucleus_cross_sections:
            raise KeyError(f"Missing constituent {key!r} for compound target {dict(nucleon_weights)}")
        raw = per_nucleus_cross_sections[key]
        if isinstance(raw, np.ndarray) or not np.isscalar(raw):
            is_scalar = False
        val = np.asarray(raw, dtype=np.float64)
        term = (float(weight_a) * val) if inputs_are_per_nucleon else val
        acc = term if acc is None else (acc + term)
    assert acc is not None
    out = acc / total_a
    return float(out) if is_scalar and out.ndim == 0 else out


def combine_ch_per_nucleon(
    obs_c12_per_nucleon: np.ndarray | float,
    obs_p: np.ndarray | float,
) -> np.ndarray | float:
    """Combine per-nucleon ``C12`` and free-proton ``H1`` observables into ``CH`` per-nucleon:

    ``(12.0 * obs_C12_per_nucleon + 1.0 * obs_p) / 13.0``.
    """
    return (
        12.0 * np.asarray(obs_c12_per_nucleon, dtype=np.float64)
        + np.asarray(obs_p, dtype=np.float64)
    ) / CH_NUCLEONS_PER_UNIT


def combine_ch_predictions_and_cov(
    *,
    widths: np.ndarray,
    r_inc_c12: np.ndarray,
    cov_r_c12: np.ndarray,
    sigma_tot_c12_1e38: float,
    r_inc_p: Optional[np.ndarray],
    cov_r_p: Optional[np.ndarray],
    sigma_tot_p_1e38: Optional[float],
    allow_c12_only: bool,
    caller_name: str,
    per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute ``CH`` per-nucleon differential prediction and independent-sample Kish covariance."""
    sig_c12 = float(sigma_tot_c12_1e38)
    m_raw = np.diag(float(per_nucleon_scale) / np.asarray(widths, dtype=np.float64))
    y_c12 = sig_c12 * (m_raw @ r_inc_c12)
    c_bank = (sig_c12 * sig_c12) * (m_raw @ cov_r_c12 @ m_raw.T)

    if r_inc_p is None or sigma_tot_p_1e38 is None:
        if not allow_c12_only:
            raise ValueError(
                f"{caller_name}: CH evaluator requires free-proton (nu14_p) events and "
                "mean_sigma_tot_p_1e38 (set allow_c12_only=True only for explicit C12-only ablations)"
            )
        return y_c12, 0.5 * (c_bank + c_bank.T)

    sig_p = float(sigma_tot_p_1e38)
    assert cov_r_p is not None
    y_p = sig_p * (m_raw @ r_inc_p)
    c_p = (sig_p * sig_p) * (m_raw @ cov_r_p @ m_raw.T)
    y_tot = y_c12 + y_p
    c_tot = 0.5 * ((c_bank + c_p) + (c_bank + c_p).T)
    return y_tot, c_tot


# ---------------------------------------------------------------------------
# Package Data & NUTMEG_DATA_DIR Resolution (Wheel-Safe)
# ---------------------------------------------------------------------------
def resolve_experimental_data_root(data_root: str | Path | None = None) -> Optional[Path]:
    """Resolve optional filesystem root for external experimental releases.

    Order of precedence:
      1. Explicit ``data_root`` argument when given.
      2. ``NUTMEG_DATA_DIR`` environment variable (accepting either the ``experimental``
         directory directly or a parent containing ``experimental/``).
      3. Relative ``./data/experimental`` under the current working directory if it exists.
      4. ``None`` (callers fall back to bundled ``nutmeg.experiments.data`` resources).
    """
    if data_root is not None:
        return Path(data_root)
    env_raw = os.environ.get("NUTMEG_DATA_DIR", "").strip()
    if env_raw:
        env_path = Path(env_raw)
        if (env_path / "experimental").is_dir():
            return env_path / "experimental"
        if (env_path / "data" / "experimental").is_dir():
            return env_path / "data" / "experimental"
        return env_path
    cwd_candidate = Path.cwd() / "data" / "experimental"
    if cwd_candidate.is_dir():
        return cwd_candidate
    return None


def resolve_release_subdir(
    default_subdir: str,
    *,
    data_root: str | Path | None = None,
) -> Optional[Path]:
    """Locate ``<data_root>/<default_subdir>`` if a data root is configured; never uses ``__file__.parents``."""
    root = resolve_experimental_data_root(data_root)
    if root is None:
        return None
    direct = root / default_subdir
    if direct.exists() or data_root is not None:
        return direct
    return direct


def load_bundled_npz(filename: str) -> Dict[str, np.ndarray]:
    """Read a pre-extracted ``.npz`` table from ``nutmeg.experiments.data`` via ``importlib.resources``."""
    res = pkg_resources.files("nutmeg.experiments.data").joinpath(filename)
    raw = res.read_bytes()
    with np.load(io.BytesIO(raw), allow_pickle=False) as z:
        return {k: np.asarray(z[k]) for k in z.files}


def load_bundled_json(filename: str) -> Any:
    """Read a JSON table from ``nutmeg.experiments.data`` via ``importlib.resources``."""
    res = pkg_resources.files("nutmeg.experiments.data").joinpath(filename)
    return json.loads(res.read_text(encoding="utf-8"))


def load_published_generator_chi2(table_key: Optional[str] = None) -> Dict[str, Any]:
    """Load published reference generator ``chi^2`` tables from bundled JSON."""
    payload = load_bundled_json("published_generator_chi2.json")
    if table_key is None:
        return dict(payload)
    return dict(payload[table_key])


# ---------------------------------------------------------------------------
# Declarative Release Metadata & Runtime Handles
# ---------------------------------------------------------------------------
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
    channels: tuple[str, ...] = ()
    target_stoichiometry: Mapping[str, float] = field(default_factory=dict)
    bundled_offline: bool = False
    default_observables: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.channels:
            object.__setattr__(self, "channels", (self.channel,))
        if not self.default_observables:
            object.__setattr__(self, "default_observables", self.observables)


ExperimentalReleaseSpec = ExperimentalReleaseInfo


@dataclass(frozen=True)
class ReleasePrediction:
    """Standardized result of evaluating generated events against an experimental release."""

    pred: np.ndarray
    cov_mc: Optional[np.ndarray] = None
    n_events: int = 0
    n_signal: int = 0
    ess: float = 0.0
    per_observable: Dict[str, Any] = field(default_factory=dict)


@dataclass
class CustomExperimentalRelease:
    """User-defined experimental cross-section release for adapting NUTMEG."""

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


EvalFn = Callable[
    [Mapping[str, np.ndarray], float, Optional[np.ndarray], Optional[Mapping[str, Any]]],
    ReleasePrediction,
]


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
    kind: str
    extra: dict[str, Any] = field(default_factory=dict)
    channels: tuple[str, ...] = ()
    target_stoichiometry: Mapping[str, float] = field(default_factory=dict)
    _predict_fn: Optional[EvalFn] = field(default=None, repr=False)
    _block_spec_fn: Optional[Callable[..., Any]] = field(default=None, repr=False)

    def __post_init__(self) -> None:
        if not self.channels:
            self.channels = (self.channel,)

    @property
    def n_bins(self) -> int:
        return int(self.data.shape[0])

    def predict_events(
        self,
        events: Mapping[str, np.ndarray],
        *,
        mean_sigma_tot_1e38: float = 1.0,
        weights: Optional[np.ndarray] = None,
        extra_channel_events: Optional[Mapping[str, Any]] = None,
    ) -> ReleasePrediction:
        """Evaluate an event batch uniformly via the plugin's bound prediction operator."""
        if self._predict_fn is None:
            raise NotImplementedError(f"Release {self.name!r} has no bound prediction operator")
        return self._predict_fn(events, float(mean_sigma_tot_1e38), weights, extra_channel_events)

    def to_block_spec(self, **kwargs: Any) -> Any:
        """Export this loaded release as an ``ExperimentBlockSpec`` for multi-experiment UQ."""
        if self._block_spec_fn is not None:
            return self._block_spec_fn(**kwargs)
        from nutmeg.uq.linalg import corr_spd_projection
        from nutmeg.uq.tension import ExperimentBlockSpec

        proj = corr_spd_projection(self.covariance, corr_eig_tol=1e-11)
        q = proj["q_proj"]
        return ExperimentBlockSpec(
            name=kwargs.get("block_name") or self.name,
            beamline=self.beamline,
            channel=self.channel,
            y_data=q.T @ self.data,
            c_tot=proj["c_proj"],
            j_flux=None,
            w_phys=None,
            unit_scale_to_1e38=1.0,
            metadata={"experiment": self.experiment, "observables": list(self.observable_names)},
        )

    def sample_flux_energies(
        self,
        n_events: int,
        *,
        rng: np.random.Generator,
        e_min: float,
        e_max: float,
    ) -> np.ndarray:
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
            "channels": list(self.channels),
            "citation": self.citation,
            "units": self.units,
            "observables": list(self.observable_names),
            "n_bins": self.n_bins,
            "flux_bins": int(self.flux_e_lo.shape[0]),
            "flux_range_gev": [float(self.flux_e_lo.min()), float(self.flux_e_hi.max())],
            "covariance_min_eig": float(eig.min()),
            "covariance_max_eig": float(eig.max()),
        }


LoadedRelease = LoadedExperimentalRelease


@dataclass(frozen=True)
class ExperimentalReleasePlugin:
    """Declarative registry entry mapping an experimental release spec to a lazy loader."""

    info: ExperimentalReleaseInfo
    loader_module: str
    loader_attr: str = "load_release_plugin"
    aliases: tuple[str, ...] = ()

    def load(
        self,
        *,
        data_root: str | Path | None = None,
        observables: Sequence[str] | None = None,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        **kwargs: Any,
    ) -> LoadedExperimentalRelease:
        import importlib

        mod = importlib.import_module(self.loader_module)
        fn = getattr(mod, self.loader_attr)
        return fn(
            self.info,
            data_root=data_root,
            observables=observables,
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            **kwargs,
        )


def block_diag_covs(mats: Sequence[np.ndarray]) -> np.ndarray:
    """Assemble a dense block-diagonal covariance matrix from per-observable blocks."""
    total = sum(int(m.shape[0]) for m in mats)
    out = np.zeros((total, total), dtype=np.float64)
    offset = 0
    for m in mats:
        k = int(m.shape[0])
        out[offset : offset + k, offset : offset + k] = m
        offset += k
    return out
