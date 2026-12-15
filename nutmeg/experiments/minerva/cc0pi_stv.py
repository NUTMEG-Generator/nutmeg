"""MINERvA LE numu CC0pi + >=1p Single Transverse Variable (STV) evaluator on CH.

References:
    MINERvA Collaboration, Phys. Rev. Lett. 121, 022504 (2018);
    MINERvA Collaboration, Phys. Rev. D 101, 092001 (2020) (updated ROOT release).

Supports both filesystem ROOT/TXT releases (when ``data_dir`` exists) and offline
bundled ``nutmeg.experiments.data/minerva_le_cc0pi_stv.npz`` tables (zero ``uproot``
or ``data/experimental`` dependency).
"""
from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from nutmeg.experiments.kinematics import (
    PROTON_PDG,
    active_non_remnant_slots,
    bin_1d_strict,
    compute_stv_kinematics,
    indicator_from_bin_ids,
    resolve_beam_unit,
)
from nutmeg.experiments.observables import ExternalObservableData
from nutmeg.experiments.schema import (
    CH_PER_NUCLEON_FROM_C12,
    CH_STOICHIOMETRY,
    MODEL_E_MAX_GEV,
    MODEL_E_MIN_GEV,
    ExperimentalReleaseInfo,
    LoadedExperimentalRelease,
    ReleasePrediction,
    block_diag_covs,
    load_bundled_npz,
    resolve_release_subdir,
)
from nutmeg.experiments.t2k.cc0pi_stv import select_cc0pi_base, select_t2k_nd280_stv
from nutmeg.uq.linalg import compute_shared_event_kish_cov_from_bin_ids
from nutmeg.uq.rate_flux import BinnedFluxSpectrum

MINERVA_STV_HEADLINE_OBSERVABLES: Tuple[str, ...] = ("dpt", "dalphat", "dphit", "pn")
MINERVA_STV_OBSERVABLES: Tuple[str, ...] = ("dpt", "dalphat", "dphit", "pn", "dpTx", "dpTy")

_PRD101_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("dpt", "dpt", r"$\delta p_T$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
    ("dalphat", "dalphat", r"$\delta \alpha_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
    ("dphit", "dphit", r"$\delta \phi_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
    ("pn", "neutronmomentum", r"$p_n$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
    ("dpTx", "dpTx", r"$\delta p_{Tx}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
    ("dpTy", "dpTy", r"$\delta p_{Ty}$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
)

_PRL121_SPECS: Tuple[Tuple[str, str, str, str], ...] = (
    ("dpt", "G", r"$\delta p_T$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
    ("dalphat", "F", r"$\delta \alpha_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
    ("dphit", "H", r"$\delta \phi_T$ [deg]", "1e-38 cm^2 / deg / nucleon"),
    ("pn", "E", r"$p_n$ [GeV/$c$]", "1e-38 cm^2 / (GeV/c) / nucleon"),
)


def select_minerva_le_stv(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    """Exact MINERvA LE PRL 121 / PRD 101 STV selection & kinematics (NUISANCE ``isCC0piNp_MINERvA_STV``)."""
    pdg = np.asarray(final_pdg, dtype=np.int64)
    p4 = np.asarray(final_p4, dtype=np.float64)
    n_ev = int(pdg.shape[0])
    active = active_non_remnant_slots(pdg, slot_mask)

    cc0pi, p4_mu = select_cc0pi_base(pdg, p4, slot_mask)
    u_nu = resolve_beam_unit(n_ev, beam_dir)

    v_all = p4[..., 1:4]
    pmag_all = np.linalg.norm(v_all, axis=-1)
    pl_all = np.einsum("ijk,ik->ij", v_all, u_nu)
    cos_all = np.clip(pl_all / np.maximum(pmag_all, 1e-30), -1.0, 1.0)

    cos_70 = math.cos(math.radians(70.0))
    cos_20 = math.cos(math.radians(20.0))

    prot_in_win = (
        active
        & (pdg == PROTON_PDG)
        & (pmag_all > 0.45)
        & (pmag_all < 1.2)
        & (cos_all > cos_70)
    )
    has_prot_win = np.any(prot_in_win, axis=1)
    p_slot = np.argmax(np.where(prot_in_win, pmag_all, -1.0), axis=1)
    row_idx = np.arange(n_ev, dtype=np.int64)
    p4_p = np.where(has_prot_win[:, None], p4[row_idx, p_slot], 0.0)

    kin = compute_stv_kinematics(p4_mu, p4_p, beam_dir=beam_dir)
    sig = (
        cc0pi
        & has_prot_win
        & (kin["p_mu"] > 1.5)
        & (kin["p_mu"] < 10.0)
        & (kin["cos_theta_mu"] > cos_20)
    )
    return {
        "signal_mask": sig,
        "cc0pi_mask": cc0pi,
        "p4_mu": p4_mu,
        "p4_p": p4_p,
        "kinematics": kin,
    }


def verify_nu14_p_cc0pi_null_signal(
    final_pdg: np.ndarray,
    final_p4: np.ndarray,
    slot_mask: Optional[np.ndarray] = None,
    *,
    beam_dir: Optional[np.ndarray] = None,
    raise_on_nonzero: bool = False,
) -> Dict[str, Any]:
    """Verification hook confirming free-proton ``nu14_p`` CC0pi signal vanishes."""
    n_ev = int(np.asarray(final_pdg).shape[0])
    t2k_sel = select_t2k_nd280_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
    min_sel = select_minerva_le_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
    n_cc0pi = int(np.sum(t2k_sel["cc0pi_mask"]))
    n_t2k = int(np.sum(t2k_sel["signal_mask"]))
    n_minerva = int(np.sum(min_sel["signal_mask"]))
    denom = float(max(n_ev, 1))
    res = {
        "n_events": n_ev,
        "n_cc0pi_any": n_cc0pi,
        "frac_cc0pi_any": n_cc0pi / denom,
        "n_t2k_stv_signal": n_t2k,
        "frac_t2k_stv_signal": n_t2k / denom,
        "n_minerva_stv_signal": n_minerva,
        "frac_minerva_stv_signal": n_minerva / denom,
        "strictly_zero_stv": bool(n_t2k == 0 and n_minerva == 0),
        "strictly_zero_cc0pi": bool(n_cc0pi == 0),
    }
    if raise_on_nonzero and not res["strictly_zero_cc0pi"]:
        raise AssertionError(
            f"nu14_p charge-conservation check failed: n_cc0pi_any={n_cc0pi}, "
            f"n_t2k_stv_signal={n_t2k}, n_minerva_stv_signal={n_minerva} out of {n_ev} events"
        )
    return res


def load_minerva_le_2016_flux(
    data_dir: Path,
    *,
    e_min_support: float = MODEL_E_MIN_GEV,
    e_max_support: float = MODEL_E_MAX_GEV,
    subdivide_gev: Optional[float] = 0.1,
) -> BinnedFluxSpectrum:
    """Load MINERvA LE FHC NuMI ``nu_mu`` flux from ``numuFHC_PRD94_092005.txt``."""
    txt_path = data_dir / "numuFHC_PRD94_092005.txt"
    if not txt_path.is_file():
        raise FileNotFoundError(f"MINERvA LE flux file not found: {txt_path}")
    first_line = ""
    with txt_path.open("r", encoding="utf-8") as fp:
        for line in fp:
            if line.strip():
                first_line = line
                break
    phi_m2 = np.fromstring(first_line, sep=" ", dtype=np.float64)
    if phi_m2.size != 200:
        raise ValueError(f"Expected 200 0.5-GeV bins in {txt_path}, got {phi_m2.size}")
    edges = np.linspace(0.0, 100.0, phi_m2.size + 1, dtype=np.float64)
    phi_cm2 = phi_m2 * 1.0e-4
    return BinnedFluxSpectrum.from_binned_flux(
        name="minerva_le_2016_fhc_numu",
        beamline="numi_le_fhc",
        e_lo_full=edges[:-1],
        e_hi_full=edges[1:],
        phi_bin_full=phi_cm2,
        e_min_support=e_min_support,
        e_max_support=e_max_support,
        subdivide_gev=subdivide_gev,
        source_file=str(txt_path),
    )


def _parse_prl121_group(text: str, grp: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse one table group (E/F/G/H) from ``PRL121_022504_SupplementalMaterial2.txt``."""
    parts = re.split(rf"(?=Table {grp}\.\d:)", text)
    sec: Dict[int, str] = {}
    for p in parts[1:]:
        m = re.match(rf"Table {grp}\.(\d):", p)
        if m:
            sec[int(m.group(1))] = p.split("\nTable ")[0]

    def _exp(s: str) -> int:
        m_e = re.search(r"10\$\^\{-(\d+)\}\$", s)
        if m_e is None:
            raise ValueError(f"Could not parse 10^-k scale in PRL121 group {grp}")
        return int(m_e.group(1))

    s1 = sec[1]
    dash_first = s1.find("----")
    dash_last = s1.rfind("----")
    edges_blk = s1[:dash_first].split("\n\n")[-1]
    edges = np.array([float(x) for x in edges_blk.split()], dtype=np.float64)
    vals = np.array([float(x) for x in s1[dash_last:].split("\n", 1)[1].split()], dtype=np.float64)
    vals_1e38 = vals * (10.0 ** (38 - _exp(s1)))

    s2 = sec[2]
    errs = np.array([float(x) for x in s2[s2.rfind("----") :].split("\n", 1)[1].split()], dtype=np.float64)
    errs_1e38 = errs * (10.0 ** (38 - _exp(s2)))

    s3 = sec[3]
    u_raw = np.array([float(x) for x in s3.split("its transpose.")[1].split()], dtype=np.float64)
    u_1e38 = u_raw.reshape(vals_1e38.size, vals_1e38.size) * (10.0 ** (38 - _exp(s3)))
    cov_1e38 = u_1e38.T @ u_1e38
    cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)
    return edges, vals_1e38, errs_1e38, cov_1e38


class MINERvALESTVEvaluator:
    """Evaluator for MINERvA LE ``nu_mu CC0pi + >=1p`` STV on CH (PRL 121, 022504 / PRD 101, 092001)."""

    def __init__(
        self,
        data_dir: str | Path | None = None,
        *,
        release_variant: str = "prd101_updated",
        corr_eig_tol: float = 1e-11,
        e_min_support: float = MODEL_E_MIN_GEV,
        e_max_support: float = MODEL_E_MAX_GEV,
        flux_subdivide_gev: Optional[float] = 0.1,
        per_nucleon_scale: float = CH_PER_NUCLEON_FROM_C12,
    ) -> None:
        v_norm = str(release_variant).strip().lower()
        if v_norm not in ("prd101_updated", "prl121_original"):
            raise ValueError(
                f"Unsupported MINERvA release_variant={release_variant!r}; "
                "expected 'prd101_updated' or 'prl121_original'"
            )
        self.data_dir = None if data_dir is None else Path(data_dir)
        self.release_variant = v_norm
        self.corr_eig_tol = float(corr_eig_tol)
        self.per_nucleon_scale = float(per_nucleon_scale)
        self.observables: Dict[str, ExternalObservableData] = {}

        if v_norm == "prd101_updated":
            use_fs = (
                self.data_dir is not None
                and self.data_dir.is_dir()
                and (self.data_dir / "PRD101_092001_MINERvA_DataRelease_Updated.root").is_file()
                and (self.data_dir / "numuFHC_PRD94_092005.txt").is_file()
            )
            if use_fs:
                try:
                    import uproot  # noqa: F401
                except Exception:
                    use_fs = False
        else:
            use_fs = (
                self.data_dir is not None
                and self.data_dir.is_dir()
                and (self.data_dir / "PRL121_022504_SupplementalMaterial2.txt").is_file()
                and (self.data_dir / "numuFHC_PRD94_092005.txt").is_file()
            )

        if use_fs:
            assert self.data_dir is not None
            self.flux = load_minerva_le_2016_flux(
                self.data_dir,
                e_min_support=e_min_support,
                e_max_support=e_max_support,
                subdivide_gev=flux_subdivide_gev,
            )
            if v_norm == "prd101_updated":
                self._load_prd101_root(self.data_dir)
            else:
                self._load_prl121_txt(self.data_dir)
        else:
            self._load_from_bundled(
                e_min_support=e_min_support,
                e_max_support=e_max_support,
                subdivide_gev=flux_subdivide_gev,
            )

    def _load_prd101_root(self, d: Path) -> None:
        import uproot

        rpath = d / "PRD101_092001_MINERvA_DataRelease_Updated.root"
        with uproot.open(rpath) as rf:
            for name, rkey, label, unit in _PRD101_SPECS:
                tlist = rf[rkey]
                h_tot, h_stat, cov_obj = tlist[0], tlist[1], tlist[2]
                v_raw = np.asarray(h_tot.values(flow=False), dtype=np.float64)
                e_raw = np.asarray(h_tot.errors(flow=False), dtype=np.float64)
                es_raw = np.asarray(h_stat.errors(flow=False), dtype=np.float64)
                edges_raw = np.asarray(h_tot.axis().edges(flow=False), dtype=np.float64)

                nr, nc = int(cov_obj.member("fNrows")), int(cov_obj.member("fNcols"))
                cov_full = np.asarray(cov_obj.member("fElements"), dtype=np.float64).reshape(nr, nc)
                if nr == v_raw.size + 2 and nc == v_raw.size + 2:
                    cov_inner = cov_full[1:-1, 1:-1]
                elif nr == v_raw.size and nc == v_raw.size:
                    cov_inner = cov_full
                else:
                    raise ValueError(
                        f"MINERvA {rkey}: unexpected TMatrixD shape ({nr}, {nc}) for {v_raw.size} bins"
                    )

                active = e_raw > 0.0
                act_idx = np.flatnonzero(active)
                if act_idx.size == 0 or not np.array_equal(
                    act_idx, np.arange(act_idx[0], act_idx[-1] + 1)
                ):
                    raise ValueError(f"MINERvA {rkey}: active bins are not contiguous: {act_idx.tolist()}")

                edges = np.concatenate([edges_raw[act_idx], [edges_raw[act_idx[-1] + 1]]])
                vals_1e38 = v_raw[active] * 1.0e38
                errs_1e38 = e_raw[active] * 1.0e38
                err_stat_1e38 = es_raw[active] * 1.0e38
                cov_1e38 = cov_inner[np.ix_(active, active)] * 1.0e76
                cov_1e38 = 0.5 * (cov_1e38 + cov_1e38.T)

                diag_sd = np.sqrt(np.maximum(np.diag(cov_1e38), 0.0))
                rel_diag = float(np.max(np.abs(diag_sd - errs_1e38) / np.maximum(errs_1e38, 1e-30)))
                if rel_diag > 1e-5:
                    raise ValueError(
                        f"MINERvA {rkey}: sqrt(diag(cov)) disagrees with TH1D errors ({rel_diag:.3e})"
                    )

                self.observables[name] = ExternalObservableData.from_arrays(
                    experiment="minerva_le_stv_ch",
                    name=name,
                    label=label,
                    unit=unit,
                    edges=edges,
                    y_data_1e38=vals_1e38,
                    err_tot_1e38=errs_1e38,
                    err_stat_1e38=err_stat_1e38,
                    cov_tot_1e38=cov_1e38,
                    corr_eig_tol=self.corr_eig_tol,
                    per_nucleon_scale=self.per_nucleon_scale,
                    normalization_kind="per_nucleon_CH",
                    release_variant="prd101_updated",
                    source_file=str(rpath),
                )

    def _load_prl121_txt(self, d: Path) -> None:
        tpath = d / "PRL121_022504_SupplementalMaterial2.txt"
        txt = tpath.read_text(encoding="utf-8")
        for name, grp, label, unit in _PRL121_SPECS:
            edges, vals_1e38, _errs_table, cov_1e38 = _parse_prl121_group(txt, grp)
            errs_1e38 = np.sqrt(np.maximum(np.diag(cov_1e38), 0.0))
            self.observables[name] = ExternalObservableData.from_arrays(
                experiment="minerva_le_stv_ch",
                name=name,
                label=label,
                unit=unit,
                edges=edges,
                y_data_1e38=vals_1e38,
                err_tot_1e38=errs_1e38,
                cov_tot_1e38=cov_1e38,
                corr_eig_tol=self.corr_eig_tol,
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant="prl121_original",
                source_file=str(tpath),
            )

    def _load_from_bundled(
        self,
        *,
        e_min_support: float,
        e_max_support: float,
        subdivide_gev: Optional[float],
    ) -> None:
        z = load_bundled_npz("minerva_le_cc0pi_stv.npz")
        src = "bundled://nutmeg.experiments.data/minerva_le_cc0pi_stv.npz"
        self.flux = BinnedFluxSpectrum.from_binned_flux(
            name="minerva_le_2016_fhc_numu",
            beamline="numi_le_fhc",
            e_lo_full=z["flux_e_lo_full"],
            e_hi_full=z["flux_e_hi_full"],
            phi_bin_full=z["flux_phi_bin_full"],
            e_min_support=e_min_support,
            e_max_support=e_max_support,
            subdivide_gev=subdivide_gev,
            source_file=src,
        )
        specs = _PRD101_SPECS if self.release_variant == "prd101_updated" else _PRL121_SPECS
        for name, _key, label, unit in specs:
            p = f"{self.release_variant}__{name}__"
            err_stat = z.get(f"{p}err_stat_1e38")
            self.observables[name] = ExternalObservableData.from_arrays(
                experiment="minerva_le_stv_ch",
                name=name,
                label=label,
                unit=unit,
                edges=z[f"{p}edges"],
                y_data_1e38=z[f"{p}y_data_1e38"],
                err_tot_1e38=z[f"{p}err_tot_1e38"],
                err_stat_1e38=err_stat,
                cov_tot_1e38=z[f"{p}cov_tot_1e38"],
                corr_eig_tol=self.corr_eig_tol,
                per_nucleon_scale=self.per_nucleon_scale,
                normalization_kind="per_nucleon_CH",
                release_variant=self.release_variant,
                source_file=src,
            )

    @classmethod
    def load(cls, data_dir: str | Path | None = None, **kwargs: Any) -> "MINERvALESTVEvaluator":
        return cls(data_dir, **kwargs)

    @classmethod
    def from_bundled(cls, **kwargs: Any) -> "MINERvALESTVEvaluator":
        return cls(None, **kwargs)

    @property
    def observable_names(self) -> Tuple[str, ...]:
        return tuple(self.observables.keys())

    def observable(self, name: str) -> ExternalObservableData:
        return self.observables[name]

    def event_inclusive_bin_indicators(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray] = None,
        *,
        observable_names: Optional[Sequence[str]] = None,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
        compute_kish_cov: bool = True,
        return_indicator: bool = True,
    ) -> Dict[str, Any]:
        names = tuple(self.observables.keys()) if observable_names is None else tuple(observable_names)
        sel = select_minerva_le_stv(final_pdg, final_p4, slot_mask, beam_dir=beam_dir)
        sig = sel["signal_mask"]
        kin = sel["kinematics"]
        var_map = {
            "dpt": kin["dpt"],
            "dalphat": kin["dalphat_deg"],
            "dphit": kin["dphit_deg"],
            "pn": kin["pn"],
            "dpTx": kin["dpTx"],
            "dpTy": kin["dpTy"],
        }
        out_obs: Dict[str, Dict[str, Any]] = {}
        w_norm = None
        if (not compute_kish_cov) and (weights is not None):
            w_raw = np.asarray(weights, dtype=np.float64).reshape(-1)
            w_arr = np.where(w_raw > 0.0, w_raw, 0.0)
            w_norm = w_arr / max(float(np.sum(w_arr)), 1e-30)
        for oname in names:
            obs = self.observables[oname]
            b_ids = bin_1d_strict(var_map[oname], obs.edges, sig)
            entry: Dict[str, Any] = {"bin_ids": b_ids, "n_in_range": int(np.sum(b_ids >= 0))}
            if return_indicator:
                entry["indicator"] = indicator_from_bin_ids(b_ids, obs.n_bins)
            if compute_kish_cov:
                r_inc, cov_r, ess = compute_shared_event_kish_cov_from_bin_ids(
                    b_ids, obs.n_bins, weights=weights
                )
                entry["r_inc"] = r_inc
                entry["cov_r_inc"] = cov_r
                entry["ess"] = ess
            else:
                n_ev = int(b_ids.shape[0])
                if n_ev == 0:
                    entry["r_inc"] = np.zeros(obs.n_bins, dtype=np.float64)
                else:
                    valid = (b_ids >= 0) & (b_ids < obs.n_bins)
                    if w_norm is None:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], minlength=obs.n_bins).astype(np.float64) / float(n_ev)
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
                    else:
                        entry["r_inc"] = (
                            np.bincount(b_ids[valid], weights=w_norm[valid], minlength=obs.n_bins).astype(
                                np.float64, copy=False
                            )
                            if np.any(valid)
                            else np.zeros(obs.n_bins, dtype=np.float64)
                        )
            out_obs[oname] = entry
        return {
            "n_events": int(sig.size),
            "n_signal": int(np.sum(sig)),
            "signal_fraction": float(np.mean(sig)) if sig.size > 0 else 0.0,
            "signal_mask": sig,
            "observables": out_obs,
        }

    def evaluate_events(
        self,
        final_pdg: np.ndarray,
        final_p4: np.ndarray,
        slot_mask: Optional[np.ndarray],
        *,
        mean_sigma_tot_c12_1e38: float,
        observable_names: Optional[Sequence[str]] = None,
        weights: Optional[np.ndarray] = None,
        beam_dir: Optional[np.ndarray] = None,
    ) -> Dict[str, Any]:
        names = tuple(self.observables.keys()) if observable_names is None else tuple(observable_names)
        inds = self.event_inclusive_bin_indicators(
            final_pdg,
            final_p4,
            slot_mask,
            observable_names=names,
            weights=weights,
            beam_dir=beam_dir,
            compute_kish_cov=True,
            return_indicator=False,
        )
        sig_c12 = float(mean_sigma_tot_c12_1e38)
        results: Dict[str, Any] = {}
        for oname in names:
            obs = self.observables[oname]
            ie = inds["observables"][oname]
            m_diff = obs.m_diff_from_inc_prob()
            y_pred = sig_c12 * (m_diff @ ie["r_inc"])
            c_bank = (sig_c12 * sig_c12) * (m_diff @ ie["cov_r_inc"] @ m_diff.T)
            c_bank = 0.5 * (c_bank + c_bank.T)
            c_bank_q = obs.q_proj.T @ c_bank @ obs.q_proj
            c_bank_q = 0.5 * (c_bank_q + c_bank_q.T)
            sc = obs.score_prediction(y_pred)
            sc["c_bank_1e38"] = c_bank
            sc["c_bank_proj"] = c_bank_q
            sc["r_inc"] = ie["r_inc"]
            sc["n_in_range"] = ie["n_in_range"]
            sc["ess"] = ie["ess"]
            results[oname] = sc
        out: Dict[str, Any] = {
            "experiment": "minerva_le_stv_ch",
            "release_variant": self.release_variant,
            "n_events": inds["n_events"],
            "n_signal": inds["n_signal"],
            "signal_fraction": inds["signal_fraction"],
            "mean_sigma_tot_c12_1e38": sig_c12,
            "per_nucleon_scale": self.per_nucleon_scale,
            "flux_truncation": self.flux.to_truncation_dict(),
            "observables": results,
        }
        for oname, sc in results.items():
            out[oname] = sc
        return out

    def to_experiment_block_spec(
        self,
        observable_name: str = "dpt",
        *,
        beamline: str = "numi_le_fhc",
        channel: str = "nu14_C12",
        n_ref_wphys: float = 10000.0,
        block_name: Optional[str] = None,
    ) -> Any:
        return self.observables[observable_name].to_experiment_block_spec(
            beamline=beamline,
            channel=channel,
            n_ref_wphys=n_ref_wphys,
            block_name=block_name,
        )


def load_release_plugin(
    info: ExperimentalReleaseInfo,
    *,
    data_root: str | Path | None = None,
    observables: Sequence[str] | None = None,
    e_min_support: float = MODEL_E_MIN_GEV,
    e_max_support: float = MODEL_E_MAX_GEV,
    release_variant: str = "prd101_updated",
) -> LoadedExperimentalRelease:
    rel_dir = resolve_release_subdir(info.default_subdir, data_root=data_root)
    ev = MINERvALESTVEvaluator.load(
        rel_dir,
        release_variant=release_variant,
        e_min_support=e_min_support,
        e_max_support=e_max_support,
    )
    chosen = tuple(observables) if observables else info.default_observables
    data = np.concatenate([ev.observables[k].y_data_1e38 for k in chosen])
    cov = block_diag_covs([ev.observables[k].cov_tot_1e38 for k in chosen])

    def _predict(
        events: Mapping[str, np.ndarray],
        mean_sigma_tot_1e38: float,
        weights: Optional[np.ndarray],
        _extra: Optional[Mapping[str, Any]],
    ) -> ReleasePrediction:
        res = ev.evaluate_events(
            np.asarray(events["final_pdg"], dtype=np.int64),
            np.asarray(events["final_p4"], dtype=np.float64),
            np.asarray(events["final_mask"], dtype=bool) if "final_mask" in events else None,
            mean_sigma_tot_c12_1e38=float(mean_sigma_tot_1e38),
            observable_names=chosen,
            weights=weights,
        )
        obs_res = res["observables"]
        pred = np.concatenate([np.asarray(obs_res[k]["y_pred_1e38"], dtype=np.float64) for k in chosen])
        cov_mc = block_diag_covs([np.asarray(obs_res[k]["c_bank_1e38"], dtype=np.float64) for k in chosen])
        ess = float(obs_res[chosen[0]]["ess"]) if chosen else 0.0
        return ReleasePrediction(
            pred=pred,
            cov_mc=cov_mc,
            n_events=int(res["n_events"]),
            n_signal=int(res["n_signal"]),
            ess=ess,
            per_observable=obs_res,
        )

    def _block_spec(**kw: Any) -> Any:
        obs_name = kw.pop("observable_name", chosen[0])
        return ev.to_experiment_block_spec(obs_name, **kw)

    return LoadedExperimentalRelease(
        name=info.name,
        experiment=info.experiment,
        beamline=info.beamline,
        channel=info.channel,
        channels=info.channels,
        target_stoichiometry=CH_STOICHIOMETRY,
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
        _predict_fn=_predict,
        _block_spec_fn=_block_spec,
    )
