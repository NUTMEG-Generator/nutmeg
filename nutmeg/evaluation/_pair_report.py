"""Pairwise physics-validation metrics, house-style vector PDF pages, and sidecar builders."""
from __future__ import annotations

import csv
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from nutmeg.observables import fine_structure as _fs
from nutmeg.plotting import validation as vs

RATE_KEYS: tuple[str, ...] = (
    "continuation_cc_like",
    "continuation_nc_like",
    "missing_continuation",
    "extra_continuation",
    "topology_0pi",
    "topology_1pi",
    "topology_multi_pi",
    "topology_Np",
    "topology_1p0pi",
    "topology_multip0pi",
    "topology_qe_like",
    "topology_photon_rich",
    "topology_neutron_rich",
    "topology_other",
    "negative_omega",
    "negative_y",
    "empty_event",
    "near_empty_event",
    "remnant_present",
    "invalid_remnant_AZ",
    "invalid_remnant_closure",
    "remnant_mass_approximated",
    "has_nonfinite",
    "has_negative_energy",
)

INTEGER_OBSERVABLES: frozenset[str] = frozenset(
    {
        "multiplicity",
        "n_p",
        "n_n",
        "n_pi",
        "n_gamma",
        "n_k",
        "n_other",
        "remnant_A",
        "remnant_Z",
        "remnant_N",
    }
)

HEADLINE_1D_OBSERVABLES: tuple[str, ...] = (
    "projectile_energy_GeV",
    "lepton_p",
    "lepton_costheta",
    "lepton_theta_deg",
    "Q2",
    "W_leptonic",
    "omega",
    "q",
    "x",
    "y",
    "h_visible_E",
    "sum_visible_p",
    "missing_energy",
    "missing_momentum",
    "delta_pT",
    "delta_alpha_T_deg",
    "delta_phi_T_deg",
    "cc0pi1p_delta_pT",
    "cc0pi1p_delta_alpha_T_deg",
    "cc0pi1p_delta_phi_T_deg",
    "multiplicity",
    "n_p",
    "n_n",
    "n_pi",
    "n_gamma",
    "n_k",
    "leading_p_p",
    "leading_p_theta_deg",
    "leading_pi_p",
    "leading_pi_theta_deg",
    "remnant_p",
    "remnant_excitation",
    "remnant_missing_mass_minus_ground",
    "closure_norm",
    "charge_residual",
    "baryon_residual",
)


@dataclass(frozen=True)
class ValidationRun:
    checkpoint: Path
    data: Path
    split: str
    output_dir: Path
    n_events: int
    samples_per_initial: int = 1
    batch_size: int = 1024
    device: str = "cuda"
    temperature: float = 1.0
    seed: int = 20261130
    plot_workers: int = 1
    force_projectile_energy_from_initial: bool = True
    energy_mode: str = "energy-flat"
    lepton_conditioning: str = "sampled"
    topology_conditioning: str = "sampled"
    recoil_conditioning: str = "sampled"
    target_plots: bool = False
    plot_detail: str = "full"


def _json_clean(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        fv = float(value)
        return fv if math.isfinite(fv) else None
    if isinstance(value, np.ndarray):
        return [_json_clean(v) for v in value.tolist()]
    if isinstance(value, Mapping):
        return {str(k): _json_clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_clean(v) for v in value]
    return value


def _sample_weights(table: Mapping[str, np.ndarray], n: int) -> np.ndarray:
    raw = table.get("sample_weight")
    if raw is None:
        return np.ones(n, dtype=np.float64)
    w = np.asarray(raw, dtype=np.float64).reshape(-1)
    if w.size != n:
        return np.ones(n, dtype=np.float64)
    return np.where(np.isfinite(w) & (w > 0.0), w, 0.0)


def _weighted_ks_and_w1(
    vt: np.ndarray, wt: np.ndarray, vg: np.ndarray, wg: np.ndarray
) -> tuple[float, float]:
    if vt.size < 2 or vg.size < 2 or wt.sum() <= 0.0 or wg.sum() <= 0.0:
        return float("nan"), float("nan")
    from scipy.stats import wasserstein_distance

    w1 = float(wasserstein_distance(vt, vg, u_weights=wt, v_weights=wg))
    all_v = np.concatenate([vt, vg])
    order = np.argsort(all_v, kind="mergesort")
    deltas_t = np.concatenate([wt / wt.sum(), np.zeros_like(wg)])[order]
    deltas_g = np.concatenate([np.zeros_like(wt), wg / wg.sum()])[order]
    cdf_diff = np.cumsum(deltas_t - deltas_g)
    sorted_v = all_v[order]
    step_ends = np.r_[sorted_v[:-1] != sorted_v[1:], True]
    ks = float(np.max(np.abs(cdf_diff[step_ends]))) if np.any(step_ends) else 0.0
    return ks, w1


def _choose_edges(vt: np.ndarray, vg: np.ndarray, name: str, bins: int) -> np.ndarray | None:
    pooled = np.concatenate([vt, vg])
    if pooled.size == 0:
        return None
    if name in INTEGER_OBSERVABLES:
        lo_i = int(math.floor(float(np.min(pooled))))
        hi_i = int(math.ceil(float(np.max(pooled))))
        hi_i = min(max(hi_i, lo_i + 1), lo_i + 80)
        return np.arange(lo_i - 0.5, hi_i + 1.5, 1.0, dtype=np.float64)
    if name in {"lepton_costheta"}:
        return np.linspace(-1.0, 1.0, max(int(bins), 10) + 1)
    if name.endswith("_theta_deg") or name in {"delta_alpha_T_deg", "delta_phi_T_deg", "cc0pi1p_delta_alpha_T_deg", "cc0pi1p_delta_phi_T_deg"}:
        return np.linspace(0.0, 180.0, max(int(bins), 10) + 1)
    if name == "lepton_phi_deg":
        return np.linspace(-180.0, 180.0, max(int(bins), 10) + 1)
    q_range = vs.finite_quantile_range([vt, vg], lo=0.2, hi=99.8)
    if q_range is None:
        lo_v, hi_v = float(np.min(pooled)), float(np.max(pooled))
        if not (math.isfinite(lo_v) and math.isfinite(hi_v)):
            return None
        span = max(abs(lo_v) * 0.05, 1.0e-5) if hi_v <= lo_v else (hi_v - lo_v)
        return np.linspace(lo_v - 0.5 * span, hi_v + 0.5 * span, max(int(bins), 10) + 1)
    lo_q, hi_q = q_range
    if lo_q >= 0.0 and lo_q < 0.08 * (hi_q - lo_q):
        lo_q = 0.0
    return np.linspace(lo_q, hi_q, max(int(bins), 10) + 1)


def _unclipped_weighted_hist(
    values: np.ndarray, weights: np.ndarray, edges: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return ``(density, density_err, raw_counts, underflow_weight, overflow_weight)`` without clipping."""
    under = float(weights[values < edges[0]].sum())
    over = float(weights[values > edges[-1]].sum())
    sumw, _ = np.histogram(values, bins=edges, weights=weights)
    sumw2, _ = np.histogram(values, bins=edges, weights=np.square(weights))
    counts, _ = np.histogram(values, bins=edges)
    total_w = float(weights.sum())
    widths = np.diff(edges)
    if total_w <= 0.0:
        zeros = np.zeros_like(widths, dtype=np.float64)
        return zeros, zeros, counts, under, over
    density = sumw / (total_w * widths)
    density_err = np.sqrt(np.maximum(sumw2, 0.0)) / (total_w * widths)
    return density, density_err, counts, under, over


def compute_metrics(
    truth: Mapping[str, np.ndarray],
    generated: Mapping[str, np.ndarray],
    *,
    bins: int = 50,
) -> dict[str, Any]:
    n_t = int(len(next(iter(truth.values())))) if truth else 0
    n_g = int(len(next(iter(generated.values())))) if generated else 0
    wt_all = _sample_weights(truth, n_t)
    wg_all = _sample_weights(generated, n_g)

    rates_out: dict[str, dict[str, Any]] = {}
    for key in RATE_KEYS:
        if key not in truth or key not in generated:
            continue
        at = np.asarray(truth[key], dtype=np.float64).reshape(-1)
        ag = np.asarray(generated[key], dtype=np.float64).reshape(-1)
        mt = np.isfinite(at)
        mg = np.isfinite(ag)
        wt = wt_all[mt]
        wg = wg_all[mg]
        rt = float(np.sum(at[mt] * wt) / max(wt.sum(), 1.0e-30)) if wt.sum() > 0 else float("nan")
        rg = float(np.sum(ag[mg] * wg) / max(wg.sum(), 1.0e-30)) if wg.sum() > 0 else float("nan")
        neff_t = float(wt.sum() ** 2 / max(np.square(wt).sum(), 1.0e-30)) if wt.sum() > 0 else 0.0
        neff_g = float(wg.sum() ** 2 / max(np.square(wg).sum(), 1.0e-30)) if wg.sum() > 0 else 0.0
        se_t = math.sqrt(max(rt * (1.0 - rt), 0.0) / max(neff_t, 1.0)) if math.isfinite(rt) and neff_t > 0 else float("nan")
        se_g = math.sqrt(max(rg * (1.0 - rg), 0.0) / max(neff_g, 1.0)) if math.isfinite(rg) and neff_g > 0 else float("nan")
        diff = abs(rg - rt) if (math.isfinite(rt) and math.isfinite(rg)) else float("nan")
        se_comb = math.hypot(se_t if math.isfinite(se_t) else 0.0, se_g if math.isfinite(se_g) else 0.0)
        z = (rg - rt) / max(se_comb, 1.0e-6) if (math.isfinite(diff) and se_comb > 0) else 0.0
        rates_out[key] = {
            "truth_rate": rt,
            "generated_rate": rg,
            "truth_se": se_t,
            "generated_se": se_g,
            "abs_diff": diff,
            "z_score": z,
        }

    continuous_out: dict[str, dict[str, Any]] = {}
    rate_set = set(RATE_KEYS)
    shared_keys = sorted(set(truth.keys()) & set(generated.keys()))
    for key in shared_keys:
        if key == "sample_weight" or key in rate_set or key.startswith(("fsl_", "fsm_", "fsx_", "fs_")):
            continue
        arr_t = np.asarray(truth[key])
        arr_g = np.asarray(generated[key])
        if arr_t.ndim != 1 or arr_g.ndim != 1:
            continue
        vt_raw = arr_t.astype(np.float64, copy=False)
        vg_raw = arr_g.astype(np.float64, copy=False)
        mt = np.isfinite(vt_raw)
        mg = np.isfinite(vg_raw)
        vt, wt = vt_raw[mt], wt_all[mt]
        vg, wg = vg_raw[mg], wg_all[mg]
        ks, w1 = _weighted_ks_and_w1(vt, wt, vg, wg)
        edges = _choose_edges(vt, vg, key, bins=bins)
        under_t = over_t = under_g = over_g = 0.0
        if edges is not None and vt.size and vg.size:
            _, _, _, under_t, over_t = _unclipped_weighted_hist(vt, wt, edges)
            _, _, _, under_g, over_g = _unclipped_weighted_hist(vg, wg, edges)
        mean_t = float(np.average(vt, weights=wt)) if vt.size and wt.sum() > 0 else float("nan")
        mean_g = float(np.average(vg, weights=wg)) if vg.size and wg.sum() > 0 else float("nan")
        continuous_out[key] = {
            "ks": ks,
            "wasserstein1": w1,
            "truth_mean": mean_t,
            "generated_mean": mean_g,
            "n_truth": int(vt.size),
            "n_generated": int(vg.size),
            "underflow_truth": under_t,
            "overflow_truth": over_t,
            "underflow_generated": under_g,
            "overflow_generated": over_g,
        }

    def _cat_severity(keys: Sequence[str]) -> float:
        vals = [
            float(continuous_out[k]["ks"]) / 0.02
            for k in keys
            if k in continuous_out and continuous_out[k]["ks"] is not None and math.isfinite(continuous_out[k]["ks"])
        ]
        return float(np.sqrt(np.mean(np.square(vals)))) if vals else 0.0

    lep_sev = _cat_severity(("projectile_energy_GeV", "lepton_p", "lepton_costheta", "Q2", "W_leptonic", "omega"))
    had_sev = _cat_severity(("h_visible_E", "delta_pT", "delta_alpha_T_deg", "delta_phi_T_deg", "multiplicity", "n_p", "n_pi"))
    rem_sev = _cat_severity(("remnant_p", "remnant_missing_mass_minus_ground", "closure_norm"))
    overall_sev = float(np.mean([lep_sev, had_sev, rem_sev]))

    return {
        "n_truth": n_t,
        "n_generated": n_g,
        "continuous": continuous_out,
        "rates": rates_out,
        "scores": {
            "overall": overall_sev,
            "categories": {
                "leptonic_inclusive_kinematics": lep_sev,
                "hadronic_kinematics": had_sev,
                "remnant_closure": rem_sev,
            },
        },
    }


def _counts_extra(labels: Sequence[str], counts: Sequence[int], selected: Sequence[int] | None = None) -> str:
    parts: list[str] = []
    for i, (lbl, tot) in enumerate(zip(labels, counts)):
        if selected is not None and selected[i] != tot:
            parts.append(f"{lbl}: N={tot:,} (selected={selected[i]:,})")
        else:
            parts.append(f"{lbl}: N={tot:,}")
    return "  |  ".join(parts)


def write_plots(
    truth: Mapping[str, np.ndarray],
    generated: Mapping[str, np.ndarray],
    metrics: Mapping[str, Any],
    pair_dir: str | Path,
    *,
    bins: int = 50,
    training_log: Any = None,
    plot_workers: int = 1,
    sample_labels: Sequence[str] = ("Truth", "Generated"),
    target_panels: Any = None,
    enable_target_plots: bool = False,
    plot_detail: str = "full",
    keep_pngs: bool = False,
    cross_section_curve: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    del training_log, plot_workers, target_panels, enable_target_plots
    out_dir = Path(pair_dir)
    plots_dir = out_dir / "plots"
    pdata_dir = out_dir / "plot_data"
    pdata_dir.mkdir(parents=True, exist_ok=True)
    if keep_pngs:
        plots_dir.mkdir(parents=True, exist_ok=True)

    n_t = int(len(next(iter(truth.values())))) if truth else 0
    n_g = int(len(next(iter(generated.values())))) if generated else 0
    wt_all = _sample_weights(truth, n_t)
    wg_all = _sample_weights(generated, n_g)
    labels = [str(sample_labels[0]), str(sample_labels[1])]
    manifest_rows: list[dict[str, Any]] = []

    obs_candidates = list(HEADLINE_1D_OBSERVABLES)
    if plot_detail == "full":
        for extra_k in sorted(set(truth.keys()) & set(generated.keys())):
            if (
                extra_k not in obs_candidates
                and extra_k != "sample_weight"
                and extra_k not in RATE_KEYS
                and not extra_k.startswith(("fsl_", "fsm_", "fsx_", "fs_"))
                and np.asarray(truth[extra_k]).ndim == 1
            ):
                obs_candidates.append(extra_k)

    write_per_page_pdf = vs._COLLECTED_FIGURES.get() is None
    with vs.validation_style(), vs.page_output_mode(pdf=write_per_page_pdf, png=keep_pngs):
        # 1. Topology & continuation rate pages
        rates_blk = metrics.get("rates", {}) if isinstance(metrics.get("rates"), Mapping) else {}
        topo_keys = [
            k
            for k in (
                "continuation_cc_like",
                "continuation_nc_like",
                "topology_0pi",
                "topology_1pi",
                "topology_multi_pi",
                "topology_Np",
                "topology_1p0pi",
                "topology_multip0pi",
                "topology_qe_like",
            )
            if k in rates_blk
        ]
        if topo_keys:
            rt_arr = np.asarray([float(rates_blk[k]["truth_rate"] or 0.0) for k in topo_keys], dtype=np.float64)
            rg_arr = np.asarray([float(rates_blk[k]["generated_rate"] or 0.0) for k in topo_keys], dtype=np.float64)
            et_arr = np.asarray([float(rates_blk[k]["truth_se"] or 0.0) for k in topo_keys], dtype=np.float64)
            eg_arr = np.asarray([float(rates_blk[k]["generated_se"] or 0.0) for k in topo_keys], dtype=np.float64)
            rel_plot = Path("plots") / "01_topology_rates.png"
            rel_csv = Path("plot_data") / "01_topology_rates.csv"
            vs.rate_bars_page(
                out_dir / rel_plot,
                topo_keys,
                labels,
                [rt_arr, rg_arr],
                [et_arr, eg_arr],
                title="Continuation & topology event fractions",
                extra=_counts_extra(labels, [n_t, n_g]),
                log_scale=False,
            )
            with (out_dir / rel_csv).open("w", newline="", encoding="utf-8") as fh:
                cw = csv.writer(fh)
                cw.writerow(["rate", "truth_rate", "truth_se", "generated_rate", "generated_se", "abs_diff"])
                for k, rt_v, et_v, rg_v, eg_v in zip(topo_keys, rt_arr, et_arr, rg_arr, eg_arr):
                    cw.writerow([k, f"{rt_v:.6g}", f"{et_v:.6g}", f"{rg_v:.6g}", f"{eg_v:.6g}", f"{abs(rg_v - rt_v):.6g}"])
            manifest_rows.append(
                {
                    "plot": str(rel_plot),
                    "data": str(rel_csv),
                    "kind": "topology_rates",
                    "observable": "topology_rates",
                    "n_truth": n_t,
                    "n_generated": n_g,
                }
            )

        # 2. Optional total cross-section curve page
        if isinstance(cross_section_curve, Mapping) and cross_section_curve.get("curve_e_gev"):
            rel_plot = Path("plots") / "02_cross_section.png"
            rel_csv = Path("plot_data") / "02_cross_section.csv"
            e_curve = np.asarray(cross_section_curve["curve_e_gev"], dtype=np.float64)
            y_curve = np.asarray(cross_section_curve["curve_sigma_over_e"], dtype=np.float64)
            t_e = cross_section_curve.get("truth_e_gev")
            t_y = cross_section_curve.get("truth_sigma_over_e")
            t_err = cross_section_curve.get("truth_sigma_over_e_err")
            vs.cross_section_page(
                out_dir / rel_plot,
                e_curve,
                [y_curve] if y_curve.ndim == 1 else list(y_curve),
                [labels[1]],
                truth_e_gev=None if t_e is None else np.asarray(t_e, dtype=np.float64),
                truth_sigma_over_e=None if t_y is None else np.asarray(t_y, dtype=np.float64),
                truth_sigma_over_e_err=None if t_err is None else np.asarray(t_err, dtype=np.float64),
                truth_label=labels[0],
                subtitle=vs.reference_subtitle(labels[0], _counts_extra(labels, [n_t, n_g])),
            )
            with (out_dir / rel_csv).open("w", newline="", encoding="utf-8") as fh:
                cw = csv.writer(fh)
                cw.writerow(["E_GeV", "model_sigma_over_E_1e38"])
                y1 = y_curve if y_curve.ndim == 1 else y_curve[0]
                for ev, yv in zip(e_curve, y1):
                    cw.writerow([f"{float(ev):.6g}", f"{float(yv):.6g}"])
            manifest_rows.append(
                {
                    "plot": str(rel_plot),
                    "data": str(rel_csv),
                    "kind": "cross_section",
                    "observable": "sigma_tot_over_E",
                    "n_truth": n_t,
                    "n_generated": n_g,
                }
            )

        # 3. 1D continuous & integer marginals (unclipped histograms + explicit under/overflow!)
        page_idx = 10
        for obs_name in obs_candidates:
            if obs_name not in truth or obs_name not in generated:
                continue
            vt_raw = np.asarray(truth[obs_name], dtype=np.float64).reshape(-1)
            vg_raw = np.asarray(generated[obs_name], dtype=np.float64).reshape(-1)
            mt = np.isfinite(vt_raw)
            mg = np.isfinite(vg_raw)
            vt, wt = vt_raw[mt], wt_all[mt]
            vg, wg = vg_raw[mg], wg_all[mg]
            if vt.size < 3 and vg.size < 3:
                continue
            edges = _choose_edges(vt, vg, obs_name, bins=bins)
            if edges is None:
                continue
            dt, et, ct, under_t, over_t = _unclipped_weighted_hist(vt, wt, edges)
            dg, eg, cg, under_g, over_g = _unclipped_weighted_hist(vg, wg, edges)

            xlabel = vs.axis_label(obs_name)
            is_int = obs_name in INTEGER_OBSERVABLES
            ylabel = "fraction of events" if is_int else vs.density_ylabel(xlabel)
            if is_int:
                widths = np.diff(edges)
                dt_plot, et_plot = dt * widths, et * widths
                dg_plot, eg_plot = dg * widths, eg * widths
            else:
                dt_plot, et_plot = dt, et
                dg_plot, eg_plot = dg, eg

            rel_plot = Path("plots") / f"{page_idx:02d}_{obs_name}.png"
            rel_csv = Path("plot_data") / f"{page_idx:02d}_{obs_name}.csv"
            page_idx += 1

            obs_metric = (metrics.get("continuous") or {}).get(obs_name, {})
            ks_v = obs_metric.get("ks")
            w1_v = obs_metric.get("wasserstein1")
            stat_note = ""
            if ks_v is not None and math.isfinite(float(ks_v)):
                stat_note = f"  |  KS={float(ks_v):.4f}"
                if w1_v is not None and math.isfinite(float(w1_v)):
                    stat_note += f", W1={float(w1_v):.4g}"
            extra = _counts_extra(labels, [n_t, n_g], selected=[int(vt.size), int(vg.size)]) + stat_note

            vs.overlay_page(
                out_dir / rel_plot,
                edges,
                labels,
                [dt_plot, dg_plot],
                [et_plot, eg_plot],
                title=vs.observable_title(obs_name),
                xlabel=xlabel,
                ylabel=ylabel,
                extra=extra,
                density=not is_int,
            )
            with (out_dir / rel_csv).open("w", newline="", encoding="utf-8") as fh:
                cw = csv.writer(fh)
                cw.writerow(
                    [
                        "bin_lo",
                        "bin_hi",
                        "truth_value",
                        "truth_err",
                        "generated_value",
                        "generated_err",
                        "truth_count",
                        "generated_count",
                        "underflow_truth",
                        "overflow_truth",
                        "underflow_generated",
                        "overflow_generated",
                    ]
                )
                for bi in range(len(dt_plot)):
                    cw.writerow(
                        [
                            f"{edges[bi]:.6g}",
                            f"{edges[bi + 1]:.6g}",
                            f"{dt_plot[bi]:.6g}",
                            f"{et_plot[bi]:.6g}",
                            f"{dg_plot[bi]:.6g}",
                            f"{eg_plot[bi]:.6g}",
                            int(ct[bi]),
                            int(cg[bi]),
                            f"{under_t:.6g}" if bi == 0 else "",
                            f"{over_t:.6g}" if bi == 0 else "",
                            f"{under_g:.6g}" if bi == 0 else "",
                            f"{over_g:.6g}" if bi == 0 else "",
                        ]
                    )
            manifest_rows.append(
                {
                    "plot": str(rel_plot),
                    "data": str(rel_csv),
                    "kind": "1d_marginal",
                    "observable": obs_name,
                    "n_truth": int(vt.size),
                    "n_generated": int(vg.size),
                }
            )

        # 4. Fine-structure pages when fine-structure columns are present
        if _fs.has_columns(truth) and _fs.has_columns(generated):
            fs_rows = _fs.write_fine_structure_plots(
                [(labels[0], dict(truth)), (labels[1], dict(generated))],
                out_dir,
                n_boot=200,
            )
            for row in fs_rows:
                manifest_rows.append(
                    {
                        "plot": str(row["plot"]),
                        "data": str(row["data"]),
                        "kind": str(row["kind"]),
                        "observable": str(row.get("kind", "fine_structure")),
                        "n_truth": n_t,
                        "n_generated": n_g,
                    }
                )

    manifest_path = pdata_dir / "manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=["plot", "data", "kind", "observable", "n_truth", "n_generated"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)
    return manifest_rows


def write_key_metrics_page(
    pair_dir: str | Path,
    labels: Sequence[str],
    metrics_by_label: Mapping[str, Mapping[str, Any]],
    *,
    keep_pngs: bool = False,
) -> Path:
    out_dir = Path(pair_dir)
    first_metrics = next(iter(metrics_by_label.values()), {})
    n_t = int(first_metrics.get("n_truth", 0))
    n_g = int(first_metrics.get("n_generated", 0))
    styles = vs.series_styles(list(labels))
    theme = vs.theme_colors()

    write_per_page_pdf = vs._COLLECTED_FIGURES.get() is None
    with vs.validation_style(), vs.page_output_mode(pdf=write_per_page_pdf, png=keep_pngs):
        subtitle = _counts_extra(labels, [n_t, *[int(m.get("n_generated", n_g)) for m in metrics_by_label.values()]])
        fig, rect = vs.new_page("Executive Physics Validation Scorecard", subtitle=subtitle, styles=styles)
        ax = fig.add_axes([rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]])
        ax.axis("off")

        model_lbl = str(labels[1]) if len(labels) > 1 else next(iter(metrics_by_label.keys()), "Generated")
        m = metrics_by_label.get(model_lbl, first_metrics)
        cont = m.get("continuous", {}) if isinstance(m.get("continuous"), Mapping) else {}
        rates = m.get("rates", {}) if isinstance(m.get("rates"), Mapping) else {}
        inv = m.get("m2_invariants", {}) if isinstance(m.get("m2_invariants"), Mapping) else {}

        rows: list[list[str]] = []
        if inv:
            rows.append(
                [
                    "Exact invariants",
                    f"valid={100.0 * float(inv.get('valid_frac', 1.0)):.2f}%",
                    f"ledger={100.0 * float(inv.get('ledger_exact_frac', 1.0)):.2f}%",
                    f"max|dP_lab|={float(inv.get('max_lab_closure_GeV', 0.0)):.2e} GeV",
                ]
            )
        for key in ("projectile_energy_GeV", "lepton_p", "lepton_costheta", "Q2", "W_leptonic", "h_visible_E", "delta_pT", "multiplicity"):
            if key not in cont:
                continue
            entry = cont[key]
            ks_v = entry.get("ks")
            w1_v = entry.get("wasserstein1")
            tm_v = entry.get("truth_mean")
            gm_v = entry.get("generated_mean")
            rows.append(
                [
                    vs.observable_title(key),
                    f"KS={float(ks_v):.4f}" if ks_v is not None and math.isfinite(float(ks_v)) else "n/a",
                    f"W1={float(w1_v):.4g}" if w1_v is not None and math.isfinite(float(w1_v)) else "n/a",
                    (
                        f"mean {float(tm_v):.4g} vs {float(gm_v):.4g}"
                        if (tm_v is not None and gm_v is not None and math.isfinite(float(tm_v)) and math.isfinite(float(gm_v)))
                        else "n/a"
                    ),
                ]
            )
        for rkey in ("continuation_cc_like", "topology_0pi", "topology_1p0pi"):
            if rkey not in rates:
                continue
            rentry = rates[rkey]
            rt_v = rentry.get("truth_rate")
            rg_v = rentry.get("generated_rate")
            df_v = rentry.get("abs_diff")
            if rt_v is not None and rg_v is not None and math.isfinite(float(rt_v)) and math.isfinite(float(rg_v)):
                rows.append(
                    [
                        f"Rate: {vs.rate_label(rkey)}",
                        f"truth={float(rt_v):.4f}",
                        f"gen={float(rg_v):.4f}",
                        f"|Delta|={float(df_v):.4f}",
                    ]
                )

        if rows:
            tbl = ax.table(
                cellText=rows,
                colLabels=["Observable / Check", "Primary Stat", "Secondary Stat", "Comparison"],
                loc="center",
                cellLoc="left",
            )
            tbl.auto_set_font_size(False)
            tbl.set_fontsize(9.0)
            tbl.scale(1.0, 1.45)
            for (ri, _ci), cell in tbl.get_celld().items():
                cell.set_edgecolor(theme["grid"])
                if ri == 0:
                    cell.set_facecolor(theme["faint"])
                    cell.set_text_props(color=theme["ink"], fontweight="bold")
                else:
                    cell.set_facecolor(theme["surface"])
        return vs.save_page(fig, out_dir / "plots" / "00_key_metrics.png")


def write_master_plot_pdf(
    pair_dir: str | Path,
    *,
    sample_counts: Mapping[str, int],
    keep_pngs: bool = False,
    collected_figures: Sequence[tuple[Path, Any]] | None = None,
) -> Path:
    import matplotlib as mpl
    import matplotlib.pyplot as plt
    from matplotlib.backends.backend_pdf import PdfPages

    out_dir = Path(pair_dir)
    pdf_path = out_dir / "master_plots.pdf"
    counts_footer = "Sampled events — " + "  |  ".join(f"{lbl}: N={int(cnt):,}" for lbl, cnt in sample_counts.items())
    theme = vs.theme_colors()

    ordered: list[tuple[Path, Any]] = []
    if collected_figures:
        key_pages = [item for item in collected_figures if "00_key_metrics" in item[0].name]
        other_pages = [item for item in collected_figures if "00_key_metrics" not in item[0].name]
        ordered = [*key_pages, *other_pages]

    with vs.validation_style(), mpl.rc_context({"pdf.fonttype": 42, "ps.fonttype": 42, "pdf.compression": 9}):
        with PdfPages(pdf_path) as pdf:
            # Contents / overview page with sampled event counts
            cover, rect = vs.new_page(
                "Physics Validation Master Report — Contents",
                subtitle=counts_footer,
                legend=False,
            )
            cax = cover.add_axes([rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1]])
            cax.axis("off")
            lines = [f"Sampled Event Counts:  {counts_footer}", ""]
            for idx, (p, _fig) in enumerate(ordered, start=2):
                rel = p.name if not p.is_relative_to(out_dir) else str(p.relative_to(out_dir))
                lines.append(f"Page {idx:02d}:  {rel}")
            cax.text(
                0.0,
                0.98,
                "\n".join(lines[:28]),
                transform=cax.transAxes,
                ha="left",
                va="top",
                fontsize=9.5,
                color=theme["ink"],
            )
            pdf.savefig(cover, facecolor=theme["surface"])
            plt.close(cover)

            for _path, fig in ordered:
                # Guarantee sampled event counts appear on every validation PDF page
                fig.text(
                    0.97,
                    0.018,
                    counts_footer,
                    ha="right",
                    va="bottom",
                    fontsize=7.8,
                    color=theme["muted"],
                )
                vs._rasterize_heavy_artists(fig)
                pdf.savefig(fig, facecolor=theme["surface"])
                plt.close(fig)

    # Remove intermediate per-page PDFs now consolidated into master_plots.pdf,
    # and remove plots/ directory when standalone PNGs were not requested.
    plots_dir = out_dir / "plots"
    if plots_dir.exists():
        for sub_pdf in plots_dir.rglob("*.pdf"):
            sub_pdf.unlink(missing_ok=True)
        if not keep_pngs:
            for sub_png in plots_dir.rglob("*.png"):
                sub_png.unlink(missing_ok=True)
            for subdir in sorted(plots_dir.rglob("*"), reverse=True):
                if subdir.is_dir() and not any(subdir.iterdir()):
                    subdir.rmdir()
            if not any(plots_dir.iterdir()):
                plots_dir.rmdir()
    return pdf_path


def write_summary(
    summary_md: str | Path,
    run_meta: ValidationRun,
    metrics: Mapping[str, Any],
    truth: Mapping[str, np.ndarray],
    generated: Mapping[str, np.ndarray],
) -> Path:
    del truth, generated
    md_path = Path(summary_md)
    n_t = int(metrics.get("n_truth", run_meta.n_events))
    n_g = int(metrics.get("n_generated", run_meta.n_events))
    inv = metrics.get("m2_invariants", {}) if isinstance(metrics.get("m2_invariants"), Mapping) else {}
    cont = metrics.get("continuous", {}) if isinstance(metrics.get("continuous"), Mapping) else {}
    rates = metrics.get("rates", {}) if isinstance(metrics.get("rates"), Mapping) else {}

    lines = [
        "# Physics Validation Summary",
        "",
        f"- **Checkpoint:** `{run_meta.checkpoint}`",
        f"- **Split:** `{run_meta.split}`",
        f"- **Sampled events:** truth = `{n_t:,}`, generated = `{n_g:,}`",
        f"- **Temperature:** `{run_meta.temperature}` (seed `{run_meta.seed}`)",
    ]
    if inv:
        lines.extend(
            [
                f"- **Channel / Generator:** `{inv.get('channel')}` / `{inv.get('generator')}`",
                f"- **Valid fraction:** `{100.0 * float(inv.get('valid_frac', 1.0)):.4f}%`",
                f"- **Exact ledger conservation:** `{100.0 * float(inv.get('ledger_exact_frac', 1.0)):.4f}%`",
                f"- **Max lab 4-momentum closure residual:** `{float(inv.get('max_lab_closure_GeV', 0.0)):.3e} GeV`",
            ]
        )

    lines.extend(
        [
            "",
            "## Key Continuous Observables",
            "",
            "| Observable | KS | W1 | Truth Mean | Generated Mean |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for key in HEADLINE_1D_OBSERVABLES[:16]:
        if key not in cont:
            continue
        e = cont[key]
        ks_s = f"{float(e['ks']):.4f}" if e.get("ks") is not None and math.isfinite(float(e["ks"])) else "n/a"
        w1_s = (
            f"{float(e['wasserstein1']):.4g}"
            if e.get("wasserstein1") is not None and math.isfinite(float(e["wasserstein1"]))
            else "n/a"
        )
        tm_s = (
            f"{float(e['truth_mean']):.4g}"
            if e.get("truth_mean") is not None and math.isfinite(float(e["truth_mean"]))
            else "n/a"
        )
        gm_s = (
            f"{float(e['generated_mean']):.4g}"
            if e.get("generated_mean") is not None and math.isfinite(float(e["generated_mean"]))
            else "n/a"
        )
        lines.append(f"| `{key}` | {ks_s} | {w1_s} | {tm_s} | {gm_s} |")

    if rates:
        lines.extend(
            [
                "",
                "## Continuation & Topology Rates",
                "",
                "| Rate | Truth | Generated | |Delta| |",
                "|---|---:|---:|---:|",
            ]
        )
        for rkey in RATE_KEYS:
            if rkey not in rates:
                continue
            re = rates[rkey]
            rt_v, rg_v, df_v = re.get("truth_rate"), re.get("generated_rate"), re.get("abs_diff")
            if rt_v is not None and rg_v is not None and math.isfinite(float(rt_v)) and math.isfinite(float(rg_v)):
                lines.append(f"| `{rkey}` | {float(rt_v):.4f} | {float(rg_v):.4f} | {float(df_v):.4f} |")

    fs_md = md_path.parent / "fine_structure_summary.md"
    if fs_md.exists():
        lines.extend(["", fs_md.read_text(encoding="utf-8").strip()])

    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path
