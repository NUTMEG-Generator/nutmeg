"""Unit tests for continuous flux-window disjointification and weighted-world truth loading."""
from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import torch


def _load_val_module():
    path = Path(__file__).resolve().parents[1] / "scripts" / "validate_m2_multichan_full_matrix.py"
    spec = importlib.util.spec_from_file_location("validate_m2_multichan_full_matrix", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_disjointify_flux_windows_overlaps_and_idempotence():
    mod = _load_val_module()

    # Exact case from AR23_20i / G21_11a high-E stitching: [0.11, 9.0] + [8.0, 10.0] + [10.0, 50.0]
    w_in = [(0.11, 9.0), (8.0, 10.0), (10.0, 50.0)]
    out = mod._disjointify_flux_windows(w_in)
    assert out == [(0.11, 8.0), (8.0, 10.0), (10.0, 50.0)]

    # Idempotence on already disjoint windows
    assert mod._disjointify_flux_windows(out) == out

    # Out-of-order input preserves original index positions
    w_shuf = [(10.0, 50.0), (0.11, 9.0), (8.0, 10.0)]
    out_shuf = mod._disjointify_flux_windows(w_shuf)
    assert out_shuf == [(10.0, 50.0), (0.11, 8.0), (8.0, 10.0)]

    # Identical/nested intervals produce pairwise-disjoint output with no empty negative spans
    w_dup = [(0.11, 50.0), (0.11, 50.0), (8.0, 10.0)]
    out_dup = mod._disjointify_flux_windows(w_dup)
    non_empty = sorted((lo, hi) for lo, hi in out_dup if hi > lo + 1e-12)
    for (a0, a1), (b0, b1) in zip(non_empty, non_empty[1:]):
        assert a1 <= b0 + 1e-12


def test_attach_zp_columns_val_s_weighted():
    mod = _load_val_module()
    plan = {"ndial": 4, "cap": 10.0}
    n = 6
    raw_w = torch.tensor([0.1, 0.2, 0.4, 0.6, 0.8, 0.9], dtype=torch.float64)

    def _mk_tab():
        return {
            "W": torch.ones(n),
            "weight": torch.ones(n),
            "zp_raw_weight": raw_w.clone(),
        }

    # Weighted world with apply_s_weighted=True applies physical sigma weight (~zp_raw_weight / mean_w)
    w_weighted = {"selection": "incl", "weights": "unit", "s_term": {"mode": "weighted"}}
    t_on = mod._attach_zp_columns_val(_mk_tab(), 2, w_weighted, 0.5, plan, np.random.default_rng(0), apply_s_weighted=True)
    np.testing.assert_allclose(t_on["zp_w"].numpy(), (raw_w / 0.5).numpy(), rtol=1e-12, atol=1e-12)

    # Forced-truth mode (apply_s_weighted=False) leaves unit weights unchanged
    t_off = mod._attach_zp_columns_val(_mk_tab(), 2, w_weighted, 0.5, plan, np.random.default_rng(0), apply_s_weighted=False)
    np.testing.assert_allclose(t_off["zp_w"].numpy(), np.ones(n), rtol=1e-12, atol=1e-12)

    # Stock world with weights="unit" leaves unit weights even when apply_s_weighted=True
    w_stock = {"selection": "incl", "weights": "unit", "s_term": {"mode": "stock"}}
    t_st = mod._attach_zp_columns_val(_mk_tab(), 0, w_stock, 0.5, plan, np.random.default_rng(0), apply_s_weighted=True)
    np.testing.assert_allclose(t_st["zp_w"].numpy(), np.ones(n), rtol=1e-12, atol=1e-12)

    # Raw-weighted world with weights="raw" takes raw branch (not double-weighted)
    w_raw = {"selection": "incl", "weights": "raw", "s_term": {"mode": "flux_tilt"}}
    t_raw = mod._attach_zp_columns_val(_mk_tab(), 8, w_raw, 0.5, plan, np.random.default_rng(0), apply_s_weighted=True)
    np.testing.assert_allclose(t_raw["zp_w"].numpy(), (raw_w / 0.5).numpy(), rtol=1e-12, atol=1e-12)


def test_synthetic_stitched_inve_density_continuity():
    """Verify disjointification + s_mode=weighted + q_n normalization produce exact smooth (1/E)*sigma(E)."""
    mod = _load_val_module()
    rng = np.random.default_rng(20261208)

    # Constant sigma_over_e(E) = sigma_0 * E cross section across [0.2, 50.0) GeV
    # Target (1/E) * sigma(E) ~ const across the entire [0.2, 50.0) interval!
    def _frb(lo: float, hi: float, fk: str, n_b: int = 8):
        edges = np.linspace(lo, hi, n_b + 1)
        if fk == "uniform":
            # sigma(E) = 1.0 * E => integral uniform(1.0) * E = 0.5 * (b1^2 - b0^2)
            l_int = np.log(0.5 * (edges[1:] ** 2 - edges[:-1] ** 2))
            return {"flux_kind": "uniform", "flux_value": 1.0, "edges": edges.tolist(), "log_int_target_1e38": l_int.tolist()}
        # power_law p=-1, E_ref=10: phi(E) = 10/E => integral (10/E) * E = 10*(b1 - b0)
        l_int = np.log(10.0 * (edges[1:] - edges[:-1]))
        return {
            "flux_kind": "power_law",
            "flux_power": -1.0,
            "flux_reference_gev": 10.0,
            "edges": edges.tolist(),
            "log_int_target_1e38": l_int.tolist(),
        }

    # Case 1: Overlapping [0.2, 9.0] + [8.0, 10.0] + [10.0, 50.0] (like AR23_20i)
    # Case 2: Uniform-in-E raw draws with s_mode="weighted" & zp_raw_weight = E/E_hi (like G18_10a_no_res)
    w_defs = [
        {"lo": 0.2, "hi": 9.0, "s_mode": "weighted", "src": "flat", "weights": "unit", "frb": _frb(0.2, 9.0, "uniform")},
        {"lo": 8.0, "hi": 10.0, "s_mode": "weighted", "src": "flat", "weights": "unit", "frb": _frb(8.0, 10.0, "uniform")},
        {"lo": 10.0, "hi": 50.0, "s_mode": "flux_tilt", "src": "inv_e", "weights": "unit", "frb": _frb(10.0, 50.0, "power_law")},
    ]
    w_clips = mod._disjointify_flux_windows([(d["lo"], d["hi"]) for d in w_defs])
    assert w_clips == [(0.2, 8.0), (8.0, 10.0), (10.0, 50.0)]

    n_tot = 300_000
    shares = np.array(
        [mod._world_target_integral({"s_term": {"flux_rate_bins": d["frb"]}}, lc, hc, "inv_e") for d, (lc, hc) in zip(w_defs, w_clips)]
    )
    shares /= shares.sum()
    quotas = np.round(shares * n_tot).astype(int)
    plan = {"ndial": 2, "cap": 10.0}

    all_e, all_w = [], []
    for wi, (d, (lc, hc), q_n) in enumerate(zip(w_defs, w_clips, quotas)):
        # Raw uniform draws in [lc, hc) with physical raw sigma weights w ~ E / hc (except inv_e world sampled already ~ dE)
        e_draws = rng.uniform(lc, hc, size=q_n)
        raw_w = e_draws / hc if d["s_mode"] == "weighted" else np.ones_like(e_draws)
        tab = {
            "W": torch.ones(q_n),
            "weight": torch.ones(q_n),
            "zp_raw_weight": torch.tensor(raw_w, dtype=torch.float64),
        }
        w_spec = {"selection": "incl", "weights": d["weights"], "s_term": {"mode": d["s_mode"]}}
        tab = mod._attach_zp_columns_val(tab, wi, w_spec, float(np.mean(raw_w)), plan, rng, apply_s_weighted=True)
        w_cur = tab["zp_w"].numpy()
        if d["src"] != "inv_e":
            w_cur = w_cur / np.clip(e_draws, 0.05, None)
        w_cur = w_cur * (float(q_n) / float(np.sum(w_cur)))
        all_e.append(e_draws)
        all_w.append(w_cur)

    e_cat = np.concatenate(all_e)
    w_cat = np.concatenate(all_w)
    # 1-GeV bins across [1.0, 49.0]: expected density per GeV is flat (since (1/E)*sigma(E) ~ const)
    bins = np.linspace(1.0, 49.0, 49)
    hist, _ = np.histogram(e_cat, bins=bins, weights=w_cat, density=True)
    expected = 1.0 / 48.0
    max_rel_dev = float(np.max(np.abs(hist - expected) / expected))
    assert max_rel_dev < 0.04, f"Discontinuity or spike in stitched (1/E)*sigma(E) density: max_rel_dev={max_rel_dev:.4f}"


def test_resolve_pair_flux_plan_rejects_forced_inve_on_flux_tilt():
    """Forcing flat/inv_e on flux_tilt worlds must fail fast unless allow_flux_mismatch=True."""
    import pytest

    mod = _load_val_module()

    def _mk_world(mode: str, source: str = "uniform", tag: str = "", lo: float = 0.2, hi: float = 50.0):
        return {"tag": tag, "e_lo_w": lo, "e_hi_w": hi, "s_term": {"mode": mode, "flux": {"source": source}}}

    w_flat = _mk_world("weighted", source="uniform", lo=0.2, hi=9.0)
    w_inve = _mk_world("flux_tilt", source="power_law:1/E", tag="inve_10_50", lo=10.0, hi=50.0)
    w_tilt = _mk_world("flux_tilt", source="accelerator_beam", tag="neut_beam", lo=0.2, hi=50.0)

    pair_tilt = {"channel": "nu14_C12", "generator": "NEUT/default", "worlds": [(0, w_tilt)]}
    pair_mixed = {"channel": "nu14_Ar40", "generator": "GENIE/G18_10a_NUISANCE", "worlds": [(0, w_inve), (1, w_tilt)]}
    pair_flat = {"channel": "nu14_Ar40", "generator": "GENIE/AR23_20i_00_000", "worlds": [(0, w_flat)]}
    pair_reweightable = {"channel": "nu14_Ar40", "generator": "GENIE/AR23_20i_00_000", "worlds": [(0, w_flat), (1, w_inve)]}

    for pair in (pair_tilt, pair_mixed):
        for fm in ("inv_e", "flat"):
            with pytest.raises(ValueError, match="non-reweightable source flux kinds"):
                mod._resolve_pair_flux_plan(pair, e_min=9.0, e_max=50.0, flux_mode=fm)
        assert mod._resolve_pair_flux_plan(pair, e_min=9.0, e_max=50.0, flux_mode="inv_e", allow_flux_mismatch=True)["resolved_flux"] == "inv_e"
        assert mod._resolve_pair_flux_plan(pair, e_min=9.0, e_max=50.0, flux_mode="auto")["resolved_flux"] == "world_native"

    assert mod._resolve_pair_flux_plan(pair_flat, e_min=0.2, e_max=9.0, flux_mode="inv_e")["resolved_flux"] == "inv_e"
    assert mod._resolve_pair_flux_plan(pair_reweightable, e_min=0.2, e_max=50.0, flux_mode="auto")["resolved_flux"] == "inv_e"
