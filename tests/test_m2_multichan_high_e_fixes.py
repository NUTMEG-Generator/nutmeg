"""Unit tests for permanent high-E M2 fixes: QMAX contract, BRC high-E row conversion, and zero-p proton guards."""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from nutmeg.m2.builder import _convert_rows_high_e
from nutmeg.m2.qmax import (
    DEFAULT_QMAX,
    assert_qmax_checkpoint_compatible,
    install_k_qmax,
    parse_qmax_arg,
    patch_k_model_qmax_heads,
    recommended_qmax_for_e_hi,
    resolve_qmax,
    validate_qmax,
    verify_k_model_qmax,
)


def test_qmax_validation_resolution_and_compat():
    assert validate_qmax(10.0) == 10.0
    assert validate_qmax(50.0) == 50.0
    with pytest.raises(ValueError):
        validate_qmax(5.0)
    with pytest.raises(ValueError):
        validate_qmax(500.0)
    with pytest.raises(ValueError):
        validate_qmax(float("nan"))

    assert recommended_qmax_for_e_hi(9.0) == DEFAULT_QMAX
    assert recommended_qmax_for_e_hi(10.0) == DEFAULT_QMAX
    assert recommended_qmax_for_e_hi(50.0) == 50.0
    assert recommended_qmax_for_e_hi(49.2) == 50.0

    # Legacy checkpoints without 'qmax' resolve to 10.0 GeV
    assert resolve_qmax(None) == 10.0
    assert resolve_qmax({}) == 10.0
    assert resolve_qmax({"qmax": 50.0}) == 50.0

    # CLI parsing
    assert parse_qmax_arg("default", e_hi=50.0, has_warm_or_resume=False) == 10.0
    assert parse_qmax_arg("auto", e_hi=50.0, has_warm_or_resume=False) == 50.0
    assert parse_qmax_arg("auto", e_hi=50.0, has_warm_or_resume=True) == 10.0
    assert parse_qmax_arg("60", e_hi=50.0, has_warm_or_resume=False) == 60.0

    # Fail closed on checkpoint mismatch
    assert assert_qmax_checkpoint_compatible(10.0, {}) == 10.0
    assert assert_qmax_checkpoint_compatible(50.0, {"qmax": 50.0}) == 50.0
    with pytest.raises(ValueError, match="Incompatible K91 QMAX"):
        assert_qmax_checkpoint_compatible(50.0, {})
    with pytest.raises(ValueError, match="Incompatible K91 QMAX"):
        assert_qmax_checkpoint_compatible(10.0, {"qmax": 50.0})


def test_install_k_qmax_and_verify_heads(monkeypatch):
    fake_g29 = types.ModuleType("geom29")
    fake_g29.QMAX = 10.0
    fake_g29.S_GRID = 1e-3
    fake_g29.U_Q = math.asinh(10.0 / 1e-3)
    fake_g91 = types.ModuleType("geom91")
    fake_g91.QMAX = 10.0
    monkeypatch.setitem(sys.modules, "geom29", fake_g29)
    monkeypatch.setitem(sys.modules, "geom91", fake_g91)

    res = install_k_qmax(50.0)
    assert res["qmax"] == 50.0
    assert res["patched_geom29"] == 1.0
    assert res["patched_geom91"] == 1.0
    assert fake_g29.QMAX == 50.0
    assert fake_g91.QMAX == 50.0
    assert math.isclose(fake_g29.U_Q, math.asinh(50.0 / 1e-3), rel_tol=1e-12)

    good_model = SimpleNamespace(
        q_head=SimpleNamespace(s=1e-3, u1=math.asinh(50.0 / 1e-3)),
        xs_head=SimpleNamespace(s=1e-3, u1=math.asinh(50.0 / 1e-3)),
        qout_head=SimpleNamespace(xi_max=50.0),
    )
    checked = verify_k_model_qmax(good_model, 50.0)
    assert math.isclose(checked["q_head"], 50.0, rel_tol=1e-6)
    assert math.isclose(checked["xs_head"], 50.0, rel_tol=1e-6)
    assert checked["qout_head"] == 50.0
    assert good_model._qmax == 50.0

    bad_model = SimpleNamespace(q_head=SimpleNamespace(s=1e-3, u1=math.asinh(10.0 / 1e-3)))
    with pytest.raises(ValueError, match="disagrees with requested qmax"):
        verify_k_model_qmax(bad_model, 50.0)

    # pret31.PRET hardcodes xi_head at xi_max=10.0; verify patch_k_model_qmax_heads lifts u1/du to qmax=50.0
    # while leaving qmax=10.0 bit-identical.
    u0_xi = math.asinh(-40.0 / 1e-3)
    u1_10 = math.asinh(10.0 / 1e-3)
    du_10 = (u1_10 - u0_xi) / 32768.0
    xi_head_10 = SimpleNamespace(s=1e-3, N=32768, u0=u0_xi, u1=u1_10, du=du_10, xi_max=10.0)
    pret_model = SimpleNamespace(
        xi_head=xi_head_10,
        q_head=SimpleNamespace(s=1e-3, N=32768, u0=0.0, u1=math.asinh(50.0 / 1e-3), du=math.asinh(50.0 / 1e-3) / 32768.0),
    )
    patch_k_model_qmax_heads(pret_model, 10.0)
    assert xi_head_10.u1 == u1_10
    assert xi_head_10.du == du_10
    with pytest.raises(ValueError, match="xi_head"):
        verify_k_model_qmax(pret_model, 50.0)
    patched = patch_k_model_qmax_heads(pret_model, 50.0)
    assert math.isclose(patched["xi_head"], 50.0, rel_tol=1e-6)
    assert xi_head_10.u1 == math.asinh(50.0 / 1e-3)
    assert xi_head_10.du == (math.asinh(50.0 / 1e-3) - u0_xi) / 32768.0
    assert xi_head_10.xi_max == 50.0
    verify_k_model_qmax(pret_model, 50.0)


def test_convert_rows_high_e_admits_f32_shell_ulp_and_uses_brc_roundtrip():
    """Verify _convert_rows_high_e:
    - Admits a 40 GeV row whose float32 p^2-m^2 residual is ~1e-4 GeV^2 (within 2e-6 * E^2)
      and whose legacy tp.decode() would fail, as long as BRC decode roundtrips cleanly.
    - Rejects a genuinely corrupted off-shell row (residual >> 2e-6 * E^2).
    - Rejects a row whose BRC decode fails roundtrip tolerance.
    """
    n = 3
    m_mu = 0.105658
    # Row 0: clean high-E row with tiny f32 shell ULP rounding (|p^2-m^2| ~ 1e-4 at E=40 GeV -> 6e-8 * E^2)
    # Row 1: genuinely corrupted off-shell row (|p^2-m^2| = 10.0 GeV^2 -> MUST fail target_cut)
    # Row 2: clean on-shell row, but BRC decode fails roundtrip (MUST fail roundtrip_cut)
    p4_cm = torch.zeros((n, 2, 4), dtype=torch.float64)
    for i in range(n):
        pz = 40.0
        e_exact = math.sqrt(pz * pz + m_mu * m_mu)
        p4_cm[i, 0] = torch.tensor([e_exact, 0.0, 0.0, pz])
        p4_cm[i, 1] = torch.tensor([e_exact, 0.0, 0.0, -pz])
    p4_cm[0, 0, 0] += 1.25e-6  # |E^2 - p^2 - m^2| ~ 1e-4 GeV^2 (float32 ULP at 40 GeV)
    p4_cm[1, 0, 0] += 0.20     # |E^2 - p^2 - m^2| ~ 16 GeV^2 (corrupted!)

    masses = torch.tensor([[m_mu, m_mu]] * n, dtype=torch.float64)
    slot_mask = torch.ones((n, 2), dtype=torch.bool)
    variable = torch.zeros((n, 2), dtype=torch.bool)
    classes = torch.tensor([[0, 1]] * n, dtype=torch.long)

    def _sub(d, idx):
        if torch.is_tensor(idx) and idx.dtype == torch.bool:
            idx = idx.nonzero().flatten()
        out = {}
        n_ref = len(d["W"]) if "W" in d else len(d["initial_p4"])
        for k, v in d.items():
            if torch.is_tensor(v) and v.ndim >= 1 and len(v) == n_ref:
                out[k] = v[idx]
            else:
                out[k] = v
        return out

    class _FakeFatal(RuntimeError):
        pass

    class _FakeTP:
        def decode(self, t):
            raise AssertionError("Legacy flow-matching tp.decode MUST NOT be called in _convert_rows_high_e")

        def prepare_initial(self, raw):
            m_n = len(raw["initial_p4"])
            return dict(
                initial_p4=raw["initial_p4"],
                initial_species_id=torch.zeros((m_n, 2), dtype=torch.int32),
                projectile_index=torch.zeros((m_n,), dtype=torch.int8),
                initial_masses=torch.zeros((m_n, 2), dtype=torch.float32),
                event_loss_weight=raw["event_loss_weight"],
                source_row_id=raw["source_row_id"],
            )

    class _FakePeel:
        def project_truth(self, p4, masses, slot_mask, P, basis):
            return dict(p4_cm=p4.double(), W=torch.full((len(p4),), 80.0, dtype=torch.float64), converged=torch.ones(len(p4), dtype=torch.bool))

    class _FakeBRC:
        def encode(self, p4_cm, masses, slot_mask, W, fixed_mass, mass_lower, variable, ref):
            m_n = len(p4_cm)
            return dict(
                valid=torch.ones(m_n, dtype=torch.bool),
                radial=torch.zeros((m_n, 2), dtype=torch.float64),
                direction=torch.tensor([[[0.0, 0.0, 1.0], [0.0, 0.0, -1.0]]] * m_n, dtype=torch.float64),
                mass_coordinate=torch.zeros((m_n, 2), dtype=torch.float64),
            )

        def decode(self, radial, direction, mass_coordinate, fixed_mass64, mass_lower, variable, slot_mask, P, basis, reference_mass=None):
            m_n = len(radial)
            # Row 0 (surviving index 0) matches exact proj p4_cm; Row 2 (surviving index 1) fails roundtrip!
            out_p4 = p4_cm[torch.tensor([0, 2])].clone()
            out_p4[1, 0, 0] += 1e-2  # 10 MeV roundtrip error -> MUST fail roundtrip_cut
            return dict(valid=torch.ones(m_n, dtype=torch.bool), p4_cm=out_p4)

    class _FakeM:
        catalog = SimpleNamespace(
            reference_mass=torch.tensor([m_mu, m_mu], dtype=torch.float64),
            pdg=torch.tensor([13, 2212], dtype=torch.long),
            role=torch.tensor([0, 1], dtype=torch.long),
        )

        def angular_masks(self, cls, t):
            t = dict(t)
            t["direction_mask"] = torch.ones_like(cls, dtype=torch.bool)
            t["radial_mask"] = torch.ones_like(cls, dtype=torch.bool)
            t["mass_mask"] = torch.ones_like(cls, dtype=torch.bool)
            return t

    raw = dict(
        initial_p4=torch.tensor([[[40.0, 0.0, 0.0, 40.0], [37.2, 0.0, 0.0, 0.0]]] * n, dtype=torch.float64),
        event_loss_weight=torch.ones(n, dtype=torch.float32),
        was_truncated=torch.zeros(n, dtype=torch.bool),
        remnant_mass_approximated=torch.zeros(n, dtype=torch.bool),
        target_recoil_present=torch.zeros(n, dtype=torch.bool),
        target_recoil_matches_closure=torch.ones(n, dtype=torch.bool),
        source_row_id=torch.arange(n, dtype=torch.int64),
    )

    def _build_targets_safe(E_, raw_):
        m_n = len(raw_["initial_p4"])
        t = dict(
            p4=p4_cm,
            masses=masses,
            fixed_mass=masses,
            mass_lower=masses,
            slot_mask=slot_mask,
            variable=variable,
            classes=classes,
            modes=torch.zeros((m_n, 2), dtype=torch.long),
            W=torch.full((m_n,), 80.0, dtype=torch.float64),
            P=torch.zeros((m_n, 4), dtype=torch.float64),
            basis=torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(m_n, 3, 3).clone(),
            radial=torch.zeros((m_n, 2), dtype=torch.float64),
            direction=torch.zeros((m_n, 2, 3), dtype=torch.float64),
            mass_coordinate=torch.zeros((m_n, 2), dtype=torch.float64),
            # Row 0 & Row 1 both failed legacy fixed 1e-5 shell_valid!
            valid=torch.tensor([False, False, True], dtype=torch.bool),
            shell_valid=torch.tensor([False, False, True], dtype=torch.bool),
            closure_valid=torch.ones(m_n, dtype=torch.bool),
            ledger_valid=torch.ones(m_n, dtype=torch.bool),
            unsupported_boundary=torch.zeros(m_n, dtype=torch.bool),
            radial_clipped=torch.zeros((m_n, 2), dtype=torch.bool),
        )
        return t, np.arange(m_n), 0

    A_fake = SimpleNamespace(sub=_sub, _build_targets_safe=_build_targets_safe, Fatal=_FakeFatal)
    E_fake = dict(
        tp=_FakeTP(),
        geometry=SimpleNamespace(SHELL_TOL=1e-5),
        brc=_FakeBRC(),
        peel=_FakePeel(),
        m=_FakeM(),
        INIT_KEYS=("initial_p4", "initial_species_id", "projectile_index", "initial_masses"),
        brc_kmag=lambda beam, P, W: torch.ones(len(W), dtype=torch.float64),
        scalar_context=lambda e0, W: torch.stack([e0.log(), W.log()], dim=-1),
    )
    stats = dict(flag_cut=0, build_exception=0, target_cut=0, roundtrip_cut=0, brc_cut=0, decode_cut=0)
    out = _convert_rows_high_e(E_fake, raw, stats, A_fake)
    assert out is not None
    # Row 0 survived (f32 ULP shell_valid admitted + BRC roundtrip exact)!
    # Row 1 dropped in target_cut (corrupted off-shell)!
    # Row 2 dropped in roundtrip_cut (BRC roundtrip 10 MeV > 1e-6)!
    assert out["source_row_id"].tolist() == [0]
    assert stats["target_cut"] == 1
    assert stats["roundtrip_cut"] == 1
    assert stats["brc_cut"] == 0
    assert stats["decode_cut"] == 0


def test_unified_continuous_flux_rate_bins_below_and_above_10gev(tmp_path: Path):
    """Permanent unified rate-supervision contract:
    1. Calibrated uniform (<10 GeV, including [0.2, 8] clipped inside [0.2, 10] H5, and [8, 10])
       AND calibrated power-law ([10, 50] GeV 1/E) banks ALL extract exact ``flux_rate_bins``
       and resolve identically to ``kind == 'flux_calibrated_bins'``.
    2. Experimental ``histogram`` flux banks fail closed even when ``absolute_calibrated == True``.
    3. Legacy scalar-only ``stock`` worlds without ``flux_rate_bins`` still fall back to ``kind == 'integral'``.
    4. ``ChannelRateManager`` uses ``detach_s_head=True`` consistently on ``flux_calibrated_bins``
       (nonzero grad on ``rate_head``, exact 0.0 grad on ``s_head``).
    """
    import h5py
    import numpy as np

    from nutmeg.m2.builder import (
        _GEV2_TO_1E38,
        _extract_calibrated_flux_bank_rate,
        stamp_world_abs_rate_metadata,
    )
    from nutmeg.m2.composition import (
        ChannelRateManager,
        RateHeadM2,
        resolve_world_rate_spec,
    )

    ARGON = 1000180400
    c_dis = 38.0
    rng = np.random.default_rng(202612061)

    # 1) Uniform [0.2, 10.0] H5 clipped to [0.2, 8.0] world support (exact mimic of w0 nu14_Ar40__tuneA)
    # True sigma(E) = c_dis * E -> p(E) propto E on [0.2, 10.0] => E = sqrt(0.2^2 + u*(10^2 - 0.2^2))
    n_ev = 80000
    u_low = rng.uniform(0.0, 1.0, size=n_ev)
    e_low = np.sqrt(0.2**2 + u_low * (10.0**2 - 0.2**2))
    r_full_0p2_10 = 0.5 * c_dis * (10.0**2 - 0.2**2)
    r_sub_0p2_8 = 0.5 * c_dis * (8.0**2 - 0.2**2)
    h5_uni = tmp_path / "uni_0p2to10.h5"
    with h5py.File(h5_uni, "w") as f:
        rg = f.create_group("rate")
        ng = rg.create_group("normalization")
        ng.create_dataset("absolute_calibrated", data=np.array([True]))
        ng.create_dataset("integral_target", data=np.array([r_full_0p2_10 / _GEV2_TO_1E38], dtype=np.float64))
        ng.create_dataset("exposure", data=np.array([9.8], dtype=np.float64))
        ng.create_dataset(
            "source",
            data=np.array([b"spline_xml_absolute:test;energy_GeV=[0.2,10];flux=uniform:{'value': 1.0}"]),
        )
        gg = rg.create_group("groups")
        gg.create_dataset("flux_kind", data=np.array([b"uniform"]))
        gg.create_dataset("flux_params_json", data=np.array([b'{"value":1.0}']))
        gg.create_dataset(
            "exposure_domain_json",
            data=np.array([b'{"bounds":{"projectile_energy_GeV":[0.2,10.0]},"variables":["projectile_energy_GeV"]}']),
        )
        tg = f.create_group("train")
        ip4 = np.zeros((n_ev, 2, 4), dtype=np.float32)
        ip4[:, 0, 0] = e_low.astype(np.float32)
        ip4[:, 0, 3] = e_low.astype(np.float32)
        tg.create_dataset("initial_p4", data=ip4)
        tg.create_dataset("initial_pdg", data=np.tile(np.array([14, ARGON], dtype=np.int64), (n_ev, 1)))
        tg.create_group("rate").create_dataset("rate_event_weight", data=np.ones(n_ev, dtype=np.float64))

    ok_u, frb_u = _extract_calibrated_flux_bank_rate(
        str(h5_uni), 14, ARGON, e_lo=0.2, e_hi=8.0, n_bins=16, min_bin_weight=100.0
    )
    assert ok_u is True and frb_u is not None
    assert frb_u["flux_kind"] == "uniform" and frb_u["flux_value"] == 1.0
    assert frb_u["h5_exposure_domain_gev"] == [0.2, 10.0]
    assert abs(frb_u["rate_total_1e38"] - r_sub_0p2_8) / r_sub_0p2_8 < 0.015
    assert frb_u["tail_hole_correction_factor"] == 1.0
    assert abs(sum(math.exp(x) for x in frb_u["log_int_target_1e38"]) - frb_u["rate_total_1e38"]) < 1e-6
    assert 8 <= len(frb_u["log_int_target_1e38"]) <= 16

    # 1b) Uniform [0.2, 10.0] H5 WITH a 50% event hole in [9.25, 10.0] (exact mimic of June-2026 Ar40 bug)
    # MUST trigger tail_hole_correction_factor > 1.0 and recover true r_sub_0p2_8 without +7% bias!
    drop_mask = ~((e_low >= 9.25) & (rng.uniform(0.0, 1.0, size=n_ev) < 0.55))
    e_hole = e_low[drop_mask]
    h5_hole = tmp_path / "uni_0p2to10_hole.h5"
    with h5py.File(h5_hole, "w") as f:
        rg = f.create_group("rate")
        ng = rg.create_group("normalization")
        ng.create_dataset("absolute_calibrated", data=np.array([True]))
        ng.create_dataset("integral_target", data=np.array([r_full_0p2_10 / _GEV2_TO_1E38], dtype=np.float64))
        ng.create_dataset("exposure", data=np.array([9.8], dtype=np.float64))
        ng.create_dataset(
            "source",
            data=np.array([b"spline_xml_absolute:test;energy_GeV=[0.2,10];flux=uniform:{'value': 1.0}"]),
        )
        gg = rg.create_group("groups")
        gg.create_dataset("flux_kind", data=np.array([b"uniform"]))
        gg.create_dataset("flux_params_json", data=np.array([b'{"value":1.0}']))
        gg.create_dataset(
            "exposure_domain_json",
            data=np.array([b'{"bounds":{"projectile_energy_GeV":[0.2,10.0]},"variables":["projectile_energy_GeV"]}']),
        )
        tg = f.create_group("train")
        ip4 = np.zeros((e_hole.size, 2, 4), dtype=np.float32)
        ip4[:, 0, 0] = e_hole.astype(np.float32)
        ip4[:, 0, 3] = e_hole.astype(np.float32)
        tg.create_dataset("initial_p4", data=ip4)
        tg.create_dataset("initial_pdg", data=np.tile(np.array([14, ARGON], dtype=np.int64), (e_hole.size, 1)))
        tg.create_group("rate").create_dataset("rate_event_weight", data=np.ones(e_hole.size, dtype=np.float64))

    ok_hl, frb_hl = _extract_calibrated_flux_bank_rate(
        str(h5_hole), 14, ARGON, e_lo=0.2, e_hi=8.0, n_bins=16, min_bin_weight=100.0
    )
    assert ok_hl is True and frb_hl is not None
    assert frb_hl["tail_hole_correction_factor"] > 1.05
    assert abs(frb_hl["rate_total_1e38"] - r_sub_0p2_8) / r_sub_0p2_8 < 0.02

    # Narrow [8.0, 10.0] sub-interval adapts to 4 bins cleanly
    ok_810, frb_810 = _extract_calibrated_flux_bank_rate(
        str(h5_uni), 14, ARGON, e_lo=8.0, e_hi=10.0, n_bins=16, min_bin_weight=100.0
    )
    assert ok_810 is True and frb_810 is not None
    assert len(frb_810["log_int_target_1e38"]) == 4

    # 2) Experimental histogram flux bank MUST fail closed even if absolute_calibrated == True
    h5_hist = tmp_path / "exp_hist.h5"
    with h5py.File(h5_hist, "w") as f:
        rg = f.create_group("rate")
        ng = rg.create_group("normalization")
        ng.create_dataset("absolute_calibrated", data=np.array([True]))
        ng.create_dataset("integral_target", data=np.array([1e-8], dtype=np.float64))
        ng.create_dataset("exposure", data=np.array([0.001], dtype=np.float64))
        ng.create_dataset("source", data=np.array([b"nuisance_fscalefactor:test;flux=histogram"]))
        gg = rg.create_group("groups")
        gg.create_dataset("flux_kind", data=np.array([b"histogram"]))
    ok_h, frb_h = _extract_calibrated_flux_bank_rate(str(h5_hist), 14, ARGON, e_lo=0.11, e_hi=9.0)
    assert ok_h is False and frb_h is None

    # 3) stamp_world_abs_rate_metadata + resolve_world_rate_spec unify stock/weighted with flux_tilt
    w_stock = dict(
        tag="nu14_Ar40__tuneA",
        channel="nu14_Ar40",
        projectile=14,
        target=ARGON,
        name="GENIE",
        release="r1",
        tune="T1",
        share=0.5,
        s_term=dict(mode="stock", support=[0.2, 8.0]),
        source=dict(glob=str(h5_uni), weight_col="metadata/wght"),
    )
    stamp_world_abs_rate_metadata(w_stock, inspect_h5=True, default_e_lo=0.11, default_e_hi=50.0)
    assert w_stock["has_abs_rate"] is True
    assert "flux_rate_bins" in w_stock["s_term"]
    sp_stock = resolve_world_rate_spec(w_stock)
    assert sp_stock["has_abs_rate"] is True and sp_stock["kind"] == "flux_calibrated_bins"

    # Legacy scalar-only stock world (no flux_rate_bins) still resolves cleanly to kind="integral"
    w_legacy = dict(
        tag="nu14_Ar40__legacy_scalar",
        channel="nu14_Ar40",
        projectile=14,
        target=ARGON,
        name="GENIE",
        release="r1",
        tune="T2",
        share=0.5,
        s_term=dict(mode="stock", support=[0.2, 8.0]),
        has_abs_rate=True,
        rate_total_1e38=r_sub_0p2_8,
    )
    sp_leg = resolve_world_rate_spec(w_legacy)
    assert sp_leg["has_abs_rate"] is True and sp_leg["kind"] == "integral"

    # 4) Verify ChannelRateManager detaches s_head on flux_calibrated_bins (exact 0.0 grad on s_head!)
    class _StubC(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.s_head = torch.nn.Linear(4, 12)
            self.rate_head = RateHeadM2(4, rate_knots=8, e_lo=0.11, e_hi=50.0)
            self.h1_tbl = torch.nn.Parameter(torch.randn(2, 4))

        def prefix_h1(self, ch, u):
            return self.h1_tbl[u]

        def _log_sigma_from_h1(self, ch, h1, e_gev_t, *, detach_s_head=False, b_perp=None, precomputed_head=None):
            h1_s = h1.detach() if detach_s_head else h1
            with torch.no_grad() if detach_s_head else torch.enable_grad():
                base = self.s_head(h1_s).double().mean(dim=-1, keepdim=True).expand(h1.shape[0], e_gev_t.shape[-1])
            log_sig = base + self.rate_head.delta_log_sigma(h1, e_gev_t, b_perp=b_perp, precomputed_head=precomputed_head)
            return log_sig, torch.exp(log_sig)

    reg = dict(e_lo=0.11, e_hi=50.0, allow_high_e_beyond_9_gev=True, worlds=[w_stock, w_legacy])
    rm = ChannelRateManager(reg, device="cpu", e_lo=0.11, e_hi=50.0)
    assert rm.is_calibrated_flux_tbl.tolist() == [True, False]
    c_stub = _StubC()
    rows = dict(zp_world=torch.tensor([0, 0, 0, 0]), zp_smode=torch.tensor([1, 1, 1, 1]))
    loss, st = rm.loss_and_stats(c_stub, "nu14_Ar40", rows)
    assert float(loss.item()) > 0.0 and st["n_rows"] == 4
    loss.backward()
    rh_g = sum(float(p.grad.abs().sum().item()) for p in c_stub.rate_head.parameters() if p.grad is not None)
    sh_g = sum(float(p.grad.abs().sum().item()) for p in c_stub.s_head.parameters() if p.grad is not None)
    assert rh_g > 0.0 and sh_g == 0.0


def test_unified_vstyle_validation_plots_and_cross_section_panel(tmp_path: Path):
    """Verify the unified vstyle cross_section_page and overlay_page emit clean vector PDFs."""
    import numpy as np

    from nutmeg.plotting import validation as vstyle

    rng = np.random.default_rng(123)
    n = 400
    edges = np.linspace(0.0, 5.0, 21)
    h_t, _ = np.histogram(rng.gamma(2.5, 0.6, n), bins=edges, density=True)
    h_g, _ = np.histogram(rng.gamma(2.5, 0.6, n), bins=edges, density=True)
    err = np.full_like(h_t, 0.02)
    labels = ("Truth (Test)", "Model (Test)")

    with vstyle.page_output_mode(pdf=True, png=False):
        vstyle.overlay_page(
            tmp_path / "overlay_lepton_p.png",
            edges,
            labels,
            [h_t, h_g],
            [err, err],
            title="Lepton momentum",
            xlabel=r"$p_\mu$ [GeV]",
            ylabel="density",
        )
        e_c = np.geomspace(0.2, 48.0, 60)
        sig_c = np.full_like(e_c, 38.0)
        t_e = np.geomspace(0.3, 45.0, 12)
        vstyle.cross_section_page(
            tmp_path / "cross_section_sigma_over_e.png",
            e_c,
            [sig_c],
            labels[1:],
            truth_e_gev=t_e,
            truth_sigma_over_e=np.full_like(t_e, 38.5),
            truth_label=labels[0],
            vlines_gev=[(10.0, "10 GeV")],
        )
    assert (tmp_path / "overlay_lepton_p.pdf").exists()
    assert (tmp_path / "cross_section_sigma_over_e.pdf").exists()


def test_direct_rate_head_k16_histogram_cal_all_worlds_and_unsupervised_t1(tmp_path: Path):
    """End-to-end verification of all 4 permanent cross-section fixes:
      1. RateHeadM2(rate_mode='direct_log_sigma_over_e', rate_knots=16) decoupled from s_head,
         exact Bjorken-scaling zero-offset init (sigma/E = 1), and clean upgrade from legacy s_head_residual.
      2. Calibrated histogram-flux H5 extraction (_extract_calibrated_histogram_flux_sigma) for BOTH
         inclusive (CC+NC) and CC-only (GiBUU) experiment banks with exact _GEV2_TO_1E38 recovery,
         while still failing closed when /rate/reference is absent or normalized_only=True.
      3. ChannelRateManager.all_worlds_loss evaluates all calibrated worlds across all channels equally
         with zero leak from normalized-only worlds.
      4. Support-aware T1 (t1_vertex_mode='unsupervised_only') gives exact 0.0 on supervised vertices
         inside E <= E_cal_max while remaining active above E_cal_max and at full strength on interior/extrap.
    """
    import h5py
    import numpy as np
    import torch
    import torch.nn as nn

    from nutmeg.m2.builder import (
        _GEV2_TO_1E38,
        _extract_calibrated_histogram_flux_sigma,
        stamp_world_abs_rate_metadata,
    )
    from nutmeg.m2.composition import (
        ChannelRateManager,
        RateHeadM2,
        load_multichan_c_state_dict,
        resolve_world_rate_spec,
    )
    from nutmeg.m2.theory_regularizers import (
        RateHeadTheoryRegularizer,
        TheoryRegularizerConfig,
    )

    # 1. Direct K=16 RateHeadM2: exact zero-offset = log(E) and clean legacy->direct upgrade
    rh_dir = RateHeadM2(d=32, rate_knots=16, e_lo=0.11, e_hi=50.0, rate_mode="direct_log_sigma_over_e")
    h1 = torch.randn(4, 32)
    e_probe = torch.as_tensor([0.3, 1.0, 10.0, 45.0], dtype=torch.float64)
    d_zero = rh_dir.delta_log_sigma(h1, e_probe[None, :])
    assert torch.allclose(d_zero, torch.zeros_like(d_zero), atol=1e-12)

    class _MiniC(nn.Module):
        def __init__(self, rate_mode: str, rate_knots: int):
            super().__init__()
            self.proj = nn.Linear(32, 32)
            self.s_head = nn.Linear(32, 8)
            self.rate_head = RateHeadM2(32, rate_knots=rate_knots, e_lo=0.11, e_hi=50.0, rate_mode=rate_mode)
            self.reactions = {"nu14_Ar40": object(), "nu14_C12": object()}
            self.h1_tbl = nn.Parameter(torch.randn(6, 32))

        def prefix_h1(self, ch, u):
            if torch.is_tensor(u) and not torch.is_floating_point(u):
                return self.h1_tbl[u]
            return u.to(self.h1_tbl.dtype)

        def _log_sigma_from_h1(self, ch, h1_in, e_gev_t, *, detach_s_head=False, b_perp=None, precomputed_head=None):
            e_d = e_gev_t.double().clamp_min(1e-12)
            if self.rate_head.rate_mode == "direct_log_sigma_over_e":
                lsig = torch.log(e_d) + self.rate_head.delta_log_sigma(
                    h1_in, e_d, b_perp=b_perp, precomputed_head=precomputed_head
                )
                return lsig, torch.exp(lsig)
            lsig = self.s_head(h1_in).double().mean(dim=-1, keepdim=True) + self.rate_head.delta_log_sigma(
                h1_in, e_d, b_perp=b_perp, precomputed_head=precomputed_head
            )
            return lsig, torch.exp(lsig)

        def predict_log_sigma_tot(self, ch, e_gev, z_or_rows):
            h1_in = self.prefix_h1(ch, z_or_rows)
            return self._log_sigma_from_h1(ch, h1_in, e_gev)

    c_leg = _MiniC("s_head_residual", 8)
    c_new = _MiniC("direct_log_sigma_over_e", 16)
    with pytest.raises(RuntimeError):
        load_multichan_c_state_dict(c_new, c_leg.state_dict(), allow_rate_head_upgrade=False)
    load_multichan_c_state_dict(c_new, c_leg.state_dict(), allow_rate_head_upgrade=True)
    assert torch.allclose(c_new.proj.weight, c_leg.proj.weight)
    assert torch.allclose(c_new.rate_head.out_proj.weight, torch.zeros_like(c_new.rate_head.out_proj.weight))

    # 2. Synthetic calibrated histogram-flux H5 (exact sigma/E = 36.0 for incl, 28.0 for CC_only)
    rng = np.random.default_rng(77)

    def _make_hist_h5(path: Path, sig_over_e: float, proc_cov: str) -> None:
        n_ref = 200
        edges_ref = np.linspace(0.0, 50.0, n_ref + 1)
        e_ref = 0.5 * (edges_ref[:-1] + edges_ref[1:])
        dv_ref = np.diff(edges_ref)
        # Smooth broadband DUNE-like flux peaking at ~3 GeV with tail to 50 GeV
        phi_ref = (e_ref / 3.0) * np.exp(-e_ref / 8.0) + 0.05 * np.exp(-e_ref / 25.0)
        w_ref = phi_ref * dv_ref
        exposure = float(w_ref.sum())
        sig_ref_gev2 = (sig_over_e * e_ref) / _GEV2_TO_1E38
        rate_ref = w_ref * sig_ref_gev2
        int_tgt = float(rate_ref.sum())
        probs = rate_ref / int_tgt
        n_ev = 80000
        bin_idx = rng.choice(n_ref, size=n_ev, p=probs)
        e_ev = edges_ref[bin_idx] + rng.uniform(0.0, 1.0, size=n_ev) * dv_ref[bin_idx]
        p4 = np.zeros((n_ev, 2, 4), dtype=np.float32)
        p4[:, 0, 0] = e_ev
        p4[:, 0, 3] = e_ev
        pdg = np.tile(np.array([[14, 1000180400]], dtype=np.int64), (n_ev, 1))
        with h5py.File(path, "w") as h:
            g = h.create_group("train")
            g.create_dataset("initial_p4", data=p4)
            g.create_dataset("initial_pdg", data=pdg)
            mg = g.create_group("metadata")
            mg.create_dataset("wght", data=np.ones(n_ev, dtype=np.float64))
            rg = h.create_group("rate")
            gg = rg.create_group("groups")
            gg.create_dataset("absolute_calibrated", data=np.array([True]))
            gg.create_dataset("flux_kind", data=np.array([b"histogram"]))
            gg.create_dataset("ref_table_name", data=np.array([b"ref0"]))
            gg.create_dataset("exposure_domain_json", data=np.array([f'{{"process_coverage":"{proc_cov}"}}'.encode()]))
            ng = rg.create_group("normalization")
            ng.create_dataset("absolute_calibrated", data=np.array([True]))
            ng.create_dataset("integral_target", data=np.array([int_tgt]))
            ng.create_dataset("exposure", data=np.array([exposure]))
            ng.create_dataset("source", data=np.array([b"unit_test_hist"]))
            refg = rg.create_group("reference").create_group("ref0")
            rp4 = np.zeros((n_ref, 2, 4), dtype=np.float32)
            rp4[:, 0, 0] = e_ref
            refg.create_dataset("initial_p4", data=rp4)
            refg.create_dataset("rate_ref_bin_volume", data=dv_ref)
            refg.create_dataset("rate_ref_weight", data=w_ref)

    f_incl = tmp_path / "hist_incl.h5"
    f_cc = tmp_path / "hist_cc.h5"
    _make_hist_h5(f_incl, 36.0, "CC+NC")
    _make_hist_h5(f_cc, 28.0, "CC_only")

    ok_i, csb_i = _extract_calibrated_histogram_flux_sigma(str(f_incl), 14, 1000180400, e_lo=0.20, e_hi=50.0)
    assert ok_i and csb_i is not None and csb_i["process_coverage"] == "inclusive"
    se_i = np.exp(np.asarray(csb_i["log_sigma_1e38"])) / np.asarray(csb_i["e_gev"])
    assert abs(float(np.median(se_i)) - 36.0) / 36.0 < 0.02

    ok_c, csb_c = _extract_calibrated_histogram_flux_sigma(str(f_cc), 14, 1000180400, e_lo=0.20, e_hi=50.0)
    assert ok_c and csb_c is not None and csb_c["process_coverage"] == "CC_only"
    se_c = np.exp(np.asarray(csb_c["log_sigma_1e38"])) / np.asarray(csb_c["e_gev"])
    assert abs(float(np.median(se_c)) - 28.0) / 28.0 < 0.02

    w_incl = dict(
        tag="nu14_Ar40__neutdcc_exp", channel="nu14_Ar40", projectile=14, target=1000180400,
        name="NEUT", release="5.8.0", tune="DCC", share=0.5, selection="incl", s_mode="flux_tilt",
        s_term=dict(mode="flux_tilt"), e_lo_w=0.11, e_hi_w=50.0, source=dict(glob=str(f_incl), weight_col="metadata/wght"),
    )
    w_cc = dict(
        tag="nu14_Ar40__gibuu_exp", channel="nu14_Ar40", projectile=14, target=1000180400,
        name="GiBUU", release="2025p1", tune="default", share=0.5, selection="cc", s_mode="off",
        s_term=dict(mode="off"), e_lo_w=0.11, e_hi_w=50.0, source=dict(glob=str(f_cc), weight_col="metadata/wght"),
    )
    w_norm = dict(
        tag="nu14_C12__pitt_exp", channel="nu14_C12", projectile=14, target=1000060120,
        name="GENIE", release="pitt", tune="G18_02a", share=0.5, selection="cc", s_mode="off",
        normalized_only=True, s_term=dict(mode="off"), e_lo_w=0.11, e_hi_w=50.0, source=dict(glob=str(f_cc)),
    )
    stamp_world_abs_rate_metadata(w_incl, inspect_h5=True, default_e_lo=0.11, default_e_hi=50.0)
    stamp_world_abs_rate_metadata(w_cc, inspect_h5=True, default_e_lo=0.11, default_e_hi=50.0)
    stamp_world_abs_rate_metadata(w_norm, inspect_h5=True, default_e_lo=0.11, default_e_hi=50.0)
    assert w_incl["has_abs_rate"] is True and resolve_world_rate_spec(w_incl)["kind"] == "cal_sigma_bins"
    assert w_cc["has_abs_rate"] is True and resolve_world_rate_spec(w_cc)["kind"] == "cal_sigma_cc_bins"
    assert w_norm["has_abs_rate"] is False and resolve_world_rate_spec(w_norm)["has_abs_rate"] is False

    # 3. ChannelRateManager.all_worlds_loss evaluates inclusive + CC-only worlds equally & never touches s_head!
    reg = dict(e_lo=0.11, e_hi=50.0, allow_high_e_beyond_9_gev=True, worlds=[w_incl, w_cc, w_norm])
    rm = ChannelRateManager(reg, device="cpu", smooth_weight=1e-5, world_balance="equal", e_lo=0.11, e_hi=50.0)
    assert 0 in rm.specs and 1 in rm.specs and 2 not in rm.specs
    lpc_map = {1: torch.full_like(rm.specs[1]["e_grid"], -0.30)}
    loss_all, st_all = rm.all_worlds_loss(c_new, lpc_map=lpc_map, step=1, pcc_warmup=0)
    assert st_all["n_worlds"] == 2 and float(loss_all.item()) > 0.0
    loss_all.backward()
    assert sum(float(p.grad.abs().sum()) for p in c_new.rate_head.parameters() if p.grad is not None) > 0.0
    assert sum(float(p.grad.abs().sum()) for p in c_new.s_head.parameters() if p.grad is not None) == 0.0

    # 4. Support-aware T1 (unsupervised_only): vertex covered to ~49 GeV (via sibling cal_sigma_bins)
    #    gets masked across its full calibrated support, vertex covered only to 4.9 GeV is masked <= 4.9 GeV
    #    and active > 4.9 GeV, while interior/extrap probes stay 100% active everywhere!
    w_mono_neut = dict(
        tag="nu14_Ar40__neutdcc_mono", channel="nu14_Ar40", projectile=14, target=1000180400,
        name="NEUT", release="5.8.0", tune="DCC", share=0.5, selection="incl", s_mode="grid",
        s_term=dict(mode="grid", grid=dict(
            E=[0.5, 1.0, 2.0, 4.9], Delta=[0.5, 0.75, 1.95, 1.45],
            log_sigma_grid_1e38=[math.log(20.0), math.log(40.0), math.log(75.0), math.log(175.0)],
            support=[0.5, 4.9],
        )),
        has_abs_rate=True, e_lo_w=0.5, e_hi_w=4.9,
    )
    w_mono_only = dict(
        tag="nu14_Ar40__genie_only_mono", channel="nu14_Ar40", projectile=14, target=1000180400,
        name="GENIE", release="3.04", tune="ONLY_LOW_E", share=0.5, selection="incl", s_mode="grid",
        s_term=dict(mode="grid", grid=dict(
            E=[0.5, 1.0, 2.0, 4.9], Delta=[0.5, 0.75, 1.95, 1.45],
            log_sigma_grid_1e38=[math.log(20.0), math.log(40.0), math.log(75.0), math.log(175.0)],
            support=[0.5, 4.9],
        )),
        has_abs_rate=True, e_lo_w=0.5, e_hi_w=4.9,
    )
    reg_t1 = dict(
        e_lo=0.11, e_hi=50.0, allow_high_e_beyond_9_gev=True,
        worlds=[w_mono_neut, w_mono_only, w_incl, w_cc, w_norm],
    )
    cfg_u = TheoryRegularizerConfig(
        mode="t1", e_lo=0.11, e_hi=50.0, allow_high_e_beyond_9_gev=True, t1_vertex_mode="unsupervised_only"
    )
    t1_reg = RateHeadTheoryRegularizer(cfg_u, reg_t1, ["nu14_Ar40"], c_model=c_new, device="cpu")
    assert len(t1_reg.vertex_worlds) == 2
    m_v = t1_reg._channel_unsupervised_mask("nu14_Ar40", 4, slice(0, 2), torch.device("cpu"))
    assert m_v is not None
    # Vertex 0 (NEUT DCC) inherits sibling neutdcc_exp calibrated support (~45+ GeV): E <= 40 GeV strictly masked
    assert not bool(m_v[0, t1_reg.e_grid <= 40.0].any())
    # Vertex 1 (GENIE ONLY_LOW_E) is masked <= 4.5 GeV and active >= 5.5 GeV!
    assert not bool(m_v[1, t1_reg.e_grid <= 4.5].any())
    assert bool(m_v[1, t1_reg.e_grid >= 5.5].all())
    # Interior / extrap rows (2, 3) are 100% active (True) across the entire energy grid!
    assert bool(m_v[2:, :].all())

    # 5. Composite-target H2O multi-group matching + unseparated molecular rejection + dv-jump truncation
    import json
    f_h2o_ok = tmp_path / "h2o_multigroup.h5"
    f_h2o_mol = tmp_path / "h2o_molecular_unseparated.h5"
    f_t2k_jump = tmp_path / "t2k_dv_jump.h5"
    rng5 = np.random.default_rng(77)
    # Uniform dv=0.1 up to 10 GeV, then dv=1.0 jump for 10..20 GeV (tests jump truncation too!)
    e_lo_part = np.arange(0.05, 10.0, 0.1, dtype=np.float64)
    dv_lo_part = np.full_like(e_lo_part, 0.1)
    e_hi_part = np.arange(10.5, 20.0, 1.0, dtype=np.float64)
    dv_hi_part = np.full_like(e_hi_part, 1.0)
    e_j = np.concatenate([e_lo_part, e_hi_part])
    dv_j = np.concatenate([dv_lo_part, dv_hi_part])
    phi_j = np.exp(-e_j / 2.5) * dv_j
    exp_j = float(phi_j.sum())
    # Exact sigma_O16 / E = 18.0
    sig_o16_j = 18.0 * e_j
    rate_o16_j = sig_o16_j * phi_j
    int_o16_j = float(rate_o16_j.sum()) / _GEV2_TO_1E38
    probs_j = rate_o16_j / rate_o16_j.sum()
    idx_ev_j = rng5.choice(len(e_j), size=40000, p=probs_j)
    e_ev_j = e_j[idx_ev_j]
    ip4_j = np.zeros((40000, 2, 4), dtype=np.float32)
    ip4_j[:, 0, 0] = e_ev_j.astype(np.float32)
    ipdg_j = np.tile(np.array([14, 1000080160], dtype=np.int64), (40000, 1))
    # 5a) Multi-group H2O where gid=0 is e- (tiny!), gid=1 is p, gid=2 is O16 (target!)
    with h5py.File(f_h2o_ok, "w") as f:
        rg = f.create_group("rate/groups")
        rg.create_dataset("group_id", data=np.array([0, 1, 2], dtype=np.int64))
        rg.create_dataset("projectile_pdg", data=np.array([14, 14, 14], dtype=np.int64))
        rg.create_dataset("target_pdg_or_code", data=np.array([11, 2212, 1000080160], dtype=np.int64))
        rg.create_dataset("absolute_calibrated", data=np.array([True, True, True]))
        rg.create_dataset("flux_kind", data=np.array([b"histogram", b"histogram", b"histogram"]))
        rg.create_dataset("ref_table_name", data=np.array([b"ref_e", b"ref_p", b"ref_o16"]))
        rn = f.create_group("rate/normalization")
        rn.create_dataset("group_id", data=np.array([0, 1, 2], dtype=np.int64))
        rn.create_dataset("absolute_calibrated", data=np.array([True, True, True]))
        rn.create_dataset("integral_target", data=np.array([1e-6 * int_o16_j, 0.05 * int_o16_j, int_o16_j], dtype=np.float64))
        rn.create_dataset("exposure", data=np.array([exp_j, exp_j, exp_j], dtype=np.float64))
        f["rate"].attrs["spec_json"] = json.dumps(dict(groups=[
            dict(group_id=0, nuisance=dict(formula_nucleons=18, targets_per_formula_unit=10)),
            dict(group_id=1, nuisance=dict(formula_nucleons=18, targets_per_formula_unit=2)),
            dict(group_id=2, nuisance=dict(formula_nucleons=18, targets_per_formula_unit=1)),
        ]))
        for rname in ("ref_e", "ref_p", "ref_o16"):
            rr = f.create_group(f"rate/reference/{rname}")
            rp4 = np.zeros((len(e_lo_part), 2, 4), dtype=np.float64)
            rp4[:, 0, 0] = e_lo_part
            rr.create_dataset("initial_p4", data=rp4)
            rr.create_dataset("rate_ref_bin_volume", data=dv_lo_part)
            # Match exposure to uniform region for f_h2o_ok
            rr.create_dataset("rate_ref_weight", data=phi_j[: len(e_lo_part)] * (exp_j / float(phi_j[: len(e_lo_part)].sum())))
        tr = f.create_group("train")
        tr.create_dataset("initial_p4", data=ip4_j)
        tr.create_dataset("initial_pdg", data=ipdg_j)
        tr.create_dataset("metadata/wght", data=np.ones(40000, dtype=np.float32))
    ok_h2o, csb_h2o = _extract_calibrated_histogram_flux_sigma(str(f_h2o_ok), 14, 1000080160, e_lo=0.20, e_hi=50.0)
    assert ok_h2o and csb_h2o is not None
    se_h2o = np.exp(np.asarray(csb_h2o["log_sigma_1e38"])) / np.asarray(csb_h2o["e_gev"])
    assert abs(float(np.median(se_h2o)) - 18.0) / 18.0 < 0.05

    # 5b) Unseparated molecular H2O (only tgt=1000080160 with formula_nucleons=18 > A=16) must fail closed!
    with h5py.File(f_h2o_mol, "w") as f:
        rg = f.create_group("rate/groups")
        rg.create_dataset("group_id", data=np.array([0], dtype=np.int64))
        rg.create_dataset("projectile_pdg", data=np.array([14], dtype=np.int64))
        rg.create_dataset("target_pdg_or_code", data=np.array([1000080160], dtype=np.int64))
        rg.create_dataset("absolute_calibrated", data=np.array([True]))
        rg.create_dataset("flux_kind", data=np.array([b"histogram"]))
        rg.create_dataset("ref_table_name", data=np.array([b"ref_o16"]))
        rn = f.create_group("rate/normalization")
        rn.create_dataset("group_id", data=np.array([0], dtype=np.int64))
        rn.create_dataset("absolute_calibrated", data=np.array([True]))
        rn.create_dataset("integral_target", data=np.array([int_o16_j], dtype=np.float64))
        rn.create_dataset("exposure", data=np.array([exp_j], dtype=np.float64))
        f["rate"].attrs["spec_json"] = json.dumps(dict(groups=[
            dict(group_id=0, nuisance=dict(formula_nucleons=18, targets_per_formula_unit=1)),
        ]))
        rr = f.create_group("rate/reference/ref_o16")
        rp4 = np.zeros((len(e_j), 2, 4), dtype=np.float64)
        rp4[:, 0, 0] = e_j
        rr.create_dataset("initial_p4", data=rp4)
        rr.create_dataset("rate_ref_bin_volume", data=dv_j)
        rr.create_dataset("rate_ref_weight", data=phi_j)
        tr = f.create_group("train")
        tr.create_dataset("initial_p4", data=ip4_j)
        tr.create_dataset("initial_pdg", data=ipdg_j)
    ok_mol, _ = _extract_calibrated_histogram_flux_sigma(str(f_h2o_mol), 14, 1000080160, e_lo=0.20, e_hi=50.0)
    assert ok_mol is False

    # 5c) Non-uniform dv_ref jump at E=10 GeV must truncate e_max strictly below 10.0 GeV!
    with h5py.File(f_t2k_jump, "w") as f:
        rg = f.create_group("rate/groups")
        rg.create_dataset("group_id", data=np.array([0], dtype=np.int64))
        rg.create_dataset("projectile_pdg", data=np.array([14], dtype=np.int64))
        rg.create_dataset("target_pdg_or_code", data=np.array([1000080160], dtype=np.int64))
        rg.create_dataset("absolute_calibrated", data=np.array([True]))
        rg.create_dataset("flux_kind", data=np.array([b"histogram"]))
        rg.create_dataset("ref_table_name", data=np.array([b"ref_o16"]))
        rn = f.create_group("rate/normalization")
        rn.create_dataset("group_id", data=np.array([0], dtype=np.int64))
        rn.create_dataset("absolute_calibrated", data=np.array([True]))
        rn.create_dataset("integral_target", data=np.array([int_o16_j], dtype=np.float64))
        rn.create_dataset("exposure", data=np.array([exp_j], dtype=np.float64))
        rr = f.create_group("rate/reference/ref_o16")
        rp4 = np.zeros((len(e_j), 2, 4), dtype=np.float64)
        rp4[:, 0, 0] = e_j
        rr.create_dataset("initial_p4", data=rp4)
        rr.create_dataset("rate_ref_bin_volume", data=dv_j)
        rr.create_dataset("rate_ref_weight", data=phi_j)
        tr = f.create_group("train")
        tr.create_dataset("initial_p4", data=ip4_j)
        tr.create_dataset("initial_pdg", data=ipdg_j)
    ok_jmp, csb_jmp = _extract_calibrated_histogram_flux_sigma(str(f_t2k_jump), 14, 1000080160, e_lo=0.20, e_hi=50.0)
    assert ok_jmp and csb_jmp is not None and float(csb_jmp["e_max"]) < 10.0


def test_partition_sorted_k_buckets_contract():
    import torch

    from nutmeg.m2.fast_inference import (
        DEFAULT_A100_40GB_CHUNK,
        DEFAULT_INFERENCE_CHUNK,
        DEFAULT_K_MAX_SLOTS,
        DEFAULT_VM_SYNC_STRIDE,
        load_m2_multichan_inference_defaults,
        pad_slot_dim,
        partition_sorted_k_buckets,
    )

    rng = torch.Generator().manual_seed(42)
    n_slots = torch.cat([
        torch.randint(2, 12, (800,), generator=rng),
        torch.randint(15, 65, (200,), generator=rng),
    ])
    # Permute rows randomly
    perm = torch.randperm(len(n_slots), generator=rng)
    n_slots = n_slots[perm]

    cap = 5000
    buckets = partition_sorted_k_buckets(n_slots, cap)
    assert len(buckets) > 1
    seen = torch.cat(buckets, dim=0)
    assert len(seen) == len(n_slots)
    assert torch.equal(torch.sort(seen).values, torch.arange(len(n_slots)))
    for b in buckets:
        m_b = int(n_slots[b].max().item())
        assert len(b) == 1 or len(b) * m_b <= cap

    # Disabled / generous cap returns single identity bucket
    assert len(partition_sorted_k_buckets(n_slots, 0)) == 1
    assert len(partition_sorted_k_buckets(n_slots, 10_000_000)) == 1

    # Slot-dim padding contract
    t = torch.ones((4, 3, 2), dtype=torch.float32)
    padded = pad_slot_dim(t, 6)
    assert padded.shape == (4, 6, 2)
    assert torch.equal(padded[:, :3], t)
    assert torch.all(padded[:, 3:] == 0)

    # Registered JSON profile stays in lockstep with code constants
    profile = load_m2_multichan_inference_defaults()
    assert profile["profile_name"] == "m2-multichan-inference-v1"
    s = profile["settings"]
    assert s["chunk_default"] == DEFAULT_INFERENCE_CHUNK
    assert s["chunk_a100_40gb_recommended"] == DEFAULT_A100_40GB_CHUNK
    assert s["k_max_slots"] == DEFAULT_K_MAX_SLOTS
    assert s["vm_sync_stride"] == DEFAULT_VM_SYNC_STRIDE
    assert s["allow_tf32"] is True
    assert s["fast_c_sample"] is True
    assert s["weights"] == "ema"
    assert profile["expected_throughput_a100"]["alarm_floor_gpu_ev_per_s"] == 400


def test_resolve_pair_flux_plan_and_footer_flux_label():
    from scripts.validate_m2_multichan_full_matrix import _resolve_pair_flux_plan

    w_low = {"channel": "nu14_Ar40", "name": "GENIE", "tune": "AR23_20i_00_000", "tag": "nu14_Ar40__ar23_20i", "e_lo_w": 0.11, "e_hi_w": 9.0, "s_term": {"mode": "stock"}}
    w_mid = {"channel": "nu14_Ar40", "name": "GENIE", "tune": "AR23_20i_00_000", "tag": "nu14_Ar40__ar23_20i_highe_8to10", "e_lo_w": 8.0, "e_hi_w": 10.0, "s_term": {"mode": "stock"}}
    w_hi = {"channel": "nu14_Ar40", "name": "GENIE", "tune": "AR23_20i_00_000", "tag": "nu14_Ar40__ar23_20i_highe_invE", "e_lo_w": 10.0, "e_hi_w": 50.0, "s_term": {"mode": "flux_tilt", "flux": {"source": "p2:1/E", "support": [10.0, 50.0]}}}

    p_low = _resolve_pair_flux_plan({"channel": "nu14_Ar40", "generator": "GENIE/AR23_20i_00_000", "worlds": [(3, w_low)]}, e_min=0.11, e_max=8.0, flux_mode="auto", energy_sampling="rate_head")
    assert p_low["resolved_flux"] == "flat"
    assert abs(p_low["e_lo_eff"] - 0.11) < 1e-9 and abs(p_low["e_hi_eff"] - 8.0) < 1e-9
    assert "flat [0.11, 8) GeV" in p_low["flux_label"] and "sampled E_beam" in p_low["flux_label"]

    p_mid = _resolve_pair_flux_plan({"channel": "nu14_Ar40", "generator": "GENIE/AR23_20i_00_000", "worlds": [(9, w_mid)]}, e_min=8.0, e_max=10.0, flux_mode="auto", energy_sampling="rate_head")
    assert p_mid["resolved_flux"] == "flat"
    assert abs(p_mid["e_lo_eff"] - 8.0) < 1e-9 and abs(p_mid["e_hi_eff"] - 10.0) < 1e-9

    p_hi = _resolve_pair_flux_plan({"channel": "nu14_Ar40", "generator": "GENIE/AR23_20i_00_000", "worlds": [(10, w_hi)]}, e_min=10.0, e_max=50.0, flux_mode="auto", energy_sampling="rate_head")
    assert p_hi["resolved_flux"] == "inv_e"
    assert "1/E [10, 50) GeV" in p_hi["flux_label"]

    p_merged = _resolve_pair_flux_plan({"channel": "nu14_Ar40", "generator": "GENIE/AR23_20i_00_000", "worlds": [(3, w_low), (9, w_mid), (10, w_hi)]}, e_min=None, e_max=None, flux_mode="auto", energy_sampling="rate_head")
    assert p_merged["resolved_flux"] == "inv_e"
    assert "1/E [0.11, 50) GeV" in p_merged["flux_label"]


def test_import_fast_uq_modules_survives_shadowed_nutmeg(monkeypatch):
    import sys
    import types

    from nutmeg.m2.fast_inference import _import_fast_uq_modules

    stub_pkg = types.ModuleType("nutmeg")
    monkeypatch.setitem(sys.modules, "nutmeg", stub_pkg)
    for mod_name in list(sys.modules):
        if mod_name == "uq_fast" or mod_name.startswith("uq_fast.") or mod_name.startswith("nutmeg.uq"):
            monkeypatch.delitem(sys.modules, mod_name, raising=False)
    monkeypatch.delitem(sys.modules, "_m2_uq_fast_c_sample", raising=False)
    monkeypatch.delitem(sys.modules, "_m2_uq_fast_uq_sampler", raising=False)

    fns = _import_fast_uq_modules()
    assert len(fns) == 3 and all(callable(fn) for fn in fns)


def test_load_multichan_network_state_dict_enforces_qmax_contract_and_inductor_fix():
    import pytest
    import torch

    from nutmeg.m2.composition import load_multichan_network_state_dict
    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.fast.trainer_fast import configure_inductor
    from nutmeg.m2.qmax import validate_qmax

    assert validate_qmax(60.0) == 60.0

    class _Head(torch.nn.Module):
        def __init__(self, xi_max: float):
            super().__init__()
            self.s = 1e-3
            self.u0 = math.asinh(-40.0 / self.s)
            self.u1 = math.asinh(xi_max / self.s)
            self.N = 32768
            self.du = (self.u1 - self.u0) / self.N
            self.w = torch.nn.Parameter(torch.zeros(2))

    class _Kin(torch.nn.Module):
        def __init__(self, qmax: float):
            super().__init__()
            self.xi_head = _Head(qmax)
            self.q_head = _Head(qmax)

    class _Dummy(torch.nn.Module):
        def __init__(self, qmax: float):
            super().__init__()
            self.p = torch.nn.Parameter(torch.zeros(1))

    net_10 = torch.nn.ModuleDict({"composition": _Dummy(10.0), "kinematics": _Kin(10.0)})
    net_60 = torch.nn.ModuleDict({"composition": _Dummy(60.0), "kinematics": _Kin(60.0)})
    sd_60 = net_60.state_dict()

    with pytest.raises(ValueError, match="disagrees with requested qmax=60"):
        load_multichan_network_state_dict(net_10, sd_60, ckpt_contract={"qmax": 60.0})

    load_multichan_network_state_dict(net_60, sd_60, ckpt_contract={"qmax": 60.0})

    configure_inductor(M2FastConfig.for_tier("exact"))
    try:
        import torch._inductor.config as iconf
    except ImportError:
        iconf = None
    if iconf is not None and hasattr(iconf, "triton") and hasattr(iconf.triton, "mix_order_reduction"):
        assert iconf.triton.mix_order_reduction is False


def test_unified_open_catalog_stock_argon_continuum_floor_matches_removal_support():
    """Verify V12 stock E=9.0 GeV Ar40 continuum_min floor is restored exactly for A in [33, 40]."""
    import torch

    from nutmeg.data.full_event_cm_nuclear_support import NuclearRemovalSupport
    from nutmeg.m2.channels import (
        ARGON,
        STOCK_CONTINUUM_FLOOR_E_REF_GEV,
        build_unified_open_catalog,
        stock_argon_continuum_floor,
    )

    ucat = build_unified_open_catalog(force_rebuild=True)
    assert ucat["stock_continuum_floor_e_ref_gev"] == float(STOCK_CONTINUUM_FLOOR_E_REF_GEV)

    ns = NuclearRemovalSupport(
        {
            "kind": "genie_target_rest_removal_v1",
            "target_pdg": ARGON,
            "projectile_pdg": 14,
            "fermi_domain_max_GeV": 1.0,
            "energy_max_GeV": 9.0,
            "provenance": "unit_test",
        }
    )

    ss = int(ucat["stock_size"])
    orig_count = int(ucat["argon_open_count"])
    cmin = ucat["continuum_min"].double()
    ref = ucat["ref"].double()
    pdg = ucat["pdg"]
    nuc_cls = ucat["nucCls"]
    nuc_a = ucat["nucA"]

    # Ordinary role=0 Ar40 target class (pdg==ARGON, not in nucCls) must stay at 0.0.
    ord_ar40 = ((pdg == ARGON) & ~ucat["nuc"]).nonzero(as_tuple=False).flatten()
    if len(ord_ar40) > 0:
        for idx in ord_ar40.tolist():
            assert float(cmin[idx].item()) == 0.0
    assert int(((pdg == ARGON)).nonzero(as_tuple=False).flatten()[0].item()) == 31
    assert 31 not in set(nuc_cls.tolist())
    assert float(cmin[31].item()) == 0.0

    # All stock nuclear residual classes (0 < cid < stock_size, cid in nucCls) must match
    # NuclearRemovalSupport.mass_floor(A.double(), 9.0) bitwise, with exactly 50 > 0 (all 33 <= A <= 40).
    stock_mask = (nuc_cls > 0) & (nuc_cls < ss)
    stock_cls = nuc_cls[stock_mask]
    stock_a = nuc_a[stock_mask]
    expected_ns = ns.mass_floor(stock_a.double(), 9.0).double()
    expected_helper = stock_argon_continuum_floor(stock_a).double()

    assert torch.equal(cmin[stock_cls], expected_ns)
    assert torch.equal(expected_helper, expected_ns)

    pos_mask = expected_ns > 0.0
    assert int(pos_mask.sum().item()) == 50
    assert bool(((stock_a[pos_mask] >= 33) & (stock_a[pos_mask] <= 40)).all())
    assert bool((cmin[stock_cls[stock_a <= 32]] == 0.0).all())

    # Open appended Ar40 residuals retain continuum_min == ref; light/nucleon/nu_e stay 0.0.
    assert torch.equal(cmin[ss:orig_count], ref[ss:orig_count])
    assert bool((cmin[orig_count:] == 0.0).all())


def test_multichannel_tables_high_e_argon_continuum_floor_and_light_parity():
    """Verify MultiChannelTables keeps Ar40 A in [33,40] continuum_floor above 9 GeV without altering C12/O16."""
    import torch

    from nutmeg.m2.channels import CHANNELS, build_unified_open_catalog, stock_argon_continuum_floor
    from nutmeg.m2.composition import DEFAULT_SLOT_CAP, MultiChannelTables, configure_c_slot_cap
    from nutmeg.m2.kinematics import ensure_m2_standalone_env

    ensure_m2_standalone_env()
    import lb67

    if getattr(lb67, "S_MAX", 32) > 32:
        configure_c_slot_cap(DEFAULT_SLOT_CAP)
    native = lb67.tables("cpu")
    ucat = build_unified_open_catalog()

    energies = torch.tensor([0.5, 5.0, 8.9, 9.5, 14.0, 20.0, 40.0, 50.0], dtype=torch.float64)

    tbl_ar = MultiChannelTables(native, ucat, *CHANNELS["nu14_Ar40"], e_lo=0.11, e_hi=50.0)
    ss = int(ucat["stock_size"])
    stock_heavy_mask = (tbl_ar.nucCls > 0) & (tbl_ar.nucCls < ss) & (tbl_ar.nucA >= 33) & (tbl_ar.nucA <= 40)
    cls_heavy = tbl_ar.nucCls[stock_heavy_mask]
    a_heavy = tbl_ar.nucA[stock_heavy_mask]

    cfl_ar = tbl_ar.continuum_floor(cls_heavy[:, None], energies[None, :])
    expected_ar = torch.maximum(
        tbl_ar.floor(a_heavy[:, None], energies[None, :]),
        stock_argon_continuum_floor(a_heavy)[:, None],
    )
    assert torch.equal(cfl_ar, expected_ar)

    # Specifically check A=39 above 17.24 GeV never collapses to 0.0 and stays > 30.15 GeV.
    a39_mask = a_heavy == 39
    assert bool((cfl_ar[a39_mask, -3:] > 30.15).all())

    # Below 8.9 GeV, tbl_ar.floor exceeds the 9.0 GeV stock floor (within 1e-5 float32/float64 target mass diff).
    assert torch.allclose(cfl_ar[:, :3], tbl_ar.floor(a_heavy[:, None], energies[None, :3]), atol=1e-5, rtol=0.0)

    # Light targets (C12, O16) remain strictly 0.0 for all stock A <= 16 residuals at 20 and 40 GeV.
    for ch_name in ("nu14_C12", "nu-12_O16"):
        tbl_light = MultiChannelTables(native, ucat, *CHANNELS[ch_name], e_lo=0.11, e_hi=50.0)
        light_cls = tbl_light.nucCls[(tbl_light.nucCls > 0) & (tbl_light.nucCls < ss)]
        cfl_light = tbl_light.continuum_floor(light_cls[:, None], torch.tensor([[20.0, 40.0]], dtype=torch.float64))
        assert bool((cfl_light == 0.0).all()), f"Unexpected nonzero continuum_floor on {ch_name}"


def test_unified_open_catalog_v2_disk_cache_ignores_stale_v1(tmp_path: Path, monkeypatch):
    """Verify v2 catalog disk cache ignores stale v1 cache files and round-trips cleanly."""
    import hashlib

    import torch

    import nutmeg.m2.channels as m2ch

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    prev_cache = m2ch._UNIFIED_CATALOG_CACHE
    m2ch._UNIFIED_CATALOG_CACHE = None
    try:
        stock_cat_path = Path(m2ch.__file__).resolve().parent / "reference" / "stock_open_catalog_v1.json"
        assert stock_cat_path.is_file()
        sig = hashlib.sha256(stock_cat_path.read_bytes()).hexdigest()[:16]
        cache_dir = tmp_path / "nutmeg"
        cache_dir.mkdir(parents=True, exist_ok=True)

        # Write a poisoned stale v1 cache file with zeroed continuum_min.
        stale_v1 = cache_dir / f"nutmeg_unified_open_catalog_v1_{sig}.pt"
        torch.save(
            {
                "closure_rank": torch.zeros(1, dtype=torch.long),
                "nue_class": 0,
                "continuum_min": torch.zeros(10, dtype=torch.float64),
            },
            stale_v1,
        )

        # Rebuilding with force_rebuild=False must ignore v1 and emit v2 with 50 nonzero stock floors.
        rebuilt = m2ch.build_unified_open_catalog(force_rebuild=False)
        v2_path = cache_dir / f"nutmeg_unified_open_catalog_v2_{sig}.pt"
        assert v2_path.is_file()
        assert rebuilt["stock_continuum_floor_e_ref_gev"] == float(m2ch.STOCK_CONTINUUM_FLOOR_E_REF_GEV)
        ss = int(rebuilt["stock_size"])
        stock_cmin = rebuilt["continuum_min"][rebuilt["nucCls"][(rebuilt["nucCls"] > 0) & (rebuilt["nucCls"] < ss)]]
        assert int((stock_cmin > 0.0).sum().item()) == 50

        # Clearing in-memory cache and calling again loads the exact v2 cache from disk.
        m2ch._UNIFIED_CATALOG_CACHE = None
        loaded = m2ch.build_unified_open_catalog(force_rebuild=False)
        assert set(loaded.keys()) == set(rebuilt.keys())
        for k, va in rebuilt.items():
            vb = loaded[k]
            if torch.is_tensor(va):
                assert torch.equal(va, vb), f"v2 disk cache tensor mismatch for {k}"
            else:
                assert va == vb, f"v2 disk cache metadata mismatch for {k}"
    finally:
        m2ch._UNIFIED_CATALOG_CACHE = prev_cache
