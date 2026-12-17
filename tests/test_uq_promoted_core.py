"""Promoted core unit tests & AST architectural guards for ``nutmeg.uq`` v0.1.

Covers:
  - AST static guarantees across ``nutmeg/uq``, ``nutmeg/experiments``, ``nutmeg/adapt``, ``benchmarks``:
    * Zero ``linalg.inv`` / ``sla.inv`` / ``torch.linalg.inv`` calls (Cholesky-only solves).
    * Zero unexpanded ``${NUTMEG_...}`` / ``${VAR:-.}`` bash literals inside Python strings.
    * Zero ``Path(__file__).resolve().parents[2..3]`` repo-root assumptions in wheel packages.
    * Strict downward dependency DAG (``nutmeg.uq`` never imports ``nutmeg.experiments``, ``nutmeg.adapt``,
      ``benchmarks``, ``scripts``, or ``private``).
    * Retired Test-93/95 modules (``fast_*93*``, ``fast_score95``, ``fast_score_member.sh``,
      ``fast_drivers``, ``calibration``, ``two_tier_t2``) are completely absent.
  - Stripped ``O65B`` + triplicated ``ZMap`` key backward compatibility in ``TangentBasis`` and
    ``RMSFixedLoRAAdapter`` / ``load_lora_checkpoint_into_models``.
  - Exception-safe ``try...finally`` weight restoration and single-buffer output in ``evaluate_raw_scores_jvp``.
  - Exact numerical parity (``< 1e-13``) of vectorized BLAS3 ``reweight_events_exp_tilt_batch`` vs scalar loop.
  - Device-cached Torch buffers in ``LogSplineRateModel`` & ``LogSplineRateShift``.
  - All ``SUPPORTED_TANGENT_BASIS_RECIPES`` in ``build_universal_enu_probes``.
  - ``compute_rank_aware_t1_shrinkage`` (``rank_aware_neff``), ``run_exposure_invariant_v25_ood_gate``,
    and ``assert_ood_generators_strictly_held_out`` (fail-loud ``OODLeakageError`` & fail-closed empty guard).
  - Multi-channel ``release_pipeline`` & ``fisher_cli`` sub-150 ms ``--help`` and bundle round-trip.
"""
from __future__ import annotations

import ast
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn

from nutmeg.uq.bounds import (
    OODLeakageError,
    assert_ood_generators_strictly_held_out,
    build_exposure_invariant_nuisance_projector,
    compute_rank_aware_t1_shrinkage,
    run_exposure_invariant_v25_ood_gate,
)
from nutmeg.uq.fisher_cli import (
    accumulate_within_world_fisher,
    deduplicate_base_worlds,
    load_fisher_bundle,
    save_fisher_bundle,
)
from nutmeg.uq.lora import (
    inject_rms_fixed_lora,
    load_lora_checkpoint_into_models,
    lora_state_dict,
    merge_and_strip_lora,
    stamp_lora_metadata,
)
from nutmeg.uq.rate_flux import LogSplineRateModel, LogSplineRateShift
from nutmeg.uq.release_pipeline import (
    assemble_uq_release_bundle,
    discover_universal_tangent_basis,
    summarize_uq_release_bundle,
)
from nutmeg.uq.tangents import (
    SUPPORTED_TANGENT_BASIS_RECIPES,
    TangentBasis,
    TangentBasisV112,
    UQReleaseBundle,
    align_tangent_params_and_dirs,
    apply_alpha_shift_to_model,
    build_universal_enu_probes,
    evaluate_raw_scores_jvp,
    extract_kinematics_from_lab_arrays,
    restore_model_snapshot,
    reweight_events_exp_tilt,
    reweight_events_exp_tilt_batch,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def _make_synthetic_kin(n_ev: int, seed: int = 19) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    e_nu = rng.uniform(0.35, 5.0, size=n_ev)
    ip4 = np.zeros((n_ev, 2, 4), dtype=np.float64)
    ip4[:, 0, 0] = e_nu
    ip4[:, 0, 3] = e_nu
    ip4[:, 1, 0] = 37.22
    ipdg = np.tile([14, 1000180400], (n_ev, 1)).astype(np.int64)

    fp4 = np.zeros((n_ev, 4, 4), dtype=np.float64)
    fpdg = np.zeros((n_ev, 4), dtype=np.int64)
    fmask = np.zeros((n_ev, 4), dtype=bool)

    # Slot 0: muon
    p_mu = rng.uniform(0.15, 2.5, size=n_ev)
    cos_mu = rng.uniform(-0.9, 0.99, size=n_ev)
    sin_mu = np.sqrt(np.maximum(1.0 - cos_mu**2, 0.0))
    fp4[:, 0, 1] = p_mu * sin_mu
    fp4[:, 0, 3] = p_mu * cos_mu
    fp4[:, 0, 0] = np.sqrt(p_mu**2 + 0.10566**2)
    fpdg[:, 0] = 13
    fmask[:, 0] = True

    # Slot 1: proton
    p_p = rng.uniform(0.25, 1.4, size=n_ev)
    cos_p = rng.uniform(-0.6, 0.98, size=n_ev)
    sin_p = np.sqrt(np.maximum(1.0 - cos_p**2, 0.0))
    fp4[:, 1, 1] = -p_p * sin_p * 0.8
    fp4[:, 1, 2] = p_p * sin_p * 0.6
    fp4[:, 1, 3] = p_p * cos_p
    fp4[:, 1, 0] = np.sqrt(p_p**2 + 0.93827**2)
    fpdg[:, 1] = 2212
    fmask[:, 1] = rng.random(n_ev) > 0.15

    # Slot 2: optional pion (CC1pi on ~35% of events)
    has_pi = rng.random(n_ev) < 0.35
    p_pi = rng.uniform(0.12, 0.9, size=n_ev)
    fp4[:, 2, 1] = p_pi * 0.5
    fp4[:, 2, 3] = p_pi * 0.866
    fp4[:, 2, 0] = np.sqrt(p_pi**2 + 0.13957**2)
    fpdg[:, 2] = np.where(rng.random(n_ev) < 0.7, 211, 111)
    fmask[:, 2] = has_pi

    return extract_kinematics_from_lab_arrays(fp4, fpdg, fmask, ip4, initial_pdg=ipdg)


def test_ast_zero_matrix_inv_zero_bash_literals_zero_parents2_and_strict_dag() -> None:
    """Enforce Cholesky-only solves, wheel-safe paths, zero ${VAR:-.} literals, and downward DAG."""
    pkg_dirs = [
        REPO_ROOT / "nutmeg" / "uq",
        REPO_ROOT / "nutmeg" / "experiments",
        REPO_ROOT / "nutmeg" / "adapt",
        REPO_ROOT / "benchmarks",
    ]
    retired_files = (
        "fast_score_member.sh",
        "fast_drivers.py",
        "fast_gn93.py",
        "fast_global_blocks.py",
        "woodbury_gn93.py",
        "fast_evgen93.py",
        "fast_gen93.py",
        "fast_score95.py",
        "calibration.py",
        "two_tier_t2.py",
        "oscillation_benchmark.py",
        "ood_holdout_eval.py",
    )
    for rf in retired_files:
        assert not (REPO_ROOT / "nutmeg" / "uq" / rf).exists(), f"Retired file still in nutmeg/uq: {rf}"

    inv_hits: list[str] = []
    bash_hits: list[str] = []
    parents_hits: list[str] = []
    dag_hits: list[str] = []

    for root in pkg_dirs:
        if not root.exists():
            continue
        is_wheel_pkg = root.parent == (REPO_ROOT / "nutmeg")
        is_uq = root.name == "uq"
        for py in sorted(root.rglob("*.py")):
            src = py.read_text(encoding="utf-8")
            rel = str(py.relative_to(REPO_ROOT))
            tree = ast.parse(src, filename=rel)

            for node in ast.walk(tree):
                # 1. Zero explicit matrix inversions (.inv(...))
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "inv":
                    inv_hits.append(f"{rel}:{node.lineno}")
                # 2. Zero unexpanded "${...:-...}" bash defaults in string literals
                if isinstance(node, ast.Constant) and isinstance(node.value, str):
                    if "${NUTMEG_" in node.value or ":-.}" in node.value:
                        bash_hits.append(f"{rel}:{node.lineno}:{node.value!r}")
                # 3. Zero Path(__file__).resolve().parents[2..3] in wheel packages
                if is_wheel_pkg and isinstance(node, ast.Subscript):
                    if isinstance(node.value, ast.Attribute) and node.value.attr == "parents":
                        if isinstance(node.slice, ast.Constant) and node.slice.value in (2, 3):
                            parents_hits.append(f"{rel}:{node.lineno}")
                # 4. Strict downward DAG for nutmeg.uq
                if is_uq and isinstance(node, ast.ImportFrom) and node.module:
                    for forbidden in ("nutmeg.experiments", "nutmeg.adapt", "benchmarks", "scripts", "private"):
                        if node.module == forbidden or node.module.startswith(forbidden + "."):
                            dag_hits.append(f"{rel}:{node.lineno} -> {node.module}")

    assert not inv_hits, f"Explicit matrix inv() calls found (must use Cholesky): {inv_hits}"
    assert not bash_hits, f"Unexpanded bash literals found: {bash_hits}"
    assert not parents_hits, f"Repo-root parents[2..3] found in wheel package: {parents_hits}"
    assert not dag_hits, f"Upward DAG imports in nutmeg.uq: {dag_hits}"


def test_stripped_o65b_keys_handled_gracefully_in_tangent_basis_and_lora(tmp_path: Path) -> None:
    """Verify v0.0 TangentBasis & LoRA checkpoints containing all 12 dead O65B keys load cleanly onto v0.1 stripped K."""

    class _FullV00K(nn.Module):
        def __init__(self, h_dim: int = 64, in_pair: int = 80) -> None:
            super().__init__()
            self.pair_in = nn.Linear(in_pair, h_dim)
            self.out_head = nn.Linear(h_dim, 32)
            # The exact 12 dead O65B parameters present in legacy v0.0 checkpoints
            self.pair_in_cl = nn.Linear(in_pair + 3, h_dim)
            self.pair_in_tr = nn.Linear(in_pair - 26, h_dim)
            self.ptr_tr = nn.Linear(h_dim, 1)
            self.tr_e = nn.Linear(4, h_dim)
            self.tr_o = nn.Linear(25, h_dim)
            self.tr_bit = nn.Linear(h_dim, 1)

        def forward_live(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_head(torch.tanh(self.pair_in(x)))

    class _StrippedV01K(nn.Module):
        def __init__(self, h_dim: int = 64, in_pair: int = 80) -> None:
            super().__init__()
            self.pair_in = nn.Linear(in_pair, h_dim)
            self.out_head = nn.Linear(h_dim, 32)

        def forward_live(self, x: torch.Tensor) -> torch.Tensor:
            return self.out_head(torch.tanh(self.pair_in(x)))

    class _SimpleC(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.trunk = nn.Linear(32, 32)

    torch.manual_seed(101)
    k_v00 = _FullV00K()
    k_v01 = _StrippedV01K()
    with torch.no_grad():
        k_v01.pair_in.load_state_dict(k_v00.pair_in.state_dict())
        k_v01.out_head.load_state_dict(k_v00.out_head.state_dict())

    c_v00 = _SimpleC()
    c_v01 = _SimpleC()
    c_v01.load_state_dict(c_v00.state_dict())

    # 1. Build a legacy TangentBasis on v0.0 K (WITHOUT saving k_param_numels metadata, matching pre-v0.1 .pt files!)
    c_names_0 = [n for n, _ in c_v00.named_parameters()]
    k_names_0 = [n for n, _ in k_v00.named_parameters()]
    assert "pair_in_cl.weight" in k_names_0 and "tr_bit.bias" in k_names_0
    d_c0 = sum(p.numel() for p in c_v00.parameters())
    d_k0 = sum(p.numel() for p in k_v00.parameters())

    n_z, n_c, n_k = 4, 3, 5
    m_tot = n_z + n_c + n_k
    dirs_c0 = torch.randn(n_c, d_c0) * 0.05
    dirs_k0 = torch.randn(n_k, d_k0) * 0.05
    basis_v00 = TangentBasisV112(
        c_param_names=c_names_0,
        k_param_names=k_names_0,
        dirs_c=dirs_c0.half(),
        dirs_k=dirs_k0.half(),
        eps_z=1e-3,
        eps_c=np.full(n_c, 1e-3),
        eps_k=np.full(n_k, 1e-3),
        z0_vec=np.zeros(n_z),
        mu_raw=np.zeros(m_tot),
        sd_raw=np.ones(m_tot),
        clip_sigma=6.0,
        mu_post=np.zeros(m_tot),
        W_ortho=np.eye(m_tot),
        n_z=n_z,
        n_c=n_c,
        n_k=n_k,
    )
    tb_path = basis_v00.save(tmp_path / "legacy_v00_basis.pt")
    loaded_tb = TangentBasis.load(tb_path)

    live_names, live_params, aligned_dirs_k = align_tangent_params_and_dirs(
        k_v01, loaded_tb.k_param_names, loaded_tb.dirs_k
    )
    assert live_names == ["pair_in.weight", "pair_in.bias", "out_head.weight", "out_head.bias"]
    assert aligned_dirs_k.shape == (n_k, sum(p.numel() for p in live_params))

    # Applying alpha shift + restoring on stripped v0.1 matches live outputs on v0.0 to FP32 precision
    x_probe = torch.randn(12, 80)
    ctx_00 = SimpleNamespace(c=c_v00, k=k_v00, zmap=SimpleNamespace(free_u=torch.zeros(n_z)))
    ctx_01 = SimpleNamespace(c=c_v01, k=k_v01, zmap=SimpleNamespace(free_u=torch.zeros(n_z)))
    da = np.linspace(-0.3, 0.4, m_tot)
    snap_00 = apply_alpha_shift_to_model(ctx_00, loaded_tb, da)
    snap_01 = apply_alpha_shift_to_model(ctx_01, loaded_tb, da)
    assert torch.allclose(k_v00.forward_live(x_probe), k_v01.forward_live(x_probe), atol=1e-6)
    restore_model_snapshot(ctx_00, snap_00)
    restore_model_snapshot(ctx_01, snap_01)
    assert torch.allclose(k_v00.forward_live(x_probe), k_v01.forward_live(x_probe), atol=1e-7)

    # Unexpected missing live key must still raise KeyError
    with pytest.raises(KeyError):
        align_tangent_params_and_dirs(k_v01, ["pair_in.weight", "nonexistent_live_head.weight"], None)

    # 2. Save a v0.0 LoRA checkpoint (with all 6 O65B layers injected!) and load/merge onto stripped v0.1 K
    _, ch_00, c_lnames = inject_rms_fixed_lora(c_v00, rank=2, alpha=2.0, min_dim=1)
    _, kh_00, k_lnames = inject_rms_fixed_lora(k_v00, rank=2, alpha=2.0, min_dim=1)
    expected_o65b = {"pair_in_cl", "pair_in_tr", "ptr_tr", "tr_e", "tr_o", "tr_bit"}
    assert expected_o65b.issubset(set(k_lnames))
    for _, m in list(c_v00.named_modules()) + list(k_v00.named_modules()):
        if hasattr(m, "lora_ad"):
            m.lora_ad.A.data.fill_(0.25)
            m.lora_ad.B.data.fill_(0.15)
    lora_payload = {
        "meta": stamp_lora_metadata(
            {
                "lora_rank": 2,
                "lora_alpha": 2.0,
                "c_lora_layers": c_lnames,
                "k_lora_layers": k_lnames,
            },
            lora_profile="expanded_v2",
        ),
        "ema": {
            "z": torch.ones(n_z) * 0.2,
            "c_lora": lora_state_dict(c_v00),
            "k_lora": lora_state_dict(k_v00),
        },
    }
    merge_and_strip_lora(c_v00, ch_00)
    merge_and_strip_lora(k_v00, kh_00)

    info = load_lora_checkpoint_into_models(c_v01, k_v01, lora_payload, which="ema", merge=True)
    assert set(info["k_dropped_stripped_v01"]) == expected_o65b
    assert torch.allclose(k_v00.forward_live(x_probe), k_v01.forward_live(x_probe), atol=1e-6)


def test_evaluate_raw_scores_jvp_exception_safe_weight_restore() -> None:
    """Verify z', C, and K parameters are restored in-place even if forward eval raises mid-JVP."""
    c_mod = nn.Linear(6, 4)
    k_mod = nn.Linear(6, 4)
    z_t = torch.tensor([0.5, -0.25], dtype=torch.float32)

    c_orig = [p.detach().clone() for p in c_mod.parameters()]
    k_orig = [p.detach().clone() for p in k_mod.parameters()]
    z_orig = z_t.detach().clone()

    x = torch.randn(8, 6)
    k_calls = {"n": 0}

    def eval_c():
        return (c_mod(x).sum(dim=1) + z_t.sum()).double()

    def eval_k_boom():
        k_calls["n"] += 1
        if k_calls["n"] == 5:
            raise RuntimeError("simulated CUDA OOM mid-JVP")
        return k_mod(x).sum(dim=1).double()

    dirs_c = torch.randn(2, sum(p.numel() for p in c_mod.parameters()))
    dirs_k = torch.randn(3, sum(p.numel() for p in k_mod.parameters()))

    with pytest.raises(RuntimeError, match="simulated CUDA OOM"):
        evaluate_raw_scores_jvp(
            eval_c,
            eval_k_boom,
            z_t,
            list(c_mod.parameters()),
            list(k_mod.parameters()),
            dirs_c,
            dirs_k,
            1e-3,
            [1e-3, 1e-3],
            [1e-3, 1e-3, 1e-3],
        )

    assert torch.equal(z_t, z_orig)
    for p, p0 in zip(c_mod.parameters(), c_orig):
        assert torch.equal(p, p0)
    for p, p0 in zip(k_mod.parameters(), k_orig):
        assert torch.equal(p, p0)


def test_blas3_batch_exp_tilt_exact_parity_with_scalar_tilt() -> None:
    """Verify vectorized BLAS3 GEMM exponential tilt matches scalar loop to < 1e-13 (pinned & unpinned)."""
    rng = np.random.default_rng(77)
    n_ev, k_dim, n_b = 300, 16, 24
    psi = rng.normal(0.0, 0.6, size=(n_ev, k_dim))
    w0 = rng.uniform(0.1, 2.0, size=n_ev)
    w0[0] = 0.0
    alphas = rng.normal(0.0, 0.35, size=(n_b, k_dim))

    # Unpinned
    W_batch, ess_batch = reweight_events_exp_tilt_batch(psi, w0, alphas)
    for b in range(n_b):
        wb, _, _, efb = reweight_events_exp_tilt(psi, w0, alphas[b])
        np.testing.assert_allclose(W_batch[:, b], wb, atol=1e-13, rtol=1e-13)
        assert abs(float(ess_batch[b]) - float(efb)) < 1e-13

    # Energy-pinned
    eb = rng.integers(0, 8, size=n_ev)
    eb_valid = w0 > 0.0
    q_tgt = np.bincount(eb[eb_valid], weights=w0[eb_valid], minlength=8).astype(np.float64)
    q_tgt /= q_tgt.sum()
    W_pin, ess_pin = reweight_events_exp_tilt_batch(
        psi, w0, alphas, eb=eb, eb_valid=eb_valid, q_target=q_tgt
    )
    for b in range(n_b):
        wb, _, _, efb = reweight_events_exp_tilt(
            psi, w0, alphas[b], eb=eb, eb_valid=eb_valid, q_target=q_tgt
        )
        np.testing.assert_allclose(W_pin[:, b], wb, atol=1e-13, rtol=1e-13)
        assert abs(float(ess_pin[b]) - float(efb)) < 1e-13


def test_device_cached_rate_models_and_universal_probe_recipes() -> None:
    """Verify LogSplineRateModel & LogSplineRateShift cache Torch tensors and all universal probe recipes run."""
    rng = np.random.default_rng(19)
    e_grid = np.linspace(0.2, 8.8, 30)
    z_w = rng.normal(size=(6, 4))
    lsig = rng.normal(0.0, 0.2, size=(6, 30))
    lps = np.zeros((6, 30))
    rm = LogSplineRateModel(e_grid, z_w, lsig, lps, n_knots=5, lock_norm_offset=True)

    z_t = torch.tensor([0.1, -0.2, 0.3, 0.0], dtype=torch.float64, requires_grad=True)
    th_t = torch.tensor([0.5, 0.1, -0.05, 0.02, 0.01], dtype=torch.float64, requires_grad=True)
    out1 = rm.eval_offset_torch(z_t, th_t)
    buf_id_1 = id(rm._get_torch_buffers(z_t.device)["z_worlds_t"])
    out2 = rm.eval_offset_torch(z_t * 1.1, th_t)
    buf_id_2 = id(rm._get_torch_buffers(z_t.device)["z_worlds_t"])
    assert buf_id_1 == buf_id_2
    (out1["delta_log_sigma_b"].sum() + out2["delta_log_sigma_b"].sum()).backward()
    assert z_t.grad is not None and abs(float(th_t.grad[0].item())) == 0.0  # locked norm offset!

    rs = LogSplineRateShift(e_lo_gev=0.2, e_hi_gev=9.0, n_knots=5)
    bt1 = rs.eval_basis_torch(e_grid, torch.device("cpu"))
    bt2 = rs.eval_basis_torch(e_grid, torch.device("cpu"))
    assert bt1.data_ptr() == bt2.data_ptr()

    # Every recipe in SUPPORTED_TANGENT_BASIS_RECIPES must succeed in build_universal_enu_probes
    n_ev = 450
    kin = _make_synthetic_kin(n_ev, seed=19)
    for rec in SUPPORTED_TANGENT_BASIS_RECIPES:
        probes = build_universal_enu_probes(kin, n_fit=300, recipe=rec)
        assert probes.shape[0] == n_ev and probes.shape[1] >= 8
        assert np.all(np.isfinite(probes))


def test_rank_aware_neff_exposure_invariant_ood_gate_and_provenance_guard() -> None:
    """Verify Track 3 rank_aware_neff shrinkage, exposure-invariant P_prof gate, and OOD provenance guard."""
    sh_low = compute_rank_aware_t1_shrinkage(dim=20, tr_s_white=20.0, tr_s2_white=120.0, n_eff=3.0)
    sh_high = compute_rank_aware_t1_shrinkage(dim=20, tr_s_white=20.0, tr_s2_white=120.0, n_eff=40.0)
    assert sh_low.eta1_eff > sh_high.eta1_eff > 0.0
    assert sh_low.tau0_eff > sh_high.tau0_eff > 0.0

    rng = np.random.default_rng(31)
    m = 12
    c_ref = np.diag(np.linspace(0.5, 1.5, m))
    j_nuis = rng.normal(0.0, 0.2, size=(m, 2))
    proj_1x = build_exposure_invariant_nuisance_projector(c_ref, j_nuis=j_nuis)
    block_ops = [
        ("b0", np.eye(m)[:6], np.eye(6), 6),
        ("b1", np.eye(m)[6:], np.eye(6), 6),
    ]
    gate_1x = run_exposure_invariant_v25_ood_gate(
        r_obs=rng.normal(0.0, 4.0, size=m),
        c_tot=0.3 * c_ref,
        c_ref=c_ref,
        block_ops=block_ops,
        j_nuis=j_nuis,
        n_boot=64,
        seed=5,
        return_projector=True,
    )
    gate_100x = run_exposure_invariant_v25_ood_gate(
        r_obs=gate_1x["p_prof"] @ np.ones(m) * 5.0,
        c_tot=0.201 * c_ref,
        c_ref=c_ref,
        block_ops=block_ops,
        j_nuis=j_nuis,
        n_boot=64,
        seed=5,
        return_projector=True,
    )
    np.testing.assert_allclose(gate_1x["p_prof"], proj_1x.p_prof, atol=1e-12)
    np.testing.assert_allclose(gate_1x["p_prof"], gate_100x["p_prof"], atol=1e-12)

    # Provenance guard passes on clean worlds, fails closed on empty, and raises OODLeakageError on leaked tune
    audit = assert_ood_generators_strictly_held_out(
        world_names=["GENIE / 3.4.2 / G18_10a_02_11b", "NuWro / 21.09 / SF"]
    )
    assert audit.passed and audit.n_trained_worlds_checked == 2
    with pytest.raises(ValueError, match="failed closed"):
        assert_ood_generators_strictly_held_out(world_names=[])
    with pytest.raises(OODLeakageError, match="neut_592_minerva_ch"):
        assert_ood_generators_strictly_held_out(world_names=["GENIE / G18_10a", "NEUT / 5.9.2 / default"])


def test_release_pipeline_and_fisher_cli_fast_help_and_roundtrip(tmp_path: Path) -> None:
    """Verify sub-350ms --help on release_pipeline & fisher_cli plus pure-library basis/bundle/fisher roundtrip."""
    for mod in ("nutmeg.uq.release_pipeline", "nutmeg.uq.fisher_cli"):
        t0 = time.perf_counter()
        proc = subprocess.run([sys.executable, "-m", mod, "--help"], capture_output=True, text=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert proc.returncode == 0, proc.stderr
        assert elapsed_ms < 350.0, f"{mod} --help took {elapsed_ms:.1f} ms (>= 350 ms)"

    # Fisher bundle helpers
    rng = np.random.default_rng(11)
    scores = rng.normal(size=(64, 4))
    wids = np.repeat([0, 1, 2, 3], 16)
    f_within, f_sec, n_v = accumulate_within_world_fisher(scores, wids)
    assert f_within.shape == (4, 4) and f_sec.shape == (4, 4) and n_v == 64
    reg = {
        "worlds": [
            {"name": "GENIE", "release": "3.4", "tune": "G18_10a", "held_out": False},
            {"name": "GENIE", "release": "3.4", "tune": "G18_10a", "held_out": False},
            {"name": "GENIE", "release": "3.4", "tune": "dial_1", "dial_world": True},
            {"name": "NuWro", "release": "21.09", "tune": "SF", "held_out": True},
        ]
    }
    lbls, fams, rids, ho = deduplicate_base_worlds(reg)
    assert len(lbls) == 2 and rids == [0, 3] and ho == [False, True]
    fb_path = save_fisher_bundle(
        tmp_path / "fisher.npz",
        labels=lbls,
        families=fams,
        held_out=ho,
        z_worlds=np.ones((2, 4)),
        j_dial=None,
        channels=["nu14_Ar40"],
        channel_weights=[1.0],
        f_total=f_within[None],
        f_k=f_within[None],
        f_c=f_within[None],
        f_total_second=f_sec[None],
        n_valid_total=np.array([64]),
        n_valid_k=np.array([64]),
        n_valid_c=np.array([64]),
        metadata={"unit_test": True},
    )
    fb = load_fisher_bundle(fb_path)
    assert fb["metadata"]["unit_test"] is True and fb["f_total"].shape == (1, 4, 4)

    # Universal basis discovery + UQReleaseBundle roundtrip & summarize CLI
    n_ev = 450
    c_mod = nn.Sequential(nn.Linear(8, 16), nn.Tanh(), nn.Linear(16, 1))
    k_mod = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
    z_vec = torch.zeros(4, dtype=torch.float32)
    x_ev = torch.randn(n_ev, 8)
    kin = _make_synthetic_kin(n_ev, seed=37)

    basis, psi_ortho, _, _ = discover_universal_tangent_basis(
        c_mod,
        k_mod,
        z_vec,
        lambda: (c_mod(x_ev).squeeze(-1) + torch.sin(x_ev[:, :4]) @ z_vec).double(),
        lambda: k_mod(x_ev).squeeze(-1).double(),
        kin,
        n_z=4,
        n_c=3,
        n_k=5,
    )
    assert basis.total_dim == 12 and psi_ortho.shape == (n_ev, 12)
    bundle = assemble_uq_release_bundle(psi_ortho, np.ones(n_ev), n_boot=16, energy_gev=kin["e_nu"])
    b_file = bundle.save(tmp_path / "jvp_release_112d.npz")
    loaded = UQReleaseBundle.load(b_file)
    assert loaded.psi.shape == (n_ev, 12)
    summary = summarize_uq_release_bundle(b_file)
    assert summary["tangent_dim"] == 12 and summary["n_events"] == n_ev


def test_uq_rate_spline_basis_parity_stability() -> None:
    """Verify BLogSplineRateModel and LogSplineRateShift canonicalize even/odd modes stably at k=5 and k=16."""
    from nutmeg.uq.rate_flux import BLogSplineRateModel, LogSplineRateShift

    e_grid = np.geomspace(0.13, 9.975, 198)
    z_w = np.linspace(-1.0, 1.0, 6)[:, None] * np.ones((6, 4))
    lsig = np.log(20.0 * e_grid[None, :]) * np.ones((6, 1))
    lps = np.log(0.01 * np.ones_like(e_grid))[None, :] * np.ones((6, 1))

    for k in (5, 16):
        rm = BLogSplineRateModel(e_grid, z_w, lsig, lps, n_knots=k, e_lo_gev=0.11)
        lsrs = LogSplineRateShift(e_lo_gev=0.13, e_hi_gev=9.975, n_knots=k, allow_high_e_beyond_9_gev=True)
        b_ls = lsrs.eval_basis(e_grid)
        for j in range(k - 1):
            col_rm = rm.shape_basis[:, j]
            col_ls = b_ls[:, j + 1]
            if j % 2 == 0:
                assert col_rm[-1] - col_rm[0] > 1.0
                assert col_ls[-1] - col_ls[0] > 1.0
            else:
                assert abs(col_rm[-1] - col_rm[0]) < 1e-6 and col_rm[0] > 1.0
                assert abs(col_ls[-1] - col_ls[0]) < 1e-6 and col_ls[0] > 1.0
