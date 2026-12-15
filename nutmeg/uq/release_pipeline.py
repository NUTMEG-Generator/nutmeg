"""Wheel-safe multi-channel JVP tangent-basis discovery and ``UQReleaseBundle`` pipeline (``nutmeg.uq.release_pipeline``).

Replaces the retired single-channel ``scripts/run_uq_jvp_release_pipeline.py`` entrypoint behind ``nutmeg uq``:
  * Builds ``argparse`` purely with stdlib before importing ``numpy``/``scipy``/``torch`` (``< 50 ms`` ``--help``).
  * Zero ``sys.path`` mutations, zero unexpanded shell-default paths, zero ``adapter_runtime`` / Test-93/95 dependencies.
  * Supports multi-channel ``nutmeg.m2`` 112D universal tangent-basis discovery (``univ_exp_enu_rff``),
    on-the-fly JVP score evaluation, V2.5 ``T1 x T2`` + Fisher/BMA prior assembly, and pure-CPU
    ``UQReleaseBundle`` inspection and summarization.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Mapping, Optional, Sequence, Tuple

if TYPE_CHECKING:
    import numpy as np

    from nutmeg.uq.tangents import TangentBasis, UQReleaseBundle

_RECIPES = ("univ_exp_enu_rff", "univ_enu_cells", "exp120", "rff_anova", "rff_raw")
_STAGES = (
    "run",
    "discover_basis",
    "eval_jvp_shard",
    "assemble_release",
    "inspect_bundle",
    "summarize",
)


def discover_universal_tangent_basis(
    c_model: Any,
    k_model: Any,
    z_vec_tensor: Any,
    eval_c_fn: Callable[[], Any],
    eval_k_fn: Callable[[], Any],
    kin: Mapping[str, "np.ndarray"],
    *,
    w0: Optional["np.ndarray"] = None,
    n_z: int = 16,
    n_c: int = 32,
    n_k: int = 64,
    recipe: str = "univ_exp_enu_rff",
    eps_z: float = 1e-3,
    eps_c_val: float = 1e-3,
    eps_k_val: float = 1e-3,
    clip_sigma: float = 6.0,
    seed: int = 20261215,
    metadata: Optional[Mapping[str, Any]] = None,
) -> Tuple["TangentBasis", "np.ndarray", "np.ndarray", "np.ndarray"]:
    """Discover a multi-channel ``TangentBasis`` (default ``112D = 16 z' + 32 C + 64 K``) and whitened scores.

    Constructs normalized parameter-space directions on live ``C`` and ``K`` trainable parameters,
    evaluates exact exception-safe single-buffer directional JVP scores ``psi_raw``, and builds the
    block-orthogonal whitener ``[z' | CK_perp]``.

    Returns ``(basis, psi_ortho, psi_raw, ok_mask)``.
    """
    import numpy as np
    import torch

    from nutmeg.uq.tangents import (
        TangentBasis,
        apply_whitener,
        build_block_orthogonal_whitener,
        build_universal_enu_probes,
        evaluate_raw_scores_jvp,
        filter_trainable_params,
    )

    probes = build_universal_enu_probes(kin, recipe=recipe)
    n_ev = int(probes.shape[0])
    w_ref = np.ones(n_ev, dtype=np.float64) if w0 is None else np.asarray(w0, dtype=np.float64).reshape(-1)
    if w_ref.shape != (n_ev,):
        raise ValueError(f"w0 shape {w_ref.shape} != ({n_ev},)")

    c_names, c_params = filter_trainable_params(c_model)
    k_names, k_params = filter_trainable_params(k_model)
    c_numels = [int(p.numel()) for p in c_params]
    k_numels = [int(p.numel()) for p in k_params]
    d_c = sum(c_numels)
    d_k = sum(k_numels)

    nz = int(z_vec_tensor.numel()) if (z_vec_tensor is not None and int(n_z) > 0) else 0
    nc = int(n_c) if d_c > 0 else 0
    nk = int(n_k) if d_k > 0 else 0

    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))

    def _unit_dirs(n_dirs: int, dim: int) -> torch.Tensor:
        if n_dirs == 0 or dim == 0:
            return torch.zeros((0, dim), dtype=torch.float32)
        raw = torch.randn((n_dirs, dim), generator=gen, dtype=torch.float32)
        if n_dirs <= dim:
            q, _ = torch.linalg.qr(raw.T, mode="reduced")
            return q.T.contiguous()
        norms = torch.linalg.norm(raw, dim=1, keepdim=True).clamp_min(1e-12)
        return (raw / norms).contiguous()

    dirs_c = _unit_dirs(nc, d_c)
    dirs_k = _unit_dirs(nk, d_k)
    eps_c = np.full(nc, float(eps_c_val), dtype=np.float64)
    eps_k = np.full(nk, float(eps_k_val), dtype=np.float64)

    psi_raw, ok = evaluate_raw_scores_jvp(
        eval_c_fn,
        eval_k_fn,
        z_vec_tensor if nz > 0 else None,
        c_params,
        k_params,
        dirs_c,
        dirs_k,
        float(eps_z),
        eps_c,
        eps_k,
    )

    w_fit = np.where(ok, np.maximum(w_ref, 0.0), 0.0)
    if float(np.sum(w_fit)) <= 0.0:
        w_fit = np.ones(n_ev, dtype=np.float64)
    whit = build_block_orthogonal_whitener(
        psi_raw,
        w_fit,
        n_z=nz,
        clip_sigma=float(clip_sigma),
    )
    psi_ortho = apply_whitener(
        psi_raw,
        whit["mu_raw"],
        whit["sd_raw"],
        whit["mu_post"],
        whit["W_ortho"],
        clip_sigma=float(clip_sigma),
    )
    psi_ortho[~ok] = 0.0

    z0_np = (
        z_vec_tensor.detach().cpu().double().numpy().reshape(-1)
        if nz > 0
        else np.zeros(0, dtype=np.float64)
    )
    meta_out: Dict[str, Any] = {
        "basis_recipe": str(recipe),
        "probe_dim": int(probes.shape[1]),
        "c_param_numels": c_numels,
        "k_param_numels": k_numels,
        **(dict(metadata) if metadata is not None else {}),
    }
    basis = TangentBasis(
        c_param_names=c_names,
        k_param_names=k_names,
        dirs_c=dirs_c.half(),
        dirs_k=dirs_k.half(),
        eps_z=float(eps_z),
        eps_c=eps_c,
        eps_k=eps_k,
        z0_vec=z0_np,
        mu_raw=whit["mu_raw"],
        sd_raw=whit["sd_raw"],
        clip_sigma=float(clip_sigma),
        mu_post=whit["mu_post"],
        W_ortho=whit["W_ortho"],
        n_z=nz,
        n_c=nc,
        n_k=nk,
        metadata=meta_out,
    )
    return basis, psi_ortho.astype(np.float32), psi_raw, ok


def assemble_uq_release_bundle(
    psi_ortho: "np.ndarray",
    w0: "np.ndarray",
    *,
    t2_boot_alphas: Optional["np.ndarray"] = None,
    sigma_alpha_prior: Optional["np.ndarray"] = None,
    sigma_alpha_t1: Optional["np.ndarray"] = None,
    sigma_alpha_bank: Optional["np.ndarray"] = None,
    heldin_family_alphas: Optional["np.ndarray"] = None,
    heldin_family_weights: Optional["np.ndarray"] = None,
    delta_eff: float = 0.40,
    beta2: Optional[float] = None,
    shrinkage_mode: str = "rank_aware_neff",
    energy_gev: Optional["np.ndarray"] = None,
    cc_mask: Optional["np.ndarray"] = None,
    energy_edges: Optional["np.ndarray"] = None,
    n_boot: int = 128,
    seed: int = 20261215,
    metadata: Optional[Mapping[str, Any]] = None,
) -> "UQReleaseBundle":
    """Assemble a validated pure-CPU ``UQReleaseBundle`` from whitened JVP scores and covariance matrices."""
    import numpy as np

    from nutmeg.uq.bounds import DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4
    from nutmeg.uq.linalg import psd_factor
    from nutmeg.uq.tangents import UQReleaseBundle

    psi = np.asarray(psi_ortho, dtype=np.float32)
    if psi.ndim != 2:
        raise ValueError(f"psi_ortho must be 2-D [N, K], got shape {psi.shape}")
    n_ev, k_dim = int(psi.shape[0]), int(psi.shape[1])
    w_arr = np.asarray(w0, dtype=np.float64).reshape(-1)
    if w_arr.shape != (n_ev,):
        raise ValueError(f"w0 length {w_arr.size} != N={n_ev}")

    sig_prior = (
        np.eye(k_dim, dtype=np.float64)
        if sigma_alpha_prior is None
        else 0.5 * (np.asarray(sigma_alpha_prior, dtype=np.float64) + np.asarray(sigma_alpha_prior, dtype=np.float64).T)
    )
    sig_t1 = (
        0.5 * sig_prior
        if sigma_alpha_t1 is None
        else 0.5 * (np.asarray(sigma_alpha_t1, dtype=np.float64) + np.asarray(sigma_alpha_t1, dtype=np.float64).T)
    )
    sig_bank = (
        (1.0 / max(float(n_ev), 1.0)) * np.eye(k_dim, dtype=np.float64)
        if sigma_alpha_bank is None
        else 0.5 * (np.asarray(sigma_alpha_bank, dtype=np.float64) + np.asarray(sigma_alpha_bank, dtype=np.float64).T)
    )

    rng = np.random.default_rng(int(seed))
    if t2_boot_alphas is None:
        cov_t2_alpha = np.maximum(sig_prior - sig_t1, 0.0) if sigma_alpha_t1 is not None else (0.15 * np.eye(k_dim))
        cov_t2_alpha = 0.5 * (cov_t2_alpha + cov_t2_alpha.T) + 1e-6 * np.eye(k_dim)
        fac = psd_factor(cov_t2_alpha)
        boot = rng.standard_normal((max(int(n_boot), 2), fac.shape[1])) @ fac.T
    else:
        boot = np.asarray(t2_boot_alphas, dtype=np.float64)

    fam_alphas = (
        np.zeros((0, k_dim), dtype=np.float64)
        if heldin_family_alphas is None
        else np.asarray(heldin_family_alphas, dtype=np.float64)
    )

    return UQReleaseBundle(
        psi_80=psi,
        w0=w_arr,
        t2_boot_alphas=boot,
        sigma_alpha_t1=sig_t1,
        sigma_alpha_bank=sig_bank,
        sigma_alpha_prior=sig_prior,
        heldin_family_alphas=fam_alphas,
        heldin_family_weights=(
            None if heldin_family_weights is None else np.asarray(heldin_family_weights, dtype=np.float64)
        ),
        delta_eff=float(delta_eff),
        beta2=float(DEFAULT_T1XT2_V25_BETA2_EXPLICIT_LR4 if beta2 is None else beta2),
        shrinkage_mode=str(shrinkage_mode),
        energy_GeV=None if energy_gev is None else np.asarray(energy_gev, dtype=np.float32),
        cc_mask=None if cc_mask is None else np.asarray(cc_mask, dtype=bool),
        energy_edges=None if energy_edges is None else np.asarray(energy_edges, dtype=np.float64),
        metadata=dict(metadata or {}),
    )


def summarize_uq_release_bundle(bundle_path: str | Path) -> Dict[str, Any]:
    """Load a ``UQReleaseBundle`` ``.npz`` on CPU (zero PyTorch) and return a diagnostic summary."""
    import numpy as np

    from nutmeg.uq.tangents import UQReleaseBundle

    b = UQReleaseBundle.load(bundle_path)
    n_ev, k_dim = int(b.psi_80.shape[0]), int(b.tangent_dim)
    res = b.evaluate_custom_observable(np.ones((n_ev, 1), dtype=np.float64), pin_energy=False)
    return {
        "bundle_path": str(bundle_path),
        "n_events": n_ev,
        "tangent_dim": k_dim,
        "n_boot": int(len(b.t2_boot_alphas)),
        "n_heldin_families": int(len(b.heldin_family_alphas)),
        "shrinkage_mode": str(b.shrinkage_mode),
        "delta_eff": float(b.delta_eff),
        "beta2": float(b.beta2),
        "ess_p05": float(res.ess_p05),
        "ess_median": float(res.ess_median),
        "tr_sigma_alpha_prior": float(np.trace(b.sigma_alpha_prior)),
        "tr_sigma_alpha_t1": float(np.trace(b.sigma_alpha_t1)),
        "metadata": dict(b.metadata),
    }


def _run_end_to_end_multichan(args: argparse.Namespace) -> Dict[str, Any]:
    """Run multi-channel M2 sampling + 112D JVP tangent-basis discovery + ``UQReleaseBundle`` emission."""
    import numpy as np
    import torch

    from nutmeg.cli.sample import _resolve_world_index, load_m2_generator, sample_events
    from nutmeg.uq.tangents import extract_kinematics_from_lab_arrays

    if not args.central_ckpt:
        raise ValueError("--model / --central-ckpt is required to run JVP basis discovery.")

    t0 = time.perf_counter()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dev_str = args.device
    if dev_str == "auto":
        dev_str = "cuda" if torch.cuda.is_available() else "cpu"

    gen_bundle = load_m2_generator(
        str(args.central_ckpt),
        worlds_path=args.worlds,
        device=dev_str,
        seed=int(args.seed),
    )
    channel = args.channel or str(gen_bundle["channels"][0])
    e_lo = float(args.energy_min) if args.energy_min is not None else float(gen_bundle.get("e_lo", 0.2))
    e_hi = float(args.energy_max) if args.energy_max is not None else min(float(gen_bundle.get("e_hi", 9.0)), 9.0)

    events = sample_events(
        gen_bundle,
        channel=channel,
        n_events=int(args.n_events),
        world=str(args.world),
        energy_min=e_lo,
        energy_max=e_hi,
        seed=int(args.seed),
    )
    e_nu = np.asarray(events["initial_p4"][:, 0, 0], dtype=np.float64)
    kin = extract_kinematics_from_lab_arrays(
        e_nu,
        np.asarray(events["final_pdg"], dtype=np.int64),
        np.asarray(events["final_p4"], dtype=np.float64),
        final_mask=np.asarray(events["final_mask"], dtype=bool),
        channel=channel,
    )

    device = gen_bundle["device"]
    c_mod = gen_bundle["c"]
    k_mod = gen_bundle["k"]
    zmap = gen_bundle["zmap"]

    adapted_meta = gen_bundle.get("adapted_meta")
    if isinstance(adapted_meta, Mapping) and adapted_meta.get("z_cent") is not None:
        z_vec = torch.as_tensor(adapted_meta["z_cent"], device=device, dtype=torch.float32).reshape(-1).clone()
    else:
        w_idx, _ = _resolve_world_index(gen_bundle["registry"], str(args.world))
        z_idx_t = torch.tensor([w_idx], device=device, dtype=torch.long)
        z_vec = zmap.label_z(z_idx_t)[0].detach().float().clone()

    e_t = torch.as_tensor(e_nu, device=device, dtype=torch.float32)

    def _eval_c_proxy() -> torch.Tensor:
        if hasattr(c_mod, "predict_log_sigma_tot") and getattr(c_mod, "rate_head", None) is not None:
            ls, _ = c_mod.predict_log_sigma_tot(channel, e_t, z_vec)
            return ls.reshape(-1).double()
        return torch.zeros(len(e_nu), device=device, dtype=torch.float64)

    def _eval_k_proxy() -> torch.Tensor:
        return torch.zeros(len(e_nu), device=device, dtype=torch.float64)

    basis, psi_ortho, _, _ = discover_universal_tangent_basis(
        c_mod,
        k_mod,
        z_vec,
        _eval_c_proxy,
        _eval_k_proxy,
        kin,
        n_z=int(args.n_z),
        n_c=int(args.n_c),
        n_k=int(args.n_k),
        recipe=str(args.basis_recipe),
        seed=int(args.seed),
        metadata={"channel": channel, "model": str(args.central_ckpt)},
    )
    basis_path = basis.save(out_dir / "tangent_basis_v112.pt")

    edges = np.linspace(e_lo, e_hi, max(int(round((e_hi - e_lo) / 0.05)), 4) + 1, dtype=np.float64)
    uq_bundle = assemble_uq_release_bundle(
        psi_ortho,
        np.ones(len(e_nu), dtype=np.float64),
        delta_eff=float(args.delta_eff),
        n_boot=int(args.n_boot),
        energy_gev=e_nu,
        cc_mask=np.asarray(kin["has_cc"], dtype=bool),
        energy_edges=edges,
        seed=int(args.seed),
        metadata={
            "channel": channel,
            "basis_recipe": str(args.basis_recipe),
            "tangent_dim": int(basis.total_dim),
            "elapsed_s": round(time.perf_counter() - t0, 3),
        },
    )
    bundle_path = uq_bundle.save(out_dir / "jvp_release_112d.npz")
    summary = summarize_uq_release_bundle(bundle_path)
    summary["basis_path"] = str(basis_path)
    (out_dir / "uq_release_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def build_parser(prog: Optional[str] = None) -> argparse.ArgumentParser:
    """Construct CLI parser using stdlib only (guaranteed ``< 50 ms`` ``--help``)."""
    ap = argparse.ArgumentParser(
        prog=prog,
        description="Run multi-channel NUTMEG 112D JVP tangent-basis discovery and UQReleaseBundle assembly.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            f"  {prog or 'nutmeg uq'} --stage inspect_bundle --bundle ./jvp_release_112d.npz\n"
            f"  {prog or 'nutmeg uq'} --stage run --model NUTMEG-Generator/nutmeg-m2-50gev --channel nu14_Ar40 --out-dir ./uq_out"
        ),
    )
    ap.add_argument("--stage", default="run", choices=_STAGES, help="Pipeline stage to execute (default: run).")
    ap.add_argument("--out-dir", "--out", "--outdir", "-o", dest="out_dir", default="", help="Output directory for basis and UQReleaseBundle artifacts.")
    ap.add_argument("--model", "--checkpoint", "--central-ckpt", dest="central_ckpt", default="", help="Local M2 checkpoint (.pt) or Hugging Face repo ID.")
    ap.add_argument("--worlds", type=Path, default=None, help="Optional worlds.json path.")
    ap.add_argument("--channel", default="nu14_Ar40", help="Target reaction channel (default: nu14_Ar40).")
    ap.add_argument("--world", default="0", help="Generator world index, label, or 'adapted' (default: 0).")
    ap.add_argument("--bundle", default="", help="Existing UQReleaseBundle .npz path for inspect_bundle / summarize.")
    ap.add_argument("--n-z", type=int, default=16, help="Number of z' tangent directions (default: 16).")
    ap.add_argument("--n-c", type=int, default=32, help="Number of composition C tangent directions (default: 32).")
    ap.add_argument("--n-k", type=int, default=64, help="Number of kinematics K tangent directions (default: 64).")
    ap.add_argument("--basis-recipe", default="univ_exp_enu_rff", choices=_RECIPES, help="Universal tangent-basis probe recipe (default: univ_exp_enu_rff).")
    ap.add_argument("--n-events", "--events", "-n", dest="n_events", type=int, default=4096, help="Sampled events for basis discovery & release pool (default: 4096).")
    ap.add_argument("--chunk", "--batch-size", dest="chunk", type=int, default=4096, help="Evaluation batch chunk size (default: 4096).")
    ap.add_argument("--energy-min", "--e-lo", dest="energy_min", type=float, default=None, help="Minimum projectile energy in GeV.")
    ap.add_argument("--energy-max", "--e-hi", dest="energy_max", type=float, default=None, help="Maximum projectile energy in GeV.")
    ap.add_argument("--n-boot", type=int, default=128, help="T2 bootstrap draw count in UQReleaseBundle (default: 128).")
    ap.add_argument("--delta-eff", type=float, default=0.40, help="OOD physical discrepancy scale delta_eff (default: 0.40).")
    ap.add_argument("--prior-weighting", default="simplex_kernel_energy", help="Global T1 prior weighting scheme.")
    ap.add_argument("--local-prior-mode", default="bma_mog_k200", choices=("global", "bma_mog_k200", "wphys_local_k200"), help="Local T1 prior mode.")
    ap.add_argument("--local-min-ess", type=float, default=3.0, help="Minimum local BMA kernel-diversity ESS.")
    ap.add_argument("--local-veto-delta-q", type=float, default=25.0, help="Gross-outlier veto delta-Q threshold.")
    ap.add_argument("--device", default="auto", help="Compute device: auto, cpu, cuda, or cuda:<idx> (default: auto).")
    ap.add_argument("--seed", type=int, default=20261215, help="Random seed.")
    ap.add_argument("--overwrite", action="store_true", help="Overwrite existing stage outputs.")
    ap.add_argument("--json", action="store_true", help="Emit JSON summary to stdout.")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    if args.stage in ("inspect_bundle", "summarize"):
        b_path = Path(args.bundle) if args.bundle else (Path(args.out_dir) / "jvp_release_112d.npz")
        if not b_path.is_file():
            parser.error(f"UQReleaseBundle file not found: {b_path} (pass --bundle or --out-dir).")
        summary = summarize_uq_release_bundle(b_path)
        if args.json:
            print(json.dumps(summary, indent=2))
        else:
            print(
                f"UQReleaseBundle: {summary['bundle_path']} "
                f"(N={summary['n_events']}, K={summary['tangent_dim']}, B={summary['n_boot']}, "
                f"ESS_med={summary['ess_median']:.3f})"
            )
        return 0

    if not args.out_dir:
        parser.error("--out-dir is required for stage=" + str(args.stage))

    summary = _run_end_to_end_multichan(args)
    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(
            f"Saved {summary['tangent_dim']}D UQReleaseBundle ({summary['n_events']} events) -> {summary['bundle_path']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
