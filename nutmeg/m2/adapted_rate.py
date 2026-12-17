"""Unified adapted and off-hull stabilized cross-section evaluation for M2 generators."""
from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

if TYPE_CHECKING:
    from nutmeg.api import Generator


def _get_rate_cache(gen: Generator) -> dict[str, Any]:
    cache = getattr(gen, "_rate_cache", None)
    if cache is None:
        cache = {}
        setattr(gen, "_rate_cache", cache)
    return cache


def _get_base_world_gp_state(gen: Generator, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, float, torch.Tensor] | None:
    """Return cached ``(rep_wids_t, z_worlds, ell, L_ww)`` for Matérn-3/2 GP over non-held-out base worlds."""
    cache = _get_rate_cache(gen)
    key = ("gp_state", str(device))
    if key in cache:
        return cache[key]

    from nutmeg.cli.sample import list_unique_worlds

    worlds = gen.registry.get("worlds", [])
    uniq = list_unique_worlds(gen.registry)
    rep_wids = [
        int(entry["index"])
        for entry in uniq
        if 0 <= int(entry["index"]) < len(worlds) and not bool(worlds[int(entry["index"])].get("held_out", False))
    ]
    if len(rep_wids) < 2:
        cache[key] = None
        return None

    z_dev = next(gen.zmap.parameters()).device
    rep_wids_z = torch.tensor(rep_wids, dtype=torch.long, device=z_dev)
    with torch.no_grad():
        z_w = gen.zmap.label_z(rep_wids_z).detach().to(device=device, dtype=torch.float64)
    rep_wids_t = rep_wids_z.to(device=device)

    n_w = int(z_w.shape[0])
    diff = z_w[:, None, :] - z_w[None, :, :]
    dmat = torch.sqrt((diff * diff).sum(dim=-1).clamp_min(0.0))
    tri_i, tri_j = torch.triu_indices(n_w, n_w, offset=1, device=device)
    dists = dmat[tri_i, tri_j]
    pos = dists[dists > 1e-12]
    med_d = float(torch.median(pos).item()) if pos.numel() > 0 else 1.0
    ell = max(0.35 * med_d, 1e-6)

    r_ww = math.sqrt(3.0) * dmat / ell
    k_ww = (1.0 + r_ww) * torch.exp(-r_ww) + 1e-3 * torch.eye(n_w, dtype=torch.float64, device=device)
    l_ww = torch.linalg.cholesky(0.5 * (k_ww + k_ww.T))

    state = (rep_wids_t, z_w, ell, l_ww)
    cache[key] = state
    return state


def eval_gp_rate_head_log_sigma(
    gen: Generator,
    channel: str,
    e_flat: torch.Tensor,
    z_vec: torch.Tensor,
) -> torch.Tensor:
    """Evaluate hull-stabilized ``log sigma_tot`` via Matérn-3/2 GP over the base worlds' ``RateHeadM2``."""
    if int(e_flat.numel()) == 0:
        return torch.empty((0,), dtype=torch.float64, device=e_flat.device)

    state = _get_base_world_gp_state(gen, e_flat.device)
    if state is None:
        ls_raw, _ = gen.c.predict_log_sigma_tot(channel, e_flat, z_vec)
        return ls_raw.to(dtype=torch.float64)

    rep_wids_t, z_w, ell, l_ww = state
    # Always pass 2-D [W, N_E] energy tensor so N_E == W is never misread as 1-per-world!
    e_2d = e_flat.unsqueeze(0).expand(int(rep_wids_t.numel()), -1)
    y_w, _ = gen.c.predict_log_sigma_tot(channel, e_2d, rep_wids_t)
    y_w = y_w.to(dtype=torch.float64)
    y_mean = y_w.mean(dim=0)
    alpha = torch.cholesky_solve(y_w - y_mean.unsqueeze(0), l_ww)

    dz = z_vec.to(device=e_flat.device, dtype=torch.float64).unsqueeze(0) - z_w
    d_q = torch.sqrt((dz * dz).sum(dim=-1) + 1e-24)
    r_q = math.sqrt(3.0) * d_q / ell
    k_q = (1.0 + r_q) * torch.exp(-r_q)
    return y_mean + k_q @ alpha


def _resolve_blogspline_uq_files(gen: Generator) -> tuple[Path, Path] | None:
    """Locate companion ``uq/world_rates_bnb.npz`` and ``uq/zmap_fisher.npz`` locally or via HF cache."""
    cache = _get_rate_cache(gen)
    if "blogspline_files" in cache:
        return cache["blogspline_files"]

    candidates: list[tuple[Path, Path]] = []
    if gen.checkpoint:
        ckpt_p = Path(gen.checkpoint).expanduser()
        if ckpt_p.exists():
            ckpt_dir = ckpt_p.resolve() if ckpt_p.is_dir() else ckpt_p.resolve().parent
            candidates.append((ckpt_dir / "uq" / "world_rates_bnb.npz", ckpt_dir / "uq" / "zmap_fisher.npz"))
            candidates.append(
                (
                    ckpt_dir.parent / "nutmeg-m2-50gev" / "uq" / "world_rates_bnb.npz",
                    ckpt_dir.parent / "nutmeg-m2-50gev" / "uq" / "zmap_fisher.npz",
                )
            )

    for wr_p, zf_p in candidates:
        if wr_p.is_file() and zf_p.is_file():
            res = (wr_p, zf_p)
            cache["blogspline_files"] = res
            return res

    meta = gen.adapted_meta if isinstance(gen.adapted_meta, Mapping) else {}
    base_model = str(meta.get("base_model") or "").strip()
    if base_model:
        from nutmeg.cli.hf import _configure_hf_proxy_defaults, is_hf_repo_id

        if is_hf_repo_id(base_model):
            _configure_hf_proxy_defaults()
            try:
                from huggingface_hub import hf_hub_download

                wr_p = Path(hf_hub_download(repo_id=base_model, filename="uq/world_rates_bnb.npz"))
                zf_p = Path(hf_hub_download(repo_id=base_model, filename="uq/zmap_fisher.npz"))
                if wr_p.is_file() and zf_p.is_file():
                    res = (wr_p, zf_p)
                    cache["blogspline_files"] = res
                    return res
            except Exception:
                pass
        else:
            base_dir = Path(base_model).expanduser()
            if base_dir.is_file():
                base_dir = base_dir.parent
            wr_p = base_dir / "uq" / "world_rates_bnb.npz"
            zf_p = base_dir / "uq" / "zmap_fisher.npz"
            if wr_p.is_file() and zf_p.is_file():
                res = (wr_p, zf_p)
                cache["blogspline_files"] = res
                return res

    cache["blogspline_files"] = None
    return None


def _get_blogspline_torch_bundle(gen: Generator, device: torch.device) -> dict[str, Any] | None:
    """Build and cache PyTorch tensors for ``BLogSplineRateModel`` anchored to base UQ bundles."""
    meta = gen.adapted_meta if isinstance(gen.adapted_meta, Mapping) else {}
    theta_raw = meta.get("theta_rate")
    n_knots = int(meta.get("rate_knots_adapt", len(theta_raw) if theta_raw is not None else 5))

    cache = _get_rate_cache(gen)
    key = ("blogspline_bundle", str(device), n_knots)
    if key in cache:
        return cache[key]

    files = _resolve_blogspline_uq_files(gen)
    if files is None:
        cache[key] = None
        return None
    wr_path, zf_path = files

    from nutmeg.uq.priors import whiten_zmap_embeddings_by_fisher
    from nutmeg.uq.rate_flux import BLogSplineRateModel

    with np.load(zf_path, allow_pickle=True) as fb:
        fb_labels = [str(x) for x in fb["labels"]]
        z_worlds = np.asarray(fb["Z_worlds"], dtype=np.float64)
        ch_list = [str(x) for x in fb["channels"]]
        if "nu14_Ar40" not in ch_list:
            cache[key] = None
            return None
        f_ar40 = np.asarray(fb["F_total"][ch_list.index("nu14_Ar40")], dtype=np.float64)

    z_wh_ar40, w_wh, _ = whiten_zmap_embeddings_by_fisher(z_worlds, [f_ar40], channel_weights=[1.0])

    with np.load(wr_path, allow_pickle=True) as wr:
        perm: np.ndarray | None = None
        if "labels" in wr.files:
            wr_labels = [str(x) for x in wr["labels"]]
            if wr_labels != fb_labels:
                if set(wr_labels) == set(fb_labels) and len(wr_labels) == len(fb_labels):
                    idx_map = {lbl: idx for idx, lbl in enumerate(wr_labels)}
                    perm = np.array([idx_map[lbl] for lbl in fb_labels], dtype=np.int64)
                else:
                    raise ValueError("World labels mismatch between zmap_fisher.npz and world_rates_bnb.npz")

        def _pick(keys: tuple[str, ...], *, apply_perm: bool = False, required: bool = True) -> np.ndarray | None:
            for k in keys:
                if k in wr.files:
                    arr = np.asarray(wr[k], dtype=np.float64)
                    if apply_perm and perm is not None:
                        arr = arr[perm]
                    return arr
            if required:
                raise KeyError(f"None of {keys} found in {wr_path}")
            return None

        e_grid = _pick(("e_bnb_mid_gev", "e_grid_gev", "bnb_e_mid"), apply_perm=False, required=True)
        assert e_grid is not None
        log_sigma = _pick(
            (
                "log_sigma_worlds_1e38",
                "log_sigma_worlds_bnb_grid_1e38",
                "log_sigma_tot_bnb_grid_1e38",
                "log_sigma_tot_1e38",
                "log_sigma_eff_worlds_1e38",
            ),
            apply_perm=True,
            required=False,
        )
        if log_sigma is None:
            sigma_lin = _pick(
                (
                    "sigma_worlds_1e38",
                    "sigma_tot_worlds_bnb_grid_1e38",
                    "sigma_tot_worlds_1e38",
                    "sigma_tot_bnb_02_90_1e38",
                    "sigma_tot_bnb_grid_1e38",
                    "sigma_tot_eff_bnb_grid_1e38",
                    "sigma_tot_eff_worlds_1e38",
                    "sigma_tot_1e38",
                ),
                apply_perm=True,
                required=True,
            )
            assert sigma_lin is not None
            log_sigma = np.log(np.maximum(sigma_lin, 1e-30))
        log_2mt_ps = _pick(
            ("log_2mt_ps_worlds", "log_2mt_ps_ema_bnb_grid", "log_2mt_ps_bnb_grid"),
            apply_perm=True,
            required=True,
        )
        assert log_2mt_ps is not None
        tail_frac = _pick(("sub02_tail_frac_worlds", "sub02_tail_frac"), apply_perm=True, required=False)

    rm = BLogSplineRateModel(
        e_grid_gev=e_grid,
        z_worlds_white=z_wh_ar40,
        log_sigma_worlds_1e38=log_sigma,
        log_2mt_ps_worlds=log_2mt_ps,
        n_knots=n_knots,
        kernel_kind="matern32",
        sub02_tail_frac_worlds=tail_frac,
        e_lo_gev=float(gen.e_lo),
    )

    bundle = {
        "log_e_grid_t": torch.log(torch.as_tensor(rm.e_grid_gev, dtype=torch.float64, device=device)),
        "z_worlds_wh_t": torch.as_tensor(rm.z_worlds_white, dtype=torch.float64, device=device),
        "w_wh_t": torch.as_tensor(w_wh, dtype=torch.float64, device=device),
        "delta_mean_t": torch.as_tensor(rm._delta_mean, dtype=torch.float64, device=device),
        "c_coef_t": torch.as_tensor(rm._c_coef, dtype=torch.float64, device=device),
        "basis_t": torch.as_tensor(rm.basis_matrix, dtype=torch.float64, device=device),
        "kernel_ell": float(rm.kernel_ell),
    }
    cache[key] = bundle
    return bundle


def _interp_log_e_torch(log_e_q: torch.Tensor, log_e_grid: torch.Tensor, y_grid: torch.Tensor) -> torch.Tensor:
    """Differentiable 1-D clamped linear interpolation in ``log(E)``."""
    x = log_e_q.clamp(log_e_grid[0], log_e_grid[-1])
    hi = torch.searchsorted(log_e_grid, x, right=False).clamp(1, int(log_e_grid.numel()) - 1)
    lo = hi - 1
    x0 = log_e_grid[lo]
    x1 = log_e_grid[hi]
    t = (x - x0) / (x1 - x0).clamp_min(1e-12)
    return y_grid[lo] + t * (y_grid[hi] - y_grid[lo])


def _eval_log_spline_basis_torch(
    gen: Generator,
    e_flat: torch.Tensor,
    *,
    n_knots: int,
    e_lo: float,
    e_hi: float,
) -> torch.Tensor:
    """Evaluate ``LogSplineRateShift`` basis on ``e_flat`` preserving autograd wrt ``e_flat``."""
    n_e = int(e_flat.numel())
    if n_knots <= 0:
        return torch.zeros((n_e, 0), dtype=torch.float64, device=e_flat.device)
    if n_knots == 1:
        return torch.ones((n_e, 1), dtype=torch.float64, device=e_flat.device)

    cache = _get_rate_cache(gen)
    s_key = ("log_spline", int(n_knots), round(float(e_lo), 9), round(float(e_hi), 9))
    spline = cache.get(s_key)
    if spline is None:
        from nutmeg.uq.rate_flux import LogSplineRateShift

        spline = LogSplineRateShift(
            e_lo_gev=float(e_lo),
            e_hi_gev=float(e_hi),
            n_knots=int(n_knots),
            allow_high_e_beyond_9_gev=(float(e_hi) > 9.0 + 1e-9),
        )
        cache[s_key] = spline

    if not e_flat.requires_grad:
        e_np = np.clip(e_flat.detach().cpu().double().numpy(), spline.e_lo_gev, spline.e_hi_gev)
        return torch.as_tensor(spline.eval_basis(e_np), dtype=torch.float64, device=e_flat.device)

    from nutmeg.m2.models.rate_head import _eval_clamped_bspline_torch

    deg = int(spline._degree)
    n_int = int(n_knots) - deg - 1
    interior = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)[1:-1] if n_int > 0 else np.empty(0, dtype=np.float64)
    knots_list = tuple(float(v) for v in np.concatenate([np.zeros(deg + 1), interior, np.ones(deg + 1)]).tolist())
    u = ((torch.log(e_flat.double().clamp_min(1e-12)) - spline.log_e_lo) / spline.log_e_span).clamp(0.0, 1.0)
    s_u = _eval_clamped_bspline_torch(u, knots_list, int(n_knots), deg)
    m_perp_t = torch.as_tensor(spline._m_perp, dtype=torch.float64, device=e_flat.device)
    b_perp = s_u @ m_perp_t
    return torch.cat([torch.ones((n_e, 1), dtype=torch.float64, device=e_flat.device), b_perp], dim=1)


def eval_adapted_log_sigma(
    gen: Generator,
    channel: str,
    e_flat: torch.Tensor,
    z_vec: torch.Tensor,
) -> torch.Tensor:
    """Evaluate adapted ``log sigma_tot`` honoring ``adapted_meta['theta_rate']`` and rate model."""
    if int(e_flat.numel()) == 0:
        return torch.empty((0,), dtype=torch.float64, device=e_flat.device)

    meta = gen.adapted_meta
    if not isinstance(meta, Mapping) or meta.get("theta_rate") is None:
        raise ValueError("Adapted rate evaluation requested, but generator has no adapted_meta['theta_rate'].")

    theta_t = torch.as_tensor(meta["theta_rate"], dtype=torch.float64, device=e_flat.device).reshape(-1)
    is_blogspline = (str(meta.get("rate_basis", "")).lower() != "log_spline") and (
        str(meta.get("campaign", "")) == "joint_full2609_2402"
        or str(meta.get("rate_model", "")).lower().startswith("blogspline")
    )

    if is_blogspline:
        bs = _get_blogspline_torch_bundle(gen, e_flat.device)
        if bs is not None and int(bs["basis_t"].shape[1]) == int(theta_t.numel()) and "nu14_Ar40" in gen.channels:
            z_wh = z_vec.to(device=e_flat.device, dtype=torch.float64) @ bs["w_wh_t"].T
            dz = z_wh.unsqueeze(0) - bs["z_worlds_wh_t"]
            d_q = torch.sqrt((dz * dz).sum(dim=-1) + 1e-24)
            r_q = math.sqrt(3.0) * d_q / bs["kernel_ell"]
            k_q = (1.0 + r_q) * torch.exp(-r_q)
            ell0_b = bs["delta_mean_t"] + k_q @ bs["c_coef_t"]
            delta_grid = ell0_b + bs["basis_t"] @ theta_t
            delta_q = _interp_log_e_torch(torch.log(e_flat.double().clamp_min(1e-12)), bs["log_e_grid_t"], delta_grid)
            l2mt_ar40, _ = gen.c.predict_log_sigma_tot("nu14_Ar40", e_flat, z_vec, use_rate_head=False)
            log_sig_ar40 = l2mt_ar40.to(dtype=torch.float64) + delta_q
            if channel == "nu14_Ar40":
                return log_sig_ar40
            gp_ch = eval_gp_rate_head_log_sigma(gen, channel, e_flat, z_vec)
            gp_ar40 = eval_gp_rate_head_log_sigma(gen, "nu14_Ar40", e_flat, z_vec)
            return log_sig_ar40 + (gp_ch - gp_ar40)

        cache = _get_rate_cache(gen)
        if not cache.get("warned_blogspline_fallback"):
            cache["warned_blogspline_fallback"] = True
            warnings.warn(
                "Could not locate uq/world_rates_bnb.npz and uq/zmap_fisher.npz for BLogSplineRateModel; "
                "falling back to self-contained GP RateHeadM2 + LogSplineRateShift(theta_rate) approximation.",
                RuntimeWarning,
                stacklevel=3,
            )

    rate_e_lo = float(meta.get("rate_e_lo", 0.13 if is_blogspline else gen.e_lo))
    rate_e_hi = float(meta.get("rate_e_hi", 9.975 if is_blogspline else gen.e_hi))
    b_mat = _eval_log_spline_basis_torch(
        gen,
        e_flat,
        n_knots=int(theta_t.numel()),
        e_lo=rate_e_lo,
        e_hi=rate_e_hi,
    )
    delta_rate = b_mat @ theta_t if int(theta_t.numel()) > 0 else torch.zeros_like(e_flat, dtype=torch.float64)
    return eval_gp_rate_head_log_sigma(gen, channel, e_flat, z_vec) + delta_rate
