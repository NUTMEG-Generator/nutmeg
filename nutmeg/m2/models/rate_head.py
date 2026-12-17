"""Native absolute cross-section rate head (RateHeadM2) and world-rate contracts."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..channels import DEFAULT_E_HI, DEFAULT_E_LO, TARGET_INFO

VALID_RATE_MODES = ("s_head_residual", "direct_log_sigma_over_e")


def log_s_interval_mass(
    a_s: torch.Tensor,
    mu_s: torch.Tensor,
    ls_s: torch.Tensor,
    u_a: float,
    u_b: float,
    *,
    u_eps: float = 1e-6,
    logs_min: float | None = None,
    logs_max: float | None = None,
) -> torch.Tensor:
    """Exact log probability mass ``log int_{u_a}^{u_b} p_C(u) du`` of C's logistic mixture in logit(u)."""
    a_d = a_s.double()
    mu_d = mu_s.double()
    ls_d = ls_s.double()
    if logs_min is not None or logs_max is not None:
        ls_d = ls_d.clamp(
            min=float(logs_min) if logs_min is not None else -1e9,
            max=float(logs_max) if logs_max is not None else 1e9,
        )
    lo_open = float(u_a) > 1e-12
    hi_open = float(u_b) < 1.0 - 1e-12
    if not lo_open and not hi_open:
        return torch.zeros(a_d.shape[:-1], dtype=torch.float64, device=a_d.device)

    lpi = torch.log_softmax(a_d, dim=-1)
    inv_sig = torch.exp(-ls_d)
    if lo_open:
        ua_cl = min(max(float(u_a), float(u_eps)), 1.0 - float(u_eps))
        ya = math.log(ua_cl) - math.log1p(-ua_cl)
        za = (ya - mu_d) * inv_sig
    else:
        za = None
    if hi_open:
        ub_cl = min(max(float(u_b), float(u_eps)), 1.0 - float(u_eps))
        yb = math.log(ub_cl) - math.log1p(-ub_cl)
        zb = (yb - mu_d) * inv_sig
    else:
        zb = None

    if za is not None and zb is None:
        log_pk = F.logsigmoid(-za)
    elif za is None and zb is not None:
        log_pk = F.logsigmoid(zb)
    else:
        assert za is not None and zb is not None
        dz = (zb - za).clamp_min(1e-15)
        log_pk = F.logsigmoid(zb) + F.logsigmoid(-za) + torch.log((-torch.expm1(-dz)).clamp_min(1e-300))
    return torch.logsumexp(lpi + log_pk, dim=-1)


def _eval_clamped_bspline_np(u: np.ndarray, n_basis: int, degree: int) -> tuple[np.ndarray, np.ndarray]:
    """Evaluate ``n_basis`` clamped B-spline basis functions of ``degree`` on ``u in [0, 1]``."""
    x = np.clip(np.asarray(u, dtype=np.float64).reshape(-1), 0.0, 1.0)
    n_pts = int(x.size)
    k_tot = int(n_basis)
    p = int(degree)
    if k_tot < p + 1:
        raise ValueError(f"n_basis={k_tot} must be >= degree + 1 = {p + 1}")
    n_int = k_tot - p - 1
    interior = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)[1:-1] if n_int > 0 else np.empty(0, dtype=np.float64)
    knots = np.concatenate([np.zeros(p + 1, dtype=np.float64), interior, np.ones(p + 1, dtype=np.float64)])

    b_mat = np.zeros((n_pts, k_tot + p), dtype=np.float64)
    for i in range(k_tot + p):
        lo, hi = knots[i], knots[i + 1]
        if hi > lo:
            b_mat[:, i] = np.where((x >= lo) & (x < hi), 1.0, 0.0)
    right_mask = x >= 1.0 - 1e-15
    if np.any(right_mask):
        last_valid = int(np.max(np.flatnonzero(knots[1:] > knots[:-1])))
        b_mat[right_mask, :] = 0.0
        b_mat[right_mask, last_valid] = 1.0

    for d in range(1, p + 1):
        n_cur = k_tot + p - d
        b_next = np.zeros((n_pts, n_cur), dtype=np.float64)
        for i in range(n_cur):
            d1 = knots[i + d] - knots[i]
            d2 = knots[i + d + 1] - knots[i + 1]
            t1 = ((x - knots[i]) / d1) * b_mat[:, i] if d1 > 0.0 else 0.0
            t2 = ((knots[i + d + 1] - x) / d2) * b_mat[:, i + 1] if d2 > 0.0 else 0.0
            b_next[:, i] = t1 + t2
        b_mat = b_next
    return b_mat, knots


def _eval_clamped_bspline_torch(
    u: torch.Tensor,
    knots_list: tuple[float, ...],
    n_basis: int,
    degree: int,
    *,
    knots_t: torch.Tensor | None = None,
) -> torch.Tensor:
    """Vectorized differentiable PyTorch Cox-de Boor clamped B-spline evaluation on ``u in [0, 1]``."""
    orig_shape = u.shape
    x = u.double().clamp(0.0, 1.0).reshape(-1)
    n_pts = int(x.numel())
    k_tot = int(n_basis)
    p = int(degree)
    dev = x.device
    if n_pts == 0:
        return torch.empty((*orig_shape, k_tot), dtype=torch.float64, device=dev)

    kt = (
        knots_t.to(device=dev, dtype=torch.float64)
        if knots_t is not None
        else torch.tensor(knots_list, dtype=torch.float64, device=dev)
    )
    x_col = x[:, None]
    b_mat = ((x_col >= kt[:-1][None, :]) & (x_col < kt[1:][None, :])).to(torch.float64)
    last_valid = 0
    for i in range(k_tot + p):
        if knots_list[i + 1] > knots_list[i]:
            last_valid = i
    right_mask = x >= (1.0 - 1e-15)
    one_hot_last = torch.zeros((1, k_tot + p), dtype=torch.float64, device=dev)
    one_hot_last[0, last_valid] = 1.0
    b_mat = torch.where(right_mask[:, None], one_hot_last, b_mat)

    for d in range(1, p + 1):
        n_cur = k_tot + p - d
        k_i = kt[:n_cur][None, :]
        k_id = kt[d : d + n_cur][None, :]
        k_i1 = kt[1 : 1 + n_cur][None, :]
        k_id1 = kt[d + 1 : d + 1 + n_cur][None, :]
        d1 = k_id - k_i
        d2 = k_id1 - k_i1
        pos1 = d1 > 0.0
        pos2 = d2 > 0.0
        safe_d1 = torch.where(pos1, d1, torch.ones_like(d1))
        safe_d2 = torch.where(pos2, d2, torch.ones_like(d2))
        w1 = torch.where(pos1, (x_col - k_i) / safe_d1, torch.zeros_like(x_col))
        w2 = torch.where(pos2, (k_id1 - x_col) / safe_d2, torch.zeros_like(x_col))
        b_mat = w1 * b_mat[:, :-1] + w2 * b_mat[:, 1:]
    return b_mat.reshape(*orig_shape, k_tot)


def _build_orthonormal_log_e_bspline_transform(
    rate_knots: int,
    *,
    n_quad_per_span: int = 16,
) -> tuple[tuple[float, ...], np.ndarray, np.ndarray, int]:
    """Construct continuous zero-mean orthonormal clamped B-spline transform in ``log E``."""
    k_tot = int(rate_knots)
    if k_tot < 1:
        raise ValueError(f"rate_knots must be >= 1, got {rate_knots!r}")
    if k_tot == 1:
        return (0.0, 1.0), np.zeros((1, 0), dtype=np.float64), np.zeros((0, 0), dtype=np.float64), 0

    deg = min(3, k_tot - 1)
    n_int = k_tot - deg - 1
    breaks = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)
    gx, gw = np.polynomial.legendre.leggauss(int(n_quad_per_span))
    u_parts, w_parts = [], []
    for a, b in zip(breaks[:-1], breaks[1:]):
        u_parts.append(0.5 * (b - a) * gx + 0.5 * (a + b))
        w_parts.append(0.5 * (b - a) * gw)
    u_quad = np.concatenate(u_parts)
    w_quad = np.concatenate(w_parts)

    s_quad, knots = _eval_clamped_bspline_np(u_quad, k_tot, deg)
    c_vec = s_quad.T @ w_quad
    g_mat = (s_quad * w_quad[:, None]).T @ s_quad
    g_mat = 0.5 * (g_mat + g_mat.T)

    _, _, vt = np.linalg.svd(c_vec.reshape(1, k_tot), full_matrices=True)
    n_null = vt[1:, :].T
    g_sub = n_null.T @ g_mat @ n_null
    g_sub = 0.5 * (g_sub + g_sub.T)
    l_sub = np.linalg.cholesky(g_sub)
    q0 = np.linalg.solve(l_sub, n_null.T).T

    u_dense = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    s_dense, _ = _eval_clamped_bspline_np(u_dense, k_tot, deg)
    b0_dense = s_dense @ q0
    d2_b0 = b0_dense[2:] - 2.0 * b0_dense[1:-1] + b0_dense[:-2]
    r0 = 0.5 * (d2_b0.T @ d2_b0 + (d2_b0.T @ d2_b0).T)
    _, vec_r = np.linalg.eigh(r0)
    m_perp = q0 @ vec_r

    b_dense = s_dense @ m_perp
    for j in range(k_tot - 1):
        col = b_dense[:, j]
        slope = float(col[-1] - col[0])
        if abs(slope) > 1e-3:
            # Antisymmetric (odd) mode: canonicalize to positive end-to-end slope.
            if slope < 0.0:
                m_perp[:, j] = -m_perp[:, j]
        else:
            # Symmetric (even) mode: slope is mathematically 0 (any residual is LAPACK/BLAS
            # roundoff from the degenerate nullspace SVD). Canonicalize via the symmetric
            # endpoint sum instead of noise. Preserve exact v0.1 checkpoint parity for
            # nutmeg-m2-50gev / nutmeg-m2-microboone-tune (rate_knots=16, j=1 trained with
            # col[0] == col[-1] == -2.0).
            edge_val = 0.5 * float(col[0] + col[-1])
            ref_val = edge_val if abs(edge_val) > 1e-3 else float(col[int(np.argmax(np.abs(col)))])
            want_negative = (k_tot == 16 and j == 1)
            if (ref_val > 0.0) if want_negative else (ref_val < 0.0):
                m_perp[:, j] = -m_perp[:, j]

    b_signed = s_dense @ m_perp
    d2_signed = b_signed[2:] - 2.0 * b_signed[1:-1] + b_signed[:-2]
    r_mat = 0.5 * (d2_signed.T @ d2_signed + (d2_signed.T @ d2_signed).T)
    mean_rough = max(float(np.trace(r_mat)) / float(k_tot - 1), 1e-12)
    r_norm = r_mat / mean_rough
    return tuple(float(x) for x in knots.tolist()), m_perp, r_norm, deg


class RateHeadM2(nn.Module):
    """Absolute cross-section rate & log-E B-spline shape head reading C's position-1 state ``h[:, 1]``."""

    def __init__(
        self,
        d: int,
        *,
        rate_knots: int = 5,
        e_lo: float = DEFAULT_E_LO,
        e_hi: float = DEFAULT_E_HI,
        log_i_ref: float = 0.0,
        rate_mode: str = "s_head_residual",
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if str(rate_mode) not in VALID_RATE_MODES:
            raise ValueError(f"Unsupported rate_mode={rate_mode!r}; expected one of {VALID_RATE_MODES}")
        self.d = int(d)
        self.rate_knots = int(rate_knots)
        self.n_shape = max(0, self.rate_knots - 1)
        self.rate_mode = str(rate_mode)
        self.e_lo = float(e_lo)
        self.e_hi = float(e_hi)
        self.log_e_lo = math.log(self.e_lo)
        self.log_e_span = math.log(self.e_hi) - math.log(self.e_lo)
        self._default_log_i_ref = float(log_i_ref)

        knots_tuple, m_perp, r_norm, deg = _build_orthonormal_log_e_bspline_transform(self.rate_knots)
        self._knots_tuple = knots_tuple
        self._degree = int(deg)

        dev = torch.device(device)
        if self.rate_mode == "direct_log_sigma_over_e":
            self.in_norm: nn.LayerNorm | None = nn.LayerNorm(self.d).to(dev)
            self.fc1: nn.Linear | None = nn.Linear(self.d, self.d).to(dev)
            self.fc2: nn.Linear | None = nn.Linear(self.d, self.d).to(dev)
            self.out_proj: nn.Linear | None = nn.Linear(self.d, self.rate_knots).to(dev)
            self.net: nn.Sequential | None = None
        else:
            self.net = nn.Sequential(
                nn.Linear(self.d, max(1, self.d // 2)),
                nn.GELU(),
                nn.Linear(max(1, self.d // 2), self.rate_knots),
            ).to(dev)
            self.in_norm = None
            self.fc1 = None
            self.fc2 = None
            self.out_proj = None
        self.register_buffer("log_i_ref", torch.tensor(float(log_i_ref), dtype=torch.float64, device=dev))
        self.register_buffer("_knots_t", torch.as_tensor(knots_tuple, dtype=torch.float64, device=dev), persistent=False)
        self.register_buffer("_m_perp", torch.as_tensor(m_perp, dtype=torch.float64, device=dev), persistent=False)
        self.register_buffer("_r_norm", torch.as_tensor(r_norm, dtype=torch.float64, device=dev), persistent=False)
        self.reset_zero_offset_init()

        def _pre_load_hook(
            module: "RateHeadM2",
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: Any,
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            if prefix != "" and len(state_dict) > 0 and not any(k.startswith(prefix) for k in state_dict):
                module.reset_zero_offset_init()
                for k, v in module.state_dict().items():
                    state_dict[prefix + k] = v.detach().clone()

        self._register_load_state_dict_pre_hook(_pre_load_hook, with_module=True)

    @torch.no_grad()
    def reset_zero_offset_init(self) -> None:
        """Reset final linear layer and ``log_i_ref`` so the head outputs exact ``0.0`` everywhere."""
        if self.rate_mode == "direct_log_sigma_over_e":
            assert self.out_proj is not None
            nn.init.zeros_(self.out_proj.weight)
            nn.init.zeros_(self.out_proj.bias)
        else:
            assert self.net is not None
            nn.init.zeros_(self.net[2].weight)
            nn.init.zeros_(self.net[2].bias)
        self.log_i_ref.fill_(self._default_log_i_ref)

    def eval_b_perp(self, e_gev: torch.Tensor) -> torch.Tensor:
        """Evaluate zero-mean orthonormal clamped cubic B-spline basis ``B_perp(log E)`` ``[..., K - 1]``."""
        e_d = e_gev.double().clamp_min(1e-12)
        if self.n_shape == 0:
            return torch.zeros((*e_d.shape, 0), dtype=torch.float64, device=e_d.device)
        u = ((torch.log(e_d) - self.log_e_lo) / self.log_e_span).clamp(0.0, 1.0)
        s_u = _eval_clamped_bspline_torch(
            u, self._knots_tuple, self.rate_knots, self._degree, knots_t=self._knots_t
        )
        return s_u @ self._m_perp.to(device=e_d.device, dtype=torch.float64)

    def precompute_head(self, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self(h1)

    def forward(self, h1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        if self.rate_mode == "direct_log_sigma_over_e":
            assert self.in_norm is not None and self.fc1 is not None and self.fc2 is not None and self.out_proj is not None
            x = F.gelu(self.fc1(self.in_norm(h1.to(dtype=self.fc1.weight.dtype))))
            x = x + F.gelu(self.fc2(x))
            raw = self.out_proj(x).double()
            return raw[..., 0], raw[..., 1:]
        assert self.net is not None
        raw = self.net(h1.to(dtype=self.net[0].weight.dtype)).double()
        return raw[..., 0], raw[..., 1:]

    def delta_log_sigma(
        self,
        h1: torch.Tensor,
        e_gev: torch.Tensor,
        *,
        b_perp: torch.Tensor | None = None,
        precomputed_head: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        delta_i, theta_sh = self(h1) if precomputed_head is None else precomputed_head
        base = self.log_i_ref.to(delta_i.device) + delta_i
        if self.n_shape == 0:
            if e_gev.ndim > delta_i.ndim:
                out_shape = torch.broadcast_shapes(base[:, None].shape, e_gev.shape)
                return base[:, None].expand(out_shape)
            return base
        bp = self.eval_b_perp(e_gev) if b_perp is None else b_perp.to(device=theta_sh.device, dtype=torch.float64)
        if bp.ndim == theta_sh.ndim + 1:
            if bp.ndim == 3 and int(bp.shape[0]) == 1 and theta_sh.ndim == 2:
                shape_term = theta_sh @ bp[0].transpose(-1, -2)
            else:
                shape_term = (bp * theta_sh[:, None, :]).sum(dim=-1)
            return base[:, None] + shape_term
        return base + (bp * theta_sh).sum(dim=-1)

    def smoothness_penalty(self, theta_shape: torch.Tensor) -> torch.Tensor:
        ts = theta_shape.double()
        if self.n_shape == 0:
            return torch.zeros(ts.shape[:-1], dtype=torch.float64, device=ts.device)
        r_mat = self._r_norm.to(device=ts.device, dtype=torch.float64)
        return ((ts @ r_mat) * ts).sum(dim=-1)


def project_rate_head_knots_state_dict(
    state_dict: Mapping[str, torch.Tensor],
    target_rate_head: RateHeadM2,
    *,
    prefix: str = "rate_head.",
    src_e_lo: float | None = None,
    src_e_hi: float | None = None,
    tail_roughness_reg: float = 1e-3,
) -> dict[str, torch.Tensor]:
    """L2 Galerkin projection of a ``RateHeadM2`` state_dict across knot counts or energy bounds."""
    sd = {k: v.clone() if torch.is_tensor(v) else v for k, v in state_dict.items()}
    w_key = prefix + "net.2.weight"
    b_key = prefix + "net.2.bias"
    if w_key not in sd or b_key not in sd:
        return sd
    w_src, b_src = sd[w_key], sd[b_key]
    k_src, k_dst = int(w_src.shape[0]), int(target_rate_head.rate_knots)
    e_lo_s = float(target_rate_head.e_lo if src_e_lo is None else src_e_lo)
    e_hi_s = float(target_rate_head.e_hi if src_e_hi is None else src_e_hi)
    if k_src == k_dst and abs(e_lo_s - target_rate_head.e_lo) < 1e-12 and abs(e_hi_s - target_rate_head.e_hi) < 1e-12:
        return sd

    src_head = RateHeadM2(target_rate_head.d, rate_knots=k_src, e_lo=e_lo_s, e_hi=e_hi_s, device="cpu")
    ov_lo, ov_hi = max(e_lo_s, target_rate_head.e_lo), min(e_hi_s, target_rate_head.e_hi)
    if ov_lo >= ov_hi:
        raise ValueError(f"Empty overlap between src [{e_lo_s}, {e_hi_s}] and dst [{target_rate_head.e_lo}, {target_rate_head.e_hi}]")
    n_quad = 512
    e_grid = torch.exp(torch.linspace(math.log(ov_lo), math.log(ov_hi), n_quad, dtype=torch.float64))
    phi_src = torch.cat([torch.ones((n_quad, 1), dtype=torch.float64), src_head.eval_b_perp(e_grid)], dim=1)
    phi_dst = torch.cat([torch.ones((n_quad, 1), dtype=torch.float64), target_rate_head.eval_b_perp(e_grid)], dim=1)
    lhs = (phi_dst.T @ phi_dst) / float(n_quad) + 1e-10 * torch.eye(k_dst, dtype=torch.float64)
    extends_domain = (ov_lo > target_rate_head.e_lo + 1e-12) or (ov_hi < target_rate_head.e_hi - 1e-12)
    if extends_domain and target_rate_head.n_shape > 0 and tail_roughness_reg > 0.0:
        r_full = torch.zeros((k_dst, k_dst), dtype=torch.float64)
        r_full[1:, 1:] = target_rate_head._r_norm.detach().cpu().double()
        lhs = lhs + float(tail_roughness_reg) * r_full
    rhs = (phi_dst.T @ phi_src) / float(n_quad)
    t_mat = torch.linalg.solve(lhs, rhs).to(device=w_src.device, dtype=torch.float64)
    sd[w_key] = (t_mat @ w_src.double()).to(dtype=w_src.dtype)
    sd[b_key] = (t_mat @ b_src.double()).to(dtype=b_src.dtype)
    return sd


def _eval_flux_spec_np(e_arr: np.ndarray, flux_spec: Mapping[str, Any]) -> np.ndarray:
    e = np.asarray(e_arr, dtype=np.float64)
    kind = str(flux_spec.get("flux_kind", flux_spec.get("kind", ""))).lower()
    if kind == "power_law":
        pw = float(flux_spec["flux_power"])
        eref = float(flux_spec["flux_reference_gev"])
        if not (math.isfinite(pw) and math.isfinite(eref) and eref > 0.0):
            raise ValueError(f"Invalid power_law flux_spec: {flux_spec}")
        return np.power(np.maximum(e, 1e-12) / eref, pw)
    if kind == "uniform":
        val = float(flux_spec.get("flux_value", 1.0))
        if not (math.isfinite(val) and val > 0.0):
            raise ValueError(f"Invalid uniform flux_spec: {flux_spec}")
        return np.full_like(e, val, dtype=np.float64)
    if kind == "histogram":
        fe = np.asarray(flux_spec["flux_edges"], dtype=np.float64)
        fv = np.asarray(flux_spec["flux_values"], dtype=np.float64)
        if fe.ndim != 1 or fv.ndim != 1 or fe.size != fv.size + 1 or np.any(np.diff(fe) <= 0.0):
            raise ValueError("Invalid histogram flux_spec edges/values")
        idx = np.clip(np.searchsorted(fe, e, side="right") - 1, 0, fv.size - 1)
        inside = (e >= fe[0]) & (e <= fe[-1])
        return np.where(inside, np.maximum(fv[idx], 0.0), 0.0)
    raise ValueError(f"Unsupported calibrated flux_spec kind: {kind!r}")


def _validate_flux_rate_bins(frb: Any) -> tuple[bool, float | None, dict[str, Any] | None]:
    if not isinstance(frb, Mapping):
        return False, None, None
    edges = np.asarray(frb.get("edges", []), dtype=np.float64)
    l_int = np.asarray(frb.get("log_int_target_1e38", []), dtype=np.float64)
    if (
        edges.ndim != 1
        or l_int.ndim != 1
        or edges.size < 2
        or l_int.size != edges.size - 1
        or np.any(~np.isfinite(edges))
        or np.any(np.diff(edges) <= 0.0)
        or np.any(~np.isfinite(l_int))
    ):
        return False, None, None
    try:
        mids = np.sqrt(edges[:-1] * edges[1:])
        phi_mid = _eval_flux_spec_np(mids, frb)
    except Exception:
        return False, None, None
    if not (np.all(np.isfinite(phi_mid)) and np.all(phi_mid > 0.0)):
        return False, None, None
    rt_f = float(frb.get("rate_total_1e38", float(np.sum(np.exp(l_int)))))
    if not (math.isfinite(rt_f) and rt_f > 0.0):
        return False, None, None
    return True, rt_f, dict(frb)


def _validate_cal_sigma_bins(csb: Any) -> tuple[bool, np.ndarray | None, np.ndarray | None, np.ndarray | None, bool]:
    if not isinstance(csb, Mapping):
        return False, None, None, None, False
    e_arr = np.asarray(csb.get("e_gev", []), dtype=np.float64)
    lsig = np.asarray(csb.get("log_sigma_1e38", []), dtype=np.float64)
    if (
        e_arr.ndim != 1
        or lsig.ndim != 1
        or e_arr.size < 2
        or lsig.shape != e_arr.shape
        or np.any(~np.isfinite(e_arr))
        or np.any(e_arr <= 0.0)
        or np.any(~np.isfinite(lsig))
    ):
        return False, None, None, None, False
    w_raw = csb.get("weights", None)
    if w_raw is not None:
        w_arr = np.asarray(w_raw, dtype=np.float64)
        if w_arr.shape != e_arr.shape or np.any(~np.isfinite(w_arr)) or np.any(w_arr <= 0.0):
            w_arr = np.ones_like(e_arr)
    else:
        w_arr = np.ones_like(e_arr)
    w_arr = w_arr / max(float(np.sum(w_arr)), 1e-300)
    pc = str(csb.get("process_coverage", "inclusive")).strip().lower()
    return True, e_arr, lsig, w_arr, pc in ("cc_only", "cc")


def resolve_world_rate_spec(world: Mapping[str, Any]) -> dict[str, Any]:
    """Resolve normalized-vs-absolute cross-section supervision contract for one ``worlds.json`` entry."""
    st = world.get("s_term") or {}
    mode = str(st.get("mode", world.get("s_mode", "off")))
    out: dict[str, Any] = dict(
        mode=mode,
        has_abs_rate=False,
        kind=None,
        log_rate_total_1e38=None,
        e_grid_gev=None,
        delta_grid_gev=None,
        log_sigma_grid_1e38=None,
        flux_rate_bins=None,
        cal_sigma_bins=None,
    )
    is_cc_off = (mode == "off") and (str(world.get("selection", "incl")).lower() == "cc")
    if (
        bool(world.get("held_out", False))
        or bool(world.get("dial_world", False))
        or bool(world.get("normalized_only", False))
        or bool(st.get("normalized_only", False))
        or (mode not in ("stock", "weighted", "grid", "grid_cc", "flux_tilt") and not is_cc_off)
    ):
        return out

    explicit_flag = world.get("has_abs_rate", st.get("has_abs_rate", None))
    if explicit_flag is False:
        return out

    if mode == "flux_tilt" or is_cc_off:
        if mode == "flux_tilt":
            ok_frb, rt_f, frb_d = _validate_flux_rate_bins(st.get("flux_rate_bins") or world.get("flux_rate_bins"))
            if ok_frb and rt_f is not None and frb_d is not None:
                out.update(has_abs_rate=True, kind="flux_calibrated_bins", log_rate_total_1e38=math.log(rt_f), flux_rate_bins=frb_d)
                return out
        csb_raw = st.get("cal_sigma_bins") or world.get("cal_sigma_bins")
        ok_csb, e_csb, lsig_csb, w_csb, is_cc_csb = _validate_cal_sigma_bins(csb_raw)
        if ok_csb and e_csb is not None and lsig_csb is not None and w_csb is not None:
            is_cc_eff = bool(is_cc_csb or is_cc_off)
            out.update(
                has_abs_rate=True,
                kind="cal_sigma_cc_bins" if is_cc_eff else "cal_sigma_bins",
                e_grid_gev=e_csb,
                delta_grid_gev=w_csb,
                log_sigma_grid_1e38=lsig_csb,
                cal_sigma_bins=dict(csb_raw),
            )
            return out
        return out

    if mode in ("grid", "grid_cc"):
        grid = st.get("grid") or {}
        has_explicit = (
            (explicit_flag is True)
            or ("log_sigma_grid_1e38" in grid)
            or (world.get("rate_total_1e38") is not None)
            or (st.get("rate_total_1e38") is not None)
        )
        if not has_explicit:
            return out
        e_arr = np.asarray(grid.get("E", []), dtype=np.float64)
        if e_arr.size == 0 or not np.all(np.isfinite(e_arr)):
            return out
        if grid.get("log_sigma_grid_1e38") is not None:
            lsig = np.asarray(grid["log_sigma_grid_1e38"], dtype=np.float64)
        elif grid.get("sigma") is not None:
            tgt_pdg = int(world.get("target", 0))
            if tgt_pdg not in TARGET_INFO:
                return out
            sig_nuc = np.asarray(grid["sigma"], dtype=np.float64)
            if sig_nuc.shape != e_arr.shape or np.any(~np.isfinite(sig_nuc)) or np.any(sig_nuc <= 0.0):
                return out
            lsig = np.log(sig_nuc * (float(TARGET_INFO[tgt_pdg].A) / 1.0e-38))
        else:
            return out
        if lsig.shape != e_arr.shape or not np.all(np.isfinite(lsig)):
            return out
        delta = np.asarray(grid.get("Delta", np.ones_like(e_arr)), dtype=np.float64)
        if delta.shape != e_arr.shape or np.any(delta <= 0.0) or not np.all(np.isfinite(delta)):
            delta = np.ones_like(e_arr)
        rt_est = float(np.sum(np.exp(lsig) * delta))
        out.update(
            has_abs_rate=True,
            kind=mode,
            log_rate_total_1e38=math.log(max(rt_est, 1e-300)),
            e_grid_gev=e_arr,
            delta_grid_gev=delta,
            log_sigma_grid_1e38=lsig,
        )
        return out

    ok_frb, rt_f_bin, frb_d = _validate_flux_rate_bins(st.get("flux_rate_bins") or world.get("flux_rate_bins"))
    if ok_frb and rt_f_bin is not None and frb_d is not None:
        out.update(has_abs_rate=True, kind="flux_calibrated_bins", log_rate_total_1e38=math.log(rt_f_bin), flux_rate_bins=frb_d)
        return out

    rt_raw = world.get("rate_total_1e38", st.get("rate_total_1e38", None))
    lrt_raw = world.get("log_rate_total_1e38", st.get("log_rate_total_1e38", None))
    if rt_raw is None and lrt_raw is None:
        return out
    if rt_raw is not None:
        rt_f = float(rt_raw)
        if (not math.isfinite(rt_f)) or rt_f <= 0.0:
            return out
        lrt_val = float(lrt_raw) if (lrt_raw is not None and math.isfinite(float(lrt_raw))) else math.log(rt_f)
    else:
        lrt_f = float(lrt_raw)
        if not math.isfinite(lrt_f):
            return out
        lrt_val = lrt_f
    out.update(has_abs_rate=True, kind="integral", log_rate_total_1e38=lrt_val)
    return out


__all__ = [
    "VALID_RATE_MODES",
    "RateHeadM2",
    "log_s_interval_mass",
    "project_rate_head_knots_state_dict",
    "resolve_world_rate_spec",
    "_eval_flux_spec_np",
]
