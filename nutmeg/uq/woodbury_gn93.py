"""Explicit Woodbury (theta, nu) profiling overlay for Layer A2 fast_gn93 / Pool93.

Integrates Layer B1's exact Schur/Woodbury profiled covariance metric directly into
Pool93.whitener() with closed-form nuisance profiling:

    min_{nu}  0.5 * (r - J_det nu)^T C_base^+ (r - J_det nu) + 0.5 * ||nu||^2

where r = T - H on the active published comparison bins (449 bins, 421 shape DoF),
C_base = C_stat_reg (+ optional diagonal nonlinear detector residual variance C_nonlin),
and C_stat_reg = C_stat + 0.5 * diag(max(diag(C_stat), 1e-8)).

Closed-form profiled solution:
    W_s^T W_s = (P C_base P)^+
    A         = W_s J_det
    K_nu      = A^T A + I_{26}
    nu_hat(r) = K_nu^{-1} A^T W_s r
    M_prof    = W_s^T W_s - (W_s^T A) K_nu^{-1} (A^T W_s)
              = (P (C_base + J_det J_det^T) P)^+   (exact Woodbury identity)

Provides symmetric whitener L with L^T L = M_prof directly to Pool93.whitener(),
and logs profiled nu_hat and ||nu_hat|| on every solver start/step/end event.

Toggle:
    SC_GN_WOODBURY=auto (default: enabled when target NPZ contains woodbury_j_det) | 1 | 0
    SC_GN_WOODBURY_ADD_POOL_VAR=0 (default: exact Layer B1 C_stat_reg) | 1
"""
from __future__ import annotations

import os

import numpy as np
import torch


def compute_woodbury_whitener(
    C_base: torch.Tensor,
    J_det: torch.Tensor,
    meas_act: torch.Tensor,
    rcond: float = 1e-12,
) -> dict[str, torch.Tensor | int | float]:
    """Build exact shape-projected Woodbury whitener L (L^T L = M_prof) and nuisance map nu_map."""
    dev = C_base.device
    n_act = int(C_base.shape[0])
    n_nu = int(J_det.shape[1])

    P = torch.eye(n_act, dtype=torch.float64, device=dev)
    for j in torch.unique(meas_act):
        e = (meas_act == j).double()
        e = e / e.norm()
        P = P - torch.outer(e, e)

    Cs = P @ C_base.double() @ P
    Cs = 0.5 * (Cs + Cs.T)
    ev_s, U_s = torch.linalg.eigh(Cs)
    ev_s_max = float(ev_s.max())
    keep_s = ev_s > rcond * ev_s_max
    ev_s_pos = ev_s[keep_s]
    W_s = (U_s[:, keep_s] * ev_s_pos.rsqrt()).T @ P  # [rank_s, n_act]

    A = W_s @ J_det.double()  # [rank_s, n_nu]
    K_nu = A.T @ A + torch.eye(n_nu, dtype=torch.float64, device=dev)
    K_nu = 0.5 * (K_nu + K_nu.T)
    K_nu_inv = torch.linalg.inv(K_nu)

    # Closed-form nuisance map: nu_hat(r) = nu_map @ r, where r = T[act] - H[act]
    nu_map = K_nu_inv @ A.T @ W_s  # [n_nu, n_act]

    WtA = W_s.T @ A  # [n_act, n_nu]
    M_prof = (W_s.T @ W_s) - WtA @ (K_nu_inv @ WtA.T)
    M_prof = 0.5 * (M_prof + M_prof.T)

    ev_m, U_m = torch.linalg.eigh(M_prof)
    ev_m_max = float(ev_m.max())
    keep_m = ev_m > rcond * ev_m_max
    ev_m_pos = ev_m[keep_m]
    # Symmetric square root L: L^T L = M_prof
    L = (U_m[:, keep_m] * ev_m_pos.sqrt()) @ U_m[:, keep_m].T

    return dict(
        L=L,
        M_prof=M_prof,
        nu_map=nu_map,
        W_s=W_s,
        K_nu=K_nu,
        rank_stat=int(keep_s.sum()),
        rank_prof=int(keep_m.sum()),
        cond_stat=float(ev_s_max / float(ev_s_pos.min())),
        cond_k_nu=float(torch.linalg.cond(K_nu)),
    )


def install(enable: bool | None = None) -> bool:
    """Install explicit Woodbury (theta, nu) profiling onto gn93.Pool93 and gn93.GN93."""
    import gn93

    mode_env = os.environ.get("SC_GN_WOODBURY", "auto").strip().lower()
    if enable is False or mode_env in ("0", "false", "no", "off"):
        return False

    if getattr(gn93.Pool93, "_woodbury_b3_installed", False):
        return True

    orig_pool_init = gn93.Pool93.__init__
    orig_whitener = gn93.Pool93.whitener
    orig_gn_log = gn93.GN93.log

    def pool_init_woodbury(self, *args, **kwargs):
        orig_pool_init(self, *args, **kwargs)
        self._woodbury_cfg = None
        self._woodbury_last = None
        tgt_path = os.environ.get("SC_D93_TARGET", "")
        if not tgt_path or not os.path.exists(tgt_path):
            return
        z = np.load(tgt_path, allow_pickle=True)
        c_base_key = "woodbury_c_base" if "woodbury_c_base" in z.files else "woodbury_c_stat_reg"
        has_wb = ("woodbury_j_det" in z.files) and (c_base_key in z.files)
        force_wb = mode_env in ("1", "true", "yes", "on") or (enable is True)
        if not has_wb:
            if force_wb:
                raise RuntimeError(
                    f"SC_GN_WOODBURY=1 requested, but {tgt_path} lacks woodbury_j_det / woodbury_c_base / woodbury_c_stat_reg"
                )
            return
        c_stat_reg = torch.as_tensor(z[c_base_key], dtype=torch.float64, device=self.dev)
        c_base_kind = str(z["woodbury_c_base_kind"]) if "woodbury_c_base_kind" in z.files else "c_stat_reg"
        j_det = torch.as_tensor(z["woodbury_j_det"], dtype=torch.float64, device=self.dev)
        c_nl_diag = (
            torch.as_tensor(z["woodbury_c_nonlin_diag"], dtype=torch.float64, device=self.dev)
            if "woodbury_c_nonlin_diag" in z.files
            else None
        )
        wmode = str(z["woodbury_mode"]) if "woodbury_mode" in z.files else "woodbury"
        self._woodbury_cfg = dict(
            c_stat_reg=c_stat_reg,
            c_base_kind=c_base_kind,
            j_det=j_det,
            c_nonlin_diag=c_nl_diag,
            mode=wmode,
            add_pool_var=(os.environ.get("SC_GN_WOODBURY_ADD_POOL_VAR", "0") == "1"),
        )
        self.rec["woodbury"] = dict(
            enabled=True,
            mode=wmode,
            c_base_key=c_base_key,
            c_base_kind=c_base_kind,
            n_nu=int(j_det.shape[1]),
            has_c_nonlin=bool(c_nl_diag is not None and float(c_nl_diag.max()) > 0),
            add_pool_var=bool(self._woodbury_cfg["add_pool_var"]),
        )

    def whitener_woodbury(self, T, S):
        if "L93" in S:
            return S["L93"]
        wcfg = getattr(self, "_woodbury_cfg", None)
        if wcfg is None:
            return orig_whitener(self, T, S)
        FD = self.FD
        act = (self.tpos(T[:FD]) & (S["H"][:FD] > 0)).nonzero().squeeze(1)
        C_base = wcfg["c_stat_reg"][act][:, act].clone()
        if wcfg["c_nonlin_diag"] is not None:
            C_base = C_base + torch.diag(wcfg["c_nonlin_diag"][act])
        if wcfg["add_pool_var"]:
            C_base = C_base + torch.diag((S["kap"] * S["var"][:FD][act]).clamp_min(0))
        J = wcfg["j_det"][act]
        meas_act = self.meas[:FD][act]
        wb = compute_woodbury_whitener(C_base, J, meas_act, rcond=1e-12)
        S["L93"] = (wb["L"], act, wb["rank_prof"])
        S["woodbury_nu_map"] = wb["nu_map"]
        S["woodbury_act"] = act
        self._woodbury_last = dict(
            nu_map=wb["nu_map"],
            act=act,
            rank_stat=wb["rank_stat"],
            rank_prof=wb["rank_prof"],
            cond_stat=wb["cond_stat"],
            cond_k_nu=wb["cond_k_nu"],
        )
        return S["L93"]

    @torch.no_grad()
    def gn_log_woodbury(self, kind, **rec):
        wcfg = getattr(self.W, "_woodbury_cfg", None)
        wlast = getattr(self.W, "_woodbury_last", None)
        if wcfg is not None and wlast is not None and kind in ("start", "step", "end"):
            S = getattr(self, "_last_S", None)
            if S is not None and "H" in S:
                act = wlast["act"]
                r = self.W.T[: self.W.FD][act] - S["H"][: self.W.FD][act]
                nu_hat = wlast["nu_map"] @ r
                rec["woodbury_mode"] = wcfg["mode"]
                rec["nu_hat_norm"] = float(nu_hat.norm().item())
                rec["nu_hat"] = [round(float(x), 5) for x in nu_hat.cpu().tolist()]
                if kind == "start":
                    rec["woodbury_rank_stat"] = wlast["rank_stat"]
                    rec["woodbury_rank_prof"] = wlast["rank_prof"]
                    rec["woodbury_cond_stat"] = round(wlast["cond_stat"], 3)
                    rec["woodbury_cond_k_nu"] = round(wlast["cond_k_nu"], 3)
        return orig_gn_log(self, kind, **rec)

    gn93.Pool93.__init__ = pool_init_woodbury
    gn93.Pool93.whitener = whitener_woodbury
    gn93.Pool93._woodbury_b3_installed = True
    gn93.GN93.log = gn_log_woodbury
    return True
