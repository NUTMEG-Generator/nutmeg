"""Base BRC teacher-forcing & sampler geometry helpers (inv33, rec49, en50, geom29, geom31, geom32).

Every function accepts explicit ``qmax`` (no mutable process-global ``QMAX`` or ``U_Q``) and
computes lepton species membership directly from the stock/unified PDG catalog (no mutable ``_LEP``).
"""
from __future__ import annotations

import math

import torch
from torch import Tensor

from ..brc import (
    LAMBDA_T,
    above_up_to_coord,  # noqa: F401
    boost_matrix,
    direction_from_mercator,
    frame,
    inverse_boost_matrix,  # noqa: F401
    mass_window,  # noqa: F401
    mercator_from_direction,  # noqa: F401
    two_body,  # noqa: F401
)
from ..brc_peel import (
    energy_max,  # noqa: F401
    f_lo,  # noqa: F401
    g_hi,  # noqa: F401
    mass_of,  # noqa: F401
    partner_decode,  # noqa: F401
    partner_encode,  # noqa: F401
    partner_geometry,  # noqa: F401
    rest_view,  # noqa: F401
    setup,  # noqa: F401
    transverse_basis,  # noqa: F401
    two_body_pstar,
)
from ..nuclear.catalog import load_stock_open_catalog_mapping

LAM: float = 1.0
LOG_Y_SCALE: float = math.log(LAMBDA_T / LAM)
S_GRID: float = 1e-3
N_FREQ_Q: int = 11
TINY: float = 1e-300
N_G: int = 17 + 2 * N_FREQ_Q
N_CL: int = 3
MIN_REL_WIDTH: float = 1e-9
MREL: float = 1e-9
RES: float = 1e-12
N_TX: int = 6
N_TP: int = 9
N_SW: int = 8

# Beam & recoil feature dimensions (inv33, rec49, en50)
MN: float = 0.9382720813
N_WF: int = 6
N_QF2: int = 6
Q2_S: float = 0.01
Q2_U: float = math.asinh(2000.0)
D_W_INV: int = 1 + 2 * N_WF
D_Q_INV: int = 1 + 2 * N_QF2
D_NPE: int = 2 + 2 * N_FREQ_Q
D_PART: int = D_W_INV + D_Q_INV + D_NPE
D_CUM: int = D_W_INV + D_Q_INV

REC_S0: float = 0.02
REC_U0: float = math.asinh(500.0)
REC_NF: int = 6
D_ONE_REC: int = 1 + 2 * REC_NF
D_REC: int = 3 * D_ONE_REC + 1

D_E_50: int = 2 * REC_NF
D_W_50: int = 1 + D_W_INV
LEPTON_ABS_PDGS: tuple[int, ...] = (11, 12, 13, 14, 15, 16)

_CONST_CACHE: dict[tuple, Tensor] = {}
_STOCK_LEPTON_TABLE: dict[str, Tensor] = {}


def _const(key, values, device: torch.device, dtype: torch.dtype) -> Tensor:
    k = (key, str(device), dtype)
    t = _CONST_CACHE.get(k)
    if t is None:
        t = torch.tensor(values, device=device, dtype=dtype)
        _CONST_CACHE[k] = t
    return t


def u_q_of(qmax: float = 10.0) -> float:
    return math.asinh(float(qmax) / S_GRID)


def logcosh(u: Tensor) -> Tensor:
    a = u.abs()
    return a + torch.log1p(torch.exp(-2 * a)) - math.log(2.0)


def tcode(u: Tensor, Y: Tensor) -> Tensor:
    return torch.log(Y) + 2 * u + Y * torch.sigmoid(2 * u)


def log_dc_dcos(u: Tensor, Y: Tensor) -> Tensor:
    return torch.log(2 + 2 * Y * torch.sigmoid(2 * u) * torch.sigmoid(-2 * u)) + 2 * logcosh(u)


def kdot(kmag: Tensor, R: Tensor) -> Tensor:
    return kmag * (R[..., 0] - R[..., 3])


def pair_excess(pa: Tensor, pb: Tensor, ma: Tensor, mb: Tensor) -> tuple[Tensor, Tensor]:
    K = pa[..., 0] * pb[..., 0] - (pa[..., 1:] * pb[..., 1:]).sum(-1)
    num = 2 * (K - ma * mb)
    mab = ((ma + mb).square() + num).clamp_min(0).sqrt()
    return (num / (mab + ma + mb).clamp_min(TINY)).clamp_min(0), mab


def q_feature(Q: Tensor, *, qmax: float = 10.0) -> tuple[Tensor, Tensor, Tensor]:
    fin = torch.isfinite(Q)
    uq = u_q_of(qmax)
    x = torch.where(fin, torch.asinh(Q.clamp_min(0).nan_to_num(0, 0, 0) / S_GRID) / uq, torch.full_like(Q, 1.5))
    f = math.pi * 2.0 ** torch.arange(N_FREQ_Q, device=Q.device, dtype=Q.dtype)
    a = x[..., None] * f
    return x, fin, torch.cat((torch.sin(a), torch.cos(a)), -1)


def pair_features(w, Ep, vz, Qlo, Qhi, Emax, mj, Mj, kap, fixedE, flag_swap, flag_comp, gap, Qmin, mi_pos, mj_pos, *,
                  qmax: float = 10.0) -> Tensor:
    uq = u_q_of(qmax)
    x, fin, fo = q_feature(Qmin, qmax=qmax)
    one = torch.ones_like(w)
    free_room = torch.where(fixedE, torch.zeros_like(w), torch.log((Emax - mj).clamp_min(1e-9)) / 5)
    cols = [
        torch.log(w.clamp_min(1e-9)),
        torch.log(Ep.clamp_min(1e-9)),
        vz,
        torch.asinh(Qlo.clamp_min(0) / S_GRID) / uq,
        torch.asinh(Qhi.clamp_min(0).clamp_max(1e3) / S_GRID) / uq,
        torch.log((Qhi - Qlo).clamp_min(1e-9)) / 5,
        free_room,
        torch.log(Mj.clamp_min(1e-9)) / 5,
        torch.log(kap.clamp_min(1e-9)) / 5,
        fixedE.to(w),
        flag_swap * one,
        flag_comp * one,
        gap / 10,
        x,
        fin.to(w),
        mi_pos.to(w),
        mj_pos.to(w),
    ]
    return torch.cat((torch.stack(cols, -1), fo), -1)


def comp_features(Ma: Tensor, kapa: Tensor, ma: Tensor, mb: Tensor, *, qmax: float = 10.0) -> Tensor:
    z = torch.zeros_like(Ma)
    Gf = pair_features(
        torch.ones_like(Ma), torch.ones_like(Ma), z, z, kapa, z, mb, Ma, kapa,
        torch.zeros_like(Ma, dtype=torch.bool), 0.0, 1.0, torch.ones_like(Ma),
        torch.full_like(Ma, math.inf), ma > 0, mb > 0, qmax=qmax,
    )
    Gf[:, 0] = 0.0
    Gf[:, 1] = 0.0
    Gf[:, 2] = 0.0
    Gf[:, 6] = 0.0
    return Gf


def ref_dir(L: Tensor, Bas: Tensor, Ptot: Tensor) -> tuple[Tensor, Tensor]:
    Pr = torch.einsum("...xy,...y->...x", L, Ptot)
    v = torch.einsum("...yx,...y->...x", Bas, Pr[..., 1:])
    return torch.atan2(v[..., 1], v[..., 0]), v[..., :2].norm(dim=-1)


def nearest_pair_Q(p: Tensor, mask: Tensor, m: Tensor) -> Tensor:
    _, M = mask.shape
    Q, _ = pair_excess(p[:, :, None], p[:, None, :], m[:, :, None], m[:, None, :])
    bad = torch.eye(M, dtype=torch.bool, device=p.device)[None] | ~mask[:, :, None] | ~mask[:, None, :]
    cm = torch.cummin(Q.masked_fill(bad, math.inf), 2).values
    return torch.cat((torch.full_like(cm[..., :1], math.inf), cm[..., :-1]), 2)


def emit(Lb: Tensor, Bj: Tensor, Mu: Tensor, mj: Tensor, Mnext: Tensor, E: Tensor, ps: Tensor, nb: Tensor):
    Erec = ((Mu - mj) * (Mu + mj) + Mnext.square()) / (2 * Mu)
    nl = torch.einsum("bij,bj->bi", Bj, nb)
    pj = torch.einsum("bij,bj->bi", Lb, torch.cat((E[:, None], ps[:, None] * nl), -1))
    rec = torch.einsum("bij,bj->bi", Lb, torch.cat((Erec[:, None], -ps[:, None] * nl), -1))
    return pj, rec


def decode_two_body(R: Tensor, M: Tensor, m1: Tensor, m2: Tensor, u: Tensor, phi: Tensor):
    ps = two_body_pstar(M, m1, m2)
    Lb, Bs = boost_matrix(R, M), frame(R, M)
    nl = torch.einsum("nij,nj->ni", Bs, direction_from_mercator(u, phi))
    E1 = ((M - m2) * (M + m2) + m1.square()) / (2 * M)
    p1 = torch.einsum("nij,nj->ni", Lb, torch.cat((E1[:, None], ps[:, None] * nl), -1))
    p2 = torch.einsum("nij,nj->ni", Lb, torch.cat(((M - E1)[:, None], -ps[:, None] * nl), -1))
    return p1, p2, ps


def comp_decode(Ra: Tensor, Ma: Tensor, ma: Tensor, mb: Tensor, md: Tensor, QC: Tensor,
                uC: Tensor, phC: Tensor, uD: Tensor, phD: Tensor):
    MC = ma + mb + QC
    C, pd, psC = decode_two_body(Ra, Ma, MC, md, uC, phC)
    pa, pb, psD = decode_two_body(C, MC, ma, mb, uD, phD)
    ok = (psC > 0) & (psD > 0) & torch.isfinite(pa).all(-1) & torch.isfinite(pb).all(-1) & torch.isfinite(pd).all(-1)
    return pa, pb, pd, C, MC, ok


# ---------------------------------------------------------------------------
# inv33: Per-particle and cumulative beam invariants
# ---------------------------------------------------------------------------
_W_FREQ_LIST = (0.25 * 2.0 ** torch.arange(N_WF, dtype=torch.float64)).tolist()


def mdot(a: Tensor, b: Tensor) -> Tensor:
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def beam_target(W: Tensor, kmag: Tensor) -> tuple[Tensor, Tensor]:
    Wd, kd = W.double(), kmag.double()
    z = torch.zeros_like(Wd)
    k = torch.stack((kd, z, z, kd), -1)
    MA = (Wd * Wd - 2 * Wd * kd).clamp_min(1e-300).sqrt()
    pN = (MN / MA)[:, None] * torch.stack((Wd - kd, z, z, -kd), -1)
    return k, pN


def enc_W(Wv: Tensor) -> Tensor:
    f = 2 * math.pi * _const("wfreq", _W_FREQ_LIST, Wv.device, torch.float64)
    a = Wv[..., None] * f
    return torch.cat(((Wv / 4)[..., None], torch.sin(a), torch.cos(a)), -1)


def enc_Q2(Q2: Tensor) -> Tensor:
    u = torch.asinh(Q2 / Q2_S) / Q2_U
    f = math.pi * 2.0 ** torch.arange(N_QF2, device=Q2.device, dtype=Q2.dtype)
    a = u[..., None] * f
    return torch.cat((u[..., None], torch.sin(a), torch.cos(a)), -1)


def invariants(q: Tensor, k: Tensor, pN: Tensor) -> tuple[Tensor, Tensor]:
    d = k - q
    Q2 = -mdot(d, d)
    w = mdot(d + pN, d + pN)
    return Q2, w.sign() * w.abs().sqrt()


def particle_features(p: Tensor, mask: Tensor, W: Tensor, kmag: Tensor, fixed: Tensor, variable: Tensor, *,
                      qmax: float = 10.0) -> tuple[Tensor, Tensor]:
    pd = p.double()
    _, M, _ = pd.shape
    k, pN = beam_target(W, kmag)
    Q2, Wl = invariants(pd, k[:, None], pN[:, None])
    m = torch.where(variable.bool(), mdot(pd, pd).clamp_min(0).sqrt(), fixed.double())
    Q, _ = pair_excess(pd[:, :, None], pd[:, None, :], m[:, :, None], m[:, None, :])
    jj = torch.arange(M, device=pd.device)
    earlier = (jj[None, None, :] < jj[None, :, None]) & mask[:, None, :] & mask[:, :, None]
    npe = torch.where(earlier, Q, torch.full_like(Q, math.inf)).amin(-1)
    x, fin, fo = q_feature(npe, qmax=qmax)
    Fp = torch.cat((enc_W(Wl), enc_Q2(Q2), x[..., None], fin.to(x)[..., None], fo), -1)
    Fp = torch.where(mask[..., None], Fp, torch.zeros_like(Fp))
    return Fp, torch.stack((Q2, Wl, npe), -1)


def cumulative_features(p: Tensor, mask: Tensor, W: Tensor, kmag: Tensor) -> tuple[Tensor, Tensor]:
    pd = p.double()
    k, pN = beam_target(W, kmag)
    pm = pd * mask[..., None]
    S = torch.cat((torch.zeros_like(pm[:, :1]), torch.cumsum(pm, 1)[:, :-1]), 1)
    Q2c, Wc = invariants(S, k[:, None], pN[:, None])
    return torch.cat((enc_W(Wc), enc_Q2(Q2c)), -1), torch.stack((Q2c, Wc), -1)


@torch.no_grad()
def tf_inv(p: Tensor, slot_mask: Tensor, W: Tensor, kmag: Tensor, fixed: Tensor, variable: Tensor, *,
           qmax: float = 10.0) -> dict[str, Tensor]:
    mask = slot_mask.bool()
    n = mask.sum(1)
    M = mask.shape[1]
    indep = mask & (torch.arange(M, device=mask.device)[None] <= (n - 2)[:, None])
    Fp, raw = particle_features(p, indep, W, kmag, fixed, variable, qmax=qmax)
    Fc, rawc = cumulative_features(p, indep, W, kmag)
    return dict(inv_part=Fp, inv_cum=Fc, inv_raw=raw, inv_rawc=rawc, inv_mask=indep)


# ---------------------------------------------------------------------------
# rec49: Running-recoil lab features
# ---------------------------------------------------------------------------
def _rec_enc_one(x: Tensor) -> Tensor:
    a = torch.asinh(x / REC_S0) / REC_U0
    f = math.pi * 2.0 ** torch.arange(REC_NF, device=x.device, dtype=x.dtype)
    z = a[..., None] * f
    return torch.cat((a[..., None], torch.sin(z), torch.cos(z)), -1)


def rec_encode(R: Tensor, W: Tensor, kmag: Tensor) -> Tensor:
    Rd, Wd, kd = R.double(), W.double(), kmag.double()
    MA = (Wd * Wd - 2 * Wd * kd).clamp_min(1e-300).sqrt()
    pL = ((Wd - kd) * Rd[..., 3] + kd * Rd[..., 0]) / MA
    pT = Rd[..., 1:3].square().sum(-1).sqrt()
    pp = (pL.square() + pT.square()).sqrt()
    cs = torch.where(pp > 0, pL / pp.clamp_min(1e-300), torch.zeros_like(pp))
    return torch.cat((_rec_enc_one(pL), _rec_enc_one(pT), _rec_enc_one(pp), cs[..., None]), -1)


@torch.no_grad()
def tf_rec(p: Tensor, slot_mask: Tensor, W: Tensor, kmag: Tensor) -> dict[str, Tensor]:
    mask = slot_mask.bool()
    B, M = mask.shape
    n = mask.sum(1)
    indep = mask & (torch.arange(M, device=mask.device)[None] <= (n - 2)[:, None])
    pm = p.double() * indep[..., None]
    S = torch.cat((torch.zeros_like(pm[:, :1]), torch.cumsum(pm, 1)[:, :-1]), 1)
    Ptot = torch.zeros(B, 1, 4, dtype=torch.float64, device=p.device)
    Ptot[..., 0] = W.double()[:, None]
    F_rec = rec_encode(Ptot - S, W.double()[:, None], kmag.double()[:, None])
    return dict(rec=torch.where(indep[..., None], F_rec, torch.zeros_like(F_rec)), rec_mask=indep)


def step_rec(p: Tensor, j: int, mask: Tensor, n: Tensor, W: Tensor, kmag: Tensor) -> Tensor:
    B, M = mask.shape
    jj = torch.arange(M, device=mask.device)
    indep = mask & (jj[None] <= (n - 2)[:, None])
    if j > 0:
        S = torch.cumsum(p[:, :j].double() * indep[:, :j, None], 1)[:, -1]
    else:
        S = torch.zeros(B, 4, dtype=torch.float64, device=mask.device)
    Ptot = torch.zeros(B, 4, dtype=torch.float64, device=mask.device)
    Ptot[:, 0] = W.double()
    return rec_encode(Ptot - S, W.double(), kmag.double())


# ---------------------------------------------------------------------------
# en50: Signed physical budget (arm E) and first-lepton W features (arm W)
# ---------------------------------------------------------------------------
def b_scalar(b: Tensor) -> Tensor:
    return torch.asinh(b / REC_S0) / REC_U0


def b_fourier(b: Tensor) -> Tensor:
    a = b_scalar(b)
    f = math.pi * 2.0 ** torch.arange(REC_NF, device=b.device, dtype=b.dtype)
    z = a[..., None] * f
    return torch.cat((torch.sin(z), torch.cos(z)), -1)


def frame_e(b: Tensor, Ek: Tensor, M: Tensor) -> Tensor:
    return torch.stack((b_scalar(b), torch.log(Ek.clamp_min(1e-9)), torch.log(M.clamp_min(1e-9))), -1)


def tf_budget(geo: dict[str, Tensor]) -> Tensor:
    return geo["Mj"].double() - geo["m"].double() - geo["A"].double()


def stock_lepton_table(device: torch.device | str) -> Tensor:
    """Boolean ``[277]`` mask of lepton classes ``(|PDG| in 11..16)`` for stock proxy catalog."""
    key = str(torch.device(device))
    t = _STOCK_LEPTON_TABLE.get(key)
    if t is None:
        if "cpu" not in _STOCK_LEPTON_TABLE:
            pdg = load_stock_open_catalog_mapping()["pdg"].long()
            _STOCK_LEPTON_TABLE["cpu"] = torch.isin(pdg.abs(), torch.tensor(LEPTON_ABS_PDGS))
        t = _STOCK_LEPTON_TABLE["cpu"].to(device)
        _STOCK_LEPTON_TABLE[key] = t
    return t


def lepton_slot(classes: Tensor, slot_mask: Tensor, *, lepton_mask: Tensor | None = None) -> tuple[Tensor, Tensor]:
    tbl = stock_lepton_table(classes.device) if lepton_mask is None else lepton_mask.to(classes.device)
    lep = tbl[classes.long()] & slot_mask.bool()
    ok = lep.any(1)
    return lep.to(torch.float32).argmax(1).long(), ok


def lepton_W(p_lep: Tensor, W: Tensor, kmag: Tensor) -> Tensor:
    k, pN = beam_target(W, kmag)
    return invariants(p_lep.double(), k, pN)[1]


def w_feats(Wl: Tensor, flag: Tensor) -> Tensor:
    F_w = torch.cat((flag.to(Wl.dtype)[..., None], enc_W(Wl)), -1)
    return torch.where(flag[..., None], F_w, torch.zeros_like(F_w))


@torch.no_grad()
def tf_wl(p: Tensor, slot_mask: Tensor, W: Tensor, kmag: Tensor, classes: Tensor, *,
          lepton_mask: Tensor | None = None) -> dict[str, Tensor]:
    mask = slot_mask.bool()
    B, M = mask.shape
    r = torch.arange(B, device=mask.device)
    ls, ok = lepton_slot(classes[:, :M], mask, lepton_mask=lepton_mask)
    Wl = torch.where(ok, lepton_W(p.double()[r, ls], W.double(), kmag.double()), torch.zeros_like(W.double()))
    jj = torch.arange(M, device=mask.device)
    flag = ok[:, None] & (jj[None] > ls[:, None])
    return dict(wl50=w_feats(Wl[:, None].expand(B, M), flag), wl50_slot=ls, wl50_ok=ok)


def step_wl(p: Tensor, j: int, W: Tensor, kmag: Tensor, ls: Tensor, ok: Tensor) -> Tensor:
    r = torch.arange(p.shape[0], device=p.device)
    flag = ok & (ls < j)
    Wl = torch.where(flag, lepton_W(p[r, ls], W.double(), kmag.double()), torch.zeros_like(W.double()))
    return w_feats(Wl, flag)


def ref_w(rho: Tensor) -> Tensor:
    return torch.tanh(rho / 0.05)


# ---------------------------------------------------------------------------
# Energy-order repack helpers (geom32)
# ---------------------------------------------------------------------------
SLOT_KEYS = (
    "classes", "modes", "fixed_mass", "variable", "slot_mask", "fixed_mass64", "mass_lower",
    "reference", "p", "p_true", "p_v12_s11", "p_v12_s22", "sampler_fixed", "sampler_variable",
)


@torch.no_grad()
def energy_perm(p: Tensor, mask: Tensor) -> Tensor:
    B, M = mask.shape
    n = mask.sum(1)
    jj = torch.arange(M, device=p.device)
    ind = mask & (jj[None] <= (n - 2)[:, None])
    key = torch.where(ind, -p[..., 0].double(), torch.full((B, M), math.inf, dtype=torch.float64, device=p.device))
    return torch.sort(key, dim=1, stable=True).indices


def apply_perm(tab: dict, perm: Tensor, keys=SLOT_KEYS) -> dict:
    out = dict(tab)
    for k in keys:
        if k in tab and torch.is_tensor(tab[k]) and tab[k].dim() >= 2 and tab[k].shape[:2] == perm.shape:
            v = tab[k]
            idx = perm.view(*perm.shape, *([1] * (v.dim() - 2))).expand(*perm.shape, *v.shape[2:])
            out[k] = torch.gather(v, 1, idx.to(v.device))
    return out
