"""Flat K91 teacher-forcing likelihood (_nll51, _terms61, chooser_logp, nll).

Implements the exact O65B + K90 + K91 + precision91 v9 likelihood with zero
source-exec patches, zero dead cluster/TR branches, and zero
process-global state.
"""
from __future__ import annotations

import math
from typing import Any

import torch

from ..charts.distributions import log_vm_mix91
from ..charts.geom_base import q_feature
from ..charts.recoil91 import partner_score_grid
from ..geometry.composite_vocab import vocab_tensor
from ..geometry.masks import poly_bits_to_mask
from .trunk90 import count_encode, masked_log_softmax, tf_chooser_logits


def finite_logsumexp(x: torch.Tensor, dim: int) -> torch.Tensor:
    """logsumexp with zero derivative for an entirely absent channel set."""
    present = (~torch.isneginf(x)).any(dim=dim)
    safe = torch.where(present.unsqueeze(dim), x, 0.0)
    return torch.where(present, torch.logsumexp(safe, dim), -torch.inf)


def ref_vec(phi: torch.Tensor, rho: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    w = torch.tanh(rho / 0.05)
    return torch.stack((w * torch.cos(phi), w * torch.sin(phi)), dim=-1), w


def qfeat(q: torch.Tensor, qlo: torch.Tensor, qhi: torch.Tensor, *, qmax: float = 10.0) -> torch.Tensor:
    x, _, fo = q_feature(q, qmax=qmax)
    rel = ((q - qlo) / (qhi - qlo).clamp_min(1e-12)).clamp(0.0, 1.0)
    return torch.cat((x[..., None], fo, rel[..., None], torch.log((qhi - qlo).clamp_min(1e-9))[..., None] / 5.0), dim=-1)


def grid91_score(
    head: Any,
    g: torch.Tensor,
    x: torch.Tensor,
    lo: torch.Tensor,
    hi: torch.Tensor,
    left: torch.Tensor,
    right: torch.Tensor,
    width: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Precision91 v9 C2F log-density supporting subnormal negative log-width partner windows."""
    return partner_score_grid(head, g, x, lo, hi, left, right, width)


def sigmean(sig: torch.Tensor, b: torch.Tensor, bits_n: torch.Tensor, m_slots: int) -> torch.Tensor:
    mk = poly_bits_to_mask(bits_n, m_slots).to(sig.dtype)
    return torch.einsum("nm,nmw->nw", mk, sig[b, :m_slots]) / mk.sum(1, keepdim=True).clamp_min(1.0)


def nll51_forward(
    mdl: Any,
    enc: tuple[torch.Tensor, ...],
    geo: dict[str, Any],
    *,
    aux: float = 0.0,
    diag: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact K91 chain + partner + tail likelihood (flattened O65B + K90 + K91 + SPEED52)."""
    tokens, s = count_encode(mdl.encoder, enc, geo["c63cls"]) if (mdl.c63 and mdl.count_enc) else mdl.encoder(*enc)
    b_size, m_slots, _ = tokens.shape
    act, zpres = geo["act"], geo["zpres"]
    ok = geo["split_ok"]
    az, _ = mdl.absent()
    zs = torch.where(zpres & ok, mdl.std_z(geo["z"]), torch.where(act & ok, az, torch.zeros_like(geo["z"])))
    cs = torch.where(act & ok, mdl.std_c(geo["c"]), torch.zeros_like(geo["c"]))
    ref, refw = ref_vec(geo["ref_phi"], geo["ref_rho"])
    phirel = geo["phi"] - geo["ref_phi"]
    x = mdl.gru_inputs(tokens, s, zs, cs, zpres, act, mdl._frame_tf(geo), refw, geo["ref_rho"], phirel)
    g, _ = mdl._rec_gru_seq(x, geo, enc)
    dd = torch.float64

    # ---------------- plain channel
    lxi = torch.zeros(b_size, m_slots, dtype=dd, device=g.device)
    zp = zpres & ok
    hp = zp if mdl.z_mode == "c2f_all" else (zp & geo["last"] & geo["var_dep"][:, None])
    mp = zp & ~hp
    if "_i_hp" in geo and mdl.z_mode != "c2f_all":
        _ihp, _imp = geo["_i_hp"], geo["_i_mp"]
    else:
        _ihp, _imp = hp.nonzero(as_tuple=True), mp.nonzero(as_tuple=True)

    if _ihp[0].shape[0] > 0:
        v, valid = mdl._grid91(
            mdl.xi_head,
            g[_ihp],
            geo["xi"][_ihp],
            geo["xlo"][_ihp],
            geo["xhi"][_ihp],
            geo["xleft"][_ihp],
            geo["xright"][_ihp],
            geo["xwidth"][_ihp],
        )
        lxi = lxi.index_put(_ihp, torch.where(valid, v, torch.full_like(v, -math.inf)))

    if _imp[0].shape[0] > 0:
        v = mdl._z91(g[_imp], geo["z91"][_imp], geo["zorigin"][_imp], geo["zlo"][_imp], geo["zhi"][_imp])
        okz = torch.isfinite(v)
        lxi = lxi.index_put(_imp, torch.where(okz, v, torch.full_like(v, -math.inf)))

    log_y = geo["logY"]
    lc = mdl._c91(g, zs, cs, log_y, geo["clo"], geo["chi"], act & ok)

    pb, pj, pi_ = geo["pb"], geo["pj"], geo["pi"]
    n_pairs = len(pb)
    feats = torch.stack((geo["pG"][:, 0], geo["pG"][:, 2], geo["pG"][:, 1]), dim=-1)
    tok_d = torch.zeros(b_size, m_slots, m_slots, tokens.shape[-1], device=g.device, dtype=tokens.dtype)
    f_d = torch.zeros(b_size, m_slots, m_slots, 3, device=g.device, dtype=dd)
    dir_d = torch.zeros(b_size, m_slots, m_slots, 2, device=g.device, dtype=dd)
    v_d = torch.zeros(b_size, m_slots, m_slots, dtype=torch.bool, device=g.device)
    if n_pairs:
        tok_d[pb, pj, pi_] = tokens[pb, pi_]
        f_d[pb, pj, pi_] = feats
        dir_d[pb, pj, pi_] = torch.stack((torch.cos(geo["ptphi"]), torch.sin(geo["ptphi"])), dim=-1)
        v_d[pb, pj, pi_] = geo["ptrho"] > 1e-9
    pool = mdl.pool(
        g.reshape(b_size * m_slots, -1),
        tok_d.reshape(b_size * m_slots, m_slots, -1),
        f_d.reshape(b_size * m_slots, m_slots, 3),
        dir_d.reshape(b_size * m_slots, m_slots, 2),
        v_d.reshape(b_size * m_slots, m_slots),
    ).reshape(b_size, m_slots, 2)

    lv, mu, kap = mdl.phi_params(g, zs, cs, ref, refw, pool)
    lphi = log_vm_mix91(geo["phi"], lv, mu, kap)
    logf_plain = torch.where(zpres, lxi, torch.zeros_like(lxi)) + lc + lphi
    logg_plain = torch.where(act & ok, logf_plain - geo["logrho_plain"], torch.full_like(lxi, -math.inf))
    out: dict[str, Any] = dict(lc=lc, lxi=lxi, lphi=lphi)
    auxsum = torch.where(act & ok & torch.isfinite(logg_plain), -logg_plain, torch.zeros_like(lxi)).sum(1)

    if not mdl.partners or mdl.force_plain:
        lp = torch.where(act, logg_plain, torch.zeros_like(lxi))
        total = -lp.sum(1)
        out.update(lp_split=lp)
        return (total + aux * auxsum if aux else total), out

    # ---------------- partner channels
    sig = mdl.sig(enc[0])
    lg = torch.full((b_size, m_slots, 1 + m_slots), -math.inf, dtype=dd, device=g.device)
    gg = torch.full((b_size, m_slots, 1 + m_slots), -math.inf, dtype=dd, device=g.device)
    lg[..., 0] = torch.where(act & ok, mdl.ptr0(g)[..., 0].double(), torch.full_like(lxi, -math.inf))
    gg[..., 0] = logg_plain

    wv = geo["pwin_ok"] & ok[pb, pj]
    _iwv = geo["_i_wv"] if "_i_wv" in geo else wv.nonzero().flatten()
    if _iwv.shape[0] > 0:
        b_, j_, i_ = pb[_iwv], pj[_iwv], pi_[_iwv]
        h = mdl.pair_h(g[b_, j_], sig[b_, i_], sig[b_, j_], geo["pG"][_iwv])
        lg_ptr = mdl.ptr(h)[:, 0].double()
        lgf, _ = mdl._pair_logf(
            h,
            geo["pQ"][_iwv],
            geo["pQlo"][_iwv],
            geo["pQhi"][_iwv],
            geo["pt91"][_iwv],
            geo["ppsi"][_iwv],
            geo["pfixed"][_iwv],
            geo["pylo"][_iwv],
            geo["pyhi"][_iwv],
            geo["pQphys"][_iwv],
            geo["pQphyslo"][_iwv],
            geo["pQphyshi"][_iwv],
            geo["pQleft"][_iwv],
            geo["pQright"][_iwv],
            geo["pQwidth"][_iwv],
        )
        lgg = torch.where(geo["pdata_ok"][_iwv], lgf - geo["plogrho"][_iwv], torch.full_like(lgf, -math.inf))
        lg[b_, j_, 1 + i_] = lg_ptr
        gg[b_, j_, 1 + i_] = lgg
        auxsum = auxsum.index_add(0, b_, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))

    lse_l = finite_logsumexp(lg, -1)
    lp = torch.where(act & ok, finite_logsumexp(lg + gg, -1) - torch.where(act & ok, lse_l, 0.0), torch.zeros_like(lxi))

    # ---------------- 3-body tail mixture (fixed dependent, n >= 3)
    lp_pre59 = lp
    tr, ta = geo["trow"], geo["ta"]
    if len(tr):
        n_tail = len(tr)
        tb = ta + 1
        lp_b = lp[tr, tb]
        la, ga = lg[tr, ta], gg[tr, ta] + lp_b[:, None]
        ls_mat = torch.full((n_tail, m_slots), -math.inf, dtype=dd, device=g.device)
        gs_mat = ls_mat.clone()
        sv = geo["swin_ok"] & ok[tr[geo["st"]], ta[geo["st"]]]
        _isv = geo["_i_sv"] if "_i_sv" in geo else sv.nonzero().flatten()
        if _isv.shape[0] > 0:
            st_, si = geo["st"][_isv], geo["si"][_isv]
            bb, aa = tr[st_], ta[st_]
            h = mdl.pair_h(g[bb, aa], sig[bb, si], sig[bb, aa + 1], geo["sG"][_isv])
            lg_ptr = mdl.ptr(h)[:, 0].double()
            lgf, _ = mdl._pair_logf(
                h,
                geo["sQ"][_isv],
                geo["sQlo"][_isv],
                geo["sQhi"][_isv],
                geo["st91"][_isv],
                geo["spsi"][_isv],
                torch.zeros_like(geo["sQ"][_isv], dtype=torch.bool),
                geo["sylo"][_isv],
                geo["syhi"][_isv],
                geo["sQphys"][_isv],
                geo["sQphyslo"][_isv],
                geo["sQphyshi"][_isv],
                geo["sQleft"][_isv],
                geo["sQright"][_isv],
                geo["sQwidth"][_isv],
            )
            qf = qfeat(geo["sQphys"][_isv], geo["sQphyslo"][_isv], geo["sQphyshi"][_isv], qmax=float(mdl.qmax))
            ex = torch.stack((qf[:, 0], geo["syE"][_isv], torch.zeros_like(qf[:, 0])), dim=-1)
            lgf = lgf + mdl._dir_logf(
                h,
                0,
                geo["su"][_isv],
                geo["sphi"][_isv],
                geo["sc"][_isv],
                geo["slogY"][_isv],
                geo["sref"][0][_isv],
                geo["sref"][1][_isv],
                ex,
            )
            lgg = torch.where(geo["sdata_ok"][_isv], lgf - geo["slogrho"][_isv], torch.full_like(lgf, -math.inf))
            ls_mat[st_, si] = lg_ptr
            gs_mat[st_, si] = lgg
            auxsum = auxsum.index_add(0, bb, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))

        lc_mat = torch.full((n_tail, 1), -math.inf, dtype=dd, device=g.device)
        gc_mat = lc_mat.clone()
        cv = geo["cwin"] & ok[tr, ta]
        _icv = geo["_i_cv"] if "_i_cv" in geo else cv.nonzero().flatten()
        if _icv.shape[0] > 0:
            tc = _icv
            bb, aa = tr[tc], ta[tc]
            h = mdl.pair_h(g[bb, aa], sig[bb, aa], sig[bb, aa + 1], geo["cG"][tc])
            lg_ptr = mdl.ptr(h)[:, 0].double()
            qc, qhi = geo["cQ"][tc], geo["cQhi"][tc]
            lq, val = mdl._grid91(
                mdl.q_head, h, qc, torch.zeros_like(qc), qhi, geo["cQleft"][tc], geo["cQright"][tc], geo["cQwidth"][tc]
            )
            lq = torch.where(val, lq, torch.full_like(lq, -math.inf))
            qf = qfeat(geo["cQphys"][tc], torch.zeros_like(qc), geo["cQphyshi"][tc], qmax=float(mdl.qmax))
            ex_c = torch.stack((qf[:, 0], torch.zeros_like(qc), torch.zeros_like(qc)), dim=-1)
            l_c = mdl._dir_logf(
                h, 1, geo["cu"][tc], geo["cphi"][tc], geo["cc"][tc], geo["clogY"][tc], geo["crefC"][0][tc], geo["crefC"][1][tc], ex_c
            )
            cs_c = mdl.std_c(geo["cc"][tc])
            ex_d = torch.stack(
                (cs_c, torch.cos(geo["cphi"][tc] - geo["crefC"][0][tc]), torch.sin(geo["cphi"][tc] - geo["crefC"][0][tc])), dim=-1
            )
            l_d = mdl._dir_logf(
                h, 2, geo["cuD"][tc], geo["cphiD"][tc], geo["ccD"][tc], geo["clogYD"][tc], geo["crefD"][0][tc], geo["crefD"][1][tc], ex_d
            )
            lgg = torch.where(geo["cok"][tc], lq + l_c + l_d - geo["clogrho"][tc], torch.full_like(lq, -math.inf))
            lc_mat[tc, 0] = lg_ptr
            gc_mat[tc, 0] = lgg
            auxsum = auxsum.index_add(0, bb, torch.where(torch.isfinite(lgg), -lgg, torch.zeros_like(lgg)))

        lt_all = torch.cat((la, ls_mat, lc_mat), dim=1)
        gt_all = torch.cat((ga, gs_mat, gc_mat), dim=1)
        lp_tail = finite_logsumexp(lt_all + gt_all, 1) - torch.where(torch.isfinite(lt_all).any(1), finite_logsumexp(lt_all, 1), 0.0)
        lp = lp.index_put((tr, ta), lp_tail).index_put((tr, tb), torch.zeros_like(lp_tail))
        if diag:
            out.update(tail_L=lt_all, tail_G=gt_all)

    total = -lp.sum(1)
    out.update(
        lp_split=lp,
        Lg=lg,
        Gg=gg,
        logg_plain=logg_plain,
        lp_pre59=lp_pre59,
        g59=g,
        sig59=sig,
        c63=dict(g=g, tokens=tokens, s=s, zs=zs, cs=cs, zpres=zpres, act=act, slot=enc[2]),
    )
    return (total + aux * auxsum if aux else total), out


def terms61_forward(
    mdl: Any,
    enc: tuple[torch.Tensor, ...],
    geo: dict[str, Any],
    out: dict[str, Any],
    c: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact composite-group split/excess term log-densities (flattened pret62._terms61 + nll91.groups)."""
    g, sig = out["g59"], out["sig59"]
    lp = out["lp_split"]
    _, mb = lp.shape
    dev, dd = g.device, torch.float64
    az, _ = mdl.absent()
    nt = int(c["NT"])
    ls = torch.full((nt,), -math.inf, dtype=dd, device=dev)
    info: dict[str, Any] = {}
    if not nt:
        return ls, info

    vi = c["t_ok"].nonzero().flatten()
    if len(vi) == 0:
        return ls, info
    tb, tj = c["t_b"][vi], c["t_j"][vi]
    gt = mdl._grole(g[tb, tj], c["t_role"][vi])
    zpres, hp = c["t_zpres"][vi], c["t_hp"][vi]
    zs = torch.where(zpres, mdl.std_z(c["t_z"][vi]), torch.full_like(c["t_z"][vi], az))
    cs = mdl.std_c(c["t_c"][vi])
    lxi = torch.zeros(len(vi), dtype=dd, device=dev)

    ih = hp.nonzero().flatten()
    if len(ih):
        v, valid = mdl._grid91(
            mdl.xi_head,
            gt[ih],
            c["t_xi"][vi][ih],
            c["t_xlo"][vi][ih],
            c["t_xhi"][vi][ih],
            c["t_xleft"][vi][ih],
            c["t_xright"][vi][ih],
            c["t_xwidth"][vi][ih],
        )
        lxi = lxi.index_put((ih,), torch.where(valid, v, torch.full_like(v, -math.inf)))

    remx_vi = c["t_remx"][vi] if "t_remx" in c else torch.zeros_like(zpres)
    im = (zpres & ~hp & ~remx_vi).nonzero().flatten()
    if len(im):
        k_ = vi[im]
        v = mdl._z91(gt[im], c["t_z91"][k_], c["t_zorigin"][k_], c["t_zlo"][k_], c["t_zhi"][k_])
        okz = torch.isfinite(v)
        lxi = lxi.index_put((im,), torch.where(okz, v, torch.full_like(v, -math.inf)))

    if "t_xs2" in c:
        ir = remx_vi.nonzero().flatten()
        if len(ir):
            k_ = vi[ir]
            gtr = mdl._grole(g[tb[ir], tj[ir]], c["t_rolex2"][k_])
            h_r = mdl._hX(
                gtr,
                sig,
                tb[ir],
                tj[ir],
                c["t_xbits2"][k_],
                c["t_gbits2"][k_],
                c["t_xfeat2"][k_],
                mb,
                cls=mdl._xcls_tf(c, "t_xcls2", k_),
            )
            lr_, vr_ = mdl._grid91(
                mdl.xs_head,
                h_r,
                c["t_xs2"][k_],
                torch.zeros_like(c["t_xs2"][k_]),
                c["t_xshi2"][k_],
                c["t_xs2left"][k_],
                c["t_xs2right"][k_],
                c["t_xs2width"][k_],
            )
            lxi = lxi.index_put(
                (ir,),
                torch.where(vr_ & zpres[ir] & ~hp[ir], lr_.double() + c["t_xlogjac2"][k_], torch.full_like(lr_.double(), -math.inf)),
            )

    lf = (
        torch.where(zpres, lxi, torch.zeros_like(lxi))
        + mdl._split_logf(gt, zs, cs, c["t_logY"][vi], c["t_refp"][vi], c["t_refr"][vi], c["t_phi"][vi], c["t_clo"][vi], c["t_chi"][vi])
        - c["t_logrho"][vi]
    )

    icp = c["t_comp"][vi].nonzero().flatten()
    if len(icp):
        k_ = vi[icp]
        gtx = mdl._grole(g[tb[icp], tj[icp]], c["t_rolex"][k_])
        h_x = mdl._hX(
            gtx,
            sig,
            tb[icp],
            tj[icp],
            c["t_xbits"][k_],
            c["t_gbits"][k_],
            c["t_xfeat"][k_],
            mb,
            cls=mdl._xcls_tf(c, "t_xcls", k_),
        )
        lx, vx = mdl._grid91(
            mdl.xs_head,
            h_x,
            c["t_xs"][k_],
            torch.zeros_like(c["t_xs"][k_]),
            c["t_xshi"][k_],
            c["t_xsleft"][k_],
            c["t_xsright"][k_],
            c["t_xswidth"][k_],
        )
        lx = torch.where(vx, lx.double(), torch.full_like(lx.double(), -math.inf)) + c["t_xlogjac"][k_] - torch.log(2.0 * c["t_Mo"][k_])
        lf = lf.index_put((icp,), lf[icp] + lx)
        info["c61_lx"] = torch.full((nt,), math.nan, dtype=dd, device=dev).index_put((k_,), lx.detach())

    lf = torch.where(torch.isnan(lf), torch.full_like(lf, -math.inf), lf)
    ls = ls.index_put((vi,), lf)
    return ls, info


def chooser_logp_forward(
    mdl: Any,
    out: dict[str, Any],
    geo: dict[str, Any],
    o: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact object-step chooser log-probability per decision and per row."""
    b_size = int(out["lp_split"].shape[0])
    dev = out["lp_split"].device
    if int(o["o_n"]) == 0:
        out["cls65_model"] = torch.zeros(mdl.ch63.n_extra, dtype=torch.float64, device=dev)
        return torch.zeros(0, dtype=torch.float64, device=dev), torch.zeros(b_size, dtype=torch.float64, device=dev)
    assert int(o["ncat"]) == mdl.ch63.n_types

    fast_ch = mdl.__dict__.get("_m2_fast_chooser_exec")
    if fast_ch is not None and not mdl.__dict__.get("_val59", False):
        c63 = out["c63"]
        m_slots = int(c63["g"].shape[1])
        lp, row, cls65_model = fast_ch(
            c63["g"],
            c63["tokens"],
            c63["s"],
            c63["slot"],
            c63["zs"],
            c63["cs"],
            c63["zpres"],
            c63["act"],
            geo["c63cls"][:, :m_slots],
            geo["rec"],
            geo["frame"][..., 2],
            geo["Mj"],
            geo["m"],
            geo["A"],
            o["o_b"],
            o["o_j"],
            o["o_cnt"],
            o["o_tgt"],
            vocab_tensor("top", dev),
        )
        out["cls65_model"] = cls65_model
        return lp, row

    logits, cnt = tf_chooser_logits(mdl, out, geo, o["o_b"], o["o_j"])
    cls_adm = (vocab_tensor("top", dev)[None] <= o["o_cnt"][:, None, :]).all(-1)
    if mdl.mask_classes:
        cls_adm = torch.zeros_like(cls_adm)
    adm = torch.cat((cnt > 0, cls_adm), dim=1)
    lsm = masked_log_softmax(logits, adm)
    lp = lsm.gather(1, o["o_tgt"][:, None])[:, 0]
    row = torch.zeros(b_size, dtype=torch.float64, device=dev).index_add(0, o["o_b"], lp)
    with torch.no_grad():
        pr = torch.exp(lsm.detach())[:, mdl.ch63.n_types :]
        out["cls65_model"] = torch.nan_to_num(pr, nan=0.0).sum(0)
    return lp, row


def k91_nll(
    mdl: Any,
    enc: tuple[torch.Tensor, ...],
    geo: dict[str, Any],
    *,
    aux: float = 0.0,
    diag: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Top-level K91 NLL returning ``(total_nll [B], info_dict)`` with zero geo mutation leaks."""
    f_comp = mdl.__dict__.get("_nll51c")
    c = geo.pop("c62", None)
    o = geo.pop("c63o", None)
    geo.pop("c61", None)
    try:
        if f_comp is not None and not mdl.__dict__.get("_val59", False):
            total, out = f_comp(enc, geo, aux=aux)
        else:
            total, out = nll51_forward(mdl, enc, geo, aux=aux, diag=diag)
    finally:
        if c is not None:
            geo["c62"] = c
        if o is not None:
            geo["c63o"] = o

    assert o is not None, "K91 geometry lacks object steps ('c63o')"
    lpo, lch = chooser_logp_forward(mdl, out, geo, o)
    out["o63_lp"] = lpo
    out["ce63"] = -lch
    kin = -out["lp_split"].sum(1)
    if c is not None and bool(c["has_grp"].any()):
        lp, lpt = out["lp_split"], out["lp_pre59"]
        b_size = int(lp.shape[0])
        dev, dd = lp.device, torch.float64
        ls, info = terms61_forward(mdl, enc, geo, out, c)
        tv = torch.cat((torch.zeros(1, dtype=dd, device=dev), lp.double().reshape(-1), lpt.double().reshape(-1), ls))
        kr = c["path_ref"] < tv.shape[0]
        logp = torch.zeros(b_size, dtype=dd, device=dev).index_add(0, c["path_row"][kr], tv[c["path_ref"][kr]])
        kin = torch.where(c["has_grp"], -logp, kin)
        total = torch.where(c["has_grp"], total - (-lp.sum(1)) - logp, total)
        out.update(info)
        out.update(c63_ls=ls, c63_logp=logp)
    out["kin63"] = kin
    out["nll59"] = kin - lch
    return total - lch, out


__all__ = [
    "chooser_logp_forward",
    "finite_logsumexp",
    "grid91_score",
    "k91_nll",
    "nll51_forward",
    "qfeat",
    "ref_vec",
    "sigmean",
    "terms61_forward",
]
