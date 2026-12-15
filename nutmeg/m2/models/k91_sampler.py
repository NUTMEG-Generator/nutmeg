"""Flat K91 precision91 v9 ancestral sampler (width-polymorphic 64/128-bit masks)."""
from __future__ import annotations

import math
from typing import Any

import torch

from ..charts import chart91 as H
from ..charts import geom91 as G91
from ..charts.geom_base import (
    LAM,
    TINY,
    b_fourier,
    b_scalar,
    boost_matrix,
    direction_from_mercator,
    emit,
    frame,
    inverse_boost_matrix,
    pair_features,
    ref_dir,
    step_rec,
    step_wl,
    two_body,
)
from ..charts.geom_base import setup as chart_setup
from ..charts.recoil91 import (
    carried_excess,
    emit_terminal_zero_floor,
    encode_massive_remnant,
    encode_terminal_photon,
    partner_sample_bounded,
)
from .k91_nll import qfeat, ref_vec
from .k91_sampler_ops import (
    NS_MAX,
    SEED_C63,
    _composite_win91,
    _decode_two_body91,
    _draw_dir91,
    _draw_pair91,
    _emission_features91,
    _partner_win91,
    _plain_direction91,
    _pool_sample,
    _qc_args91,
    _radial_draw91,
)
from .k91_session import _SamplerSession
from .trunk90 import canonicalize_enc_chart, count_encode, to_standard


def _emit_tail91(mdl, is_swap, is_comp, ch, i_cnt, swaps, comp, g, p, ru, mu, ek, refp, refr, m, n, kmag, ptot, stats, gen, j):
    def _tail_stats(rows, b, partner, fail, exhaustion, tail, lo, hi):
        stats["vm_exhausted"][rows] += exhaustion
        stats["fail"][rows] |= fail
        bad = torch.zeros_like(stats["fail"])
        bad[rows] = fail
        stats["_note"](bad, 8 + tail, j)
        stats["partner"][rows, b] = partner
        stats["tail"][rows] = tail
        stats["win_lo"][rows, b], stats["win_hi"][rows, b] = lo, hi

    if bool(is_swap.any()):
        sel = (is_swap[swaps["bi"]] & (ch[swaps["bi"]] - 1 - i_cnt == swaps["ii"])).nonzero().flatten()
        bi, ii = swaps["bi"][sel], swaps["ii"][sel]
        b, d = n[bi] - 2, n[bi] - 1
        ma, mb, md = m[bi, j], m[bi, b], m[bi, d]
        fixed = torch.zeros_like(ma, dtype=torch.bool)
        h = swaps["h"][sel]
        dec, qf, ye, exh, okq = _draw_pair91(mdl, h, ru[bi], mu[bi], p[bi, ii], m[bi, ii], mb, ma + md, fixed, H.emission_exponent(ma), gen)
        threshold = ma + md
        excess, mp = H.mass_excess(dec["above"] / 2.0, threshold)
        q = torch.einsum("nij,nj->ni", inverse_boost_matrix(ru[bi], mu[bi]), dec["pj"])
        erec = torch.hypot(mp, dec["p"])
        rp_v = torch.einsum("nij,nj->ni", boost_matrix(ru[bi], mu[bi]), torch.cat((erec[:, None], -q[:, 1:]), dim=-1))
        ok_parent = dec["ok"] & okq & ~exh & (mp > 0) & torch.isfinite(rp_v).all(-1)
        safe_rp = torch.zeros_like(rp_v)
        safe_rp[:, 0] = 1.0
        rp_v = torch.where(ok_parent[:, None], rp_v, safe_rp)
        mp = torch.where(ok_parent, mp, 1.0)
        rp, rr = ref_dir(inverse_boost_matrix(rp_v, mp), frame(rp_v, mp), ptot[bi])
        y_val = 4.0 * G91.kdot91(kmag[bi], rp_v, mp) * H.pstar(excess, ma, md) / (mp * LAM)
        u, ph, _, exh2 = _draw_dir91(mdl, h, 0, y_val.log(), rp, rr, torch.stack((qf[:, 0], ye, torch.zeros_like(ye)), dim=-1), gen)
        pa, pd, ps = _decode_two_body91(rp_v, mp, ma, md, excess, u, ph)
        p[bi, j], p[bi, b], p[bi, d] = pa, dec["pj"], pd
        fail = ~ok_parent | exh2 | ~(ps > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pd).all(-1)
        _tail_stats(bi, b, ii, fail, exh.long() + exh2.long(), 1, dec["m_lo"], dec["m_hi"])

    if bool(is_comp.any()):
        k = is_comp[comp["tb"]].nonzero().flatten()
        bi = comp["tb"][k]
        b, d = n[bi] - 2, n[bi] - 1
        ma, mb, md = m[bi, j], m[bi, b], m[bi, d]
        h, kapa = comp["h"][k], comp["kapa"][k]
        args = _qc_args91(mdl, kapa, ma, mb)
        q_val, okq, qleft, qright = partner_sample_bounded(mdl.q_head, h, args, gen)
        mc_val = ma + mb + q_val
        psc = H.pstar(qright, mc_val, md)
        yc = 4.0 * ek[bi] * psc / LAM
        qf = qfeat(q_val, torch.zeros_like(q_val), kapa, qmax=float(mdl.qmax))
        uc, phc, csc, e1 = _draw_dir91(mdl, h, 1, yc.log(), refp[bi], refr[bi], torch.stack((qf[:, 0], torch.zeros_like(q_val), torch.zeros_like(q_val)), dim=-1), gen)
        c_vec, pd, psc = _decode_two_body91(ru[bi], mu[bi], mc_val, md, qright, uc, phc)
        ok_c = okq & (psc > 0) & (qleft > 0) & (qright > 0) & (mc_val > 0) & ~e1 & torch.isfinite(c_vec).all(-1)
        safe_c = torch.zeros_like(c_vec)
        safe_c[:, 0] = 1.0
        c_vec = torch.where(ok_c[:, None], c_vec, safe_c)
        mc_val = torch.where(ok_c, mc_val, 1.0)
        rp, rr = ref_dir(inverse_boost_matrix(c_vec, mc_val), frame(c_vec, mc_val), ptot[bi])
        yd = 4.0 * G91.kdot91(kmag[bi], c_vec, mc_val) * H.pstar_over_mass(q_val, ma, mb) / LAM
        extra = torch.stack((csc, (phc - refp[bi]).cos(), (phc - refp[bi]).sin()), dim=-1)
        ud, phd, _, e2 = _draw_dir91(mdl, h, 2, yd.log(), rp, rr, extra, gen)
        pa, pb, psd = _decode_two_body91(c_vec, mc_val, ma, mb, q_val, ud, phd)
        p[bi, j], p[bi, b], p[bi, d] = pa, pb, pd
        fail = ~ok_c | e2 | ~(psd > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pb).all(-1) | ~torch.isfinite(pd).all(-1)
        _tail_stats(bi, b, j, fail, e1.long() + e2.long(), 2, ma + mb, ma + mb + kapa)


@torch.no_grad()
def k91_sample(
    mdl: Any,
    enc: tuple[torch.Tensor, ...],
    chart: dict[str, Any],
    gen_ch: torch.Generator,
    gen_x: torch.Generator,
    *,
    gen_c63: torch.Generator | None = None,
    force63: torch.Tensor | None = None,
    canon: bool = True,
    extra_arrays: list[torch.Tensor] | None = None,
    prefix_p: torch.Tensor | None = None,
    prefix_J: torch.Tensor | None = None,
    force_ch: torch.Tensor | None = None,
    stop_after: bool = False,
    standard_order: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Ancestral K91 precision91 v9 sampler returning ``(p_cm [B, M, 4], stats)``."""
    if "classes" in chart and chart["classes"].dtype != torch.long:
        chart = dict(chart, classes=chart["classes"].long())
    if gen_c63 is None:
        gen_c63 = torch.Generator(device=gen_ch.device).manual_seed(gen_ch.initial_seed() + SEED_C63)
    cls_in = chart["classes"]
    b_size, m_slots = int(enc[1].shape[0]), int(enc[1].shape[1])
    dev = enc[1].device
    dd = torch.float64
    perm0 = torch.arange(m_slots, device=dev)[None].expand(b_size, m_slots)
    if canon:
        enc, chart, perm0 = canonicalize_enc_chart(enc, chart)

    z_vec = mdl._extract_trunk_z(enc)
    tokens, s = count_encode(mdl.encoder, enc, chart["classes"]) if (mdl.c63 and mdl.count_enc) else mdl.encoder(*enc)
    mask = chart["slot_mask"].bool()
    n = mask.sum(1)
    r = torch.arange(b_size, device=dev)
    dep = (n - 1).clamp_min(0)
    st = chart_setup(chart["fixed"].double(), chart["lower"].double(), chart["variable"].bool(), chart["reference"].double(), mask)
    m, lo, an, var = st["m"], st["lo"], st["an"], st["variable"]
    var_dep = var[r, dep] & (n > 1)
    w, kmag = chart["W"].double(), chart["kmag"].double()
    ptot = torch.zeros(b_size, 4, dtype=dd, device=dev)
    ptot[:, 0] = w
    p = torch.zeros(b_size, m_slots, 4, dtype=dd, device=dev)
    p[:, 0] = torch.where((n == 1)[:, None], ptot, p[:, 0])
    r_cur, mc = ptot.clone(), w.clone()
    done = n <= 1
    pj_arr = torch.full((b_size,), -1, dtype=torch.long, device=dev) if prefix_J is None else prefix_J.to(dev)
    sig = mdl.sig(enc[0]) if mdl.partners else None
    az, _ = mdl.absent()
    prev = torch.zeros(b_size, 4, device=dev, dtype=mdl.dt)
    prevphi = torch.zeros(b_size, device=dev, dtype=dd)
    hidden = None
    qmat = torch.full((b_size, m_slots, m_slots), math.inf, dtype=dd, device=dev)
    stats: dict[str, Any] = dict(
        channel=torch.full((b_size, m_slots), -1, dtype=torch.long, device=dev),
        partner=torch.full((b_size, m_slots), -1, dtype=torch.long, device=dev),
        win_lo=torch.full((b_size, m_slots), math.nan, dtype=dd, device=dev),
        win_hi=torch.full((b_size, m_slots), math.nan, dtype=dd, device=dev),
        fail=torch.zeros(b_size, dtype=torch.bool, device=dev),
        vm_exhausted=torch.zeros(b_size, dtype=torch.long, device=dev),
        tail=torch.full((b_size,), -1, dtype=torch.long, device=dev),
        fail_split=torch.full((b_size,), -1, dtype=torch.long, device=dev),
        fail_kind=torch.zeros(b_size, dtype=torch.long, device=dev),
        cluster_bits=torch.zeros(b_size, m_slots, dtype=torch.int64, device=dev),
        remnant_energy_rounding91=torch.zeros_like(w),
        zero_floor_displacement91=torch.zeros_like(w),
        internal_recoil_displacement91=torch.zeros_like(w),
    )

    def note(mask_, kind_, j_):
        new = mask_ & (stats["fail_split"] < 0)
        stats["fail_split"] = torch.where(new, torch.full_like(stats["fail_split"], j_), stats["fail_split"])
        stats["fail_kind"] = torch.where(new, torch.full_like(stats["fail_kind"], kind_), stats["fail_kind"])

    stats["_note"] = note
    previous_floor91 = torch.full_like(w, torch.nan)
    sampled_gap91 = torch.full_like(w, torch.nan)

    sess = _SamplerSession(
        mdl, st, tokens, s, sig, chart, mask, n, m, var_dep, gen_ch, gen_c63, st["m_anchor"].double()[r, dep], stats,
        force63=force63, extra_arrays=extra_arrays, k90_mem=mdl.k90_memory(enc), z_vec=z_vec, lepton_mask=chart.get("lepton_mask"),
    )
    jj = torch.arange(m_slots, device=dev)
    max_splits = max(int((n - 1).max()), 0) if b_size > 0 else 0

    for j in range(max_splits):
        act = (j <= n - 2) & ~done
        if not bool(act.any()):
            break
        last = j == n - 2
        fixed_e = last & ~var_dep
        zpres = act & ~fixed_e
        forced = act & (j < pj_arr)
        drawn = act & ~forced

        sess.c63_step(j, act, mc, w, kmag, p, mask, n, prev, tokens, st)
        mj, loj, aj = m[:, j], lo[:, j], an[:, j]
        fiber91 = G91.suffix_fiber(m, mask, var_dep)[:, j]
        ru = torch.where(act[:, None], r_cur, ptot)
        mu = torch.where(act, mc, w)
        lj, bj, lb = inverse_boost_matrix(ru, mu), frame(ru, mu), boost_matrix(ru, mu)
        raw_gap91 = mu - mj - loj
        kap, _ = carried_excess(raw_gap91, mu, mj + loj, previous_floor91, sampled_gap91)
        ek = G91.kdot91(kmag, ru, mu) / mu
        b_budget = mu - mj - aj
        frame_v = torch.stack((b_scalar(b_budget.double()), torch.log(ek.clamp_min(1e-9)), torch.log(mu.clamp_min(1e-9))), dim=-1)
        refp, refr = ref_dir(lj, bj, ptot)
        ref, refw = ref_vec(refp, refr)
        extra = torch.cat((refw[:, None], (torch.log(refr + 1e-6) / 5.0)[:, None], torch.stack((torch.cos(prevphi), torch.sin(prevphi)), dim=-1) * (j > 0)), dim=-1).to(mdl.dt)
        x = torch.cat((tokens[:, j] + mdl.role.weight[0], mdl.step.weight[j].expand(b_size, -1), s, prev, frame_v.to(mdl.dt), extra), dim=-1)

        f_parts = [step_rec(p, j, mask, n, w, kmag)]
        if mdl.e50:
            f_parts.append(b_fourier(b_budget.double()))
        if mdl.w50:
            ls_s, lok_s = sess.lep_smp
            f_parts.append(step_wl(p, j, w, kmag, ls_s, lok_s))
        xin = torch.cat((x, torch.cat(f_parts, dim=-1).to(mdl.dt)), dim=-1)[:, None]
        h_, hidden = mdl._call_trunk(xin, hidden, sess.k90_mem[0], sess.k90_mem[1], z_vec=sess.z_vec)
        g = h_[:, 0]
        sess.c63_g = g
        forced, drawn = sess.c59_hook(g, j, act, forced, drawn, p, r_cur, m, n, mask, var_dep, w, kmag, mu, mj, loj, aj, ptot, stats)

        e_out = torch.zeros(b_size, dtype=dd, device=dev)
        ps = torch.zeros_like(e_out)
        nb = torch.zeros(b_size, 3, dtype=dd, device=dev)
        nb[:, 2] = 1.0
        m_next = torch.where(fixed_e, m[r, dep], torch.ones_like(e_out))
        fail = torch.zeros(b_size, dtype=torch.bool, device=dev)
        em_above = torch.full_like(e_out, torch.nan)
        em_up = torch.full_like(e_out, torch.nan)

        if bool(forced.any()):
            fq = forced.nonzero().flatten()
            q = torch.einsum("nxy,ny->nx", lj[fq], sess.c59_src(prefix_p, fq, j))
            v = torch.einsum("nyx,ny->nx", bj[fq], q[:, 1:])
            pn = v.norm(dim=-1)
            e_out[fq], ps[fq], nb[fq] = q[:, 0], pn, v / pn.clamp_min(TINY)[:, None]
            span = (kap[fq] * (kap[fq] + 2.0 * loj[fq])).clamp_min(0.0)
            up = 2.0 * mu[fq] * pn.square() / (q[:, 0] + mj[fq]).clamp_min(TINY)
            m_next[fq] = torch.where(zpres[fq], (loj[fq].square() + (span - up).clamp_min(0.0)).sqrt(), m[fq, dep[fq]])
            stats["channel"][fq, j] = -2

        i_cnt = j
        cand = [mdl.ptr0(g).double() if mdl.partners else torch.zeros(b_size, 1, dtype=dd, device=dev)]
        pairs = swaps = comp = None
        if mdl.partners and i_cnt > 0:
            pr = (jj[None, :i_cnt] < j) & mask[:, :i_cnt] & drawn[:, None]
            bi, ii = pr.nonzero(as_tuple=True)
            gm = G91.partner_geometry91(ru[bi], mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi], fixed_e[bi], kinetic_excess=kap[bi])
            qlo, qhi = gm["Qlo"], gm["Qhi"]
            qmin = qmat[bi, ii, :i_cnt].masked_fill(jj[None, :i_cnt] == ii[:, None], math.inf).amin(1)
            gf = pair_features(gm["w"], gm["Ep"], gm["v"][:, 2] / gm["w"].clamp_min(TINY), qlo, qhi, gm["Emax"], mj[bi], mu[bi], kap[bi], fixed_e[bi], 0.0, 0.0, (j - ii).to(dd), qmin, m[bi, ii] > 0, mj[bi] > 0, qmax=float(mdl.qmax))
            win = _partner_win91(mdl, gm, m[bi, ii], mj[bi], fixed_e[bi], fiber91[bi])
            h = mdl.pair_h(g[bi], sig[bi, ii], sig[bi, j], gf)
            lp_ = torch.full((b_size, i_cnt), -math.inf, dtype=dd, device=dev)
            lp_[bi, ii] = torch.where(win, mdl.ptr(h)[:, 0].double(), torch.full_like(qlo, -math.inf))
            cand.append(lp_)
            pairs = dict(bi=bi, ii=ii, Qlo=qlo, Qhi=qhi, h=h)
        else:
            cand.append(torch.full((b_size, i_cnt), -math.inf, dtype=dd, device=dev))

        tailrow = drawn & (~var_dep) & (n >= 3) & (j == n - 3)
        if mdl.partners and bool(tailrow.any()):
            a = j
            ls_mat = torch.full((b_size, a), -math.inf, dtype=dd, device=dev)
            if a > 0:
                pr = (jj[None, :a] < a) & mask[:, :a] & tailrow[:, None]
                bi, ii = pr.nonzero(as_tuple=True)
                if len(bi):
                    b_, d_ = n[bi] - 2, n[bi] - 1
                    mb, md, ma = m[bi, b_], m[bi, d_], m[bi, a]
                    gm = G91.partner_geometry91(ru[bi], mu[bi], p[bi, ii], m[bi, ii], mb, ma + md, torch.zeros_like(mb, dtype=torch.bool), kinetic_excess=kap[bi])
                    qlo, qhi = gm["Qlo"], gm["Qhi"]
                    qmin = qmat[bi, ii, :a].masked_fill(jj[None, :a] == ii[:, None], math.inf).amin(1)
                    gf = pair_features(gm["w"], gm["Ep"], gm["v"][:, 2] / gm["w"].clamp_min(TINY), qlo, qhi, gm["Emax"], mb, mu[bi], kap[bi], torch.zeros_like(mb, dtype=torch.bool), 1.0, 0.0, (b_ - ii).to(dd), qmin, m[bi, ii] > 0, mb > 0, qmax=float(mdl.qmax))
                    win = _partner_win91(mdl, gm, m[bi, ii], mb, torch.zeros_like(mb, dtype=torch.bool), H.emission_exponent(ma))
                    h = mdl.pair_h(g[bi], sig[bi, ii], sig[bi, b_], gf)
                    ls_mat[bi, ii] = torch.where(win, mdl.ptr(h)[:, 0].double(), torch.full_like(qlo, -math.inf))
                    swaps = dict(bi=bi, ii=ii, Qlo=qlo, Qhi=qhi, h=h)
            cand.append(ls_mat)
            tb = tailrow.nonzero().flatten()
            b_, _ = n[tb] - 2, n[tb] - 1
            ma, mb = m[tb, j], m[tb, b_]
            kapa = kap[tb]
            h = mdl.pair_h(g[tb], sig[tb, j], sig[tb, b_], G91.comp_features(mu[tb], kapa, ma, mb, qmax=float(mdl.qmax)))
            lc_mat = torch.full((b_size, 1), -math.inf, dtype=dd, device=dev)
            lc_mat[tb, 0] = torch.where(_composite_win91(mdl, kapa, ma, mb), mdl.ptr(h)[:, 0].double(), torch.full_like(kapa, -math.inf))
            cand.append(lc_mat)
            comp = dict(tb=tb, h=h, kapa=kapa)

        lall = torch.cat(cand, dim=1)
        idx = torch.arange(lall.shape[1], device=dev)[None]
        if force_ch is not None:
            lall = torch.where(idx == force_ch[:, None].to(dev), torch.zeros_like(lall), torch.full_like(lall, -math.inf))
        lall = torch.where(drawn[:, None], lall, torch.where(idx == 0, 0.0, -math.inf).to(dd))
        probs = torch.softmax(lall, -1)
        if not bool(torch.isfinite(probs).all()):
            bad_r = (~torch.isfinite(probs).all(1)).nonzero().flatten()
            raise RuntimeError(f"Nonfinite channel logits split {j} rows {bad_r[:8].tolist()}")
        ch = torch.multinomial(probs, 1, generator=gen_ch)[:, 0]
        is_plain = drawn & (ch == 0)
        is_pair = drawn & (ch >= 1) & (ch <= i_cnt)
        is_swap = (drawn & (ch > i_cnt) & (ch <= 2 * i_cnt)) if comp is not None else torch.zeros_like(act)
        is_comp = (drawn & (ch == 2 * i_cnt + 1)) if comp is not None else torch.zeros_like(act)
        code = torch.where(is_plain, 0, torch.where(is_pair, 1, torch.where(is_swap, 2, 3)))
        stats["channel"][:, j] = torch.where(drawn, code, stats["channel"][:, j])

        if bool(is_plain.any()):
            ip = is_plain.nonzero().flatten()
            zp = zpres[ip]
            hpm = zp if mdl.z_mode == "c2f_all" else (zp & (last & var_dep)[ip])
            above, up, zraw, valid = _radial_draw91(mdl, g[ip], mu[ip], mj[ip], loj[ip], aj[ip], kap[ip], m[ip, dep[ip]], zp, hpm, fiber91[ip], gen_x)
            mn = torch.where(zp, (loj[ip].square() + above.clamp_min(0.0)).sqrt(), m[ip, dep[ip]])
            es, pss = two_body(mu[ip], mj[ip], up.clamp_min(0.0))
            zsj = torch.where(zp, mdl.std_z(zraw), torch.full_like(zraw, az))
            y_val = 4.0 * ek[ip] * pss / LAM
            u, ph, exh, okc = _plain_direction91(mdl, g[ip], zsj, y_val, ref[ip], refw[ip], _pool_sample(mdl, g[ip], tokens[ip], p[ip], lj[ip], bj[ip], j, mask[ip]), gen_x)
            stats["vm_exhausted"][ip] += exh.long()
            e_out[ip], ps[ip], nb[ip], m_next[ip] = es, pss, direction_from_mercator(u, ph), mn
            em_above[ip], em_up[ip] = above, up
            fail[ip] = ~valid | ~okc | exh
            for kind_, bad_ in ((1, ~valid), (4, ~okc), (13, exh)):
                mk = torch.zeros(b_size, dtype=torch.bool, device=dev)
                mk[ip] = bad_
                note(mk, kind_, j)

        if bool(is_pair.any()):
            sel = (is_pair[pairs["bi"]] & (ch[pairs["bi"]] - 1 == pairs["ii"])).nonzero().flatten()
            bi, ii = pairs["bi"][sel], pairs["ii"][sel]
            dec, _, _, exh, okq = _draw_pair91(mdl, pairs["h"][sel], ru[bi], mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi], fixed_e[bi], fiber91[bi], gen_x, kinetic_excess=kap[bi])
            stats["vm_exhausted"][bi] += exh.long()
            em_above[bi] = dec["above"]
            em_up[bi] = 2.0 * mu[bi] * dec["p"].square() / (dec["E"] + mj[bi]).clamp_min(TINY)
            q = torch.einsum("nxy,ny->nx", lj[bi], dec["pj"])
            v = torch.einsum("nyx,ny->nx", bj[bi], q[:, 1:])
            e_out[bi], ps[bi], nb[bi] = dec["E"], dec["p"], v / v.norm(dim=-1).clamp_min(TINY)[:, None]
            m_next[bi] = torch.where(fixed_e[bi], m[bi, dep[bi]], (loj[bi].square() + dec["above"].clamp_min(0.0)).sqrt())
            fail[bi] = ~dec["ok"] | ~okq | exh
            for kind_, bad_ in ((5, ~dec["ok"]), (6, ~okq), (13, exh)):
                mk = torch.zeros(b_size, dtype=torch.bool, device=dev)
                mk[bi] = bad_
                note(mk, kind_, j)
            stats["partner"][bi, j] = ii
            stats["win_lo"][bi, j], stats["win_hi"][bi, j] = dec["m_lo"], dec["m_hi"]

        em = forced | is_plain | is_pair
        if bool(em.any()):
            pj_v, rec_v = emit(lb, bj, mu, mj, m_next, e_out, ps, nb)
            pj_v = encode_terminal_photon(pj_v, mj, loj, em & last & var_dep & ~fail)
            raw_int = rec_v
            rec_v = emit_terminal_zero_floor(rec_v, lb, bj, nb, mu, mj, m_next, ps, loj, em & ~last & ~fail)
            stats["internal_recoil_displacement91"] = torch.maximum(stats["internal_recoil_displacement91"], (rec_v - raw_int).abs().amax(1))
            zero_orig = rec_v
            rec_v = emit_terminal_zero_floor(rec_v, lb, bj, nb, mu, mj, m_next, ps, loj, em & last & var_dep & ~fail)
            stats["zero_floor_displacement91"] = torch.maximum(stats["zero_floor_displacement91"], (rec_v - zero_orig).abs().amax(1))
            before_e = rec_v[:, 0]
            rec_v = encode_massive_remnant(rec_v, loj, em_above, em & last & var_dep & ~fail)
            stats["remnant_energy_rounding91"] = torch.maximum(stats["remnant_energy_rounding91"], (rec_v[:, 0] - before_e).abs())

            p[:, j] = torch.where(em[:, None], pj_v, p[:, j])
            p[r, dep] = torch.where((em & last)[:, None], rec_v, p[r, dep])
            feat, ph_, valid91 = _emission_features91(mdl, nb, ps, e_out, m_next, mj, loj, aj, mu, ek, kap, zpres, last & var_dep, fiber91, az, em_above, em_up)
            fail |= em & ~valid91
            note(em & ~valid91, 2, j)
            prev = torch.where(em[:, None], feat, prev)
            prevphi = torch.where(em, ph_ - refp, prevphi)
            bad = em & (fail | ~torch.isfinite(pj_v).all(1) | ~torch.isfinite(rec_v).all(1) | (~last & ~(m_next > 0)))
            note(em & (~torch.isfinite(pj_v).all(1) | ~torch.isfinite(rec_v).all(1)), 7, j)
            note(em & ~last & ~(m_next > 0), 8, j)
            r_cur = torch.where((em & ~bad)[:, None], rec_v, r_cur)
            gap = em_above / (m_next + loj).clamp_min(TINY)
            sampled_gap91 = torch.where(em & ~bad, gap, sampled_gap91)
            previous_floor91 = torch.where(em & ~bad, loj, previous_floor91)
            mc = torch.where(em & ~bad, m_next, mc)
            stats["fail"] |= bad
            done = done | bad
            if j > 0:
                qn, _ = G91.pair_excess91_vec(p[:, j : j + 1], p[:, :j], m[:, j : j + 1], m[:, :j])
                upd = em[:, None] & mask[:, :j]
                qmat[:, j, :j] = torch.where(upd, qn, qmat[:, j, :j])
                qmat[:, :j, j] = torch.where(upd, qn, qmat[:, :j, j])

        if comp is not None and bool((is_swap | is_comp).any()):
            _emit_tail91(mdl, is_swap, is_comp, ch, i_cnt, swaps, comp, g, p, ru, mu, ek, refp, refr, m, n, kmag, ptot, stats, gen_x, j)
            done = done | is_swap | is_comp
        if stop_after:
            done = done | (drawn & (j >= pj_arr) & (pj_arr >= 0))

    stats.pop("_note", None)
    p = p.masked_fill(~mask[..., None], 0.0)
    stats["c63_cls"] = sess.c63["cls"]
    stats["c63_perm"] = perm0.gather(1, sess.c63["perm"])
    stats["c63_lq"] = sess.c63["lq"]
    stats["c63_ndec"] = sess.c63["ndec"]
    stats["c63_chosen"] = sess.c63["chosen"]
    stats["c63_lq_alt"] = sess.c63["lq_alt"]
    if standard_order:
        return to_standard(p, stats, cls_in[:, : p.shape[1]], chart["slot_mask"][:, : p.shape[1]])
    return p, stats


__all__ = ["NS_MAX", "SEED_C63", "k91_sample"]
