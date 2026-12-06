"""K91 ancestral inverse charts, installed above the K90 sampler."""
from __future__ import annotations

import inspect
import textwrap

import torch

import c2f91
import chart91 as H
import flow91
import geom91 as G91
import groupgeom91
import pret31 as P31
import pret63
import tmol91
from vm91 import vm_mix_sample91

G, P, brc = G91.G, G91.P, G91.brc
GO = pret63.GO
qfeat, ref_vec, mol_split = P31.qfeat, P31.ref_vec, P31.mol_split


def replace_once(src, old, new):
    count = src.count(old)
    if count != 1:
        raise RuntimeError(f"K91 sampler anchor occurrence {count} for {old[:110]!r}")
    return src.replace(old, new)


def replace_block(src, old_start, old_end, new):
    start = src.index(old_start)
    end = src.index(old_end, start)
    return replace_once(src, src[start:end], new)


def _compile_parent(prepare=None):
    src = inspect.getsource(P31.PRET.sample)
    for old, new in pret63._S63O:
        src = replace_once(src, old, new)

    patches = (
        ("        self._c63_init(st, tokens, s, sig, chart, mask, n)\n",
         "        self._c63_init(st, tokens, s, sig, chart, mask, n)\n"
         "        self._k91_sample_stats = stats\n"),
        ("            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]\n",
         "            mj, loj, Aj = m[:, j], lo[:, j], an[:, j]\n"
         "            fiber91 = self._sampling_fiber91(m, mask, var_dep, j)\n"),
        ("            fail = torch.zeros(B, dtype=torch.bool, device=dev)\n",
         "            fail = torch.zeros(B, dtype=torch.bool, device=dev)\n"
         "            emitted_above91 = torch.full_like(E, torch.nan)\n"
         "            emitted_up91 = torch.full_like(E, torch.nan)\n"),
        ("            Ek = G.kdot(kmag, Ru) / Mu", "            Ek = G91.kdot91(kmag, Ru, Mu) / Mu"),
        ("pdc.partner_geometry(", "self._partner_geometry91("),
        ("                thr = m[bi, ii] + mj[bi]\n"
         "                Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)\n",
         "                Qlo, Qhi = gm['Qlo'], gm['Qhi']\n"),
        ("                        thr = m[bi, ii] + mb\n"
         "                        Qlo = (gm['m_lo'] - thr).clamp_min(0); Qhi = (gm['m_hi'] - thr).clamp_min(0)\n",
         "                        Qlo, Qhi = gm['Qlo'], gm['Qhi']\n"),
        ("                win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)\n"
         "                h = self.pair_h",
         "                win = self._partner_win91(gm, m[bi, ii], mj[bi], fixedE[bi], fiber91[bi])\n"
         "                h = self.pair_h"),
        ("                        win = (gm['w'] > 1e-12) & (Qhi > Qlo) & (Qlo < G.QMAX)\n",
         "                        win = self._partner_win91(gm, m[bi, ii], mb, torch.zeros_like(mb, dtype=torch.bool), H.emission_exponent(ma))\n"),
        ("torch.where((kapa > 0) & (kapa < G.QMAX), self.ptr(h)",
         "torch.where(self._composite_win91(kapa, ma, mb), self.ptr(h)"),
        ("                bad = em & (fail | ~torch.isfinite(pj).all(1) | ~torch.isfinite(rec).all(1) | (~last & ~(Mnext > 1e-9)))",
         "                bad = em & (fail | ~torch.isfinite(pj).all(1) | ~torch.isfinite(rec).all(1) | (~last & ~(Mnext > 0)))"),
        ("note(em & ~last & ~(Mnext > 1e-9), 8, j)", "note(em & ~last & ~(Mnext > 0), 8, j)"),
        ("                    Qn, _ = G.pair_excess(", "                    Qn, _ = G91.pair_excess("),
    )
    for old, new in patches:
        if old == "pdc.partner_geometry(":
            if src.count(old) != 2:
                raise RuntimeError("Expected both K90 partner geometry anchors")
            src = src.replace(old, new)
        else:
            src = replace_once(src, old, new)

    src = replace_block(src, "                zp = zpres[ip]", "            # ---- partner draws", """\
                zp = zpres[ip]
                hpm = zp if self.z_mode == 'c2f_all' else (zp & (last & var_dep)[ip])
                above, up, zraw, valid = self._radial_draw91(
                    g[ip], Mu[ip], mj[ip], loj[ip], Aj[ip], kap[ip], m[ip, dep[ip]],
                    zp, hpm, fiber91[ip], gen_x)
                Mn = torch.where(zp, (loj[ip].square() + above.clamp_min(0)).sqrt(), m[ip, dep[ip]])
                Es, pss = brc.two_body(Mu[ip], mj[ip], up.clamp_min(0))
                zsj = torch.where(zp, self.std_z(zraw), torch.full_like(zraw, az))
                Y = 4 * Ek[ip] * pss / G.LAM
                u, ph, exh, okc = self._plain_direction91(
                    g[ip], zsj, Y, ref[ip], refw[ip],
                    self._pool_sample(g[ip], tokens[ip], p[ip], Lj[ip], Bj[ip], j, mask[ip]), gen_x)
                stats['vm_exhausted'][ip] += exh.long()
                E[ip] = Es; ps[ip] = pss; nb[ip] = direction_from_mercator(u, ph); Mnext[ip] = Mn
                emitted_above91[ip], emitted_up91[ip] = above, up
                fail[ip] = ~valid | ~okc | exh
                for kind_, bad_ in ((1, ~valid), (4, ~okc), (13, exh)):
                    mk = torch.zeros(B, dtype=torch.bool, device=dev); mk[ip] = bad_; note(mk, kind_, j)
""")
    src = replace_block(src, "                Q, yE, psi, exh, okq = self._draw_pair(pairs", "                q = torch.einsum", """\
                dec, _, _, exh, okq = self._draw_pair91(
                    pairs['h'][sel], Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi],
                    fixedE[bi], fiber91[bi], gen_x)
                stats['vm_exhausted'][bi] += exh.long()
                emitted_above91[bi] = dec["above"]
                emitted_up91[bi] = 2 * Mu[bi] * dec["p"].square() / (dec["E"] + mj[bi]).clamp_min(G91.TINY)
""")
    src = replace_once(src, "fail[bi] = ~dec['ok'] | ~okq\n                for kind_, bad_ in ((5, ~dec['ok']), (6, ~okq)):",
                       "fail[bi] = ~dec['ok'] | ~okq | exh\n                for kind_, bad_ in ((5, ~dec['ok']), (6, ~okq), (13, exh)):")
    src = replace_block(src, "                above = (Mnext - loj) * (Mnext + loj)", "                prev = torch.where", """\
                feat, ph_, valid91 = self._emission_features91(
                    nb, ps, E, Mnext, mj, loj, Aj, Mu, Ek, kap, zpres, (last & var_dep), fiber91, az,
                    emitted_above91, emitted_up91)
                fail |= em & ~valid91
                note(em & ~valid91, 2, j)
""")
    ns = dict(vars(P31), G91=G91, H=H)
    if prepare is not None:
        src = prepare(src, ns)
    exec(compile(textwrap.dedent(src), "<K91 pret63 ancestral sampler>", "exec"), ns)
    return ns["sample"]


class Sampler91:
    _sample63 = _compile_parent()
    _partner_geometry91 = staticmethod(G91.partner_geometry91)

    def _sampling_fiber91(self, masses, mask, var_dep, j):
        return G91.suffix_fiber(masses, mask, var_dep)[:, j]

    def _partner_win91(self, geometry, mi, mj, fixed, fiber):
        args = G91.partner_parameters(geometry, mi, mj, fixed, torch.where(fixed, 0., fiber), self.chart91_scales)
        _, width = H.bounded_window(*args, centered=True)
        return (geometry["w"] > 1e-12) & (width > 0) & (args[1] > args[0])

    def _qc_args91(self, kapa, ma, mb):
        sc = self.chart91_scales
        exp = torch.where((ma > 0) & (mb > 0), 0.5, 1.0)
        return torch.zeros_like(kapa), kapa, sc["qc0"], sc["qc0_hi"], exp, 0.5

    def _composite_win91(self, kapa, ma, mb):
        _, width = H.bounded_window(*self._qc_args91(kapa, ma, mb), centered=True)
        return (kapa > 0) & (kapa < G.QMAX) & (width > 0)

    def _radial_draw91(self, g, M, m, lo, A, kap, m_rest, zp, hp, fiber, gen, skip=None):
        """Return physical distances and the uncentered radial conditioning feature."""
        span = (kap * (kap + 2 * lo)).clamp_min(0)
        above = torch.zeros_like(span)
        up = torch.where(zp, 0., kap * (kap + 2 * m_rest))
        raw = torch.zeros_like(span)
        known = (M > 0) & (kap > 0) & torch.isfinite(M) & torch.isfinite(lo) & torch.isfinite(A)
        ok = known.clone()
        a0, u0, af, au = G91.radial_parameters(M, m, lo, fiber, self.chart91_scales)
        mp = zp & ~hp & known
        if skip is not None:
            mp &= ~skip
        ih = (hp & known).nonzero().flatten()
        if len(ih):
            t0 = u0[ih] / (2 * M[ih])
            upper, width = G91.xi_window_details91(lo[ih], A[ih], kap[ih], t0, au[ih], self.chart91_scales)
            _, _, _, good, left, right = c2f91.sample_xi(
                self.xi_head, g[ih], upper - width, upper, generator=gen, width=width)
            front, gap = G91.xi_inverse_distances91(left, right, lo[ih], kap[ih], t0, au[ih], self.chart91_scales)
            above[ih] = front * (front + 2 * lo[ih])
            up[ih] = gap * ((kap[ih] + lo[ih]) + (lo[ih] + front))
            ok[ih] = good & (above[ih] > 0) & (up[ih] > 0)
            raw[ih] = self._radial_feature91(above[ih], up[ih], kap[ih], lo[ih], A[ih], a0[ih], u0[ih], af[ih], au[ih])
        im = mp.nonzero().flatten()
        if len(im):
            w = brc.mass_window(kap[im].clamp_min(0), lo[im], A[im])
            args = span[im], w["S"], w["d"], a0[im], u0[im], af[im], au[im]
            zl, zh = H.radial_window(*args, centered=True)
            origin = H.radial_origin(*args)
            scale, loc = self.scale[0].double(), self.loc[0].double()
            weights, mean, logs = mol_split(self.head_z(g[im]), self.components)
            valid = torch.isfinite(zl) & torch.isfinite(zh) & (zh > zl) & w["feasible"]
            mean = mean.double() - ((origin - loc) / scale)[:, None]
            mean = torch.where(valid[:, None], mean, 0.)
            zc = tmol91.sample((weights, mean, logs), torch.where(valid, zl / scale, -1.),
                               torch.where(valid, zh / scale, 1.), generator=gen)
            ab, um = H.radial_inverse(zc * scale, *args, centered=True)
            above[im], up[im] = ab, um
            raw[im] = zc * scale + origin
            ok[im] = valid & torch.isfinite(ab) & (ab > 0) & (um > 0)
        return above, up, raw, ok

    def _emission_features91(self, nb, ps, E, Mnext, m, lo, A, M, Ek, kap, zp, hp, fiber, az,
                             emitted_above, emitted_up):
        u, phi = P.mercator_from_direction(nb)
        Y = 4 * Ek * ps / G.LAM
        safe_y = torch.where(Y > 0, Y, 1.)
        up = 2 * M * ps.square() / (E + m).clamp_min(G91.TINY)
        span = kap * (kap + 2 * lo)
        ab = (Mnext - lo) * (Mnext + lo)
        ab = torch.where(up < span / 2, span - up, ab)
        up = torch.where(up < span / 2, up, span - ab)
        # Use the inverse chart's exact positive endpoint distances when a
        # subtraction of two rounded masses can no longer locate the draw.
        known = zp & (emitted_above > 0) & (emitted_up > 0)
        uncertain = torch.minimum(ab, up) <= (32 * torch.finfo(M.dtype).eps) * M.square()
        recover = known & uncertain
        ab, up = torch.where(recover, emitted_above, ab), torch.where(recover, emitted_up, up)
        span_exact = ab + up
        kap = torch.where(recover, span_exact / ((lo.square() + span_exact).sqrt() + lo), kap)
        geo, jac, ok = G91.split_coordinates(M, m, lo, A, kap, ab, up, Mnext, u, safe_y, zp & ~hp,
                                              zp & hp, fiber, self.chart91_scales,
                                              max_mass=torch.where(recover, kap + lo, M - m))
        valid = ok & torch.isfinite(jac) & torch.isfinite(u) & (Y > 0) & (ps > 0)
        z = torch.where(zp, self.std_z(geo["z"]), torch.full_like(u, az))
        feat = torch.stack((z, self.std_c(geo["c"]), zp.to(u), torch.ones_like(u)), -1)
        return torch.where(valid[:, None], feat, 0.).to(self.dt), phi, valid

    def _plain_direction91(self, g, zs, Y, ref, refw, pool, gen):
        valid = ((Y > 0) & torch.isfinite(Y) & torch.isfinite(zs) & torch.isfinite(g).all(-1)
                 & torch.isfinite(ref).all(-1) & torch.isfinite(refw) & torch.isfinite(pool).all(-1))
        ref, refw, pool = torch.where(valid[:, None], ref, 0.), torch.where(valid, refw, 0.), torch.where(valid[:, None], pool, 0.)
        Y = torch.where(valid, Y, 1.)
        g, zs = torch.where(valid[:, None], g, 0.), torch.where(valid, zs, 0.)
        plo, phi = H.polar_window(Y, self.chart91_scales["e"])
        p = mol_split(self.head_c(self.c_input(g, zs, Y.log())), self.components)
        cs = tmol91.sample(p, self.std_c(plo), self.std_c(phi), generator=gen)
        u = H.polar_inverse(cs * self.scale[1].double() + self.loc[1].double(), Y, self.chart91_scales["e"])
        if self.phi_flow_on:
            raw, alpha = self.flow_raw(g, zs, cs, ref, refw, pool)
            if self.az91_mode == "stag":
                ph = flow91.sample(raw, alpha, self.flow_K, self.flow_L, gen, shift_rule="stag",
                                   min_width=P31.flow30.MIN_W)
            else:
                ph = P31.flow30.sample(raw, alpha, self.flow_K, self.flow_L, gen)
            exhausted = torch.zeros_like(valid)
        else:
            ph, exhausted = vm_mix_sample91(*self.phi_params(g, zs, cs, ref, refw, pool), gen)
        return u, ph, exhausted, valid & torch.isfinite(u) & torch.isfinite(ph)

    @staticmethod
    def _sample_bounded91(head, h, args, gen):
        left_phys, right_phys = args[:2]
        _, width = H.bounded_window(*args, centered=True)
        upper = left_phys + width
        _, _, _, valid, left, right = c2f91.sample_xi(head, h, left_phys, upper, generator=gen, width=width)
        lo_dist, hi_dist = H.bounded_inverse_distances(left, right, *args)
        location = torch.where(lo_dist <= hi_dist, left_phys + lo_dist, right_phys - hi_dist)
        return location, valid, lo_dist, hi_dist

    def _draw_pair91(self, h, R, M, pi, mi, mj, lo, fixed, fiber, gen, *, kinetic_excess=None):
        sc = self.chart91_scales
        fiber = torch.where(fixed, 0., fiber)
        g = G91.partner_geometry91(R, M, pi, mi, mj, lo, fixed, kinetic_excess=kinetic_excess)
        args = G91.partner_parameters(g, mi, mj, fixed, fiber, sc)
        Q, okq, qleft, qright = self._sample_bounded91(self.q_head, h, args, gen)
        _, _, dE, delta = G91.partner_energy_details91(g, mi, mj, fixed, Q, qleft, qright)
        qf = qfeat(Q, g["Qlo"], g["Qhi"])
        tl, th = H.energy_window(Q, sc["e_y"])
        t = tmol91.sample(self.y_params(h, qf), tl, th, generator=gen)
        t = torch.where(fixed, 0., t)
        r0 = sc["D0"] * (2 * lo + sc["D0"]) / (2 * M)
        y, top = H.energy_inverse_distances(t, delta, torch.where(dE > 0, dE, 1.), r0, fiber, sc["e_y"])
        y, top = torch.where(fixed, 0.5, y), torch.where(fixed, 0.5, top)
        psi, exhausted = vm_mix_sample91(*self.psi_params(h, qf, t), gen)
        extra = {} if kinetic_excess is None else {"geometry": g}
        dec = G91.partner_decode91(R, M, pi, mi, mj, lo, fixed, Q, y, psi, yhi=top, Qleft=qleft, Qright=qright, **extra)
        _, jq, _, _ = H.bounded(Q, *args, distance_lo=qleft, distance_hi=qright)
        _, je, _, _ = H.energy(y, delta, torch.where(dE > 0, dE, 1.), r0, fiber, sc["e_y"], distance_hi=top)
        dec["ok"] &= torch.isfinite(jq) & (fixed | (torch.isfinite(je) & (dec["above"] > 0)))
        return dec, qf, y, exhausted, okq

    def _draw_dir(self, h, role, logY, refp, refr, extra, gen):
        ref, refw = ref_vec(refp, refr)
        Y = logY.exp()
        valid = ((Y > 0) & torch.isfinite(Y) & torch.isfinite(ref).all(-1) & torch.isfinite(extra).all(-1)
                 & torch.isfinite(h).all(-1))
        h = torch.where(valid[:, None], h, 0.)
        Y = torch.where(valid, Y, 1.)
        ref, refw, extra = torch.where(valid[:, None], ref, 0.), torch.where(valid, refw, 0.), torch.where(valid[:, None], extra, 0.)
        lo, hi = H.polar_window(Y, self.chart91_scales["e"])
        cpar, _ = self.dir_params(h, role, Y.log(), refw, extra, ref)
        cs = tmol91.sample(cpar, self.std_c(lo), self.std_c(hi), gen)
        _, ppar = self.dir_params(h, role, Y.log(), refw, extra, ref, cs=cs)
        ph, exhausted = vm_mix_sample91(*ppar, gen)
        u = H.polar_inverse(cs * self.scale[1].double() + self.loc[1].double(), Y, self.chart91_scales["e"])
        return torch.where(valid, u, torch.nan), ph, cs, exhausted

    @staticmethod
    def _radial_feature91(above, up, kap, lo, A, a0, u0, af, au):
        w = brc.mass_window(kap.clamp_min(0), lo, A)
        Mn = (lo.square() + above.clamp_min(0)).sqrt()
        z, _, _, _ = H.radial(above, up, w["S"], w["d"], Mn, a0, u0, af, au)
        return z

    @staticmethod
    def _decode_two_body91(R, M, m1, m2, excess, u, phi):
        ps = H.pstar(excess, m1, m2)
        basis, boost = brc.frame(R, M), brc.boost_matrix(R, M)
        n = P.direction_from_mercator(u, phi)
        E = torch.hypot(m1, ps)
        p1, p2 = G.emit(boost, basis, M, m1, m2, E, ps, n)
        return p1, p2, ps

    def _emit_tail(self, is_swap, is_comp, ch, I, swaps, comp, g, p, Ru, Mu, Ek, refp, refr, m, n, kmag, Ptot, stats, gen, j):
        if bool(is_swap.any()):
            sel = (is_swap[swaps["bi"]] & (ch[swaps["bi"]] - 1 - I == swaps["ii"])).nonzero().flatten()
            bi, ii = swaps["bi"][sel], swaps["ii"][sel]
            b, d = n[bi] - 2, n[bi] - 1
            ma, mb, md = m[bi, j], m[bi, b], m[bi, d]
            fixed = torch.zeros_like(ma, dtype=torch.bool)
            h = swaps["h"][sel]
            dec, qf, ye, exh, okq = self._draw_pair91(
                h, Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mb, ma + md, fixed, H.emission_exponent(ma), gen)
            threshold = ma + md
            excess, Mp = H.mass_excess(dec["above"] / 2, threshold)
            q = torch.einsum("nij,nj->ni", brc.inverse_boost_matrix(Ru[bi], Mu[bi]), dec["pj"])
            Erec = torch.hypot(Mp, dec["p"])
            Rp = torch.einsum("nij,nj->ni", brc.boost_matrix(Ru[bi], Mu[bi]),
                              torch.cat((Erec[:, None], -q[:, 1:]), -1))
            ok_parent = dec["ok"] & okq & ~exh & (Mp > 0) & torch.isfinite(Rp).all(-1)
            safe_rp = torch.zeros_like(Rp)
            safe_rp[:, 0] = 1
            Rp, Mp = torch.where(ok_parent[:, None], Rp, safe_rp), torch.where(ok_parent, Mp, 1.)
            rp, rr = G.ref_dir(brc.inverse_boost_matrix(Rp, Mp), brc.frame(Rp, Mp), Ptot[bi])
            Y = 4 * G91.kdot91(kmag[bi], Rp, Mp) * H.pstar(excess, ma, md) / (Mp * G.LAM)
            u, ph, _, exh2 = self._draw_dir(h, 0, Y.log(), rp, rr,
                                           torch.stack((qf[:, 0], ye, torch.zeros_like(ye)), -1), gen)
            pa, pd, ps = self._decode_two_body91(Rp, Mp, ma, md, excess, u, ph)
            p[bi, j], p[bi, b], p[bi, d] = pa, dec["pj"], pd
            fail = ~ok_parent | exh2 | ~(ps > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pd).all(-1)
            self._tail_stats91(stats, bi, b, ii, fail, exh.long() + exh2.long(), 1, j, dec["m_lo"], dec["m_hi"])
        if bool(is_comp.any()):
            k = is_comp[comp["tb"]].nonzero().flatten()
            bi = comp["tb"][k]
            b, d = n[bi] - 2, n[bi] - 1
            ma, mb, md = m[bi, j], m[bi, b], m[bi, d]
            h, kapa = comp["h"][k], comp["kapa"][k]
            args = self._qc_args91(kapa, ma, mb)
            Q, okq, qleft, qright = self._sample_bounded91(self.q_head, h, args, gen)
            MC = ma + mb + Q
            psC = H.pstar(qright, MC, md)
            YC = 4 * Ek[bi] * psC / G.LAM
            qf = qfeat(Q, torch.zeros_like(Q), kapa)
            uC, phC, csC, e1 = self._draw_dir(h, 1, YC.log(), refp[bi], refr[bi],
                                              torch.stack((qf[:, 0], torch.zeros_like(Q), torch.zeros_like(Q)), -1), gen)
            C, pd, psC = self._decode_two_body91(Ru[bi], Mu[bi], MC, md, qright, uC, phC)
            ok_c = okq & (psC > 0) & (qleft > 0) & (qright > 0) & (MC > 0) & ~e1 & torch.isfinite(C).all(-1)
            safe_c = torch.zeros_like(C)
            safe_c[:, 0] = 1
            C, MC = torch.where(ok_c[:, None], C, safe_c), torch.where(ok_c, MC, 1.)
            rp, rr = G.ref_dir(brc.inverse_boost_matrix(C, MC), brc.frame(C, MC), Ptot[bi])
            YD = 4 * G91.kdot91(kmag[bi], C, MC) * H.pstar_over_mass(Q, ma, mb) / G.LAM
            extra = torch.stack((csC, (phC - refp[bi]).cos(), (phC - refp[bi]).sin()), -1)
            uD, phD, _, e2 = self._draw_dir(h, 2, YD.log(), rp, rr, extra, gen)
            pa, pb, psD = self._decode_two_body91(C, MC, ma, mb, Q, uD, phD)
            p[bi, j], p[bi, b], p[bi, d] = pa, pb, pd
            fail = ~ok_c | e2 | ~(psD > 0) | ~torch.isfinite(pa).all(-1) | ~torch.isfinite(pb).all(-1) | ~torch.isfinite(pd).all(-1)
            self._tail_stats91(stats, bi, b, j, fail, e1.long() + e2.long(), 2, j, ma + mb, ma + mb + kapa)

    @staticmethod
    def _tail_stats91(stats, rows, b, partner, fail, exhaustion, tail, j, lo, hi):
        stats["vm_exhausted"][rows] += exhaustion
        stats["fail"][rows] |= fail
        bad = torch.zeros_like(stats["fail"])
        bad[rows] = fail
        stats["_note"](bad, 8 + tail, j)
        stats["partner"][rows, b] = partner
        stats["tail"][rows] = tail
        stats["win_lo"][rows, b], stats["win_hi"][rows, b] = lo, hi

    def _group_rest91(self, rows, j, xbits, dep, m_dep):
        st = self._c59
        one = torch.ones_like(rows)
        claimed = torch.where(st["act"][rows], st["R"][rows], 0).sum(1)
        used = xbits | (one << j)
        suffix = ((one << (st["n"][rows] - 1).clamp_min(0)) - 1) & ~((one << (j + 1)) - 1)
        same_owner = st["act"][rows] & ((st["R"][rows] & used[:, None]) == used[:, None])
        group = torch.where(same_owner, st["R"][rows], 0).sum(1)
        rest = torch.where(dep, suffix & ~claimed, group) & ~used
        km, k0 = groupgeom91.bit_counts(st["md"], rows, rest, st["M"], GO)
        km = km + (dep & (m_dep > 0))
        k0 = k0 + (dep & (m_dep == 0))
        vd = dep & st["var_dep91"][rows]
        return km, k0, vd

    def _c59_draw_obj(self, rows, g, sig, R4, sx, lo, A, rk, m_rest, kmag, W, j, xbits, code, MS_x, nrest, sizeS, restdep, is_sub):
        from pret59 import CM, mass_of

        st = self._c59
        M = mass_of(R4)
        cut = torch.minimum(torch.full_like(sx, CM.DELTA), CM.MCAP - sx)
        physical_top = M - lo - sx
        top = torch.minimum(cut, physical_top)
        f, l, gbits = GO.span_gaps(xbits, st["M"])
        size = GO.popcount(xbits, st["M"])
        xfeat = GO.xfeats(size, sx, top, M, torch.full_like(nrest, int(is_sub)), l - f + 1, GO.popcount(gbits, st["M"]))
        cd, one = torch.full_like(nrest, code), torch.ones_like(nrest, dtype=torch.bool)
        role_x = GO.role_feats(cd, M, MS_x, M - sx - lo, nrest, sizeS, restdep, one)
        hX = self._hX(self._grole(g, role_x), sig, rows, torch.full_like(rows, j), xbits, gbits, xfeat, st["M"])
        finite = torch.isfinite(hX).all(1)
        km, k0 = groupgeom91.bit_counts(st["md"], rows, xbits, st["M"], GO)
        al = H.fiber_exponent(km, k0, object_mass=True).to(M)
        krm, kr0, variable = self._group_rest91(rows, j, xbits, restdep, m_rest)
        ah = torch.where(physical_top <= cut, G91.rest_fiber(krm + 1, kr0, variable, m_rest).to(M), 0.)
        xs, valid = self._draw_xs91(hX, top, al, ah, st["gen"])
        m_o = sx + xs
        MS = m_o if code == 1 else MS_x
        role = GO.role_feats(cd, M, MS, M - m_o - lo, nrest, sizeS, restdep, one)
        fiber = G91.above_fiber(G91.rest_fiber(krm, kr0, variable, m_rest).to(M), lo)
        po, rec, ok = self._c59_draw_split(rows, g, sig, R4, m_o, lo, A, rk, m_rest, kmag, W, role, fiber=fiber)
        return po, rec, ok & valid & finite, m_o

    def _draw_xs91(self, h, top, al, ah, gen):
        scale = self.chart91_scales["xs0"]
        valid = (top > 0) & torch.isfinite(top) & torch.isfinite(h).all(1)
        args = torch.zeros_like(top), torch.where(valid, top, 1.), scale, scale, al, ah
        xs, good, left, right = self._sample_bounded91(self.xs_head, torch.where(valid[:, None], h, 0.), args, gen)
        return xs, valid & good & (left > 0) & (right > 0)

    def _c59_draw_split(self, rows, g, sig, R4, m_o, lo, A, rest_kind, m_rest, kmag, W, role, *, fiber=None):
        from pret61 import BL61
        from pret59 import CM, mass_of

        st, sc = self._c59, self.chart91_scales
        gen = st["gen"]
        gt = self._grole(g, role)
        fg = torch.isfinite(gt).all(1) & torch.isfinite(R4).all(1)
        gt = torch.where(fg[:, None], gt, 0.)
        wd = GO.window(R4, m_o, lo, A, rest_kind, kmag, W)
        kap, M = wd["kap"], wd["M"]
        zp, hp = rest_kind != GO.REST_FIXED, rest_kind == GO.REST_VARDEP
        if fiber is None:
            km, k0, variable = self._group_rest91(rows, st["j"], torch.zeros_like(rows),
                                                 torch.zeros_like(zp), m_rest)
            fiber = G91.above_fiber(G91.rest_fiber(km, k0, variable, m_rest).to(M), lo)
        rxd = self.__dict__.get("_rx")
        rx = rxd["mask"][rows] & zp & ~hp if rxd is not None else torch.zeros_like(zp)
        above, up, z, ok = self._radial_draw91(gt, M, m_o, lo, A, kap, m_rest, zp, hp, fiber, gen, skip=rx)

        ir = rx.nonzero().flatten()
        if len(ir):
            rr = rows[ir]
            xshi, gbits, xfeat, rrole = BL61.remx_fields(st["md"], rr, mass_of(R4[ir]), kap[ir], rxd["bits"][rr],
                                                        rxd["MS"][rr], rxd["sizeS"][rr], st["M"])
            gtr = self._grole(g[ir], rrole)
            hR = self._hX(gtr, sig, rr, torch.full_like(rr, st["j"]), rxd["bits"][rr], gbits, xfeat, st["M"])
            km, k0 = groupgeom91.bit_counts(st["md"], rr, rxd["bits"][rr], st["M"], GO)
            al = H.fiber_exponent(km, k0).to(M)
            ah = torch.where(kap[ir] <= CM.DELTA, H.emission_exponent(m_o[ir]), 0.)
            xs, valid_xs = self._draw_xs91(hR, xshi, al, ah, gen)
            Mn = A[ir] + xs
            delta = (A[ir] - lo[ir]) + xs
            above[ir] = delta * (Mn + lo[ir])
            up[ir] = (kap[ir] - delta) * (M[ir] - m_o[ir] + Mn)
            a0, u0, af, au = G91.radial_parameters(M[ir], m_o[ir], lo[ir], fiber[ir], sc)
            z[ir] = self._radial_feature91(above[ir], up[ir], kap[ir], lo[ir], A[ir], a0, u0, af, au)
            ok[ir] &= valid_xs & (above[ir] > 0) & (up[ir] > 0)

        az, _ = self.absent()
        zs = torch.where(zp, self.std_z(z), torch.full_like(z, az))
        _, ps = brc.two_body(M, m_o, up.clamp_min(0))
        Y = 4 * G91.kdot91(kmag, R4, M) * ps / (M * G.LAM)
        ref, refw = ref_vec(wd["ref_phi"], wd["ref_rho"])
        pool = torch.zeros(len(rows), 2, dtype=self.dt, device=R4.device)
        u, ph, exhausted, valid_c = self._plain_direction91(gt, zs, Y, ref, refw, pool, gen)
        stats = self._k91_sample_stats
        stats["vm_exhausted"][rows] += exhausted.long()
        po, rec, _, _, _ = GO.emit_object(wd, above, up, u, ph, m_rest, from_c=False)
        ok &= fg & valid_c & ~exhausted & (kap > 0) & torch.isfinite(po).all(-1) & torch.isfinite(rec).all(-1)
        gm = GO.split_geometry(R4, torch.nan_to_num(po), m_o, lo, A, rest_kind, m_rest, kmag, W,
                               fiber=fiber, parent_mass=M, stable_above=above)
        reencodes = torch.where(rx, gm["rem_ok"], gm["ok"])
        gs = self.__dict__.setdefault("_guard_stats", [0, 0, 0, 0])
        gs[0] += len(ok)
        gs[1] += int(ok.sum())
        gs[2] += int((ok & ~reencodes).sum())
        return po, rec, ok & reencodes

    def _c59_init(self, B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep):
        super()._c59_init(B, M, dev, chart, mask, n, m, var_dep, gen_ch, sig, adep)
        if self._c59 is not None:
            self._c59["n"] = n
            self._c59["var_dep91"] = var_dep
