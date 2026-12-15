"""Per-call stateful C59/C63 sampling session for K91 ancestral sampling."""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn.functional as F

from ..charts import chart91 as H
from ..charts import geom91 as G91
from ..charts.c2f import suffix_mass
from ..charts.geom_base import (
    LAM,
    mass_of,
    step_rec,
    stock_lepton_table,
    two_body,
)
from ..geometry.composite_vocab import (
    DELTA,
    MCAP,
    NCLS,
    NIN,
    NSP,
    REST_FIXED,
    REST_FREE,
    REST_VARDEP,
    bit_counts,
    class_plan,
    emit_object,
    remx_fields,
    role_feats,
    spc_table,
    split_geometry91,
    vocab_tensor,
    xfeats,
)
from ..geometry.composite_vocab import window as composite_window
from ..geometry.masks import (
    poly_any,
    poly_bit,
    poly_bits_to_mask,
    poly_popcount,
    poly_range,
    poly_span_gaps,
    poly_sum_m,
    poly_test,
    poly_zeros,
    uses_mask128,
)
from .k91_nll import ref_vec
from .k91_sampler_ops import (
    NS_MAX,
    _bits_claimed,
    _bits_equal,
    _draw_xs91,
    _plain_direction91,
    _radial_draw91,
    _radial_feature91,
)
from .trunk90 import (
    chooser_draw,
    chooser_features,
    free_mask,
    masked_log_softmax,
    remaining_counts,
)


class _SamplerSession:
    """Per-call sampling state (eliminates mutating self._c59 / self._c63s / self._lep_smp)."""

    def __init__(
        self,
        mdl: Any,
        st: dict[str, torch.Tensor],
        tokens: torch.Tensor,
        s: torch.Tensor,
        sig: torch.Tensor | None,
        chart: dict[str, Any],
        mask: torch.Tensor,
        n: torch.Tensor,
        m: torch.Tensor,
        var_dep: torch.Tensor,
        gen_ch: torch.Generator,
        gen_c63: torch.Generator,
        adep: torch.Tensor,
        stats: dict[str, Any],
        *,
        force63: torch.Tensor | None = None,
        extra_arrays: list[torch.Tensor] | None = None,
        k90_mem: tuple[torch.Tensor | None, torch.Tensor | None] = (None, None),
        z_vec: torch.Tensor | None = None,
        lepton_mask: torch.Tensor | None = None,
    ):
        self.mdl = mdl
        self.dev = mask.device
        self.b_size, self.m_slots = int(mask.shape[0]), int(mask.shape[1])
        self.use128 = uses_mask128(mdl.slot_cap) or (self.m_slots > 63)
        self.stats = stats
        self.k90_mem = k90_mem
        self.z_vec = z_vec
        self.lepton_tbl = (
            lepton_mask.to(device=self.dev, dtype=torch.bool)
            if lepton_mask is not None
            else stock_lepton_table(self.dev)
        )
        self.c63_g: torch.Tensor | None = None
        self.rx: dict[str, torch.Tensor] | None = None
        self.xcls62ctx: torch.Tensor | None = None

        # Composite state (c59 / c62 / o63)
        self.c59: dict[str, Any] | None = None
        if mdl.cmp_on:
            gen_cmp = torch.Generator(device=self.dev)
            gen_cmp.manual_seed(int(gen_ch.initial_seed()) * 7919 + 59)
            spc = mdl._spc.to(self.dev) if mdl._spc is not None else spc_table(self.dev)
            sp = spc[chart["classes"][:, : self.m_slots].long()]
            self.c59 = dict(
                act=torch.zeros(self.b_size, NS_MAX, dtype=torch.bool, device=self.dev),
                bits=poly_zeros((self.b_size, NS_MAX), self.dev, use128=self.use128),
                R=poly_zeros((self.b_size, NS_MAX), self.dev, use128=self.use128),
                depth=torch.zeros(self.b_size, NS_MAX, dtype=torch.int64, device=self.dev),
                top=torch.full((self.b_size, NS_MAX), -1, dtype=torch.int64, device=self.dev),
                ns=torch.zeros(self.b_size, NS_MAX, dtype=torch.int64, device=self.dev),
                P=torch.zeros(self.b_size, NS_MAX, 4, dtype=torch.float64, device=self.dev),
                Mc=torch.zeros(self.b_size, NS_MAX, dtype=torch.float64, device=self.dev),
                gen=gen_cmp,
                sig=sig,
                adep=adep,
                pj=torch.zeros(self.b_size, 4, dtype=torch.float64, device=self.dev),
                cmask=torch.zeros(self.b_size, dtype=torch.bool, device=self.dev),
                code=torch.zeros(self.b_size, self.m_slots, dtype=torch.int64, device=self.dev),
                topbits=poly_zeros((self.b_size, self.m_slots), self.dev, use128=self.use128),
                subbits=poly_zeros((self.b_size, self.m_slots), self.dev, use128=self.use128),
                rembits=poly_zeros((self.b_size, self.m_slots), self.dev, use128=self.use128),
                sp=sp,
                cls=torch.full((self.b_size, NS_MAX), -1, dtype=torch.int64, device=self.dev),
                pdir=torch.zeros(self.b_size, NS_MAX, NSP, dtype=torch.int64, device=self.dev),
                pinn=torch.zeros(self.b_size, NS_MAX, NIN, dtype=torch.int64, device=self.dev),
                clsj=torch.full((self.b_size, self.m_slots), -1, dtype=torch.int64, device=self.dev),
                n=n,
                var_dep91=var_dep,
                md=m.double(),
                M=self.m_slots,
                j=0,
            )

        # Chooser63 state
        cls_arr = chart["classes"][:, : self.m_slots].long().clone()
        perm_arr = torch.arange(self.m_slots, device=self.dev)[None].expand(self.b_size, self.m_slots).clone()
        arrays = [tokens, st["m"], st["m_min"], st["m_anchor"], st["variable"], cls_arr, perm_arr]
        if sig is not None:
            arrays.append(sig)
        if self.c59 is not None:
            arrays.append(self.c59["sp"])
        if extra_arrays:
            arrays.extend(extra_arrays)
        self.c63 = dict(
            gen=gen_c63,
            force=force63,
            cls=cls_arr,
            perm=perm_arr,
            cnt=remaining_counts(cls_arr, mask, mdl.ch63.n_types)[:, 0].clone(),
            free=free_mask(mask),
            s=s,
            tokens=tokens,
            st=st,
            mask=mask,
            n=n,
            lq=torch.zeros(self.b_size, dtype=torch.float64, device=self.dev),
            ndec=torch.zeros(self.b_size, dtype=torch.long, device=self.dev),
            lq_alt=torch.zeros(self.b_size, dtype=torch.float64, device=self.dev),
            chosen=torch.full((self.b_size, self.m_slots), -1, dtype=torch.long, device=self.dev),
            arrays=arrays,
            gend=torch.zeros(self.b_size, dtype=torch.long, device=self.dev),
            spc=mdl._spc.to(self.dev) if mdl._spc is not None else spc_table(self.dev),
        )
        self.plan = dict(
            cls=torch.full((self.b_size, self.m_slots), -1, dtype=torch.long, device=self.dev),
            inner=torch.full((self.b_size, self.m_slots), -1, dtype=torch.long, device=self.dev),
            glen=torch.zeros(self.b_size, self.m_slots, dtype=torch.long, device=self.dev),
        )
        self.lep_smp = (
            torch.zeros(self.b_size, dtype=torch.long, device=self.dev),
            torch.zeros(self.b_size, dtype=torch.bool, device=self.dev),
        )

    def _xcls_smp(self, b: torch.Tensor, xbits: torch.Tensor, m_slots: int) -> torch.Tensor:
        if self.xcls62ctx is not None:
            return self.xcls62ctx[b]
        assert self.c59 is not None
        mk = poly_bits_to_mask(xbits, m_slots).long()
        cnt = (mk[..., None] * F.one_hot(self.c59["sp"][b, :m_slots].clamp(0, NSP - 1), NSP)).sum(1)
        hit = (cnt[:, None, :] == vocab_tensor("inv", cnt.device)[None]).all(-1)
        assert bool(hit.any(1).all()), "Sampled inner group is not an inner multiset"
        return NCLS + hit.long().argmax(1)

    def c63_place(self, rows: torch.Tensor, pos: Any, cls: torch.Tensor) -> None:
        s_d = self.c63
        mask, st = s_d["mask"], s_d["st"]
        r = torch.arange(self.b_size, device=self.dev)
        jj = torch.arange(self.m_slots, device=self.dev)
        pos_t = torch.as_tensor(pos, device=self.dev).long().expand(self.b_size)
        cand = (s_d["cls"] == cls[:, None]) & (jj[None] >= pos_t[:, None]) & s_d["free"]
        has = cand.any(1)
        bad = rows & ~has
        if bool(bad.any()):
            raise RuntimeError(f"Chooser placed class not in remaining counts: rows {bad.nonzero().flatten()[:8].tolist()}")
        idx_swap = torch.where(rows & has, cand.to(torch.int8).argmax(1), pos_t)
        pc = pos_t.clamp(0, self.m_slots - 1)
        for arr in s_d["arrays"]:
            a_j, a_i = arr[r, pc].clone(), arr[r, idx_swap].clone()
            arr[r, pc] = a_i
            arr[r, idx_swap] = a_j
        ok = rows & has
        s_d["cnt"][r[ok], cls[ok]] -= 1
        ls, lok = self.lep_smp
        isl = ok & self.lepton_tbl[cls.clamp(0, len(self.lepton_tbl) - 1)] & ~lok
        ls.copy_(torch.where(isl, pos_t, ls))
        lok |= isl
        p0 = int(pos_t.min())
        st["lo"][:, p0:] = suffix_mass(st["m_min"], mask)[:, p0:]
        st["an"][:, p0:] = suffix_mass(st["m_anchor"], mask)[:, p0:]

    def c63_step(self, j: int, act, mc, w, kmag, p, mask, n, prev, tokens, st) -> None:
        s_d = self.c63
        u = torch.rand(self.b_size, generator=s_d["gen"], dtype=torch.float64, device=self.dev)
        skip = j < s_d["gend"]
        if j > 0 and self.c63_g is not None:
            skip = skip | ~torch.isfinite(self.c63_g).all(1)
        rows = act & (j <= n - 2) & ~skip

        r = torch.arange(self.b_size, device=self.dev)
        h_dim = self.mdl.gru.hidden_size
        g_prev = self.c63_g if (j > 0 and self.c63_g is not None) else torch.zeros(self.b_size, h_dim, device=self.dev, dtype=self.mdl.dt)
        rec = step_rec(p, j, mask, n, w, kmag)
        mu = torch.where(act, mc, w)
        b_val = mu - st["m"][:, j] - st["an"][:, j]
        cnt = s_d["cnt"]
        t_vec = torch.full((self.b_size,), j, device=self.dev, dtype=torch.long)
        feat = chooser_features(g_prev, prev, rec, torch.log(mu.clamp_min(1e-9)), b_val, cnt, t_vec, cnt.sum(-1), tokens[r, (n - 1).clamp_min(0)], s_d["s"], self.mdl.dt)
        logits = self.mdl.ch63(feat)
        nt = self.mdl.ch63.n_types
        adm = torch.zeros_like(logits, dtype=torch.bool)
        adm[:, :nt] = cnt > 0
        cnt_sp = torch.zeros(cnt.shape[0], NSP, dtype=cnt.dtype, device=self.dev).index_add(1, s_d["spc"][:nt].clamp(0, NSP - 1), cnt)
        cls_adm = (vocab_tensor("top", self.dev)[None] <= cnt_sp.long()[:, None, :]).all(-1)
        if self.mdl.mask_classes:
            cls_adm = torch.zeros_like(cls_adm)
        adm[:, nt:] = cls_adm
        adm[~torch.isfinite(logits).all(1)] = False

        live = adm.any(1)
        adm_ = adm.clone()
        adm_[:, 0] |= ~live
        logp = masked_log_softmax(logits, adm_)
        k, lq = chooser_draw(logp, u)
        if s_d["force"] is not None:
            k = torch.where(rows, s_d["force"][:, j].long(), k)
            lq = logp.gather(1, k[:, None])[:, 0]
        rows = rows & live & torch.isfinite(torch.where(adm, logits, torch.zeros_like(logits))).all(1)
        s_d["lq"] += torch.where(rows, lq, torch.zeros_like(lq))
        s_d["ndec"] += (rows & (adm.sum(1) > 1)).long()

        s_d["chosen"][:, j] = torch.where(rows, k, s_d["chosen"][:, j])
        free = rows & (k < nt)
        if bool(free.any()):
            self.c63_place(free, j, k.clamp_max(nt - 1))
        grp = rows & (k >= nt)
        if bool(grp.any()):
            ar = torch.arange(self.m_slots, device=self.dev)
            for r_ in grp.nonzero().flatten().tolist():
                c_idx = int(k[r_]) - nt
                seq, start = class_plan(c_idx)
                one = torch.zeros_like(rows)
                one[r_] = True
                for i, (spc_code, s_in) in enumerate(zip(seq, start)):
                    cand = (s_d["spc"][s_d["cls"][r_]] == spc_code) & (ar >= j + i) & s_d["free"][r_]
                    assert bool(cand.any()), ("O65B sampler: class member not in remaining counts", r_, c_idx, spc_code)
                    cl = s_d["cls"][r_, int(cand.to(torch.int8).argmax())]
                    self.c63_place(one, j + i, cl.expand(self.b_size).clone())
                    self.plan["inner"][r_, j + i] = s_in
                self.plan["cls"][r_, j] = c_idx
                self.plan["glen"][r_, j] = len(seq)
                s_d["gend"][r_] = j + len(seq)

    def _c59_free(self, rows: torch.Tensor) -> torch.Tensor:
        assert self.c59 is not None
        free = ~self.c59["act"][rows]
        assert bool(free.any(1).all()), "More than NS_MAX open composite systems"
        return free.float().argmax(1)

    def _c59_close(self, rr: torch.Tensor, ss: torch.Tensor) -> None:
        assert self.c59 is not None
        st = self.c59
        st["act"][rr, ss] = False
        st["R"][rr, ss] = 0
        sub = st["depth"][rr, ss] == 2
        if bool(sub.any()):
            r2, t2 = rr[sub], st["top"][rr, ss][sub]
            st["ns"][r2, t2] = (st["ns"][r2, t2] - 1).clamp_min(0)

    def _group_rest91(self, rows, j: int, xbits, dep, m_dep):
        assert self.c59 is not None
        st = self.c59
        claimed = _bits_claimed(st["act"][rows], st["R"][rows], self.use128)
        used = xbits | poly_bit(j, self.dev, use128=self.use128)
        suffix = poly_range(j + 1, (st["n"][rows] - 1).clamp_min(0), self.dev, use128=self.use128)
        same_owner = st["act"][rows] & _bits_equal(st["R"][rows] & used[:, None], used[:, None], self.use128)
        group = _bits_claimed(same_owner, st["R"][rows], self.use128)
        dep_b = dep[:, None] if self.use128 else dep
        rest = torch.where(dep_b, suffix & ~claimed, group) & ~used
        km, k0 = bit_counts(st["md"], rows, rest, st["M"])
        km = km + (dep & (m_dep > 0))
        k0 = k0 + (dep & (m_dep == 0))
        vd = dep & st["var_dep91"][rows]
        return km, k0, vd

    def _c59_draw_split(self, rows, g, sig, r4, m_o, lo, a_anchor, rest_kind, m_rest, kmag, w, role, *, fiber=None):
        assert self.c59 is not None
        st, sc = self.c59, self.mdl.chart91_scales
        gen = st["gen"]
        gt = self.mdl._grole(g, role)
        fg = torch.isfinite(gt).all(1) & torch.isfinite(r4).all(1)
        gt = torch.where(fg[:, None], gt, 0.0)
        wd = composite_window(r4, m_o, lo, a_anchor, rest_kind, kmag, w)
        kap, m_tot = wd["kap"], wd["M"]
        zp, hp = rest_kind != REST_FIXED, rest_kind == REST_VARDEP
        if fiber is None:
            zero_bits = poly_zeros((len(rows),), self.dev, use128=self.use128)
            km, k0, variable = self._group_rest91(rows, st["j"], zero_bits, torch.zeros_like(zp), m_rest)
            fiber = G91.above_fiber(G91.rest_fiber(km, k0, variable, m_rest).to(m_tot), lo)
        rx = self.rx["mask"][rows] & zp & ~hp if self.rx is not None else torch.zeros_like(zp)
        above, up, z, ok = _radial_draw91(self.mdl, gt, m_tot, m_o, lo, a_anchor, kap, m_rest, zp, hp, fiber, gen, skip=rx)

        ir = rx.nonzero().flatten()
        if len(ir):
            assert self.rx is not None
            rr = rows[ir]
            xshi, gbits, xfeat, rrole = remx_fields(st["md"], rr, mass_of(r4[ir]), kap[ir], self.rx["bits"][rr], self.rx["MS"][rr], self.rx["sizeS"][rr], st["M"], qmax=float(self.mdl.qmax))
            gtr = self.mdl._grole(g[ir], rrole)
            h_r = self.mdl._hX(gtr, sig, rr, torch.full_like(rr, st["j"]), self.rx["bits"][rr], gbits, xfeat, st["M"], cls=self._xcls_smp(rr, self.rx["bits"][rr], st["M"]))
            km, k0 = bit_counts(st["md"], rr, self.rx["bits"][rr], st["M"])
            al = H.fiber_exponent(km, k0).to(m_tot)
            ah = torch.where(kap[ir] <= DELTA, H.emission_exponent(m_o[ir]), 0.0)
            xs, valid_xs = _draw_xs91(self.mdl, h_r, xshi, al, ah, gen)
            mn = a_anchor[ir] + xs
            delta = (a_anchor[ir] - lo[ir]) + xs
            above[ir] = delta * (mn + lo[ir])
            up[ir] = (kap[ir] - delta) * (m_tot[ir] - m_o[ir] + mn)
            a0, u0, af, au = G91.radial_parameters(m_tot[ir], m_o[ir], lo[ir], fiber[ir], sc)
            z[ir] = _radial_feature91(above[ir], up[ir], kap[ir], lo[ir], a_anchor[ir], a0, u0, af, au)
            ok[ir] = ok[ir] & valid_xs & (above[ir] > 0) & (up[ir] > 0)

        az, _ = self.mdl.absent()
        zs = torch.where(zp, self.mdl.std_z(z), torch.full_like(z, az))
        _, ps = two_body(m_tot, m_o, up.clamp_min(0.0))
        y_val = 4.0 * G91.kdot91(kmag, r4, m_tot) * ps / (m_tot * LAM)
        ref, refw = ref_vec(wd["ref_phi"], wd["ref_rho"])
        pool = torch.zeros(len(rows), 2, dtype=self.mdl.dt, device=r4.device)
        u, ph, exhausted, valid_c = _plain_direction91(self.mdl, gt, zs, y_val, ref, refw, pool, gen)
        self.stats["vm_exhausted"][rows] += exhausted.long()
        po, rec, _, _, _ = emit_object(wd, above, up, u, ph, m_rest, from_c=False)
        ok = ok & fg & valid_c & ~exhausted & (kap > 0) & torch.isfinite(po).all(-1) & torch.isfinite(rec).all(-1)
        gm = split_geometry91(r4, torch.nan_to_num(po), m_o, lo, a_anchor, rest_kind, m_rest, kmag, w, fiber=fiber, parent_mass=m_tot, stable_above=above, scales=sc)
        reencodes = torch.where(rx, gm["rem_ok"], gm["ok"])
        return po, rec, ok & reencodes

    def _c59_draw_obj(self, rows, g, sig, r4, sx, lo, a_anchor, rk, m_rest, kmag, w, j, xbits, code, ms_x, nrest, size_s, restdep, is_sub):
        assert self.c59 is not None
        st = self.c59
        m_tot = mass_of(r4)
        cut = torch.minimum(torch.full_like(sx, DELTA), MCAP - sx)
        physical_top = m_tot - lo - sx
        top = torch.minimum(cut, physical_top)
        f, l, gbits = poly_span_gaps(xbits, st["M"])
        size = poly_popcount(xbits, st["M"])
        xfeat = xfeats(size, sx, top, m_tot, torch.full_like(nrest, int(is_sub)), l - f + 1, poly_popcount(gbits, st["M"]), qmax=float(self.mdl.qmax))
        cd, one_b = torch.full_like(nrest, code), torch.ones_like(nrest, dtype=torch.bool)
        role_x = role_feats(cd, m_tot, ms_x, m_tot - sx - lo, nrest, size_s, restdep, one_b)
        h_x = self.mdl._hX(self.mdl._grole(g, role_x), sig, rows, torch.full_like(rows, j), xbits, gbits, xfeat, st["M"], cls=self._xcls_smp(rows, xbits, st["M"]))
        finite = torch.isfinite(h_x).all(1)
        km, k0 = bit_counts(st["md"], rows, xbits, st["M"])
        al = H.fiber_exponent(km, k0, object_mass=True).to(m_tot)
        krm, kr0, variable = self._group_rest91(rows, j, xbits, restdep, m_rest)
        ah = torch.where(physical_top <= cut, G91.rest_fiber(krm + 1, kr0, variable, m_rest).to(m_tot), 0.0)
        xs, valid = _draw_xs91(self.mdl, h_x, top, al, ah, st["gen"])
        m_o = sx + xs
        ms = m_o if code == 1 else ms_x
        role = role_feats(cd, m_tot, ms, m_tot - m_o - lo, nrest, size_s, restdep, one_b)
        fiber = G91.above_fiber(G91.rest_fiber(krm, kr0, variable, m_rest).to(m_tot), lo)
        po, rec, ok = self._c59_draw_split(rows, g, sig, r4, m_o, lo, a_anchor, rk, m_rest, kmag, w, role, fiber=fiber)
        return po, rec, ok & valid & finite, m_o

    def _forced_rem62(self, rows, s_):
        assert self.c59 is not None
        st = self.c59
        return (st["pdir"][rows, s_].sum(-1) == 0) & (st["pinn"][rows, s_].sum(-1) == 1)

    def _rem_set62(self, rows, s_, rr_bits, yes):
        assert self.c59 is not None
        st = self.c59
        mask = torch.zeros(self.b_size, dtype=torch.bool, device=self.dev)
        mask[rows[yes]] = True
        bits = poly_zeros((self.b_size,), self.dev, use128=self.use128)
        bits[rows] = rr_bits
        ms = torch.zeros(self.b_size, dtype=torch.float64, device=self.dev)
        ms[rows] = st["Mc"][rows, s_]
        sz = torch.zeros(self.b_size, dtype=torch.int64, device=self.dev)
        sz[rows] = poly_popcount(st["bits"][rows, s_], st["M"])
        self.rx = dict(mask=mask, bits=bits, MS=ms, sizeS=sz)

    def _rem_open(self, rows, s_top, yes, rr_bits, j: int):
        assert self.c59 is not None
        st = self.c59
        yi = yes.nonzero().flatten()
        if not len(yi):
            return
        rr, sr, d_bits = rows[yi], s_top[yi], rr_bits[yi]
        s_new = self._c59_free(rr)
        p_rem = st["P"][rr, sr].clone()
        st["act"][rr, s_new] = True
        st["bits"][rr, s_new] = d_bits
        st["R"][rr, s_new] = d_bits
        st["depth"][rr, s_new] = 2
        st["top"][rr, s_new] = sr
        st["ns"][rr, s_new] = 0
        st["P"][rr, s_new] = p_rem
        st["Mc"][rr, s_new] = mass_of(p_rem)
        st["act"][rr, sr] = False
        st["R"][rr, sr] = 0
        st["code"][rr, j] |= 16
        st["rembits"][rr, j] = d_bits

    def _c59_open_top(self, orow, csel, j, g, sig, k_claimed, n, md, mdep, adep, var_dep, p_main, kmag, w, m_slots):
        assert self.c59 is not None
        st = self.c59
        pm = p_main()[orow]
        suf = poly_range(j + 1, (n[orow] - 1).clamp_min(0), self.dev, use128=self.use128)
        rest = suf & ~k_claimed[orow] & ~csel
        nrest = poly_popcount(rest, m_slots)
        srest = poly_sum_m(md, orow, rest, m_slots)
        lo, a_a = srest + mdep[orow], srest + adep[orow]
        rk = torch.where(nrest == 0, torch.where(var_dep[orow], torch.full_like(nrest, REST_VARDEP), torch.full_like(nrest, REST_FIXED)), torch.full_like(nrest, REST_FREE))
        sx = poly_sum_m(md, orow, csel, m_slots)
        po, _, ok, mx = self._c59_draw_obj(orow, g[orow], sig, pm, sx, lo, a_a, rk, mdep[orow], kmag[orow], w[orow], j, csel, 1, torch.zeros_like(sx), nrest, poly_popcount(csel, m_slots), torch.ones_like(nrest, dtype=torch.bool), False)
        s_new = self._c59_free(orow)
        st["act"][orow, s_new] = True
        st["bits"][orow, s_new] = csel
        st["R"][orow, s_new] = csel
        st["depth"][orow, s_new] = 1
        st["top"][orow, s_new] = s_new
        st["ns"][orow, s_new] = 0
        st["P"][orow, s_new] = torch.where(ok[:, None], po, torch.full_like(po, math.nan))
        st["Mc"][orow, s_new] = mx
        st["code"][orow, j] |= 1
        st["topbits"][orow, j] = csel
        return s_new

    def _c59_open_sub(self, orow, s_, ds, j, g, sig, md, kmag, w, m_slots):
        assert self.c59 is not None
        st = self.c59
        r_prev = st["R"][orow, s_]
        pr = st["P"][orow, s_].clone()
        isrem = _bits_equal(ds, r_prev, self.use128)
        s_new = self._c59_free(orow)
        psub = pr.clone()
        msub = mass_of(pr)
        nr = (~isrem).nonzero().flatten()
        if len(nr):
            rr, sr, d_bits = orow[nr], s_[nr], ds[nr]
            rest = r_prev[nr] & ~d_bits
            nrest = poly_popcount(rest, m_slots)
            srest = poly_sum_m(md, rr, rest, m_slots)
            rk = torch.where(nrest == 1, torch.full_like(nrest, REST_FIXED), torch.full_like(nrest, REST_FREE))
            sx = poly_sum_m(md, rr, d_bits, m_slots)
            po, rec, ok, md_val = self._c59_draw_obj(rr, g[rr], sig, pr[nr], sx, srest, srest, rk, srest, kmag[rr], w[rr], j, d_bits, 4, st["Mc"][rr, sr], nrest, poly_popcount(st["bits"][rr, sr], m_slots), torch.zeros_like(nrest, dtype=torch.bool), True)
            psub[nr] = torch.where(ok[:, None], po, torch.full_like(po, math.nan))
            msub[nr] = md_val
            st["P"][rr, sr] = rec
            st["R"][rr, sr] = rest
            st["ns"][rr, sr] += 1
        rm = isrem.nonzero().flatten()
        if len(rm):
            st["act"][orow[rm], s_[rm]] = False
            st["R"][orow[rm], s_[rm]] = 0
        st["act"][orow, s_new] = True
        st["bits"][orow, s_new] = ds
        st["R"][orow, s_new] = ds
        st["depth"][orow, s_new] = 2
        st["top"][orow, s_new] = s_
        st["ns"][orow, s_new] = 0
        st["P"][orow, s_new] = psub
        st["Mc"][orow, s_new] = msub
        st["code"][orow, j] |= 2
        st["subbits"][orow, j] = ds

    def c59_hook(self, g, j: int, act, forced, drawn, p, rt, m, n, mask, var_dep, w, kmag, mu, mj, loj, aj, ptot, stats):
        st = self.c59
        if st is None:
            return forced, drawn
        dd = torch.float64
        jb = poly_bit(j, self.dev, use128=self.use128)
        st["cmask"] = torch.zeros(self.b_size, dtype=torch.bool, device=self.dev)
        rows = act & ~forced
        if not bool(rows.any()):
            return forced, drawn
        sig = st["sig"]
        md = m.double()
        st["md"], st["M"], st["j"] = md, self.m_slots, j
        self.rx = None
        r_all = torch.arange(self.b_size, device=self.dev)
        dep = (n - 1).clamp_min(0)
        mdep, adep = md[r_all, dep], st["adep"]
        spj = st["sp"][:, j]

        def owner_of():
            own = st["act"] & poly_test(st["R"], j, batch_ndim=2)
            return own.any(1), own.float().argmax(1)

        def p_main():
            return rt - torch.where(st["act"][..., None], st["P"], torch.zeros_like(st["P"])).sum(1)

        k_claimed = _bits_claimed(st["act"], st["R"], self.use128)
        has_own, ow = owner_of()
        main_rows = rows & ~has_own
        assert not bool((main_rows & poly_any(k_claimed)).any()), "O65B sampler: main emission inside open group"
        oc_all = self.plan["cls"][:, j]
        op = main_rows & (oc_all >= 0)
        if bool(op.any()):
            orow = op.nonzero().flatten()
            oc = oc_all[orow]
            glen = self.plan["glen"][orow, j]
            csel = poly_range(j, j + glen, self.dev, use128=self.use128)
            cx = torch.full((self.b_size,), -1, dtype=torch.int64, device=self.dev)
            cx[orow] = oc
            self.xcls62ctx = cx
            try:
                s_new = self._c59_open_top(orow, csel, j, g, sig, k_claimed, n, md, mdep, adep, var_dep, p_main, kmag, w, self.m_slots)
            finally:
                self.xcls62ctx = None
            st["cls"][orow, s_new] = oc
            st["pdir"][orow, s_new] = vocab_tensor("dir", self.dev)[oc]
            st["pinn"][orow, s_new] = vocab_tensor("cinn", self.dev)[oc]
            st["clsj"][orow, j] = oc
            has_own, ow = owner_of()

        o_r = st["R"][r_all, ow]
        trow = rows & has_own & (st["depth"][r_all, ow] == 1) & (poly_popcount(o_r, self.m_slots) >= 2)
        s_in = self.plan["inner"][:, j]
        irow = trow & (s_in >= 0)
        if bool(irow.any()):
            orow = irow.nonzero().flatten()
            sw, s_idx = ow[orow], s_in[orow]
            size = vocab_tensor("inv", self.dev)[s_idx].sum(1)
            ds = poly_range(j, j + size, self.dev, use128=self.use128)
            st["pinn"][orow, sw, s_idx] -= 1
            rb_ = st["R"][orow, sw]
            rx = self._forced_rem62(orow, sw)
            self._rem_set62(orow, sw, rb_ & ~ds, rx)
            self._c59_open_sub(orow, sw, ds, j, g, sig, md, kmag, w, self.m_slots)
            self.rx = None
            st["pinn"][orow[rx], sw[rx]] = 0
            self._rem_open(orow, sw, rx, rb_ & ~ds, j)
            has_own, ow = owner_of()

        o_r = st["R"][r_all, ow]
        n_r = poly_popcount(o_r, self.m_slots)
        crow = rows & has_own
        pj = torch.full((self.b_size, 4), math.nan, dtype=dd, device=self.dev)
        cr = (crow & (n_r == 1)).nonzero().flatten()
        if len(cr):
            pj[cr] = st["P"][cr, ow[cr]]
            d1c = cr[st["depth"][cr, ow[cr]] == 1]
            if len(d1c):
                st["pdir"][d1c, ow[d1c]] -= F.one_hot(spj[d1c], NSP)
            self._c59_close(cr, ow[cr])
        er = (crow & (n_r >= 2)).nonzero().flatten()
        if len(er):
            s_ = ow[er]
            rest = st["R"][er, s_] & ~jb
            d1 = st["depth"][er, s_] == 1
            rxe = torch.zeros(len(er), dtype=torch.bool, device=self.dev)
            if bool(d1.any()):
                i1 = d1.nonzero().flatten()
                st["pdir"][er[i1], s_[i1]] -= F.one_hot(spj[er[i1]], NSP)
                rxe[i1] = self._forced_rem62(er[i1], s_[i1])
                self._rem_set62(er[i1], s_[i1], rest[i1], rxe[i1])
            nrest = poly_popcount(rest, self.m_slots)
            srest = poly_sum_m(md, er, rest, self.m_slots)
            rk = torch.where(nrest == 1, torch.full_like(nrest, REST_FIXED), torch.full_like(nrest, REST_FREE))
            ps_vec = st["P"][er, s_]
            ms = mass_of(ps_vec)
            zb = torch.zeros_like(nrest, dtype=torch.bool)
            role = role_feats(torch.where(st["depth"][er, s_] == 2, 3, 2), ms, st["Mc"][er, s_], ms - md[er, j] - srest, nrest, poly_popcount(st["bits"][er, s_], self.m_slots), zb, zb)
            po_, rec_, ok_ = self._c59_draw_split(er, g[er], sig, ps_vec, md[er, j], srest, srest, rk, srest, kmag[er], w[er], role)
            self.rx = None
            pj[er] = torch.where(ok_[:, None], po_, torch.full_like(po_, math.nan))
            st["P"][er, s_] = rec_
            st["R"][er, s_] = rest
            if bool(rxe.any()):
                ir = rxe.nonzero().flatten()
                st["pinn"][er[ir], s_[ir]] = 0
                self._rem_open(er, s_, rxe, rest, j)
        st["code"][:, j] |= torch.where(crow, 4, 0)
        st["cmask"] = crow
        st["pj"] = pj
        stats["c59_code"] = st["code"]
        stats["c59_top"] = st["topbits"]
        stats["c59_sub"] = st["subbits"]
        stats["c61_rem"] = st["rembits"]
        stats["c62_cls"] = st["clsj"]
        opened = (st["code"] & 1) > 0
        stats["switch"] = torch.where(opened.any(1), opened.float().argmax(1), torch.full_like(opened[:, 0], -1, dtype=torch.long))
        stats.setdefault("hazard", torch.full(opened.shape, math.nan, dtype=dd, device=self.dev))
        return forced | crow, drawn & ~crow

    def c59_src(self, prefix_p, fq, j: int) -> torch.Tensor:
        if self.c59 is None:
            return prefix_p[fq, j].double()
        if prefix_p is None:
            return self.c59["pj"][fq]
        return torch.where(self.c59["cmask"][fq][:, None], self.c59["pj"][fq], prefix_p[fq, j].double())


