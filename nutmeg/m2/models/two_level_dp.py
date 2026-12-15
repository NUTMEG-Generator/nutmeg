"""Exact two-level completion DP table and CUDA Triton kernels for elevated slot capacities."""
from __future__ import annotations

import hashlib
import math
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import torch

from ..geometry.masks import (
    residual_window_for_slot_cap,
    s_max_for_slot_cap,
    validate_slot_cap,
)


def dense_completion_layers(
    qtok: torch.Tensor,
    mtok: torch.Tensor,
    s_max: int,
    b_range: tuple[int, int],
    q_range: tuple[int, int],
    l_range: tuple[int, int],
) -> torch.Tensor:
    """Reference dense FP64 exact completion DP ``P[j, s, iB, iQ, iLe, iLm]``."""
    q_list = qtok.detach().cpu().long().tolist()
    m_list = mtok.detach().cpu().double().tolist()
    ntok = len(q_list)
    nB = b_range[1] - b_range[0] + 1
    nQ = q_range[1] - q_range[0] + 1
    nL = l_range[1] - l_range[0] + 1
    sh = (nB, nQ, nL, nL)
    P = torch.full((ntok + 1, int(s_max) + 1) + sh, math.inf, dtype=torch.float64)
    P[ntok, :, -b_range[0], -q_range[0], -l_range[0], -l_range[0]] = 0.0

    def _sl(d: int, n: int) -> tuple[slice, slice]:
        return (slice(0, n - d), slice(d, n)) if d >= 0 else (slice(-d, n), slice(0, n + d))

    for j in range(ntok - 1, -1, -1):
        P[j].copy_(P[j + 1])
        dq, db, dle, dlm = (int(v) for v in q_list[j])
        mj = float(m_list[j])
        if dq == 0 and db == 0 and dle == 0 and dlm == 0 and mj >= 0.0:
            continue
        if abs(db) >= nB or abs(dq) >= nQ or abs(dle) >= nL or abs(dlm) >= nL:
            continue
        sb, db_ = _sl(db, nB)
        sq, dq_ = _sl(dq, nQ)
        se, de_ = _sl(dle, nL)
        sm, dm_ = _sl(dlm, nL)
        Pj = P[j]
        for s in range(1, int(s_max) + 1):
            cand = Pj[s - 1, sb, sq, se, sm] + mj
            torch.minimum(Pj[s, db_, dq_, de_, dm_], cand, out=Pj[s, db_, dq_, de_, dm_])
    return P


def _build_q_sparse_tables(
    Pinf: torch.Tensor,
    nsat: torch.Tensor,
    nmin: torch.Tensor,
    shape: tuple[int, int, int, int],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    nB, nQ, nLe, nLm = shape
    K = int(math.floor(math.log2(max(nQ, 1)))) + 1
    nt1 = int(Pinf.shape[0])
    L2 = nLe * nLm
    p0 = Pinf.view(nt1, nB, nQ, L2).permute(0, 1, 3, 2).contiguous()
    s0 = nsat.view(nt1, nB, nQ, L2).permute(0, 1, 3, 2).contiguous()
    m0 = nmin.view(nt1, nB, nQ, L2).permute(0, 1, 3, 2).contiguous()

    ST = torch.full((K, nt1, nB, L2, nQ), math.inf, dtype=Pinf.dtype, device=Pinf.device)
    SS = torch.zeros((K, nt1, nB, L2, nQ), dtype=torch.uint8, device=Pinf.device)
    SM = torch.full((K, nt1, nB, L2, nQ), 255, dtype=torch.uint8, device=Pinf.device)
    ST[0].copy_(p0)
    SS[0].copy_(s0)
    SM[0].copy_(m0)
    for k in range(1, K):
        step = 1 << (k - 1)
        w = nQ - (1 << k) + 1
        if w <= 0:
            break
        ST[k, :, :, :, :w] = torch.minimum(ST[k - 1, :, :, :, :w], ST[k - 1, :, :, :, step : step + w])
        SS[k, :, :, :, :w] = torch.maximum(SS[k - 1, :, :, :, :w], SS[k - 1, :, :, :, step : step + w])
        SM[k, :, :, :, :w] = torch.minimum(SM[k - 1, :, :, :, :w], SM[k - 1, :, :, :, step : step + w])
    return ST.contiguous(), SS.contiguous(), SM.contiguous()


def build_two_level_completion_dict(
    qtok: torch.Tensor,
    mtok: torch.Tensor,
    s_max: int,
    *,
    b_range: tuple[int, int] | None = None,
    q_range: tuple[int, int] | None = None,
    l_range: tuple[int, int] = (-3, 3),
    dtype: torch.dtype = torch.float64,
    build_sparse: bool = False,
) -> dict[str, Any]:
    """Build exact compact two-level completion table ``(Pinf, nsat, nmin, off, band)``."""
    s_max = int(s_max)
    if s_max >= 255:
        raise ValueError(f"TwoLevelCompletionTable uint8 nmin/nsat requires s_max < 255, got {s_max}")
    q_list = qtok.detach().cpu().long().tolist()
    m_list = mtok.detach().cpu().double().tolist()
    ntok = len(q_list)
    br = (-8, s_max) if b_range is None else tuple(int(v) for v in b_range)
    qr = (-16, 72) if q_range is None else tuple(int(v) for v in q_range)
    lr = tuple(int(v) for v in l_range)

    nB = br[1] - br[0] + 1
    nQ = qr[1] - qr[0] + 1
    nL = lr[1] - lr[0] + 1
    sh = (nB, nQ, nL, nL)
    G = nB * nQ * nL * nL

    Pinf = torch.full((ntok + 1, G), math.inf, dtype=dtype)
    nsat = torch.zeros((ntok + 1, G), dtype=torch.uint8)
    nmin = torch.full((ntok + 1, G), 255, dtype=torch.uint8)
    off = torch.zeros((ntok + 1, G), dtype=torch.int64)
    bands: list[torch.Tensor] = []

    P_cur = torch.full((s_max + 1,) + sh, math.inf, dtype=torch.float64)
    P_cur[:, -br[0], -qr[0], -lr[0], -lr[0]] = 0.0

    def _sl(d: int, n: int) -> tuple[slice, slice]:
        return (slice(0, n - d), slice(d, n)) if d >= 0 else (slice(-d, n), slice(0, n + d))

    g_zero = (((-br[0]) * nQ + (-qr[0])) * nL + (-lr[0])) * nL + (-lr[0])

    def _record_suffix(j_idx: int, prev_identical: bool = False) -> None:
        if prev_identical:
            Pinf[j_idx].copy_(Pinf[j_idx + 1])
            nsat[j_idx].copy_(nsat[j_idx + 1])
            nmin[j_idx].copy_(nmin[j_idx + 1])
            off[j_idx].copy_(off[j_idx + 1])
            return
        flat = P_cur.view(s_max + 1, G)
        pinf_64 = flat[s_max]
        reach = torch.isfinite(pinf_64)
        Pinf[j_idx] = pinf_64.to(dtype)
        if not bool(reach.any()):
            return
        pinf_d = Pinf[j_idx]
        flat_d = flat.to(dtype)
        fin = torch.isfinite(flat_d)
        nm_t = torch.where(reach, fin.to(torch.uint8).argmax(dim=0).to(torch.uint8), torch.full((G,), 255, dtype=torch.uint8))
        eq_inf = fin & (flat_d == pinf_d[None, :])
        ns_t = torch.where(reach, eq_inf.to(torch.uint8).argmax(dim=0).to(torch.uint8), torch.zeros(G, dtype=torch.uint8))
        nm_t[g_zero] = 0
        ns_t[g_zero] = 0
        nmin[j_idx] = nm_t
        nsat[j_idx] = ns_t
        blen = (ns_t.to(torch.int64) - nm_t.to(torch.int64)).clamp_min(0)
        has_b = reach & (blen > 0)
        if bool(has_b.any()):
            cur_base = sum(int(b.numel()) for b in bands)
            gs = has_b.nonzero().flatten()
            lens = blen[gs]
            offs = torch.cumsum(lens, dim=0) - lens + cur_base
            off[j_idx, gs] = offs
            tot = int(lens.sum().item())
            g_rep = torch.repeat_interleave(gs, lens)
            local_starts = offs - cur_base
            s_rep = (
                torch.arange(tot, dtype=torch.int64)
                - torch.repeat_interleave(local_starts, lens)
                + torch.repeat_interleave(nm_t[gs].to(torch.int64), lens)
            )
            bands.append(flat_d[s_rep, g_rep].contiguous())

    _record_suffix(ntok, prev_identical=False)
    for j in range(ntok - 1, -1, -1):
        dq, db, dle, dlm = (int(v) for v in q_list[j])
        mj = float(m_list[j])
        if (dq == 0 and db == 0 and dle == 0 and dlm == 0 and mj >= 0.0) or (
            abs(db) >= nB or abs(dq) >= nQ or abs(dle) >= nL or abs(dlm) >= nL
        ):
            _record_suffix(j, prev_identical=True)
            continue
        sb, db_ = _sl(db, nB)
        sq, dq_ = _sl(dq, nQ)
        se, de_ = _sl(dle, nL)
        sm, dm_ = _sl(dlm, nL)
        for s in range(1, s_max + 1):
            cand = P_cur[s - 1, sb, sq, se, sm] + mj
            torch.minimum(P_cur[s, db_, dq_, de_, dm_], cand, out=P_cur[s, db_, dq_, de_, dm_])
        _record_suffix(j, prev_identical=False)

    band = torch.cat(bands) if bands else torch.empty(0, dtype=dtype)
    out: dict[str, Any] = dict(
        Pinf=Pinf.contiguous(),
        nsat=nsat.contiguous(),
        nmin=nmin.contiguous(),
        off=off.contiguous(),
        band=band.contiguous(),
        s_max=s_max,
        ntok=ntok,
        b_range=list(br),
        q_range=list(qr),
        l_range=list(lr),
        shape=list(sh),
        G=G,
        dtype=str(dtype),
    )
    if build_sparse:
        st, ss, sm = _build_q_sparse_tables(out["Pinf"], out["nsat"], out["nmin"], sh)
        out["ST"], out["SS"], out["SM"] = st, ss, sm
    return out


class TwoLevelCompletionTable:
    """Exact two-level completion table for ``C`` at elevated capacities (``S_MAX = 63`` or ``119``)."""

    def __init__(self, data: Mapping[str, Any], device: torch.device | str = "cpu"):
        self.dev = torch.device(device)
        self.Pinf: torch.Tensor = data["Pinf"].to(self.dev).contiguous()
        self.nsat: torch.Tensor = data["nsat"].to(self.dev).contiguous()
        self.nmin: torch.Tensor = data["nmin"].to(self.dev).contiguous()
        self.off: torch.Tensor = data["off"].to(self.dev).contiguous()
        self.band: torch.Tensor = data["band"].to(self.dev).contiguous()
        self.s_max = int(data["s_max"])
        self.ntok = int(data["ntok"])
        self.b_range: tuple[int, int] = (int(data["b_range"][0]), int(data["b_range"][1]))
        self.q_range: tuple[int, int] = (int(data["q_range"][0]), int(data["q_range"][1]))
        self.l_range: tuple[int, int] = (int(data["l_range"][0]), int(data["l_range"][1]))
        sh = data["shape"]
        self.shape: tuple[int, int, int, int] = (int(sh[0]), int(sh[1]), int(sh[2]), int(sh[3]))
        self.nB, self.nQ, self.nLe, self.nLm = self.shape
        self.G = int(data["G"])
        self._ST: torch.Tensor | None = data["ST"].to(self.dev).contiguous() if "ST" in data else None
        self._SS: torch.Tensor | None = data["SS"].to(self.dev).contiguous() if "SS" in data else None
        self._SM: torch.Tensor | None = data["SM"].to(self.dev).contiguous() if "SM" in data else None
        self._lg2: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> "TwoLevelCompletionTable":
        dev = torch.device(device)
        if dev == self.dev:
            return self
        d: dict[str, Any] = dict(
            Pinf=self.Pinf, nsat=self.nsat, nmin=self.nmin, off=self.off, band=self.band,
            s_max=self.s_max, ntok=self.ntok, b_range=self.b_range, q_range=self.q_range,
            l_range=self.l_range, shape=self.shape, G=self.G,
        )
        if self._ST is not None and self._SS is not None and self._SM is not None:
            d["ST"], d["SS"], d["SM"] = self._ST, self._SS, self._SM
        return TwoLevelCompletionTable(d, device=dev)

    def ensure_sparse(self) -> None:
        if self._ST is None or self._SS is None or self._SM is None:
            self._ST, self._SS, self._SM = _build_q_sparse_tables(self.Pinf, self.nsat, self.nmin, self.shape)
        if self._lg2 is None:
            lg = [0] + [int(math.floor(math.log2(k))) for k in range(1, self.nQ + 1)]
            self._lg2 = torch.tensor(lg, dtype=torch.long, device=self.dev)

    def memory_bytes(self, *, include_sparse: bool = False) -> int:
        tot = sum(t.numel() * t.element_size() for t in (self.Pinf, self.nsat, self.nmin, self.off, self.band))
        if include_sparse and self._ST is not None and self._SS is not None and self._SM is not None:
            tot += sum(t.numel() * t.element_size() for t in (self._ST, self._SS, self._SM))
        return int(tot)

    def lookup_flat(self, j: torch.Tensor, s: torch.Tensor, g: torch.Tensor, in_grid: torch.Tensor) -> torch.Tensor:
        jj = j.long().clamp(0, self.ntok)
        ss = s.long().clamp(0, self.s_max)
        gg = g.long().clamp(0, self.G - 1)
        ns = self.nsat[jj, gg].long()
        nm = self.nmin[jj, gg].long()
        ok = in_grid & (nm != 255) & (ss >= nm)
        is_sat = ok & (ss >= ns)
        is_band = ok & (ss < ns)
        out = torch.full(ok.shape, math.inf, dtype=torch.float64, device=self.dev)
        if bool(is_sat.any()):
            out[is_sat] = self.Pinf[jj[is_sat], gg[is_sat]].double()
        if bool(is_band.any()):
            idx_b = self.off[jj[is_band], gg[is_band]] + (ss[is_band] - nm[is_band])
            out[is_band] = self.band[idx_b].double()
        return out

    def value(self, j: torch.Tensor, s: torch.Tensor, y_bqll: torch.Tensor) -> torch.Tensor:
        yb, yq, yle, ylm = y_bqll[..., 0].long(), y_bqll[..., 1].long(), y_bqll[..., 2].long(), y_bqll[..., 3].long()
        in_grid = (
            (yb >= self.b_range[0]) & (yb <= self.b_range[1])
            & (yq >= self.q_range[0]) & (yq <= self.q_range[1])
            & (yle >= self.l_range[0]) & (yle <= self.l_range[1])
            & (ylm >= self.l_range[0]) & (ylm <= self.l_range[1])
        )
        g = (
            ((yb - self.b_range[0]).clamp(0, self.nB - 1) * self.nQ + (yq - self.q_range[0]).clamp(0, self.nQ - 1))
            * self.nLe
            + (yle - self.l_range[0]).clamp(0, self.nLe - 1)
        ) * self.nLm + (ylm - self.l_range[0]).clamp(0, self.nLm - 1)
        return self.lookup_flat(j, s, g, in_grid)

    def query_interval_min(
        self, j: torch.Tensor, s: torch.Tensor, yb: torch.Tensor, yle: torch.Tensor, ylm: torch.Tensor,
        q_lo: torch.Tensor, q_hi: torch.Tensor,
    ) -> torch.Tensor:
        self.ensure_sparse()
        assert self._ST is not None and self._SS is not None and self._SM is not None and self._lg2 is not None
        jj = j.long().to(self.dev)
        ss = s.long().to(self.dev).clamp(0, self.s_max)
        ib = yb.long().to(self.dev) - self.b_range[0]
        ile = yle.long().to(self.dev) - self.l_range[0]
        ilm = ylm.long().to(self.dev) - self.l_range[0]
        iql = (q_lo.long().to(self.dev) - self.q_range[0]).clamp(0, self.nQ - 1)
        iqh = (q_hi.long().to(self.dev) - self.q_range[0]).clamp(0, self.nQ - 1)
        in_range = (
            (ib >= 0) & (ib < self.nB) & (ile >= 0) & (ile < self.nLe) & (ilm >= 0) & (ilm < self.nLm)
            & (q_lo.long().to(self.dev) <= self.q_range[1]) & (q_hi.long().to(self.dev) >= self.q_range[0])
            & (iql <= iqh)
        )
        out = torch.full(jj.shape, math.inf, dtype=torch.float64, device=self.dev)
        if not bool(in_range.any()):
            return out
        idx_ok = in_range.nonzero(as_tuple=False).flatten()
        j_v, s_v, ib_v = jj[idx_ok], ss[idx_ok], ib[idx_ok]
        l2_v = ile[idx_ok] * self.nLm + ilm[idx_ok]
        ql_v, qh_v = iql[idx_ok], iqh[idx_ok]
        kk = self._lg2[(qh_v - ql_v + 1).clamp(1, self.nQ)]
        r0 = qh_v - (1 << kk) + 1
        p_min = torch.minimum(self._ST[kk, j_v, ib_v, l2_v, ql_v], self._ST[kk, j_v, ib_v, l2_v, r0]).double()
        s_max_rng = torch.maximum(self._SS[kk, j_v, ib_v, l2_v, ql_v], self._SS[kk, j_v, ib_v, l2_v, r0]).long()
        s_min_rng = torch.minimum(self._SM[kk, j_v, ib_v, l2_v, ql_v], self._SM[kk, j_v, ib_v, l2_v, r0]).long()
        sat = (s_v >= s_max_rng) & torch.isfinite(p_min)
        need_fb = torch.isfinite(p_min) & (s_v >= s_min_rng) & ~sat
        res_v = torch.full_like(p_min, math.inf)
        res_v[sat] = p_min[sat]
        if bool(need_fb.any()):
            fb = need_fb.nonzero(as_tuple=False).flatten()
            lens = (qh_v[fb] - ql_v[fb] + 1).long()
            tot = int(lens.sum().item())
            starts = torch.cumsum(lens, dim=0) - lens
            q_exp = torch.repeat_interleave(ql_v[fb], lens) + (
                torch.arange(tot, device=self.dev) - torch.repeat_interleave(starts, lens)
            )
            g_exp = (torch.repeat_interleave(ib_v[fb], lens) * self.nQ + q_exp) * (self.nLe * self.nLm) + torch.repeat_interleave(l2_v[fb], lens)
            vals = self.lookup_flat(
                torch.repeat_interleave(j_v[fb], lens),
                torch.repeat_interleave(s_v[fb], lens),
                g_exp,
                torch.ones(tot, dtype=torch.bool, device=self.dev),
            )
            seg_id = torch.repeat_interleave(torch.arange(len(fb), device=self.dev), lens)
            mins = torch.full((len(fb),), math.inf, dtype=torch.float64, device=self.dev)
            mins.scatter_reduce_(0, seg_id, vals, reduce="amin", include_self=True)
            res_v[fb] = mins
        out[idx_ok] = res_v
        return out


_TWO_LEVEL_TABLE_CACHE: dict[tuple, TwoLevelCompletionTable] = {}


def get_two_level_completion_table(
    qtok: torch.Tensor,
    mtok: torch.Tensor,
    slot_cap: int,
    *,
    device: torch.device | str = "cpu",
    b_range: tuple[int, int] | None = None,
    q_range: tuple[int, int] | None = None,
    l_range: tuple[int, int] | None = None,
    dtype: torch.dtype = torch.float64,
    cache_path: str | Path | None = None,
) -> TwoLevelCompletionTable:
    """Return a cached, channel-shared ``TwoLevelCompletionTable`` on ``device``."""
    cap = validate_slot_cap(slot_cap)
    s_max = s_max_for_slot_cap(cap)
    br_def, qr_def, lr_def, _, _ = residual_window_for_slot_cap(cap)
    br = br_def if b_range is None else (int(b_range[0]), int(b_range[1]))
    qr = qr_def if q_range is None else (int(q_range[0]), int(q_range[1]))
    lr = lr_def if l_range is None else (int(l_range[0]), int(l_range[1]))
    dev = torch.device(device)

    q_bytes = qtok.detach().cpu().long().contiguous().numpy().tobytes()
    m_bytes = mtok.detach().cpu().double().contiguous().numpy().tobytes()
    sig = hashlib.sha256(q_bytes + m_bytes).hexdigest()[:16]
    key = (cap, sig, br, qr, lr, str(dtype), str(dev))
    hit = _TWO_LEVEL_TABLE_CACHE.get(key)
    if hit is not None:
        return hit

    cpu_key = (cap, sig, br, qr, lr, str(dtype), "cpu")
    cpu_tbl = _TWO_LEVEL_TABLE_CACHE.get(cpu_key)
    if cpu_tbl is None:
        disk_path: Path | None = Path(cache_path) if cache_path is not None else None
        if disk_path is None:
            env_dir = os.environ.get("M2_TWO_LEVEL_CACHE_DIR", "").strip()
            if env_dir:
                disk_path = Path(env_dir) / f"two_level_cap{cap}_{sig}_{str(dtype).split('.')[-1]}.pt"
        if disk_path is not None and disk_path.exists():
            data = torch.load(disk_path, map_location="cpu", weights_only=True)
        else:
            data = build_two_level_completion_dict(
                qtok, mtok, s_max, b_range=br, q_range=qr, l_range=lr, dtype=dtype, build_sparse=False
            )
            if disk_path is not None:
                disk_path.parent.mkdir(parents=True, exist_ok=True)
                tmp = disk_path.with_suffix(f".pt.tmp.{os.getpid()}.{threading.get_ident()}")
                torch.save(data, tmp)
                os.replace(tmp, disk_path)
        cpu_tbl = TwoLevelCompletionTable(data, device="cpu")
        _TWO_LEVEL_TABLE_CACHE[cpu_key] = cpu_tbl

    tbl = cpu_tbl if dev.type == "cpu" else cpu_tbl.to(dev)
    _TWO_LEVEL_TABLE_CACHE[key] = tbl
    return tbl


def _get_triton_two_level_kernels():
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice

    @triton.jit(do_not_specialize=["n"])
    def _tl_minimum(
        nuc_a, nuc_z, x, last_ptr, budget_ptr, energy_ids, minimum,
        pinf_ptr, nsat_ptr, nmin_ptr, off_ptr, band_ptr, output, n,
        isotopes: tl.constexpr, tile: tl.constexpr, rows: tl.constexpr,
        b_lo: tl.constexpr, b_hi: tl.constexpr, q_lo: tl.constexpr, q_hi: tl.constexpr,
        l_lo: tl.constexpr, l_hi: tl.constexpr, nQ: tl.constexpr, nLe: tl.constexpr, nLm: tl.constexpr, G: tl.constexpr,
    ):
        r = tl.program_id(0) * rows + tl.arange(0, rows)
        j = tl.arange(0, tile)
        live, iso = r < n, j < isotopes
        last_r = tl.load(last_ptr + r, live, 0).to(tl.int64)
        bud_r = tl.load(budget_ptr + r, live, 0).to(tl.int64)
        e_id = tl.load(energy_ids + r, live, 0)
        eq = tl.load(x + 4 * r, live, 0).to(tl.int64)
        eb = tl.load(x + 4 * r + 1, live, 0).to(tl.int64)
        ele = tl.load(x + 4 * r + 2, live, 0).to(tl.int64)
        elm = tl.load(x + 4 * r + 3, live, 0).to(tl.int64)
        dq = eq[:, None] - tl.load(nuc_z + j, iso, 0).to(tl.int64)[None, :]
        db = eb[:, None] - tl.load(nuc_a + j, iso, 0).to(tl.int64)[None, :]
        le_ok = (ele >= l_lo) & (ele <= l_hi) & (elm >= l_lo) & (elm <= l_hi)
        in_grid = live[:, None] & iso[None, :] & le_ok[:, None] & (db >= b_lo) & (db <= b_hi) & (dq >= q_lo) & (dq <= q_hi)
        g = (((db - b_lo) * nQ + (dq - q_lo)) * nLe + (ele[:, None] - l_lo)) * nLm + (elm[:, None] - l_lo)
        idx = last_r[:, None] * G + g
        ns = tl.load(nsat_ptr + idx, in_grid, 0).to(tl.int64)
        nm = tl.load(nmin_ptr + idx, in_grid, 255).to(tl.int64)
        reach = in_grid & (nm != 255) & (bud_r[:, None] >= nm)
        is_sat = reach & (bud_r[:, None] >= ns)
        is_band = reach & (bud_r[:, None] < ns)
        p_sat = tl.load(pinf_ptr + idx, is_sat, float("inf")).to(tl.float64)
        b_off = tl.load(off_ptr + idx, is_band, 0).to(tl.int64)
        p_band = tl.load(band_ptr + b_off + (bud_r[:, None] - nm), is_band, float("inf")).to(tl.float64)
        particle = tl.where(is_sat, p_sat, tl.where(is_band, p_band, float("inf")))
        min_rem = tl.load(minimum + e_id[:, None] * isotopes + j[None, :], live[:, None] & iso[None, :], 0.0)
        tl.store(output + r, tl.min(tl.where(reach, particle + min_rem, float("inf")), 1), live)

    @triton.jit(do_not_specialize=["n"])
    def _tl_candidate(
        x, last_ptr, budget_ptr, energy_ids, energy, W, mass, nuc_a, nuc_z, ref, allow_ground, floor_e, lower, minimum,
        pinf_ptr, nsat_ptr, nmin_ptr, off_ptr, band_ptr, output, n,
        isotopes: tl.constexpr, tile: tl.constexpr, rows: tl.constexpr, allow_null: tl.constexpr,
        b_lo: tl.constexpr, b_hi: tl.constexpr, q_lo: tl.constexpr, q_hi: tl.constexpr,
        l_lo: tl.constexpr, l_hi: tl.constexpr, nQ: tl.constexpr, nLe: tl.constexpr, nLm: tl.constexpr, G: tl.constexpr,
    ):
        r = tl.program_id(0) * rows + tl.arange(0, rows)
        j = tl.arange(0, tile)
        live, iso = r < n, j < isotopes
        last_r = tl.load(last_ptr + r, live, 0).to(tl.int64)
        bud_r = tl.load(budget_ptr + r, live, 0).to(tl.int64)
        e_id = tl.load(energy_ids + r, live, 0)
        eq = tl.load(x + 4 * r, live, 0).to(tl.int64)
        eb = tl.load(x + 4 * r + 1, live, 0).to(tl.int64)
        ele = tl.load(x + 4 * r + 2, live, 0).to(tl.int64)
        elm = tl.load(x + 4 * r + 3, live, 0).to(tl.int64)
        dq = eq[:, None] - tl.load(nuc_z + j, iso, 0).to(tl.int64)[None, :]
        db = eb[:, None] - tl.load(nuc_a + j, iso, 0).to(tl.int64)[None, :]
        le_ok = (ele >= l_lo) & (ele <= l_hi) & (elm >= l_lo) & (elm <= l_hi)
        in_grid = live[:, None] & iso[None, :] & le_ok[:, None] & (db >= b_lo) & (db <= b_hi) & (dq >= q_lo) & (dq <= q_hi)
        g = (((db - b_lo) * nQ + (dq - q_lo)) * nLe + (ele[:, None] - l_lo)) * nLm + (elm[:, None] - l_lo)
        idx = last_r[:, None] * G + g
        ns = tl.load(nsat_ptr + idx, in_grid, 0).to(tl.int64)
        nm = tl.load(nmin_ptr + idx, in_grid, 255).to(tl.int64)
        reach = in_grid & (nm != 255) & (bud_r[:, None] >= nm)
        is_sat = reach & (bud_r[:, None] >= ns)
        is_band = reach & (bud_r[:, None] < ns)
        p_sat = tl.load(pinf_ptr + idx, is_sat, float("inf")).to(tl.float64)
        b_off = tl.load(off_ptr + idx, is_band, 0).to(tl.int64)
        p_band = tl.load(band_ptr + b_off + (bud_r[:, None] - nm), is_band, float("inf")).to(tl.float64)
        particle = tl.where(is_sat, p_sat, tl.where(is_band, p_band, float("inf")))
        ej = e_id[:, None] * isotopes + j[None, :]
        minimum_rem = tl.load(minimum + ej, live[:, None] & iso[None, :], 0.0)
        prefix = tl.load(mass + r, live, 0.0)
        w = tl.load(W + r, live, 1.0)
        ordinary = prefix + tl.min(tl.where(reach, particle + minimum_rem, float("inf")), 1) < w
        gt = tl.load(ref + j, iso, 0.0)
        lt = tl.load(lower + ej, live[:, None] & iso[None, :], 0.0)
        floor = tl.load(floor_e + j, iso, 0.0)
        g_allowed = tl.load(allow_ground + j, iso, False)
        incident = tl.load(energy + 2 * e_id, live, 0.0)
        lab = tl.load(energy + 2 * e_id + 1, live, 1.0)
        gamma = (lab / w)[:, None]
        beta_gamma = (incident / w)[:, None]
        v = prefix[:, None] + particle
        v2, w2, denom = v * v, (w * w)[:, None], (2.0 * w)[:, None]
        ev_g = (w2 + v2 - gt[None, :] * gt[None, :]) / denom
        ev_c_max = (w2 + v2 - lt * lt) / denom
        gamma_v = gamma * v
        ev_c = tl.where((ev_c_max != ev_c_max) | (gamma_v != gamma_v), float("nan"), tl.minimum(ev_c_max, gamma_v))
        pg = libdevice.sqrt(tl.where(ev_g * ev_g - v2 < 0, 0.0, ev_g * ev_g - v2))
        pc = libdevice.sqrt(tl.where(ev_c * ev_c - v2 < 0, 0.0, ev_c * ev_c - v2))
        margin_g = lab[:, None] - gamma * ev_g + beta_gamma * pg - floor[None, :]
        margin_c = lab[:, None] - gamma * ev_c + beta_gamma * pc - floor[None, :]
        possible = (g_allowed[None, :] & (v + gt[None, :] < w[:, None]) & (margin_g >= 0.0)) | ((v + lt < w[:, None]) & (margin_c >= 0.0))
        if allow_null:
            possible = tl.where(j[None, :] == 0, v < w[:, None], possible)
        closed = tl.sum((reach & possible).to(tl.int32), 1) != 0
        tl.store(output + r, ordinary & closed, live)

    return _tl_minimum, _tl_candidate


_TRITON_TWO_LEVEL_KERNELS = None


class MultiChannelTwoLevelFusedSupport:
    """Bitwise-exact Triton CUDA completion + joint-support masks reading ``TwoLevelCompletionTable``."""

    def __init__(self, tables, two_level: TwoLevelCompletionTable):
        if torch.device(tables.dev).type != "cuda":
            raise ValueError("MultiChannelTwoLevelFusedSupport requires CUDA")
        global _TRITON_TWO_LEVEL_KERNELS
        import triton

        if _TRITON_TWO_LEVEL_KERNELS is None:
            _TRITON_TWO_LEVEL_KERNELS = _get_triton_two_level_kernels()
        self.tables = tables
        self.tl = two_level.to(tables.dev)
        self.dev = torch.device(tables.dev)
        self._triton = triton
        self._minimum, self._candidate = _TRITON_TWO_LEVEL_KERNELS
        self.n_iso = int(tables.nucA.numel())
        self.tile = int(triton.next_power_of_2(max(self.n_iso, 1)))
        self.tokens = torch.arange(len(tables.part), device=self.dev)

    def _energies(self, E: torch.Tensor):
        t = self.tables
        exact, mapping = torch.unique(E.contiguous().view(torch.int64), return_inverse=True)
        ue = exact.view(torch.float64)
        lower = t.continuum_floor(t.nucCls[None], ue[:, None]).contiguous()
        minimum = t.minimum_remnant_mass(ue).contiguous()
        lab = torch.stack((ue, ue + t.target_mass), dim=-1).contiguous()
        return mapping, lab, lower, minimum

    def _least(self, last, budget, X, eid, minimum):
        n = len(X)
        if n == 0:
            return minimum.new_empty(0)
        t, tl_t = self.tables, self.tl
        output = minimum.new_empty(n)
        self._minimum[(self._triton.cdiv(n, 2),)](
            t.nucA, t.nucZ, X.contiguous(), last.long().contiguous(), budget.long().contiguous(),
            eid.contiguous(), minimum, tl_t.Pinf, tl_t.nsat, tl_t.nmin, tl_t.off, tl_t.band, output, n,
            self.n_iso, self.tile, 2, tl_t.b_range[0], tl_t.b_range[1], tl_t.q_range[0], tl_t.q_range[1],
            tl_t.l_range[0], tl_t.l_range[1], tl_t.nQ, tl_t.nLe, tl_t.nLm, tl_t.G, enable_fp_fusion=False, num_warps=8,
        )
        return output

    def completion(self, last, budget, X, E):
        if not len(X):
            return E.new_empty(0)
        eid, _, _, minimum = self._energies(E)
        return self._least(last, budget, X, eid, minimum)

    def masks(self, last, budget, X, M, W, E, chunk=1024):
        t, tl_t = self.tables, self.tl
        allowed = (self.tokens[None] >= last[:, None]) & (budget[:, None] >= 1)
        row, token = allowed.nonzero(as_tuple=True)
        eid, lab, lower, minimum = self._energies(E)
        if len(row):
            nx = (X[row] - t.qtok[token]).contiguous()
            result = torch.empty(len(token), dtype=torch.bool, device=self.dev)
            self._candidate[(self._triton.cdiv(len(token), 2),)](
                nx, token.long().contiguous(), (budget[row] - 1).long().contiguous(), eid[row].contiguous(), lab,
                W[row].contiguous(), (M[row] + t.mtok[token]).contiguous(), t.nucA, t.nucZ, t._iso_ref,
                t._iso_ground, t._iso_lab_floor, lower, minimum, tl_t.Pinf, tl_t.nsat, tl_t.nmin, tl_t.off, tl_t.band,
                result, len(token), self.n_iso, self.tile, 2, t.allow_null_residual,
                tl_t.b_range[0], tl_t.b_range[1], tl_t.q_range[0], tl_t.q_range[1], tl_t.l_range[0], tl_t.l_range[1],
                tl_t.nQ, tl_t.nLe, tl_t.nLm, tl_t.G, enable_fp_fusion=False, num_warps=8,
            )
            allowed[row, token] = result
        eos = t.mode_masks(X, M, W, E).any(dim=1)
        least = self._least(last, budget, X, eid, minimum)
        return torch.cat((allowed, eos[:, None]), dim=1), least


__all__ = [
    "dense_completion_layers",
    "build_two_level_completion_dict",
    "TwoLevelCompletionTable",
    "get_two_level_completion_table",
    "MultiChannelTwoLevelFusedSupport",
]
