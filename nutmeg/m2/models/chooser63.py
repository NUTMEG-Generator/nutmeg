"""K91 C63 permutation chooser and count-canonicalization helpers."""
from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from .trunk90 import BRCEncoder

import torch
import torch.nn as nn

from ..charts.geom_base import D_E_50, D_REC, b_fourier, b_scalar, tf_budget

N_TYPES: int = 277
CHOOSER_SEED: int = 6301
CHOOSER_HIDDEN: int = 256
BIG: int = 1 << 20
NSP: int = 277
NEXTRA: int = 35
N_CH_IN_BASE: int = 587
N_CH_IN_ZDIM_DEFAULT: int = 16



# ------------------------------------------------------------------ Chooser63 & multiset helpers
def chooser_n_inputs(n_g: int, n_tok: int, n_s: int, n_types: int = N_TYPES) -> int:
    return int(n_g) + 4 + D_REC + 1 + 1 + D_E_50 + int(n_types) + 2 + int(n_tok) + int(n_s)


class Chooser(nn.Module):
    """Species + composite-class chooser head (zero-initialized output projections)."""

    def __init__(
        self,
        n_g: int,
        n_tok: int,
        n_s: int,
        n_types: int = N_TYPES,
        n_extra: int = 0,
        hidden: int = CHOOSER_HIDDEN,
        seed: int = CHOOSER_SEED,
    ):
        super().__init__()
        self.n_types = int(n_types)
        self.n_extra = int(n_extra)
        n_in = chooser_n_inputs(n_g, n_tok, n_s, n_types)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.trunk = nn.Sequential(nn.Linear(n_in, int(hidden)), nn.SiLU(), nn.Linear(int(hidden), int(hidden)), nn.SiLU())
            self.species = nn.Linear(int(hidden), self.n_types)
            if self.n_extra:
                self.extra = nn.Linear(int(hidden), self.n_extra)
        with torch.no_grad():
            self.species.weight.zero_()
            self.species.bias.zero_()
            if self.n_extra:
                self.extra.weight.zero_()
                self.extra.bias.zero_()

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        h = self.trunk(feat)
        out = self.species(h)
        if self.n_extra:
            out = torch.cat((out, self.extra(h)), dim=-1)
        return out.double()


def chooser_features(
    g_prev: torch.Tensor,
    prev4: torch.Tensor,
    rec: torch.Tensor,
    log_mu: torch.Tensor,
    b: torch.Tensor,
    cnt: torch.Tensor,
    t: torch.Tensor,
    nrem: torch.Tensor,
    tok_dep: torch.Tensor,
    s: torch.Tensor,
    dt: torch.dtype,
) -> torch.Tensor:
    b_d = b.double()
    x = (
        g_prev.detach().to(dt),
        prev4.detach().to(dt),
        rec.detach().to(dt),
        log_mu.detach().to(dt)[:, None],
        b_scalar(b_d).detach().to(dt)[:, None],
        b_fourier(b_d).detach().to(dt),
        torch.log1p(cnt.to(dt)),
        (t.to(dt) / 10.0)[:, None],
        (nrem.to(dt) / 10.0)[:, None],
        tok_dep.detach().to(dt),
        s.detach().to(dt),
    )
    return torch.cat(x, dim=-1)


def masked_log_softmax(logits: torch.Tensor, adm: torch.Tensor) -> torch.Tensor:
    l_masked = torch.where(adm, logits.double(), torch.full_like(logits, -math.inf, dtype=torch.float64))
    return l_masked - torch.logsumexp(l_masked, dim=-1, keepdim=True)


def chooser_draw(logp: torch.Tensor, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    pr = torch.exp(logp)
    c = torch.cumsum(pr, dim=-1)
    k = torch.searchsorted(c, (u.double() * c[:, -1])[:, None].contiguous(), right=True)[:, 0]
    last = torch.where(torch.isfinite(logp), torch.arange(logp.shape[1], device=logp.device)[None], -1).amax(1)
    k = torch.minimum(k, last.clamp_min(0))
    return k, logp.gather(1, k[:, None])[:, 0]


def remnant_mask(slot_mask: torch.Tensor) -> torch.Tensor:
    m_slots = slot_mask.shape[1]
    n = slot_mask.sum(1)
    return torch.arange(m_slots, device=slot_mask.device)[None] == (n - 1)[:, None]


def free_mask(slot_mask: torch.Tensor) -> torch.Tensor:
    return slot_mask.bool() & ~remnant_mask(slot_mask)


def canon_perm(classes: torch.Tensor, slot_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    sm = slot_mask.bool()
    key = classes.long().clone()
    key = torch.where(remnant_mask(sm), torch.full_like(key, BIG), key)
    key = torch.where(sm, key, torch.full_like(key, BIG + 1))
    perm = torch.argsort(key, dim=1, stable=True)
    return perm, torch.argsort(perm, dim=1)


def _take(x: torch.Tensor, perm: torch.Tensor) -> torch.Tensor:
    if x.dim() == 2:
        return x.gather(1, perm)
    return x.gather(1, perm.reshape(perm.shape + (1,) * (x.dim() - 2)).expand(perm.shape + x.shape[2:]))


def count_encode(encoder: BRCEncoder, enc: tuple[torch.Tensor, ...], classes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    identity, modes, slot, memory, memory_mask, scalars = enc
    perm, inv = canon_perm(classes[:, : modes.shape[1]], slot)
    idc, mdc, slc = _take(identity, perm), _take(modes, perm), _take(slot, perm)
    dep = remnant_mask(slc)
    role = torch.where(dep[..., None], encoder.dependent_role[None, None], torch.zeros_like(encoder.dependent_role)[None, None])
    s = encoder.scalar(scalars.to(identity))
    query = encoder.identity_proj(idc) + role + encoder.mode(mdc) + s[:, None]
    h = encoder.decoder(
        query,
        encoder.memory_proj(memory),
        tgt_key_padding_mask=~slc,
        memory_key_padding_mask=~memory_mask,
    )
    return _take(encoder.norm(h), inv), s


def remaining_counts(classes: torch.Tensor, slot_mask: torch.Tensor, n_types: int = N_TYPES) -> torch.Tensor:
    fm = free_mask(slot_mask)
    oh = torch.zeros(classes.shape + (int(n_types),), dtype=torch.float32, device=classes.device)
    oh.scatter_(-1, classes.long().clamp(0, int(n_types) - 1)[..., None], fm[..., None].float())
    return oh.flip(1).cumsum(1).flip(1)


def canonicalize_enc_chart(
    enc: tuple[torch.Tensor, ...],
    chart: dict[str, Any],
) -> tuple[tuple[torch.Tensor, ...], dict[str, Any], torch.Tensor]:
    perm, _ = canon_perm(chart["classes"], chart["slot_mask"])
    identity, modes, slot, memory, memory_mask, scalars = enc
    m_slots = modes.shape[1]
    pm = perm[:, :m_slots]
    enc2 = (_take(identity, pm), _take(modes, pm), _take(slot, pm), memory, memory_mask, scalars)
    ch2 = dict(chart)
    for k in ("fixed", "lower", "variable", "reference", "slot_mask", "classes"):
        if k in ch2:
            ch2[k] = _take(ch2[k], pm)
    return enc2, ch2, pm


def slot_map(cls_pos: torch.Tensor, p: torch.Tensor, cls_in: torch.Tensor, slot_mask: torch.Tensor) -> torch.Tensor:
    sm = slot_mask.bool()
    dep = remnant_mask(sm)

    def _key(c: torch.Tensor) -> torch.Tensor:
        k = torch.where(dep, torch.full_like(c, BIG - 1), c.long())
        return torch.where(sm, k, torch.full_like(k, BIG))

    pm = p[..., 1:].double().norm(dim=-1)
    o1 = torch.argsort(-pm, dim=1, stable=True)
    o2 = torch.argsort(_key(cls_pos).gather(1, o1), dim=1, stable=True)
    pos_sorted = o1.gather(1, o2)
    slot_sorted = torch.argsort(_key(cls_in), dim=1, stable=True)
    assert torch.equal(_key(cls_pos).gather(1, pos_sorted), _key(cls_in).gather(1, slot_sorted)), "class multiset changed"
    return torch.empty_like(pos_sorted).scatter_(1, pos_sorted, slot_sorted)


def to_standard(
    p: torch.Tensor,
    stats: dict[str, Any],
    cls_in: torch.Tensor,
    slot_mask: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, Any]]:
    sop = slot_map(stats["c63_cls"], p, cls_in, slot_mask)
    b_size, m_slots = sop.shape
    out = torch.zeros_like(p).scatter_(1, sop[..., None].expand(-1, -1, p.shape[-1]), p)
    st = dict(stats)
    for k in ("channel", "win_lo", "win_hi"):
        if k in st and torch.is_tensor(st[k]) and st[k].shape[:2] == (b_size, m_slots):
            st[k] = torch.empty_like(st[k]).scatter_(1, sop, st[k])
    if "partner" in st:
        pr = st["partner"]
        mapped = torch.where(pr >= 0, sop.gather(1, pr.clamp(0, m_slots - 1)), pr)
        st["partner"] = torch.empty_like(pr).scatter_(1, sop, mapped)
    st["c63_slot_of_pos"] = sop
    return out, st


class _FastChooserLogp(nn.Module):
    """Parameter-sharing compiled chooser_logp (exact FP32+TF32 -> FP64 logits)."""

    def __init__(self, ch63: Chooser, *, mask_classes: bool, dt: torch.dtype):
        super().__init__()
        self.ch63 = ch63
        self.n_types = int(ch63.n_types)
        self.n_extra = int(ch63.n_extra)
        self.mask_classes = bool(mask_classes)
        self.dt = dt

    def forward(
        self,
        g: torch.Tensor,
        tok: torch.Tensor,
        s: torch.Tensor,
        slot: torch.Tensor,
        zs: torch.Tensor,
        cs: torch.Tensor,
        zpres: torch.Tensor,
        act: torch.Tensor,
        c63cls_m: torch.Tensor,
        rec: torch.Tensor,
        frame2: torch.Tensor,
        mj: torch.Tensor,
        m_geo: torch.Tensor,
        a_geo: torch.Tensor,
        o_b: torch.Tensor,
        o_j: torch.Tensor,
        o_cnt: torch.Tensor,
        o_tgt: torch.Tensor,
        top_tbl: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        b_size, m_slots, _ = g.shape
        dev = g.device
        n_slot = slot.sum(1)
        rem_m = torch.arange(m_slots, device=dev)[None] == (n_slot - 1)[:, None]
        fm = slot.bool() & ~rem_m
        oh = torch.zeros(c63cls_m.shape + (self.n_types,), dtype=torch.float32, device=dev)
        oh.scatter_(-1, c63cls_m.long().clamp(0, self.n_types - 1)[..., None], fm[..., None].float())
        cnt_all = oh.flip(1).cumsum(1).flip(1)

        cnt = cnt_all[o_b, o_j]
        tm = (o_j - 1).clamp_min(0)
        first = (o_j == 0)[:, None]
        g_prev = torch.where(first, torch.zeros_like(g[o_b, tm]), g[o_b, tm])
        prev = torch.stack((zs, cs, zpres.to(zs), act.to(zs)), dim=-1)[o_b, tm]
        prev = torch.where(first, torch.zeros_like(prev), prev)
        budget = mj.double()[o_b, o_j] - m_geo.double()[o_b, o_j] - a_geo.double()[o_b, o_j]
        nrem = cnt.sum(-1)
        tok_dep = tok[o_b, n_slot[o_b] - 1]
        s_b = s[o_b]
        feat = chooser_features(g_prev, prev, rec[o_b, o_j], frame2[o_b, o_j], budget, cnt, o_j, nrem, tok_dep, s_b, self.dt)
        logits = self.ch63(feat)
        cls_adm = (top_tbl[None] <= o_cnt[:, None, :]).all(-1)
        if self.mask_classes:
            cls_adm = torch.zeros_like(cls_adm)
        adm = torch.cat((cnt > 0, cls_adm), dim=1)
        lsm = masked_log_softmax(logits, adm)
        lp = lsm.gather(1, o_tgt[:, None])[:, 0]
        row = torch.zeros(b_size, dtype=torch.float64, device=dev).index_add(0, o_b, lp)
        if self.n_extra > 0:
            pr = torch.exp(lsm.detach())[:, self.n_types :]
            cls65_model = torch.nan_to_num(pr, nan=0.0).sum(0)
        else:
            cls65_model = torch.zeros(0, dtype=torch.float64, device=dev)
        return lp, row, cls65_model


def tf_chooser_logits(
    mdl: Any,
    out: dict[str, Any],
    geo: dict[str, Any],
    b: torch.Tensor,
    t: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    c = out["c63"]
    g, tok, s, slot = c["g"], c["tokens"], c["s"], c["slot"]
    m_slots = g.shape[1]
    cnt_all = c.get("cnt")
    if cnt_all is None:
        cnt_all = c["cnt"] = remaining_counts(geo["c63cls"][:, :m_slots], slot, mdl.ch63.n_types)
    cnt = cnt_all[b, t]
    tm = (t - 1).clamp_min(0)
    first = (t == 0)[:, None]
    g_prev = torch.where(first, torch.zeros_like(g[b, tm]), g[b, tm])
    zs, cs = c["zs"], c["cs"]
    prev = torch.stack((zs, cs, c["zpres"].to(zs), c["act"].to(zs)), dim=-1)[b, tm]
    prev = torch.where(first, torch.zeros_like(prev), prev)
    n = slot.sum(1)
    budget = tf_budget(geo)[b, t]
    f = chooser_features(g_prev, prev, geo["rec"][b, t], geo["frame"][b, t, 2], budget, cnt, t, cnt.sum(-1), tok[b, n[b] - 1], s[b], mdl.dt)
    return mdl.ch63(f), cnt


