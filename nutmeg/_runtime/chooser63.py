"""Test 63 (6 Nov 2026): the species chooser shared by arm C' (s63_Cp, pret63c) and arm O1 (s63_O1, sourceO).

The lane is given the initial state and the event's species COUNTS (DESIGN63). At each emission step t the chooser draws
the catalog class of the next object from the classes still present in the remaining counts. The remnant is never an
option: it comes last, by closure. The option list is fixed: catalog classes 0..N_TYPES-1, then n_extra options appended
by the caller (O1: its group classes, zero-initialised).

Inputs, all detached, as the Test 61 / 62 structure heads were: the chooser's cross-entropy does not train the T51 trunk.
  g_prev   T51's GRU output at step t-1 (zeros at t = 0, = the GRU's h0); it already holds slot t-1's species token
  prev4    split t-1's (zs, cs, zpres, cpres): the same 4-vector gru_inputs puts into x_t (zeros at t = 0)
  rec      Test 49 running recoil of the slots before t (geo['rec'][:, t] / rec49.step_rec)
  logMu    log of the remaining invariant mass M_t (frame column 2)
  b        Test 50 budget M_t - sum of the remaining anchors (slot t's included). For a fixed-mass slot it equals
           en50.tf_budget at t (m_t is slot t's anchor), so it is the same before and after the pick: as en50.b_scalar(b)
           and en50.b_fourier(b)
  cnt      log1p of the remaining non-remnant counts per catalog class (slot t's included)
  t / 10, nrem / 10 (remaining non-remnant particles)
  tok_dep  the remnant's count-encoder token (a summary of the multiset and the initial state); s (initial-state summary)

Head: Linear(n_in, 256) -> SiLU -> Linear(256, 256) -> SiLU -> species Linear(256, N_TYPES) [-> extra Linear(256, n_extra)].
Initialisation: the trunk and the species layer are built under torch.random.fork_rng with manual_seed(seed): identical in
both arms whatever the model's seed and build order, and the global RNG stream (hence T51's own initialisation) is untouched.
The species layer is zero (weight and bias), so at initialisation p is uniform over the admissible options. The extra layer
is built after the species part, also zero, so adding it changes nothing in the species part.

Sampling: inverse CDF with ONE float64 uniform per row per call, drawn for every row (forced and finished rows included) from
the chooser's own generator, in option order. With the extra options masked to -inf the probabilities are bitwise the
species-only ones (exp(-inf) = 0 adds nothing to the sum), so O1 with the classes masked draws exactly as C'.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

import en50
import rec49

N_TYPES = 277                 # catalog classes (asserted against the catalog in check63c)
SEED = 6301
HIDDEN = 256
BIG = 1 << 20


def n_inputs(n_g, n_tok, n_s, n_types=N_TYPES):
    return n_g + 4 + rec49.D_REC + 1 + 1 + en50.D_E + n_types + 2 + n_tok + n_s


class Chooser(nn.Module):
    def __init__(self, n_g, n_tok, n_s, n_types=N_TYPES, n_extra=0, hidden=HIDDEN, seed=SEED):
        super().__init__()
        self.n_types, self.n_extra = int(n_types), int(n_extra)
        n_in = n_inputs(n_g, n_tok, n_s, n_types)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.trunk = nn.Sequential(nn.Linear(n_in, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
            self.species = nn.Linear(hidden, self.n_types)
            if self.n_extra:
                self.extra = nn.Linear(hidden, self.n_extra)
        with torch.no_grad():
            self.species.weight.zero_(); self.species.bias.zero_()
            if self.n_extra:
                self.extra.weight.zero_(); self.extra.bias.zero_()

    def forward(self, feat):
        """feat [N, n_in] -> logits [N, n_types + n_extra] float64."""
        h = self.trunk(feat)
        out = self.species(h)
        if self.n_extra:
            out = torch.cat((out, self.extra(h)), -1)
        return out.double()


def features(g_prev, prev4, rec, logMu, b, cnt, t, nrem, tok_dep, s, dt):
    """All [N, ...] (t, nrem, logMu, b: [N]); detached; -> [N, n_in] in the model dtype dt."""
    b = b.double()
    x = (g_prev.detach().to(dt), prev4.detach().to(dt), rec.detach().to(dt), logMu.detach().to(dt)[:, None],
         en50.b_scalar(b).detach().to(dt)[:, None], en50.b_fourier(b).detach().to(dt), torch.log1p(cnt.to(dt)),
         (t.to(dt) / 10)[:, None], (nrem.to(dt) / 10)[:, None], tok_dep.detach().to(dt), s.detach().to(dt))
    return torch.cat(x, -1)


def masked_log_softmax(logits, adm):
    """log p over the admissible options (adm [N, O] bool); -inf elsewhere. A row with one admissible option gets 0 there."""
    L = torch.where(adm, logits.double(), torch.full_like(logits, -math.inf, dtype=torch.float64))
    return L - torch.logsumexp(L, -1, keepdim=True)


def draw(logp, u):
    """Inverse CDF in option order: logp [N, O] (masked), u [N] float64 in [0, 1) -> (choice [N] long, log q [N])."""
    pr = torch.exp(logp)
    c = torch.cumsum(pr, -1)
    k = torch.searchsorted(c, (u.double() * c[:, -1])[:, None].contiguous(), right=True)[:, 0]
    last = torch.where(torch.isfinite(logp), torch.arange(logp.shape[1], device=logp.device)[None], -1).amax(1)
    k = torch.minimum(k, last.clamp_min(0))
    return k, logp.gather(1, k[:, None])[:, 0]


# ------------------------------------------------------------------------------------------------ slots and counts
def remnant_mask(slot_mask):
    M = slot_mask.shape[1]
    n = slot_mask.sum(1)
    return torch.arange(M, device=slot_mask.device)[None] == (n - 1)[:, None]


def free_mask(slot_mask):
    """The non-remnant slots (the ones the chooser orders)."""
    return slot_mask.bool() & ~remnant_mask(slot_mask)


def canon_perm(classes, slot_mask):
    """Canonical slot order of the multiset: non-remnant slots by class index (stable), then the remnant, then padding.
    perm [B, M] (canonical position k holds input slot perm[:, k]) and its inverse."""
    sm = slot_mask.bool()
    key = classes.long().clone()
    key = torch.where(remnant_mask(sm), torch.full_like(key, BIG), key)
    key = torch.where(sm, key, torch.full_like(key, BIG + 1))
    perm = torch.argsort(key, dim=1, stable=True)
    return perm, torch.argsort(perm, dim=1)


def _take(x, perm):
    if x.dim() == 2:
        return x.gather(1, perm)
    return x.gather(1, perm.reshape(perm.shape + (1,) * (x.dim() - 2)).expand(perm.shape + x.shape[2:]))


def count_encode(encoder, enc, classes):
    """T51's BRCEncoder on the species multiset: no rank embedding (role 0; the remnant keeps dependent_role, as it comes
    last by closure), slots in canonical order, tokens returned in the input slot order. Same-species slots get identical
    tokens, and the tokens are bitwise invariant to any permutation of the non-remnant input slots."""
    identity, modes, slot, memory, memory_mask, scalars = enc
    perm, inv = canon_perm(classes[:, :modes.shape[1]], slot)
    idc, mdc, slc = _take(identity, perm), _take(modes, perm), _take(slot, perm)
    dep = remnant_mask(slc)
    role = torch.where(dep[..., None], encoder.dependent_role[None, None], torch.zeros_like(encoder.dependent_role)[None, None])
    s = encoder.scalar(scalars.to(identity))
    query = encoder.identity_proj(idc) + role + encoder.mode(mdc) + s[:, None]
    h = encoder.decoder(query, encoder.memory_proj(memory), tgt_key_padding_mask=~slc, memory_key_padding_mask=~memory_mask)
    return _take(encoder.norm(h), inv), s


def remaining_counts(classes, slot_mask, n_types=N_TYPES):
    """[B, M, n_types] float: per position t, the non-remnant counts per class over positions >= t (in the given order)."""
    fm = free_mask(slot_mask)
    oh = torch.zeros(classes.shape + (n_types,), dtype=torch.float32, device=classes.device)
    oh.scatter_(-1, classes.long().clamp(0, n_types - 1)[..., None], fm[..., None].float())
    return oh.flip(1).cumsum(1).flip(1)


# ------------------------------------------------------------------------------------------------ teacher forcing
def tf_logits(mdl, out, geo, b, t):
    """Chooser logits at (row, slot) pairs (b, t) [N] of a teacher-forced batch -> (logits [N, O], cnt [N, n_types]).
    out = the T51 likelihood's outputs with out['c63'] (pret63c: g, tokens, s, zs, cs, zpres, act, slot mask)."""
    c = out['c63']
    g, tok, s, slot = c['g'], c['tokens'], c['s'], c['slot']
    B, M, H = g.shape
    cnt_all = c.get('cnt')
    if cnt_all is None:
        cnt_all = c['cnt'] = remaining_counts(geo['c63cls'][:, :M], slot, mdl.ch63.n_types)
    cnt = cnt_all[b, t]
    tm = (t - 1).clamp_min(0)
    first = (t == 0)[:, None]
    g_prev = torch.where(first, torch.zeros_like(g[b, tm]), g[b, tm])
    zs, cs = c['zs'], c['cs']
    prev = torch.stack((zs, cs, c['zpres'].to(zs), c['act'].to(zs)), -1)[b, tm]
    prev = torch.where(first, torch.zeros_like(prev), prev)
    n = slot.sum(1)
    budget = en50.tf_budget(geo)[b, t]
    f = features(g_prev, prev, geo['rec'][b, t], geo['frame'][b, t, 2], budget, cnt, t, cnt.sum(-1),
                 tok[b, n[b] - 1], s[b], mdl.dt)
    return mdl.ch63(f), cnt


def tf_logq(mdl, out, geo):
    """C': sum over the non-remnant positions of log p(class_t | prefix, remaining counts) [B] float64, and the number of
    real (non-forced) decisions per row."""
    c = out['c63']
    slot = c['slot']
    B, M = slot.shape
    cls = geo['c63cls'][:, :M].long()
    cnt_all = c['cnt'] = remaining_counts(cls, slot, mdl.ch63.n_types)
    nadm = (cnt_all > 0).sum(-1)
    dec = free_mask(slot) & (nadm > 1)
    b, t = dec.nonzero(as_tuple=True)
    lq = torch.zeros(B, dtype=torch.float64, device=slot.device)
    if b.numel() == 0:
        return lq, dec.sum(1)
    logits, cnt = tf_logits(mdl, out, geo, b, t)
    O = logits.shape[1]
    adm = torch.zeros(len(b), O, dtype=torch.bool, device=slot.device)
    adm[:, :mdl.ch63.n_types] = cnt > 0
    lp = masked_log_softmax(logits, adm).gather(1, cls[b, t][:, None])[:, 0]
    return lq.index_add(0, b, lp), dec.sum(1)
