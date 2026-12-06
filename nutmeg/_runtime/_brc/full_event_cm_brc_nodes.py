"""Test 23: pair-node partition rules for the brc_trans chart (Test 22 design C).

A rule maps an event to at most one node pair (a, c), a < c, of INDEPENDENT packed slots (the remnant is never a member);
rank priority: among the pairs inside a window of their signature, the one with the lowest packed indices (a, then c).
  R2  (default; physics config): vocabulary-filtered resonance lookup (Test 22 R2_RESONANCE_TABLE.json):
      signature = sorted daughter PDG pair; candidate if |m_ij - M| <= k Gamma for some entry (k = 1).
  D4r (data-driven check): peaks of the same-event pair kinetic-excess spectrum per daughter-MASS signature, fitted on
      the run's training rows and frozen with the run; candidate if |Q_ij - Q*| <= 2 w.
The node pair is moved next to each other: slot c is placed right after slot a (all other slots keep their order);
the chart then sees the node at s = a. In sampling the channel is drawn from the Stage-A channel classifier."""
from __future__ import annotations

import json

import torch
from torch import Tensor

MASS_KEY_MEV = 1.0


def mdot(a, b):
    return a[..., 0] * b[..., 0] - (a[..., 1:] * b[..., 1:]).sum(-1)


def mass_signature(ma, mc):
    lo = torch.minimum(ma, mc); hi = torch.maximum(ma, mc)
    return (torch.round(lo * 1000 / MASS_KEY_MEV) * 100000 + torch.round(hi * 1000 / MASS_KEY_MEV)).long()


def load_table(kind: str, path: str):
    d = json.load(open(path))
    if kind == "R2":
        return {tuple(int(x) for x in k.split(",")): [(e["M"], e["G"]) for e in v] for k, v in d["applicable_node_table"].items()}
    if kind == "D4r":
        return {int(k): [(p["Q"], p["w"]) for p in v] for k, v in d["peaks"].items()}
    raise ValueError("unknown node rule")


def _pairs(M, device):
    a, c = torch.triu_indices(M, M, 1, device=device)
    return a, c


def pair_z(p_cm: Tensor, pdg: Tensor, masses: Tensor, slot_mask: Tensor, kind: str, table: dict, *, window: float):
    """[B, P] distance-in-widths of every pair (a < c) to its signature's nearest table entry (inf if none) and the
    eligibility of the pair's signature (independent slots, signature in the table)."""
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    a, c = _pairs(M, slot_mask.device)
    indep = slot_mask & (torch.arange(M, device=slot_mask.device)[None] < (n - 1)[:, None])
    ok = indep[:, a] & indep[:, c]
    pp = p_cm[:, a] + p_cm[:, c]
    mij = mdot(pp, pp).clamp_min(0).sqrt()
    z = torch.full(mij.shape, float("inf"), dtype=mij.dtype, device=mij.device)
    eligible = torch.zeros_like(ok)
    if kind == "R2":
        pa_, pc_ = pdg[:, a], pdg[:, c]
        lo = torch.minimum(pa_, pc_); hi = torch.maximum(pa_, pc_)
        for (x, y), entries in table.items():
            s = ok & (lo == x) & (hi == y)
            if not bool(s.any()):
                continue
            eligible |= s
            for M_, G_ in entries:
                z = torch.where(s, torch.minimum(z, (mij - M_).abs() / G_), z)
    else:
        key = mass_signature(masses[:, a], masses[:, c])
        Q = mij - masses[:, a] - masses[:, c]
        for k_, peaks in table.items():
            s = ok & (key == k_)
            if not bool(s.any()):
                continue
            eligible |= s
            for Q_, w_ in peaks:
                z = torch.where(s, torch.minimum(z, (Q - Q_).abs() / w_), z)
    return z, eligible, a, c


def truth_channel(p_cm, pdg, masses, slot_mask, kind, table, *, window):
    """Rank-priority node pair (A, C) in packed indices, -1 if none."""
    B, M = slot_mask.shape
    z, eligible, a, c = pair_z(p_cm, pdg, masses, slot_mask, kind, table, window=window)
    cand = eligible & (z <= window)
    key = (a * M + c)[None].expand(B, -1)
    big = torch.full_like(key, M * M + 7)
    best = torch.where(cand, key, big).min(1).values
    has = best < M * M
    A = torch.where(has, best // M, torch.full_like(best, -1))
    C = torch.where(has, best % M, torch.full_like(best, -1))
    return A, C


def eligible_matrix(pdg, masses, slot_mask, kind, table):
    """[B, M, M] bool: eligible node pairs (a < c) for the channel classifier (signature in the table)."""
    B, M = slot_mask.shape
    p_dummy = torch.zeros(B, M, 4, dtype=torch.float64, device=slot_mask.device)
    _, eligible, a, c = pair_z(p_dummy, pdg, masses, slot_mask, kind, table, window=0.0)
    out = torch.zeros(B, M, M, dtype=torch.bool, device=slot_mask.device)
    out[:, a, c] = eligible
    return out


def permutation(A: Tensor, C: Tensor, M: int) -> Tensor:
    B = len(A)
    perm = torch.arange(M, device=A.device).expand(B, M).clone()
    for r in torch.nonzero(A >= 0).flatten().tolist():
        o = list(range(M)); cc = int(C[r]); o.pop(cc); o.insert(int(A[r]) + 1, cc)
        perm[r] = torch.tensor(o, device=A.device)
    return perm


def permute(x: Tensor, perm: Tensor) -> Tensor:
    if x.ndim == 2:
        return x.gather(1, perm)
    return x.gather(1, perm.view(*perm.shape, *([1] * (x.ndim - 2))).expand(*perm.shape, *x.shape[2:]))


def permute_dict(d: dict, perm: Tensor, M: int, skip=()) -> dict:
    out = dict(d)
    for k, v in d.items():
        if k in skip or not torch.is_tensor(v) or v.ndim < 2 or v.shape[0] != perm.shape[0] or v.shape[1] != M:
            continue
        out[k] = permute(v, perm)
    return out


def channel_index(A, C, M):
    return torch.where(A >= 0, A * M + C, torch.full_like(A, M * M))


def node_identity(identity, s_pair, embedding):
    """Add the node-role embeddings at chart positions s and s+1."""
    B, M, _ = identity.shape
    idx = torch.arange(M, device=identity.device)[None]
    has = (s_pair >= 0)[:, None]
    e0 = ((idx == s_pair[:, None]) & has).to(identity)[..., None] * embedding[0]
    e1 = ((idx == (s_pair + 1)[:, None]) & has).to(identity)[..., None] * embedding[1]
    return identity + e0 + e1
