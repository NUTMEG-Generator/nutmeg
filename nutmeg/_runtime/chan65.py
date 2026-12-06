"""Test 65 Change 3 chain (B, D): cluster and TR channels removed (SC_NO_CLUSTER=1, SC_NO_TR=1), and the router shares for the
live log.

Removal is exact and leaves the build unchanged (every module is built and initialised as in A, so shared parameters start
identical; the removed channels' heads simply receive no gradient):
  no_cluster  self.clusters = False after construction: pret31.nll skips the nn2X cluster block (no router logit, no density,
              no aux term) and pret31.sample never proposes a cluster candidate (both read self.clusters).
  no_tr       _tr_block returns (Lg, Gg, auxsum) unchanged (no TR router logits, densities or aux terms) and _tr_cand_smp
              returns None (pret51's sampler patches treat None as 'no TR candidates at this split').
The per-split mixture is then a log-sum-exp over plain, partners and the tail channels only; plain is finite at every active
split, so no row meets a log-sum-exp over -inf alone that the base model would not meet."""
from __future__ import annotations

import torch


class Chan:
    no_cluster = False
    no_tr = False

    def _tr_block(self, Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act):
        if self.no_tr:
            return Lg, Gg, auxsum
        return super()._tr_block(Lg, Gg, auxsum, g, geo, sig, lxi, zpres, ok, act)

    def _tr_cand_smp(self, cand, *a, **k):
        if self.no_tr:
            return None
        return super()._tr_cand_smp(cand, *a, **k)


def ncols(mdl, geo, M):
    """(Kc, Kt): cluster and TR column counts of out['Lg'] [B, M, 1 + M + Kc + Kt] for this geometry."""
    kc = int(geo['kK']) if (getattr(mdl, 'clusters', False) and 'kb' in geo) else 0
    kt = int(geo['r2K']) if (not getattr(mdl, 'no_tr', False) and 'r2K' in geo) else 0
    return kc, kt


@torch.no_grad()
def router_shares(mdl, out, geo):
    """Device sums for the live log: (num [5], den [2]) float64 = prior mass on plain / partner / cluster / TR over the active
    splits (den[0]) and on tail swap + composite over the tail splits (den[1], needs out['tail_L'])."""
    L = out['Lg']
    B, M, Cn = L.shape
    kc, kt = ncols(mdl, geo, M)
    act = geo['act'] & geo['split_ok'] & geo['row_ok'][:, None] & torch.isfinite(L[..., 0])
    pri = torch.softmax(L, -1)
    pri = torch.where(act[..., None], pri, torch.zeros_like(pri))
    num = torch.stack((pri[..., 0].sum(), pri[..., 1:1 + M].sum(), pri[..., 1 + M:1 + M + kc].sum(),
                       pri[..., 1 + M + kc:1 + M + kc + kt].sum(), torch.zeros((), dtype=pri.dtype, device=pri.device)))
    den = torch.stack((act.sum().double(), torch.zeros((), dtype=torch.float64, device=L.device)))
    tl = out.get('tail_L')
    if tl is not None and tl.shape[0] > 0:
        pt = torch.softmax(tl, -1)
        okt = torch.isfinite(tl).any(-1) & torch.isfinite(pt).all(-1)
        pt = torch.where(okt[:, None], pt, torch.zeros_like(pt))
        num[4] = pt[:, Cn:].sum()
        den[1] = okt.sum().double()
    return num.double(), den
