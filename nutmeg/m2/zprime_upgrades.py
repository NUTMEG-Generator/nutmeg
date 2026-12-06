"""z' geometry upgrades (ObservableMDS + exact 10% z' convex-mixture supervision) and MultiChannelSTerms.

1. ObservableMDS:
   - Estimates symmetrized per-event observable swap excess D_ij between distinct trained
     inclusive generator labels (name, release, tune) ONLY within shared channels where
     BOTH labels have training data.
   - Strips unobservable remnant bookkeeping from D_ij:
       * C term: nll_tok ONLY (strips nll_mode)
       * K term: k_observable_nll (strips last-split variable-remnant mass lxi_rem)
   - Default gentle lambda_mds = 0.03 (keeps ||grad_mds|| <= 0.2 * ||grad_nll|| on zmap).

2. Exact 10% z' convex-mixture supervision:
   - Picks equal count k per inclusive non-dial label present in the current microbatch
     (total mixed ~ mix_frac * B, default 10%).
   - Pairs each mixed row with a distinct inclusive label available in the same channel,
     samples alpha ~ Beta(0.5, 0.5) clamped to [0.01, 0.99], sets:
       * zp_world[idx] = -1
       * zp_free[idx, 0, :] = (1 - alpha) * z_own.detach() + alpha * z_partner.detach()
       * zp_sfac[idx] = 0.0  (s-term masked on mixed rows)
       * weight_mult[idx] = 2.0 * (1.0 - alpha)
   - Because each inclusive label contributes equal count k and Beta(0.5, 0.5) is symmetric,
     the conditional MLE at z'_mix = (1-alpha) z_A + alpha z_B is EXACTLY
     (1 - alpha) p_A(C_list, K | ch, E) + alpha p_B(C_list, K | ch, E), independent of
     generator dataset shares, with anchor z' detached so anchors never collapse!

3. MultiChannelSTerms:
   - Manages one STerms instance per channel using exact TARGET_INFO[target].mass,
     with zero-sync batched node evaluation fused into FastMultiC's short bucket.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np
import torch


class ObservableMDS:
    """Observable-only MDS v3 metric regularizer shared across all physical channels & selections.

    Upgrades over v2:
      1. Per-(channel, selection) EMA matrices E_{c,S}[i, j] with exact log-space scale
         alignment alpha_{c,S} (geom-mean anchored to 1.0, clamped to [0.25, 4.0]). This makes
         ||z'_i - z'_j||^2 channel- and selection-invariant so generators with partial/disjoint
         (projectile, target) coverage triangulate onto one canonical metric scale.
      2. Exact selection-conditioned KL edges for CC-only generators (e.g. GiBUU/default):
         slice (channel, "cc") evaluates symmetric KL restricted to CC events using exact
         certified log P(CC | ch, E, z'), and pins alpha_{ch,cc} against (ch, "incl") via
         inclusive-inclusive CC pairs on the same channel.
      3. Smooth Huber-MSE (exact quadratic MSE for |r| <= huber_delta, linear slope above)
         and per-pair warmup ramp so newly connected / hot-enabled generators glide smoothly
         onto the manifold without shocking C or K.
      4. Gentle one-sided RMS-radius tether ONLY on degree-0 (disconnected) labels so
         generators sharing zero channels with the main graph cannot drift out to large radii.
    """

    def __init__(
        self,
        worlds: list[dict],
        *,
        lam: float = 0.03,
        s0: float = 1.0,
        ema: float = 0.99,
        rows: int = 256,
        every: int = 1,
        seed: int = 1,
        rank: int = 0,
        device: str | torch.device = "cpu",
        estimate: bool = True,
        cc_rows: int = 64,
        huber_delta: float = 6.0,
        pair_ramp: int = 4,
        tether_lambda: float = 0.01,
        channel_scale_bounds: tuple[float, float] = (0.25, 4.0),
        scale_min_d: float = 0.05,
    ):
        self.lam = float(lam)
        self.s0 = float(s0)
        self.ema = float(ema)
        self.rows = int(rows)
        self.every = max(1, int(every))
        self.estimate = bool(estimate)
        self.dev = torch.device(device)
        self.cc_rows = max(0, int(cc_rows))
        self.huber_delta = float(huber_delta)
        self.pair_ramp = max(1, int(pair_ramp))
        self.tether_lambda = float(tether_lambda)
        self.scale_lo = float(channel_scale_bounds[0])
        self.scale_hi = float(channel_scale_bounds[1])
        self.scale_min_d = float(scale_min_d)

        keys: list[tuple[str, str, str]] = []
        rep: list[int] = []
        low: list[int] = []
        label_channels: dict[int, set[str]] = {}
        channel_world_of_label: dict[tuple[str, int], int] = {}
        label_selection: dict[int, str] = {}

        for wi, w in enumerate(worlds):
            if w.get("held_out") or float(w.get("share", 0.0) or 0.0) <= 0.0 or w.get("dial_world"):
                low.append(-1)
                continue
            key = (str(w["name"]), str(w["release"]), str(w["tune"]))
            if key not in keys:
                keys.append(key)
                rep.append(wi)
            li = keys.index(key)
            low.append(li)
            sel_str = str(w.get("selection", "incl"))
            if sel_str != "incl":
                label_selection[li] = sel_str
            else:
                label_selection.setdefault(li, "incl")
            ch = w.get("channel")
            if ch:
                label_channels.setdefault(li, set()).add(ch)
                channel_world_of_label.setdefault((ch, li), wi)

        self.labels = [" / ".join(k) for k in keys]
        self.L = len(keys)
        self.rep = torch.tensor(rep, dtype=torch.long)
        self.rep_dev = self.rep.to(self.dev)
        self.label_of_world = torch.tensor(low, dtype=torch.long)
        self.label_of_world_dev = self.label_of_world.to(self.dev)

        self.selected_label = torch.zeros(self.L, dtype=torch.bool)
        self.label_selection = [label_selection.get(li, "incl") for li in range(self.L)]
        for li in range(self.L):
            if self.label_selection[li] != "incl":
                self.selected_label[li] = True
        self.selected_label_dev = self.selected_label.to(self.dev)

        # Per-channel label registries (inclusive, all, and CC-only).
        self.channel_labels: dict[str, list[int]] = {}
        self.channel_all_labels: dict[str, list[int]] = {}
        self.channel_cc_labels: dict[str, list[int]] = {}
        self.channel_rep_world: dict[str, torch.Tensor] = {}
        all_channels = sorted({w["channel"] for w in worlds if w.get("channel")})
        self.slices: list[tuple[str, str]] = []
        for ch in all_channels:
            incl_labs = sorted(li for li in range(self.L) if ch in label_channels.get(li, ()) and not bool(self.selected_label[li]))
            all_labs = sorted(li for li in range(self.L) if ch in label_channels.get(li, ()))
            cc_only = sorted(li for li in all_labs if self.label_selection[li] == "cc")
            self.channel_labels[ch] = incl_labs
            self.channel_all_labels[ch] = all_labs
            self.channel_cc_labels[ch] = cc_only
            w_arr = [channel_world_of_label.get((ch, li), int(rep[li])) for li in range(self.L)]
            self.channel_rep_world[ch] = torch.tensor(w_arr, dtype=torch.long, device=self.dev)
            if len(incl_labs) >= 2:
                self.slices.append((ch, "incl"))
            if self.cc_rows > 0 and len(cc_only) >= 1 and len(all_labs) >= 2:
                self.slices.append((ch, "cc"))
        if not self.slices:
            self.slices.append(("__global__", "incl"))
        self.slice_index: dict[tuple[str, str], int] = {k: i for i, k in enumerate(self.slices)}
        S = len(self.slices)

        # Per-slice EMA & GPU accumulators
        self.slice_E = torch.zeros(S, self.L, self.L, dtype=torch.float64)
        self.slice_seen = torch.zeros(S, self.L, self.L, dtype=torch.long)
        self.slice_sums = torch.zeros(S, self.L, self.L, dtype=torch.float64, device=self.dev)
        self.slice_cnts = torch.zeros(S, self.L, self.L, dtype=torch.float64, device=self.dev)
        self.slice_alpha = torch.ones(S, dtype=torch.float64)

        # Collapsed canonical [L, L] matrices (kept in sync with slices + optional v2 warm fallback)
        self.E = torch.zeros(self.L, self.L, dtype=torch.float64)
        self.seen = torch.zeros(self.L, self.L, dtype=torch.long)
        self._v2_fallback_E = torch.zeros(self.L, self.L, dtype=torch.float64)
        self._v2_fallback_seen = torch.zeros(self.L, self.L, dtype=torch.long)

        self.seed0 = 74000 + int(seed) + 7919 * int(rank)
        self.n_updates = 0

    @property
    def on(self) -> bool:
        return self.lam > 0.0 or self.estimate

    def record(self) -> dict[str, Any]:
        return dict(
            version="observable_mds_v3",
            lambda_m=self.lam,
            s0=self.s0,
            ema=self.ema,
            rows=self.rows,
            cc_rows=self.cc_rows,
            every=self.every,
            estimate=self.estimate,
            huber_delta=self.huber_delta,
            pair_ramp=self.pair_ramp,
            tether_lambda=self.tether_lambda,
            labels=self.labels,
            rep_worlds=self.rep.tolist(),
            slices=[[ch, sel] for ch, sel in self.slices],
            observable_only=True,
            c_term="nll_tok (mode stripped)",
            k_term="k_observable_nll (exact out['lxi'] last-split variable-remnant stripped)",
            same_channel_partners=True,
            channel_scaled=True,
            cc_conditioned_edges=any(sel == "cc" for _, sel in self.slices),
        )

    def choose(
        self,
        channel: str,
        bt: dict,
        ok_k: torch.Tensor,
        ok_c: torch.Tensor,
        step: int,
        *,
        exclude_mask: torch.Tensor | None = None,
    ):
        """Select eligible inclusive non-dial rows and same-channel inclusive partner labels on GPU."""
        ch_labs = self.channel_labels.get(channel, [])
        if len(ch_labs) < 2:
            return None
        w = bt["zp_world"]
        dev = w.device
        if self.label_of_world_dev.device != dev:
            self.label_of_world_dev = self.label_of_world.to(dev)
            self.selected_label_dev = self.selected_label.to(dev)
            self.rep_dev = self.rep.to(dev)

        valid_w = w >= 0
        lab = torch.where(valid_w, self.label_of_world_dev[w.clamp_min(0)], torch.full_like(w, -1))
        dial0 = ~(bt["zp_dial"].reshape(len(w), -1) != 0).any(dim=1)
        elig = (lab >= 0) & dial0 & ok_k & ok_c & ~self.selected_label_dev[lab.clamp_min(0)]
        if exclude_mask is not None:
            elig = elig & ~exclude_mask
        idx = elig.nonzero().flatten()[: self.rows]
        n = int(idx.shape[0])
        if n == 0:
            return None

        li = lab[idx]
        ch_t = torch.tensor(ch_labs, dtype=torch.long, device=dev)
        pos_of_lab = torch.full((self.L,), -1, dtype=torch.long, device=dev)
        pos_of_lab[ch_t] = torch.arange(len(ch_labs), dtype=torch.long, device=dev)
        pos = pos_of_lab[li]
        in_ch = pos >= 0
        if not bool(in_ch.all()):
            idx = idx[in_ch]
            li = li[in_ch]
            pos = pos[in_ch]
            n = int(idx.shape[0])
            if n == 0:
                return None

        g = torch.Generator().manual_seed(self.seed0 * 1000003 + int(step))
        off = torch.randint(1, len(ch_labs), (n,), generator=g).to(dev)
        lj = ch_t[(pos + off) % len(ch_labs)]
        rep_tbl = self.channel_rep_world[channel].to(dev)
        return idx, li, lj, rep_tbl[lj]

    def choose_cc(
        self,
        channel: str,
        bt: dict,
        ok_k: torch.Tensor,
        ok_c: torch.Tensor,
        is_cc: torch.Tensor,
        step: int,
        *,
        exclude_mask: torch.Tensor | None = None,
    ):
        """Select CC rows for exact CC-conditioned symmetric KL in slice (channel, 'cc').

        Balances three populations so both directions of (CC-only <-> inclusive) AND
        (inclusive <-> inclusive) CC calibration edges converge rapidly:
          1. Up to cc_rows // 2 rows from CC-only labels (e.g. GiBUU/default), paired
             uniformly with distinct partners in `channel`.
          2. Up to cc_rows // 2 CC-filtered rows from inclusive labels:
             - half paired directly with CC-only labels (exact reverse direction),
             - half paired with other inclusive labels (pins alpha_{ch, cc} against (ch, incl)).
        """
        if self.cc_rows <= 0 or (channel, "cc") not in self.slice_index:
            return None
        cc_labs = self.channel_cc_labels.get(channel, [])
        all_labs = self.channel_all_labels.get(channel, [])
        incl_labs = self.channel_labels.get(channel, [])
        if not cc_labs or len(all_labs) < 2:
            return None

        w = bt["zp_world"]
        dev = w.device
        if self.label_of_world_dev.device != dev:
            self.label_of_world_dev = self.label_of_world.to(dev)
            self.selected_label_dev = self.selected_label.to(dev)
            self.rep_dev = self.rep.to(dev)

        valid_w = w >= 0
        lab = torch.where(valid_w, self.label_of_world_dev[w.clamp_min(0)], torch.full_like(w, -1))
        dial0 = ~(bt["zp_dial"].reshape(len(w), -1) != 0).any(dim=1)
        base_elig = (lab >= 0) & dial0 & ok_k & ok_c & is_cc
        if exclude_mask is not None:
            base_elig = base_elig & ~exclude_mask

        g = torch.Generator().manual_seed(self.seed0 * 1000033 + int(step) * 31 + 7)
        half = max(1, self.cc_rows // 2)
        ri_parts: list[torch.Tensor] = []
        li_parts: list[torch.Tensor] = []
        lj_parts: list[torch.Tensor] = []

        # 1. Rows from CC-only labels (e.g. GiBUU) -> paired with distinct channel partners
        cc_mask = torch.zeros(self.L, dtype=torch.bool, device=dev)
        cc_t = torch.tensor(cc_labs, dtype=torch.long, device=dev)
        cc_mask[cc_t] = True
        elig_sel = base_elig & cc_mask[lab.clamp_min(0)]
        idx_sel = elig_sel.nonzero().flatten()
        if len(idx_sel) > 0:
            if len(idx_sel) > half:
                perm = torch.randperm(len(idx_sel), generator=g)[:half].to(dev)
                idx_sel = idx_sel[perm]
            li_s = lab[idx_sel]
            all_t = torch.tensor(all_labs, dtype=torch.long, device=dev)
            pos_all = torch.full((self.L,), -1, dtype=torch.long, device=dev)
            pos_all[all_t] = torch.arange(len(all_labs), dtype=torch.long, device=dev)
            pos_s = pos_all[li_s]
            off_s = torch.randint(1, len(all_labs), (len(idx_sel),), generator=g).to(dev)
            lj_s = all_t[(pos_s + off_s) % len(all_labs)]
            ri_parts.append(idx_sel)
            li_parts.append(li_s)
            lj_parts.append(lj_s)

        # 2. CC-filtered rows from inclusive labels -> half to CC-only, half to other inclusive
        if incl_labs:
            incl_mask = torch.zeros(self.L, dtype=torch.bool, device=dev)
            incl_t = torch.tensor(incl_labs, dtype=torch.long, device=dev)
            incl_mask[incl_t] = True
            elig_inc = base_elig & incl_mask[lab.clamp_min(0)]
            idx_inc = elig_inc.nonzero().flatten()
            if len(idx_inc) > 0:
                rem_budget = max(half, self.cc_rows - sum(int(len(x)) for x in ri_parts))
                if len(idx_inc) > rem_budget:
                    perm = torch.randperm(len(idx_inc), generator=g)[:rem_budget].to(dev)
                    idx_inc = idx_inc[perm]
                li_i = lab[idx_inc]
                n_inc = int(len(idx_inc))
                n_to_cc = n_inc if len(incl_labs) < 2 else (n_inc + 1) // 2
                # First half -> random CC-only partner (symmetric reverse edge!)
                r_cc = torch.randint(0, len(cc_labs), (n_to_cc,), generator=g).to(dev)
                lj_to_cc = cc_t[r_cc]
                if n_to_cc < n_inc:
                    # Second half -> distinct inclusive partner (pins alpha_{ch, cc}!)
                    pos_inc = torch.full((self.L,), -1, dtype=torch.long, device=dev)
                    pos_inc[incl_t] = torch.arange(len(incl_labs), dtype=torch.long, device=dev)
                    pos_i2 = pos_inc[li_i[n_to_cc:]]
                    off_i2 = torch.randint(1, len(incl_labs), (n_inc - n_to_cc,), generator=g).to(dev)
                    lj_to_inc = incl_t[(pos_i2 + off_i2) % len(incl_labs)]
                    lj_i = torch.cat((lj_to_cc, lj_to_inc), dim=0)
                else:
                    lj_i = lj_to_cc
                ri_parts.append(idx_inc)
                li_parts.append(li_i)
                lj_parts.append(lj_i)

        if not ri_parts:
            return None
        ri = torch.cat(ri_parts, dim=0)
        li = torch.cat(li_parts, dim=0)
        lj = torch.cat(lj_parts, dim=0)
        rep_tbl = self.channel_rep_world[channel].to(dev)
        return ri, li, lj, rep_tbl[lj]

    @torch.no_grad()
    def add(
        self,
        li: torch.Tensor,
        lj: torch.Tensor,
        excess: torch.Tensor,
        *,
        channel: str | None = None,
        selection: str = "incl",
    ):
        ex = excess.detach().double().to(self.dev)
        fin = torch.isfinite(ex)
        if not bool(fin.any()):
            return
        if channel is None:
            si = 0
        else:
            si = self.slice_index.get((channel, selection))
            if si is None:
                return
        flat = (li.to(self.dev) * self.L + lj.to(self.dev))[fin]
        self.slice_sums[si].view(-1).index_add_(0, flat, ex[fin])
        self.slice_cnts[si].view(-1).index_add_(0, flat, torch.ones_like(ex[fin]))

    def _fit_slice_alphas_and_collapse(self) -> None:
        """Fit positive per-(channel, selection) scale factors alpha_s via log-space alignment
        and collapse scaled slices into canonical global E [L, L] and seen [L, L]."""
        S, L = len(self.slices), self.L
        iu, ju = torch.triu_indices(L, L, 1)
        P = int(iu.shape[0])
        if P == 0:
            return

        # Compute symmetric non-negative D_s[p] and symmetric min/max counts per slice
        D_s = torch.zeros(S, P, dtype=torch.float64)
        known_s = torch.zeros(S, P, dtype=torch.bool)
        seen_pair_s = torch.zeros(S, P, dtype=torch.long)
        for s_i in range(S):
            E_ = self.slice_E[s_i]
            sn_ = self.slice_seen[s_i]
            a, b = sn_ > 0, sn_.T > 0
            Dm = torch.where(a & b, 0.5 * (E_ + E_.T), torch.where(a, E_, E_.T))
            kn = (a | b) & ~torch.eye(L, dtype=torch.bool)
            D_s[s_i] = Dm[iu, ju]
            known_s[s_i] = kn[iu, ju]
            seen_pair_s[s_i] = sn_[iu, ju] + sn_[ju, iu]

        # Fit log_alpha[s] ONLY on pairs observed with positive divergence (> scale_min_d) in >= 2 slices
        pos_s = known_s & (D_s > self.scale_min_d)
        pair_deg = pos_s.long().sum(dim=0)  # [P]
        overlap_mask = pos_s & (pair_deg >= 2)[None, :]
        # Only let a slice deviate from alpha=1 if it has >= 2 overlapping positive pairs
        slice_overlap_cnt = overlap_mask.long().sum(dim=1)  # [S]
        active_slice = slice_overlap_cnt >= 2

        log_alpha = torch.zeros(S, dtype=torch.float64)
        if int(active_slice.sum()) >= 2:
            M = overlap_mask & active_slice[:, None]
            # Re-verify pair_deg >= 2 restricted to active slices
            M = M & (M.long().sum(dim=0) >= 2)[None, :]
            active_slice = M.long().sum(dim=1) >= 2
            if int(active_slice.sum()) >= 2 and bool(M.any()):
                log_D = torch.where(M, D_s.clamp_min(self.scale_min_d).log(), torch.zeros_like(D_s))
                lo_l, hi_l = float(np.log(self.scale_lo)), float(np.log(self.scale_hi))
                pair_cnt = M.double().sum(dim=0).clamp_min(1.0)
                slice_cnt = M.double().sum(dim=1).clamp_min(1.0)
                for _ in range(15):
                    log_bar = (torch.where(M, log_D - log_alpha[:, None], torch.zeros_like(log_D))).sum(dim=0) / pair_cnt
                    new_la = (torch.where(M, log_D - log_bar[None, :], torch.zeros_like(log_D))).sum(dim=1) / slice_cnt
                    new_la = torch.where(active_slice, new_la, torch.zeros_like(new_la))
                    # Anchor geometric mean of active slices to 1.0 (mean log_alpha == 0)
                    mean_act = new_la[active_slice].mean()
                    new_la = torch.where(active_slice, (new_la - mean_act).clamp(lo_l, hi_l), torch.zeros_like(new_la))
                    log_alpha = new_la

        self.slice_alpha = log_alpha.exp()

        # Collapse scaled slices into canonical symmetric self.E and self.seen
        E_col = torch.zeros(L, L, dtype=torch.float64)
        seen_col = torch.zeros(L, L, dtype=torch.long)
        ramp_f = float(self.pair_ramp)
        for p_idx in range(P):
            i, j = int(iu[p_idx]), int(ju[p_idx])
            m_k = known_s[:, p_idx]
            if bool(m_k.any()):
                # Weight each slice gently by ramp min(1, seen_pair / pair_ramp)
                w_k = (seen_pair_s[m_k, p_idx].double() / ramp_f).clamp(0.1, 1.0)
                d_scaled = D_s[m_k, p_idx] / self.slice_alpha[m_k]
                val = float((w_k * d_scaled).sum() / w_k.sum())
                tot_seen = int(seen_pair_s[m_k, p_idx].sum().item())
                E_col[i, j] = val
                E_col[j, i] = val
                seen_col[i, j] = tot_seen
                seen_col[j, i] = tot_seen
            elif int(self._v2_fallback_seen[i, j] + self._v2_fallback_seen[j, i]) > 0:
                # Preserve v2 warm-start pair until v3 collects per-slice observations
                a = bool(self._v2_fallback_seen[i, j] > 0)
                b = bool(self._v2_fallback_seen[j, i] > 0)
                val = (
                    0.5 * float(self._v2_fallback_E[i, j] + self._v2_fallback_E[j, i])
                    if (a and b)
                    else float(self._v2_fallback_E[i, j] if a else self._v2_fallback_E[j, i])
                )
                E_col[i, j] = val
                E_col[j, i] = val
                seen_col[i, j] = int(self._v2_fallback_seen[i, j])
                seen_col[j, i] = int(self._v2_fallback_seen[j, i])

        self.E = E_col
        self.seen = seen_col

    @torch.no_grad()
    def update(self, ddp: bool = False):
        a = torch.stack((self.slice_sums, self.slice_cnts))
        if ddp:
            import torch.distributed as dist

            dist.all_reduce(a)
        s, c = a[0].cpu(), a[1].cpu()
        has = c > 0
        e = torch.where(has, s / c.clamp_min(1.0), torch.zeros_like(s))
        first = has & (self.slice_seen == 0)
        d_ = self.ema ** self.every
        self.slice_E = torch.where(first, e, torch.where(has, d_ * self.slice_E + (1.0 - d_) * e, self.slice_E))
        self.slice_seen += has.long()
        self.slice_sums.zero_()
        self.slice_cnts.zero_()
        self.n_updates += 1
        self._fit_slice_alphas_and_collapse()

    def D(self) -> tuple[torch.Tensor, torch.Tensor]:
        a, b = self.seen > 0, self.seen.T > 0
        Et = self.E.T
        D_mat = torch.where(a & b, 0.5 * (self.E + Et), torch.where(a, self.E, Et))
        known = (a | b) & ~torch.eye(self.L, dtype=torch.bool)
        return D_mat, known

    def penalty(self, zmap) -> torch.Tensor | None:
        if self.lam <= 0.0 or self.L < 2:
            return None
        D_mat, known = self.D()
        iu = torch.triu_indices(self.L, self.L, 1)
        k = known[iu[0], iu[1]]
        if not bool(k.any()):
            return None
        i, j = iu[0][k], iu[1][k]
        dev = zmap.e_name.weight.device
        z = zmap.label_z(self.rep.to(dev))
        d2 = (z[i.to(dev)] - z[j.to(dev)]).pow(2).sum(-1).double()
        tgt = D_mat[i, j].clamp_min(0.0).to(dev)
        res = d2 / self.s0 - tgt

        # Exact quadratic MSE for |res| <= huber_delta; smooth linear slope above huber_delta
        if self.huber_delta > 0.0:
            abs_r = res.abs()
            delta = float(self.huber_delta)
            per_pair = torch.where(abs_r <= delta, res * res, delta * (2.0 * abs_r - delta))
        else:
            per_pair = res * res

        # Gentle pair ramp based on accumulated seen count (protects newly connected pairs)
        pair_seen = (self.seen[i, j] + self.seen[j, i]).double().to(dev)
        w_pair = (pair_seen / float(self.pair_ramp)).clamp(0.1, 1.0)
        loss = self.lam * (w_pair * per_pair).sum() / w_pair.sum().clamp_min(1e-12)

        # Gentle one-sided RMS-radius tether ONLY on degree-0 (disconnected) labels
        if self.tether_lambda > 0.0:
            deg = known.long().sum(dim=1)
            conn = deg > 0
            disc = deg == 0
            if bool(conn.any()) and bool(disc.any()):
                z_conn = z[conn.to(dev)].detach().double()
                c_conn = z_conn.mean(dim=0, keepdim=True)
                r2_conn = (z_conn - c_conn).pow(2).sum(dim=-1).mean().clamp_min(0.5)
                z_disc = z[disc.to(dev)].double()
                r2_disc = (z_disc - c_conn).pow(2).sum(dim=-1)
                excess_r2 = (r2_disc - 2.0 * r2_conn).clamp_min(0.0)
                loss = loss + self.tether_lambda * excess_r2.mean()

        return loss

    def stats(self) -> dict[str, Any]:
        D_mat, known = self.D()
        vals = D_mat[known]
        sel_mask = self.selected_label
        iu, ju = torch.triu_indices(self.L, self.L, 1)
        kn_u = known[iu, ju]
        cc_pair_mask = kn_u & (sel_mask[iu] | sel_mask[ju])
        cc_vals = D_mat[iu[cc_pair_mask], ju[cc_pair_mask]]
        return dict(
            updates=self.n_updates,
            known_pairs=int(kn_u.sum()),
            cc_known_pairs=int(cc_pair_mask.sum()),
            D_mean=round(float(vals.mean()), 4) if len(vals) else None,
            D_max=round(float(vals.max()), 4) if len(vals) else None,
            cc_D_mean=round(float(cc_vals.mean()), 4) if len(cc_vals) else None,
            alphas={
                f"{ch}:{sel}": round(float(self.slice_alpha[si]), 4)
                for si, (ch, sel) in enumerate(self.slices)
                if bool((self.slice_seen[si] > 0).any())
            },
            D={
                f"{self.labels[i]} | {self.labels[j]}": round(float(D_mat[i, j]), 4)
                for i in range(self.L)
                for j in range(i + 1, self.L)
                if bool(known[i, j])
            },
        )

    def state_dict(self) -> dict[str, Any]:
        return dict(
            E=self.E.clone(),
            seen=self.seen.clone(),
            slice_E=self.slice_E.clone(),
            slice_seen=self.slice_seen.clone(),
            slice_alpha=self.slice_alpha.clone(),
            v2_fallback_E=self._v2_fallback_E.clone(),
            v2_fallback_seen=self._v2_fallback_seen.clone(),
            n_updates=self.n_updates,
            record=self.record(),
        )

    def load_state_dict(self, sd: dict[str, Any]):
        if sd["record"]["labels"] != self.labels:
            raise ValueError(f"ObservableMDS labels changed: {sd['record']['labels']} != {self.labels}")
        ver = sd["record"].get("version")
        if ver == "observable_mds_v3":
            saved_slices = [tuple(x) for x in sd["record"].get("slices", [])]
            self.slice_E.zero_()
            self.slice_seen.zero_()
            self.slice_alpha.fill_(1.0)
            for old_si, sk in enumerate(saved_slices):
                new_si = self.slice_index.get(sk)
                if new_si is not None:
                    self.slice_E[new_si] = sd["slice_E"][old_si].detach().cpu().clone()
                    self.slice_seen[new_si] = sd["slice_seen"][old_si].detach().cpu().clone()
                    self.slice_alpha[new_si] = sd["slice_alpha"][old_si].detach().cpu().clone()
            if "v2_fallback_E" in sd:
                self._v2_fallback_E = sd["v2_fallback_E"].detach().cpu().clone()
                self._v2_fallback_seen = sd["v2_fallback_seen"].detach().cpu().clone()
            self.n_updates = int(sd["n_updates"])
            self._fit_slice_alphas_and_collapse()
            return
        if ver == "observable_mds_v2":
            # Seamless warm upgrade from v2: keep v2 inclusive matrix as fallback until v3 slices populate!
            self.slice_E.zero_()
            self.slice_seen.zero_()
            self.slice_alpha.fill_(1.0)
            self._v2_fallback_E = sd["E"].detach().cpu().clone()
            self._v2_fallback_seen = sd["seen"].detach().cpu().clone()
            self.n_updates = int(sd["n_updates"])
            self._fit_slice_alphas_and_collapse()
            return
        # Reset legacy v1 E/seen (which had buggy _z91 fallback + asymmetric GiBUU partner entries)
        self.slice_E.zero_()
        self.slice_seen.zero_()
        self.slice_alpha.fill_(1.0)
        self._v2_fallback_E.zero_()
        self._v2_fallback_seen.zero_()
        self.E.zero_()
        self.seen.zero_()
        self.n_updates = 0


@torch.no_grad()
def apply_zprime_convex_mixture(
    rows: dict,
    zmap,
    mds: ObservableMDS,
    channel: str,
    step: int,
    *,
    mix_frac: float = 0.10,
    beta_conc: float = 0.5,
    seed: int = 9901,
) -> tuple[dict, torch.Tensor, torch.Tensor]:
    """Apply exact 10% z' convex-mixture supervision on inclusive non-dial rows.

    Returns:
      - updated rows dict (shallow copy with zp_world/zp_free/zp_sfac updated on mix_mask)
      - mix_mask [B] bool (True on rows converted to convex-mixture points)
      - weight_mult [B] float64 (1.0 on normal rows; 2*(1-alpha) on mixed rows)

    Mathematical guarantee:
      Every inclusive label present in the batch contributes the EXACT same count k of
      mixed rows, each paired uniformly with another inclusive label B != A in the same
      channel at alpha ~ Beta(0.5, 0.5) (symmetric), with z'_mix = (1-alpha) z_A.detach()
      + alpha z_B.detach(), weight 2*(1-alpha), and s-term masked. Therefore the conditional
      Bayes optimum at z'_mix is strictly (1-alpha) p_A(C_list, K | ch, E) + alpha p_B(...),
      independent of world dataset shares, with zero gradient collapse on anchor embeddings!
    """
    B = int(len(rows["zp_world"]))
    dev = rows["zp_world"].device
    mix_mask = torch.zeros(B, dtype=torch.bool, device=dev)
    weight_mult = torch.ones(B, dtype=torch.float64, device=dev)
    if mix_frac <= 0.0 or B == 0:
        return rows, mix_mask, weight_mult

    # Identify inclusive non-dial labels present in this channel.
    ch_labs = [li for li in mds.channel_labels.get(channel, []) if not bool(mds.selected_label[li])]
    if len(ch_labs) < 2:
        return rows, mix_mask, weight_mult

    w = rows["zp_world"]
    lab_tbl = mds.label_of_world_dev.to(dev)
    sel_tbl = mds.selected_label_dev.to(dev)
    lab = torch.where(w >= 0, lab_tbl[w.clamp_min(0)], torch.full_like(w, -1))
    dial0 = ~(rows["zp_dial"].reshape(B, -1) != 0).any(dim=1)
    elig = (lab >= 0) & dial0 & ~sel_tbl[lab.clamp_min(0)]
    lab_elig_np = torch.where(elig, lab, torch.full_like(lab, -1)).detach().cpu().numpy()

    # Single-sync CPU partition by inclusive label present in this batch.
    per_label_idx: dict[int, np.ndarray] = {}
    for li in ch_labs:
        ix = np.flatnonzero(lab_elig_np == li)
        if ix.size > 0:
            per_label_idx[li] = ix
    present_labs = sorted(per_label_idx.keys())
    if len(present_labs) < 2:
        return rows, mix_mask, weight_mult

    # Equal count k per present inclusive label so (A, B) vs (B, A) hits are strictly balanced!
    target_total = max(len(present_labs), int(round(mix_frac * B)))
    min_avail = min(int(v.size) for v in per_label_idx.values())
    k_per_lab = min(min_avail, max(1, target_total // len(present_labs)))
    if k_per_lab <= 0:
        return rows, mix_mask, weight_mult

    rng = np.random.default_rng(int(seed) + 1000003 * int(step) + hash(channel) % 9973)
    chosen_idx_np = []
    own_lab_np = []
    partner_lab_np = []
    for pos_i, li in enumerate(present_labs):
        pool = per_label_idx[li]
        perm = rng.choice(int(pool.size), size=k_per_lab, replace=False)
        chosen_idx_np.append(pool[perm])
        own_lab_np.append(np.full(k_per_lab, li, dtype=np.int64))
        # Uniform distinct partner among present_labs
        off = rng.integers(1, len(present_labs), size=k_per_lab)
        partners = np.array([present_labs[(pos_i + int(o)) % len(present_labs)] for o in off], dtype=np.int64)
        partner_lab_np.append(partners)

    idx = torch.as_tensor(np.concatenate(chosen_idx_np), dtype=torch.long, device=dev)
    li_t = torch.as_tensor(np.concatenate(own_lab_np), dtype=torch.long, device=dev)
    lj_t = torch.as_tensor(np.concatenate(partner_lab_np), dtype=torch.long, device=dev)
    M_mix = int(len(idx))

    alpha_np = np.clip(rng.beta(beta_conc, beta_conc, size=M_mix), 0.01, 0.99)
    alpha = torch.as_tensor(alpha_np, dtype=torch.float32, device=dev)

    # Detached anchor z' embeddings -> trains K and C interpolation without pulling anchors together!
    rep_tbl = mds.channel_rep_world[channel].to(dev)
    z_a = zmap.label_z(rep_tbl[li_t]).detach()
    z_b = zmap.label_z(rep_tbl[lj_t]).detach()
    z_mix = (1.0 - alpha[:, None]) * z_a + alpha[:, None] * z_b

    out = dict(rows)
    zp_world_new = w.clone()
    zp_world_new[idx] = -1
    out["zp_world"] = zp_world_new

    if "zp_free" in rows and rows["zp_free"] is not None:
        zp_free_new = rows["zp_free"].clone().to(device=dev, dtype=z_mix.dtype)
    else:
        zp_free_new = torch.zeros(B, 1, zmap.zdim, device=dev, dtype=z_mix.dtype)
    zp_free_new[idx, 0, :] = z_mix
    out["zp_free"] = zp_free_new

    if "zp_sfac" in rows and rows["zp_sfac"] is not None:
        sfac_new = rows["zp_sfac"].clone().double().to(dev)
    else:
        sfac_new = torch.ones(B, dtype=torch.float64, device=dev)
    sfac_new[idx] = 0.0
    out["zp_sfac"] = sfac_new

    mix_mask[idx] = True
    weight_mult[idx] = 2.0 * (1.0 - alpha.double())
    return out, mix_mask, weight_mult


class ChannelSTermsManager:
    """Manages one STerms quadrature object per physical channel (exact per-target mass m2 and per-world e_lo_w)."""

    def __init__(self, registry: dict, device: str | torch.device):
        from zp import sterm as ST

        from .channels import (
            CHANNELS,
            MAX_ALLOWED_E_HI,
            TARGET_INFO,
            resolve_energy_support,
            resolve_world_energy_support,
        )

        self.dev = torch.device(device)
        self.e_lo, self.e_hi = resolve_energy_support(registry)
        allow_hi = self.e_hi > MAX_ALLOWED_E_HI + 1e-12
        self.by_channel: dict[str, Any] = {}
        self.node_worlds_by_channel: dict[str, tuple[torch.Tensor, list[list[int]]]] = {}
        self.trunc_worlds_by_channel: dict[str, dict[int, dict[str, Any]]] = {}
        self.trunc_groups_by_channel: dict[str, list[tuple[float, float, list[int], torch.Tensor]]] = {}

        worlds = registry["worlds"]
        self.n_worlds = len(worlds)
        q_cfg = registry.get("s_quadrature") or {}
        order = int(q_cfg.get("order", ST.DEFAULT_ORDER))
        max_panel = float(q_cfg.get("max_panel", ST.DEFAULT_MAX_PANEL))
        channels = sorted({w["channel"] for w in worlds if w.get("channel")})

        for ch in channels:
            _, tgt = CHANNELS[ch]
            spec = TARGET_INFO[tgt]
            m2 = spec.mass
            terms: list[dict[str, Any]] = []
            labels: dict[tuple[Any, Any, Any], list[int]] = {}
            trunc_worlds: dict[int, dict[str, Any]] = {}
            trunc_by_bounds: dict[tuple[float, float], list[int]] = {}

            for wi, w in enumerate(worlds):
                labels.setdefault((w.get("name"), w.get("release"), w.get("tune")), []).append(wi)
                is_ch = w.get("channel") == ch
                active = is_ch and (not bool(w.get("held_out"))) and (float(w.get("share", 1.0) or 0.0) > 0.0)
                if not active:
                    terms.append(dict(mode="off"))
                    continue
                st = w.get("s_term")
                if st is None:
                    sm = w.get("s_mode", "on")
                    st = dict(mode={"on": "stock", "off": "off", "weighted": "weighted"}[sm])
                terms.append(st)

                mode_s = str(st.get("mode", "off"))
                if mode_s in ("stock", "weighted"):
                    e_lo_w, e_hi_w = resolve_world_energy_support(
                        w,
                        default_e_lo=self.e_lo,
                        default_e_hi=self.e_hi,
                        allow_high_e_beyond_9_gev=allow_hi,
                    )
                    if (e_lo_w > self.e_lo + 1e-9) or (e_hi_w < self.e_hi - 1e-9):
                        s_lo_w, s_hi_w = spec.support_s(e_lo=e_lo_w, e_hi=e_hi_w, proj_mass=0.0)
                        trunc_worlds[wi] = dict(
                            mode=mode_s,
                            e_lo_w=e_lo_w,
                            e_hi_w=e_hi_w,
                            s_lo_w=s_lo_w,
                            s_hi_w=s_hi_w,
                            dial_world=bool(w.get("dial_world", False)),
                        )
                        trunc_by_bounds.setdefault((round(e_lo_w, 9), round(e_hi_w, 9)), []).append(wi)

            T = ST.STerms(
                terms,
                m2=m2,
                order=order,
                max_panel=max_panel,
                lo=self.e_lo,
                hi=self.e_hi,
                device=self.dev,
                labels=labels,
            )
            if T.tab:
                # Precompute batched label groups & fast GPU bounds for zero-sync s_extra.
                groups = list(T.node_labels().values())
                rep_worlds = torch.tensor([ws[0] for ws in groups], dtype=torch.long, device=self.dev)
                self.node_worlds_by_channel[ch] = (rep_worlds, groups)
                for wi, t in T.tab.items():
                    if t["mode"] == "flux_tilt":
                        t["_fe0"] = float(t["fe"][0].item())
                        t["_fe1"] = float(t["fe"][-1].item())
                        t["_eff_lo"] = max(t["_fe0"], float(t["lo"]))
                        t["_eff_hi"] = min(t["_fe1"], float(t["hi"]))
            else:
                self.node_worlds_by_channel[ch] = (torch.empty(0, dtype=torch.long, device=self.dev), [])

            t_groups: list[tuple[float, float, list[int], torch.Tensor]] = []
            for (lo_k, hi_k), w_ids in sorted(trunc_by_bounds.items()):
                mask_tbl = torch.zeros(max(self.n_worlds, 1), dtype=torch.bool, device=self.dev)
                for wi in w_ids:
                    mask_tbl[wi] = True
                t_groups.append((float(lo_k), float(hi_k), list(w_ids), mask_tbl))

            self.trunc_worlds_by_channel[ch] = trunc_worlds
            self.trunc_groups_by_channel[ch] = t_groups
            self.by_channel[ch] = T

    def node_worlds(self, channel: str) -> torch.Tensor:
        return self.node_worlds_by_channel[channel][0]

    def logp_nodes_from_hs(self, c, channel: str, hs_nodes: torch.Tensor | None) -> dict[int, torch.Tensor]:
        """Compute {world_idx: [Q] log p(s_q | ch, z'_w)} from fused short-bucket hs_nodes [Lg, d]."""
        T = self.by_channel[channel]
        rep_worlds, groups = self.node_worlds_by_channel[channel]
        if len(rep_worlds) == 0 or hs_nodes is None:
            return {}
        with c.reaction(channel):
            Lg = len(groups)
            Q = int(len(T.s_nodes))
            hs_exp = hs_nodes[:, None, :].expand(Lg, Q, -1).reshape(Lg * Q, -1)
            s_exp = T.s_nodes[None, :].expand(Lg, Q).reshape(Lg * Q)
            lp_all, _ = c.s_logpdf(hs_exp, s_exp)
            lp_all = lp_all.view(Lg, Q)
        out: dict[int, torch.Tensor] = {}
        for gi, ws in enumerate(groups):
            lp_g = lp_all[gi]
            for wi in ws:
                out[wi] = lp_g
        return out

    def s_log_interval_mass_quad(
        self,
        c,
        channel: str,
        h1: torch.Tensor,
        e_lo_w: float,
        e_hi_w: float,
        *,
        order: int = 16,
        max_panel: float = 0.15,
    ) -> torch.Tensor:
        """High-order Gauss-Legendre quadrature reference for ``log int_{s(e_lo_w)}^{s(e_hi_w)} p_C(s | h1) ds``.

        Integrates in ``y = logit(u)`` (``ds = (s_hi - s_lo) * u * (1 - u) dy``) so endpoint steepness
        of the logistic mixture is resolved smoothly to machine precision inside ``[U_EPS, 1 - U_EPS]``.
        """
        import topo76

        tbl = c.reactions[channel]
        s_a, s_b = tbl.target_spec.support_s(e_lo=float(e_lo_w), e_hi=float(e_hi_w), proj_mass=0.0)
        span = float(tbl.s_hi - tbl.s_lo)
        eps = float(getattr(topo76, "U_EPS", 1e-6))
        u_a = min(max((s_a - float(tbl.s_lo)) / span, eps), 1.0 - eps)
        u_b = min(max((s_b - float(tbl.s_lo)) / span, eps), 1.0 - eps)
        ya = math.log(u_a) - math.log1p(-u_a)
        yb = math.log(u_b) - math.log1p(-u_b)
        n_pan = max(8, int(math.ceil((yb - ya) / max(float(max_panel), 1e-4))))
        br = np.linspace(ya, yb, n_pan + 1, dtype=np.float64)
        gx, gw = np.polynomial.legendre.leggauss(int(order))
        ba, bb = br[:-1], br[1:]
        y_q = ((0.5 * (bb - ba))[:, None] * gx[None, :] + (0.5 * (ba + bb))[:, None]).reshape(-1)
        wy_q = ((0.5 * (bb - ba))[:, None] * gw[None, :]).reshape(-1)

        dev = h1.device
        y_q_t = torch.as_tensor(y_q, dtype=torch.float64, device=dev)
        log_wy = torch.as_tensor(np.log(wy_q), dtype=torch.float64, device=dev)
        # Evaluate s_head(h1) once (avoiding Q-fold FP32 SGEMM tiling drift) and integrate exact
        # topo76 logistic density p(y | h1) dy == p(s | h1) ds in float64.
        a_s, mu_s, ls_s = c.s_head(h1).double().split(topo76.NMIX, -1)
        ls_s = ls_s.clamp(topo76.LOGS_MIN, topo76.LOGS_MAX)
        lsm_a = torch.log_softmax(a_s, dim=-1)
        z = (y_q_t[None, :, None] - mu_s[:, None, :]) * torch.exp(-ls_s[:, None, :])
        lpk = -z - ls_s[:, None, :] - 2.0 * torch.nn.functional.softplus(-z)
        lp_y = torch.logsumexp(lsm_a[:, None, :] + lpk, dim=-1)
        return torch.logsumexp(lp_y + log_wy[None, :], dim=-1)

    def s_extra(
        self,
        channel: str,
        world: torch.Tensor,
        E_row: torch.Tensor,
        scell: torch.Tensor,
        logp_nodes: dict[int, torch.Tensor],
        log_pcc: dict[int, torch.Tensor | None],
        valid_mask: torch.Tensor,
        *,
        sfac: torch.Tensor | None = None,
        c_model: Any = None,
        h1: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Compute per-row s_extra [B] float64 and active_s_extra [B] bool with zero host syncs.

        Includes:
          - ``flux_tilt``, ``grid``, and ``grid_cc`` corrections from ``T.tab``.
          - Per-world ``e_lo_w`` / ``e_hi_w`` truncation ``+sfac * log int_{s(e_lo_w)}^{s(e_hi_w)} p_C(s | z') ds``
            for ``stock`` / ``weighted`` (including ``dial_world``) banks whose energy support is narrower than
            global ``[e_lo, e_hi)``, so e.g. ``0.20``-floored flat-E banks never pull ``s_head`` to zero on ``[0.11, 0.20)``.
        """
        T = self.by_channel[channel]
        B = int(len(world))
        dev = world.device
        out = torch.zeros(B, dtype=torch.float64, device=dev)
        used = torch.zeros(B, dtype=torch.bool, device=dev)
        trunc_groups = self.trunc_groups_by_channel.get(channel, [])
        if B == 0 or ((not T.tab or not logp_nodes) and not trunc_groups):
            return out, used

        E64 = E_row.to(device=dev, dtype=torch.float64)
        sc = scell.to(device=dev, dtype=torch.long)

        if T.tab and logp_nodes:
            for wi, t in T.tab.items():
                if wi not in logp_nodes:
                    continue
                m = valid_mask & (world == wi)
                if t["mode"] == "flux_tilt":
                    k = (torch.searchsorted(t["fe"], E64, right=True) - 1).clamp(0, len(t["log_fv"]) - 1)
                    inside = (E64 >= t["_eff_lo"]) & (E64 < t["_eff_hi"])
                    active = m & inside
                    lp_phi = torch.where(inside, t["log_fv"][k], torch.zeros_like(E64))
                    log_z = T.log_Z(wi, logp_nodes)
                    val = log_z - lp_phi
                    out = torch.where(active, val, out)
                    used = used | active
                else:
                    if t["mode"] == "grid_cc" and log_pcc.get(wi) is None:
                        continue
                    valid_c = (sc >= 0) & (sc < t["C"])
                    active = m & valid_c
                    lP = T.log_cell_probs(wi, logp_nodes, log_pcc)
                    c_safe = sc.clamp(0, t["C"] - 1)
                    val = t["cell_w"][c_safe] * (-lP[c_safe])
                    out = torch.where(active, val, out)
                    used = used | active

        if trunc_groups:
            sfac_d = (
                sfac.to(device=dev, dtype=torch.float64)
                if sfac is not None
                else torch.ones(B, dtype=torch.float64, device=dev)
            )
            valid_w = (world >= 0) & (world < self.n_worlds)
            w_safe = world.clamp(0, max(self.n_worlds - 1, 0))
            for e_lo_w, e_hi_w, w_ids, w_mask_tbl in trunc_groups:
                in_grp = valid_mask & valid_w & w_mask_tbl[w_safe] & (sfac_d > 0.0)
                inside_w = (E64 >= e_lo_w) & (E64 < e_hi_w)
                active = in_grp & inside_w
                if c_model is not None and h1 is not None:
                    log_z = c_model.s_log_interval_mass(h1, channel, e_lo_w, e_hi_w)
                    out = torch.where(active, sfac_d * log_z, out)
                    used = used | active
                elif logp_nodes:
                    q_mask = (T.E_nodes >= e_lo_w) & (T.E_nodes <= e_hi_w)
                    if bool(q_mask.any()):
                        for wi in w_ids:
                            if wi not in logp_nodes:
                                continue
                            act_w = active & (world == wi)
                            log_z = torch.logsumexp(logp_nodes[wi][q_mask] + T.log_ds[q_mask], dim=0)
                            out = torch.where(act_w, sfac_d * log_z, out)
                            used = used | act_w

        return out, used
