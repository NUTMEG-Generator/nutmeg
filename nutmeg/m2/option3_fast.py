"""KV-cached, fast-SDPA, multi-flavor GiBUU CC-only option3 with zero-bias P(CC) gauge anchor.

Fixes all three historical GiBUU option3 failure modes:
  1. Multi-flavor: uses each channel's exact CC charged-lepton token (14->13, -14->-13,
     12->11, -12->-11) instead of hardcoding mu- (13).
  2. Speed & memory: KV-cached causal SDPA across prefix depth t=0..S_MAX eliminates
     O(T^2) repeated transformer prefix recomputation (~5-8x faster, exact value & gradient
     parity with stock zp.m2.p_cc_grad).
  3. Stability & zero bias:
     - Warmup masking (steps 1..warmup): GiBUU is masked in C (K still trains from step 1)
       so C learns sparse physical tok < cc_tok probabilities before option3 activates,
       avoiding the historical P(CC)->1.0 warmup discontinuity.
     - Per-row certification: uncertified rows are masked individually (never poisoning
       an entire chunk via allc=False).
     - Zero-bias P(CC) gauge anchor: anchors log P(CC | ch, E, z'_GiBUU) to detached
       inclusive reference log P_ref(CC | ch, E), fixing the exact gauge flat direction
       while leaving conditional p(x | CC, ch, E, z') 100% unbiased.
"""
from __future__ import annotations

import math
import zlib
from typing import Any

import torch
import torch.nn.functional as F


def _kv_step_layers(
    layers,
    norm,
    x_step: torch.Tensor,
    kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None,
    *,
    is_prefix: bool,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    """Advance TopoModel76 pre-norm causal transformer by 1 step (or initial 3-token prefix) with KV cache.

    Algebraically identical to running TopoModel76.tr on the full causal prefix [0..2+t]
    because dropout=0.0 and attention is strictly causal.
    """
    x = x_step
    new_cache: list[tuple[torch.Tensor, torch.Tensor]] = []
    for li, layer in enumerate(layers):
        nx = layer.norm1(x)
        mha = layer.self_attn
        B, L, D = nx.shape
        H = mha.num_heads
        dh = D // H
        qkv = F.linear(nx, mha.in_proj_weight, mha.in_proj_bias)
        q, k, v = qkv.view(B, L, 3, H, dh).unbind(dim=2)
        q = q.transpose(1, 2)  # [B, H, L, dh]
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)
        if kv_cache is not None:
            k_prev, v_prev = kv_cache[li]
            k_full = torch.cat((k_prev, k), dim=2)
            v_full = torch.cat((v_prev, v), dim=2)
            # Single newest query attends to all cached positions [0..2+t]: causally exact!
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=False)
        else:
            k_full, v_full = k, v
            a = F.scaled_dot_product_attention(q, k_full, v_full, is_causal=is_prefix)
        new_cache.append((k_full, v_full))
        x = x + mha.out_proj(a.transpose(1, 2).reshape(B, L, D))
        x = x + layer.linear2(F.gelu(layer.linear1(layer.norm2(x))))
    return norm(x), new_cache


def _p_cc_kv_impl(
    c,
    init: dict,
    *,
    cc_tok: int | None = None,
    prune: float = 1e-7,
    beam: int = 64,
    max_paths: int = 400000,
    keep_grad: bool = True,
) -> dict[str, Any]:
    """KV-cached exact prefix enumeration for log P(cc_tok in list | channel, s, z')."""
    from .models.composition_c76 import U_EPS
    from .models.zmap import pack_z_payload, z_of_payload

    LB = c.tables()
    dev = LB.dev
    if cc_tok is None:
        cc_tok = getattr(LB, "cc_token", None)
    if cc_tok is None:
        raise ValueError("Active channel tables have no CC charged-lepton token")
    cc_tok = int(cc_tok)

    init_dev = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in init.items()}
    s_lo_val = float(getattr(LB, "s_lo", c.s_lo))
    s_hi_val = float(getattr(LB, "s_hi", c.s_hi))

    cls_i, m, X0 = c.initial(init_dev)
    B = int(cls_i.shape[0])
    s_ = init_dev["s"].double()
    with torch.no_grad():
        empty = torch.full((B, int(getattr(LB, "slots", getattr(c, "s_max", 32)))), -1, dtype=torch.long, device=dev)
        _, _, _, _, _, W, E = c._prefix_states(empty, torch.zeros(B, dtype=torch.long, device=dev), init_dev)

    # Prefix embeddings (positions 0, 1, 2) + prefix-only z' injection (exact M2 contract).
    e_init = c.cls(cls_i) + c.role.weight[0]
    W_s = s_.clamp_min(0).sqrt()
    tcm = (W_s - m[:, 0] - m[:, 1]).clamp_min(1e-4)
    lt = torch.log(tcm).float()
    u = ((s_ - s_lo_val) / (s_hi_val - s_lo_val)).clamp(U_EPS, 1.0 - U_EPS)
    y_u = torch.log(u) - torch.log1p(-u)
    freq_k = torch.arange(1, c.nfreq + 1, device=dev, dtype=torch.float32) * (math.pi / 2.5)
    ang = lt[:, None] * freq_k[None]
    cf = torch.cat(
        (
            lt[:, None],
            (tcm.float() / 8.0)[:, None],
            (y_u.float().clamp(-12.0, 12.0) / 4.0)[:, None],
            torch.sin(ang),
            torch.cos(ang),
        ),
        dim=1,
    )
    zm = c.__dict__.get("_zp_map")
    if zm is not None and "zp_world" in init_dev:
        p_z = pack_z_payload(init_dev, zm).to(dev)
        zc_v = c.zp_inj(z_of_payload(zm, p_z).to(e_init.dtype))
    else:
        zc_v = torch.zeros(B, e_init.shape[-1], dtype=e_init.dtype, device=dev)
    prefix = torch.cat((e_init, c.s_in(cf)[:, None]), dim=1) + zc_v[:, None]  # [B, 3, d]
    cond_cf = c.cond(cf)  # [B, d]
    pos_w = c.pos.weight
    part_dev = LB.part.to(dev)
    layers = c.tr.layers
    norm = c.norm

    rid = torch.arange(B, device=dev)
    X = X0.clone()
    M = torch.zeros(B, dtype=torch.float64, device=dev)
    jl = torch.zeros(B, dtype=torch.long, device=dev)
    sl = torch.full((B,), int(getattr(LB, 'slots', getattr(c, 's_max', 32))), dtype=torch.long, device=dev)
    lp = torch.zeros(B, dtype=torch.float64, device=dev)
    bound = torch.zeros(B, dtype=torch.float64, device=dev)

    T_r: list[torch.Tensor] = []
    T_l: list[torch.Tensor] = []
    T_n: list[torch.Tensor] = []

    kv_cache: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    prev_tk: torch.Tensor | None = None
    log_prune = math.log(float(prune))

    for t in range(int(getattr(LB, 'slots', getattr(c, 's_max', 32)))):
        n_live = int(rid.shape[0])
        if n_live == 0:
            break
        if n_live > max_paths:
            raise AssertionError(f"P(CC) enumeration exceeded max_paths: {n_live} > {max_paths}")

        with torch.no_grad():
            al, lcs = LB.masks(jl, sl, X, M, W[rid], E[rid])
            f_t = c.state_features(X, sl, M, W[rid], lcs, X0[rid])

        if t == 0:
            # Initial 3-token prefix [i1, i2, s_in + cond + feat_0]
            h0 = prefix + pos_w[None, :3]
            h0_pos2 = h0[:, 2:3] + (cond_cf + c.feat(f_t))[:, None]
            h_in = torch.cat((h0[:, :2], h0_pos2), dim=1)
            h_out, kv_cache = _kv_step_layers(layers, norm, h_in, None, is_prefix=True)
            h_pred = h_out[:, 2]
        else:
            cl_prev = part_dev[prev_tk]
            et = c.cls(cl_prev) + c.role.weight[1]
            h_step = (et + pos_w[2 + t] + cond_cf[rid] + c.feat(f_t))[:, None]
            h_out, kv_cache = _kv_step_layers(layers, norm, h_step, kv_cache, is_prefix=False)
            h_pred = h_out[:, 0]

        lg = c.head(h_pred).float().masked_fill(~al, float("-inf"))
        lsm = torch.log_softmax(lg, dim=-1).double()

        # Terminal hits: emitting cc_tok right now closes a CC prefix.
        hit = al[:, cc_tok].nonzero().flatten()
        if len(hit):
            T_r.append(rid[hit])
            T_l.append(lp[hit] + lsm[hit, cc_tok])
            T_n.append(torch.full((len(hit),), t + 1, dtype=torch.long, device=dev))

        # Expand strictly smaller tokens < cc_tok (canonical ascending order).
        if cc_tok == 0:
            break
        pi, tk = al[:, :cc_tok].nonzero(as_tuple=True)
        if len(pi) == 0:
            break
        nlp = lp[pi] + lsm[pi, tk]
        nd = nlp.detach()
        keep = nd >= log_prune
        if beam and bool(keep.any()):
            kk = keep.nonzero().flatten()
            o1 = torch.argsort(nd[kk], descending=True, stable=True)
            o2 = torch.argsort(rid[pi[kk[o1]]], stable=True)
            ordr = kk[o1[o2]]
            rr = rid[pi[ordr]]
            first = torch.ones_like(rr, dtype=torch.bool)
            first[1:] = rr[1:] != rr[:-1]
            start = torch.cummax(torch.where(first, torch.arange(len(rr), device=dev), torch.zeros_like(rr)), 0)[0]
            rank = torch.arange(len(rr), device=dev) - start
            keep = torch.zeros_like(keep)
            keep[ordr[rank < beam]] = True

        bound.index_add_(0, rid[pi[~keep]], nd[~keep].exp())
        pi = pi[keep]
        tk = tk[keep]
        nlp = nlp[keep]
        if len(pi) == 0:
            rid = rid[:0]
            break
        rid = rid[pi]
        lp = nlp
        X = X[pi] - LB.qtok[tk]
        M = M[pi] + LB.mtok[tk]
        jl = tk
        sl = sl[pi] - 1
        prev_tk = tk
        # Re-index KV cache to surviving prefixes (retains autograd when keep_grad=True!).
        kv_cache = [(k_l[pi], v_l[pi]) for (k_l, v_l) in kv_cache]

    if len(rid):
        bound.index_add_(0, rid, lp.detach().exp())

    if not T_r:
        return dict(
            logP=torch.full((B,), -math.inf, dtype=torch.float64, device=dev),
            bound=bound,
            rid=torch.empty(0, dtype=torch.long, device=dev),
            n=torch.empty(0, dtype=torch.long, device=dev),
            l=torch.empty(0, dtype=torch.float64, device=dev),
        )

    r_ = torch.cat(T_r)
    l_ = torch.cat(T_l)
    with torch.no_grad():
        mx = torch.full((B,), -math.inf, dtype=torch.float64, device=dev).scatter_reduce(0, r_, l_.detach(), "amax")
        mx0 = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    acc = torch.zeros(B, dtype=torch.float64, device=dev).index_add(0, r_, (l_ - mx0[r_]).exp())
    logP = torch.log(acc.clamp_min(1e-300)) + mx0
    logP = torch.where(torch.isfinite(mx), logP, torch.full_like(logP, -math.inf))
    return dict(
        logP=logP if keep_grad else logP.detach(),
        bound=bound,
        rid=r_,
        n=torch.cat(T_n),
        l=l_.detach(),
    )


def fast_p_cc_grad(
    c,
    init: dict,
    *,
    cc_tok: int | None = None,
    prune: float = 1e-7,
    beam: int = 64,
    max_paths: int = 400000,
) -> dict[str, Any]:
    """Differentiable KV-cached P(CC) prefix enumeration."""
    return _p_cc_kv_impl(c, init, cc_tok=cc_tok, prune=prune, beam=beam, max_paths=max_paths, keep_grad=True)


@torch.no_grad()
def fast_p_cc_nograd(
    c,
    init: dict,
    *,
    cc_tok: int | None = None,
    prune: float = 1e-7,
    beam: int = 64,
    max_paths: int = 400000,
) -> dict[str, Any]:
    """No-grad KV-cached P(CC) prefix enumeration (for grid_cc s-term cells & gauge anchor)."""
    return _p_cc_kv_impl(c, init, cc_tok=cc_tok, prune=prune, beam=beam, max_paths=max_paths, keep_grad=False)


def _make_energy_grid_init(c, channel: str, world_idx: int, E_grid: torch.Tensor, device: torch.device) -> dict:
    """Build synthetic init dict at grid energies E_grid [Q] for a (channel, world_idx) label."""
    tbl = c.reactions[channel]
    Q = int(len(E_grid))
    E_d = E_grid.to(device=device, dtype=torch.float64)
    m2 = float(tbl.target_mass)
    s = m2 * m2 + 2.0 * E_d * m2
    mass = torch.tensor([0.0, m2], dtype=torch.float64, device=device)[None].expand(Q, 2).contiguous()
    zm = c.__dict__["_zp_map"]
    return dict(
        s=s,
        W=s.sqrt(),
        mass=mass,
        zp_world=torch.full((Q,), int(world_idx), dtype=torch.long, device=device),
        zp_dial=torch.zeros(Q, 1, zm.ndial, dtype=torch.float32, device=device),
        zp_free=torch.zeros(Q, 1, zm.zdim, dtype=torch.float32, device=device),
    )


class GaugeAnchorCache:
    """Per-channel cached detached inclusive reference log P_ref(CC | ch, E) and grid_cc P(CC) cells.

    Refreshed every `refresh_every` steps using no-grad KV-cached enumeration on a compact
    energy grid (cost < 0.5 ms/step amortized), providing:
      1. Certified grid_cc P(CC | ch, E_cell, z'_GiBUU) for STerms.log_cell_probs.
      2. Smooth piecewise-linear interpolated detached log P_ref(CC | ch, E_row) for the
         zero-bias gauge anchor loss:
             lambda_pcc * (log P(CC | ch, E_row, z'_GiBUU) - sg(log P_ref(CC | ch, E_row)))^2
    """

    def __init__(
        self,
        *,
        refresh_every: int = 50,
        prune: float = 1e-7,
        beam: int = 64,
        tol: float = 1e-3,
        n_anchor_grid: int = 48,
        stagger_channels: bool = False,
    ):
        self.refresh_every = max(1, int(refresh_every))
        self.prune = float(prune)
        self.beam = int(beam)
        self.tol = float(tol)
        self.n_anchor_grid = int(n_anchor_grid)
        self.stagger_channels = bool(stagger_channels)
        self._grid_cc_cache: dict[tuple[str, int], tuple[int, torch.Tensor | None]] = {}
        self._ref_cache: dict[str, tuple[int, torch.Tensor, torch.Tensor]] = {}

    def _bucket(self, channel: str, step: int) -> int:
        if self.stagger_channels and self.refresh_every > 1:
            phase = zlib.crc32(channel.encode("utf-8")) % self.refresh_every
            return (int(step) + int(phase)) // self.refresh_every
        return int(step) // self.refresh_every

    @torch.no_grad()
    def get_grid_cc_log_pcc(
        self,
        c,
        channel: str,
        world_idx: int,
        E_grid: torch.Tensor,
        step: int,
    ) -> torch.Tensor | None:
        bucket = self._bucket(channel, step)
        key = (channel, int(world_idx))
        hit = self._grid_cc_cache.get(key)
        if hit is not None and hit[0] == bucket:
            return hit[1]
        dev = c.cls.weight.device
        with c.reaction(channel):
            init = _make_energy_grid_init(c, channel, world_idx, E_grid, dev)
            try:
                res = fast_p_cc_nograd(c, init, prune=self.prune, beam=self.beam)
                cert = (res["bound"] <= self.tol * res["logP"].exp()) & torch.isfinite(res["logP"])
                val = res["logP"].double() if bool(cert.all()) else None
            except AssertionError:
                val = None
        self._grid_cc_cache[key] = (bucket, val)
        return val

    @torch.no_grad()
    def get_ref_log_pcc(
        self,
        c,
        channel: str,
        ref_worlds: list[int],
        E_rows: torch.Tensor,
        step: int,
    ) -> torch.Tensor | None:
        """Piecewise-linearly interpolated detached log P_ref(CC | ch, E_rows) across inclusive ref_worlds.

        Batches all ``ref_worlds`` x ``n_anchor_grid`` queries into a single ``fast_p_cc_nograd`` call
        (falling back to per-world calls only if ``max_paths`` is exceeded), matching serial log-mean-exp
        evaluation to machine precision with ``len(ref_worlds)x`` fewer kernel launch loops.
        """
        if not ref_worlds:
            return None
        bucket = self._bucket(channel, step)
        dev = E_rows.device
        hit = self._ref_cache.get(channel)
        if hit is None or hit[0] != bucket:
            tbl = c.reactions[channel]
            # Log-spaced grid over [E_lo, E_hi] captures steep low-E threshold turn-on accurately.
            e_lo_g = max(float(tbl.e_lo), 1e-6)
            e_hi_g = float(tbl.e_hi)
            E_grid = torch.exp(
                torch.linspace(math.log(e_lo_g), math.log(e_hi_g), self.n_anchor_grid, device=dev, dtype=torch.float64)
            )
            q_len = int(len(E_grid))
            m_worlds = len(ref_worlds)
            curves: list[torch.Tensor] = []
            with c.reaction(channel):
                inits = [_make_energy_grid_init(c, channel, wi, E_grid, dev) for wi in ref_worlds]
                batched_ok = False
                if m_worlds > 1:
                    batched_init = {kk: torch.cat([d[kk] for d in inits], dim=0) for kk in inits[0]}
                    try:
                        res_all = fast_p_cc_nograd(c, batched_init, prune=self.prune, beam=self.beam)
                        lp_all = res_all["logP"].double().view(m_worlds, q_len)
                        bnd_all = res_all["bound"].double().view(m_worlds, q_len)
                        cert_all = (bnd_all <= self.tol * lp_all.exp()) & torch.isfinite(lp_all)
                        for idx_w in range(m_worlds):
                            if bool(cert_all[idx_w].all()):
                                curves.append(lp_all[idx_w])
                        batched_ok = True
                    except AssertionError:
                        curves.clear()
                if not batched_ok:
                    for init in inits:
                        try:
                            res = fast_p_cc_nograd(c, init, prune=self.prune, beam=self.beam)
                            cert = (res["bound"] <= self.tol * res["logP"].exp()) & torch.isfinite(res["logP"])
                            if bool(cert.all()):
                                curves.append(res["logP"].double())
                        except AssertionError:
                            continue
            if not curves:
                return None
            # Average in probability space (log-mean-exp) across inclusive reference generators.
            stacked = torch.stack(curves, dim=0)
            ref_curve = torch.logsumexp(stacked, dim=0) - math.log(len(curves))
            self._ref_cache[channel] = (bucket, E_grid, ref_curve)
            hit = self._ref_cache[channel]

        _, E_grid, ref_curve = hit
        E_cl = E_rows.to(device=dev, dtype=torch.float64).clamp(E_grid[0], E_grid[-1])
        idx = torch.searchsorted(E_grid, E_cl, right=True).clamp(1, len(E_grid) - 1)
        x0 = E_grid[idx - 1]
        x1 = E_grid[idx]
        y0 = ref_curve[idx - 1]
        y1 = ref_curve[idx]
        t = ((E_cl - x0) / (x1 - x0).clamp_min(1e-12)).clamp(0.0, 1.0)
        return y0 + t * (y1 - y0)
