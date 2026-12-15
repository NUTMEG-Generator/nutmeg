"""Unified KV-cached composition sampling, closure canonicalization, and P(CC) prefix sum.

Deduplicates CUDA, CPU, and Apple Silicon MPS hybrid steppers into one clean
implementation with zero external runtime or UQ imports and zero
forward-time instance attribute mutations.
"""
from __future__ import annotations

import math
from typing import Any, Callable

import torch
import torch.nn.functional as F

from ..channels import compute_closure_rank
from .zmap import pack_z_payload, z_of_payload

MU_PDG = 13


def closure_rank_table(ucat_or_tables: Any, device: torch.device) -> torch.Tensor:
    """Resolve or compute the closure-rank lookup tensor on ``device``."""
    if isinstance(ucat_or_tables, dict):
        if "closure_rank" in ucat_or_tables and torch.is_tensor(ucat_or_tables["closure_rank"]):
            return ucat_or_tables["closure_rank"].to(device=device, dtype=torch.long)
        rank = compute_closure_rank(ucat_or_tables["pdg"], ucat_or_tables["ref"], ucat_or_tables["nuc"])
        ucat_or_tables["closure_rank"] = rank
        return rank.to(device=device, dtype=torch.long)
    rank = getattr(ucat_or_tables, "_closure_rank", None)
    if rank is None:
        rank = compute_closure_rank(ucat_or_tables.pdg, ucat_or_tables.ref, ucat_or_tables.nuc)
        ucat_or_tables._closure_rank = rank
    return rank.to(device=device, dtype=torch.long)


def canonicalize_closure_slot(
    classes: torch.Tensor,
    slot_mask: torch.Tensor,
    ucat_or_tables: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place the training-canonical closure particle in slot ``n - 1`` for every active row."""
    dev = classes.device
    sm = slot_mask.to(device=dev, dtype=torch.bool)
    b_size, m_slots = classes.shape
    if b_size == 0 or m_slots == 0:
        return classes.clone(), torch.arange(m_slots, device=dev).unsqueeze(0).expand(b_size, m_slots).clone()

    rank_tbl = closure_rank_table(ucat_or_tables, dev)
    cls_safe = torch.where(sm, classes.long().clamp_min(0), torch.zeros_like(classes, dtype=torch.long))
    ranks = rank_tbl[cls_safe].masked_fill(~sm, -1)

    n = sm.long().sum(dim=1)
    has_active = n > 0
    last = (n - 1).clamp_min(0)
    dep = ranks.argmax(dim=1)

    j = torch.arange(m_slots, device=dev, dtype=torch.long)[None, :].expand(b_size, m_slots)
    dep_col = dep[:, None]
    last_col = last[:, None]
    perm = torch.where(
        (j >= dep_col) & (j < last_col),
        (j + 1).clamp_max(m_slots - 1),
        torch.where(j == last_col, dep_col, j),
    )
    perm = torch.where(has_active[:, None], perm, j)
    out = cls_safe.gather(1, perm)
    out = torch.where(sm, out, torch.zeros_like(out))
    return out.to(classes.dtype), perm


def assert_canonical_closure_slot(
    classes: torch.Tensor,
    slot_mask: torch.Tensor,
    ucat_or_tables: Any,
    *,
    context: str = "",
) -> None:
    """Verify every active row places its maximal closure-rank particle at slot ``n - 1``."""
    dev = classes.device
    sm = slot_mask.to(device=dev, dtype=torch.bool)
    b_size, m_slots = classes.shape
    if b_size == 0 or m_slots == 0:
        return
    n = sm.long().sum(dim=1)
    has_active = n > 0
    if not bool(has_active.any()):
        return
    rank_tbl = closure_rank_table(ucat_or_tables, dev)
    cls_safe = torch.where(sm, classes.long().clamp_min(0), torch.zeros_like(classes, dtype=torch.long))
    ranks = rank_tbl[cls_safe].masked_fill(~sm, -1)
    max_rank = ranks.amax(dim=1)
    ar = torch.arange(b_size, device=dev)
    last = (n - 1).clamp_min(0)
    last_rank = ranks[ar, last]
    bad = has_active & (last_rank < max_rank)
    if bool(bad.any()):
        bi = int(bad.nonzero()[0].item())
        pdg_tbl = ucat_or_tables["pdg"] if isinstance(ucat_or_tables, dict) else ucat_or_tables.pdg
        last_cid = int(cls_safe[bi, last[bi]].item())
        best_pos = int(ranks[bi].argmax().item())
        best_cid = int(cls_safe[bi, best_pos].item())
        prefix = f"[{context}] " if context else ""
        raise ValueError(
            f"{prefix}Non-canonical closure slot at row {bi}: "
            f"slot n-1 has cid={last_cid} (pdg={int(pdg_tbl[last_cid])}, rank={int(last_rank[bi])}) "
            f"but active slot {best_pos} has cid={best_cid} (pdg={int(pdg_tbl[best_cid])}, rank={int(max_rank[bi])}). "
            "Call canonicalize_closure_slot() before feeding sampled rosters to K91."
        )


def _canonicalize_sample_output(
    out: dict[str, torch.Tensor],
    tbl: Any,
    unified_catalog: dict[str, Any] | None,
) -> dict[str, torch.Tensor]:
    """Strip trailing null-residual slots on complete breakup and enforce canonical closure slot."""
    if unified_catalog is None:
        return out
    cls = out["classes"]
    n = out["n"].clone()
    b_size, m_slots = cls.shape
    if b_size > 0 and m_slots > 0:
        ar = torch.arange(b_size, device=cls.device)
        if not tbl.free and tbl.allow_null_residual:
            has_pos = n > 0
            last_pos = (n - 1).clamp_min(0).clamp_max(m_slots - 1)
            is_null = has_pos & (cls[ar, last_pos] == 0)
            n = torch.where(is_null, (n - 1).clamp_min(0), n)
        sm = torch.arange(m_slots, device=cls.device)[None] < n[:, None]
        cls_clean = torch.where(sm, cls.clamp_min(0), torch.zeros_like(cls))
        cls_canon, _ = canonicalize_closure_slot(cls_clean, sm, unified_catalog)
        out["classes"] = torch.where(sm, cls_canon, torch.full_like(cls_canon, -1))
        out["n"] = n
    return out


def _tr_layer_step(
    layer: Any,
    x: torch.Tensor,
    kv: tuple[torch.Tensor, torch.Tensor] | None,
    *,
    is_causal: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
    """Pre-norm TransformerEncoderLayer forward with causal KV-cache (LoRA-hook compatible)."""
    attn = layer.self_attn
    b_size, t_len, d_emb = x.shape
    n_heads = attn.num_heads
    dh = d_emb // n_heads

    h1 = layer.norm1(x)
    qkv = F.linear(h1, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.view(b_size, t_len, 3, n_heads, dh).unbind(2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if kv is not None:
        k = torch.cat((kv[0], k), dim=2)
        v = torch.cat((kv[1], v), dim=2)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=(is_causal and kv is None and t_len > 1))
    a_out = attn.out_proj(a.transpose(1, 2).reshape(b_size, t_len, d_emb))
    x = x + a_out
    x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
    return x, (k, v)


def _tr_cached_forward(
    tr: Any,
    norm: Any,
    x: torch.Tensor,
    caches: list[tuple[torch.Tensor, torch.Tensor]] | None,
) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
    new_caches: list[tuple[torch.Tensor, torch.Tensor]] = []
    if caches is None:
        for layer in tr.layers:
            x, kv = _tr_layer_step(layer, x, None, is_causal=True)
            new_caches.append(kv)
    else:
        for layer, kv_prev in zip(tr.layers, caches):
            x, kv = _tr_layer_step(layer, x, kv_prev, is_causal=True)
            new_caches.append(kv)
    return norm(x), new_caches


def _compact_caches(
    caches: list[tuple[torch.Tensor, torch.Tensor]],
    keep_idx: torch.Tensor,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    return [(k.index_select(0, keep_idx), v.index_select(0, keep_idx)) for k, v in caches]


def _resolve_sample_zc(model: Any, init: dict[str, Any], nn_dev: torch.device) -> torch.Tensor | None:
    """Resolve prefix z' embedding [B, d] without mutating model state."""
    if "zp_world" not in init:
        return None
    zm = model.__dict__.get("_zp_map")
    if zm is None or not hasattr(model, "zp_inj"):
        return None
    zp_dev = model.zp_inj.net[0].weight.device if hasattr(model.zp_inj, "net") else nn_dev
    zm_p = next(zm.parameters(), None) if hasattr(zm, "parameters") else None
    zm_dev = zm_p.device if zm_p is not None else zp_dev
    payload = pack_z_payload(init, zm).to(zm_dev)
    z_vec = z_of_payload(zm, payload).to(dtype=model.cls.weight.dtype, device=zp_dev)
    return model.zp_inj(z_vec).to(device=nn_dev, dtype=model.cls.weight.dtype)


@torch.no_grad()
def sample_composition_kv(
    model: Any,
    init: dict[str, Any],
    generator: torch.Generator | None = None,
    free_s: bool = False,
    *,
    canonicalize: bool = True,
    row_encoder: Callable[[torch.Tensor], dict[str, Any]] | None = None,
) -> dict[str, torch.Tensor]:
    """Unified KV-cached, active-row-compacted C76 sampler for CPU, CUDA, and hybrid MPS.

    When ``model.cls.weight.device`` differs from ``tables.dev`` (e.g. neural layers on
    Apple Silicon MPS while FP64 completion tables stay on CPU), tensor transfers happen
    only at the compact per-step boundary while preserving exact FP64 DP/completion masks.
    """
    tbl = model.tables()
    tbl_dev = torch.device(tbl.dev)
    nn_dev = model.cls.weight.device
    hybrid = nn_dev != tbl_dev
    if hybrid and free_s:
        raise ValueError("Hybrid MPS C sampler supports fixed-s sampling (free_s=False) only.")

    s_max = int(model.s_max)
    eos_tok = int(model.eos_token)

    init_tbl = {k: (v.to(tbl_dev) if torch.is_tensor(v) else v) for k, v in init.items()}
    cls_i_tbl, m_tbl, x0_tbl = model.initial(init_tbl)
    b_size = int(len(cls_i_tbl))
    zc_nn = _resolve_sample_zc(model, init_tbl, nn_dev)

    pos_weight = model.pos.weight
    role0 = model.role.weight[0]
    role1 = model.role.weight[1]
    eos_emb = model.eos.weight[0]

    if free_s:
        e_nn = model.cls(cls_i_tbl.to(nn_dev)) + role0
        if zc_nn is not None:
            e_nn = e_nn + zc_nn[:, None].to(e_nn.dtype)
        h0, _ = _tr_cached_forward(model.tr, model.norm, e_nn + pos_weight[None, :2], None)
        s_tbl = model.s_sample(h0[:, 1], generator).to(tbl_dev)
    else:
        s_tbl = init_tbl["s"].double()

    original_s = s_tbl
    if free_s and row_encoder is not None:
        init_tbl = {k: (v.to(tbl_dev) if torch.is_tensor(v) else v) for k, v in row_encoder(original_s).items()}
        cls_i_tbl, m_tbl, x0_tbl = model.initial(init_tbl)
        s_tbl = init_tbl["s"].double()
        w_tbl = init_tbl["W"].double()
    elif free_s:
        w_tbl = s_tbl.sqrt()
    else:
        w_tbl = init_tbl["W"].double() if "W" in init_tbl else s_tbl.sqrt()

    e_tbl = tbl.energy(w_tbl)

    # Prefix embeddings (positions 0, 1, 2) on nn_dev with explicit zc (prefix-only M2 contract).
    cf_tbl = model.cond_features(s_tbl, m_tbl[:, 0], m_tbl[:, 1])
    cf_nn = cf_tbl.to(nn_dev) if hybrid else cf_tbl
    e_nn = model.cls(cls_i_tbl.to(nn_dev) if hybrid else cls_i_tbl) + role0
    prefix_nn = torch.cat((e_nn, model.s_in(cf_nn)[:, None]), dim=1)
    if zc_nn is not None:
        prefix_nn = prefix_nn + zc_nn[:, None].to(prefix_nn.dtype)
    cond_a = model.cond(cf_nn)

    alive = torch.arange(b_size, device=tbl_dev, dtype=torch.long)
    x_a = x0_tbl.clone()
    x0_a = x0_tbl
    m_a = torch.zeros(b_size, dtype=torch.float64, device=tbl_dev)
    w_a = w_tbl
    e_a = e_tbl
    jl_a = torch.zeros(b_size, dtype=torch.long, device=tbl_dev)
    sl_a = torch.full((b_size,), s_max, dtype=torch.long, device=tbl_dev)

    done = torch.zeros(b_size, dtype=torch.bool, device=tbl_dev)
    dead = torch.zeros(b_size, dtype=torch.bool, device=tbl_dev)
    n_out = torch.zeros(b_size, dtype=torch.long, device=tbl_dev)
    lists = torch.full((b_size, s_max), -1, dtype=torch.long, device=tbl_dev)
    lq = torch.zeros(b_size, dtype=torch.float64, device=tbl_dev)
    x_fin = x0_tbl.clone()
    m_fin = torch.zeros(b_size, dtype=torch.float64, device=tbl_dev)
    h_mode_nn = torch.zeros(b_size, prefix_nn.shape[2], dtype=prefix_nn.dtype, device=nn_dev)
    lps: torch.Tensor | None = None
    caches: list[tuple[torch.Tensor, torch.Tensor]] | None = None
    prev_y_nn: torch.Tensor | None = None
    part_nn = tbl.part.to(nn_dev) if hybrid else tbl.part

    for t in range(s_max + 1):
        n_act = int(alive.numel())
        if n_act == 0:
            break
        al_tbl, lcs_tbl = tbl.masks(jl_a, sl_a, x_a, m_a, w_a, e_a)
        feat_tbl = model.state_features(x_a, sl_a, m_a, w_a, lcs_tbl, x0_a)
        feat_proj = model.feat(feat_tbl.to(nn_dev) if hybrid else feat_tbl)

        if t == 0:
            x_in = prefix_nn + pos_weight[None, :3]
            x_in[:, 2] = x_in[:, 2] + cond_a + feat_proj
            h_out, caches = _tr_cached_forward(model.tr, model.norm, x_in, None)
            if hybrid:
                s_head_tbl = model.s_head(h_out[:, 1]).float().to(tbl_dev).double()
                lps = _s_logpdf_from_head_params(model, s_head_tbl, s_tbl)
            else:
                lps, _ = model.s_logpdf(h_out[:, 1], s_tbl)
            h_step = h_out[:, 2]
        else:
            assert prev_y_nn is not None and caches is not None
            cl_nn = part_nn[prev_y_nn]
            et_nn = model.cls(cl_nn) + role1
            x_step = et_nn + pos_weight[2 + t] + cond_a + feat_proj
            h_out, caches = _tr_cached_forward(model.tr, model.norm, x_step[:, None, :], caches)
            h_step = h_out[:, 0]

        lg_raw = model.head(h_step).float()
        lg_tbl = lg_raw.to(tbl_dev) if hybrid else lg_raw
        lg = lg_tbl.masked_fill(~al_tbl, float("-inf"))
        has_any = al_tbl.any(1)
        nd = ~has_any
        pr = torch.softmax(torch.where(has_any[:, None], lg, torch.zeros_like(lg)), -1)
        y = torch.multinomial(pr, 1, generator=generator)[:, 0]
        y = torch.where(~nd, y, torch.full_like(y, eos_tok))

        step_lp = torch.where(
            ~nd,
            torch.log_softmax(lg, -1).gather(1, y[:, None])[:, 0].double(),
            torch.zeros(n_act, dtype=torch.float64, device=tbl_dev),
        )
        lq.index_add_(0, alive, step_lp)
        if bool(nd.any()):
            dead[alive[nd]] = True

        fin = y == eos_tok
        go = ~fin

        if bool(fin.any()):
            fin_local = fin.nonzero().flatten()
            fin_orig = alive[fin_local]
            done[fin_orig] = True
            x_fin[fin_orig] = x_a[fin_local]
            m_fin[fin_orig] = m_a[fin_local]
            fin_local_nn = fin_local.to(nn_dev) if hybrid else fin_local
            x_eos = (
                eos_emb[None, :]
                + role1
                + pos_weight[3 + t]
                + cond_a[fin_local_nn]
                + feat_proj[fin_local_nn]
            )
            assert caches is not None
            fin_caches = _compact_caches(caches, fin_local_nn)
            h_eos_out, _ = _tr_cached_forward(model.tr, model.norm, x_eos[:, None, :], fin_caches)
            fin_orig_nn = fin_orig.to(nn_dev) if hybrid else fin_orig
            h_mode_nn[fin_orig_nn] = h_eos_out[:, 0].to(h_mode_nn.dtype)

        if not bool(go.any()):
            alive = alive[:0]
            break

        go_local = go.nonzero().flatten()
        go_orig = alive[go_local]
        yc = y[go_local]
        lists[go_orig, t] = yc
        n_out[go_orig] = t + 1

        alive = go_orig
        x_a = x_a[go_local] - tbl.qtok[yc]
        x0_a = x0_a[go_local]
        m_a = m_a[go_local] + tbl.mtok[yc]
        w_a = w_a[go_local]
        e_a = e_a[go_local]
        jl_a = yc
        sl_a = sl_a[go_local] - 1
        go_local_nn = go_local.to(nn_dev) if hybrid else go_local
        cond_a = cond_a[go_local_nn]
        assert caches is not None
        caches = _compact_caches(caches, go_local_nn)
        prev_y_nn = yc.to(nn_dev) if hybrid else yc

    dead |= ~done
    if int(alive.numel()):
        x_fin[alive] = x_a
        m_fin[alive] = m_a

    ar = torch.arange(b_size, device=tbl_dev)
    mm = tbl.mode_masks(x_fin, m_fin, w_tbl, e_tbl)
    ml_raw = model.mode_head(h_mode_nn).float()
    ml_tbl = ml_raw.to(tbl_dev) if hybrid else ml_raw
    ml = ml_tbl.masked_fill(~mm, float("-inf"))
    has_mm = mm.any(1)
    dead |= ~has_mm
    pm = torch.softmax(torch.where(has_mm[:, None], ml, torch.zeros_like(ml)), -1)
    mode = torch.multinomial(pm, 1, generator=generator)[:, 0]
    lq = lq + torch.where(
        has_mm,
        torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0].double(),
        torch.zeros_like(lq),
    )
    rem = tbl.remnant(x_fin)
    dead |= rem < 0
    classes = torch.full((b_size, s_max + 1), -1, dtype=torch.long, device=tbl_dev)
    live = torch.arange(s_max, device=tbl_dev)[None] < n_out[:, None]
    classes[:, :s_max] = torch.where(live, tbl.part[lists.clamp_min(0)], torch.full_like(lists, -1))
    out: dict[str, torch.Tensor] = dict(
        mode=mode,
        dead=dead,
        tokens=lists,
        X=x_fin,
        M=m_fin,
        lq=lq,
        s=original_s,
        W=w_tbl,
        lq_s=lps if lps is not None else torch.zeros(b_size, dtype=torch.float64, device=tbl_dev),
    )
    if tbl.free:
        out.update(classes=classes, n=n_out)
    else:
        classes[ar, n_out] = rem
        out.update(classes=classes, n=n_out + 1)
    if canonicalize:
        out = _canonicalize_sample_output(out, tbl, getattr(model, "unified_catalog", None))
    return out


def _s_logpdf_from_head_params(model: Any, raw_params: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    y, u, _ = model.chart(s)
    a, mu, ls = raw_params.double().split(model.nmix, -1)
    ls = ls.clamp(model.logs_min, model.logs_max)
    z = (y[:, None] - mu) * torch.exp(-ls)
    lpk = -z - ls - 2.0 * F.softplus(-z)
    lp_y = torch.logsumexp(torch.log_softmax(a, -1) + lpk, -1)
    return lp_y - torch.log(u) - torch.log1p(-u) - math.log(model.s_hi - model.s_lo)


def cc_lepton_token(tbl: Any, target_token: int | None = None) -> int:
    """Resolve the charged-lepton token index for P(CC) prefix enumeration."""
    if target_token is not None:
        return int(target_token)
    if getattr(tbl, "cc_token", None) is not None:
        return int(tbl.cc_token)
    cls = (tbl.pdg.cpu() == MU_PDG).nonzero().flatten()
    assert len(cls) == 1
    tok = int(tbl.tok_of_class.cpu()[int(cls[0])])
    assert tok >= 0
    return tok


def _enumerate_p_cc(
    model: Any,
    init: dict[str, Any],
    *,
    prune: float = 1e-7,
    beam: int = 64,
    max_paths: int = 400000,
    target_token: int | None = None,
    keep_grad: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact prefix-sum enumeration of P(CC lepton in multiset | s, z')."""
    tbl = model.tables()
    dev = torch.device(tbl.dev)
    mu_tok = cc_lepton_token(tbl, target_token)
    s_max = int(model.s_max)
    ntok = int(model.ntok)
    init_d = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in init.items()}

    cls_i, m, x0 = model.initial(init_d)
    b_size = int(len(cls_i))
    s_vec = init_d["s"].double()
    w_vec = init_d["W"].double() if "W" in init_d else s_vec.sqrt()
    e_vec = tbl.energy(w_vec)
    zc = _resolve_sample_zc(model, init_d, dev)
    prefix, cf = model.embed_prefix(cls_i, s_vec, m, zc=zc)

    rid = torch.arange(b_size, device=dev)
    x_cur = x0.clone()
    m_cur = torch.zeros(b_size, dtype=torch.float64, device=dev)
    jl = torch.zeros(b_size, dtype=torch.long, device=dev)
    sl = torch.full((b_size,), s_max, dtype=torch.long, device=dev)
    lp = torch.zeros(b_size, dtype=torch.float64, device=dev)
    x_tok = torch.full((b_size, s_max + 2), ntok, dtype=torch.long, device=dev)
    feats = torch.zeros(b_size, s_max + 2, 8, device=dev)
    bound = torch.zeros(b_size, dtype=torch.float64, device=dev)
    t_r, t_x, t_n, t_l = [], [], [], []

    for t in range(s_max):
        if not len(rid):
            break
        if len(rid) > max_paths:
            raise AssertionError(f"P(CC) enumeration: {len(rid)} live prefixes")
        with torch.no_grad():
            al, lcs = tbl.masks(jl, sl, x_cur, m_cur, w_vec[rid], e_vec[rid])
            feats[:, t] = model.state_features(x_cur, sl, m_cur, w_vec[rid], lcs, x0[rid])
        h = model.forward(prefix[rid], cf[rid], x_tok[:, :t], feats)
        lg = model.head(h[:, 2 + t]).float().masked_fill(~al, float("-inf"))
        lsm = torch.log_softmax(lg, -1).double()
        hit = al[:, mu_tok].nonzero().flatten()
        if len(hit):
            t_r.append(rid[hit])
            t_l.append(lp[hit] + lsm[hit, mu_tok])
            t_n.append(torch.full((len(hit),), t + 1, device=dev))
            if not keep_grad:
                xt = x_tok[hit, :s_max].clone()
                xt[:, t] = mu_tok
                xt[:, t + 1 :] = -1
                t_x.append(xt)
        pi, tk = al[:, :mu_tok].nonzero(as_tuple=True)
        nlp = lp[pi] + lsm[pi, tk]
        nd = nlp.detach()
        keep = nd >= math.log(prune)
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
        pi, tk, nlp = pi[keep], tk[keep], nlp[keep]
        rid, lp = rid[pi], nlp
        x_cur = x_cur[pi] - tbl.qtok[tk]
        m_cur = m_cur[pi] + tbl.mtok[tk]
        jl, sl = tk, sl[pi] - 1
        x_tok = x_tok[pi].clone()
        x_tok[:, t] = tk
        feats = feats[pi].clone()

    if len(rid):
        bound.index_add_(0, rid, lp.detach().exp())
    if not t_r:
        empty_i = torch.empty(0, dtype=torch.long, device=dev)
        empty_f = torch.empty(0, dtype=torch.float64, device=dev)
        res_empty: dict[str, torch.Tensor] = dict(
            logP=torch.full((b_size,), -math.inf, dtype=torch.float64, device=dev),
            bound=bound,
            rid=empty_i,
            n=empty_i,
            l=empty_f,
        )
        if not keep_grad:
            res_empty["lists"] = torch.empty((0, s_max), dtype=torch.long, device=dev)
        return res_empty
    r_ = torch.cat(t_r)
    l_ = torch.cat(t_l)
    with torch.no_grad():
        mx = torch.full((b_size,), -math.inf, dtype=torch.float64, device=dev).scatter_reduce(0, r_, l_.detach(), "amax")
        mx0 = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
    acc = torch.zeros(b_size, dtype=torch.float64, device=dev).index_add(0, r_, (l_ - mx0[r_]).exp())
    res: dict[str, torch.Tensor] = dict(logP=torch.log(acc) + mx0, bound=bound, rid=r_, n=torch.cat(t_n), l=l_.detach())
    if not keep_grad:
        res["lists"] = torch.cat(t_x)
    return res


@torch.no_grad()
def p_cc(
    model: Any,
    init: dict[str, Any],
    *,
    prune: float = 1e-7,
    beam: int = 64,
    max_paths: int = 400000,
    target_token: int | None = None,
) -> dict[str, torch.Tensor]:
    """No-grad exact prefix enumeration of P(CC | s, z')."""
    return _enumerate_p_cc(model, init, prune=prune, beam=beam, max_paths=max_paths, target_token=target_token, keep_grad=False)


def p_cc_grad(
    model: Any,
    init: dict[str, Any],
    *,
    prune: float = 1e-7,
    beam: int = 64,
    max_paths: int = 400000,
    target_token: int | None = None,
) -> dict[str, torch.Tensor]:
    """Differentiable exact prefix enumeration of P(CC | s, z') with one-pass autograd."""
    return _enumerate_p_cc(model, init, prune=prune, beam=beam, max_paths=max_paths, target_token=target_token, keep_grad=True)


__all__ = [
    "MU_PDG",
    "assert_canonical_closure_slot",
    "canonicalize_closure_slot",
    "cc_lepton_token",
    "closure_rank_table",
    "p_cc",
    "p_cc_grad",
    "sample_composition_kv",
]
