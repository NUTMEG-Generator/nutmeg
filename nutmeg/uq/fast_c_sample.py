"""Exact KV-cached, active-row-compacted C sampler for TopoModel76 + ZTopo + exact_topology91."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _tr_layer_step(layer, x: torch.Tensor, kv: tuple[torch.Tensor, torch.Tensor] | None, *, is_causal: bool):
    """Exact pre-norm nn.TransformerEncoderLayer forward with causal KV-cache (eval/no_grad mode).

    Calls layer.linear1, layer.linear2, and layer.self_attn.out_proj as modules so even
    unmerged LoRA forward hooks fire identically.
    """
    attn = layer.self_attn
    B, T, d = x.shape
    H = attn.num_heads
    dh = d // H

    h1 = layer.norm1(x)
    qkv = F.linear(h1, attn.in_proj_weight, attn.in_proj_bias)
    q, k, v = qkv.view(B, T, 3, H, dh).unbind(2)
    q = q.transpose(1, 2)
    k = k.transpose(1, 2)
    v = v.transpose(1, 2)
    if kv is not None:
        k = torch.cat((kv[0], k), dim=2)
        v = torch.cat((kv[1], v), dim=2)
    a = F.scaled_dot_product_attention(q, k, v, is_causal=(is_causal and kv is None and T > 1))
    a_out = attn.out_proj(a.transpose(1, 2).reshape(B, T, d))
    x = x + a_out
    x = x + layer.linear2(layer.activation(layer.linear1(layer.norm2(x))))
    return x, (k, v)


def _tr_cached_forward(tr, norm, x: torch.Tensor, caches: list | None):
    new_caches = []
    if caches is None:
        for layer in tr.layers:
            x, kv = _tr_layer_step(layer, x, None, is_causal=True)
            new_caches.append(kv)
    else:
        for layer, kv_prev in zip(tr.layers, caches):
            x, kv = _tr_layer_step(layer, x, kv_prev, is_causal=True)
            new_caches.append(kv)
    return norm(x), new_caches


def _compact_caches(caches: list, keep_idx: torch.Tensor) -> list:
    return [(k.index_select(0, keep_idx), v.index_select(0, keep_idx)) for k, v in caches]


def install_fast_c_sample(ctx):
    """Install exact KV-cached, active-row-compacted C sampler on ctx.c."""
    import lb67
    import topo76
    from night_draws.exact_topology import _row_encoder

    c = ctx.c
    layers = c.tr.layers
    if not all(getattr(ly, "norm_first", False) and ly.self_attn._qkv_same_embed_dim for ly in layers):
        raise RuntimeError("fast_c_sample requires pre-norm TransformerEncoderLayers with fused QKV")

    # M1's ZTopo overrides forward() to add zc on token positions 3..; M2's ZTopoM2 only adds zc in embed_prefix().
    zc_on_tokens = type(c).forward is not topo76.TopoModel76.forward
    orig_sample = c.__dict__.get("sample", None)

    @torch.no_grad()
    def fast_sample_inner(init, generator=None, free_s=False):
        LB = c.tables()
        dev = LB.dev
        init = {k: v.to(dev) for k, v in init.items()}
        cls_i, m, X0 = c.initial(init)
        B = len(cls_i)
        zc = c.__dict__.get("_zp_now")
        pos_weight = c.pos.weight
        role0 = c.role.weight[0]
        role1 = c.role.weight[1]
        eos_emb = c.eos.weight[0]

        if free_s:
            e = c.cls(cls_i) + role0
            h0, _ = _tr_cached_forward(c.tr, c.norm, e + pos_weight[None, :2], None)
            s = c.s_sample(h0[:, 1], generator)
        else:
            s = init["s"].double()

        original_s = s
        prepare = _row_encoder(c)
        if free_s:
            if prepare is None:
                raise ValueError("Free-s exact C76 requires its fact67 encoded-row adapter")
            init = prepare(original_s)
            cls_i, m, X0 = c.initial(init)
            s = init["s"].double()
        W = init["W"].double()
        E = LB.energy(W)

        prefix, cf = c.embed_prefix(cls_i, s, m)
        cond_cf = c.cond(cf)

        alive = torch.arange(B, device=dev, dtype=torch.long)
        X_a = X0.clone()
        X0_a = X0
        M_a = torch.zeros(B, dtype=torch.float64, device=dev)
        W_a = W
        E_a = E
        jl_a = torch.zeros(B, dtype=torch.long, device=dev)
        sl_a = torch.full((B,), lb67.S_MAX, dtype=torch.long, device=dev)
        cond_a = cond_cf
        zc_a = zc.to(prefix.dtype) if (zc is not None and zc_on_tokens) else None

        done = torch.zeros(B, dtype=torch.bool, device=dev)
        dead = torch.zeros(B, dtype=torch.bool, device=dev)
        n_out = torch.zeros(B, dtype=torch.long, device=dev)
        lists = torch.full((B, lb67.S_MAX), -1, dtype=torch.long, device=dev)
        lq = torch.zeros(B, dtype=torch.float64, device=dev)
        X_fin = X0.clone()
        M_fin = torch.zeros(B, dtype=torch.float64, device=dev)
        h_mode = torch.zeros(B, prefix.shape[2], dtype=prefix.dtype, device=dev)
        lps = None
        caches = None
        prev_y_a = None

        for t in range(lb67.S_MAX + 1):
            n_act = int(alive.numel())
            if n_act == 0:
                break
            al, lcs = LB.masks(jl_a, sl_a, X_a, M_a, W_a, E_a)
            feat_t = c.state_features(X_a, sl_a, M_a, W_a, lcs, X0_a)
            feat_proj = c.feat(feat_t)

            if t == 0:
                x_in = prefix + pos_weight[None, :3]
                x_in[:, 2] = x_in[:, 2] + cond_a + feat_proj
                h_out, caches = _tr_cached_forward(c.tr, c.norm, x_in, None)
                lps, _ = c.s_logpdf(h_out[:, 1], s)
                h_step = h_out[:, 2]
            else:
                cl = LB.part.to(dev)[prev_y_a]
                et = c.cls(cl) + role1
                x_step = et + pos_weight[2 + t] + cond_a + feat_proj
                if zc_a is not None:
                    x_step = x_step + zc_a
                h_out, caches = _tr_cached_forward(c.tr, c.norm, x_step[:, None, :], caches)
                h_step = h_out[:, 0]

            lg = c.head(h_step).float().masked_fill(~al, float("-inf"))
            has_any = al.any(1)
            nd = ~has_any
            pr = torch.softmax(torch.where(has_any[:, None], lg, torch.zeros_like(lg)), -1)
            y = torch.multinomial(pr, 1, generator=generator)[:, 0]
            y = torch.where(~nd, y, torch.full_like(y, lb67.EOS))

            step_lp = torch.where(
                ~nd,
                torch.log_softmax(lg, -1).gather(1, y[:, None])[:, 0].double(),
                torch.zeros(n_act, dtype=torch.float64, device=dev),
            )
            lq.index_add_(0, alive, step_lp)
            if bool(nd.any()):
                dead[alive[nd]] = True

            fin = y == lb67.EOS
            go = ~fin

            if bool(fin.any()):
                fin_local = fin.nonzero().flatten()
                fin_orig = alive[fin_local]
                done[fin_orig] = True
                X_fin[fin_orig] = X_a[fin_local]
                M_fin[fin_orig] = M_a[fin_local]
                x_eos = (
                    eos_emb[None, :]
                    + role1
                    + pos_weight[3 + t]
                    + cond_a[fin_local]
                    + feat_proj[fin_local]
                )
                if zc_a is not None:
                    x_eos = x_eos + zc_a[fin_local]
                fin_caches = _compact_caches(caches, fin_local)
                h_eos_out, _ = _tr_cached_forward(c.tr, c.norm, x_eos[:, None, :], fin_caches)
                h_mode[fin_orig] = h_eos_out[:, 0]

            if not bool(go.any()):
                alive = alive[:0]
                break

            go_local = go.nonzero().flatten()
            go_orig = alive[go_local]
            yc = y[go_local]
            lists[go_orig, t] = yc
            n_out[go_orig] = t + 1

            alive = go_orig
            X_a = X_a[go_local] - LB.qtok[yc]
            X0_a = X0_a[go_local]
            M_a = M_a[go_local] + LB.mtok[yc]
            W_a = W_a[go_local]
            E_a = E_a[go_local]
            jl_a = yc
            sl_a = sl_a[go_local] - 1
            cond_a = cond_a[go_local]
            if zc_a is not None:
                zc_a = zc_a[go_local]
            caches = _compact_caches(caches, go_local)
            prev_y_a = yc

        dead |= ~done
        if int(alive.numel()):
            X_fin[alive] = X_a
            M_fin[alive] = M_a

        ar = torch.arange(B, device=dev)
        mm = LB.mode_masks(X_fin, M_fin, W, E)
        ml = c.mode_head(h_mode).float().masked_fill(~mm, float("-inf"))
        has_mm = mm.any(1)
        dead |= ~has_mm
        pm = torch.softmax(torch.where(has_mm[:, None], ml, torch.zeros_like(ml)), -1)
        mode = torch.multinomial(pm, 1, generator=generator)[:, 0]
        lq = lq + torch.where(
            has_mm,
            torch.log_softmax(ml, -1).gather(1, mode[:, None])[:, 0].double(),
            torch.zeros_like(lq),
        )
        rem = LB.remnant(X_fin)
        dead |= rem < 0
        classes = torch.full((B, lb67.S_MAX + 1), -1, dtype=torch.long, device=dev)
        live = torch.arange(lb67.S_MAX, device=dev)[None] < n_out[:, None]
        classes[:, : lb67.S_MAX] = torch.where(live, LB.part[lists.clamp_min(0)], torch.full_like(lists, -1))
        out = dict(mode=mode, dead=dead, tokens=lists, X=X_fin, M=M_fin, lq=lq, s=original_s, W=W, lq_s=lps)
        if LB.free:
            out.update(classes=classes, n=n_out)
            return out
        classes[ar, n_out] = rem
        out.update(classes=classes, n=n_out + 1)
        return out

    def fast_sample_zp(init, *a, **kw):
        if getattr(c, "zp", False):
            return c._zp_call(init, lambda: fast_sample_inner(init, *a, **kw), scoring=False)
        return fast_sample_inner(init, *a, **kw)

    c.__dict__["sample"] = fast_sample_zp

    def restore():
        if orig_sample is None:
            c.__dict__.pop("sample", None)
        else:
            c.__dict__["sample"] = orig_sample

    return restore
