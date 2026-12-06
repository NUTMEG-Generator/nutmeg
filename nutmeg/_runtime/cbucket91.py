"""Keep the native strict C76 loss and shorten its causal transformer inputs."""
from contextvars import ContextVar
from functools import wraps
from types import MethodType

import torch
from torch.nn import functional as F


def install(model, short_max=12):
    """Bucket rows only inside native teacher forcing on this C76 instance."""
    from night_draws import exact_topology
    import lb67
    import topo76

    if not isinstance(model, topo76.TopoModel76):
        raise TypeError("C76 length bucketing expects the native C76 model")
    exact_topology.validate(getattr(model, "exact_topology91", None))
    if ("nll_rows" in model.__dict__ or "forward" in model.__dict__
            or not 0 <= short_max < lb67.S_MAX):
        raise ValueError("Conflicting C76 length bucketing installation")
    if any((isinstance(layer, torch.nn.Dropout) and layer.p)
           or (isinstance(layer, torch.nn.MultiheadAttention) and layer.dropout)
           for layer in model.modules()):
        raise ValueError("C76 length bucketing requires zero dropout")
    active = ContextVar("c76_bucket_nll_rows", default=False)
    original_rows = model.nll_rows
    original_forward = model.forward
    short_tokens = short_max + 1  # particle inputs followed by EOS

    @wraps(original_rows)
    def nll_rows(self, rows):
        token = active.set(True)
        try:
            return original_rows(rows)
        finally:
            active.reset(token)

    @wraps(original_forward)
    def forward(self, prefix, cf, x_tok, feats):
        tokens = x_tok.size(1)
        if not active.get() or tokens <= short_tokens or x_tok.size(0) == 0:
            return original_forward(prefix, cf, x_tok, feats)
        # At input slot short_max the short rows already carry EOS. Every live
        # short-row hidden state, including the one predicting remnant mode,
        # depends only on these inputs under the native causal attention mask.
        long = x_tok[:, short_max] < lb67.NTOK
        short_count = int((~long).sum())
        if short_count == 0:
            return original_forward(prefix, cf, x_tok, feats)
        # Native C76 uses the batch's actual maximum, so a widened all-short
        # input is possible only through a separately supplied forward shape.
        pad = (0, 0, 0, tokens - short_tokens)
        if short_count == x_tok.size(0):
            short = original_forward(prefix, cf, x_tok[:, :short_tokens], feats[:, :short_tokens + 1])
            return F.pad(short, pad)

        order = long.to(torch.int32).argsort(stable=True)
        short_idx, long_idx = order.split((short_count, len(order) - short_count))
        sh = original_forward(prefix[short_idx], cf[short_idx], x_tok[short_idx, :short_tokens],
                              feats[short_idx, :short_tokens + 1])
        lh = original_forward(prefix[long_idx], cf[long_idx], x_tok[long_idx], feats[long_idx])
        # Native logits for these padded positions are masked before reduction.
        # Retain the native hidden shape and original row order at the handoff.
        hidden = torch.cat((F.pad(sh, pad), lh))
        return torch.empty_like(hidden).index_copy_(0, order, hidden)

    model.nll_rows = MethodType(nll_rows, model)
    model.forward = MethodType(forward, model)
