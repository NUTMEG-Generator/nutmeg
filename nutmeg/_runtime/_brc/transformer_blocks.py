from __future__ import annotations

import torch.nn as nn


def make_encoder(d_model: int, n_heads: int, ff_dim: int, layers: int, dropout: float) -> nn.TransformerEncoder:
    layer = nn.TransformerEncoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=ff_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerEncoder(layer, num_layers=layers)


def make_decoder(d_model: int, n_heads: int, ff_dim: int, layers: int, dropout: float) -> nn.TransformerDecoder:
    layer = nn.TransformerDecoderLayer(
        d_model=d_model,
        nhead=n_heads,
        dim_feedforward=ff_dim,
        dropout=dropout,
        activation="gelu",
        batch_first=True,
        norm_first=True,
    )
    return nn.TransformerDecoder(layer, num_layers=layers)


def token_mlp(input_dim: int, d_model: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, d_model),
        nn.GELU(),
        nn.LayerNorm(d_model),
        nn.Linear(d_model, d_model),
    )


def hidden_mlp(input_dim: int, d_model: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, d_model),
        nn.GELU(),
        nn.LayerNorm(d_model),
        nn.Linear(d_model, d_model),
        nn.GELU(),
    )
