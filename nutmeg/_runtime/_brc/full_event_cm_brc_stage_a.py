"""Test 23 (2026-10-26): generalised invariants-first Stage A for the ``brc_trans`` chart ("brc_mol").

Stage A is autoregressive over the first K cascade splits. Per split i (packed / chart order) it generates the block
pair (z_i, c_i), then split i+1, conditioned on the previous splits:
  z_i  the split's recoil-mass coordinate (radial[:, i]; at i = n-2 the variable dependent's mass coordinate; at a pair
       node s: the node-mass logit, and at s+1 the node recoil's coordinate)
  c_i  the polar coordinate in the linear-in-t form c = log Y + 2u + Y sigmoid(2u), Y = 4 |k*| p_i* / LAMBDA_T
       (Test 21 'tlin': log-resolving forward edge, linear in t = (k - p_i)^2 in the bulk); Y depends only on earlier
       block values and z_i (block_scalars). At a pair node's two splits c is the plain Mercator u.
Everything else (azimuths, and the splits >= K) is Stage B: the joint BRC field with Stage-A coordinates held (zero
target and prediction in training; inactive in the integrator).
Model: P2a's conditioning (frozen upstream slot identities, oracle modes, packed ranks, cross-attention to the frozen
context memory, (log E, log W)) as per-slot tokens; a split embedding and a node-role embedding; teacher-forced
previous-split features and boost-free frame scalars (log kappa_i, log E_k*, log M_i) into a GRU over splits; MoL heads
(K components): z_i ~ MoL(g_i), c_i ~ MoL(g_i, Fourier(z_i), log Y_i, node role). Exact NLL. Optional pair-node channel
head (classifier over eligible slot pairs + 'no node'; cross-entropy on the rule's truth channel)."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn

from . import full_event_cm_brc as brc
from .full_event_cm_invariants_first import _mlp, fourier, mol_log_prob, mol_sample, mol_split
from .transformer_blocks import make_decoder

KEYS = ("radial", "mass_coordinate", "mercator_u")


def brc_kmag(beam_lab: Tensor, P_lab: Tensor, W: Tensor) -> Tensor:
    """|k| of a massless projectile in the CM: k.P / W (Lorentz invariant)."""
    kP = beam_lab[:, 0].double() * P_lab[:, 0].double() - (beam_lab[:, 1:].double() * P_lab[:, 1:].double()).sum(-1)
    return kP / W.double()


def given_masks(masks: dict, K: int) -> dict:
    slot = masks["slot_mask"]
    B, M = slot.shape
    n = slot.sum(1)
    idx = torch.arange(M, device=slot.device)[None]
    rm = masks["radial_mask"]
    radial = rm & (torch.arange(rm.shape[1], device=slot.device)[None] < K)
    mass = masks["mass_mask"] & (idx == (n - 1)[:, None]) & ((n - 2) < K)[:, None]
    u = masks["direction_mask"] & (idx < K)
    return dict(radial=radial, mass_coordinate=mass, mercator_u=u)


def present_steps(given: dict) -> Tensor:
    """[B, M, 2] bool per split: (z present, u present)."""
    B, M = given["mercator_u"].shape
    zp = given["mass_coordinate"].clone()
    # the dependent's coordinate sits at split n-2 (one before the dependent slot)
    zp = torch.cat((zp[:, 1:], torch.zeros_like(zp[:, :1])), 1)
    if given["radial"].shape[1]:
        zp[:, :given["radial"].shape[1]] |= given["radial"]
    return torch.stack((zp, given["mercator_u"]), -1)


def node_roles(B, M, s_pair, device):
    r = torch.zeros(B, M, dtype=torch.long, device=device)
    if s_pair is None:
        return r
    idx = torch.arange(M, device=device)[None]
    r = torch.where((idx == s_pair[:, None]) & (s_pair >= 0)[:, None], torch.ones_like(r), r)
    r = torch.where((idx == (s_pair + 1)[:, None]) & (s_pair >= 0)[:, None], torch.full_like(r, 2), r)
    return r


class BRCEncoder(nn.Module):
    """Per-slot tokens of a small transformer decoder over the packed slots, cross-attending to the context memory."""

    def __init__(self, context_width, capacity, n_modes, *, width=64, heads=4, layers=1, scalars=2):
        super().__init__()
        self.identity_proj = nn.Linear(context_width, width)
        self.memory_proj = nn.Linear(context_width, width)
        self.rank = nn.Embedding(capacity, width)
        self.mode = nn.Embedding(n_modes, width)
        self.dependent_role = nn.Parameter(torch.zeros(width))
        self.scalar = nn.Sequential(nn.Linear(scalars, width), nn.SiLU(), nn.Linear(width, width))
        self.decoder = make_decoder(width, heads, 4 * width, layers, 0.0)
        self.norm = nn.LayerNorm(width)

    def forward(self, identity, modes, slot, memory, memory_mask, scalars):
        B, M = modes.shape
        count = slot.sum(1)
        dep = torch.arange(M, device=modes.device)[None] == (count - 1)[:, None]
        rank = self.rank(torch.arange(M, device=modes.device))[None].expand(B, -1, -1)
        role = torch.where(dep[..., None], self.dependent_role[None, None], rank)
        s = self.scalar(scalars.to(identity))
        query = self.identity_proj(identity) + role + self.mode(modes) + s[:, None]
        h = self.decoder(query, self.memory_proj(memory), tgt_key_padding_mask=~slot,
                         memory_key_padding_mask=~memory_mask)
        return self.norm(h), s


class StageABRC(nn.Module):
    kind = "brc_mol"

    def __init__(self, context_width, capacity, n_modes, *, K=64, components=64, width=64, hidden=512, gru=128,
                 encoder_layers=1, loc=(0.0, 0.0), scale=(1.0, 1.0), channel=False):
        super().__init__()
        self.K_steps = int(K)
        self.components = components
        self.register_buffer("loc", torch.tensor(loc, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.encoder = BRCEncoder(context_width, capacity, n_modes, width=width, layers=encoder_layers)
        self.step = nn.Embedding(capacity, width)
        self.role = nn.Embedding(3, width)
        F = 1 + 2 * 6
        self.n_prev = 4
        self.n_frame = 3
        self.gru = nn.GRU(3 * width + self.n_prev + self.n_frame, gru, batch_first=True)
        self.head_z = _mlp(gru, hidden, 3 * components)
        self.head_c = _mlp(gru + F + 2, hidden, 3 * components)
        for head in (self.head_z, self.head_c):
            last = head[-1]
            with torch.no_grad():
                last.weight.mul_(0.01)
                last.bias.zero_()
                last.bias[components:2 * components] = torch.linspace(-3.0, 3.0, components)
                last.bias[2 * components:] = math.log(0.3)
        self.channel = None
        if channel:
            self.channel = nn.ModuleDict(dict(pair=_mlp(3 * width + width, 128, 1), none=_mlp(2 * width, 128, 1)))

    # ---------------------------------------------------------------------------------------------- features
    def _standardize(self, z, c):
        return (z - self.loc[0]) / self.scale[0], (c - self.loc[1]) / self.scale[1]

    def _frame_features(self, sc):
        return torch.stack((torch.log(sc["kappa"].clamp_min(1e-9)), torch.log(sc["Ek"].clamp_min(1e-9)),
                            torch.log(sc["M"].clamp_min(1e-9))), -1).float()

    def _inputs(self, tokens, s, roles, zs, cs, present, frame):
        B, M, _ = tokens.shape
        prev = torch.stack((zs, cs, present[..., 0].to(zs), present[..., 1].to(zs)), -1)
        prev = torch.cat((torch.zeros_like(prev[:, :1]), prev[:, :-1]), 1)          # previous split's values
        step = self.step(torch.arange(M, device=tokens.device))[None].expand(B, -1, -1)
        return torch.cat((tokens + self.role(roles), step, s[:, None].expand(-1, M, -1), prev, frame), -1)

    def _c_input(self, g, zs, logY, roles):
        return torch.cat((g, fourier(zs), logY[..., None].to(g), (roles > 0).to(g)[..., None]), -1)

    # ---------------------------------------------------------------------------------------------- training
    def nll(self, tokens, s, roles, z, c, present, frame, logY):
        """Per-row NLL (raw units of (z, c)) and per-split parts [B, M, 2]."""
        zs, cs = self._standardize(z.float(), c.float())
        x = self._inputs(tokens, s, roles, zs, cs, present, frame)
        g, _ = self.gru(x)
        K = self.components
        lz = mol_log_prob(zs, *mol_split(self.head_z(g), K))
        lc = mol_log_prob(cs, *mol_split(self.head_c(self._c_input(g, zs, logY, roles)), K))
        parts = -torch.stack((lz - torch.log(self.scale[0]), lc - torch.log(self.scale[1])), -1)
        parts = parts.masked_fill(~present, 0)
        return parts.sum((1, 2)), parts

    def channel_logits(self, tokens, s, eligible):
        """eligible [B, M, M] bool (a < c); returns logits [B, M*M + 1] (last = no node)."""
        B, M, w = tokens.shape
        a = tokens[:, :, None].expand(B, M, M, w)
        b = tokens[:, None].expand(B, M, M, w)
        feat = torch.cat((a, b, a * b, s[:, None, None].expand(B, M, M, w)), -1)
        pair = self.channel["pair"](feat)[..., 0].masked_fill(~eligible, -1e9)
        none = self.channel["none"](torch.cat((tokens.mean(1), s), -1))
        return torch.cat((pair.reshape(B, M * M), none), -1)

    # ---------------------------------------------------------------------------------------------- sampling
    @torch.no_grad()
    def sample(self, tokens, s, roles, present, chart, generator=None):
        """Sequential draw of the block over the first K splits. chart: dict with fixed_mass, mass_lower, variable,
        reference, slot_mask, W, kmag, s_pair (block_scalars inputs). Returns (z [B,M], u [B,M]) raw, zero if absent."""
        B, M, _ = tokens.shape
        dev = tokens.device
        z = torch.zeros(B, M, dtype=torch.float64, device=dev)
        u = torch.zeros(B, M, dtype=torch.float64, device=dev)
        c = torch.zeros(B, M, dtype=torch.float64, device=dev)
        hidden = None
        K = self.components
        steps = min(self.K_steps, M)
        last_present = int(present.any(-1).any(0).nonzero().max()) + 1 if bool(present.any()) else 0
        steps = min(steps, last_present)
        zs_all = torch.zeros(B, M, device=dev); cs_all = torch.zeros(B, M, device=dev)
        for i in range(steps):
            sc = brc.block_scalars(z, u, chart["fixed_mass"], chart["mass_lower"], chart["variable"], chart["reference"],
                                   chart["slot_mask"], chart["W"], chart["kmag"], chart.get("s_pair"), upto=i + 1)
            frame = self._frame_features(sc)
            x = self._inputs(tokens, s, roles, zs_all, cs_all, present, frame)[:, i:i + 1]
            g, hidden = self.gru(x, hidden)
            g = g[:, 0]
            zi = mol_sample(*mol_split(self.head_z(g), K), generator=generator)
            zi = zi.masked_fill(~present[:, i, 0], 0)
            zs_all[:, i] = zi
            z[:, i] = torch.where(present[:, i, 0], zi.double() * self.scale[0].double() + self.loc[0].double(), z[:, i])
            sc = brc.block_scalars(z, u, chart["fixed_mass"], chart["mass_lower"], chart["variable"], chart["reference"],
                                   chart["slot_mask"], chart["W"], chart["kmag"], chart.get("s_pair"), upto=i + 1)
            logY = torch.log(sc["Y"][:, i].clamp_min(1e-300))
            ci = mol_sample(*mol_split(self.head_c(self._c_input(g, zi, logY, roles[:, i])), K), generator=generator)
            ci = ci.masked_fill(~present[:, i, 1], 0)
            cs_all[:, i] = ci
            craw = ci.double() * self.scale[1].double() + self.loc[1].double()
            ui = torch.where(roles[:, i] > 0, craw, brc.u_from_tlin(craw, sc["Y"][:, i].clamp_min(1e-300)))
            u[:, i] = torch.where(present[:, i, 1], ui, u[:, i])
            c[:, i] = torch.where(present[:, i, 1], craw, c[:, i])
        return z, u, c


def block_targets(target, given, reference, kmag, s_pair=None):
    """Truth block (z, u, c) per split and frame features (teacher forcing). float64."""
    from .full_event_cm_angular_chart import mercator_from_direction
    slot = target["slot_mask"]
    B, M = slot.shape
    n = slot.sum(1)
    rows = torch.arange(B, device=slot.device)
    dep = (n - 1).clamp_min(0)
    var_dep = target["variable"].bool()[rows, dep] & slot[rows, dep] & (n > 1)
    z = brc.steps_from_state(target["radial"].double(), target["mass_coordinate"].double(), slot, var_dep)
    north = torch.zeros_like(target["direction"]).double(); north[..., 2] = 1
    d = torch.where(target["direction_mask"][..., None], target["direction"].double(), north)
    u = mercator_from_direction(d)[0].masked_fill(~target["direction_mask"], 0)
    sc = brc.block_scalars(z, u, target["fixed_mass"], target["mass_lower"], target["variable"], reference, slot,
                           target["W"], kmag, s_pair)
    roles = node_roles(B, M, s_pair, slot.device)
    Y = sc["Y"].clamp_min(1e-300)
    c = torch.where(roles > 0, u, brc.tlin_from_u(u, Y))
    present = present_steps(given)
    return dict(z=z.masked_fill(~present[..., 0], 0), u=u, c=c.masked_fill(~present[..., 1], 0), scalars=sc,
                roles=roles, present=present, logY=torch.log(Y).float())


def scatter_block(state, z, u, given, slot_mask):
    """Write a Stage-A block (z per split, Mercator u per split) into the chart state (out of place)."""
    out = dict(state)
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    rows = torch.arange(B, device=slot_mask.device)
    if state["radial"].shape[1]:
        R = state["radial"].shape[1]
        out["radial"] = torch.where(given["radial"], z[:, :R].to(state["radial"]), state["radial"])
    mc = state["mass_coordinate"]
    zl = z[rows, (n - 2).clamp_min(0)].to(mc)
    out["mass_coordinate"] = torch.where(given["mass_coordinate"], zl[:, None].expand_as(mc), mc)
    out["mercator_u"] = torch.where(given["mercator_u"], u.to(state["mercator_u"]), state["mercator_u"])
    return out
