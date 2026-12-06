"""Test 20 (P2a, 2026-10-25): invariants-first block for the ``peel_abs_trans`` full-event field.

Stage A generates the leading split's invariant-carrying pair, Stage B (the existing peel_abs joint field) the rest.

Leading split. The packed slots are in descending CM-momentum rank and the dependent (remnant) is last. The first
peel takes R_0 = (W, 0) (the CM system at rest) to packed slot 0 (the rank-1 slot, whatever its species) plus R_1.
Its magnitude coordinate is the anchored window coordinate of M_R1 (``radial[:, 0]``; for a two-slot row with a
variable dependent the same anchored coordinate lives in ``mass_coordinate[:, 1]``) and its polar coordinate is the
Mercator u of slot 0 (absolute CM direction w.r.t. the beam). R_0 is at rest, so (magnitude, u_1) is always jointly
feasible; the azimuth phi_1 is irrelevant to feasibility and stays with Stage B. When slot 0 is the lepton, the
lepton-kinematic W is a function of (magnitude, u_1) alone.

Given coordinates. Stage B treats the Stage-A pair as given: in training it sits at its data value at every t
(zero velocity target, zero prediction, so it adds nothing to the FM loss; other coordinates keep their joint-arm
weights) and the Q2/W2 velocity auxiliaries are restricted to Stage-B coordinates (radial_0 / variable-dependent
coordinate zeroed, the slot-0 direction covector projected onto e_phi); in sampling it keeps its Stage-A value
(``projected_rk4`` per-key active masks). The field still sees it as an input.

Stage A conditioning (generic; no species logic): the same context the field sees -- the frozen upstream identity
vectors of the packed slots (species, role, support projection), the oracle mass modes and packed ranks (own
embeddings), cross-attention to the frozen upstream context memory -- plus the scalars (log E_beam, log W). A small
pre-norm transformer decoder (width 128, 2 layers, 4 heads) reads out the rank-1 slot token as h.

Variants:
  ``mol``    autoregressive 1D densities: magnitude ~ MoL(h) (K logistic components), then u_1 | magnitude ~
             MoL(h, magnitude features) with the magnitude fed back raw plus sin/cos at 6 octave frequencies.
             Objective: exact NLL.
  ``flow2d`` a 2D conditional flow-matching field over (magnitude, u_1) (MLP on [x, Fourier(x), time features, h]);
             own linear-path FM loss; sampled with projected RK4 (adaptive by default).
Both work in standardized coordinates (fixed training-row loc/scale buffers); NLLs are reported in raw units.

Electron Q2_min (design note, not implemented). With a selection particle in slot 0 the feasible u_1 interval at
fixed magnitude is [u_lo(S, magnitude), u_hi] (the Test 13 interval chart). The MoL route handles it exactly:
p(u | magnitude, h) restricted to the interval is the MoL density divided by its mass
F(u_hi) - F(u_lo), F = sum_k pi_k sigmoid((u - mu_k)/s_k) (closed form), the NLL uses that truncated density, and
sampling inverts the truncated CDF (draw U in (F(u_lo), F(u_hi)), solve sum_k pi_k sigmoid(.) = U by bisection, or
truncate per component: pick k with weights pi_k (F_k(u_hi) - F_k(u_lo)), then sample component k by inverse logistic
CDF restricted to its interval -- exact and vectorized). The interval endpoints come from S and the magnitude only,
so they are computed after the magnitude draw, before u_1; nothing changes for rows whose slot 0 is not the
selection particle. The flow2d variant has no exact truncation; it would need the interval chart for u_1.
"""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .full_event_cm_integrator import projected_rk4
from .transformer_blocks import make_decoder

VARIANTS = ("none", "mol", "flow2d")
GIVEN_KEYS = ("radial", "mass_coordinate", "mercator_u")
FREQUENCIES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)


def scalar_context(energy: Tensor, W: Tensor) -> Tensor:
    """Stage-A scalar conditioning (log E_beam, log W), float32 [B, 2]."""
    return torch.stack((energy.double().clamp_min(1e-6).log(), W.double().clamp_min(1e-6).log()), -1).float()


def given_masks(masks: dict) -> dict:
    """Stage-A ("given") coordinates of the leading split, keyed like the chart state. Generic: packed slot 0."""
    slot = masks["slot_mask"]
    B, M = slot.shape
    n = slot.sum(1)
    index = torch.arange(M, device=slot.device)[None]
    radial_mask = masks["radial_mask"]
    radial = radial_mask & (torch.arange(radial_mask.shape[1], device=slot.device)[None] == 0)
    mass = masks["mass_mask"] & (index == (n - 1)[:, None]) & (n == 2)[:, None]
    u = masks["direction_mask"] & (index == 0)
    return dict(radial=radial, mass_coordinate=mass, mercator_u=u)


def present_flags(given: dict) -> Tensor:
    """[B, 2] bool: (magnitude coordinate present, u_1 present)."""
    magnitude = given["mass_coordinate"].any(1)
    if given["radial"].shape[1]:
        magnitude = magnitude | given["radial"][:, 0]
    return torch.stack((magnitude, given["mercator_u"][:, 0]), -1)


def gather_pair(radial: Tensor, mass_coordinate: Tensor, mercator_u: Tensor, given: dict) -> Tensor:
    """(magnitude, u_1) [B, 2] from chart-state tensors (zeros where absent)."""
    magnitude = (mass_coordinate * given["mass_coordinate"]).sum(1)
    if radial.shape[1]:
        magnitude = torch.where(given["radial"][:, 0], radial[:, 0], magnitude)
    u = torch.where(given["mercator_u"][:, 0], mercator_u[:, 0], torch.zeros_like(mercator_u[:, 0]))
    return torch.stack((magnitude, u), -1)


def scatter_pair(state: dict, pair: Tensor, given: dict) -> dict:
    """Write (magnitude, u_1) into the chart state at the given coordinates (out of place)."""
    out = dict(state)
    radial = state["radial"]
    if radial.shape[1]:
        out["radial"] = torch.where(given["radial"], pair[:, :1].to(radial).expand_as(radial), radial)
    mass = state["mass_coordinate"]
    out["mass_coordinate"] = torch.where(given["mass_coordinate"], pair[:, :1].to(mass).expand_as(mass), mass)
    u = state["mercator_u"]
    out["mercator_u"] = torch.where(given["mercator_u"], pair[:, 1:2].to(u).expand_as(u), u)
    return out


class StageAEncoder(nn.Module):
    """h = rank-1 slot readout of a small transformer decoder over the packed slots, cross-attending to memory."""

    def __init__(self, context_width: int, capacity: int, n_modes: int, *, width=128, heads=4, layers=2, scalars=2,
                 dropout=0.0):
        super().__init__()
        self.identity_proj = nn.Linear(context_width, width)
        self.memory_proj = nn.Linear(context_width, width)
        self.rank = nn.Embedding(capacity, width)
        self.mode = nn.Embedding(n_modes, width)
        self.dependent_role = nn.Parameter(torch.zeros(width))
        self.scalar = nn.Sequential(nn.Linear(scalars, width), nn.SiLU(), nn.Linear(width, width))
        self.decoder = make_decoder(width, heads, 4 * width, layers, float(dropout))
        self.norm = nn.LayerNorm(width)
        self.width = width

    def forward(self, identity, modes, masks, memory, memory_mask, scalars):
        slot = masks["slot_mask"]
        B, M = modes.shape
        count = slot.sum(1)
        dep = torch.arange(M, device=modes.device)[None] == (count - 1)[:, None]
        rank = self.rank(torch.arange(M, device=modes.device))[None].expand(B, -1, -1)
        role = torch.where(dep[..., None], self.dependent_role[None, None], rank)
        s = self.scalar(scalars.to(identity))
        query = self.identity_proj(identity) + role + self.mode(modes) + s[:, None]
        h = self.decoder(query, self.memory_proj(memory), tgt_key_padding_mask=~slot,
                         memory_key_padding_mask=~memory_mask)
        return torch.cat((self.norm(h[:, 0]), s), -1)


def _mlp(inputs: int, hidden: int, outputs: int, layers: int = 2, dropout: float = 0.0) -> nn.Sequential:
    mods, width = [], inputs
    for _ in range(layers):
        mods += [nn.Linear(width, hidden), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout else [])
        width = hidden
    mods.append(nn.Linear(width, outputs))
    return nn.Sequential(*mods)


def fourier(x: Tensor, frequencies=FREQUENCIES) -> Tensor:
    f = x.new_tensor(frequencies)
    a = x[..., None] * f
    return torch.cat((x[..., None], torch.sin(a), torch.cos(a)), -1)  # [..., 1 + 2F]


class _Standardized(nn.Module):
    def __init__(self, loc=(0.0, 0.0), scale=(1.0, 1.0)):
        super().__init__()
        self.register_buffer("loc", torch.tensor(loc, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))

    def standardize(self, x):
        return (x - self.loc.to(x)) / self.scale.to(x)

    def unstandardize(self, z):
        return z * self.scale.to(z) + self.loc.to(z)

    def log_scale(self, present):
        return (self.scale.log().to(torch.float32)[None] * present.float()).sum(1)


def mol_split(raw: Tensor, K: int):
    logits, mu, log_s = raw.split(K, -1)
    return logits, mu, log_s.clamp(-7.0, 3.0)


def mol_log_prob(x: Tensor, logits: Tensor, mu: Tensor, log_s: Tensor) -> Tensor:
    y = (x[..., None] - mu) * torch.exp(-log_s)
    component = -F.softplus(y) - F.softplus(-y) - log_s
    return torch.logsumexp(torch.log_softmax(logits, -1) + component, -1)


def mol_sample(logits: Tensor, mu: Tensor, log_s: Tensor, generator=None) -> Tensor:
    k = torch.multinomial(torch.softmax(logits.double(), -1).float(), 1, generator=generator)
    U = torch.rand(k.shape, device=mu.device, dtype=mu.dtype, generator=generator).clamp(1e-6, 1 - 1e-6)
    return (mu.gather(-1, k) + torch.exp(log_s.gather(-1, k)) * (torch.log(U) - torch.log1p(-U)))[:, 0]


class StageAMoL(_Standardized):
    """Autoregressive MoL: magnitude ~ MoL(h); u_1 | magnitude ~ MoL(h, Fourier(magnitude))."""

    kind = "mol"

    def __init__(self, context_width, capacity, n_modes, *, components=32, width=128, hidden=256, loc=(0.0, 0.0),
                 scale=(1.0, 1.0), encoder_layers=2, dropout=0.0):
        super().__init__(loc, scale)
        self.encoder = StageAEncoder(context_width, capacity, n_modes, width=width, layers=encoder_layers,
                                     dropout=dropout)
        self.K = components
        d = 2 * width
        self.head_magnitude = _mlp(d, hidden, 3 * components, dropout=dropout)
        self.head_u = _mlp(d + 2 * len(FREQUENCIES) + 2, hidden, 3 * components, dropout=dropout)
        for head in (self.head_magnitude, self.head_u):
            last = head[-1]
            with torch.no_grad():
                last.weight.mul_(0.01)
                last.bias.zero_()
                last.bias[components:2 * components] = torch.linspace(-3.0, 3.0, components)
                last.bias[2 * components:] = math.log(0.3)

    def _u_input(self, h, z_mag, present):
        feat = fourier(z_mag) * present[:, :1].to(z_mag)
        return torch.cat((h, feat, present[:, :1].to(h)), -1)

    def log_prob_standardized(self, h, z, present):
        """Per-row (log p(magnitude), log p(u | magnitude)) in standardized units, zero where absent."""
        lm = mol_log_prob(z[:, 0], *mol_split(self.head_magnitude(h), self.K))
        lu = mol_log_prob(z[:, 1], *mol_split(self.head_u(self._u_input(h, z[:, 0], present)), self.K))
        return torch.stack((lm, lu), -1).masked_fill(~present, 0)

    def nll(self, h, x, present, generator=None):
        """Per-row NLL (nats, raw units) and its (magnitude, u) parts."""
        lp = self.log_prob_standardized(h, self.standardize(x), present)
        parts = -(lp - (self.scale.log().to(lp)[None] * present.to(lp)))
        return parts.sum(1), parts

    def loss(self, h, x, present, generator=None):
        return self.nll(h, x, present)[0]

    def sample(self, h, present, *, generator=None, **_):
        z_mag = mol_sample(*mol_split(self.head_magnitude(h), self.K), generator=generator)
        z_mag = z_mag.masked_fill(~present[:, 0], 0)
        z_u = mol_sample(*mol_split(self.head_u(self._u_input(h, z_mag, present)), self.K), generator=generator)
        z = torch.stack((z_mag, z_u.masked_fill(~present[:, 1], 0)), -1)
        return self.unstandardize(z).masked_fill(~present, 0), dict(nfe=1)


def time_features(t: Tensor) -> Tensor:
    k = t.new_tensor((1.0, 2.0, 4.0, 8.0, 16.0))
    a = torch.pi * t[:, None] * k
    return torch.cat((t[:, None], torch.sin(a), torch.cos(a)), -1)


class StageAFlow2D(_Standardized):
    """Dedicated 2D conditional flow-matching field over (magnitude, u_1)."""

    kind = "flow2d"

    def __init__(self, context_width, capacity, n_modes, *, width=128, hidden=256, layers=3, loc=(0.0, 0.0),
                 scale=(1.0, 1.0), solver="rk4_adaptive", rtol=5e-5, atol=5e-6, encoder_layers=2, dropout=0.0):
        super().__init__(loc, scale)
        self.encoder = StageAEncoder(context_width, capacity, n_modes, width=width, layers=encoder_layers,
                                     dropout=dropout)
        d = 2 * width + 2 * (1 + 2 * len(FREQUENCIES[:4])) + 2 + 11
        self.field = _mlp(d, hidden, 2, layers, dropout=dropout)
        nn.init.zeros_(self.field[-1].weight)
        nn.init.zeros_(self.field[-1].bias)
        self.solver = solver
        self.rtol, self.atol = float(rtol), float(atol)

    def velocity(self, z, t, h, present):
        p = present.to(z)
        feat = torch.cat((fourier(z, FREQUENCIES[:4]).reshape(len(z), -1) * p.repeat_interleave(9, 1), p,
                          time_features(t), h), -1)
        return self.field(feat) * p

    def loss(self, h, x, present, generator=None):
        if generator is None:
            raise ValueError("flow2d Stage A training requires its own RNG stream (generator.stage_a_rng)")
        z1 = self.standardize(x).masked_fill(~present, 0)
        z0 = torch.randn(z1.shape, device=z1.device, dtype=z1.dtype, generator=generator).masked_fill(~present, 0)
        t = torch.rand(len(z1), device=z1.device, dtype=z1.dtype, generator=generator)
        zt = (1 - t[:, None]) * z0 + t[:, None] * z1
        error = (self.velocity(zt, t, h, present) - (z1 - z0)).square().masked_fill(~present, 0)
        return error.sum(1) / present.sum(1).clamp_min(1)

    def sample(self, h, present, *, generator=None, solver=None, steps=1, adaptive_config=None, telemetry=None):
        solver = self.solver if solver is None else solver
        z0 = torch.randn((len(h), 2), device=h.device, dtype=h.dtype, generator=generator).masked_fill(~present, 0)
        tele = []
        adaptive = solver == "rk4_adaptive"
        cfg = dict(rtol=self.rtol, atol=self.atol) if adaptive_config is None else dict(adaptive_config)
        z = projected_rk4(lambda s, t: {"z": self.velocity(s["z"], t, h, present)}, {"z": z0}, {"z": present},
                          steps=steps if not adaptive else 1, adaptive=adaptive, adaptive_config=cfg,
                          telemetry=tele, stage="p2a_stage_a_flow2d")["z"]
        if telemetry is not None:
            (telemetry.setdefault("integrations", []) if isinstance(telemetry, dict) else telemetry).extend(tele)
        return self.unstandardize(z).masked_fill(~present, 0), dict(nfe=tele[0]["effective_full_batch_nfe"] if tele else 0)

    def nll(self, h, x, present, steps=64):
        """Exact-trace CNF likelihood (2D, fixed RK4 backward from data to base), raw units."""
        z1 = self.standardize(x).masked_fill(~present, 0)
        p = present.to(z1)

        def dynamics(z, t):
            with torch.enable_grad():
                z = z.detach().requires_grad_(True)
                v = self.velocity(z, t.expand(len(z)), h, present)
                div = sum(torch.autograd.grad(v[:, i].sum(), z, retain_graph=i == 0)[0][:, i] for i in range(2))
            return v.detach(), div.detach()

        z, logdet, dt = z1.clone(), torch.zeros(len(z1), device=z1.device, dtype=z1.dtype), 1.0 / steps
        for k in range(steps):
            t = torch.full((1,), 1 - k * dt, device=z1.device, dtype=z1.dtype)
            v1, d1 = dynamics(z, t)
            v2, d2 = dynamics(z - 0.5 * dt * v1, t - 0.5 * dt)
            v3, d3 = dynamics(z - 0.5 * dt * v2, t - 0.5 * dt)
            v4, d4 = dynamics(z - dt * v3, t - dt)
            z = z - dt * (v1 + 2 * v2 + 2 * v3 + v4) / 6
            logdet = logdet + dt * (d1 + 2 * d2 + 2 * d3 + d4) / 6
        base = (-0.5 * z.square() - 0.5 * math.log(2 * math.pi)) * p
        lp = base.sum(1) - logdet - (self.scale.log().to(z)[None] * p).sum(1)
        return -lp, None


def build_stage_a(kind: str, context_width: int, capacity: int, n_modes: int, **kwargs) -> nn.Module:
    if kind == "mol":
        return StageAMoL(context_width, capacity, n_modes, **kwargs)
    if kind == "flow2d":
        return StageAFlow2D(context_width, capacity, n_modes, **kwargs)
    raise ValueError("unknown invariants-first Stage A variant")


def restrict_jacobians(jacobians: dict, given: dict, state: dict) -> dict:
    """Velocity auxiliaries see Stage-B coordinates only: zero radial_0 / the 2-slot variable-dependent coordinate,
    and project the slot-0 direction covector onto e_phi = (-sin phi, cos phi, 0) (tangent, orthogonal to d/du)."""
    phi = state["mercator_phi"].detach().double()
    e_phi = torch.stack((-torch.sin(phi), torch.cos(phi), torch.zeros_like(phi)), -1)
    out = {}
    for name, jac in jacobians.items():
        j = dict(jac)
        j["radial"] = jac["radial"].masked_fill(given["radial"], 0)
        j["mass_coordinate"] = jac["mass_coordinate"].masked_fill(given["mass_coordinate"], 0)
        d = jac["direction"]
        projected = (d * e_phi.to(d)).sum(-1, keepdim=True) * e_phi.to(d)
        j["direction"] = torch.where(given["mercator_u"][..., None], projected, d)
        out[name] = j
    return out
