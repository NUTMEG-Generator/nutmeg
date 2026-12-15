"""Binary Recursive Cascade (BRC) kinematics chart, Mercator sphere map, and ``BRCEncoder``.

Promotes the live BRC primitives from retired legacy runtime kernels into
``nutmeg.m2.brc`` with zero flow-matching ODE integrator or runtime source-patching baggage.
Exports ``brc_kmag``, ``scalar_context``, ``to_lab``, ``BRCEncoder``, Mercator helpers, and BRC
cascade ``encode``/``decode``/``block_scalars``.
"""
from __future__ import annotations

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from nutmeg.data import full_event_cm_phase_space as geometry
from nutmeg.data.ordered_cm_phase_space import boost_from_rest_frame

CHART = "brc_trans"
DELTA_GEV = 0.05
ANCHOR_CLAMP = 0.5
TAIL_EPS_GEV = 1.0e-9
CROSS_FLOOR = 1.0e-9
LAMBDA_T = 0.1  # GeV^2, linear-in-t polar coordinate scale
FREQUENCIES = (1.0, 2.0, 4.0, 8.0, 16.0, 32.0)
INIT_KEYS = (
    "initial_p4",
    "initial_mask",
    "initial_species_id",
    "initial_properties",
    "projectile_index",
    "initial_masses",
)


def brc_kmag(beam_lab: Tensor, P_lab: Tensor, W: Tensor) -> Tensor:
    """|k| of a massless projectile in the CM: k.P / W (Lorentz invariant)."""
    kP = beam_lab[:, 0].double() * P_lab[:, 0].double() - (beam_lab[:, 1:].double() * P_lab[:, 1:].double()).sum(-1)
    return kP / W.double()


def scalar_context(energy: Tensor, W: Tensor) -> Tensor:
    """Scalar conditioning ``(log E_beam, log W)``, float32 ``[B, 2]``."""
    return torch.stack((energy.double().clamp_min(1e-6).log(), W.double().clamp_min(1e-6).log()), -1).float()


def m2(p: Tensor) -> Tensor:
    return p[..., 0].square() - p[..., 1:].square().sum(-1)


def boost_matrix(system: Tensor, mass: Tensor) -> Tensor:
    g = system[:, 0] / mass
    gb = system[:, 1:] / mass[:, None]
    top = torch.cat((g[:, None], gb), -1)[:, None, :]
    eye = torch.eye(3, device=system.device, dtype=system.dtype).expand(len(g), 3, 3)
    bottom = torch.cat((gb[:, :, None], eye + gb[:, :, None] * gb[:, None, :] / (1 + g)[:, None, None]), -1)
    return torch.cat((top, bottom), 1)


def inverse_boost_matrix(system: Tensor, mass: Tensor) -> Tensor:
    flip = torch.tensor([1.0, -1.0, -1.0, -1.0], device=system.device, dtype=system.dtype)
    return boost_matrix(system * flip, mass)


def to_lab(p: Tensor, P: Tensor, basis: Tensor) -> Tensor:
    """Transform CM chart-basis 4-momenta ``p`` ``[B, M, 4]`` to lab frame given ``P`` and ``basis``."""
    W = (P[:, 0] ** 2 - P[:, 1:].square().sum(-1)).sqrt()
    rot = torch.cat((p[..., :1], torch.einsum("bij,bkj->bki", basis, p[..., 1:])), -1)
    return torch.einsum("bij,bkj->bki", boost_matrix(P, W), rot)


def mercator_from_direction(direction: Tensor) -> tuple[Tensor, Tensor]:
    """Return ``(u, phi)``; FP-stable when ``nz`` rounds to ``+-1`` (uses transverse norm)."""
    transverse = torch.hypot(direction[..., 0], direction[..., 1])
    radius = torch.hypot(transverse, direction[..., 2])
    loghalf = torch.log(transverse) - torch.log(radius + direction[..., 2].abs())
    u = torch.where(direction[..., 2] >= 0, loghalf, -loghalf)
    return u, torch.atan2(direction[..., 1], direction[..., 0])


def direction_from_mercator(u: Tensor, phi: Tensor) -> Tensor:
    sine = torch.cosh(u).reciprocal()
    return torch.stack((sine * torch.cos(phi), sine * torch.sin(phi), -torch.tanh(u)), -1)


def wrap_angle(angle: Tensor) -> Tensor:
    return torch.remainder(angle + torch.pi, 2 * torch.pi) - torch.pi


def mercator_features(u: Tensor, phi: Tensor) -> Tensor:
    """Network inputs ``(2u, cos phi, sin phi)``."""
    return torch.stack((2 * u, torch.cos(phi), torch.sin(phi)), -1)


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
    return nn.TransformerEncoder(layer, num_layers=layers, enable_nested_tensor=False)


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


def _mlp(inputs: int, hidden: int, outputs: int, layers: int = 2, dropout: float = 0.0) -> nn.Sequential:
    mods: list[nn.Module] = []
    width = inputs
    for _ in range(layers):
        mods += [nn.Linear(width, hidden), nn.SiLU()] + ([nn.Dropout(dropout)] if dropout else [])
        width = hidden
    mods.append(nn.Linear(width, outputs))
    return nn.Sequential(*mods)


def fourier(x: Tensor, frequencies: tuple[float, ...] = FREQUENCIES) -> Tensor:
    f = x.new_tensor(frequencies)
    a = x[..., None] * f
    return torch.cat((x[..., None], torch.sin(a), torch.cos(a)), -1)


def mol_split(raw: Tensor, K: int) -> tuple[Tensor, Tensor, Tensor]:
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


class BRCEncoder(nn.Module):
    """Per-slot tokens of a small transformer decoder over packed slots, cross-attending to context memory."""

    def __init__(self, context_width: int, capacity: int, n_modes: int, *, width: int = 64, heads: int = 4,
                 layers: int = 1, scalars: int = 2) -> None:
        super().__init__()
        self.identity_proj = nn.Linear(context_width, width)
        self.memory_proj = nn.Linear(context_width, width)
        self.rank = nn.Embedding(capacity, width)
        self.mode = nn.Embedding(n_modes, width)
        self.dependent_role = nn.Parameter(torch.zeros(width))
        self.scalar = nn.Sequential(nn.Linear(scalars, width), nn.SiLU(), nn.Linear(width, width))
        self.decoder = make_decoder(width, heads, 4 * width, layers, 0.0)
        self.norm = nn.LayerNorm(width)

    def forward(self, identity: Tensor, modes: Tensor, slot: Tensor, memory: Tensor, memory_mask: Tensor,
                scalars: Tensor) -> tuple[Tensor, Tensor]:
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


def suffix_mass(m: Tensor, slot_mask: Tensor) -> Tensor:
    """Sum only masses strictly after the current slot; the last summand survives exactly."""
    included = m.masked_fill(~slot_mask, 0).flip(1).cumsum(1).flip(1)
    return torch.cat((included[:, 1:], torch.zeros_like(included[:, :1])), dim=1)


def _lg(x: Tensor, ok: Tensor) -> Tensor:
    return torch.where(ok, torch.where(ok, x, torch.ones_like(x)).log(), torch.zeros_like(x))


def frame(R: Tensor, M: Tensor) -> Tensor:
    """Basis ``(e_x, e_y, e_z)`` of ``R``'s rest frame; ``e_z`` = beam direction (massless beam along +z)."""
    L = inverse_boost_matrix(R, M)
    axis = torch.zeros_like(R)
    axis[:, 0] = 1
    axis[:, 3] = 1
    a = torch.einsum("bij,bj->bi", L, axis)
    ez = a[:, 1:] / a[:, 1:].square().sum(-1, keepdim=True).clamp_min(1e-300).sqrt()
    X = L[:, 1:, 1]
    Y = L[:, 1:, 2]
    rx = X - (X * ez).sum(-1, keepdim=True) * ez
    ry = Y - (Y * ez).sum(-1, keepdim=True) * ez
    bad = rx.square().sum(-1, keepdim=True) < CROSS_FLOOR**2
    raw = torch.where(bad, ry, rx)
    ex = raw / raw.square().sum(-1, keepdim=True).sqrt()
    ey = torch.linalg.cross(ez, ex)
    return torch.stack((ex, ey, ez), -1)


def mass_window(kappa: Tensor, lo_next: Tensor, anchor: Tensor) -> dict[str, Tensor]:
    span = (kappa * (kappa + 2 * lo_next)).clamp_min(0)
    has_tail = (anchor - lo_next) > TAIL_EPS_GEV
    S_raw = ((anchor - lo_next) * (anchor + lo_next)).clamp_min(0)
    S = torch.where(has_tail, torch.where(S_raw > ANCHOR_CLAMP * span, ANCHOR_CLAMP * span, S_raw), torch.zeros_like(span))
    Wm = (span - S).clamp_min(0)
    D = 2 * anchor.clamp_min(1e-3) * DELTA_GEV
    d = torch.where(has_tail, torch.minimum(D, S), torch.zeros_like(S))
    tail = has_tail & (S > 0) & (d > 0)
    return dict(span=span, S=S, Wm=Wm, d=d, tail=tail, lo2=lo_next.square(), feasible=(span > 0) & (Wm > 0))


def above_up_to_coord(above: Tensor, up: Tensor, w: dict[str, Tensor], active: Tensor) -> tuple[Tensor, Tensor]:
    x = above - w["S"]
    inside = active & w["feasible"] & (up > 0) & (above > 0) & ((x > 0) | w["tail"])
    main = x >= 0
    d, S, Wm = w["d"], w["S"], w["Wm"]
    zm = _lg(x + d, inside & (x + d > 0)) - _lg(up, inside)
    z0 = _lg(d, inside & w["tail"]) - _lg(Wm, inside)
    kap = S * (1 / torch.where(w["tail"], d, torch.ones_like(d)) + 1 / torch.where(Wm > 0, Wm, torch.ones_like(Wm)))
    zt = z0 + kap * (_lg(above, inside & w["tail"] & ~main) - _lg(S, inside & w["tail"] & ~main))
    z = torch.where(main | ~w["tail"], zm, zt)
    return torch.where(inside, z, torch.zeros_like(z)), inside


def coord_to_above_up(z: Tensor, w: dict[str, Tensor]) -> tuple[Tensor, Tensor]:
    d, S, Wm, tail = w["d"], w["S"], w["Wm"], w["tail"]
    z0 = _lg(d, tail & (d > 0)) - _lg(Wm, Wm > 0)
    up_main = (Wm + d) * torch.sigmoid(-z)
    above_main = S + Wm * torch.sigmoid(z) - d * torch.sigmoid(-z)
    kap = S * (1 / torch.where(tail, d, torch.ones_like(d)) + 1 / torch.where(Wm > 0, Wm, torch.ones_like(Wm)))
    use_tail = tail & (z < z0)
    arg = torch.where(use_tail, (z - z0) / torch.where(kap > 0, kap, torch.ones_like(kap)), torch.zeros_like(z))
    above_tail = S * torch.exp(arg)
    return torch.where(use_tail, above_tail, above_main), torch.where(use_tail, w["span"] - above_tail, up_main)


def two_body(M: Tensor, m1: Tensor, up: Tensor) -> tuple[Tensor, Tensor]:
    """Rest-frame energy and momentum of the emitted body: ``up = (M - m1)^2 - M'^2``."""
    return m1 + up / (2 * M), (up * (up + 4 * M * m1)).clamp_min(0).sqrt() / (2 * M)


def anchor_masses(fixed: Tensor, lower: Tensor, variable: Tensor, reference: Tensor, slot_mask: Tensor) -> tuple[Tensor, Tensor]:
    m_min = torch.where(variable, lower, fixed).masked_fill(~slot_mask, 0)
    m_anchor = torch.where(variable, torch.maximum(reference, lower), fixed).masked_fill(~slot_mask, 0)
    return m_min, m_anchor


def steps_from_state(radial: Tensor, mass_coordinate: Tensor, slot_mask: Tensor, var_dep: Tensor) -> Tensor:
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    dep = (n - 1).clamp_min(0)
    rows = torch.arange(B, device=slot_mask.device)
    z = radial.new_zeros(B, M)
    if radial.shape[1]:
        z[:, : radial.shape[1]] = radial
    last = (n - 2).clamp_min(0)
    zl = torch.where(var_dep & (n >= 2), mass_coordinate[rows, dep], z[rows, last])
    return z.scatter(1, last[:, None], zl[:, None])


def _setup(fixed_mass: Tensor, mass_lower: Tensor, variable: Tensor, reference: Tensor, slot_mask: Tensor):
    variable = variable & slot_mask
    m_min, m_anchor = anchor_masses(fixed_mass, mass_lower, variable, reference, slot_mask)
    return variable, m_min, m_anchor, suffix_mass(m_min, slot_mask), suffix_mass(m_anchor, slot_mask)


def _no_pair(B: int, device: torch.device) -> Tensor:
    return torch.full((B,), -1, dtype=torch.long, device=device)


def decode(radial, direction, mass_coordinate, fixed_mass, mass_lower, mass_mask, slot_mask, P, basis, *,
           reference_mass, s_pair=None):
    """Exact endpoint (geometry.decode keys + split_ok / p4_unmasked). float64, autograd-safe. Chart order."""
    radial, direction, P, basis = (geometry.work(t) for t in (radial, direction, P, basis))
    dev = P.device
    slot_mask = slot_mask.to(dev).bool()
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    fixed, lower = geometry.work(fixed_mass).to(dev), geometry.work(mass_lower).to(dev)
    variable, m_min, m_anchor, lo, an = _setup(
        fixed, lower, mass_mask.to(dev).bool(), geometry.work(reference_mass).to(dev), slot_mask
    )
    s_pair = _no_pair(B, dev) if s_pair is None else s_pair.to(dev).long()
    one = n == 1
    var_dep = variable[rows, dep] & (n > 1)
    m = torch.where(variable, m_min, fixed).masked_fill(~slot_mask, 0)
    W2 = P[:, 0].square() - P[:, 1:].square().sum(-1)
    W = W2.clamp_min(0).sqrt()
    frame_ok = torch.isfinite(P).all(1) & (P[:, 0] > 0) & (W2 > 1e-12) & geometry.valid_basis(basis)
    W = torch.where(frame_ok, W, torch.ones_like(W))
    coord = geometry.work(mass_coordinate).to(dev)
    z_all = steps_from_state(radial, torch.where(torch.isfinite(coord), coord, torch.zeros_like(coord)), slot_mask, var_dep)
    finite_in = torch.isfinite(radial).all(1) & torch.isfinite(coord).all(1) & torch.isfinite(direction).all((1, 2))
    norms = direction.norm(dim=-1)
    masks = geometry.coordinate_masks(slot_mask)
    direction_ok = ((~masks["direction_mask"]) | (norms > 1e-10)).all(1)
    unit = torch.where(
        (norms[..., None] > 1e-10) & torch.isfinite(direction),
        direction,
        torch.tensor([0.0, 0, 1], device=dev, dtype=direction.dtype),
    )
    unit = unit / unit.square().sum(-1, keepdim=True).sqrt()
    kap0 = W - m_min.sum(1)
    threshold = kap0.abs() <= geometry.THRESHOLD
    out = P.new_zeros(B, M, 4)
    Pcm = torch.zeros(B, 4, device=dev, dtype=P.dtype)
    Pcm[:, 0] = W
    R = Pcm.clone()
    Mc = W.clone()
    kap = kap0.clone()
    ok = (kap0 > 0) | one | threshold
    split_ok = torch.ones(B, M, device=dev, dtype=torch.bool)
    recoil = P.new_zeros(B, M)
    Cvec = Pcm.clone()
    MCs = W.clone()
    eCs = torch.zeros_like(W)
    for i in range(max(int(n.max()) - 1, 0) if B else 0):
        act = (i < (n - 1)) & ~threshold
        last = i == (n - 2)
        isC = act & (s_pair == i)
        isD = act & (s_pair >= 0) & (s_pair == i - 1)
        good = act & ok
        Rs = torch.where(good[:, None], R, Pcm)
        Ms = torch.where(good, Mc, W)
        ks = torch.where(good, kap, kap0.abs().clamp_min(1e-3))
        mi = m[:, i]
        m2nd = m[:, i + 1] if i + 1 < M else m[:, i]
        eC = ks * torch.sigmoid(z_all[:, i])
        MC = mi + m2nd + eC
        memit = torch.where(isC, MC, mi)
        kC = torch.where(isC, ks * torch.sigmoid(-z_all[:, i]), ks)
        ip1 = min(i + 1, M - 1)
        lo_n = torch.where(isC, lo[:, ip1], lo[:, i])
        last_rec = isC & (i + 1 == n - 2)
        an_n = torch.where(last | last_rec, m_anchor[rows, dep], torch.where(isC, an[:, ip1], an[:, i]))
        w = mass_window(kC, lo_n, an_n)
        zr = torch.where(isC, z_all[:, ip1], z_all[:, i])
        codR = act & ~isD & ((~last & ~last_rec) | var_dep)
        above_c, up_c = coord_to_above_up(zr, w)
        mdep_f = fixed[rows, dep]
        up_f = kC * (kC + 2 * mdep_f)
        up = torch.where(codR, up_c, up_f)
        above = torch.where(codR, above_c, torch.zeros_like(up))
        emit = act & ~isD
        step_ok = ~emit | (torch.where(codR, w["feasible"] & (above > 0), kC > 0) & (up > 0) & torch.isfinite(up))
        step_ok &= ~isC | ((eC > 0) & (kC > 0))
        ok = ok & step_ok
        split_ok[:, i] = ok
        up = torch.where(emit & ok, up, torch.ones_like(up))
        Es, ps = two_body(Ms, memit, up)
        basis_r = frame(Rs, Ms)
        nv = torch.einsum("bij,bj->bi", basis_r, unit[:, i])
        Lb = boost_matrix(Rs, Ms)
        pcm = torch.einsum("bij,bj->bi", Lb, torch.cat((Es[:, None], ps[:, None] * nv), -1))
        Mn = torch.where(codR, (w["lo2"] + above).sqrt(), torch.where(last | last_rec, mdep_f, lo_n))
        Mn2 = torch.where(codR, w["lo2"] + above, Mn.square())
        Erec = ((kC + lo_n) * (Ms + memit) + Mn2) / (2 * Ms)
        rec = torch.einsum("bij,bj->bi", Lb, torch.cat((Erec[:, None], -ps[:, None] * nv), -1))
        out[:, i] = torch.where((emit & ~isC)[:, None], pcm, out[:, i])
        Cvec = torch.where(isC[:, None], pcm, Cvec)
        MCs = torch.where(isC, MC, MCs)
        eCs = torch.where(isC, eC, eCs)
        if i >= 1:
            mA, mB = m[:, i - 1], m[:, i]
            upD = eCs * (eCs + 2 * mB)
            EA, pA = two_body(MCs, mA, upD)
            Cs = torch.where(isD[:, None], Cvec, Pcm)
            MCd = torch.where(isD, MCs, W)
            bC = frame(Cs, MCd)
            nD = torch.einsum("bij,bj->bi", bC, unit[:, i])
            LC = boost_matrix(Cs, MCd)
            pa_ = torch.einsum("bij,bj->bi", LC, torch.cat((EA[:, None], pA[:, None] * nD), -1))
            EB = ((eCs + mB) * (MCs + mA) + mB.square()) / (2 * MCs)
            pb_ = torch.einsum("bij,bj->bi", LC, torch.cat((EB[:, None], -pA[:, None] * nD), -1))
            out[:, i - 1] = torch.where(isD[:, None], pa_, out[:, i - 1])
            out[:, i] = torch.where(isD[:, None], pb_, out[:, i])
        R = torch.where(emit[:, None], rec, R)
        recoil[:, i] = torch.where(emit, Mn, recoil[:, i])
        kap = torch.where(emit, torch.where(codR, above / (Mn + lo_n).clamp_min(1e-300), torch.zeros_like(kap)), kap)
        Mc = torch.where(emit, Mn, Mc)
        if i + 1 < M:
            split_ok[:, i + 1 :] = ok[:, None]
    idx = torch.arange(M, device=dev)[None]
    depmask = slot_mask & (idx == dep[:, None])
    out = torch.where(depmask[..., None], R[:, None], out)
    out = torch.where((one[:, None] & depmask)[..., None], Pcm[:, None], out)
    rest = torch.cat((m[..., None], torch.zeros_like(out[..., 1:])), -1)
    rest = torch.where(depmask[..., None], torch.cat((m_min[..., None], torch.zeros_like(out[..., 1:])), -1), rest)
    out = torch.where((threshold[:, None] & slot_mask)[..., None], rest, out)
    out = out.masked_fill(~slot_mask[..., None], 0)
    md2 = m2(out[rows, dep])
    md = md2.clamp_min(0).sqrt()
    lower_d = m_min[rows, dep]
    tol = 1e-12 * (1 + out[rows, dep, 0]) ** 2
    dep_ok = threshold | (
        (out[rows, dep, 0] > 0)
        & torch.where(
            var_dep | (one & variable[rows, dep]),
            md2 >= lower_d.square() - tol,
            (md2 - fixed[rows, dep].square()).abs() <= tol + 1e-9 * fixed[rows, dep],
        )
    )
    masses = torch.where(depmask, md[:, None], m)
    spatial_lab = torch.einsum("bij,bkj->bki", basis, out[..., 1:])
    lab = boost_from_rest_frame(torch.cat((out[..., :1], spatial_lab), -1), P).p4
    lab = lab.masked_fill(~slot_mask[..., None], 0)
    closure = lab.sum(1) - P
    closed = closure.abs().amax(1) <= geometry.ABS_TOL + geometry.REL_TOL * P.abs().amax(1)
    valid = frame_ok & finite_in & direction_ok & ok & dep_ok & closed & (n > 0) & torch.isfinite(lab).all((1, 2))
    return dict(
        p4=lab.masked_fill(~valid[:, None, None], 0),
        p4_unmasked=lab,
        p4_cm=out,
        masses=masses.masked_fill(~slot_mask, 0),
        valid=valid,
        closure=closure,
        threshold=threshold,
        radial_clipped=torch.zeros_like(masks["radial_mask"]),
        mass_valid=torch.ones_like(valid),
        frame_valid=frame_ok,
        direction_valid=direction_ok,
        chart_feasible=ok,
        split_ok=split_ok,
        dependent_mass_valid=dep_ok,
        recoil_mass=recoil,
        scale=torch.ones_like(W),
    )


def encode(p_cm, masses, slot_mask, W, fixed_mass, mass_lower, variable, reference, s_pair=None):
    """Chart coordinates of an exactly on-shell, closed CM configuration (chart order). float64; fail closed."""
    p = geometry.work(p_cm)
    dev = p.device
    slot_mask = slot_mask.to(dev).bool()
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    masses = geometry.work(masses).to(dev)
    W = geometry.work(W).to(dev)
    variable, m_min, m_anchor, lo, an = _setup(
        geometry.work(fixed_mass).to(dev),
        geometry.work(mass_lower).to(dev),
        variable.to(dev).bool(),
        geometry.work(reference).to(dev),
        slot_mask,
    )
    s_pair = _no_pair(B, dev) if s_pair is None else s_pair.to(dev).long()
    var_dep = variable[rows, dep] & (n > 1)
    Pcm = torch.zeros(B, 4, dtype=p.dtype, device=dev)
    Pcm[:, 0] = W
    kap0 = W - m_min.sum(1)
    threshold = kap0.abs() <= geometry.THRESHOLD
    z = p.new_zeros(B, M)
    direction = p.new_zeros(B, M, 3)
    direction[..., 2] = 1
    coded = torch.zeros(B, M, dtype=torch.bool, device=dev)
    okall = torch.ones(B, dtype=torch.bool, device=dev)
    R = Pcm.clone()
    Mc = W.clone()
    kap = kap0.clone()
    pend = None
    for i in range(max(int(n.max()) - 1, 0) if B else 0):
        act = (i < (n - 1)) & ~threshold
        last = i == (n - 2)
        isC = act & (s_pair == i)
        isD = act & (s_pair >= 0) & (s_pair == i - 1)
        m = masses[:, i]
        ip1 = min(i + 1, M - 1)
        mC_min = masses[:, i] + masses[:, ip1]
        pC = p[:, i] + p[:, ip1]
        Rs = torch.where(act[:, None], R, Pcm)
        Ms = torch.where(act, Mc, W)
        ks = kap
        L = inverse_boost_matrix(Rs, Ms)
        pe = torch.where(isC[:, None], pC, p[:, i])
        ps = torch.einsum("bij,bj->bi", L, pe)
        pstar = ps[:, 1:].norm(dim=-1)
        MCtrue = m2(pC).clamp_min(1e-300).sqrt()
        LC = inverse_boost_matrix(torch.where(isC[:, None], pC, Pcm), torch.where(isC, MCtrue, W))
        q = torch.einsum("bij,bj->bi", LC, p[:, i])
        qs = q[:, 1:].norm(dim=-1)
        m2nd = masses[:, ip1]
        eC = qs.square() / ((m.square() + qs.square()).sqrt() + m) + qs.square() / (
            (m2nd.square() + qs.square()).sqrt() + m2nd
        )
        MC = mC_min + eC
        memit = torch.where(isC, MC, m)
        Es = (memit.square() + pstar.square()).sqrt()
        basis_r = frame(Rs, Ms)
        nloc = torch.einsum("bji,bj->bi", basis_r, ps[:, 1:] / pstar.clamp_min(1e-300)[:, None])
        okall &= ~(act & ~isD & (pstar <= 1e-12))
        up = 2 * Ms * pstar.square() / (Es + memit)
        zC = torch.log(eC.clamp_min(1e-300)) - torch.log((ks - eC).clamp_min(1e-300))
        kC = torch.where(isC, ks - eC, ks)
        lo_n = torch.where(isC, lo[:, ip1], lo[:, i])
        last_rec = isC & (i + 1 == n - 2)
        an_n = torch.where(last | last_rec, m_anchor[rows, dep], torch.where(isC, an[:, ip1], an[:, i]))
        w = mass_window(kC, lo_n, an_n)
        above = w["span"] - up
        codR = act & ~isD & ((~last & ~last_rec) | var_dep)
        zi, ok = above_up_to_coord(above, up, w, codR)
        okall &= ~(codR & ~ok) & ~(isC & ((eC <= 0) | (eC >= ks)))
        if pend is not None:
            direction[:, i] = torch.where(isD[:, None], pend, direction[:, i])
        normal = act & ~isD
        z[:, i] = torch.where(isC, zC, torch.where(normal & codR, zi, z[:, i]))
        coded[:, i] = isC | (normal & codR)
        if i + 1 < M:
            z[:, i + 1] = torch.where(isC & codR, zi, z[:, i + 1])
            coded[:, i + 1] = coded[:, i + 1] | (isC & codR)
            bC = frame(torch.where(isC[:, None], pC, Pcm), torch.where(isC, MC, W))
            nD = torch.einsum("bji,bj->bi", bC, q[:, 1:] / qs.clamp_min(1e-300)[:, None])
            okall &= ~(isC & (qs <= 1e-12))
            pend = nD
        direction[:, i] = torch.where(normal[:, None], nloc, direction[:, i])
        Mn = (w["lo2"] + above.clamp_min(0)).sqrt()
        upd = act & ~isD
        R = torch.where(upd[:, None], R - pe, R)
        kap = torch.where(upd, above.clamp_min(0) / (Mn + lo_n).clamp_min(1e-300), kap)
        Mc = torch.where(upd, Mn, Mc)
    masks = geometry.coordinate_masks(slot_mask)
    radial_mask = masks["radial_mask"] & ~threshold[:, None]
    direction_mask = masks["direction_mask"] & ~threshold[:, None]
    mass_mask = variable & (n > 1)[:, None] & ~threshold[:, None]
    radial = z[:, : max(M - 2, 0)].masked_fill(~radial_mask, 0)
    mass_coordinate = p.new_zeros(B, M)
    last_idx = (n - 2).clamp_min(0)
    mass_coordinate[rows, dep] = torch.where(var_dep & ~threshold, z[rows, last_idx], mass_coordinate[rows, dep])
    valid = okall & torch.isfinite(z).all(1) & torch.isfinite(direction).all((1, 2))
    return dict(
        radial=radial,
        mass_coordinate=mass_coordinate.masked_fill(~mass_mask, 0),
        direction=torch.where(direction_mask[..., None], direction, torch.tensor([0.0, 0, 1], dtype=p.dtype, device=dev)),
        valid=valid,
        threshold=threshold,
        radial_mask=radial_mask,
        direction_mask=direction_mask,
        mass_mask=mass_mask,
    )


def tlin_from_u(u: Tensor, Y: Tensor) -> Tensor:
    return torch.log(Y) + 2 * u + Y * torch.sigmoid(2 * u)


def u_from_tlin(c: Tensor, Y: Tensor, iters: int = 90) -> Tensor:
    g = (c - torch.log(Y)).double()
    Yd = Y.double()
    lo = torch.full_like(g, -400.0)
    hi = torch.full_like(g, 400.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        f = 2 * mid + Yd * torch.sigmoid(2 * mid) - g
        lo = torch.where(f < 0, mid, lo)
        hi = torch.where(f < 0, hi, mid)
    return (0.5 * (lo + hi)).to(c.dtype)


def block_scalars(z: Tensor, u: Tensor, fixed_mass, mass_lower, variable, reference, slot_mask, W, kmag, s_pair=None,
                  upto=None):
    """Boost-free scalar recursion of the cascade from block values only."""
    dev = slot_mask.device
    slot_mask = slot_mask.bool()
    B, M = slot_mask.shape
    n = slot_mask.sum(1)
    rows = torch.arange(B, device=dev)
    dep = (n - 1).clamp_min(0)
    z, u = z.double(), u.double()
    variable, m_min, m_anchor, lo, an = _setup(
        fixed_mass.double(), mass_lower.double(), variable.bool(), reference.double(), slot_mask
    )
    m = torch.where(variable, m_min, fixed_mass.double()).masked_fill(~slot_mask, 0)
    var_dep = variable[rows, dep] & (n > 1)
    s_pair = _no_pair(B, dev) if s_pair is None else s_pair.long()
    W = W.double()
    Mc = W.clone()
    kap = W - m_min.sum(1)
    kR = kmag.double() * W
    out = {k: torch.zeros(B, M, dtype=torch.float64, device=dev) for k in ("M", "kappa", "Ek", "pstar", "Y")}
    stop = max(int(n.max()) - 1, 0) if B else 0
    if upto is not None:
        stop = min(stop, int(upto))
    for i in range(stop):
        act = i < (n - 1)
        last = i == (n - 2)
        isC = act & (s_pair == i)
        isD = act & (s_pair >= 0) & (s_pair == i - 1)
        mi = m[:, i]
        ip1 = min(i + 1, M - 1)
        m2nd = m[:, ip1]
        Ms, ks = Mc, kap.clamp_min(0)
        Ek = (kR / Ms.clamp_min(1e-300)).clamp_min(0)
        out["M"][:, i] = Ms
        out["kappa"][:, i] = ks
        out["Ek"][:, i] = Ek
        eC = ks * torch.sigmoid(z[:, i])
        memit = torch.where(isC, mi + m2nd + eC, mi)
        kC = torch.where(isC, ks * torch.sigmoid(-z[:, i]), ks)
        lo_n = torch.where(isC, lo[:, ip1], lo[:, i])
        last_rec = isC & (i + 1 == n - 2)
        an_n = torch.where(last | last_rec, m_anchor[rows, dep], torch.where(isC, an[:, ip1], an[:, i]))
        w = mass_window(kC, lo_n, an_n)
        zr = torch.where(isC, z[:, ip1], z[:, i])
        codR = act & ~isD & ((~last & ~last_rec) | var_dep)
        above_c, up_c = coord_to_above_up(zr, w)
        up = torch.where(codR, up_c, kC * (kC + 2 * fixed_mass.double()[rows, dep]))
        above = torch.where(codR, above_c, torch.zeros_like(up))
        up = up.clamp_min(1e-300)
        Es, ps = two_body(Ms, memit, up)
        out["pstar"][:, i] = torch.where(act & ~isD, ps, out["pstar"][:, i])
        out["Y"][:, i] = torch.where(act & ~isD, (4 * Ek * ps / LAMBDA_T).clamp_min(1e-300), out["Y"][:, i])
        cth = -torch.tanh(u[:, i])
        kp = Ek * (Es - ps * cth)
        Mn = torch.where(
            codR, (w["lo2"] + above).sqrt(), torch.where(last | last_rec, fixed_mass.double()[rows, dep], lo_n)
        )
        emit = act & ~isD
        kR = torch.where(emit, kR - kp, kR)
        kap = torch.where(emit, torch.where(codR, above / (Mn + lo_n).clamp_min(1e-300), torch.zeros_like(kap)), kap)
        Mc = torch.where(emit, Mn, Mc)
        if bool(isD.any()):
            for key_ in ("M", "kappa", "Ek"):
                out[key_][:, i] = torch.where(isD, out[key_][:, i - 1], out[key_][:, i])
    return out
