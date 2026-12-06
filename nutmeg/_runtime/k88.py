"""Test 88 (15-16 Nov 2026): K88, a redesign of K's inputs (DESIGN88.md). Beside G2's K; nothing in source76 is edited.

G2's K (cfg65.PRET65B, arm B / O65B) reads the initial state and the species through the FROZEN V12 context:
  identity  table[class] (V12's per-class identity row: species embedding + property MLP + role) + V12 support projection
  memory    3 V12 tokens: the two initial particles (species embedding, property vector, LAB log E / asinh p, beam flag)
            + an energy-window token, through V12's context encoder
  scalars   (log E_lab, log W)
and its chooser (chooser63.Chooser) has one output row and one count column per catalog class (277) plus one row per VOC
group class (35); the composite excess head has a per-class embedding xcls62 (35 tops + 6 inner multisets).

K88 replaces exactly these inputs; the trunk, GRU, chart heads, object order, chooser semantics, S0P groups, exact closure and
the training recipe are G2's:
  identity  attr_net(a(class), support): a shared trainable MLP of the class's ATTRIBUTE vector a (mass, width, charge, B,
            Le, Lmu, Ltau, S, C, b, t, A, Z, N, binding per nucleon, spin, type flags, role) and the slot's support (log1p
            fixed mass, variable flag). No per-class parameter; the attribute table is data (the V12 catalog's own property
            vectors, PDG + AME2020).
  memory    three GENUINE tokens that K's slot encoder cross-attends: tok(i) = init_net(a(i), CM kinematics of i) for the
            two initial particles (E*_i, p*, the declared axis sign: +1 for the particle along +z of the chart, -1 for the
            other) and tok(s) = s_net(invariant features of s: log W, log p*, log T_cm, Fourier of log T_cm).
  s vector  encoder.scalar(log p*, log W) + init_tok(the 3 memory tokens): the per-event vector added to every slot query
            and fed to the GRU and the chooser now carries the initial state (k85's place, but from trainable tokens).
  chooser   Chooser88: the 277 count columns are replaced by a count-weighted attribute summary sum_c log1p(n_c) phi(a_c);
            the species logit is a shared function of the option's attributes, (U h) . key(psi(a_c)) + beta(h) log1p(n_c)
            + bias(psi(a_c)); a group option's logit uses a deep-set embedding of its members' attributes (inner groups
            nested). Zero start of the output maps: uniform over the admissible options, as G2's chooser starts. The chooser
            keeps its own attribute networks (its cross-entropy still does not train K's trunk).
  xcls62    XCls88: the composite excess head's class embedding = deep set of the class's member attributes (zero start).
Frame: every K88 input is a function of (s, m1, m2, attributes, the declared axis) and of the CM-chart event (the BRC chart,
rec49's target-rest-frame recoil, en50's lepton W with a nucleon at rest in the target frame); no lab-frame quantity.
For m1 = 0 these are Lorentz invariants of the whole event (initial + final), so K88's likelihood is invariant under any
boost of the event (check88 BOOST). Stated approximation: rec49 / en50 / the chart's kmag assume a massless projectile
(m1 = 0), as all banks so far; the general target-rest-frame formulas are in rest_frame_parts (not wired into the sampler).

Data side (no grad, batch builder): enc88_inputs replaces fastsc.enc_inputs_mb / t29.enc_inputs in a K88 process and returns
the RAW encoder inputs (attribute rows, initial-token features, invariant scalars); the model's K88Ctx maps them to K's
encoder inputs inside nll / sample (gradients reach every K88 network)."""
from __future__ import annotations

import math
import os
import types

import torch
import torch.nn as nn

VERSION = 'k88-v1'
SEED = 8801
M_P, M_N = 0.93827208816, 0.93956542052      # PDG 2022 (GeV); only for the binding-per-nucleon attribute
N_FOUR = 4
ROLE_FINAL, ROLE_RESIDUAL, ROLE_INITIAL = 0, 1, 2
_TAB = {}


# ================================================================================================ attributes (data)
def attr_features(props, mass, role):
    """Attribute vector a [..., F_ATTR] from the V12 v2 property encoding (32 columns, nutmeg.data.vocab), the mass
    (GeV, float64) and the role code (ROLE_*). Fixed functions only (no learned or per-class quantity)."""
    props = props.double()
    m = mass.double().clamp_min(0)
    lmc = torch.log(m.clamp_min(1e-4))
    k = torch.arange(1, N_FOUR + 1, dtype=torch.float64, device=props.device)
    four = torch.cat((torch.sin(lmc[..., None] * k / 2), torch.cos(lmc[..., None] * k / 2)), -1)
    q = props[..., 2]
    B = props[..., 3] * 100
    A, Z, N = props[..., 11] * 100, props[..., 12] * 100, props[..., 13] * 100
    isn = props[..., 15] > 0.5
    be = torch.where(isn & (A > 1.5), (Z * M_P + N * M_N - m) / A.clamp_min(1), torch.zeros_like(m))
    role_oh = torch.nn.functional.one_hot(torch.as_tensor(role, device=props.device).long().expand(m.shape), 3).double()
    f = (lmc[..., None] / 4, (m < 1e-6).double()[..., None], (m / 100).clamp_max(3)[..., None], four,
         props[..., 1:2],                                              # log1p width
         torch.asinh(q)[..., None], (q / 100)[..., None],
         (torch.asinh(B) / 3)[..., None], (B / 100)[..., None],
         props[..., 4:11],                                             # Le, Lmu, Ltau, S, C, b, t
         props[..., 11:14], (torch.log1p(A.clamp_min(0)) / 6)[..., None], (be * 100)[..., None],
         props[..., 14:15],                                            # spin / 4
         props[..., 15:25],                                            # nucleus, lepton, neutrino, baryon, meson, photon,
         role_oh)                                                      # boson, antiparticle, self-conjugate, variable mass
    return torch.cat(f, -1)


F_ATTR = 3 + 2 * N_FOUR + 1 + 2 + 2 + 7 + 3 + 1 + 1 + 1 + 10 + 3      # 42
F_SLOT = F_ATTR + 2                                                   # + support (log1p fixed mass, variable)
F_KIN = 5
F_INIT = F_ATTR + F_KIN
F_S = 4 + 2 * N_FOUR


def catalog_table(catalog):
    """Per catalog class: a [n_cat, F_ATTR] (float32). Role: residual entries (catalog role 2) -> ROLE_RESIDUAL; every other
    entry (final particles, intact nuclei) -> ROLE_FINAL."""
    role = torch.where(catalog.role.long() == 2, ROLE_RESIDUAL, ROLE_FINAL)
    return attr_features(catalog.properties, catalog.reference_mass, role).float()


def set_table(a):
    _TAB.clear()
    _TAB['cpu'] = a.detach().cpu().float()


def table(dev):
    """The attribute table on dev; built lazily from the V12 catalog (data only, as en50.lepton_table) if not set."""
    k = str(dev)
    if 'cpu' not in _TAB:
        import t29
        set_table(catalog_table(t29.t21c.build().catalog))
    if k not in _TAB:
        _TAB[k] = _TAB['cpu'].to(dev)
    return _TAB[k]


def ln_mode():
    """K88Ctx output normalisation: 'affine' (k88-v1 default: LayerNorm with learned gain / bias) or 'fixed' (K88s,
    SC_K88_LN=fixed: LayerNorm without affine, i.e. a fixed unit RMS scale, no learned gains)."""
    v = os.environ.get('SC_K88_LN', 'affine')
    assert v in ('affine', 'fixed'), v
    return v


def ctx_lr_factor():
    """K88s (SC_K88S_LR=f > 0): the k88ctx tensors get their own Adam groups at f x their muP group's LR (0 = off)."""
    return float(os.environ.get('SC_K88S_LR', '0'))


def contract_record():
    """The trainer contract entry (contract['k88']). The K88s switches enter only when set, so k88-v1 records are unchanged."""
    a = table('cpu')
    import hashlib
    rec = dict(version=VERSION, f_attr=F_ATTR, f_slot=F_SLOT, f_init=F_INIT, f_s=F_S, n_classes=int(a.shape[0]),
               attr_sha256=hashlib.sha256(a.numpy().tobytes()).hexdigest())
    if ln_mode() != 'affine':
        rec['ln'] = ln_mode()
    if ctx_lr_factor() > 0:
        rec['ctx_lr'] = ctx_lr_factor()
    return rec


def split_ctx_groups(groups, mdl, factor):
    """K88s: move every k88ctx tensor out of its Adam group into a sibling group (same settings) at factor x its LR / base.
    Returns the new group list (order: each original group, then its k88ctx sibling)."""
    ids = {id(p) for n, p in mdl.named_parameters() if n.split('.')[0] == 'k88ctx'}
    assert ids and factor > 0
    out, moved = [], 0
    for gr in groups:
        keep = [p for p in gr['params'] if id(p) not in ids]
        mine = [p for p in gr['params'] if id(p) in ids]
        if keep:
            out.append(dict(gr, params=keep))
        if mine:
            out.append(dict(gr, params=mine, lr=gr['lr'] * factor, base=gr.get('base', gr['lr']) * factor,
                            name=str(gr.get('name', 'g')) + f'_k88ctx_x{factor:g}'))
            moved += len(mine)
    assert moved == len(ids), (moved, len(ids))
    return out


# ================================================================================================ initial state (data)
def cm_initial(W, m1, m2):
    """Invariant CM kinematics of a two-body initial state: (p*, E1*, E2*) from s = W^2 and the two masses (float64)."""
    W, m1, m2 = W.double(), m1.double(), m2.double()
    s = W * W
    lam = ((s - (m1 + m2) ** 2) * (s - (m1 - m2) ** 2)).clamp_min(0)
    ps = lam.sqrt() / (2 * W)
    return ps, (s + m1 * m1 - m2 * m2) / (2 * W), (s + m2 * m2 - m1 * m1) / (2 * W)


def rest_frame_parts(R, W, m1, m2):
    """General (m1 >= 0) form of rec49.lab_parts: R [..., 4] in the CM chart (particle 1 along +z) seen in the rest frame of
    initial particle 2 (m2 > 0): (p_L, p_T, |p|). For m1 = 0 it equals rec49.lab_parts (check88 REST). Not wired."""
    ps, _, E2 = cm_initial(W, m1, m2)
    R = R.double()
    pL = (E2 * R[..., 3] + ps * R[..., 0]) / m2.double()
    pT = R[..., 1:3].square().sum(-1).sqrt()
    return pL, pT, (pL.square() + pT.square()).sqrt()


def initial_inputs(bt):
    """(iraw [B, 2, F_INIT], sraw [B, F_S], memory_mask [B, 3]) from the rows' initial masses, property vectors, W and the
    projectile index (the particle along +z of the chart). No lab-frame field is read."""
    W = bt['W'].double()
    mi = bt['initial_masses'].double()
    proj = bt['projectile_index'].long()
    r = torch.arange(len(W), device=W.device)
    m1 = mi[r, proj]
    m2 = mi[r, 1 - proj]
    ps, E1, E2 = cm_initial(W, m1, m2)
    axis = torch.where(torch.arange(2, device=W.device)[None] == proj[:, None], 1.0, -1.0).double()
    Ei = torch.where(axis > 0, E1[:, None], E2[:, None])
    kin = torch.stack((torch.log(Ei.clamp_min(1e-6)) / 4, Ei / W[:, None], (torch.log(ps.clamp_min(1e-9)) / 4)[:, None].expand(-1, 2),
                       axis, torch.log(mi.clamp_min(1e-4)) / 4), -1)
    a = attr_features(bt['initial_properties'], mi, ROLE_INITIAL)
    iraw = torch.cat((a, kin), -1)
    T = (W - m1 - m2).clamp_min(1e-9)
    lT = torch.log(T)
    k = torch.arange(1, N_FOUR + 1, dtype=torch.float64, device=W.device)
    sraw = torch.cat((torch.stack((torch.log(ps.clamp_min(1e-9)), torch.log(W), lT / 4, T / W), -1),
                      torch.sin(lT[:, None] * k), torch.cos(lT[:, None] * k)), -1)
    mm = torch.cat((bt['initial_mask'].bool(), torch.ones(len(W), 1, dtype=torch.bool, device=W.device)), 1)
    return iraw, sraw, mm


@torch.no_grad()
def raw_enc(bt, Mb):
    """K88's raw encoder inputs: (slot attributes [B, Mb, F_SLOT], modes, slot mask, iraw, memory mask, sraw)."""
    classes = bt['classes'][:, :Mb].long()
    fixed = bt['fixed_mass'][:, :Mb].double()
    variable = bt['variable'][:, :Mb]
    a = table(classes.device)[classes]
    sup = torch.stack((torch.log1p(fixed), variable.double()), -1).float()
    iraw, sraw, mm = initial_inputs(bt)
    return (torch.cat((a, sup), -1), bt['modes'][:, :Mb].long(), bt['slot_mask'][:, :Mb], iraw.float(), mm, sraw.float())


def install_data(FS=None, t29=None):
    """Route fastsc.enc_inputs_mb and t29.enc_inputs through raw_enc in this process (K88 processes only). Idempotent."""
    if FS is not None and not getattr(FS.enc_inputs_mb, '_k88', False):
        T = t29 or __import__('t29')

        @torch.no_grad()
        def enc_inputs_mb(m, table_, bt, Mb):
            M = bt['slot_mask'].shape[1]
            return T.trim(bt, Mb, M), raw_enc(bt, Mb), Mb
        enc_inputs_mb._k88 = True
        FS.enc_inputs_mb = enc_inputs_mb
    if t29 is not None and not getattr(t29.enc_inputs, '_k88', False):
        @torch.no_grad()
        def enc_inputs(m, table_, tab, idx):
            bt = {k: v[idx] for k, v in tab.items() if torch.is_tensor(v)}
            M = bt['slot_mask'].shape[1]
            Mb = int(bt['slot_mask'].sum(1).max())
            return t29.trim(bt, Mb, M), raw_enc(bt, Mb), Mb
        enc_inputs._k88 = True
        t29.enc_inputs = enc_inputs


# ================================================================================================ model modules
def mlp(i, h, o, zero=False, norm=False, affine=True):
    layers = [nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o)]
    if norm:
        layers.append(nn.LayerNorm(o, elementwise_affine=affine))   # affine False (K88s): fixed unit RMS scale
    net = nn.Sequential(*layers)
    if zero:
        nn.init.zeros_(net[4].weight); nn.init.zeros_(net[4].bias)
    return net


class K88Ctx(nn.Module):
    """Raw K88 inputs -> K's encoder inputs (identity rows [B, M, cw], memory [B, 3, cw], scalars (log p*, log W))."""

    def __init__(self, cw, hidden=128, affine=True):
        super().__init__()
        self.cw = int(cw)
        self.attr_net = mlp(F_SLOT, hidden, cw, norm=True, affine=affine)
        self.init_net = mlp(F_INIT, hidden, cw, norm=True, affine=affine)
        self.s_net = mlp(F_S, hidden, cw, norm=True, affine=affine)

    def forward(self, enc):
        if isinstance(enc, Mapped88):                               # already mapped (a nested nll / sample call)
            return enc
        a, modes, slot, iraw, mm, sraw = enc
        if not (a.shape[-1] == F_SLOT and iraw.shape[-1] == F_INIT and sraw.shape[-1] == F_S):
            raise RuntimeError(f'K88 got encoder inputs that are not K88 raw inputs (slot {a.shape[-1]}, memory {iraw.shape[-1]}, '
                               f'scalars {sraw.shape[-1]}; expected {F_SLOT}, {F_INIT}, {F_S}): this process builds V12 '
                               'inputs; call k88.install_data(fastsc, t29) (or eval88.patch) before building batches')
        dt = self.attr_net[0].weight.dtype
        identity = self.attr_net(a.to(dt))
        memory = torch.cat((self.init_net(iraw.to(dt)), self.s_net(sraw.to(dt))[:, None]), 1)
        return Mapped88((identity, modes, slot, memory, mm, sraw[:, :2].to(dt)))


class Mapped88(tuple):
    """K's encoder inputs produced by K88Ctx (a marker: never mapped twice; anything else must be raw K88 inputs)."""


def _check_scalars(scalars):
    if scalars.shape[-1] != 2:
        raise RuntimeError(f'K88 encoder reached with {scalars.shape[-1]} scalar columns (expected 2): raw K88 inputs bypassed '
                           'K88Ctx (a call path that does not go through the model class nll / sample)')


class InitTok88(nn.Module):
    """The initial-state part of the per-event vector s: MLP of the 3 (masked) memory tokens."""

    def __init__(self, cw, width, n_mem=3):
        super().__init__()
        self.n_mem = n_mem
        self.net = nn.Sequential(nn.Linear(n_mem * cw, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, memory, memory_mask):
        assert memory.shape[1] == self.n_mem
        return self.net((memory * memory_mask[..., None].to(memory)).flatten(1))


def _forward88(self, identity, modes, slot, memory, memory_mask, scalars):
    """BRCEncoder.forward + init_tok in s (as k85's _forward85)."""
    B, M = modes.shape
    count = slot.sum(1)
    dep = torch.arange(M, device=modes.device)[None] == (count - 1)[:, None]
    rank = self.rank(torch.arange(M, device=modes.device))[None].expand(B, -1, -1)
    role = torch.where(dep[..., None], self.dependent_role[None, None], rank)
    _check_scalars(scalars)
    s = self.scalar(scalars.to(identity)) + self.init_tok(memory.to(identity), memory_mask)
    query = self.identity_proj(identity) + role + self.mode(modes) + s[:, None]
    h = self.decoder(query, self.memory_proj(memory), tgt_key_padding_mask=~slot, memory_key_padding_mask=~memory_mask)
    return self.norm(h), s


_CE0 = {}


def _count_encode88(encoder, enc, classes):
    """chooser63.count_encode + init_tok in s when the encoder carries one (else the original function)."""
    import chooser63 as CH
    if not hasattr(encoder, 'init_tok'):
        return _CE0['f'](encoder, enc, classes)
    identity, modes, slot, memory, memory_mask, scalars = enc
    perm, inv = CH.canon_perm(classes[:, :modes.shape[1]], slot)
    idc, mdc, slc = CH._take(identity, perm), CH._take(modes, perm), CH._take(slot, perm)
    dep = CH.remnant_mask(slc)
    role = torch.where(dep[..., None], encoder.dependent_role[None, None], torch.zeros_like(encoder.dependent_role)[None, None])
    _check_scalars(scalars)
    s = encoder.scalar(scalars.to(identity)) + encoder.init_tok(memory.to(identity), memory_mask)
    query = encoder.identity_proj(idc) + role + encoder.mode(mdc) + s[:, None]
    h = encoder.decoder(query, encoder.memory_proj(memory), tgt_key_padding_mask=~slc, memory_key_padding_mask=~memory_mask)
    return CH._take(encoder.norm(h), inv), s


def _patch_count_encode():
    import chooser63 as CH
    if getattr(CH.count_encode, '_k88', False) or getattr(CH.count_encode, '_k85', False):
        return
    _CE0['f'] = CH.count_encode
    _count_encode88._k88 = True
    CH.count_encode = _count_encode88


# ------------------------------------------------------------------------------------------------ groups (deep sets)
def group_structure(dev='cpu'):
    """VOC group classes as member lists over SPECIES CODES (bld61 / cmp62): per code a representative attribute row (the
    first role-0 catalog class with that code; codes that merge classes, e.g. K0 / K0bar / K0L, take the first: a stated
    approximation of the vocabulary, not of K88), direct members [NC, Dmax], inner multisets [NI, Imax], class -> inner."""
    import bld61
    import cmp62 as CM62
    CM62.ensure()
    spc = bld61.spc_table('cpu').long()
    A = table('cpu')
    rep = torch.zeros(CM62.NSP, F_ATTR)
    for k in range(CM62.NSP):
        hit = (spc == k).nonzero().flatten()
        if len(hit):
            rep[k] = A[hit[0]]
    NC, NI = CM62.NCLS, CM62.NIN

    def pad(lists):
        L = max(1, max((len(x) for x in lists), default=1))
        idx = torch.zeros(len(lists), L, dtype=torch.long)
        msk = torch.zeros(len(lists), L, dtype=torch.bool)
        for i, x in enumerate(lists):
            idx[i, :len(x)] = torch.tensor([int(v) for v in x], dtype=torch.long)
            msk[i, :len(x)] = True
        return idx, msk
    d_idx, d_msk = pad([CM62.CLASSES[c]['direct'] for c in range(NC)])
    i_idx, i_msk = pad([list(CM62.INNERS[i]) for i in range(NI)]) if NI else (torch.zeros(0, 1, dtype=torch.long), torch.zeros(0, 1, dtype=torch.bool))
    ci_idx, ci_msk = pad([CM62.CLASSES[c]['inner_idx'] for c in range(NC)])
    return {k: v.to(dev) for k, v in dict(rep=rep, d_idx=d_idx, d_msk=d_msk, i_idx=i_idx, i_msk=i_msk, ci_idx=ci_idx,
                                          ci_msk=ci_msk).items()}


class GroupEmb88(nn.Module):
    """Deep-set embeddings of the group classes [NC, d] and of the inner multisets [NI, d] from member attributes."""

    def __init__(self, gs, d=64, hidden=128):
        super().__init__()
        for k, v in gs.items():
            self.register_buffer(k, v.clone(), persistent=False)
        self.phi = mlp(F_ATTR, hidden, d)
        self.rho_in = mlp(d, hidden, d)
        self.rho = mlp(d, hidden, d)

    def forward(self):
        e = self.phi(self.rep)                                         # [NSP, d]

        def pool(idx, msk):
            return (e[idx] * msk[..., None].to(e)).sum(1)
        inner = self.rho_in(pool(self.i_idx, self.i_msk)) if self.i_idx.shape[0] else e[:0]
        top = pool(self.d_idx, self.d_msk)
        if inner.shape[0]:
            top = top + (inner[self.ci_idx] * self.ci_msk[..., None].to(e)).sum(1)
        return self.rho(top), inner


class XCls88(nn.Module):
    """Replacement of pret62's xcls62 (nn.Embedding(NC + NI, out)): index -> deep-set class / inner embedding, zero start."""

    def __init__(self, gs, out, d=64):
        super().__init__()
        self.g = GroupEmb88(gs, d=d)
        self.out = nn.Linear(d, out)
        nn.init.zeros_(self.out.weight); nn.init.zeros_(self.out.bias)

    def forward(self, idx):
        top, inner = self.g()
        return self.out(torch.cat((top, inner), 0))[idx]


class Chooser88(nn.Module):
    """Attribute-scored chooser with chooser63.Chooser's interface (feat -> logits [N, n_types + n_extra], float64)."""

    def __init__(self, ch, n_tok, gs, d_sum=64, d_key=64, rank=64, hidden=None, seed=SEED + 63):
        super().__init__()
        self.n_types, self.n_extra = int(ch.n_types), int(ch.n_extra)
        n_in0 = ch.trunk[0].in_features
        hidden = hidden or ch.trunk[0].out_features
        self.off = n_in0 - self.n_types - 2 - 2 * n_tok            # chooser63.n_inputs: ... + counts + 2 + n_tok + n_s
        dev = ch.trunk[0].weight.device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.trunk = nn.Sequential(nn.Linear(n_in0 - self.n_types + d_sum, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
            self.phi = mlp(F_ATTR, 128, d_sum)                     # count summary
            self.psi = mlp(F_ATTR, 128, d_key)                     # option keys
            self.U = nn.Linear(hidden, rank, bias=False)
            self.key = nn.Linear(d_key, rank, bias=False)
            self.beta = nn.Linear(hidden, 1)
            self.bias_sp = nn.Linear(d_key, 1)
            if self.n_extra:
                self.grp = GroupEmb88(gs, d=d_key)
                self.Ug = nn.Linear(hidden, rank, bias=False)
                self.keyg = nn.Linear(d_key, rank, bias=False)
                self.bias_g = nn.Linear(d_key, 1)
        zero = [self.U.weight, self.beta.weight, self.beta.bias, self.bias_sp.weight, self.bias_sp.bias]
        if self.n_extra:
            zero += [self.Ug.weight, self.bias_g.weight, self.bias_g.bias]
        for p in zero:
            nn.init.zeros_(p)
        self.to(dev)

    def forward(self, feat):
        o, NT = self.off, self.n_types
        lc = feat[:, o:o + NT]                                       # log1p(remaining counts) per class
        A = table(feat.device)[:NT].to(feat)
        S = lc @ self.phi(A)
        h = self.trunk(torch.cat((feat[:, :o], feat[:, o + NT:], S), -1))
        E = self.psi(A)
        out = self.U(h) @ self.key(E).t() + self.beta(h) * lc + self.bias_sp(E).t()
        if self.n_extra:
            G, _ = self.grp()
            out = torch.cat((out, self.Ug(h) @ self.keyg(G).t() + self.bias_g(G).t()), -1)
        return out.double()


# ================================================================================================ install
_CLS = {}


def k88_class(base):
    """Subclass of K's class whose nll and sample map raw K88 inputs through self.k88ctx, then call the base class.
    Class level, not instance level: the trainer's validation calls type(mdl).nll(mdl, enc, geo) (trainsc65 vnll), which
    bypassed an instance attribute (the 16 Nov smoke crash, job 61374692). Nested calls pass the Mapped88 tuple through.
    The name keeps the base name as prefix (class-name tests in the eval tools use prefixes)."""
    if getattr(base, '_k88cls', False):
        return base
    if base in _CLS:
        return _CLS[base]

    class K88(base):
        _k88cls = True

        def nll(self, enc, geo, *a, **kw):
            return super().nll(self.k88ctx(enc), geo, *a, **kw)

        def sample(self, enc, chart, *a, **kw):
            return super().sample(self.k88ctx(enc), chart, *a, **kw)
    K88.__name__ = K88.__qualname__ = base.__name__ + 'K88'
    K88.__module__ = base.__module__
    _CLS[base] = K88
    return K88


def install(mdl, catalog, seed=SEED, ln=None):
    """K88 on a built O65B K (before stab70 / the optimiser): K88Ctx, init_tok, Chooser88, XCls88; the model's class becomes
    k88_class(its class), whose nll / sample map raw inputs. The new modules are built under a forked RNG (the caller's stream continues as without K88). Returns
    the model. The process must also run install_data (raw inputs from the batch builder)."""
    set_table(catalog_table(catalog))
    enc = mdl.encoder
    cw, width = enc.memory_proj.in_features, enc.memory_proj.out_features
    dev = enc.memory_proj.weight.device
    gs = group_structure('cpu')
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        ln = ln or ln_mode()                       # K88s: 'fixed' (no learned LayerNorm gains); default from SC_K88_LN
        ctx = K88Ctx(cw, affine=(ln == 'affine'))
        tok = InitTok88(cw, width)
        xo = mdl.xcls62.weight.shape[1] if hasattr(mdl, 'xcls62') else None
        xc = XCls88(gs, xo) if xo else None
    mdl.add_module('k88ctx', ctx.to(dev))
    enc.add_module('init_tok', tok.to(dev))
    enc.forward = types.MethodType(_forward88, enc)
    _patch_count_encode()
    n_tok = int(enc.norm.normalized_shape[0])
    mdl.ch63 = Chooser88(mdl.ch63, n_tok, gs)
    if xc is not None:
        mdl.xcls62 = xc.to(dev)
    mdl.__class__ = k88_class(type(mdl))          # nll / sample map raw inputs at the CLASS level (see k88_class)
    mdl.k88 = VERSION
    mdl.k88_ln = ln
    return mdl


def per_class_params(mdl, n_types=277, n_grp=(35, 41)):
    """Parameter tensors with a dimension equal to a class count (the census of check88)."""
    sizes = {n_types, *n_grp}
    return [(n, tuple(p.shape)) for n, p in mdl.named_parameters() if any(s in sizes for s in p.shape)]
