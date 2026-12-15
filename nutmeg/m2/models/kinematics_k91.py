"""Native flat KinematicsGeneratorK91 (O65B + K90 + K91 + precision91 v9 + ZScalar).

Strips all 12 dead O65B cluster/TR parameters (701,954 floats) and removes the
duplicate ``zp_map`` child registration while keeping all 213 live K keys
(including ``qout_head.*`` and all 4 int64 policy buffers) with exact names for
v0.0/v0.1 checkpoint compatibility, TangentBasis, and LoRA adapters.
"""
from __future__ import annotations

import math
from typing import Any

import torch
import torch.nn as nn

from ..brc import fourier, mol_split
from ..charts import chart91 as H
from ..charts.c2f import C2FHead
from ..charts.distributions import (
    RMSInLinear,
    equivariant_vm91,
    free_vm91,
    log_vm_mix91,
    tmol_log_prob,
)
from ..charts.geom_base import D_E_50, D_REC, D_W_50, N_FREQ_Q, N_G, b_fourier, b_scalar, tf_budget
from ..geometry.composite_vocab import N_ROLE, N_X, NCLS, NIN, spc_table
from ..geometry.masks import DEFAULT_SLOT_CAP, validate_slot_cap
from ..qmax import DEFAULT_QMAX, validate_qmax
from .k91_nll import grid91_score, k91_nll, nll51_forward, qfeat, ref_vec, sigmean, terms61_forward
from .k91_sampler import k91_sample
from .trunk90 import (
    N_TYPES,
    BRCEncoder,
    CausalTrunk90,
    Chooser,
    TargetedLargeTrunk90,
    _FastChooserLogp,
)
from .zmap import Injection, z_of_payload

N_EXTRA: int = 4
N_QF: int = 1 + 2 * N_FREQ_Q + 2

DEFAULT_LOC: tuple[float, float] = (2.9557791136709564, 2.845755939552883)
DEFAULT_SCALE: tuple[float, float] = (2.493754982902718, 4.0768896749774415)

DEAD_O65B_KEYS: frozenset[str] = frozenset(
    {
        "pair_in_cl.weight",
        "pair_in_cl.bias",
        "pair_in_tr.weight",
        "pair_in_tr.bias",
        "ptr_tr.weight",
        "ptr_tr.bias",
        "tr_e.weight",
        "tr_e.bias",
        "tr_o.weight",
        "tr_o.bias",
        "tr_bit.weight",
        "tr_bit.bias",
    }
)

K_BACKBONE_SPECS: dict[str, dict[str, int]] = {
    "base": dict(
        ctx_width=128,
        ctx_heads=4,
        ctx_layers=2,
        trunk_dim=256,
        trunk_layers=4,
        trunk_heads=8,
        trunk_ff_mult=4,
        z_hidden=0,
    ),
    "large": dict(
        ctx_width=256,
        ctx_heads=8,
        ctx_layers=3,
        trunk_dim=512,
        trunk_layers=6,
        trunk_heads=8,
        trunk_ff_mult=4,
        z_hidden=128,
    ),
}


def _mlp(in_dim: int, hid: int, out_dim: int, *, rms_n: int | None = None) -> nn.Sequential:
    lin0: nn.Linear = RMSInLinear(in_dim, hid, n_norm70=rms_n) if rms_n is not None else nn.Linear(in_dim, hid)
    return nn.Sequential(lin0, nn.SiLU(), nn.Linear(hid, hid), nn.SiLU(), nn.Linear(hid, out_dim))


class KinematicsGeneratorK91(nn.Module):
    """Flat, standalone K91 kinematics generator (zero _runtime, zero global singletons)."""

    k90 = True
    k90_mem = True
    partners = True
    clusters = False
    no_tr = True
    z_mode = "mol_dep_c2f"
    c2f_v2 = True
    phi_flow_on = False
    az91_mode = "vm"
    e50 = True
    w50 = True
    cmp_on = True
    xscls_on = True
    c63 = True
    count_enc = True
    t70_tanh = True
    t70_dmax = 300.0
    _mol_split = staticmethod(mol_split)

    def __init__(
        self,
        *,
        zmap: nn.Module,
        context_width: int = 128,
        slot_cap: int = DEFAULT_SLOT_CAP,
        n_modes: int = 2,
        qmax: float = DEFAULT_QMAX,
        k_backbone: str = "base",
        width: int = 128,
        hidden: int = 1024,
        gru_dim: int = 256,
        encoder_layers: int = 2,
        encoder_heads: int = 4,
        xi_hidden: int = 1024,
        pair_hidden: int = 512,
        q_hidden: int = 768,
        ch_hidden: int = 512,
        components: int = 64,
        plain_vm: int = 16,
        y_comp: int = 16,
        psi_comp: int = 8,
        dir_comp: int = 16,
        dir_vm: int = 8,
        loc: tuple[float, float] = DEFAULT_LOC,
        scale: tuple[float, float] = DEFAULT_SCALE,
        scales: dict[str, float] | None = None,
        seed: int = 1,
        device: str | torch.device = "cpu",
    ):
        super().__init__()
        if k_backbone not in K_BACKBONE_SPECS:
            raise ValueError(f"Unknown k_backbone={k_backbone!r}; expected one of {sorted(K_BACKBONE_SPECS)}")
        cap = validate_slot_cap(slot_cap)
        qmax_val = validate_qmax(qmax)
        spec = K_BACKBONE_SPECS[k_backbone]
        dev = torch.device(device)

        self.slot_cap = cap
        self.qmax = qmax_val
        self._qmax = qmax_val
        self._k_backbone = str(k_backbone)
        self.force_plain = False
        self.mask_classes = False
        self.components = int(components)
        self.vm = int(plain_vm)
        self.plain_vm91 = int(plain_vm)
        self.y_comp = int(y_comp)
        self.psi_comp = int(psi_comp)
        self.dir_comp = int(dir_comp)
        self.dir_vm = int(dir_vm)
        self.chart91_scales = dict(H.DEFAULT_SCALES if scales is None else scales)
        self.precision91 = dict(H.PRECISION91_V9_RECORD)

        self.register_buffer("loc", torch.tensor(loc, dtype=torch.float32))
        self.register_buffer("scale", torch.tensor(scale, dtype=torch.float32))
        self.register_buffer("chart91_tag", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("topology91_tag", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("open_remnant91_tag", torch.tensor(1, dtype=torch.int64))
        self.register_buffer("precision91_tag", torch.tensor(9, dtype=torch.int64))

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.encoder = BRCEncoder(
                context_width,
                DEFAULT_SLOT_CAP,
                n_modes,
                width=width,
                heads=encoder_heads,
                layers=encoder_layers,
            )
            self.step = nn.Embedding(DEFAULT_SLOT_CAP, width)
            self.role = nn.Embedding(3, width)

            self.n_in_v3 = 3 * width + 4 + 3
            n_gru_in = self.n_in_v3 + N_EXTRA + D_REC + D_E_50 + D_W_50
            fz = 1 + 2 * 6
            self.head_c = _mlp(gru_dim + fz + 2, hidden, 3 * components, rms_n=gru_dim)
            self.head_z = _mlp(gru_dim, hidden, 3 * components, rms_n=gru_dim)
            self.xi_head = C2FHead(
                gru_dim, K=32, D=3, s=1e-3, xi_min=-40.0, xi_max=qmax_val, hidden=xi_hidden, edge_features=True, overlap_offset=True
            )
            self.xi_head.mlp[0] = RMSInLinear(
                self.xi_head.mlp[0].in_features, self.xi_head.mlp[0].out_features, n_norm70=gru_dim
            )
            self.att_q = nn.Linear(gru_dim, 32)
            self.att_k = nn.Linear(width + 3, 32)
            self.phi_head = _mlp(gru_dim + fz + 2, 256, plain_vm * 8, rms_n=gru_dim)
            with torch.no_grad():
                self.phi_head[-1].weight.mul_(0.1)
                bias = self.phi_head[-1].bias.view(plain_vm, 8)
                bias.zero_()
                ang = torch.arange(plain_vm, dtype=bias.dtype) * (2.0 * math.pi / plain_vm)
                bias[:, 6] = ang.cos()
                bias[:, 7] = ang.sin()

            self.sig = nn.Linear(context_width, width)
            self.pair_in = nn.Linear(gru_dim + 3 * width + N_G, pair_hidden)
            self.pair_net = nn.Sequential(nn.SiLU(), nn.Linear(pair_hidden, pair_hidden), nn.SiLU())
            self.ptr = nn.Linear(pair_hidden, 1)
            self.ptr0 = _mlp(gru_dim, 128, 1)
            with torch.no_grad():
                for lin in (self.ptr, self.ptr0[-1]):
                    lin.weight.mul_(0.01)
                    lin.bias.zero_()

            self.q_head = C2FHead(
                pair_hidden, K=32, D=3, s=1e-3, xi_min=0.0, xi_max=qmax_val, hidden=q_hidden, edge_features=True, overlap_offset=True
            )
            self.y_head = _mlp(pair_hidden + N_QF, 256, 3 * y_comp)
            self.psi_head = _mlp(pair_hidden + N_QF + 1, 256, 4 * psi_comp)
            self.dir_role = nn.Embedding(3, 16)
            self.dir_c = _mlp(pair_hidden + 16 + 2 + 3, 256, 3 * dir_comp)
            self.dir_phi = _mlp(pair_hidden + 16 + 2 + 3 + fz, 256, dir_vm * 8)
            for head in (self.y_head, self.dir_c):
                with torch.no_grad():
                    k = head[-1].bias.shape[0] // 3
                    head[-1].weight.mul_(0.01)
                    head[-1].bias.zero_()
                    head[-1].bias[k : 2 * k] = torch.linspace(-3.0, 3.0, k)
                    head[-1].bias[2 * k :] = math.log(0.5)

            # Preserved per UQ / LoRA contract (#78): qout_head stays; 12 dead O65B layers stripped!
            self.qout_head = C2FHead(
                pair_hidden, K=32, D=3, s=1e-3, xi_min=0.0, xi_max=qmax_val, hidden=q_hidden, edge_features=True, overlap_offset=True
            )

            self.role59 = nn.Sequential(nn.Linear(gru_dim + N_ROLE, 256), nn.SiLU(), nn.Linear(256, gru_dim))
            self.xin59 = RMSInLinear(gru_dim + 3 * width + N_X, pair_hidden, n_norm70=gru_dim)
            self.xs_head = C2FHead(
                pair_hidden, K=32, D=4, s=1e-3, xi_min=0.0, xi_max=qmax_val, hidden=q_hidden, edge_features=True, overlap_offset=True
            )
            self.xcls62 = nn.Embedding(NCLS + NIN, pair_hidden)
            with torch.no_grad():
                self.role59[-1].weight.zero_()
                self.role59[-1].bias.zero_()
                self.xcls62.weight.zero_()

        self.ch63 = Chooser(gru_dim, width, width, n_types=N_TYPES, n_extra=NCLS, hidden=ch_hidden)

        if k_backbone == "large":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(73000 + int(seed))
                self.gru: nn.Module = TargetedLargeTrunk90(
                    input_size=n_gru_in,
                    hidden_size=gru_dim,
                    d_trunk=int(spec["trunk_dim"]),
                    s_cols=(2 * width, 3 * width),
                    s_width=width,
                    mem_width=int(context_width),
                    n_mem=3,
                    layers=int(spec["trunk_layers"]),
                    heads=int(spec["trunk_heads"]),
                    ff_mult=int(spec["trunk_ff_mult"]),
                    zdim=int(zmap.zdim),
                    z_hidden=int(spec["z_hidden"]),
                )
        else:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(9001)
                self.gru = CausalTrunk90(
                    input_size=n_gru_in,
                    hidden_size=gru_dim,
                    s_cols=(2 * width, 3 * width),
                    s_width=width,
                    mem_width=int(context_width),
                    n_mem=3,
                    layers=int(spec["trunk_layers"]),
                    heads=int(spec["trunk_heads"]),
                    ff_mult=int(spec["trunk_ff_mult"]),
                )

        # Zero-pad step and encoder.rank for elevated slot_cap (64 / 120) without changing base RNG.
        if cap > DEFAULT_SLOT_CAP:
            self._extend_capacity(cap)

        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(71000 + int(seed))
            self.zp_inj = Injection(int(zmap.zdim), width)

        # Store zmap outside _modules so state_dict() NEVER duplicates zmap under kinematics.zp_map.*!
        self.__dict__["_zp_map"] = zmap
        self.encoder.scalar.__dict__["_zp"] = (zmap, self.zp_inj)
        self._spc: torch.Tensor | None = spc_table(dev)

        self.to(dev)
        self._register_compat_hooks()

    def _extend_capacity(self, new_cap: int) -> None:
        old_step = self.step
        if old_step.num_embeddings < new_cap:
            new_step = nn.Embedding(new_cap, old_step.embedding_dim, device=old_step.weight.device, dtype=old_step.weight.dtype)
            with torch.no_grad():
                new_step.weight.zero_()
                new_step.weight[: old_step.num_embeddings].copy_(old_step.weight)
            self.step = new_step
        old_rank = self.encoder.rank
        if old_rank.num_embeddings < new_cap:
            new_rank = nn.Embedding(new_cap, old_rank.embedding_dim, device=old_rank.weight.device, dtype=old_rank.weight.dtype)
            with torch.no_grad():
                new_rank.weight.zero_()
                new_rank.weight[: old_rank.num_embeddings].copy_(old_rank.weight)
            self.encoder.rank = new_rank

    def _register_compat_hooks(self) -> None:
        def _k_v0_pre_load(
            mod: "KinematicsGeneratorK91",
            state_dict: dict[str, Any],
            prefix: str,
            local_metadata: Any,
            strict: bool,
            missing_keys: list[str],
            unexpected_keys: list[str],
            error_msgs: list[str],
        ) -> None:
            if not state_dict:
                return
            # Strip 12 dead O65B keys and legacy duplicate zp_map.* keys transparently.
            for dead_k in DEAD_O65B_KEYS:
                state_dict.pop(prefix + dead_k, None)
            zm_pref = prefix + "zp_map."
            for k in [key for key in state_dict if key.startswith(zm_pref)]:
                state_dict.pop(k, None)
            # Validate all 4 policy tags (matches k91._register_policy_tag contract).
            for tag_k, expected in (
                ("chart91_tag", 1),
                ("topology91_tag", 1),
                ("open_remnant91_tag", 1),
                ("precision91_tag", 9),
            ):
                full_k = prefix + tag_k
                if full_k in state_dict:
                    tag = state_dict[full_k]
                    if not isinstance(tag, torch.Tensor) or tag.ndim != 0 or tag.dtype != torch.int64 or int(tag.item()) != expected:
                        error_msgs.append(f"invalid {tag_k} for the checkpoint policy: expected int64 scalar {expected}")

        self._register_load_state_dict_pre_hook(_k_v0_pre_load, with_module=True)

    @property
    def zp_map(self) -> nn.Module:
        return self.__dict__["_zp_map"]

    @zp_map.setter
    def zp_map(self, value: nn.Module) -> None:
        self.__dict__["_zp_map"] = value
        self.encoder.scalar.__dict__["_zp"] = (value, self.zp_inj)

    @property
    def dt(self) -> torch.dtype:
        return self.step.weight.dtype

    def enable_fast_paths(
        self,
        *,
        compile_trunk: bool = False,
        compile_chooser: bool = False,
        use_bf16_trunk: bool = False,
    ) -> None:
        if hasattr(self.gru, "enable_fast_blocks"):
            self.gru.enable_fast_blocks(compile_trunk=compile_trunk, use_bf16=use_bf16_trunk)
        fast_ch = _FastChooserLogp(self.ch63, mask_classes=self.mask_classes, dt=self.dt)
        self.__dict__["_m2_fast_chooser"] = fast_ch
        self.__dict__["_m2_fast_chooser_exec"] = (
            torch.compile(fast_ch, dynamic=True) if (compile_chooser and self.step.weight.is_cuda) else fast_ch
        )

    def std_z(self, z: torch.Tensor) -> torch.Tensor:
        return (z - self.loc[0].double()) / self.scale[0].double()

    def std_c(self, c: torch.Tensor) -> torch.Tensor:
        return (c - self.loc[1].double()) / self.scale[1].double()

    def absent(self) -> tuple[float, float]:
        return float(-self.loc[0] / self.scale[0]), float(-self.loc[1] / self.scale[1])

    def k90_memory(self, enc: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        return (enc[3], enc[4]) if self.k90_mem else (None, None)

    def _extract_trunk_z(self, enc: tuple[torch.Tensor, ...]) -> torch.Tensor | None:
        if self._k_backbone != "large":
            return None
        scalars = enc[5]
        n0 = int(self.encoder.scalar[0].in_features)
        if torch.is_tensor(scalars) and scalars.shape[-1] > n0:
            return z_of_payload(self.zp_map, scalars[..., n0:].float())
        return None

    def _call_trunk(
        self,
        xin: torch.Tensor,
        hx: dict[str, Any] | None,
        mem: torch.Tensor | None,
        mem_mask: torch.Tensor | None,
        *,
        z_vec: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, dict[str, Any] | None]:
        if isinstance(self.gru, TargetedLargeTrunk90):
            return self.gru(xin, hx, mem, mem_mask, z_vec=z_vec)
        return self.gru(xin, hx, mem, mem_mask)

    def _frame_tf(self, geo: dict[str, Any]) -> torch.Tensor:
        f = geo["frame"].double().clone()
        f[..., 0] = b_scalar(tf_budget(geo))
        return f

    def _x50_tf(self, geo: dict[str, Any]) -> torch.Tensor:
        parts = []
        if self.e50:
            fe = b_fourier(tf_budget(geo))
            parts.append(torch.where(geo["act"][..., None], fe, torch.zeros_like(fe)))
        if self.w50:
            parts.append(geo["wl50"].double())
        return torch.cat(parts, dim=-1)

    def _rec_gru_seq(self, x: torch.Tensor, geo: dict[str, Any], enc: tuple[torch.Tensor, ...]) -> tuple[torch.Tensor, Any]:
        f_extra = torch.cat((geo["rec"].double(), self._x50_tf(geo).double()), dim=-1)
        mem, mem_mask = self.k90_memory(enc)
        return self._call_trunk(torch.cat((x, f_extra.to(self.dt)), dim=-1), None, mem, mem_mask, z_vec=self._extract_trunk_z(enc))

    def gru_inputs(self, tokens, s, zs, cs, zpres, cpres, frame_t, ref_w, ref_rho, phirel) -> torch.Tensor:
        b_size, m_slots, _ = tokens.shape
        prev = torch.stack((zs, cs, zpres.to(zs), cpres.to(zs)), dim=-1)
        prev = torch.cat((torch.zeros_like(prev[:, :1]), prev[:, :-1]), dim=1)
        step = self.step(torch.arange(m_slots, device=tokens.device))[None].expand(b_size, -1, -1)
        pr = torch.stack((torch.cos(phirel), torch.sin(phirel)), dim=-1).to(zs)
        pr = torch.cat((torch.zeros_like(pr[:, :1]), pr[:, :-1]), dim=1)
        extra = torch.cat((ref_w[..., None].to(zs), (torch.log(ref_rho + 1e-6) / 5.0)[..., None].to(zs), pr), dim=-1)
        x = torch.cat(
            (tokens + self.role(torch.zeros(b_size, m_slots, dtype=torch.long, device=tokens.device)), step, s[:, None].expand(-1, m_slots, -1), prev.to(self.dt), frame_t.to(self.dt)),
            dim=-1,
        )
        return torch.cat((x, extra.to(self.dt)), dim=-1)

    def c_input(self, g: torch.Tensor, zs: torch.Tensor, log_y: torch.Tensor) -> torch.Tensor:
        return torch.cat((g, fourier(zs.to(self.dt)), log_y.to(self.dt)[..., None], torch.zeros_like(log_y).to(self.dt)[..., None]), dim=-1)

    def pool(self, g, tok_i, feats_i, dir_i, valid) -> torch.Tensor:
        q = self.att_q(g)
        k = self.att_k(torch.cat((tok_i, feats_i.to(self.dt)), dim=-1))
        a = (k * q[:, None]).sum(-1) / math.sqrt(q.shape[-1])
        a = a.masked_fill(~valid, -1e9)
        w = torch.softmax(a, -1) * valid.any(-1, keepdim=True)
        return (w[..., None] * dir_i.to(self.dt)).sum(-2)

    def phi_params(self, g, zs, cs, ref, refw, pool):
        o = self.phi_head(torch.cat((g, fourier(zs.to(self.dt)), cs.to(self.dt)[..., None], refw.to(self.dt)[..., None]), dim=-1))
        return equivariant_vm91(o.unflatten(-1, (self.plain_vm91, 8)), ref.to(self.dt), pool.to(self.dt))

    def pair_h(self, g, sig_i, sig_k, gf) -> torch.Tensor:
        return self.pair_net(self.pair_in(torch.cat((g, sig_i, sig_k, sig_i * sig_k, gf.to(self.dt)), dim=-1)))

    def y_params(self, h, qf):
        return mol_split(self.y_head(torch.cat((h, qf.to(self.dt)), dim=-1)), self.y_comp)

    def psi_params(self, h, qf, t):
        o = self.psi_head(torch.cat((h, qf.to(self.dt), (t / 10.0).to(self.dt)[..., None]), dim=-1))
        return free_vm91(o.unflatten(-1, (self.psi_comp, 4)))

    def dir_params(self, h, role: int, log_y, refw, extra, ref, cs=None):
        r = self.dir_role(torch.full(h.shape[:-1], role, dtype=torch.long, device=h.device))
        base = torch.cat((h, r, (log_y / 5.0).to(self.dt)[..., None], refw.to(self.dt)[..., None], extra.to(self.dt)), dim=-1)
        cpar = mol_split(self.dir_c(base), self.dir_comp)
        if cs is None:
            return cpar, None
        o = self.dir_phi(torch.cat((base, fourier(cs.to(self.dt))), dim=-1))
        return cpar, equivariant_vm91(o.unflatten(-1, (self.dir_vm, 8)), ref.to(self.dt))

    def _grole(self, g: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
        off = self.role59(torch.cat((g, role.to(self.dt)), dim=-1))
        return g + torch.tanh(off) if self.t70_tanh else g + off

    def _hX(self, gt, sig, b, j, xbits, gbits, xfeat, m_slots: int, *, cls: torch.Tensor) -> torch.Tensor:
        x = torch.cat((gt, sigmean(sig, b, xbits, m_slots), sigmean(sig, b, gbits, m_slots), sig[b, j], xfeat.to(self.dt)), dim=-1)
        return self.pair_net(self.xin59(x) + self.xcls62(cls))

    def _xcls_tf(self, c: dict[str, Any], key: str, k_: torch.Tensor) -> torch.Tensor:
        cl = c[key][k_]
        assert bool((cl >= 0).all()), f"Composite term without class: {key}"
        return cl

    _grid91 = staticmethod(grid91_score)

    def _z91(self, g, relative, origin, lo, hi) -> torch.Tensor:
        scale = self.scale[0].double()
        logits, loc, ls = mol_split(self.head_z(g), self.components)
        params = logits, loc.double() - self.std_z(origin)[..., None], ls
        return tmol_log_prob(relative / scale, params, lo / scale, hi / scale) - scale.log()

    def _c91(self, g, zs, cs, log_y, lo, hi, ok=None) -> torch.Tensor:
        low, high = self.std_c(lo), self.std_c(hi)
        if ok is not None:
            low, high = torch.where(ok, low, -1.0), torch.where(ok, high, 1.0)
        params = mol_split(self.head_c(self.c_input(g, zs, log_y)), self.components)
        return tmol_log_prob(cs, params, low, high) - self.scale[1].double().log()

    def _pair_logf(self, h, q_v, qlo, qhi, t, psi, fixed, tlo, thi, q_phys, lo_phys, hi_phys, left, right, width):
        lq, valid = self._grid91(self.q_head, h, q_v, qlo, qhi, left, right, width)
        qf = qfeat(q_phys, lo_phys, hi_phys, qmax=float(self.qmax))
        et = torch.where(fixed, 0.0, t)
        low, high = torch.where(fixed, -1.0, tlo), torch.where(fixed, 1.0, thi)
        ly = tmol_log_prob(et, self.y_params(h, qf), low, high)
        lpsi = log_vm_mix91(psi, *self.psi_params(h, qf, et))
        return torch.where(valid, lq, -torch.inf) + torch.where(fixed, 0.0, ly) + lpsi, None

    def _dir_logf(self, h, role: int, u, phi, c, log_y, refp, refr, extra) -> torch.Tensor:
        ref, refw = ref_vec(refp, refr)
        cs = self.std_c(c)
        cpar, ppar = self.dir_params(h, role, log_y, refw, extra, ref, cs=cs)
        lo, hi = H.polar_window(log_y.exp(), self.chart91_scales["e"])
        lc = tmol_log_prob(cs, cpar, self.std_c(lo), self.std_c(hi)) - self.scale[1].double().log()
        return lc + log_vm_mix91(phi, *ppar)

    def _split_logf(self, gt, zs, cs, log_y, refp, refr, phi, lo, hi) -> torch.Tensor:
        lc = self._c91(gt, zs, cs, log_y, lo, hi)
        ref, refw = ref_vec(refp, refr)
        pool = gt.new_zeros(len(gt), 2)
        return lc + log_vm_mix91(phi, *self.phi_params(gt, zs, cs, ref, refw, pool))

    def _nll51(self, enc: tuple[torch.Tensor, ...], geo: dict[str, Any], aux: float = 0.0, diag: bool = False):
        return nll51_forward(self, enc, geo, aux=aux, diag=diag)

    def _terms61(self, enc: tuple[torch.Tensor, ...], geo: dict[str, Any], out: dict[str, Any], c: dict[str, Any]):
        return terms61_forward(self, enc, geo, out, c)

    def nll(self, enc: tuple[torch.Tensor, ...], geo: dict[str, Any], aux: float = 0.0, diag: bool = False):
        return k91_nll(self, enc, geo, aux=aux, diag=diag)

    @torch.no_grad()
    def sample(
        self,
        enc: tuple[torch.Tensor, ...],
        chart: dict[str, Any],
        gen_ch: torch.Generator,
        gen_x: torch.Generator,
        *args,
        gen_c63: torch.Generator | None = None,
        force63: torch.Tensor | None = None,
        canon: bool = True,
        extra_arrays: list[torch.Tensor] | None = None,
        **kwargs,
    ):
        return k91_sample(
            self,
            enc,
            chart,
            gen_ch,
            gen_x,
            gen_c63=gen_c63,
            force63=force63,
            canon=canon,
            extra_arrays=extra_arrays,
            **kwargs,
        )


__all__ = [
    "DEAD_O65B_KEYS",
    "DEFAULT_LOC",
    "DEFAULT_SCALE",
    "K_BACKBONE_SPECS",
    "KinematicsGeneratorK91",
]
