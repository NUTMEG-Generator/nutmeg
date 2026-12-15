"""Public unit tests for nutmeg.m2, nutmeg.data, and nutmeg.uq high-E plumbing promoted from private/tests.

Contains pure public-API unit tests only (zero ``private.*`` imports, zero reads of ``private/``,
and zero cross-test-module imports).
"""
from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn

from nutmeg.data.nuisflat import (
    NUISANCE_CONFIGS,
    NuisflatOptions,
    is_nuisflat_path,
    nuisflat_files,
    parse_nuisflat_filename,
    row_keep_mask,
)
from nutmeg.m2.builder import (
    LEGACY_GENIE_E_HI_CAP,
    STREAM_A_EXCLUDED_OOD_TUNES,
    _filter_rows_for_channel_and_forbidden,
    make_multichan_plan,
    make_registry_from_plan,
)
from nutmeg.m2.channels import (
    ARGON,
    CARBON,
    CHANNELS,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    PROTON,
    STREAM_A_E_LO,
    TARGET_INFO,
    resolve_energy_support,
    resolve_world_energy_support,
)
from nutmeg.m2.composition import (
    RateHeadM2,
    load_multichan_c_state_dict,
    log_s_interval_mass,
    make_multichan_composition,
    project_rate_head_knots_state_dict,
)
from nutmeg.m2.fast.trainer_fast import FastFlatGrad
from nutmeg.m2.fast_inference import (
    ensure_geo_chunk_on_device,
    take_geo_chunks_up_to_events,
)
from nutmeg.m2.theory_regularizers import (
    MUON_MASS_GEV,
    M2TheoryRegularizerManager,
    RateHeadTheoryRegularizer,
    TheoryPoolCache,
    TheoryRegularizerConfig,
    TwinStencilRegularizer,
    ZProbeRecipe,
    _eval_log_sigma_respecting_abs_rate,
    _make_lab_twin_np,
    apply_slot_perm,
    canonical_rule_perm,
    channel_target_a,
    collect_born_eligible_worlds,
    compute_twin_stencil_loss_from_log_sigma,
    evaluate_az_n3_on_weights,
    evaluate_born_and_cone_on_weights,
    exact_finite_ml_cone_penalty_torch,
    four_point_born_annihilator_weights,
    is_world_born_eligible,
    parse_theory_penalty_modes,
    route_event_score_gradients,
    sample_theory_z_probes,
    world_born_energy_support,
)
from nutmeg.m2.trainer import (
    DeterministicSchedule,
    ParameterEMA,
    _resolve_ddp_env,
)
from nutmeg.m2.zprime_upgrades import (
    ChannelSTermsManager,
    ObservableMDS,
    apply_zprime_convex_mixture,
)
from nutmeg.theory.born_basis import BornFreeMultiChannel
from nutmeg.uq.rate_flux import MODEL_E_MAX_GEV, C12LogSplineRateShift, ExternalFluxSpectrum

PUBLIC_REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_test_born_op(
    kin: dict[str, np.ndarray],
    w0: np.ndarray,
    *,
    channel: str = "nu14_Ar40",
    e_lo: float = 0.2,
    e_hi: float = 9.0,
    k_max: int = 6,
    min_cell_events: int = 40,
    q_step: float = 0.15,
    w_step: float = 0.10,
) -> BornFreeMultiChannel:
    proj, _ = CHANNELS[channel]
    return BornFreeMultiChannel(
        kin["e_nu"],
        kin["q_mag"],
        kin["omega"],
        proj_pdg=int(proj),
        target_A=channel_target_a(channel),
        is_cc=kin["is_cc"],
        flux="flat",
        base_weights=w0,
        k_max=int(k_max),
        dq_fine=float(q_step),
        dw_fine=float(w_step),
        parent_factor=1,
        n_min=float(min_cell_events),
        e_min=float(e_lo),
        e_max=float(e_hi),
        mode="rate_coupled",
        allow_high_e_beyond_9_gev=bool(e_hi > 9.0),
    )



# ===========================================================================


# Shared CPU M2 test environment & helpers (self-contained)


# ===========================================================================


class _TestZMap(nn.Module):
    """Compact deterministic ZMap with dial MLP and free-z' routing matching zp.zmap.ZMap."""

    def __init__(self, n_worlds: int, zdim: int = 16, ndial: int = 4, seed: int = 70001):
        super().__init__()
        self.zdim = int(zdim)
        self.ndial = int(ndial)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(int(seed))
            self.e_name = nn.Embedding(n_worlds, self.zdim)
            nn.init.normal_(self.e_name.weight, 0.0, 0.25)
            self.dial_mlp = nn.Sequential(nn.Linear(self.ndial, 16), nn.GELU(), nn.Linear(16, self.zdim))

    def label_z(self, world: torch.Tensor) -> torch.Tensor:
        return self.e_name(world.long())

    def forward(self, world: torch.Tensor, dial: torch.Tensor, free: torch.Tensor) -> torch.Tensor:
        w_cl = world.clamp_min(0).long()
        z_lab = self.e_name(w_cl)
        has_d = (dial != 0).any(dim=-1, keepdim=True)
        z0 = self.dial_mlp(torch.zeros_like(dial[:1])) if len(dial) else torch.zeros(1, self.zdim, device=dial.device)
        dz = torch.where(has_d, self.dial_mlp(dial) - z0, torch.zeros_like(z_lab))
        return torch.where((world < 0)[:, None], free.to(z_lab.dtype), z_lab + dz)


def _build_compact_test_catalog() -> tuple[dict, dict]:
    """Build compact 31-particle + nuclear + nu_e(12) catalog so CPU DP runs in <5 ms."""
    part_pdgs = [
        -3122, -2212, -2112, -321, -311, -211, -13, -12, -11,
        11, 13, 14, -14, 22, 111, 130, 211, 311, 321,
        411, 421, 431, 2112, 2212, 3112, 3122, 3212, 3222,
        4122, 4212, 4222,
    ]
    assert len(part_pdgs) == 31
    part_masses = {
        11: 0.00051099895, -11: 0.00051099895,
        12: 0.0, -12: 0.0, 14: 0.0, -14: 0.0, 22: 0.0,
        13: 0.1056583755, -13: 0.1056583755,
        111: 0.1349768, 211: 0.13957039, -211: 0.13957039,
        130: 0.497611, 311: 0.497611, -311: 0.497611, 321: 0.493677, -321: 0.493677,
        2112: 0.93956542015, -2112: 0.93956542015,
        2212: 0.93827205896, -2212: 0.93827205896,
    }
    part_q = {
        0: (0, 0, 0, 0),
        -3122: (0, -1, 0, 0), -2212: (-1, -1, 0, 0), -2112: (0, -1, 0, 0), -321: (-1, 0, 0, 0), -311: (0, 0, 0, 0),
        -211: (-1, 0, 0, 0), -13: (1, 0, 0, -1), -12: (0, 0, -1, 0), -11: (1, 0, -1, 0), 11: (-1, 0, 1, 0), 13: (-1, 0, 0, 1),
        14: (0, 0, 0, 1), -14: (0, 0, 0, -1), 22: (0, 0, 0, 0), 111: (0, 0, 0, 0), 130: (0, 0, 0, 0), 211: (1, 0, 0, 0),
        311: (0, 0, 0, 0), 321: (1, 0, 0, 0), 411: (1, 0, 0, 0), 421: (0, 0, 0, 0), 431: (1, 0, 0, 0), 2112: (0, 1, 0, 0),
        2212: (1, 1, 0, 0), 3112: (-1, 1, 0, 0), 3122: (0, 1, 0, 0), 3212: (0, 1, 0, 0), 3222: (1, 1, 0, 0),
        4122: (1, 1, 0, 0), 4212: (1, 1, 0, 0), 4222: (2, 1, 0, 0), 12: (0, 0, 1, 0),
    }
    nuclei = [
        (1000180400, 40, 18, TARGET_INFO[ARGON].mass),
        (1000170390, 39, 17, 36.290),
        (1000180390, 39, 18, 36.295),
        (1000170380, 38, 17, 35.360),
    ]
    # Native 36-entry base catalog: 0=pad, 1..31=particles, 32..35=nuclei
    pdg_base = [0] + part_pdgs + [n[0] for n in nuclei]
    ref_base = [0.0] + [part_masses.get(p, 1.2) for p in part_pdgs] + [n[3] for n in nuclei]
    q_base = [part_q[0]] + [part_q[p] for p in part_pdgs] + [(n[2], n[1], 0, 0) for n in nuclei]
    nuc_base = [False] * 32 + [True] * len(nuclei)

    azcls_base = torch.full((41, 19), -1, dtype=torch.long)
    nuc_a, nuc_z, nuc_cls, nuc_ref = [], [], [], []
    for idx_n, (_, a_v, z_v, m_v) in enumerate(nuclei, start=32):
        azcls_base[a_v, z_v] = idx_n
        nuc_a.append(a_v)
        nuc_z.append(z_v)
        nuc_cls.append(idx_n)
        nuc_ref.append(m_v)

    native_dict = dict(
        pdg=torch.tensor(pdg_base, dtype=torch.long),
        ref=torch.tensor(ref_base, dtype=torch.float64),
        q=torch.tensor(q_base, dtype=torch.long),
        nuc=torch.tensor(nuc_base, dtype=torch.bool),
        part=torch.arange(1, 32, dtype=torch.long),
        azcls=azcls_base,
        nucA=torch.tensor(nuc_a, dtype=torch.long),
        nucZ=torch.tensor(nuc_z, dtype=torch.long),
        nucCls=torch.tensor(nuc_cls, dtype=torch.long),
        nucRef=torch.tensor(nuc_ref, dtype=torch.float64),
        part_q=part_q,
    )

    # Unified open catalog: append nu_e (PDG=12, ordinary particle) at index 36
    i_m12 = pdg_base.index(-12)
    pdg_u = torch.cat([native_dict["pdg"], torch.tensor([12], dtype=torch.long)])
    ref_u = torch.cat([native_dict["ref"], torch.tensor([0.0], dtype=torch.float64)])
    q_u = torch.cat([native_dict["q"], torch.tensor([[0, 0, 1, 0]], dtype=torch.long)])
    nuc_u = torch.cat([native_dict["nuc"], torch.tensor([False], dtype=torch.bool)])
    proxy_u = torch.cat([torch.arange(len(pdg_base), dtype=torch.long), torch.tensor([i_m12], dtype=torch.long)])
    ucat = dict(
        pdg=pdg_u,
        ref=ref_u,
        q=q_u,
        nuc=nuc_u,
        azcls=azcls_base.clone(),
        nucA=native_dict["nucA"].clone(),
        nucZ=native_dict["nucZ"].clone(),
        nucCls=native_dict["nucCls"].clone(),
        nucRef=native_dict["nucRef"].clone(),
        continuum_min=torch.zeros(len(pdg_u), dtype=torch.float64),
        ground_allowed=torch.ones(len(pdg_u), dtype=torch.bool),
        proxy_class=proxy_u,
        nue_class=len(pdg_u) - 1,
        closure_rank=torch.arange(len(pdg_u), dtype=torch.long),
    )
    return native_dict, ucat


def install_cpu_m2_env(monkeypatch):
    """Install fast CPU catalog fixtures so make_multichan_composition(small=True) runs in <50ms."""
    native_dict, ucat = _build_compact_test_catalog()

    # 1. lb65 & lb67 (compact CPU tables with slots=4 for 1ms hadron_dp)
    lb65_mod = types.ModuleType("lb65")
    lb65_mod.PARTICLE_Q = dict(native_dict["part_q"])
    lb65_mod.M_N = 0.9395654204788153
    lb65_mod.P_FERMI = 1.0
    lb65_mod.TOL = 5e-5

    lb67_mod = types.ModuleType("lb67")
    lb67_mod.VERSION = "lb67-v2"
    lb67_mod.TARGET = "ar40"
    lb67_mod.PROJ = 14
    lb67_mod.S_MAX = 6
    lb67_mod.NTOK = 31
    lb67_mod.EOS = 31
    lb67_mod.BOS = 32
    lb67_mod.INIT = (18, 40, 0, 1)
    lb67_mod.B_RANGE = (-4, 8)
    lb67_mod.Q_RANGE = (-4, 20)
    lb67_mod.L_RANGE = (-2, 2)
    lb67_mod.TOL = 1e-6

    def _make_native_tables(dev="cpu"):
        d = torch.device(dev)
        tok_of_cls = torch.full((len(native_dict["pdg"]),), -1, dtype=torch.long, device=d)
        tok_of_cls[native_dict["part"].to(d)] = torch.arange(31, dtype=torch.long, device=d)
        return SimpleNamespace(
            dev=d,
            free=False,
            INIT=(18, 40, 0, 1),
            M_T=TARGET_INFO[ARGON].mass,
            pdg=native_dict["pdg"].to(d),
            ref=native_dict["ref"].to(d),
            q=native_dict["q"].to(d),
            nuc=native_dict["nuc"].to(d),
            part=native_dict["part"].to(d),
            qtok=native_dict["q"][native_dict["part"]].to(d),
            mtok=native_dict["ref"][native_dict["part"]].to(d),
            tok_of_class=tok_of_cls,
            azcls=native_dict["azcls"].to(d),
            nucA=native_dict["nucA"].to(d),
            nucZ=native_dict["nucZ"].to(d),
            nucCls=native_dict["nucCls"].to(d),
            nucRef=native_dict["nucRef"].to(d),
            floor=lambda a, e: torch.zeros_like(e, dtype=torch.float64),
            energy=lambda w: (w.double().square() - TARGET_INFO[ARGON].mass**2) / (2.0 * TARGET_INFO[ARGON].mass),
        )

    lb67_mod.tables = _make_native_tables
    monkeypatch.setitem(sys.modules, "lb65", lb65_mod)
    monkeypatch.setitem(sys.modules, "lb67", lb67_mod)
    sys.modules.pop("topo67", None)
    sys.modules.pop("topo76", None)

    # 2. open_remnant91.composition
    or_pkg = types.ModuleType("open_remnant91")
    or_comp = types.ModuleType("open_remnant91.composition")

    def hadron_dp(q, masses, slots):
        ntok = len(q)
        shape = (2 * slots + 1, 3 * slots + 1)
        result = np.full((ntok + 1, slots + 1, *shape), np.inf, dtype=np.float64)
        result[:, :, slots, slots] = 0.0
        for j in range(ntok - 1, -1, -1):
            result[j] = result[j + 1]
            charge, baryon, electron, muon = q[j]
            if electron or muon:
                continue
            src = [
                slice(max(0, -baryon), min(shape[0], shape[0] - baryon)),
                slice(max(0, -charge), min(shape[1], shape[1] - charge)),
            ]
            dst = [
                slice(max(0, baryon), min(shape[0], shape[0] + baryon)),
                slice(max(0, charge), min(shape[1], shape[1] + charge)),
            ]
            for budget in range(1, slots + 1):
                np.minimum(
                    result[j, budget, dst[0], dst[1]],
                    result[j, budget - 1, src[0], src[1]] + masses[j],
                    out=result[j, budget, dst[0], dst[1]],
                )
        return torch.from_numpy(result)

    class OpenTables:
        def __init__(self, native, catalog, slots=6, chunk=128, *, fast_completion=False):
            self.native = native
            self.dev = native.dev
            self.free = False
            self.chunk = chunk
            self.slots = int(lb67_mod.S_MAX)
            for key in ("pdg", "ref", "q", "nuc", "azcls", "nucA", "nucZ", "nucCls", "nucRef", "continuum_min", "ground_allowed"):
                setattr(self, key, torch.as_tensor(catalog[key], device=self.dev))
            self.part = native.part
            self.qtok = native.qtok
            self.mtok = native.mtok
            self.INIT = native.INIT
            self.tok_of_class = torch.full((len(self.pdg),), -1, device=self.dev, dtype=torch.long)
            self.tok_of_class[self.part] = torch.arange(len(self.part), device=self.dev)
            self.order = tuple(self.pdg[self.part].tolist())
            self._q = tuple(map(tuple, self.qtok.tolist()))
            self._mass = tuple(self.mtok.tolist())
            self._lepton = {pdg: j for j, pdg in enumerate(self.order) if any(self._q[j][2:])}

    or_comp.hadron_dp = hadron_dp
    or_comp.OpenTables = OpenTables
    or_pkg.composition = or_comp
    monkeypatch.setitem(sys.modules, "open_remnant91", or_pkg)
    monkeypatch.setitem(sys.modules, "open_remnant91.composition", or_comp)

    # 3. night_draws.exact_topology
    nd_pkg = types.ModuleType("night_draws")
    nd_et = types.ModuleType("night_draws.exact_topology")

    def _eager_mass_prefix(masses, n, Mc):
        use = torch.arange(masses.size(1), device=masses.device)[None] < n[:, None]
        cumulative = torch.zeros_like(Mc[:, 0])
        for index in range(masses.size(1)):
            cumulative = torch.where(use[:, index], cumulative + masses[:, index], cumulative)
            Mc[:, index + 1] = cumulative

    def _strict_prefix(model, lists, n, init, *, mass_prefix=_eager_mass_prefix):
        import topo67

        Xc, Mc, jl, sl, live, W, E = topo67.TopoModel.prefix_states(model, lists, n, init)
        masses = model.tables().mtok[lists.clamp_min(0)]
        mass_prefix(masses, n, Mc)
        return Xc, Mc, jl, sl, live, W, E

    nd_et.install = lambda model, train_serial_prefix=True: model
    nd_et._eager_mass_prefix = _eager_mass_prefix
    nd_et._strict_prefix = _strict_prefix
    nd_pkg.exact_topology = nd_et
    monkeypatch.setitem(sys.modules, "night_draws", nd_pkg)
    monkeypatch.setitem(sys.modules, "night_draws.exact_topology", nd_et)

    # 4. zp.{install, conly, m2, sterm}
    zp_pkg = types.ModuleType("zp")
    zp_inst = types.ModuleType("zp.install")
    zp_conly = types.ModuleType("zp.conly")
    zp_m2 = types.ModuleType("zp.m2")
    zp_st = types.ModuleType("zp.sterm")

    class _Injection(nn.Module):
        def __init__(self, zdim: int, width: int, hidden: int | None = None):
            super().__init__()
            h = int(hidden or width)
            self.net = nn.Sequential(nn.Linear(zdim, h), nn.GELU(), nn.Linear(h, width))
            # Non-zero small init in unit tests so z' gradients flow immediately on step 1!
            nn.init.normal_(self.net[2].weight, 0.0, 0.05)
            nn.init.zeros_(self.net[2].bias)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.net(z)

    import nutmeg.m2.models.composition_c76 as _c76_mod
    import nutmeg.m2.models.zmap as _zmap_mod

    monkeypatch.setattr(_c76_mod, "Injection", _Injection)
    monkeypatch.setattr(_zmap_mod, "Injection", _Injection)

    def _pack(rows, zmap):
        w = rows["zp_world"]
        b_len = len(w)
        dial = rows["zp_dial"].reshape(b_len, zmap.ndial).float() if "zp_dial" in rows else torch.zeros(b_len, zmap.ndial, device=w.device)
        free = rows["zp_free"].reshape(b_len, zmap.zdim).float() if "zp_free" in rows else torch.zeros(b_len, zmap.zdim, device=w.device)
        return torch.cat((w.float()[:, None], dial, free), dim=1)

    def _z_of_payload(zmap, p):
        d_len = zmap.ndial
        return zmap(p[:, 0].round().long(), p[:, 1 : 1 + d_len], p[:, 1 + d_len :])

    zp_inst.pack = _pack
    zp_inst.z_of_payload = _z_of_payload
    zp_conly._install_nll = lambda model: model

    class _ZTopoM2:
        zp = True
        zp_m2 = True

        def _zp_call(self, init, fn, scoring=False):
            zm = self.__dict__["_zp_map"]
            if "zp_world" not in init:
                return fn()
            dev = self.cls.weight.device
            p = _pack(init, zm).to(dev)
            zc = self.zp_inj(_z_of_payload(zm, p).to(self.cls.weight))
            saved = {k: self.__dict__.get(k) for k in ("_zp_now", "_zp_sfac")}
            self.__dict__["_zp_now"] = zc
            self.__dict__["_zp_sfac"] = init["zp_sfac"].to(dev).double() if (scoring and "zp_sfac" in init) else None
            try:
                return fn()
            finally:
                for k, v in saved.items():
                    if v is None:
                        self.__dict__.pop(k, None)
                    else:
                        self.__dict__[k] = v

        def s_logpdf(self, hs, s):
            lps, inside = super().s_logpdf(hs, s)
            f = self.__dict__.get("_zp_sfac")
            return (lps if f is None else lps * f.to(lps)), inside

        def embed_prefix(self, cls_i, s, m):
            prefix, cf = super().embed_prefix(cls_i, s, m)
            zc = self.__dict__.get("_zp_now")
            return (prefix if zc is None else prefix + zc[:, None].to(prefix)), cf

    def _install_c(c, zc, seed):
        zmap = zc.zmap
        d = int(c.cls.embedding_dim)
        dev = c.cls.weight.device
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(72000 + int(seed))
            inj = _Injection(zmap.zdim, d).to(dev)
        c.add_module("zp_inj", inj)
        c.__dict__["_zp_map"] = zmap
        base = type(c)
        c.__class__ = type(base.__name__ + "ZM2", (_ZTopoM2, base), dict(__module__=__name__))
        return inj

    zp_m2.install_c = _install_c

    # Compact exact Gauss-Legendre STerms implementation matching zp/sterm.py
    zp_st.VERSION = "sterm-v1"
    zp_st.S_LO = DEFAULT_E_LO
    zp_st.S_HI = DEFAULT_E_HI
    zp_st.DEFAULT_ORDER = 4
    zp_st.DEFAULT_MAX_PANEL = 0.25
    zp_st.MODES = {"off": 0, "stock": 1, "weighted": 2, "flux_tilt": 3, "grid": 4, "grid_cc": 5}

    def _cell_of(e0, edges):
        ed = np.asarray(edges, np.float64)
        i = np.searchsorted(ed, np.asarray(e0, np.float64), side="right") - 1
        return np.where((i >= 0) & (i < len(ed) - 1), i, -1)

    def _grid_block(e_grid, sigma, sigma_source, lo=DEFAULT_E_LO, hi=DEFAULT_E_HI, n_rows=None):
        e = np.round(np.asarray(e_grid, np.float64), 6)
        o = np.argsort(e)
        e, sg = e[o], np.asarray(sigma, np.float64)[o]
        mid = 0.5 * (e[1:] + e[:-1])
        edges = np.clip(np.concatenate([[e[0] - (mid[0] - e[0])], mid, [e[-1] + (e[-1] - mid[-1])]]), lo, hi)
        d = np.diff(edges)
        n = np.ones(len(e)) if n_rows is None else np.asarray(n_rows, np.float64)
        t = sg * d
        cw = np.where(n > 0, t / np.maximum(n, 1.0), 0.0)
        cw *= n.sum() / max(float((n * cw).sum()), 1e-300)
        return dict(
            kind="grid",
            support=[float(edges[0]), float(edges[-1])],
            E=e.tolist(),
            edges=edges.tolist(),
            Delta=d.tolist(),
            sigma=sg.tolist(),
            sigma_source=sigma_source,
            cell_w_source="table_counts",
            cell_w=cw.tolist(),
        )

    def _flux_block(edges, values, source, lo=DEFAULT_E_LO, hi=DEFAULT_E_HI):
        e = np.asarray(edges, np.float64)
        v = np.asarray(values, np.float64)
        return dict(kind="histogram", support=[lo, hi], edges=e.tolist(), values=v.tolist(), source=source, n_bins_support=len(v))

    class _STerms:
        def __init__(self, terms, m2, order=4, max_panel=0.25, lo=DEFAULT_E_LO, hi=DEFAULT_E_HI, device="cpu", labels=None):
            self.terms = terms
            self.m2 = float(m2)
            self.dev = torch.device(device)
            self.labels = labels or {}
            pts = [lo, hi]
            for t in terms:
                if t and t["mode"] == "flux_tilt":
                    pts += [x for x in t["flux"]["edges"] if lo < x < hi]
                elif t and t["mode"] in ("grid", "grid_cc"):
                    pts += [x for x in t["grid"]["edges"] if lo < x < hi]
            pts = np.unique(np.round(pts, 9))
            breaks = [pts[0]]
            for a, b in zip(pts[:-1], pts[1:]):
                n_sub = max(1, int(math.ceil((b - a) / max_panel - 1e-9)))
                breaks += (a + (b - a) * np.arange(1, n_sub + 1) / n_sub).tolist()
            gx, gw = np.polynomial.legendre.leggauss(int(order))
            ba, bb = np.asarray(breaks[:-1]), np.asarray(breaks[1:])
            e_n = ((0.5 * (bb - ba))[:, None] * gx[None, :] + (0.5 * (ba + bb))[:, None]).reshape(-1)
            w_n = ((0.5 * (bb - ba))[:, None] * gw[None, :]).reshape(-1)
            self.E_nodes = torch.as_tensor(e_n, dtype=torch.float64, device=self.dev)
            self.s_nodes = torch.as_tensor(self.m2**2 + 2.0 * self.m2 * e_n, dtype=torch.float64, device=self.dev)
            self.log_ds = torch.as_tensor(np.log(2.0 * self.m2 * w_n), dtype=torch.float64, device=self.dev)
            self.tab = {}
            self.cc_worlds = []
            self.pcc_E = None
            for wi, t in enumerate(terms):
                if not t or t["mode"] in ("off", "stock", "weighted"):
                    continue
                if t["mode"] == "flux_tilt":
                    fe = np.asarray(t["flux"]["edges"], np.float64)
                    fv = np.asarray(t["flux"]["values"], np.float64)
                    ov = np.clip(np.minimum(fe[1:], hi) - np.maximum(fe[:-1], lo), 0.0, None)
                    norm = float((fv * ov).sum())
                    idx = np.clip(np.searchsorted(fe, e_n, side="right") - 1, 0, len(fv) - 1)
                    phi_n = np.where((e_n >= max(fe[0], lo)) & (e_n < min(fe[-1], hi)), fv[idx] / norm, 1e-300)
                    self.tab[wi] = dict(
                        mode="flux_tilt",
                        log_phi_nodes=torch.as_tensor(np.log(phi_n), dtype=torch.float64, device=self.dev),
                        fe=torch.as_tensor(fe, dtype=torch.float64, device=self.dev),
                        log_fv=torch.as_tensor(np.log(np.maximum(fv / norm, 1e-300)), dtype=torch.float64, device=self.dev),
                        lo=float(lo),
                        hi=float(hi),
                        norm=norm,
                    )
                else:
                    g = t["grid"]
                    ed = np.asarray(g["edges"], np.float64)
                    cid = _cell_of(e_n, ed)
                    c_cnt = len(ed) - 1
                    memb = torch.zeros(c_cnt, len(e_n), dtype=torch.bool, device=self.dev)
                    ok = cid >= 0
                    memb[torch.as_tensor(cid[ok], device=self.dev), torch.as_tensor(np.flatnonzero(ok), device=self.dev)] = True
                    self.tab[wi] = dict(
                        mode=t["mode"],
                        memb=memb,
                        in_support=torch.as_tensor(ok, device=self.dev),
                        node_cell=torch.as_tensor(cid, device=self.dev),
                        cell_w=torch.as_tensor(g["cell_w"], dtype=torch.float64, device=self.dev),
                        edges=ed,
                        C=c_cnt,
                    )
                    if t["mode"] == "grid_cc":
                        self.cc_worlds.append(wi)
                        if self.pcc_E is None:
                            self.pcc_E = torch.as_tensor(g["E"], dtype=torch.float64, device=self.dev)

        @classmethod
        def from_registry(cls, reg, m2, device="cpu"):
            terms, labels = [], {}
            for wi, w in enumerate(reg["worlds"]):
                st = dict(mode="off") if (w.get("held_out") or float(w.get("share", 1.0) or 0.0) == 0.0) else w.get("s_term", dict(mode="off"))
                terms.append(st)
                labels.setdefault((w.get("name"), w.get("release"), w.get("tune")), []).append(wi)
            return cls(terms, m2, device=device, labels=labels)

        def node_labels(self):
            need = set(self.tab)
            return {k: [w for w in v if w in need] for k, v in self.labels.items() if any(w in need for w in v)}

        def log_Z(self, wi, logp_nodes):
            t = self.tab[wi]
            return torch.logsumexp(logp_nodes[wi].double() + t["log_phi_nodes"] + self.log_ds, 0)

        def log_cell_probs(self, wi, logp_nodes, log_pcc=None):
            t = self.tab[wi]
            a = logp_nodes[wi].double() + self.log_ds
            if t["mode"] == "grid_cc":
                lc = log_pcc[wi].double()
                if lc.shape[0] == t["C"]:
                    lc = torch.where(t["in_support"], lc[t["node_cell"].clamp_min(0)], torch.full_like(a, -math.inf))
                a = a + lc
            a = torch.where(t["in_support"], a, torch.full_like(a, -math.inf))
            neg = torch.full_like(a, -math.inf)
            cell = torch.logsumexp(torch.where(t["memb"], a[None, :], neg[None, :]), 1)
            return cell - torch.logsumexp(a, 0)

    def _s_of_e(e_val, m2):
        e_arr = np.asarray(e_val, dtype=np.float64)
        return float(m2) * float(m2) + 2.0 * float(m2) * e_arr

    def _panel_breaks(lo, hi, edges, max_panel):
        pts = [float(lo), float(hi)]
        for ed in edges:
            e = np.asarray(ed, dtype=np.float64)
            pts += e[(e > lo) & (e < hi)].tolist()
        pts = np.unique(np.round(np.asarray(pts, dtype=np.float64), 12))
        out = [pts[0]]
        for a, b in zip(pts[:-1], pts[1:]):
            n_sub = max(1, int(math.ceil((b - a) / float(max_panel) - 1e-9)))
            out += (a + (b - a) * np.arange(1, n_sub + 1) / n_sub).tolist()
        return np.asarray(out, dtype=np.float64)

    def _gl_nodes(br, order):
        gx, gw = np.polynomial.legendre.leggauss(int(order))
        ba, bb = np.asarray(br[:-1], dtype=np.float64), np.asarray(br[1:], dtype=np.float64)
        e_n = ((0.5 * (bb - ba))[:, None] * gx[None, :] + (0.5 * (ba + bb))[:, None]).reshape(-1)
        w_n = ((0.5 * (bb - ba))[:, None] * gw[None, :]).reshape(-1)
        pid = np.repeat(np.arange(len(ba), dtype=np.int64), int(order))
        return e_n, w_n, pid

    zp_st.s_of_E = _s_of_e
    zp_st.panel_breaks = _panel_breaks
    zp_st.gl_nodes = _gl_nodes
    zp_st.cell_of = _cell_of
    zp_st.grid_block = _grid_block
    zp_st.flux_block = _flux_block
    zp_st.STerms = _STerms

    zp_pkg.install = zp_inst
    zp_pkg.conly = zp_conly
    zp_pkg.m2 = zp_m2
    zp_pkg.sterm = zp_st
    monkeypatch.setitem(sys.modules, "zp", zp_pkg)
    monkeypatch.setitem(sys.modules, "zp.install", zp_inst)
    monkeypatch.setitem(sys.modules, "zp.conly", zp_conly)
    monkeypatch.setitem(sys.modules, "zp.m2", zp_m2)
    monkeypatch.setitem(sys.modules, "zp.sterm", zp_st)
    return ucat, zp_st


@pytest.fixture()
def cpu_m2_env(monkeypatch):
    return install_cpu_m2_env(monkeypatch)


def _write_dummy_flat_h5(path: Path, proj: int, tgt: int, e_lo: float, e_hi: float, int_target_gev2: float, *, n: int = 80):
    path.parent.mkdir(parents=True, exist_ok=True)
    e = np.linspace(e_lo + 0.005, e_hi - 0.01, n, dtype=np.float32)
    p4 = np.zeros((n, 2, 4), dtype=np.float32)
    p4[:, 0, 0] = e
    with h5py.File(path, "w") as f:
        for sp in ("train", "val"):
            g = f.create_group(sp)
            g.create_dataset("initial_p4", data=p4)
            g.create_dataset("initial_pdg", data=np.tile([proj, tgt], (n, 1)).astype(np.int64))
            g.create_group("rate").create_dataset("rate_event_weight", data=np.ones(n, dtype=np.float64))
            g.create_group("metadata").create_dataset("wght", data=np.ones(n, dtype=np.float64))
        f.create_group("rate").create_group("normalization").create_dataset(
            "integral_target", data=np.array([int_target_gev2], dtype=np.float64)
        )


def _write_dummy_exp_h5(path: Path, proj: int, tgts: list[int]):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 40
    e = np.linspace(0.12, 8.5, n, dtype=np.float32)
    p4 = np.zeros((n, 2, 4), dtype=np.float32)
    p4[:, 0, 0] = e
    ipdg = np.array([[proj, tgts[i % len(tgts)]] for i in range(n)], dtype=np.int64)
    edges = np.linspace(0.0, 10.0, 21, dtype=np.float64)
    vals = np.ones(20, dtype=np.float64)
    with h5py.File(path, "w") as f:
        for sp in ("train", "val"):
            g = f.create_group(sp)
            g.create_dataset("initial_p4", data=p4)
            g.create_dataset("initial_pdg", data=ipdg)
            g.create_group("metadata").create_dataset("wght", data=np.ones(n, dtype=np.float64))
        sf = f.create_group("source_files")
        sf.create_dataset("flux_hist_edges_len", data=np.array([len(edges)], dtype=np.int64))
        sf.create_dataset("flux_hist_edges", data=edges[None, :])
        sf.create_dataset("flux_hist_values", data=vals[None, :])


def _write_custom_split_exp_h5(path: Path, split: str, ipdg: np.ndarray, energies: np.ndarray):
    path.parent.mkdir(parents=True, exist_ok=True)
    n = len(energies)
    p4 = np.zeros((n, 2, 4), dtype=np.float32)
    p4[:, 0, 0] = energies.astype(np.float32)
    edges = np.linspace(0.0, 10.0, 21, dtype=np.float64)
    vals = np.ones(20, dtype=np.float64)
    with h5py.File(path, "w") as f:
        g = f.create_group(split)
        g.create_dataset("initial_p4", data=p4)
        g.create_dataset("initial_pdg", data=ipdg.astype(np.int64))
        g.create_group("metadata").create_dataset("wght", data=np.ones(n, dtype=np.float64))
        sf = f.create_group("source_files")
        sf.create_dataset("flux_hist_edges_len", data=np.array([len(edges)], dtype=np.int64))
        sf.create_dataset("flux_hist_edges", data=edges[None, :])
        sf.create_dataset("flux_hist_values", data=vals[None, :])


# ===========================================================================


# Promoted from private/tests/test_m2_theory_regularizers.py


# ===========================================================================


def _make_sample_registry(*, with_abs_rate: bool = True) -> dict:
    """Build compact multi-channel registry covering Ar40/C12/O16 x nu14/nu-14/nu12/nu-12."""
    channels = ["nu14_Ar40", "nu-14_Ar40", "nu12_Ar40", "nu-12_Ar40", "nu14_C12", "nu-14_C12", "nu12_C12", "nu-12_C12"]
    worlds = []
    for g_idx, (name, rel, tune) in enumerate(
        [("GENIE", "3.4.0", "G18_10a"), ("NEUT", "5.8.0", "default"), ("NuWro", "25.3.1", "LFGRPA")]
    ):
        for ch in channels:
            w_entry = {
                "tag": f"{name}_{tune}_{ch}",
                "channel": ch,
                "name": name,
                "release": rel,
                "tune": tune,
                "share": 0.33,
                "selection": "incl",
                "held_out": False,
                "dial_world": False,
                "s_term": {"mode": "stock", "support": [0.20, 9.0]},
            }
            if with_abs_rate:
                w_entry["has_abs_rate"] = True
                w_entry["rate_total_1e38"] = 1.0 + 0.1 * g_idx
            worlds.append(w_entry)
    return {
        "e_lo": 0.20,
        "e_hi": 9.0,
        "zdim": 16,
        "ndial": 4,
        "channels": {ch: {"channel_weight": 1.0 / len(channels)} for ch in channels},
        "worlds": worlds,
    }


def _exact_leptonic_sigma_cba(q_mag: float, omega: float, m_l: float, W_mat: np.ndarray, eta: float = 1.0) -> np.ndarray:
    """Compute exact (C, B, A) for Re(L^{mu nu} W_{mu nu}) / E^2 averaged over beam azimuth in q-frame."""
    q = float(q_mag)
    w = float(omega)
    q2 = q * q - w * w
    m2 = float(m_l) * float(m_l)
    g = np.diag([1.0, -1.0, -1.0, -1.0])

    # Levi-Civita eps^{0123} = +1
    eps = np.zeros((4, 4, 4, 4), dtype=np.float64)
    import itertools

    for perm in itertools.permutations(range(4)):
        inv = sum(perm[i] > perm[j] for i in range(4) for j in range(i + 1, 4))
        eps[perm] = 1.0 if (inv % 2 == 0) else -1.0

    e_lo = 0.5 * (q + w) + 0.5 * m2 / max(q - w, 1e-9)
    e_pts = np.array([e_lo * 1.3, e_lo * 2.5, e_lo * 6.0], dtype=np.float64)
    sig_pts = []
    for E in e_pts:
        c = 0.5 * (q2 + m2)
        kz = (E * w + c) / q
        kp = math.sqrt(max(E * E - kz * kz, 0.0))
        val = 0.0
        for phi in (0.0, 0.5 * math.pi, math.pi, 1.5 * math.pi):
            k = np.array([E, kp * math.cos(phi), kp * math.sin(phi), kz], dtype=np.float64)
            qv = np.array([w, 0.0, 0.0, q], dtype=np.float64)
            kpr = k - qv
            kl, kpl = g @ k, g @ kpr
            kk = float(k @ g @ kpr)
            L = np.outer(k, kpr) + np.outer(kpr, k) - g * kk - 1j * eta * np.einsum("mnab,a,b->mn", eps, kl, kpl)
            val += 0.25 * float(np.real(np.einsum("mn,mn->", L, W_mat))) / (E * E)
        sig_pts.append(val)
    V = np.stack([np.ones_like(e_pts), 1.0 / e_pts, 1.0 / (e_pts * e_pts)], axis=1)
    return np.linalg.solve(V, np.array(sig_pts, dtype=np.float64))


def test_config_modes_and_strict_9_10_exclusion():
    assert parse_theory_penalty_modes("none") == ()
    assert parse_theory_penalty_modes("t1") == ("rate_head_theory",)
    assert parse_theory_penalty_modes("t1_t2") == ("rate_head_theory", "interior_born_cone")
    assert parse_theory_penalty_modes("t1,t2,t4") == ("rate_head_theory", "interior_born_cone", "az_n3")
    assert parse_theory_penalty_modes("all") == ("rate_head_theory", "interior_born_cone", "twin_stencil", "az_n3")

    with pytest.raises(ValueError, match="Unknown theory penalty mode"):
        parse_theory_penalty_modes("bogus_mode")

    cfg_off = TheoryRegularizerConfig(mode="none", e_lo=0.11, e_hi=9.0)
    assert not cfg_off.enabled

    # Strict 9-10 GeV exclusion
    with pytest.raises(ValueError, match="9-10 GeV"):
        TheoryRegularizerConfig(mode="t1", e_lo=0.11, e_hi=10.0)
    with pytest.raises(ValueError, match="9-10 GeV"):
        TheoryRegularizerConfig(mode="t2", e_lo=0.20, e_hi=9.5)

    # K_max > 8 safety ceiling
    with pytest.raises(ValueError, match="truth-drift"):
        TheoryRegularizerConfig(mode="t2", t2_k_max=12)


def test_t1_rate_head_physics_zero_bias_detection_and_gradcheck():
    """Verify T1 gives exact 0 on smooth physical rates, detects dips/LFU/nubar violations, and passes gradcheck."""
    reg = _make_sample_registry(with_abs_rate=True)
    cfg = TheoryRegularizerConfig(mode="t1", e_lo=0.20, e_hi=9.0, t1_n_e_grid=20)
    t1 = RateHeadTheoryRegularizer(cfg, reg, list(reg["channels"].keys()), c_model=None, device="cpu")

    E = t1.e_grid
    # Physical smooth cross sections: sigma_nu(E) ~ E * (1 - exp(-E/0.35)), sigma_nubar = 0.55 * sigma_nu
    sig_nue = E * (1.0 - torch.exp(-E / 0.30))
    # Muon threshold suppression matching O(m_mu^2 / E^2)
    sig_numu = sig_nue * (1.0 - 0.5 * (MUON_MASS_GEV / E).square()).clamp_min(0.1)
    sig_nubar = 0.55 * sig_numu

    ls_nue = torch.log(sig_nue)[None, :].expand(4, -1)
    ls_numu = torch.log(sig_numu)[None, :].expand(4, -1)
    ls_nubar = torch.log(sig_nubar)[None, :].expand(4, -1)

    l_curv_ok, _ = t1._curvature_loss(ls_numu)
    l_lfu_ok, _ = t1._lfu_loss(ls_numu, ls_nue, has_abs=True)
    l_nb_ok, _ = t1._nubar_loss(ls_numu, ls_nubar, isospin_asym=0.0, has_abs=True)
    assert float(l_curv_ok.item()) < 1e-10
    assert float(l_lfu_ok.item()) < 1e-10
    assert float(l_nb_ok.item()) < 1e-10

    # Inject unphysical dip/oscillation, LFU shift (+0.5 nats), and nubar bound violation (0.12x < 1/3)
    ls_bad_dip = (ls_numu - 0.8 * torch.exp(-((torch.log(E) - 0.8) / 0.25).square())[None, :]).clone().requires_grad_(True)
    l_curv_bad, st_c = t1._curvature_loss(ls_bad_dip)
    assert float(l_curv_bad.item()) > 0.05
    assert st_c["max_neg_slope"] > 0.1

    ls_bad_lfu = (ls_numu + 0.50).clone().requires_grad_(True)
    l_lfu_bad, st_l = t1._lfu_loss(ls_bad_lfu, ls_nue, has_abs=True)
    assert float(l_lfu_bad.item()) > 0.05
    assert st_l["lfu_max_exc"] > 0.3

    ls_bad_nb = (ls_numu + math.log(0.12)).clone().requires_grad_(True)
    l_nb_bad, st_n = t1._nubar_loss(ls_numu, ls_bad_nb, isospin_asym=0.0, has_abs=True)
    assert float(l_nb_bad.item()) > 0.1
    assert st_n["nubar_max_exc"] > 0.5

    # Exact central finite-difference gradient check (< 1e-5) on all 3 T1 terms!
    for name, fn, x0 in [
        ("curv", lambda x: t1._curvature_loss(x)[0], ls_bad_dip.detach()),
        ("lfu", lambda x: t1._lfu_loss(x, ls_nue, has_abs=True)[0], ls_bad_lfu.detach()),
        ("nubar", lambda x: t1._nubar_loss(ls_numu, x, isospin_asym=0.0, has_abs=True)[0], ls_bad_nb.detach()),
    ]:
        x_var = x0.clone().requires_grad_(True)
        val = fn(x_var)
        (g_ad,) = torch.autograd.grad(val, x_var)
        eps = 1e-5
        rng = np.random.default_rng(42)
        d = torch.from_numpy(rng.normal(size=x0.shape)).double()
        d = d / d.norm()
        fd = float((fn(x0 + eps * d) - fn(x0 - eps * d)).item()) / (2.0 * eps)
        ad = float((g_ad * d).sum().item())
        assert abs(fd - ad) / max(abs(ad), 1e-6) < 1e-5, f"Gradcheck failed for {name}: fd={fd}, ad={ad}"


def test_t1_end_to_end_cpu_m2_abs_vs_normalized_safety(cpu_m2_env):
    """Run T1 end-to-end on real CPU SharedC76Multi + RateHeadM2; prove zero leak into rate_head when normalized-only."""
    ucat, _ = cpu_m2_env
    reg_norm = _make_sample_registry(with_abs_rate=False)
    reg_abs = _make_sample_registry(with_abs_rate=True)
    chans = ["nu14_Ar40", "nu12_Ar40"]

    zmap = _TestZMap(n_worlds=len(reg_norm["worlds"]), zdim=16, ndial=4, seed=101)
    c = make_multichan_composition(
        ucat, zmap, channels=chans, device="cpu", seed=17, small=True, rate_head=True, e_lo=0.20, e_hi=9.0
    )
    with torch.no_grad():
        torch.manual_seed(7)
        nn.init.normal_(c.s_head.weight, 0.0, 0.25)

    # 1. Normalized-only bank (like run_nogibuu): t1_curv MUST be gated off (0.0) because C.s_head
    #    predicts flux-weighted Phi_bank(E)*sigma(E), while t1_lfu remains active and rate_head gets 0.0 grad!
    cfg_norm = TheoryRegularizerConfig(mode="t1", e_lo=0.20, e_hi=9.0, t1_detach_z=True, t1_n_z_interior=3, t1_n_z_extrap=3)
    t1_norm = RateHeadTheoryRegularizer(cfg_norm, reg_norm, chans, c_model=c, device="cpu")
    assert all(not v for v in t1_norm.ch_has_abs_rate.values())
    c.zero_grad()
    zmap.zero_grad()
    loss_n, m_n = t1_norm.compute_loss(c, zmap, step=1, return_by_region=True)
    assert math.isfinite(float(loss_n.item()))
    assert m_n["t1_curv"] == 0.0, f"t1_curv should be gated off on normalized-only banks, got {m_n['t1_curv']}"
    assert "t1_curv_vertex" in m_n and "t1_curv_interior" in m_n and "t1_curv_extrap" in m_n
    if loss_n.requires_grad and float(loss_n.item()) > 0.0:
        loss_n.backward()
        rh_gn = sum(float(p.grad.abs().sum().item()) for p in c.rate_head.parameters() if p.grad is not None)
        zm_gn = sum(float(p.grad.abs().sum().item()) for p in zmap.parameters() if p.grad is not None)
        assert rh_gn == 0.0, f"Normalized-only T1 leaked gradient into rate_head: {rh_gn}"
        assert zm_gn == 0.0, f"Detached-anchor T1 leaked gradient into zmap: {zm_gn}"

    # 2. Absolute-rate bank (like Stream A) with grad_zmap=True: t1_curv, rate_head, AND zmap are all active!
    with torch.no_grad():
        nn.init.normal_(c.rate_head.net[2].weight, 0.0, 0.4)
    cfg_abs = TheoryRegularizerConfig(mode="t1", e_lo=0.20, e_hi=9.0, t1_detach_z=False, t1_n_z_interior=3, t1_n_z_extrap=3)
    t1_abs = RateHeadTheoryRegularizer(cfg_abs, reg_abs, chans, c_model=c, device="cpu")
    assert all(t1_abs.ch_has_abs_rate.values())
    c.zero_grad()
    zmap.zero_grad()
    loss_a, m_a = t1_abs.compute_loss(c, zmap, step=2)
    assert float(loss_a.item()) > 0.0
    assert m_a["t1_curv"] >= 0.0
    loss_a.backward()
    rh_gn_a = sum(float(p.grad.abs().sum().item()) for p in c.rate_head.parameters() if p.grad is not None)
    zm_gn_a = sum(float(p.grad.abs().sum().item()) for p in zmap.parameters() if p.grad is not None)
    assert rh_gn_a > 0.0
    assert zm_gn_a > 0.0


def test_exact_finite_ml_cone_zero_false_positives_and_violation_detection():
    """Verify exact finite-m_l PSD cone has 0/1,000 false positives on rank-1 PSD W_{mu nu} (incl. pion-pole & QE)."""
    rng = np.random.default_rng(20261206)
    cbas, qs, ws, mls = [], [], [], []

    # Test both m_mu^2 <= 2 Q^2 AND m_mu^2 > 2 Q^2 (ultra-low Q^2), plus pure longitudinal & pion-pole extremes!
    kin_grid = [
        (0.35, 0.08, MUON_MASS_GEV),   # classic low-Q^2 QE where massless cone96 fails
        (0.25, 0.242, MUON_MASS_GEV),  # Q^2 = 0.0039 < m_mu^2 / 2 (large-m_l chord regime!)
        (1.20, 0.60, MUON_MASS_GEV),   # RES/DIS
        (0.50, 0.20, 0.000511),        # electron CC
        (0.60, 0.25, 0.0),             # massless NC
    ]
    for q_v, w_v, ml_v in kin_grid:
        for t_i in range(200):
            if t_i == 0:
                # Pure axial pion-pole J_mu = q_mu (W_4 only — kills massless cone96!)
                J = np.array([w_v, 0.0, 0.0, -q_v], dtype=np.complex128)
            elif t_i == 1:
                # Pure conserved longitudinal current q . J = 0
                J = np.array([q_v, 0.0, 0.0, -w_v], dtype=np.complex128)
            else:
                # Random extremal rank-1 PSD tensor W = J J^dagger
                J = rng.normal(size=4) + 1j * rng.normal(size=4)
            W_mat = np.outer(J, np.conj(J))
            eta = 1.0 if (t_i % 2 == 0) else -1.0
            cba = _exact_leptonic_sigma_cba(q_v, w_v, ml_v, W_mat, eta=eta)
            cbas.append(cba)
            qs.append(q_v)
            ws.append(w_v)
            mls.append(ml_v)

    cba_t = torch.tensor(np.array(cbas), dtype=torch.float64)
    cov_t = torch.eye(3, dtype=torch.float64)[None].expand(len(cbas), 3, 3) * 1e-6
    q_t = torch.tensor(qs, dtype=torch.float64)
    w_t = torch.tensor(ws, dtype=torch.float64)
    ml_t = torch.tensor(mls, dtype=torch.float64)

    loss_ok, st_ok = exact_finite_ml_cone_penalty_torch(cba_t, cov_t, q_t, w_t, ml_t, margin=1e-4)
    assert float(loss_ok.item()) == 0.0, f"False positive on physical PSD tensors: {st_ok}"
    assert st_ok["cone_viol_frac"] == 0.0

    # Inject clear unphysical negative-A and negative-C violations -> must detect & pass finite-diff gradcheck
    cba_bad = cba_t[:16].clone()
    cba_bad[:8, 0] = -0.5
    cba_bad[8:, 2] -= 2.0 * cba_bad[8:, 0].clamp_min(0.1)
    cba_bad.requires_grad_(True)
    # Full finite-diff gradcheck when detach_sig=False (exact autograd of envelope + std_g)
    loss_bad, st_bad = exact_finite_ml_cone_penalty_torch(
        cba_bad, cov_t[:16], q_t[:16], w_t[:16], ml_t[:16], margin=0.0, detach_sig=False
    )
    assert float(loss_bad.item()) > 10.0
    assert st_bad["cone_viol_frac"] > 0.5

    (g_ad,) = torch.autograd.grad(loss_bad, cba_bad)
    eps = 1e-6
    d = torch.from_numpy(rng.normal(size=cba_bad.shape)).double()
    d = d / d.norm()
    f_p = exact_finite_ml_cone_penalty_torch(
        cba_bad.detach() + eps * d, cov_t[:16], q_t[:16], w_t[:16], ml_t[:16], margin=0.0, detach_sig=False
    )[0]
    f_m = exact_finite_ml_cone_penalty_torch(
        cba_bad.detach() - eps * d, cov_t[:16], q_t[:16], w_t[:16], ml_t[:16], margin=0.0, detach_sig=False
    )[0]
    fd = float((f_p - f_m).item()) / (2.0 * eps)
    ad = float((g_ad * d).sum().item())
    assert abs(fd - ad) / max(abs(ad), 1e-6) < 1e-4

    # Default detach_sig=True produces the exact same loss value & finite positive gradient without denominator gaming!
    loss_bad_det, st_bad_det = exact_finite_ml_cone_penalty_torch(
        cba_bad, cov_t[:16], q_t[:16], w_t[:16], ml_t[:16], margin=0.0
    )
    assert abs(float(loss_bad_det.item()) - float(loss_bad.item())) < 1e-12
    assert st_bad_det["cone_viol_frac"] == st_bad["cone_viol_frac"]


def test_t2_born_cone_detection_gradcheck_and_routing():
    """Verify anchor-covariance Full-Born passes on exact Born MC, flags energy kinks, and routes gradients cleanly."""
    rng = np.random.default_rng(777)
    n = 4000
    e_lo, e_hi = 0.20, 8.80
    # Synthetic events in 2 well-populated (|q|, omega) cells with exact Born energy weights
    cell_id = rng.integers(0, 2, size=n)
    q_mag = np.where(cell_id == 0, rng.uniform(0.52, 0.72, size=n), rng.uniform(1.02, 1.22, size=n))
    omega = np.where(cell_id == 0, rng.uniform(0.16, 0.28, size=n), rng.uniform(0.32, 0.44, size=n))
    e_nu = rng.uniform(e_lo, e_hi, size=n)
    # Exact physical Born weights from PSD W_{mu nu}
    J = np.array([1.0, 0.4 + 0.2j, -0.3j, -0.5], dtype=np.complex128)
    W_mat = np.outer(J, np.conj(J))
    cba0 = _exact_leptonic_sigma_cba(0.62, 0.22, MUON_MASS_GEV, W_mat, eta=1.0)
    cba1 = _exact_leptonic_sigma_cba(1.12, 0.38, MUON_MASS_GEV, W_mat, eta=1.0)
    w_exact = np.where(
        cell_id == 0,
        cba0[0] + cba0[1] / e_nu + cba0[2] / (e_nu * e_nu),
        cba1[0] + cba1[1] / e_nu + cba1[2] / (e_nu * e_nu),
    )
    w_exact = np.maximum(w_exact, 1e-4)

    kin = dict(
        e_nu=e_nu,
        q_mag=q_mag,
        omega=omega,
        is_cc=np.ones(n, dtype=bool),
        has_lep=np.ones(n, dtype=bool),
    )
    cells = _build_test_born_op(kin, w_exact, channel="nu14_Ar40", e_lo=e_lo, e_hi=e_hi, k_max=6, min_cell_events=40)
    assert cells.n_cells >= 2

    # 1. Exact Born pool -> chi2/dof near 1.0 and 0 cone violations!
    w_t = torch.from_numpy(w_exact)
    _, st_ok, _ = evaluate_born_and_cone_on_weights(w_t, cells)
    assert st_ok["born_chi2_dof"] < 3.0, f"Unexpected Born excess on exact Born pool: {st_ok}"
    assert st_ok["cone_viol_frac"] == 0.0

    # 2. Inject sharp mid-E non-Born kink (+60% bump around E = 2.0 GeV) -> strong detection + exact gradcheck!
    bump = 1.0 + 0.60 * np.exp(-((np.log(e_nu) - math.log(2.0)) / 0.25) ** 2)
    w_kink = torch.from_numpy(w_exact * bump).requires_grad_(True)
    loss_k, st_k, _ = evaluate_born_and_cone_on_weights(w_kink, cells)
    assert st_k["born_chi2_dof"] > 2.0, f"Failed to detect strong non-Born kink: {st_k}"
    assert float(loss_k.item()) > 1.0

    # Exact gradcheck on differentiable Born loss (cone term intentionally detaches std_g per next test)
    loss_born_only = evaluate_born_and_cone_on_weights(w_kink, cells, cone_weight=0.0)[0]
    (g_ad,) = torch.autograd.grad(loss_born_only, w_kink)
    eps = 1e-6
    d = torch.from_numpy(rng.normal(size=n)).double()
    d = d / d.norm()
    fp = evaluate_born_and_cone_on_weights(w_kink.detach() + eps * d, cells, cone_weight=0.0)[0]
    fm = evaluate_born_and_cone_on_weights(w_kink.detach() - eps * d, cells, cone_weight=0.0)[0]
    fd = float((fp - fm).item()) / (2.0 * eps)
    ad = float((g_ad * d).sum().item())
    assert abs(fd - ad) / max(abs(ad), 1e-6) < 1e-5

    # 3. Gradient routing checks: decoupled_rate_lepton zeros g_lp; within_cell_centered homogenizes each (cell, E-bin)
    g_raw = torch.randn(n, dtype=torch.float64)
    g_dec = route_event_score_gradients(g_raw, cells, routing="decoupled_rate_lepton")
    assert float(g_dec.abs().max().item()) == 0.0
    g_cen = route_event_score_gradients(g_raw, cells, routing="within_cell_centered", leverage_clip=5.0)
    # Within any (cell, e_bin) with >= 2 events, all events share identical centered weight (zero within-cell hadron spread!)
    eb = ((cells.u_i + 1.0) * 4.0).floor().long().clamp(0, 7)
    m0 = (cells.cell_of_idx == 0) & (eb == 0)
    if int(m0.sum()) >= 2:
        vals = g_cen[cells.idx[m0]]
        assert float((vals - vals[0]).abs().max().item()) < 1e-12


def test_t2_charge_symmetry_exact_finite_ml_identity():
    """Verify finite-m_l Charge Symmetry penalty vanishes on exact (nu, nubar) PSD pairs (abs & normalized)."""
    reg = _make_sample_registry(with_abs_rate=True)
    cfg = TheoryRegularizerConfig(mode="t2", e_lo=0.20, e_hi=9.0)
    mgr = M2TheoryRegularizerManager(cfg, reg, list(reg["channels"].keys()))

    q_v, w_v = 0.85, 0.30
    J = np.array([1.2, 0.5 - 0.3j, 0.2 + 0.4j, -0.7], dtype=np.complex128)
    W_mat = np.outer(J, np.conj(J))
    cba_nu = _exact_leptonic_sigma_cba(q_v, w_v, MUON_MASS_GEV, W_mat, eta=1.0)
    cba_nb = _exact_leptonic_sigma_cba(q_v, w_v, MUON_MASS_GEV, W_mat, eta=-1.0)

    def _bundle(cba_np, scale=1.0):
        return dict(
            kind="fallback",
            cba=torch.as_tensor(np.asarray(cba_np * scale, dtype=np.float64)[None, :], dtype=torch.float64),
            cov_cba=torch.eye(3, dtype=torch.float64)[None] * 1e-4,
            q_t=torch.tensor([q_v], dtype=torch.float64),
            w_t=torch.tensor([w_v], dtype=torch.float64),
            ml_t=torch.tensor([MUON_MASS_GEV], dtype=torch.float64),
            key_to_idx={(3, 2, True): 0},
        )

    # Exact absolute pair -> exact 0 loss!
    l_abs = mgr._matched_csym_cba_loss(_bundle(cba_nu), _bundle(cba_nb), isospin_asym=0.0, has_abs=True)
    assert float(l_abs.item()) < 1e-12

    # Normalized-only pair scaled by 0.52 (unknown total xsec ratio) -> exact 0 loss via single-scalar profiling!
    l_norm = mgr._matched_csym_cba_loss(_bundle(cba_nu, 1.0), _bundle(cba_nb, 0.52), isospin_asym=0.0, has_abs=False)
    assert float(l_norm.item()) < 1e-12

    # Violated pair (corrupt A_nubar) -> large positive loss!
    cba_bad = cba_nb.copy()
    cba_bad[2] += 1.0
    l_bad = mgr._matched_csym_cba_loss(_bundle(cba_nu), _bundle(cba_bad), isospin_asym=0.0, has_abs=True)
    assert float(l_bad.item()) > 10.0


def test_t3_four_point_twin_stencil_exact_annihilation_lips_jacobian_and_tail_gating():
    """Verify 4-point annihilator, exact LIPS 1/E Jacobian, lab-twin invariance, rule_perm, and tail gating."""
    rng = np.random.default_rng(2026)
    n = 32
    e_grid = torch.tensor(
        np.exp(np.linspace(math.log(0.7), math.log(6.0), 4))[None, :] * rng.uniform(0.9, 1.1, size=(n, 1)),
        dtype=torch.float64,
    )
    w_ann = four_point_born_annihilator_weights(e_grid)
    # Exact annihilation of {1, 1/E, 1/E^2} to machine precision
    assert float(w_ann.sum(dim=-1).abs().max().item()) < 1e-13
    assert float((w_ann / e_grid).sum(dim=-1).abs().max().item()) < 1e-13
    assert float((w_ann / (e_grid * e_grid)).sum(dim=-1).abs().max().item()) < 1e-13
    assert float((torch.linalg.vector_norm(w_ann, dim=-1) - 1.0).abs().max().item()) < 1e-13

    # Exact Born cross-section sigma_+(E) + sigma_-(E) in span{1, 1/E, 1/E^2}
    # Including non-zero k_perp/E terms that CANCEL in the pi-mirror average!
    C = torch.tensor(rng.uniform(0.5, 2.0, size=(n, 1)), dtype=torch.float64)
    B = torch.tensor(rng.uniform(-0.2, 0.5, size=(n, 1)), dtype=torch.float64)
    A = torch.tensor(rng.uniform(0.05, 0.3, size=(n, 1)), dtype=torch.float64)
    odd_kperp = 0.15 * torch.sqrt((e_grid - 0.5).clamp_min(0.01)) / e_grid
    sig_plus = C + B / e_grid + A / (e_grid * e_grid) + odd_kperp
    sig_minus = C + B / e_grid + A / (e_grid * e_grid) - odd_kperp

    # 1. d_q_omega measure -> exact 0.0 loss
    loss_dqw, st_dqw = compute_twin_stencil_loss_from_log_sigma(
        torch.log(sig_plus), torch.log(sig_minus), e_grid, density_measure="d_q_omega", tail_quantile=1.0
    )
    assert float(loss_dqw.item()) < 1e-24
    assert st_dqw["t3_rms_res"] < 1e-12

    # 2. LIPS measure (p_LIPS = E * sigma_{d_q_omega}) -> density_measure="lips" applies exact -log(E) -> 0.0!
    loss_lips, _ = compute_twin_stencil_loss_from_log_sigma(
        torch.log(sig_plus * e_grid), torch.log(sig_minus * e_grid), e_grid, density_measure="lips", tail_quantile=1.0
    )
    assert float(loss_lips.item()) < 1e-24

    # 3. Quantile tail-gating rejects 10% extreme outlier rows (simulating K91 order-flip tail cliff!)
    log_p_tail = torch.log(sig_plus).clone()
    log_p_tail[:3, 1] += 8.0  # 3/32 (~9.4%) corrupted K91 tail rows at an interior energy point!
    loss_ungated, _ = compute_twin_stencil_loss_from_log_sigma(
        log_p_tail, torch.log(sig_minus), e_grid, tail_quantile=1.0
    )
    loss_gated, st_g = compute_twin_stencil_loss_from_log_sigma(
        log_p_tail, torch.log(sig_minus), e_grid, tail_quantile=0.85
    )
    assert float(loss_ungated.item()) > 0.01
    assert float(loss_gated.item()) < 1e-20
    assert st_g["t3_n_kept"] < n

    # 4. Exact lab twin rotation + pi-mirror invariance of (|q|, omega, Q^2, 4-momentum conservation)
    E0 = np.array([2.0, 3.5], dtype=np.float64)
    p_l_mag = np.array([1.2, 2.1], dtype=np.float64)
    th_l = np.array([0.45, 0.35], dtype=np.float64)
    lep0 = np.stack(
        [
            np.sqrt(p_l_mag**2 + MUON_MASS_GEV**2),
            p_l_mag * np.sin(th_l),
            np.zeros(2),
            p_l_mag * np.cos(th_l),
        ],
        axis=1,
    )
    mt = 37.2155
    tot0 = np.stack([E0 + mt, np.zeros(2), np.zeros(2), E0], axis=1)
    # 2 hadronic slots summing to tot0 - lep0
    h1 = np.array([[1.25, -0.30, 0.20, 0.65], [1.45, -0.45, -0.15, 0.80]], dtype=np.float64)
    h2 = (tot0 - lep0) - h1
    had0 = np.stack([h1, h2], axis=1)

    E_new = np.array([4.0, 5.5], dtype=np.float64)
    for mir in (False, True):
        l2, h2_rot, ok = _make_lab_twin_np(E0, lep0, had0, E_new, apply_pi_mirror=mir)
        assert bool(ok.all())
        q0 = np.stack([E0, np.zeros(2), np.zeros(2), E0], axis=1) - lep0
        q2 = np.stack([E_new, np.zeros(2), np.zeros(2), E_new], axis=1) - l2
        assert np.allclose(q0[:, 0], q2[:, 0], atol=1e-12)
        assert np.allclose(np.linalg.norm(q0[:, 1:], axis=1), np.linalg.norm(q2[:, 1:], axis=1), atol=1e-12)
        # Exact 4-momentum conservation
        tot2 = np.stack([E_new + mt, np.zeros(2), np.zeros(2), E_new], axis=1)
        assert np.allclose(l2 + h2_rot.sum(axis=1), tot2, atol=1e-12)

    # 5. canonical_rule_perm keeps closure slot n - 1 last and sorts independent slots by descending |p|
    rows_p = {
        "p": torch.tensor([[[1.0, 0.1, 0.0, 0.2], [2.0, 0.0, 0.0, 1.8], [37.5, 0.0, 0.0, -0.5], [0.0, 0.0, 0.0, 0.0]]]),
        "slot_mask": torch.tensor([[True, True, True, False]]),
        "classes": torch.tensor([[10, 20, 99, 0]]),
        "lep_slot": torch.tensor([0]),
    }
    perm = canonical_rule_perm(rows_p)
    assert perm[0].tolist() == [1, 0, 2, 3]
    rows_s = apply_slot_perm(rows_p, perm)
    assert int(rows_s["lep_slot"][0].item()) == 1
    assert int(rows_s["classes"][0, 2].item()) == 99


def test_t4_azimuthal_n3_suppression_zero_bias_on_n12_and_detects_n34():
    """Verify T4 does NOT penalize physical n=1,2 harmonics and strongly detects unphysical n=3,4."""
    rng = np.random.default_rng(123)
    n = 4000
    phi = rng.uniform(-math.pi, math.pi, size=n)
    kin = dict(phi_q=phi, valid_phi=np.ones(n, dtype=bool))

    # Physical n=1,2 modulation ONLY -> n=3,4 moments are pure noise (~0 excess!)
    w_phys = torch.from_numpy(1.0 + 0.35 * np.cos(phi) + 0.25 * np.cos(2.0 * phi))
    l_ok, st_ok = evaluate_az_n3_on_weights(w_phys, kin, harmonics=(3, 4))
    assert st_ok["az_chi2_dof"] < 3.0
    assert float(l_ok.item()) < 2.0

    # Unphysical n=3 harmonic -> huge chi2/dof + exact finite-diff gradient check!
    w_bad = torch.from_numpy(1.0 + 0.45 * np.cos(3.0 * phi)).requires_grad_(True)
    l_bad, st_bad = evaluate_az_n3_on_weights(w_bad, kin, harmonics=(3, 4))
    assert st_bad["az_chi2_dof"] > 50.0
    assert float(l_bad.item()) > 10.0

    (g_ad,) = torch.autograd.grad(l_bad, w_bad)
    eps = 1e-6
    d = torch.from_numpy(rng.normal(size=n)).double()
    d = d / d.norm()
    fp = evaluate_az_n3_on_weights(w_bad.detach() + eps * d, kin, harmonics=(3, 4))[0]
    fm = evaluate_az_n3_on_weights(w_bad.detach() - eps * d, kin, harmonics=(3, 4))[0]
    fd = float((fp - fm).item()) / (2.0 * eps)
    ad = float((g_ad * d).sum().item())
    assert abs(fd - ad) / max(abs(ad), 1e-6) < 1e-5


def test_manager_ddp_async_hold_predicates():
    """Verify exact DDP async-hold predicates across T1, decoupled T2, and joint T2 modes."""
    reg = _make_sample_registry(with_abs_rate=True)
    chans = list(reg["channels"].keys())

    # T1 only: holds C async on t1_every steps, NEVER holds K async!
    m_t1 = M2TheoryRegularizerManager(TheoryRegularizerConfig(mode="t1", t1_every=2), reg, chans)
    assert not m_t1.needs_k_grad_on_step(1) and not m_t1.needs_k_grad_on_step(2)
    assert not m_t1.needs_c_grad_on_step(1) and m_t1.needs_c_grad_on_step(2)

    # T2 decoupled (c_z_rate): holds C async ONLY on every=8 steps, NEVER holds K async!
    m_t2d = M2TheoryRegularizerManager(
        TheoryRegularizerConfig(mode="t2", every=8, t2_grad_scope="c_z_rate"), reg, chans
    )
    assert not m_t2d.needs_k_grad_on_step(8)
    assert not m_t2d.needs_c_grad_on_step(7) and m_t2d.needs_c_grad_on_step(8)

    # T2 joint (joint_zck): holds BOTH K and C async ONLY on every=8 steps!
    m_t2j = M2TheoryRegularizerManager(
        TheoryRegularizerConfig(mode="t2", every=8, t2_grad_scope="joint_zck"), reg, chans
    )
    assert not m_t2j.needs_k_grad_on_step(7) and m_t2j.needs_k_grad_on_step(8)
    assert not m_t2j.needs_c_grad_on_step(7) and m_t2j.needs_c_grad_on_step(8)


def test_ddp_async_in_flight_slice_isolation():
    """Verify step_backward NEVER reads or writes gradient slices owned by an in-flight NCCL all_reduce."""
    reg = _make_sample_registry(with_abs_rate=True)
    chans = ["nu14_Ar40", "nu12_Ar40", "nu14_C12", "nu-14_C12"]

    class _DummyFlat:
        def __init__(self, params: list[nn.Parameter], k_only_end: int | None = None):
            total = sum(p.numel() for p in params)
            self.flat = torch.zeros(total, dtype=torch.float32)
            self.views = []
            o = 0
            for p in params:
                v = self.flat[o : o + p.numel()].view_as(p)
                p.grad = v
                self.views.append(v)
                o += p.numel()
            self.k_only_end = total if k_only_end is None else int(k_only_end)
            self._async_work = None
            self._async_mode = None

    class _TinyZMap(nn.Module):
        def __init__(self, n_worlds: int, zdim: int = 8):
            super().__init__()
            self.z = nn.Parameter(torch.randn(n_worlds, zdim))

        def label_z(self, idx: torch.Tensor) -> torch.Tensor:
            return self.z[idx]

    class _TinyC(nn.Module):
        def __init__(self, zdim: int = 8):
            super().__init__()
            self.w = nn.Parameter(torch.randn(len(chans), zdim) * 3.0)
            self.rate_head = nn.Linear(1, 1)  # marks has_abs_rate capability

        def predict_log_sigma_tot(self, channel: str, e_grid: torch.Tensor, z_batch: torch.Tensor):
            ci = chans.index(channel)
            # Strong oscillatory rate curve -> huge T1 gradient on both C.w and ZMap.z!
            s = (z_batch @ self.w[ci])[:, None]
            lsig = s * torch.sin(4.0 * torch.log(e_grid.double().clamp_min(0.1)))
            return lsig, torch.exp(lsig)

    torch.manual_seed(77)
    k_dummy = nn.Linear(4, 4)
    zmap = _TinyZMap(len(reg["worlds"]), zdim=8)
    c_mod = _TinyC(zdim=8)
    network = nn.ModuleDict({"composition": c_mod, "kinematics": k_dummy, "context": nn.Identity(), "zmap": zmap})

    k_params = list(k_dummy.parameters())
    z_params = list(zmap.parameters())
    k_only_end = sum(p.numel() for p in k_params)
    k_flat = _DummyFlat(k_params + z_params, k_only_end=k_only_end)
    c_flat = _DummyFlat(list(c_mod.parameters()))

    # Seed NLL gradients across all slices; mark K-only slice as IN-FLIGHT async NCCL all_reduce!
    k_sentinel = torch.full((k_only_end,), 123.456, dtype=torch.float32)
    k_flat.flat[:k_only_end].copy_(k_sentinel)
    k_flat.flat[k_only_end:].fill_(1.0)
    c_flat.flat.fill_(1.0)
    k_flat._async_work = object()
    k_flat._async_mode = "k_only"
    c_flat._async_work = None

    pre_z_norm = float(torch.linalg.vector_norm(k_flat.flat[k_only_end:]).item())
    pre_c_norm = float(torch.linalg.vector_norm(c_flat.flat).item())
    pre_z = k_flat.flat[k_only_end:].clone()
    pre_c = c_flat.flat.clone()

    cfg = TheoryRegularizerConfig(
        mode="t1", t1_every=1, t1_weight=50.0, t1_detach_z=False, t2_max_grad_ratio=0.10
    )
    mgr = M2TheoryRegularizerManager(cfg, reg, chans, c_model=c_mod)
    met = mgr.step_backward(
        step=1,
        network=network,
        ema=None,
        k_trainer=None,
        ucat={},
        device=torch.device("cpu"),
        k_flat=k_flat,
        c_flat=c_flat,
    )
    # 1. K-only slice MUST be 100% bitwise untouched and NOT audited/capped while _async_work is active!
    assert torch.equal(k_flat.flat[:k_only_end], k_sentinel)
    assert "grad_ratio_k" not in met
    # 2. ZMap slice & C slice MUST be safely capped to <= 0.10 * ||g_nll||!
    dz = float(torch.linalg.vector_norm(k_flat.flat[k_only_end:] - pre_z).item())
    dc = float(torch.linalg.vector_norm(c_flat.flat - pre_c).item())
    assert dz <= 0.1001 * pre_z_norm
    assert dc <= 0.1001 * pre_c_norm
    assert "grad_ratio_z" in met and "grad_ratio_c" in met

    # Case B: c_flat has an in-flight async all_reduce -> c_flat MUST be completely untouched!
    c_sentinel = torch.full_like(c_flat.flat, -77.25)
    c_flat.flat.copy_(c_sentinel)
    c_flat._async_work = object()
    c_flat._async_mode = "full"
    k_flat._async_work = None
    k_flat._async_mode = None
    cfg_none_t1 = TheoryRegularizerConfig(mode="t2", every=10, t2_max_grad_ratio=0.10)
    mgr2 = M2TheoryRegularizerManager(cfg_none_t1, reg, chans, c_model=c_mod)
    met2 = mgr2.step_backward(
        step=1,
        network=network,
        ema=None,
        k_trainer=None,
        ucat={},
        device=torch.device("cpu"),
        k_flat=k_flat,
        c_flat=c_flat,
    )
    assert torch.equal(c_flat.flat, c_sentinel)
    assert "grad_ratio_c" not in met2
    assert "grad_ratio_k" in met2


def test_t2_t4_stream_separation_preserves_az_grad_and_t2_k_isolation():
    """Verify T2 and T4 differentiate separately: T4 keeps full cos(3 phi) grad (no cell averaging),
    T2 with c_z_rate leaks 0.0 grad into K, and T4 leaks 0.0 grad into C!
    """
    reg = _make_sample_registry(with_abs_rate=False)
    chans = ["nu14_Ar40"]
    rng = np.random.default_rng(2026)
    n = 1200

    e_nu = rng.uniform(0.6, 8.5, size=n)
    q_mag = rng.uniform(0.55, 0.72, size=n)
    omega = rng.uniform(0.18, 0.27, size=n)
    phi_q = rng.uniform(-math.pi, math.pi, size=n)
    kin = dict(
        e_nu=e_nu,
        q_mag=q_mag,
        omega=omega,
        is_cc=np.ones(n, dtype=bool),
        has_lep=np.ones(n, dtype=bool),
        phi_q=phi_q,
        valid_phi=np.ones(n, dtype=bool),
    )
    w0 = np.ones(n, dtype=np.float64)
    cells = _build_test_born_op(kin, w0, channel="nu14_Ar40", e_lo=0.2, e_hi=9.0, k_max=6, min_cell_events=40)
    assert cells.n_cells >= 1

    # Perturb logp so BOTH Born (energy oscillation) and T4 (cos 3 phi) have strong gradients!
    lp_val = torch.from_numpy(0.35 * np.sin(3.0 * np.log(e_nu)) + 0.45 * np.cos(3.0 * phi_q)).double()
    lp0 = torch.zeros(n, dtype=torch.float64)
    lsig_val = torch.zeros(n, dtype=torch.float64)

    # Exact reference T4 event gradient directly from evaluate_az_n3_on_weights (matching cfg.t2_huber_delta=3.0)
    lp_ref = lp_val.clone().requires_grad_(True)
    w_ref = torch.exp((lsig_val + (lp_ref - lp0).clamp(-4.0, 4.0)).clamp(-60.0, 40.0))
    l_t4_ref, _ = evaluate_az_n3_on_weights(
        w_ref, kin, anchor_weights=torch.ones(n, dtype=torch.float64), huber_delta=3.0
    )
    (g_t4_ref,) = torch.autograd.grad(l_t4_ref, lp_ref)
    assert float(g_t4_ref.norm().item()) > 1e-3

    # Build a tiny manager with t2_grad_scope="c_z_rate", t4_grad_scope="joint_zck", within_cell_centered
    cfg = TheoryRegularizerConfig(
        mode="t2+t4",
        every=1,
        t2_weight=0.05,
        t4_weight=0.05,
        t2_grad_scope="c_z_rate",
        t2_grad_routing="within_cell_centered",
        t4_grad_scope="joint_zck",
        t2_channels=("nu14_Ar40",),
        t2_leverage_clip=5.0,
    )
    mgr = M2TheoryRegularizerManager(cfg, reg, chans)
    assert mgr.pool_cache is not None

    # Spy network & chunk evaluator to verify exact gradient stream separation
    k_param = nn.Parameter(torch.zeros(n, dtype=torch.float64))
    c_param = nn.Parameter(torch.zeros(n, dtype=torch.float64))
    z_param = nn.Parameter(torch.zeros(4, dtype=torch.float64))

    class _SpyZMap(nn.Module):
        def __init__(self):
            super().__init__()
            self.z = z_param

        def label_z(self, idx: torch.Tensor) -> torch.Tensor:
            return self.z[None].expand(len(idx), -1)

    class _SpyC(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = c_param
            self.rate_head = None

        def predict_log_sigma_tot(self, channel, e_grid, z_b):
            out = (self.p[: e_grid.shape[-1]] * 0.0 + z_b.sum() * 0.0)[None, :]
            return out, torch.exp(out)

    class _SpyK(nn.Module):
        def __init__(self):
            super().__init__()
            self.p = k_param

    calls: list[dict] = []

    def _spy_nograd(*_a, **_kw):
        return lp_val.clone(), torch.ones(n, dtype=torch.bool)

    def _spy_chunk(
        ch, r_sub, phys, geo, z_live, *, c_model, k_model, context, zmap, ucat, device, include_k_grad, include_c_grad
    ):
        calls.append(dict(include_k=include_k_grad, include_c=include_c_grad, z_req=bool(z_live.requires_grad)))
        lp_out = torch.zeros(n, dtype=torch.float64)
        if include_k_grad:
            lp_out = lp_out + k_model.p + 0.0 * z_live.sum()
        if include_c_grad:
            lp_out = lp_out + c_model.p + 0.0 * z_live.sum()
        return lp_out, torch.ones(n, dtype=torch.bool)

    mgr.pool_cache.eval_pool_conditional_logp_nograd = _spy_nograd  # type: ignore[method-assign]
    mgr.pool_cache.eval_single_chunk_conditional_logp = _spy_chunk  # type: ignore[method-assign]
    mgr.pool_cache.last_refresh_step = 1
    mgr.pool_cache.entries = [
        dict(
            channel="nu14_Ar40",
            e_nu=torch.from_numpy(e_nu),
            kin=kin,
            logp0_cond=lp0,
            ok0=torch.ones(n, dtype=torch.bool),
            sig0_anchor=torch.ones(n, dtype=torch.float64),
            born_obj=cells,
            probe_idx=0,
            recipe=ZProbeRecipe(world_a=0, world_b=1, alpha=0.5, region="interior"),
            is_extrap=False,
            chunk_slices=[slice(0, n)],
            geo_chunks=[(dict(), dict(), dict())],
        )
    ]

    net = nn.ModuleDict({"composition": _SpyC(), "kinematics": _SpyK(), "context": nn.Identity(), "zmap": _SpyZMap()})
    _, met = mgr._run_t2_t4(1, network=net, ema=None, k_trainer=None, ucat={}, device=torch.device("cpu"), backward_scale=1.0)
    assert met["t4_az_loss"] > 0.0

    # Verify strict stream separation:
    #   - T2 stream called with (include_k=False, include_c=True) -> NEVER writes to k_param!
    #   - T4 stream called with (include_k=True, include_c=False) -> NEVER writes to c_param!
    assert any((not c["include_k"]) and c["include_c"] for c in calls)
    assert any(c["include_k"] and (not c["include_c"]) for c in calls)
    assert k_param.grad is not None and c_param.grad is not None

    # Cosine similarity between k_param.grad (pure T4 stream) and exact unaveraged T4 gradient MUST be > 0.99!
    # (Before the fix, within_cell_centered collapsed it to cosine ~0.03 and 30x norm drop!)
    g_k = k_param.grad.detach()
    cos_t4 = float(torch.dot(g_k, g_t4_ref) / (g_k.norm() * g_t4_ref.norm()).clamp_min(1e-12))
    assert cos_t4 > 0.99, f"T4 azimuthal gradient collapsed (cosine={cos_t4:.4f})"
    ratio_t4 = float(g_k.norm() / (0.05 * g_t4_ref.norm()).clamp_min(1e-12))
    assert 0.85 <= ratio_t4 <= 1.05, f"Unexpected T4 gradient norm ratio={ratio_t4:.4f}"


def test_has_abs_rate_false_zero_rate_head_leak_across_pool_and_t3(cpu_m2_env):
    """Verify normalized-only (has_abs_rate=False) strictly bypasses C.rate_head with exact 0.0 grad
    on BOTH single-z' pool queries (TheoryPoolCache/T2) AND batched row dicts (TwinStencil/T3).
    """
    ucat, _ = cpu_m2_env
    reg_no_abs = _make_sample_registry(with_abs_rate=False)
    chans = ["nu14_Ar40", "nu12_Ar40"]
    zmap = _TestZMap(n_worlds=len(reg_no_abs["worlds"]), zdim=16, ndial=4, seed=103)
    c = make_multichan_composition(
        ucat, zmap, channels=chans, device="cpu", seed=19, small=True, rate_head=True, e_lo=0.20, e_hi=9.0
    )
    assert c.rate_head is not None
    # Give rate_head & zp_inj non-zero weights so any accidental call visibly perturbs output & produces non-zero grad!
    with torch.no_grad():
        for p in c.rate_head.parameters():
            p.fill_(0.35)
        nn.init.normal_(c.zp_inj.net[2].weight, 0.0, 0.25)
        nn.init.normal_(c.s_head.weight, 0.0, 0.25)

    # TwinStencilRegularizer must resolve ch_has_abs_rate=False for normalized-only banks!
    t3 = TwinStencilRegularizer(TheoryRegularizerConfig(mode="t3"), reg_no_abs, active_channels=chans, c_model=c)
    assert all(not v for v in t3.ch_has_abs_rate.values())
    pool_cache = TheoryPoolCache(TheoryRegularizerConfig(mode="t2"), reg_no_abs, chans, c_model=c)
    assert all(not v for v in pool_cache.ch_has_abs_rate.values())

    # 1. Single continuous z' query (TheoryPoolCache.refresh & _run_t2_t4 path)
    z_p = torch.randn(16, requires_grad=True)
    e_1d = torch.linspace(0.4, 8.0, 12, dtype=torch.float64)
    lsig_no_rh, _ = _eval_log_sigma_respecting_abs_rate(c, "nu14_Ar40", e_1d, z_p, use_rate_head=False)
    lsig_with_rh, _ = _eval_log_sigma_respecting_abs_rate(c, "nu14_Ar40", e_1d, z_p, use_rate_head=True)
    assert float((lsig_with_rh - lsig_no_rh).abs().max().item()) > 0.1  # rate_head really was non-trivial!

    c.zero_grad(set_to_none=True)
    lsig_no_rh.sum().backward()
    for pname, p in c.rate_head.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"Leak into rate_head.{pname}!"
    assert z_p.grad is not None and float(z_p.grad.abs().max().item()) > 0.0

    # 2. Batched rows_d query (TwinStencilRegularizer.compute_loss_on_batch path)
    bsz = 6
    rows_d = dict(
        zp_world=torch.zeros(bsz, dtype=torch.long),
        zp_dial=torch.zeros(bsz, 1, 4, dtype=torch.float32),
        zp_free=torch.zeros(bsz, 1, 16, dtype=torch.float32),
    )
    en_b = torch.linspace(0.5, 6.0, bsz, dtype=torch.float64)
    lsig_b_no, _ = _eval_log_sigma_respecting_abs_rate(c, "nu14_Ar40", en_b, rows_d, use_rate_head=False)
    lsig_b_yes, _ = _eval_log_sigma_respecting_abs_rate(c, "nu14_Ar40", en_b, rows_d, use_rate_head=True)
    assert float((lsig_b_yes - lsig_b_no).abs().max().item()) > 0.1

    c.zero_grad(set_to_none=True)
    lsig_b_no.sum().backward()
    for pname, p in c.rate_head.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, f"T3 leak into rate_head.{pname}!"
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in c.s_head.parameters())


def test_cell_mass_normalization_detached_stdg_and_massless_upper_edge():
    """Verify (a) cell-mass normalization kills mass-shrinkage gaming while keeping raw CBA for LFU/CSym,
    (b) detached std_g eliminates parabolic-arc gradient sign flips, and
    (c) exact massless upper edge catches (1, -0.4, +10) for m_l=0 with 0/500 PSD false positives!
    """
    # (a) Cell-mass normalization invariance on fallback cells
    rng = np.random.default_rng(77)
    n = 1500
    e_nu = rng.uniform(0.6, 8.5, size=n)
    q_mag = rng.uniform(0.55, 0.72, size=n)
    omega = rng.uniform(0.18, 0.27, size=n)
    kin = dict(
        e_nu=e_nu, q_mag=q_mag, omega=omega, is_cc=np.ones(n, dtype=bool), has_lep=np.ones(n, dtype=bool)
    )
    w0 = np.ones(n, dtype=np.float64)
    cells = _build_test_born_op(kin, w0, channel="nu14_Ar40", e_lo=0.2, e_hi=9.0, k_max=6, min_cell_events=40)
    assert cells.n_cells >= 1

    # Non-Born weights so both Born and Cone losses are strictly > 0
    w_base = torch.from_numpy(1.0 + 0.35 * np.sin(3.5 * np.log(e_nu))).double().requires_grad_(True)
    l1, m1, b1 = evaluate_born_and_cone_on_weights(w_base, cells, normalize_cell_mass=True)
    l2, m2, b2 = evaluate_born_and_cone_on_weights(0.5 * w_base.detach(), cells, normalize_cell_mass=True)
    assert abs(m1["born_chi2_dof"] - m2["born_chi2_dof"]) < 1e-12
    assert abs(m1["cone_loss"] - m2["cone_loss"]) < 1e-12
    assert abs(float(l1.item()) - float(l2.item())) < 1e-12
    # Unnormalized cba_bundle['cba'] MUST scale by 0.5 for cross-channel LFU / Charge-Symmetry!
    assert float((b2["cba"] - 0.5 * b1["cba"].detach()).abs().max().item()) < 1e-12
    # Euler's theorem for 0-homogeneous per-cell function: sum_{i in c} w_i * dL/dw_i == 0!
    (gw,) = torch.autograd.grad(l1, w_base)
    for c_idx in range(cells.n_cells):
        idx_t = cells.idx[cells.cell_of_idx == c_idx]
        euler_sum = float((w_base.detach()[idx_t] * gw[idx_t]).sum().item())
        assert abs(euler_sum) < 1e-11, f"Non-zero radial mass-shrinkage gradient: {euler_sum}"

    # (b) Detached std_g eliminates parabolic-arc gradient sign flip at (C, B, A) = (1, -0.35, -0.5)
    q_t = torch.tensor([0.8], dtype=torch.float64)
    w_t = torch.tensor([0.4], dtype=torch.float64)
    ml_mu = torch.tensor([MUON_MASS_GEV], dtype=torch.float64)
    cov = torch.eye(3, dtype=torch.float64).unsqueeze(0) * 1e-4
    cba_arc = torch.tensor([[1.0, -0.35, -0.5]], dtype=torch.float64, requires_grad=True)
    l_det, st_det = exact_finite_ml_cone_penalty_torch(cba_arc, cov, q_t, w_t, ml_mu, margin=0.0, detach_sig=True)
    assert st_det["cone_max_z"] > 10.0
    (g_det,) = torch.autograd.grad(l_det, cba_arc)
    # Both dL/dC and dL/dA MUST be negative (pushing C UP and A UP back into the PSD cone!)
    assert float(g_det[0, 0].item()) < -1.0, f"Parabolic-arc dL/dC sign flip: {g_det[0].tolist()}"
    assert float(g_det[0, 2].item()) < -5.0, f"Unexpected dL/dA: {g_det[0].tolist()}"

    # (c) Exact massless upper edge catches (1, -0.4, +10.0) for m_l=0 while allowing it for finite m_mu!
    cba_hi = torch.tensor([[1.0, -0.4, 10.0]], dtype=torch.float64)
    l_ml0, st_ml0 = exact_finite_ml_cone_penalty_torch(
        cba_hi, cov, q_t, w_t, torch.tensor([0.0], dtype=torch.float64), margin=0.0
    )
    l_mlmu, st_mlmu = exact_finite_ml_cone_penalty_torch(cba_hi, cov, q_t, w_t, ml_mu, margin=0.0)
    assert st_ml0["cone_max_z"] > 50.0 and float(l_ml0.item()) > 50.0
    assert float(l_mlmu.item()) == 0.0 and st_mlmu["cone_max_z"] <= 0.0

    # 0 / 500 false positives on conserved massless (m_l=0) rank-1 PSD tensors!
    cba_m0_list, q_m0_list, w_m0_list = [], [], []
    for _ in range(500):
        q_v = float(rng.uniform(0.3, 2.5))
        w_v = float(rng.uniform(0.05, 0.85 * q_v))
        # Conserved 4-vector: q . v = w*v0 - q*v3 = 0 => v0 = (q/w)*v3
        v1 = rng.normal() + 1j * rng.normal()
        v2 = rng.normal() + 1j * rng.normal()
        v3 = rng.normal() + 1j * rng.normal()
        v0 = (q_v / w_v) * v3
        v = np.array([v0, v1, v2, v3], dtype=np.complex128)
        W_mat = np.outer(v, v.conj())
        cba_m0_list.append(_exact_leptonic_sigma_cba(q_v, w_v, 0.0, W_mat, eta=1.0))
        q_m0_list.append(q_v)
        w_m0_list.append(w_v)
    cba_m0_t = torch.tensor(np.stack(cba_m0_list), dtype=torch.float64)
    cov_m0 = torch.eye(3, dtype=torch.float64)[None].expand(500, -1, -1) * 1e-4
    l_m0_psd, st_m0_psd = exact_finite_ml_cone_penalty_torch(
        cba_m0_t,
        cov_m0,
        torch.tensor(q_m0_list, dtype=torch.float64),
        torch.tensor(w_m0_list, dtype=torch.float64),
        torch.zeros(500, dtype=torch.float64),
        margin=0.0,
    )
    assert float(l_m0_psd.item()) == 0.0, f"Massless PSD false positive! max_z={st_m0_psd['cone_max_z']}"
    assert st_m0_psd["cone_max_z"] <= 1e-6


def test_t2_initial_rows_exact_2col_scalars_and_4vec_beam(monkeypatch):
    """Verify TheoryPoolCache._make_initial_rows_for_energies calls brc_kmag(beam, P, W) and
    2-arg scalar_context(E_beam, W), producing exact [B, 2] scalars and [B, 4] beam (no 3-col fallback!).
    """
    import importlib

    seen: dict[str, tuple] = {}

    def _fake_brc_kmag(beam: torch.Tensor, p_tot: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        seen["brc_kmag"] = (tuple(beam.shape), tuple(p_tot.shape), tuple(w.shape))
        return (beam[:, 0] * (p_tot[:, 0] - beam[:, 0])) / w.clamp_min(1e-12)

    def _fake_scalar_context(e_beam: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
        seen["scalar_context"] = (tuple(e_beam.shape), tuple(w.shape))
        return torch.stack([torch.log(e_beam.clamp_min(1e-6)), torch.log(w.clamp_min(1e-6))], dim=-1)

    patched_kmag = False
    patched_sc = False
    for modname in (
        "nutmeg.m2.brc",
        "nutmeg.m2.brc_peel",
        "nutmeg.m2.theory_reg.t2_pool",
    ):
        try:
            mod = importlib.import_module(modname)
        except ImportError:
            continue
        if hasattr(mod, "brc_kmag"):
            monkeypatch.setattr(mod, "brc_kmag", _fake_brc_kmag)
            patched_kmag = True
        if hasattr(mod, "scalar_context"):
            monkeypatch.setattr(mod, "scalar_context", _fake_scalar_context)
            patched_sc = True
    assert patched_kmag and patched_sc

    tbl = types.SimpleNamespace(initial_classes=torch.tensor([1, 2], dtype=torch.long), slot_cap=33)
    rows = TheoryPoolCache._make_initial_rows_for_energies(
        "nu14_Ar40", tbl, np.array([1.0, 2.5, 5.0]), torch.zeros(16), ndial=4
    )
    assert seen["brc_kmag"] == ((3, 4), (3, 4), (3,))
    assert seen["scalar_context"] == ((3,), (3,))
    assert tuple(rows["beam"].shape) == (3, 4)
    assert tuple(rows["P"].shape) == (3, 4)
    assert tuple(rows["scalars"].shape) == (3, 2)
    assert tuple(rows["kmag"].shape) == (3,)


def test_t2_sample_chunk_decoupling_and_nonzero_cells_metric():
    """Verify T2 decouples t2_sample_chunk (16384) from t2_score_chunk (512), builds >0 cells on a
    flat-E 8192-event pool (even when normalized PDF weights have mean ~0.11!), and logs t2_n_cells > 0.
    """
    cfg = TheoryRegularizerConfig(mode="t1_t2")
    assert cfg.t2_pool_size == 8192
    assert cfg.t2_sample_chunk == 16384
    assert cfg.t2_score_chunk == 512
    assert cfg.t2_sample_chunk > cfg.t2_score_chunk
    assert cfg.t2_n_probes == 2
    assert cfg.t2_pool_refresh_every == 200
    assert cfg.t2_born_n_min == 50.0
    assert cfg.t2_dq_fine == 0.20
    assert cfg.t2_dw_fine == 0.10
    assert cfg.t2_parent_factor == 2

    # Realistic 8192-event flat-E [0.2, 9.0) GeV CC kinematics distribution across QE/RES/DIS
    rng = np.random.default_rng(20261206)
    n = 8192
    e_nu = rng.uniform(0.2, 8.999, size=n)
    q_mag = np.clip(rng.gamma(shape=2.2, scale=0.45, size=n), 0.15, 3.8)
    omega = np.clip(q_mag * rng.uniform(0.15, 0.78, size=n), 0.03, np.minimum(e_nu - 0.11, 2.8))
    ok_kin = (q_mag > omega + 0.02) & (e_nu > omega + 0.12)
    kin = dict(
        e_nu=e_nu,
        q_mag=q_mag,
        omega=omega,
        is_cc=ok_kin,
        has_lep=ok_kin,
        phi_q=rng.uniform(-math.pi, math.pi, size=n),
        valid_phi=ok_kin,
    )
    # Normalized-only PDF weights p_C(E) with mean ~0.11 rescaled by fixed anchor constant to mean=1.0
    raw_pdf = np.exp(-0.25 * e_nu)
    raw_pdf = raw_pdf / (raw_pdf.mean() * 8.8)  # mean ~ 0.1136
    sig_scale = 1.0 / float(raw_pdf.mean())
    w_rescaled = raw_pdf * sig_scale
    cells = _build_test_born_op(
        kin,
        w_rescaled,
        channel="nu14_Ar40",
        e_lo=0.2,
        e_hi=9.0,
        k_max=6,
        min_cell_events=int(round(cfg.t2_born_n_min)),
        q_step=cfg.t2_dq_fine,
        w_step=cfg.t2_dw_fine,
    )
    assert cells.n_cells >= 15, f"Expected >= 15 active cells on 8192-event flat-E pool, got {cells.n_cells}"

    # Verify M2TheoryRegularizerManager._run_t2_t4 logs t2_n_cells > 0 cleanly
    reg = _make_sample_registry(with_abs_rate=False)
    mgr = M2TheoryRegularizerManager(cfg, reg, ["nu14_Ar40"])
    assert mgr.pool_cache is not None
    lp_val = torch.from_numpy(0.25 * np.sin(3.0 * np.log(e_nu))).double()
    mgr.pool_cache.eval_pool_conditional_logp_nograd = lambda *_a, **_kw: (lp_val.clone(), torch.ones(n, dtype=torch.bool))  # type: ignore[method-assign]
    mgr.pool_cache.last_refresh_step = 1
    mgr.pool_cache.entries = [
        dict(
            channel="nu14_Ar40",
            e_nu=torch.from_numpy(e_nu),
            kin=kin,
            logp0_cond=torch.zeros(n, dtype=torch.float64),
            ok0=torch.ones(n, dtype=torch.bool),
            sig0_anchor=torch.from_numpy(w_rescaled),
            sig_scale=sig_scale,
            n_cells=cells.n_cells,
            born_obj=cells,
            probe_idx=0,
            recipe=ZProbeRecipe(world_a=0, world_b=1, alpha=0.5, region="interior"),
            is_extrap=False,
            chunk_slices=[slice(0, n)],
            geo_chunks=[(dict(), dict(), dict())],
        )
    ]

    class _MiniZ(nn.Module):
        def __init__(self):
            super().__init__()
            self.z = nn.Parameter(torch.zeros(4, 4))

        def label_z(self, idx: torch.Tensor) -> torch.Tensor:
            return self.z[idx]

    class _MiniC(nn.Module):
        def __init__(self):
            super().__init__()
            self.rate_head = None

        def predict_log_sigma_tot(self, ch, e_g, z_b):
            ls = torch.log(torch.from_numpy(raw_pdf).clamp_min(1e-12))[None, :]
            return ls, torch.exp(ls)

    net = nn.ModuleDict({"composition": _MiniC(), "kinematics": nn.Identity(), "context": nn.Identity(), "zmap": _MiniZ()})
    _, met = mgr._run_t2_t4(1, network=net, ema=None, k_trainer=None, ucat={}, device=torch.device("cpu"), backward_scale=0.0)
    assert met["t2_n_cells"] == float(cells.n_cells) and met["t2_n_cells"] >= 15.0
    assert met["t2_born_chi2_dof"] > 0.0


def test_born_eligible_world_filter_and_grid_support_clamping():
    """Verify #51/#52 world filter excludes flux_tilt/off/held_out/dial worlds, keeps stock/weighted/grid,
    clamps grid worlds without RateHeadM2 to grid support (<=4.9 GeV), and keeps T4 flux-independent!
    """
    reg = {
        "e_lo": 0.2,
        "e_hi": 9.0,
        "channels": {"nu14_Ar40": {"channel_weight": 1.0}},
        "worlds": [
            # 0: flux_tilt (peaked DUNE beam) -> MUST BE EXCLUDED from Born/T1/T2/T3!
            {
                "channel": "nu14_Ar40",
                "name": "GENIE",
                "release": "3.2.0",
                "tune": "G18_10b_NUISANCE",
                "share": 0.05,
                "selection": "incl",
                "s_term": {"mode": "flux_tilt"},
            },
            # 1: monoenergetic grid (NEUT580) -> eligible, clamped to [0.2, 4.9] when has_abs_rate=False!
            {
                "channel": "nu14_Ar40",
                "name": "NEUT",
                "release": "5.8.0",
                "tune": "default",
                "share": 0.05,
                "selection": "incl",
                "s_term": {"mode": "grid", "grid": {"E": [0.25, 1.0, 2.5, 4.9], "support": [0.2, 4.9]}},
            },
            # 2: stock flat-flux (G18_10a) -> eligible on full [0.2, 9.0)!
            {
                "channel": "nu14_Ar40",
                "name": "GENIE",
                "release": "ours",
                "tune": "G18_10a_02_11a",
                "share": 0.22,
                "selection": "incl",
                "s_term": {"mode": "stock"},
            },
            # 3: off (GiBUU exp) -> MUST BE EXCLUDED!
            {
                "channel": "nu14_Ar40",
                "name": "GiBUU",
                "release": "2025p1",
                "tune": "default",
                "share": 0.05,
                "selection": "incl",
                "s_term": {"mode": "off"},
            },
            # 4: dial_world -> MUST BE EXCLUDED!
            {
                "channel": "nu14_Ar40",
                "name": "GENIE",
                "release": "ours",
                "tune": "G18_10a_dial",
                "share": 0.08,
                "selection": "incl",
                "dial_world": True,
                "s_term": {"mode": "stock"},
            },
        ],
    }

    assert not is_world_born_eligible(reg["worlds"][0], has_abs_rate=False)
    assert is_world_born_eligible(reg["worlds"][1], has_abs_rate=False)
    assert is_world_born_eligible(reg["worlds"][2], has_abs_rate=False)
    assert not is_world_born_eligible(reg["worlds"][3], has_abs_rate=False)
    assert not is_world_born_eligible(reg["worlds"][4], has_abs_rate=False)

    elig = collect_born_eligible_worlds(reg, has_abs_rate=False)
    assert elig == [1, 2], f"Expected only grid(1) + stock(2), got {elig}"

    # Grid world energy support clamped to <= 4.9 GeV without RateHeadM2; stock stays [0.2, 9.0)
    assert world_born_energy_support(reg["worlds"][1], default_e_lo=0.2, default_e_hi=9.0, has_abs_rate=False) == (0.2, 4.9)
    assert world_born_energy_support(reg["worlds"][2], default_e_lo=0.2, default_e_hi=9.0, has_abs_rate=False) == (0.2, 9.0)

    # T3 precomputes per-world eligibility + energy cap
    t3 = TwinStencilRegularizer(TheoryRegularizerConfig(mode="t3"), reg, active_channels=["nu14_Ar40"])
    assert t3.world_born_ok.tolist() == [False, True, True, False, False]
    assert abs(float(t3.world_e_hi[1]) - 4.9) < 1e-12
    assert abs(float(t3.world_e_hi[2]) - 9.0) < 1e-12

    # T4-only (azimuthal harmonics) stays flux-independent -> includes flux_tilt world 0!
    pc_t4 = TheoryPoolCache(TheoryRegularizerConfig(mode="t4"), reg, ["nu14_Ar40"])
    assert 0 in pc_t4.vertex_worlds
    pc_t2 = TheoryPoolCache(TheoryRegularizerConfig(mode="t2"), reg, ["nu14_Ar40"])
    assert 0 not in pc_t2.vertex_worlds and set(pc_t2.vertex_worlds) == {1, 2}


def test_t1_curvature_zero_on_physical_qe_threshold_turnon_and_extrap_probes():
    """Verify Stream A [0.11, 9.0) T1 curvature dead-zone gives EXACT 0.0 on physical QE/Pauli/Delta++
    threshold turn-on curves while catching unphysical oscillations & dips, plus out-of-hull extrap bounds."""
    reg = _make_sample_registry(with_abs_rate=True)
    reg["e_lo"] = 0.11
    chans = list(reg["channels"].keys())
    cfg = TheoryRegularizerConfig(mode="t1", e_lo=0.11, e_hi=9.0, t1_n_e_grid=24)
    t1 = RateHeadTheoryRegularizer(cfg, reg, chans, device="cpu")
    E = t1.e_grid.numpy()

    # 5 realistic physical neutrino-nucleus total cross-section curves across [0.15, 8.95] GeV:
    s_qe = 0.85 * np.clip((E - 0.125) / (E + 0.35), 0.0, None) ** 1.8 * (
        1.0 - np.exp(-((np.maximum(E - 0.125, 0.0)) / 0.25) ** 1.5)
    )
    s_res = 0.55 * np.maximum(E - 0.35, 0.0) ** 2 / (1.0 + 0.6 * E)
    s_dis = 0.65 * np.maximum(E - 0.80, 0.0) ** 1.6 / (0.6 + E) ** 0.6
    s_nc = 0.25 * (E**1.2) / (0.4 + E**0.2)
    s_qe_sharp = 0.90 * np.maximum(E - 0.135, 0.0) ** 2.2 / (0.35 + E**2.2)
    s_qe_e = 0.85 * (E / (E + 0.35)) ** 1.5
    s_nubar = 0.28 * np.maximum(E - 0.12, 0.0) ** 2.0 / (0.5 + E) + 0.35 * np.maximum(E - 0.5, 0.0) ** 1.3 / (0.7 + E) ** 0.3
    s_proton = 0.08 * E / (0.4 + E) + 0.45 * np.maximum(E - 0.34, 0.0) ** 1.8 / (0.3 + E) ** 0.8 + 0.35 * np.maximum(E - 1.0, 0.0) ** 1.3 / (0.5 + E) ** 0.3

    phys_curves = {
        "nu14_Ar40_qe_res_dis": s_qe + s_res + s_dis + s_nc,
        "nu14_Ar40_sharp_pauli": s_qe_sharp + s_res + s_dis + 0.18 * s_nc,
        "nu12_Ar40_low_thr": s_qe_e + s_res + s_dis + s_nc,
        "nu-14_C12_nubar": s_nubar,
        "nu14_p_delta_thr_0p34": s_proton,
    }
    for name, sig in phys_curves.items():
        ls = torch.log(torch.as_tensor(sig, dtype=torch.float64))[None, :]
        loss_p, st_p = t1._curvature_loss(ls)
        assert float(loss_p.item()) == 0.0, f"False T1 curvature penalty on physical {name}: {st_p}"

    # Unphysical high-E oscillation & non-monotonic dip MUST be strongly penalized!
    ls_osc = torch.log(torch.as_tensor((s_qe + s_res + s_dis + s_nc) * np.exp(0.35 * np.sin(3.5 * np.log(E))), dtype=torch.float64))[None, :]
    loss_osc, _ = t1._curvature_loss(ls_osc)
    assert float(loss_osc.item()) > 0.5, f"Failed to penalize unphysical oscillation: {loss_osc.item()}"

    ls_dip = torch.log(torch.as_tensor((s_qe + s_res + s_dis + s_nc) * np.exp(-0.9 * np.exp(-((np.log(E) - 1.0) / 0.35) ** 2)), dtype=torch.float64))[None, :]
    loss_dip, _ = t1._curvature_loss(ls_dip)
    assert float(loss_dip.item()) > 0.2, f"Failed to penalize non-monotonic dip: {loss_dip.item()}"


    # Verify 1.25x..1.55x out-of-hull extrapolation bounds & >=50% extrap fraction defaults
    cfg_ext = TheoryRegularizerConfig(mode="t1_t2")
    assert cfg_ext.t1_extrap_scale == 1.55
    assert cfg_ext.t2_extrap_frac >= 0.50
    assert cfg_ext.t2_extrap_lo == 1.25 and cfg_ext.t2_extrap_hi == 1.55

    class _Z4(nn.Module):
        def __init__(self):
            super().__init__()
            self.z = nn.Parameter(torch.randn(4, 8))

        def label_z(self, idx: torch.Tensor) -> torch.Tensor:
            return self.z[idx]

    pr = sample_theory_z_probes(
        _Z4(),
        [0, 1, 2, 3],
        n_interior=4,
        n_extrap=16,
        extrap_min_scale=1.25,
        extrap_scale=1.55,
        step=7,
    )
    ext_recs = [r for r in pr["recipes"] if r.region == "extrap"]
    assert len(ext_recs) == 16
    for r in ext_recs:
        overshoot = (r.alpha - 1.0) if r.alpha > 1.0 else (-r.alpha)
        assert 0.249 <= overshoot <= 0.551, f"Unexpected extrap alpha={r.alpha}"



def test_t1_t3_combined_mode_zero_t2_pool(cpu_m2_env):
    """Verify --theory-penalty-mode t1_t3 runs BOTH T1 and T3 cleanly with zero T2 pool overhead."""
    assert parse_theory_penalty_modes("t1_t3") == ("rate_head_theory", "twin_stencil")
    assert parse_theory_penalty_modes("t1+t3") == ("rate_head_theory", "twin_stencil")
    assert parse_theory_penalty_modes("t1_t2_t3") == ("rate_head_theory", "interior_born_cone", "twin_stencil")
    assert parse_theory_penalty_modes("t1_t2_t4") == ("rate_head_theory", "interior_born_cone", "az_n3")

    ucat, _ = cpu_m2_env
    reg = _make_sample_registry(with_abs_rate=True)
    chans = ["nu14_Ar40", "nu12_Ar40"]
    zmap = _TestZMap(n_worlds=len(reg["worlds"]), zdim=16, ndial=4, seed=211)
    c = make_multichan_composition(
        ucat, zmap, channels=chans, device="cpu", seed=212, small=True, rate_head=True, e_lo=0.11, e_hi=9.0
    )
    assert c.rate_head is not None
    # Perturb rate_head so T1 has a non-trivial finite gradient on step 1 & step 8
    with torch.no_grad():
        for i, p in enumerate(c.rate_head.parameters()):
            p.copy_(torch.sin(torch.arange(p.numel(), dtype=p.dtype).view_as(p) + 0.7 * i) * 1.2)

    cfg = TheoryRegularizerConfig(
        mode="t1_t3",
        every=8,
        t1_every=1,
        t1_weight=0.05,
        t1_extrap_scale=1.55,
        t3_weight=0.01,
        t3_grad_scope="joint_zck",
        e_lo=0.11,
        e_hi=9.0,
    )
    mgr = M2TheoryRegularizerManager(cfg, reg, chans, c_model=c, device="cpu")
    assert mgr.enabled
    assert mgr.t1 is not None and mgr.t3 is not None
    assert mgr.pool_cache is None, "t1_t3 MUST NOT allocate any T2/T4 auxiliary pool!"

    # Step 1 (T1 only -> preserves K async NCCL overlap!); Step 8 (T1 + T3 -> holds both K and C)
    assert mgr.is_t1_step(1) and not mgr.is_periodic_step(1)
    assert not mgr.needs_k_grad_on_step(1) and mgr.needs_c_grad_on_step(1)
    assert mgr.is_t1_step(8) and mgr.is_periodic_step(8)
    assert mgr.needs_k_grad_on_step(8) and mgr.needs_c_grad_on_step(8)

    k_param = nn.Parameter(torch.tensor([1.5, -0.75], dtype=torch.float64))

    class _SpyK(nn.Module):
        def __init__(self):
            super().__init__()
            self.w = k_param

    t3_calls: list[int] = []

    def _fake_t3_loss(ch_b, rows_b, phys_b, *, k_model, step, **_kw):
        t3_calls.append(int(step))
        loss = (k_model.w**2).sum()
        return loss, dict(t3_loss=float(loss.detach().item()), t3_rms_res=0.42, t3_n_kept=32.0, t3_n_valid=38.0)

    mgr.t3.compute_loss_on_batch = _fake_t3_loss  # type: ignore[method-assign]
    net = nn.ModuleDict({"composition": c, "kinematics": _SpyK(), "context": nn.Identity(), "zmap": zmap})
    dummy_batch = ("nu14_Ar40", {}, {})

    # Step 1: runs T1 ONLY (zero T3 call, zero K grad, finite C.rate_head grad)
    net.zero_grad(set_to_none=True)
    m1 = mgr.step_backward(1, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), last_batch=dummy_batch)
    assert "t1_total" in m1 and "t3_loss" not in m1
    assert t3_calls == []
    assert k_param.grad is None
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in c.rate_head.parameters())

    # Step 8: runs BOTH T1 and T3 cleanly (finite grads in both C.rate_head and K, zero T2 metrics)
    net.zero_grad(set_to_none=True)
    m8 = mgr.step_backward(8, network=net, ema=None, k_trainer=None, ucat=ucat, device=torch.device("cpu"), last_batch=dummy_batch)
    assert "t1_total" in m8 and "t3_loss" in m8 and "t2_total" not in m8
    assert t3_calls == [8]
    assert k_param.grad is not None and float(k_param.grad.abs().max().item()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in c.rate_head.parameters())



def test_t3_extrap_bitwise_zero_default_zero_zmap_grad_and_dual_telemetry(cpu_m2_env, monkeypatch):
    """Verify #127 T3-Extrap contract end-to-end through TwinStencilRegularizer.compute_loss_on_batch:
    (a) t3_extrap_frac=0.0 is bitwise unchanged,
    (b) t3_extrap_frac=0.5 / 1.0 sends EXACT 0.0 grad to ZMap on extrapolated rows while sending
        live non-zero finite gradients to K + C + C.rate_head,
    (c) separate telemetry t3_vertex_rms_res and t3_extrap_rms_res with per-subgroup tail-gating,
    (d) ABLATION_ARMS['t1_t3_extrap'] flags & config validation.
    """

    ucat, _ = cpu_m2_env

    # 1. Per-subgroup quantile tail-gating on compute_twin_stencil_loss_from_log_sigma
    e_g = torch.tensor([[1.0, 2.0, 3.5, 6.0]], dtype=torch.float64).expand(32, 4)
    # Exact Born polynomial at 4 energies: sigma(E) = 2.0 + 0.5/E + 0.1/E^2
    sig_born = 2.0 + 0.5 / e_g + 0.1 / (e_g * e_g)
    em = torch.zeros(32, dtype=torch.bool)
    em[16:] = True
    # Vertex rows have tiny non-Born bump (0.04); extrap rows have large non-Born bump (0.85) + 2 outliers each
    bump = torch.zeros(32, 4, dtype=torch.float64)
    bump[:16, 2] = 0.04
    bump[16:, 2] = 0.85
    bump[0, 2] = 8.0
    bump[16, 2] = 8.0
    lp_syn = torch.log(sig_born * torch.exp(bump))
    loss_sub, st_sub = compute_twin_stencil_loss_from_log_sigma(
        lp_syn, None, e_g, tail_quantile=0.85, extrap_mask=em
    )
    assert float(loss_sub.item()) > 0.0
    assert "t3_vertex_rms_res" in st_sub and "t3_extrap_rms_res" in st_sub
    assert st_sub["t3_n_extrap_kept"] >= 12, f"Extrap subgroup wrongly dropped by pooled quantile: {st_sub}"
    assert st_sub["t3_vertex_rms_res"] < 0.15
    assert st_sub["t3_extrap_rms_res"] > 0.25

    # 2. End-to-end TwinStencilRegularizer.compute_loss_on_batch with real C + RateHeadM2 + spy K + ZMap
    reg = {
        "e_lo": 0.11,
        "e_hi": 9.0,
        "channels": {"nu14_Ar40": {"channel_weight": 1.0}},
        "worlds": [
            {
                "channel": "nu14_Ar40",
                "name": "GENIE",
                "release": "ours",
                "tune": "G18_10a",
                "share": 0.5,
                "selection": "incl",
                "s_term": {"mode": "stock", "support": [0.11, 9.0]},
                "has_abs_rate": True,
                "rate_total_1e38": 1.2,
            },
            {
                "channel": "nu14_Ar40",
                "name": "GiBUU",
                "release": "2025p1",
                "tune": "default",
                "share": 0.5,
                "selection": "incl",
                "s_term": {"mode": "stock", "support": [0.11, 9.0]},
                "has_abs_rate": True,
                "rate_total_1e38": 1.1,
            },
        ],
    }
    chans = ["nu14_Ar40"]
    zmap = _TestZMap(n_worlds=2, zdim=16, ndial=4, seed=303)
    c = make_multichan_composition(
        ucat, zmap, channels=chans, device="cpu", seed=304, small=True, rate_head=True, e_lo=0.11, e_hi=9.0
    )
    assert c.rate_head is not None
    with torch.no_grad():
        for i, p in enumerate(c.rate_head.parameters()):
            p.copy_(torch.sin(torch.arange(p.numel(), dtype=p.dtype).view_as(p) + 0.5 * i) * 0.9)
        nn.init.normal_(c.zp_inj.net[2].weight, 0.0, 0.25)

    # Stub brc/scalar_context/topo76.rows_with_s/k_geometry_multichan so compute_loss_on_batch executes cleanly on CPU
    def _fake_brc_kmag(beam, p_tot, w):
        return (beam[:, 0] * (p_tot[:, 0] - beam[:, 0])) / w.clamp_min(1e-12)

    def _fake_scalar_context(e_beam, w):
        return torch.stack([torch.log(e_beam.clamp_min(1e-6)), torch.log(w.clamp_min(1e-6))], dim=-1)

    def _fake_rows_with_s(rows, s_new, kmag_fn, scalar_fn):
        out = dict(rows)
        m_t = rows["initial_p4"][:, 1, 0].double()
        e_b = ((s_new.double() - m_t * m_t) / (2.0 * m_t)).clamp_min(0.05)
        ip4 = rows["initial_p4"].clone().double()
        ip4[:, 0, 0] = e_b
        ip4[:, 0, 1:3] = 0.0
        ip4[:, 0, 3] = e_b
        out["initial_p4"] = ip4
        out["s"] = s_new.double()
        out["W"] = s_new.double().clamp_min(1e-6).sqrt()
        out["beam"] = ip4[:, 0, :]
        out["P"] = ip4[:, 0, :] + ip4[:, 1, :]
        out["kmag"] = kmag_fn(out["beam"], out["P"], out["W"])
        out["scalars"] = scalar_fn(e_b, out["W"])
        return out

    import nutmeg.m2.brc as m2_brc
    import nutmeg.m2.theory_reg.t3_born as m2_t3_born

    monkeypatch.setattr(m2_brc, "brc_kmag", _fake_brc_kmag)
    monkeypatch.setattr(m2_brc, "scalar_context", _fake_scalar_context)
    monkeypatch.setattr(m2_t3_born, "brc_kmag", _fake_brc_kmag)
    monkeypatch.setattr(m2_t3_born, "scalar_context", _fake_scalar_context)
    monkeypatch.setattr(m2_t3_born, "rows_with_s", _fake_rows_with_s)

    import nutmeg.m2.kinematics as m2_kin

    def _fake_k_geom(k_trainer, ucat_arg, ch_arg, rows_arg, parse_code, parsed_proxy=None):
        bsz = int(rows_arg["W"].shape[0])
        return dict(rows_arg), dict(row_ok=torch.ones(bsz, dtype=torch.bool))

    monkeypatch.setattr(m2_kin, "k_geometry_multichan", _fake_k_geom)
    monkeypatch.setattr(m2_kin, "set_lepton_chart", lambda *_a, **_kw: None)

    from nutmeg.m2.models.zmap import pack_z_payload, z_of_payload

    class _SpyContext(nn.Module):
        def forward(self, ch_arg, tbl_arg, phys_d):
            bsz = int(phys_d["W"].shape[0])
            sc = phys_d["scalars"].float()
            z0 = torch.zeros(bsz, 1, dtype=torch.float32)
            return (z0, z0, z0, z0, z0, sc)

    class _SpyKModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.w_e = nn.Parameter(torch.tensor([0.75, -0.45], dtype=torch.float64))
            self.w_z = nn.Parameter(torch.linspace(-0.2, 0.25, 16, dtype=torch.float64))

        def nll(self, enc, geo_d, aux=0.0):
            sc = enc[5]
            log_e = sc[:, 0].double()
            z_vec = z_of_payload(zmap, sc[:, 2:].float()).double()
            # Deliberately non-Born energy & z' dependence so both vertex and extrap residuals are > 0!
            nll59 = (
                self.w_e[0] * torch.sin(2.5 * log_e)
                + self.w_e[1] * (log_e**2) * (z_vec @ self.w_z)
            )
            return nll59, dict(nll59=nll59)

    def _fake_fast_score_channel(ch_arg, rows_d, node_worlds=None, want_mds_cache=False):
        p_z = pack_z_payload(rows_d, zmap)
        zc = c.zp_inj(z_of_payload(zmap, p_z).to(c.cls.weight.dtype))
        e_b = rows_d["initial_p4"][:, 0, 0].double()
        cnll = 0.2 * zc.double().mean(dim=-1) * torch.cos(1.7 * torch.log(e_b.clamp_min(0.1)))
        return cnll, dict(masked_truth=torch.zeros(len(e_b), dtype=torch.bool))

    monkeypatch.setattr(c, "fast_score_channel", _fake_fast_score_channel)

    # Build 16 valid on-shell CC nu14_Ar40 events (ALL originating in world 0 -> world 1 is extrap-only!)
    n_b = 16
    mu_cls = int(((ucat["pdg"] == 13) & ~ucat["nuc"]).nonzero().flatten()[0].item())
    p_cls = int(((ucat["pdg"] == 2212) & ~ucat["nuc"]).nonzero().flatten()[0].item())
    m_t = 37.21552658081055
    e_in = torch.linspace(1.8, 5.2, n_b, dtype=torch.float64)
    ip4 = torch.zeros(n_b, 2, 4, dtype=torch.float64)
    ip4[:, 0, 0] = e_in
    ip4[:, 0, 3] = e_in
    ip4[:, 1, 0] = m_t

    # On-shell muon + recoil proton in lab, then boost to CM (beta_z = e_in / (e_in + m_t))
    e_lep = 0.72 * e_in
    p_lep_mag = (e_lep * e_lep - MUON_MASS_GEV**2).clamp_min(1e-4).sqrt()
    th_l = torch.linspace(0.18, 0.36, n_b, dtype=torch.float64)
    p_lab = torch.zeros(n_b, 2, 4, dtype=torch.float64)
    p_lab[:, 0, 0] = e_lep
    p_lab[:, 0, 1] = p_lep_mag * torch.sin(th_l)
    p_lab[:, 0, 3] = p_lep_mag * torch.cos(th_l)
    p_lab[:, 1, 0] = e_in + m_t - e_lep
    p_lab[:, 1, 1] = -p_lab[:, 0, 1]
    p_lab[:, 1, 3] = e_in - p_lab[:, 0, 3]
    beta = e_in / (e_in + m_t)
    gamma = 1.0 / (1.0 - beta * beta).sqrt()
    p_cm = p_lab.clone()
    p_cm[:, :, 0] = gamma[:, None] * (p_lab[:, :, 0] - beta[:, None] * p_lab[:, :, 3])
    p_cm[:, :, 3] = gamma[:, None] * (p_lab[:, :, 3] - beta[:, None] * p_lab[:, :, 0])

    s_init = m_t * m_t + 2.0 * m_t * e_in
    rows_cpu = dict(
        initial_p4=ip4,
        p=p_cm,
        classes=torch.tensor([[mu_cls, p_cls]] * n_b, dtype=torch.long),
        slot_mask=torch.ones(n_b, 2, dtype=torch.bool),
        g61_top=torch.zeros(n_b, 2, dtype=torch.long),
        s=s_init,
        W=s_init.sqrt(),
        zp_world=torch.zeros(n_b, dtype=torch.long),  # ALL rows belong to world 0!
        zp_dial=torch.zeros(n_b, 1, 4, dtype=torch.float32),
        zp_free=torch.zeros(n_b, 1, 16, dtype=torch.float32),
    )

    k_mdl = _SpyKModel()
    ctx = _SpyContext()

    # (a) t3_extrap_frac=0.0 is strictly deterministic & vertex-only (zero extrap keys)
    cfg0 = TheoryRegularizerConfig(
        mode="t3", t3_n_rows=16, t3_use_mirror=False, t3_extrap_frac=0.0, e_lo=0.11, e_hi=9.0
    )
    t3_0 = TwinStencilRegularizer(cfg0, reg, active_channels=chans, c_model=c)
    l0_a, m0_a = t3_0.compute_loss_on_batch(
        "nu14_Ar40", rows_cpu, rows_cpu, c_model=c, k_model=k_mdl, context=ctx, zmap=zmap,
        k_trainer=None, ucat=ucat, device=torch.device("cpu"), step=8,
    )
    l0_b, m0_b = t3_0.compute_loss_on_batch(
        "nu14_Ar40", rows_cpu, rows_cpu, c_model=c, k_model=k_mdl, context=ctx, zmap=zmap,
        k_trainer=None, ucat=ucat, device=torch.device("cpu"), step=8,
    )
    assert float(l0_a.item()) == float(l0_b.item()) and m0_a == m0_b
    assert "t3_extrap_rms_res" not in m0_a
    assert abs(m0_a["t3_vertex_rms_res"] - m0_a["t3_rms_res"]) < 1e-15

    # (b1) t3_extrap_frac=1.0: EXACT 0.0 ZMap grad everywhere + live non-zero grads to K, C, and C.rate_head!
    cfg1 = TheoryRegularizerConfig(
        mode="t3", t3_n_rows=16, t3_use_mirror=False, t3_extrap_frac=1.0,
        t3_extrap_lo=1.25, t3_extrap_hi=1.55, e_lo=0.11, e_hi=9.0,
    )
    t3_1 = TwinStencilRegularizer(cfg1, reg, active_channels=chans, c_model=c)
    for mod in (k_mdl, c, zmap):
        mod.zero_grad(set_to_none=True)
    l1, m1 = t3_1.compute_loss_on_batch(
        "nu14_Ar40", rows_cpu, rows_cpu, c_model=c, k_model=k_mdl, context=ctx, zmap=zmap,
        k_trainer=None, ucat=ucat, device=torch.device("cpu"), step=8,
    )
    assert float(l1.item()) > 0.0 and "t3_extrap_rms_res" in m1 and "t3_vertex_rms_res" not in m1
    assert m1["t3_n_extrap_kept"] == m1["t3_n_kept"] and m1["t3_n_extrap_kept"] >= 10
    l1.backward()
    for pname, p in zmap.named_parameters():
        assert p.grad is None or float(p.grad.abs().max().item()) == 0.0, (
            f"Extrap-only T3 leaked non-zero grad into zmap.{pname}!"
        )
    assert k_mdl.w_e.grad is not None and float(k_mdl.w_e.grad.abs().max().item()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in c.zp_inj.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in c.rate_head.parameters())

    # (b2 + c) t3_extrap_frac=0.50: dual vertex + extrap telemetry, exact 0.0 grad on extrap-only world 1 in ZMap,
    # and live finite grads to K + C + C.rate_head!
    cfg05 = TheoryRegularizerConfig(
        mode="t3", t3_n_rows=16, t3_use_mirror=False, t3_extrap_frac=0.50,
        t3_extrap_lo=1.25, t3_extrap_hi=1.55, e_lo=0.11, e_hi=9.0,
    )
    t3_05 = TwinStencilRegularizer(cfg05, reg, active_channels=chans, c_model=c)
    for mod in (k_mdl, c, zmap):
        mod.zero_grad(set_to_none=True)
    l05, m05 = t3_05.compute_loss_on_batch(
        "nu14_Ar40", rows_cpu, rows_cpu, c_model=c, k_model=k_mdl, context=ctx, zmap=zmap,
        k_trainer=None, ucat=ucat, device=torch.device("cpu"), step=8,
    )
    assert float(l05.item()) > 0.0
    assert "t3_vertex_rms_res" in m05 and m05["t3_vertex_rms_res"] > 0.0
    assert "t3_extrap_rms_res" in m05 and m05["t3_extrap_rms_res"] > 0.0
    assert 0 < m05["t3_n_extrap_kept"] < m05["t3_n_kept"]
    l05.backward()
    # World 1 only appeared as an extrapolation partner (never a vertex row) -> MUST have exact 0.0 grad!
    assert zmap.e_name.weight.grad is not None
    assert float(zmap.e_name.weight.grad[1].abs().max().item()) == 0.0, (
        f"Extrapolation partner world 1 leaked grad into ZMap: {zmap.e_name.weight.grad[1]}"
    )
    assert k_mdl.w_e.grad is not None and float(k_mdl.w_e.grad.abs().max().item()) > 0.0
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in c.zp_inj.parameters())
    assert any(p.grad is not None and float(p.grad.abs().max().item()) > 0.0 for p in c.rate_head.parameters())



def test_t1_default_promotion_high_e_50gev_and_posttrain_preset(cpu_m2_env):
    """Verify T1 is the default m2_multichan mode, opt-in 50 GeV grid scales cleanly, and post-train preset is wired."""
    from nutmeg.m2.theory_regularizers import (
        DEFAULT_THEORY_PENALTY_MODE,
        POSTTRAIN_T1_T3_EXTRAP_PRESET,
        M2TheoryRegularizerManager,
        RateHeadTheoryRegularizer,
        TheoryRegularizerConfig,
    )
    from nutmeg.m2.trainer import build_arg_parser as trainer_build_arg_parser

    assert DEFAULT_THEORY_PENALTY_MODE == "t1"
    cfg_def = TheoryRegularizerConfig()
    assert cfg_def.mode == "t1" and cfg_def.modes == ("rate_head_theory",) and cfg_def.enabled is True
    assert abs(cfg_def.t1_weight - 0.05) < 1e-12
    assert abs(cfg_def.t1_extrap_scale - 1.55) < 1e-12

    # Trainer CLI defaults to T1; explicit --theory-penalty-mode none cleanly opts out
    tp = trainer_build_arg_parser()
    ns_def = tp.parse_args(["--data-dir", "/tmp/d", "--run-dir", "/tmp/r"])
    assert ns_def.theory_penalty_mode == "t1"
    ns_off = tp.parse_args(["--data-dir", "/tmp/d", "--run-dir", "/tmp/r", "--theory-penalty-mode", "none"])
    assert ns_off.theory_penalty_mode == "none"
    assert TheoryRegularizerConfig(mode=ns_off.theory_penalty_mode).enabled is False

    # Alias t1_t3_extrap activates both T1 and T3
    cfg_pt = TheoryRegularizerConfig(
        mode="t1_t3_extrap",
        t1_weight=POSTTRAIN_T1_T3_EXTRAP_PRESET["t1_weight"],
        t3_weight=POSTTRAIN_T1_T3_EXTRAP_PRESET["t3_weight"],
        t3_extrap_frac=POSTTRAIN_T1_T3_EXTRAP_PRESET["t3_extrap_frac"],
    )
    assert cfg_pt.modes == ("rate_head_theory", "twin_stencil")
    assert abs(POSTTRAIN_T1_T3_EXTRAP_PRESET["t3_weight"] - 0.004) < 1e-12
    assert abs(POSTTRAIN_T1_T3_EXTRAP_PRESET["t3_extrap_frac"] - 0.30) < 1e-12

    # Strict <= 9.0 GeV enforced by default on RateHeadTheoryRegularizer; opt-in 50 GeV scales log-E grid (~36 pts)
    ucat, _ = cpu_m2_env
    chans = ["nu14_Ar40", "nu12_Ar40", "nu-14_Ar40"]
    reg_50 = _make_sample_registry(with_abs_rate=True)
    reg_50["e_lo"] = 0.11
    reg_50["e_hi"] = 50.0
    reg_50["allow_high_e_beyond_9_gev"] = True
    zmap = _TestZMap(n_worlds=len(reg_50["worlds"]), zdim=16, ndial=4, seed=202)
    c50 = make_multichan_composition(
        ucat,
        zmap,
        channels=chans,
        device="cpu",
        seed=23,
        small=True,
        rate_head=True,
        rate_knots=8,
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
    )
    with pytest.raises(ValueError, match="9.0 GeV"):
        RateHeadTheoryRegularizer(
            TheoryRegularizerConfig(mode="t1", e_lo=0.11, e_hi=50.0, allow_high_e_beyond_9_gev=False),
            reg_50,
            chans,
            c_model=c50,
            device="cpu",
        )
    cfg_50 = TheoryRegularizerConfig(
        mode="t1",
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
        t1_n_z_interior=2,
        t1_n_z_extrap=2,
    )
    t1_50 = RateHeadTheoryRegularizer(cfg_50, reg_50, chans, c_model=c50, device="cpu")
    assert 32 <= int(t1_50.e_grid.numel()) <= 40
    assert float(t1_50.e_grid[-1].item()) > 45.0
    assert float(t1_50.e_grid[-1].item()) <= 49.5 + 1e-6
    with torch.no_grad():
        nn.init.normal_(c50.rate_head.net[2].weight, 0.0, 0.35)
    c50.zero_grad()
    loss_50, m_50 = t1_50.compute_loss(c50, zmap, step=1)
    assert math.isfinite(float(loss_50.item())) and float(loss_50.item()) > 0.0
    loss_50.backward()
    rh_grad = sum(float(p.grad.abs().sum().item()) for p in c50.rate_head.parameters() if p.grad is not None)
    assert rh_grad > 0.0

    assert isinstance(M2TheoryRegularizerManager(cfg_50, reg_50, chans, c_model=c50, device='cpu').t1, RateHeadTheoryRegularizer)

    # High-E DIS band (E >= 10 GeV): exact 0.0 loss on smooth physical QE+DIS curve (~E^0.96),
    # strong penalty on -45% droop (~E^0.55) and high-E nu/nubar ratio drift!
    e_g = t1_50.e_grid
    ls_dis_ok = torch.log(38.0 * e_g.pow(0.96) / (1.0 + (0.25 / e_g).pow(2)))[None, :]
    ls_dis_droop = torch.log(38.0 * torch.where(e_g >= 10.0, 10.0 * (e_g / 10.0).pow(0.55), e_g))[None, :]
    l_ok, _ = t1_50._curvature_loss(ls_dis_ok)
    l_droop, _ = t1_50._curvature_loss(ls_dis_droop)
    assert float(l_ok.item()) < 1e-12, f"Expected exact 0.0 DIS curvature loss on smooth E^0.96 scaling, got {float(l_ok.item())}"
    assert float(l_droop.item()) > 1e-3, f"Expected strong penalty on high-E E^0.55 droop, got {float(l_droop.item())}"
    ls_nb_ok = ls_dis_ok + math.log(0.48) + 0.05 * torch.log(e_g.clamp_min(1.0))[None, :]
    ls_nb_droop = ls_dis_ok + math.log(0.48) - 0.45 * torch.log((e_g / 10.0).clamp_min(1.0))[None, :]
    lnb_ok, _ = t1_50._nubar_loss(ls_dis_ok, ls_nb_ok, isospin_asym=0.1, has_abs=True)
    lnb_droop, _ = t1_50._nubar_loss(ls_dis_ok, ls_nb_droop, isospin_asym=0.1, has_abs=True)
    assert float(lnb_ok.item()) < 1e-12
    assert float(lnb_droop.item()) > 1e-3


# ===========================================================================


# Promoted from private/tests/test_stream_a_low_e_and_ddp8.py


# ===========================================================================


def test_resolve_energy_support_and_9_10_exclusion():
    assert resolve_energy_support(None) == (DEFAULT_E_LO, DEFAULT_E_HI)
    assert resolve_energy_support({}) == (0.2, 9.0)
    assert resolve_energy_support({"e_lo": 0.11, "e_hi": 9.0}) == (0.11, 9.0)
    assert resolve_energy_support({"contract": {"e_lo": 0.11, "e_hi": 9.0}}) == (0.11, 9.0)
    assert resolve_energy_support({"energy_support": {"e_lo": 0.11, "e_hi": 9.0}}) == (0.11, 9.0)

    # Strict 9-10 GeV exclusion: reject e_hi > 9.0 GeV
    with pytest.raises(ValueError, match="9-10 GeV"):
        resolve_energy_support({"e_lo": 0.11, "e_hi": 10.0})
    with pytest.raises(ValueError, match="9-10 GeV"):
        resolve_world_energy_support({"tag": "bad", "e_lo_w": 0.11, "e_hi_w": 9.5}, default_e_lo=0.11, default_e_hi=9.0)

    # Per-world clamping inside global [0.11, 9.0)
    assert resolve_world_energy_support({"e_lo_w": 0.20}, default_e_lo=0.11, default_e_hi=9.0) == (0.20, 9.0)
    assert resolve_world_energy_support({"s_term": {"mode": "stock", "support": [0.20, 9.0]}}, default_e_lo=0.11, default_e_hi=9.0) == (0.20, 9.0)
    assert resolve_world_energy_support({"e_lo_w": 0.11}, default_e_lo=0.20, default_e_hi=9.0) == (0.20, 9.0)


def test_filter_rows_for_channel_respects_e_lo_011_and_excludes_9_10(tmp_path: Path):
    h5_path = tmp_path / "test_low_e.h5"
    energies = np.array([0.09, 0.11, 0.15, 0.199, 0.20, 1.5, 8.999, 9.0, 9.5, 9.99], dtype=np.float32)
    n = len(energies)
    p4 = np.zeros((n, 2, 4), dtype=np.float32)
    p4[:, 0, 0] = energies
    with h5py.File(h5_path, "w") as f:
        g = f.create_group("train")
        g.create_dataset("initial_p4", data=p4)
        g.create_dataset("initial_pdg", data=np.tile([14, ARGON], (n, 1)).astype(np.int64))
        g.create_dataset("final_pdg", data=np.full((n, 2), 13, dtype=np.int64))
        g.create_dataset("final_mask", data=np.ones((n, 2), dtype=np.bool_))

    idx_011, n_forb = _filter_rows_for_channel_and_forbidden(str(h5_path), "train", 0, n, 14, ARGON, e_lo=0.11, e_hi=9.0)
    assert n_forb == 0
    assert idx_011.tolist() == [1, 2, 3, 4, 5, 6]
    assert float(energies[idx_011].min()) >= 0.11 - 1e-6
    assert float(energies[idx_011].max()) < 9.0

    idx_020, _ = _filter_rows_for_channel_and_forbidden(str(h5_path), "train", 0, n, 14, ARGON, e_lo=0.20, e_hi=9.0)
    assert idx_020.tolist() == [4, 5, 6]


def test_per_world_e_lo_w_s_term_analytic_vs_quadrature_and_zero_sub02_pull(cpu_m2_env):
    """Prove exact <1e-12 closure between closed-form s_log_interval_mass and GL quadrature,
    and exact zero gradient pull on [0.11, 0.20) for 0.20-floored stock, weighted, and dial worlds!
    """
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=4, zdim=16, ndial=4, seed=777)
    chans = ["nu14_Ar40", "nu14_p"]
    c = make_multichan_composition(
        ucat, zmap, channels=chans, device="cpu", seed=23, small=True, rate_head=True, e_lo=0.11, e_hi=9.0
    )
    # topo76.init_s_head zero-initializes s_head.weight; populate realistic trained-scale non-zero
    # weights (||h1|| ~ sqrt(d)=8 -> std(s_head(h1)) ~ 0.4) to exercise distinct per-world & dial mixtures!
    with torch.no_grad():
        torch.manual_seed(99)
        nn.init.normal_(c.s_head.weight, 0.0, 0.05)

    reg = {
        "e_lo": 0.11,
        "e_hi": 9.0,
        "worlds": [
            {"tag": "ar_tuneA_020", "channel": "nu14_Ar40", "name": "GENIE", "release": "ours", "tune": "G18_10a", "share": 0.3, "s_term": {"mode": "stock", "support": [0.20, 9.0]}, "e_lo_w": 0.20, "e_hi_w": 9.0},
            {"tag": "ar_nores_020", "channel": "nu14_Ar40", "name": "GENIE", "release": "ours", "tune": "no_res", "share": 0.2, "s_term": {"mode": "weighted", "support": [0.20, 9.0]}, "e_lo_w": 0.20, "e_hi_w": 9.0},
            {"tag": "ar_dial_020", "channel": "nu14_Ar40", "name": "GENIE", "release": "ours", "tune": "G18_10a", "share": 0.2, "dial_world": True, "s_term": {"mode": "stock", "support": [0.20, 9.0]}, "e_lo_w": 0.20, "e_hi_w": 9.0},
            {"tag": "ar_ar23_011", "channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "AR23", "share": 0.3, "s_term": {"mode": "stock", "support": [0.11, 9.0]}, "e_lo_w": 0.11, "e_hi_w": 9.0},
        ],
    }
    sterms = ChannelSTermsManager(reg, device="cpu")
    assert set(sterms.trunc_worlds_by_channel["nu14_Ar40"].keys()) == {0, 1, 2}
    assert 3 not in sterms.trunc_worlds_by_channel["nu14_Ar40"]

    # 1. Analytical s_log_interval_mass vs 16-pt logit-u composite Gauss-Legendre quadrature (< 1e-12!)
    h1_batch = c.prefix_h1("nu14_Ar40", torch.tensor([0, 1, 2, 3], dtype=torch.long))
    # Interior interval [0.20, 8.999] (free of topo76.U_EPS=1e-6 right-boundary clamp): machine precision < 1e-12!
    lz_int_a = c.s_log_interval_mass(h1_batch, "nu14_Ar40", 0.20, 8.999)
    lz_int_q = sterms.s_log_interval_mass_quad(c, "nu14_Ar40", h1_batch, 0.20, 8.999)
    assert float((lz_int_a - lz_int_q).abs().max().item()) < 1e-12

    # Full truncated interval [0.20, 9.0]: agrees within topo76.U_EPS=1e-6 tail (< 1e-7)!
    lz_analytic = c.s_log_interval_mass(h1_batch, "nu14_Ar40", 0.20, 9.0)
    lz_quad = sterms.s_log_interval_mass_quad(c, "nu14_Ar40", h1_batch, 0.20, 9.0)
    assert float((lz_analytic - lz_quad).abs().max().item()) < 1e-7

    # Two-sided truncation [0.25, 4.0] also matches GL quadrature to < 1e-12
    lz_mid_a = c.s_log_interval_mass(h1_batch, "nu14_Ar40", 0.25, 4.0)
    lz_mid_q = sterms.s_log_interval_mass_quad(c, "nu14_Ar40", h1_batch, 0.25, 4.0)
    assert float((lz_mid_a - lz_mid_q).abs().max().item()) < 1e-12

    # 2. Exact zero gradient pull on sub-0.20 mass for 0.20-floored density:
    # Build a 2-component mixture where component 0 sits deep in [0.11, 0.15) (y ~ -6.5, sigma=0.05)
    # and component 1 sits in [0.5, 5.0) (y ~ 0.0, sigma=0.5). Varying logit_sub shifts mass between
    # [0.11, 0.20) and [0.20, 9.0). For events E >= 0.20, truncated NLL = -log p(s) + log Z([0.20, 9.0))
    # must have ZERO gradient wrt logit_sub!
    u_a = (0.20 - 0.11) / (9.0 - 0.11)
    logit_sub = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    a_s = torch.stack([logit_sub, torch.tensor(0.0, dtype=torch.float64)])[None, :]  # [1, 2]
    mu_s = torch.tensor([[-7.0, 0.0]], dtype=torch.float64)
    ls_s = torch.tensor([[math.log(0.05), math.log(0.5)]], dtype=torch.float64)

    e_obs = torch.tensor([0.35, 0.8, 1.5, 3.0, 6.5], dtype=torch.float64)
    u_obs = (e_obs - 0.11) / (9.0 - 0.11)
    y_obs = torch.log(u_obs) - torch.log1p(-u_obs)
    z_obs = (y_obs[:, None] - mu_s) * torch.exp(-ls_s)
    lpk = -z_obs - ls_s - 2.0 * torch.nn.functional.softplus(-z_obs)
    lp_y = torch.logsumexp(torch.log_softmax(a_s, dim=-1) + lpk, dim=-1)
    nll_raw = -(lp_y - torch.log(u_obs) - torch.log1p(-u_obs) - math.log(9.0 - 0.11)).mean()
    log_z_020 = log_s_interval_mass(a_s, mu_s, ls_s, u_a, 1.0)[0]

    # Without truncation, raw NLL strongly pulls logit_sub negative (to kill [0.11, 0.20) mass):
    (grad_raw,) = torch.autograd.grad(nll_raw, logit_sub, retain_graph=True)
    assert float(grad_raw.item()) > 0.4

    # With exact per-world e_lo_w=0.20 truncation, gradient wrt logit_sub is identically ZERO!
    nll_trunc = nll_raw + log_z_020
    (grad_trunc,) = torch.autograd.grad(nll_trunc, logit_sub)
    assert abs(float(grad_trunc.item())) < 1e-10

    # 3. Verify s_extra applies exact sfac * log_z to stock, weighted, and row-specific dial_world (NOT 0.11 world!)
    e_rows = torch.tensor([0.5, 1.0, 1.5, 0.14], dtype=torch.float64)
    worlds_t = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    sfac_t = torch.tensor([1.0, 2.5, 1.0, 1.0], dtype=torch.float64)
    # Give row 2 (dial_world) a distinct dial-shifted h1!
    dial_rows = {
        "zp_world": worlds_t,
        "zp_dial": torch.tensor(
            [[0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [1.5, -0.7, 0.3, 0.2], [0.0, 0.0, 0.0, 0.0]],
            dtype=torch.float32,
        ),
    }
    h1_rows = c.prefix_h1("nu14_Ar40", dial_rows)
    s_ext, used = sterms.s_extra(
        "nu14_Ar40",
        worlds_t,
        e_rows,
        torch.full((4,), -1, dtype=torch.long),
        {},
        {},
        torch.ones(4, dtype=torch.bool),
        sfac=sfac_t,
        c_model=c,
        h1=h1_rows,
    )
    assert used.tolist() == [True, True, True, False]
    expected_lz = c.s_log_interval_mass(h1_rows, "nu14_Ar40", 0.20, 9.0)
    assert torch.allclose(s_ext[:3], sfac_t[:3] * expected_lz[:3], atol=1e-14)
    assert float(s_ext[3].item()) == 0.0
    # Verify dial_world row 2 uses its own dial-shifted h1 (distinct from undialed world 0!)
    assert abs(float(expected_lz[2].item()) - float(expected_lz[0].item())) > 1e-6


def test_stream_a_v2_plan_world_roster_and_strict_ood_exclusions(tmp_path: Path, cpu_m2_env):
    """End-to-end plan verification for --campaign-profile stream_a_v2:
    new AR23/SuSAv2 Ar40 (has_abs_rate=True), legacy 0.20 e_lo_w, unseen NUISANCE (has_abs_rate=False),
    and strict exclusion of G18_10a_hf_qel, NEUT592, and NUWROv25.11.1.
    """
    genie_ar = tmp_path / "genie_ar"
    genie_c = tmp_path / "genie_c"
    ar_recoil = "h5_shards_1M_v2_coherent_recoil_fix_20260724"
    _write_dummy_flat_h5(genie_ar / "G18_10a_02_11a/lane" / ar_recoil / "train/s0.h5", 14, ARGON, 0.20, 9.0, 1.0e-8)
    _write_dummy_flat_h5(genie_ar / "G18_10a_hf_qel/lane" / ar_recoil / "train/s0.h5", 14, ARGON, 0.20, 9.0, 1.0e-8)
    _write_dummy_flat_h5(genie_ar / "G18_10a_no_res/lane" / ar_recoil / "train/s0.h5", 14, ARGON, 0.20, 9.0, 0.8e-8)
    _write_dummy_flat_h5(genie_c / "train/s0.h5", 14, CARBON, 0.20, 9.0, 0.3e-8)

    stream_a_ar = tmp_path / "ar40_stream_a"
    _write_dummy_flat_h5(stream_a_ar / "AR23_20i_00_000/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 0.11, 9.0, 1.1e-8)
    _write_dummy_flat_h5(stream_a_ar / "G21_11a_00_000/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 0.11, 9.0, 1.05e-8)

    stream_a_nuis = tmp_path / "nuis_unseen"
    _write_dummy_exp_h5(stream_a_nuis / "GENIEv3_G18_02a_02_11a/experiment/MicroBooNE_numu_Ar40/h5_shards_1M_v2/train/s0.h5", 14, [ARGON])
    _write_dummy_exp_h5(stream_a_nuis / "GENIEv3_G18_02a_02_11a/experiment/MINERvA_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_dummy_exp_h5(stream_a_nuis / "GENIEv3_G18_02a_02_11a/experiment/T2KND280_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_dummy_exp_h5(stream_a_nuis / "GENIEv3_AR23_20i_00_000/experiment/T2KND_FHC_NC1pi_postfit_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_dummy_exp_h5(stream_a_nuis / "GENIEv3_G21_11a_00_000/experiment/T2KND_FHC_NC1pi_postfit_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_dummy_exp_h5(stream_a_nuis / "NUWRO_SF/experiment/T2KND_FHC_NC1pi_postfit_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_dummy_exp_h5(stream_a_nuis / "NUWRO_Pittsburgh2019/experiment/MicroBooNE_numu_Ar40/h5_shards_1M_v2/train/s0.h5", 14, [ARGON])
    _write_dummy_exp_h5(stream_a_nuis / "NEUT_Pittsburgh2019/experiment/MINERvA_FHC_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON])
    _write_dummy_exp_h5(stream_a_nuis / "GENIEv3_AR23/tutorial/MINERvA_LE_FHC_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    # Plant forbidden OOD benchmark dirs to ensure planner NEVER includes them!
    _write_dummy_exp_h5(stream_a_nuis / "NEUT592/tutorial/MINERvA_LE_FHC_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])
    _write_dummy_exp_h5(stream_a_nuis / "NUWROv25.11.1/tutorial/MINERvA_LE_FHC_numu_CH/h5_shards_1M_v2/train/s0.h5", 14, [CARBON, PROTON])

    plan_path = tmp_path / "plan_stream_a.json"
    plan = make_multichan_plan(
        str(plan_path),
        nuis_root=str(tmp_path / "empty_core_nuis"),
        genie_ar_root=str(genie_ar),
        genie_c_root=str(genie_c),
        dial_root=str(tmp_path / "no_dial"),
        dial_table=str(tmp_path / "no_dial.npz"),
        stream_a_ar40_root=str(stream_a_ar),
        stream_a_nuisance_root=str(stream_a_nuis),
        campaign_profile="stream_a_v2",
        channels=["nu14_Ar40", "nu14_C12", "nu14_p"],
    )
    assert plan["campaign_profile"] == "stream_a_v2"
    assert (plan["e_lo"], plan["e_hi"]) == (STREAM_A_E_LO, DEFAULT_E_HI)

    by_tag = {w["tag"]: w for w in plan["worlds"]}
    # Legacy 0.20-floored banks carry e_lo_w=0.20
    assert by_tag["nu14_Ar40__tuneA"]["e_lo_w"] == 0.20
    assert by_tag["nu14_Ar40__no_res"]["e_lo_w"] == 0.20
    assert by_tag["nu14_C12__tuneA"]["e_lo_w"] == 0.20

    # New AR23 & SuSAv2 Ar40 flat-E banks carry e_lo_w=0.11 & has_abs_rate=True
    for tag, expected_tune in (("nu14_Ar40__ar23_20i", "AR23_20i_00_000"), ("nu14_Ar40__g21_11a_susa", "G21_11a_00_000")):
        w = by_tag[tag]
        assert w["e_lo_w"] == 0.11 and w["has_abs_rate"] is True and w["tune"] == expected_tune
        assert w["rate_total_1e38"] > 0.0

    # Shared (name, release, tune) label triangulation between Ar40 and C12/p for AR23_20i and G21_11a!
    ar23_ar = by_tag["nu14_Ar40__ar23_20i"]
    ar23_c12 = [w for w in plan["worlds"] if w["channel"] == "nu14_C12" and w["tune"] == "AR23_20i_00_000"]
    assert len(ar23_c12) == 2  # T2K NC1pi + tutorial MINERvA LE
    assert all((w["name"], w["release"], w["tune"]) == (ar23_ar["name"], ar23_ar["release"], ar23_ar["tune"]) for w in ar23_c12)

    # All unseen NUISANCE flux_tilt banks enforce strict has_abs_rate=False
    unseen_worlds = [w for w in plan["worlds"] if w["s_mode"] == "flux_tilt"]
    assert len(unseen_worlds) >= 8
    assert all(w["has_abs_rate"] is False and w["normalized_only"] is True for w in unseen_worlds)

    # OOD holdout guarantees: hf_qel held out (share=0.0), NEUT592 & NUWROv25.11.1 completely absent!
    assert by_tag["nu14_Ar40__hf_qel"]["held_out"] is True
    assert by_tag["nu14_Ar40__hf_qel"]["share"] == 0.0
    assert by_tag["nu14_Ar40__hf_qel"]["has_abs_rate"] is False
    for w in plan["worlds"]:
        if not w["held_out"] and w["share"] > 0:
            for excl in STREAM_A_EXCLUDED_OOD_TUNES:
                assert excl not in w["tag"] and excl not in w["tune"]

    # Shares sum to 1.0 per channel, and registry persists e_lo/e_lo_w
    for ch in ("nu14_Ar40", "nu14_C12", "nu14_p"):
        s_ch = sum(w["share"] for w in plan["worlds"] if w["channel"] == ch and not w["held_out"])
        assert abs(s_ch - 1.0) < 1e-12
    reg = make_registry_from_plan(plan)
    assert reg["e_lo"] == 0.11 and reg["e_hi"] == 9.0 and reg["campaign_profile"] == "stream_a_v2"
    assert any(w["e_lo_w"] == 0.20 for w in reg["worlds"]) and any(w["e_lo_w"] == 0.11 for w in reg["worlds"])


def test_stream_a_skips_mislabeled_or_empty_unseen_banks_and_records_provenance(tmp_path: Path, cpu_m2_env):
    """Regression test for upstream-mislabeled NEUT_Pittsburgh2019/MicroBooNE_FHC_numubar_Ar40 (100% +14 rows):
    - Pre-screens both train and val splits for kept (proj, tgt) rows in [e_lo, e_hi) across ALL targets (incl. Ar40).
    - Cleanly skips mislabeled/out-of-support banks without duplicating them into other channels.
    - Records provenance in plan['skipped_empty_banks'].
    - Exact full-scan fallback still admits rare minority-species rows missed by stride-25.
    """
    stream_a_nuis = tmp_path / "nuis_unseen"
    e_ok = np.linspace(0.15, 4.0, 40, dtype=np.float32)
    e_oob = np.linspace(9.1, 9.8, 40, dtype=np.float32)

    # 1. Valid nu14_Ar40 and nu-14_Ar40 banks
    for sp in ("train", "val"):
        _write_custom_split_exp_h5(
            stream_a_nuis / f"GENIEv3_G18_02a_02_11a/experiment/MicroBooNE_numu_Ar40/h5_shards_1M_v2/{sp}/s0.h5",
            sp,
            np.tile([14, ARGON], (40, 1)),
            e_ok,
        )
        _write_custom_split_exp_h5(
            stream_a_nuis / f"GENIEv3_G18_02a_02_11a/experiment/MicroBooNE_numubar_Ar40/h5_shards_1M_v2/{sp}/s0.h5",
            sp,
            np.tile([-14, ARGON], (40, 1)),
            e_ok,
        )
        # Valid nu14_Ar40 NEUT Pittsburgh bank (so nu14_Ar40 has a legitimate NEUT entry)
        _write_custom_split_exp_h5(
            stream_a_nuis / f"NEUT_Pittsburgh2019/experiment/MicroBooNE_FHC_numu_Ar40/h5_shards_1M_v2/{sp}/s0.h5",
            sp,
            np.tile([14, ARGON], (40, 1)),
            e_ok,
        )
        # 2. Upstream-mislabeled NEUT MicroBooNE_FHC_numubar_Ar40: 100% +14, 0 -14 rows!
        _write_custom_split_exp_h5(
            stream_a_nuis / f"NEUT_Pittsburgh2019/experiment/MicroBooNE_FHC_numubar_Ar40/h5_shards_1M_v2/{sp}/s0.h5",
            sp,
            np.tile([14, ARGON], (40, 1)),
            e_ok,
        )

    # 3. Bank with valid train rows in [0.11, 9.0) but val rows ONLY outside support (>= 9.0 GeV) -> must be skipped!
    _write_custom_split_exp_h5(
        stream_a_nuis / "GENIEv3_AR23_20i_00_000/experiment/MicroBooNE_numubar_Ar40/h5_shards_1M_v2/train/s0.h5",
        "train",
        np.tile([-14, ARGON], (40, 1)),
        e_ok,
    )
    _write_custom_split_exp_h5(
        stream_a_nuis / "GENIEv3_AR23_20i_00_000/experiment/MicroBooNE_numubar_Ar40/h5_shards_1M_v2/val/s0.h5",
        "val",
        np.tile([-14, ARGON], (40, 1)),
        e_oob,
    )

    # 4. Rare minority-species row only at index 13 (missed by stride-25 probe!) -> exact fallback MUST admit it!
    rare_ipdg = np.tile([14, ARGON], (40, 1))
    rare_ipdg[13] = [-14, ARGON]
    for sp in ("train", "val"):
        _write_custom_split_exp_h5(
            stream_a_nuis / f"GENIEv3_AR23_20i_00_000/experiment/MicroBooNE_numu_Ar40/h5_shards_1M_v2/{sp}/s0.h5",
            sp,
            rare_ipdg,
            e_ok,
        )
        # 5. Plant flux-corrupted NUWRO_Pittsburgh2019 to prove §8 hygiene permanently skips it!
        _write_custom_split_exp_h5(
            stream_a_nuis / f"NUWRO_Pittsburgh2019/experiment/MicroBooNE_numu_Ar40/h5_shards_1M_v2/{sp}/s0.h5",
            sp,
            np.tile([14, ARGON], (40, 1)),
            e_ok,
        )

    plan_path = tmp_path / "plan_screened.json"
    plan = make_multichan_plan(
        str(plan_path),
        nuis_root=str(tmp_path / "empty_core_nuis"),
        genie_ar_root=str(tmp_path / "empty_genie_ar"),
        genie_c_root=str(tmp_path / "empty_genie_c"),
        dial_root=str(tmp_path / "no_dial"),
        dial_table=str(tmp_path / "no_dial.npz"),
        stream_a_ar40_root=str(tmp_path / "empty_stream_a_ar40"),
        stream_a_nuisance_root=str(stream_a_nuis),
        campaign_profile="stream_a_v2",
        channels=["nu14_Ar40", "nu-14_Ar40"],
    )

    tags = {w["tag"] for w in plan["worlds"]}
    # Mislabeled NEUT numubar bank cleanly excluded from nu-14_Ar40 AND NOT duplicated into nu14_Ar40!
    assert "nu-14_Ar40__pitt_neut_exp" not in tags
    nu14_neut_worlds = [w for w in plan["worlds"] if w["channel"] == "nu14_Ar40" and w["name"] == "NEUT"]
    assert len(nu14_neut_worlds) == 1
    assert "MicroBooNE_FHC_numu_Ar40" in nu14_neut_worlds[0]["source"]["glob"]
    assert "MicroBooNE_FHC_numubar_Ar40" not in nu14_neut_worlds[0]["source"]["glob"]

    # Out-of-support val bank skipped, valid G18_02a numubar tagged selection="cc" (§8), rare AR23 admitted,
    # and flux-corrupted NUWRO_Pittsburgh2019 permanently skipped!
    by_tag = {w["tag"]: w for w in plan["worlds"]}
    assert "nu-14_Ar40__pitt_g18_02a_exp" in tags
    assert by_tag["nu-14_Ar40__pitt_g18_02a_exp"]["selection"] == "cc"
    assert by_tag["nu-14_Ar40__pitt_g18_02a_exp"]["s_mode"] == "off"
    assert by_tag["nu-14_Ar40__pitt_g18_02a_exp"]["has_abs_rate"] is False
    assert "nu-14_Ar40__ar23_20i_exp" not in tags
    assert "nu14_Ar40__ar23_20i_exp" in tags
    assert "nu14_Ar40__pitt_nuwro_exp" not in tags and "nu-14_Ar40__pitt_nuwro_exp" not in tags

    # Verify exact provenance in skipped_empty_banks
    skipped = {(s["channel"], s["generator_dir"], s["bank_name"]): s for s in plan["skipped_empty_banks"]}
    assert ("nu-14_Ar40", "NEUT_Pittsburgh2019", "MicroBooNE_FHC_numubar_Ar40") in skipped
    s_neut = skipped[("nu-14_Ar40", "NEUT_Pittsburgh2019", "MicroBooNE_FHC_numubar_Ar40")]
    assert s_neut["train_has_rows"] is False and s_neut["val_has_rows"] is False
    assert s_neut["observed_initial_pdgs"] == [[14, ARGON]]
    assert s_neut["reason"] == "zero_matching_channel_rows_in_energy_support"

    assert ("nu-14_Ar40", "GENIEv3_AR23_20i_00_000", "MicroBooNE_numubar_Ar40") in skipped
    s_ar23 = skipped[("nu-14_Ar40", "GENIEv3_AR23_20i_00_000", "MicroBooNE_numubar_Ar40")]
    assert s_ar23["train_has_rows"] is True and s_ar23["val_has_rows"] is False

    # Direct exact-fallback check on rare minority row at index 13 (missed by [::25])
    from nutmeg.m2.builder import _bank_has_channel

    rare_fp = str(stream_a_nuis / "GENIEv3_AR23_20i_00_000/experiment/MicroBooNE_numu_Ar40/h5_shards_1M_v2/train/s0.h5")
    assert _bank_has_channel([rare_fp], "train", -14, ARGON, e_lo=0.11, e_hi=9.0) is True
    assert _bank_has_channel([rare_fp], "train", -14, ARGON, e_lo=5.0, e_hi=9.0) is False

    # Active channel shares still sum cleanly to 1.0
    for ch in ("nu14_Ar40", "nu-14_Ar40"):
        s_ch = sum(w["share"] for w in plan["worlds"] if w["channel"] == ch and not w["held_out"])
        assert abs(s_ch - 1.0) < 1e-12


def test_parse_nuisflat_filename_all_pittsburgh_t2k_nc1pi_and_tutorial(tmp_path: Path):
    """Verify exact parsing of all 15 Pittsburgh_Tensions2019, T2K_NC1piplus_samples, and tutorial filenames."""
    pitt_cases = [
        ("Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a/tensions-2019-MicroBooNE-numu-G18_02a_02_11a-NUISANCE.flat.root", "GENIEv3_G18_02a_02_11a", "MicroBooNE_numu", "Ar40", 14, 0),
        ("Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a/tensions-2019-MINERvA-numu-G18_02a_02_11a-NUISANCE.flat.root", "GENIEv3_G18_02a_02_11a", "MINERvA_numu", "CH", 14, 0),
        ("Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a/tensions-2019-MINERvA-numubar-G18_02a_02_11a-NUISANCE.flat.root", "GENIEv3_G18_02a_02_11a", "MINERvA_numubar", "CH", -14, 0),
        ("Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a/tensions-2019-T2K-ND280-numu-G18_02a_02_11a-NUISANCE.flat.root", "GENIEv3_G18_02a_02_11a", "T2KND280_numu", "CH", 14, 0),
        ("Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a/tensions-2019-T2K-ND280-numubar-G18_02a_02_11a-NUISANCE.flat.root", "GENIEv3_G18_02a_02_11a", "T2KND280_numubar", "CH", -14, 0),
        ("Pittsburgh_Tensions2019/GENIE/G18_10a_02_11a/tensions-2019-MicroBooNE-numu-G18_10a_02_11a-NUISANCE.flat.root", "GENIEv3_G18_10a_02_11a", "MicroBooNE_numu", "Ar40", 14, 0),
        ("Pittsburgh_Tensions2019/GENIE/G18_10b_02_11a/tensions-2019-MINERvA-numu-G18_10b_02_11a-NUISANCE.flat.root", "GENIEv3_G18_10b_02_11a", "MINERvA_numu", "CH", 14, 0),
        ("Pittsburgh_Tensions2019/NEUT/neut_microboone_numubar_fhc_flat.root", "NEUT_Pittsburgh2019", "MicroBooNE_FHC_numubar", "Ar40", -14, 0),
        ("Pittsburgh_Tensions2019/NEUT/neut_minerva_numu_fhc_flat.root", "NEUT_Pittsburgh2019", "MINERvA_FHC_numu", "CH", 14, 0),
        ("Pittsburgh_Tensions2019/NEUT/neut_minerva_numubar_rhc_flat.root", "NEUT_Pittsburgh2019", "MINERvA_RHC_numubar", "CH", -14, 0),
        ("Pittsburgh_Tensions2019/NEUT/neut_T2K_numu_fhc_flat.root", "NEUT_Pittsburgh2019", "T2K_FHC_numu", "CH", 14, 0),
        ("Pittsburgh_Tensions2019/NEUT/neut_T2K_numubar_rhc_flat.root", "NEUT_Pittsburgh2019", "T2K_RHC_numubar", "CH", -14, 0),
        ("Pittsburgh_Tensions2019/NuWro/nuwro_microboone_numu_Ar_2mega_v2_NUISPREP_flat.root", "NUWRO_Pittsburgh2019", "MicroBooNE_numu", "Ar40", 14, 2),
        ("Pittsburgh_Tensions2019/NuWro/nuwro_minerva_anumu_CH_2mega_NUISPREP_flat.root", "NUWRO_Pittsburgh2019", "MINERvA_numubar", "CH", -14, 0),
        ("Pittsburgh_Tensions2019/NuWro/nuwro_minerva_numu_CH_2mega_NUISPREP_flat.root", "NUWRO_Pittsburgh2019", "MINERvA_numu", "CH", 14, 0),
        ("Pittsburgh_Tensions2019/NuWro/nuwro_t2k_anumu_CH_2mega_NUISPREP_flat.root", "NUWRO_Pittsburgh2019", "T2K_numubar", "CH", -14, 0),
        ("Pittsburgh_Tensions2019/NuWro/nuwro_t2k_numu_CH_2mega_NUISPREP_flat.root", "NUWRO_Pittsburgh2019", "T2K_numu", "CH", 14, 0),
    ]
    for rel, cfg, flx, tgt, pdg, rep in pitt_cases:
        info = parse_nuisflat_filename(rel)
        assert is_nuisflat_path(rel)
        assert (info["kind"], info["config"], info["flux"], info["target_token"], info["nu_pdg_file"], info["replica"]) == (
            "experiment", cfg, flx, tgt, pdg, rep
        )
        assert info["id"] > 0 and cfg in NUISANCE_CONFIGS

    # T2K_NC1piplus_samples (with _REGULAR_NUISFLAT.root!) across all 4 flavors
    for model in ("GENIEv3_AR23_20i_00_000", "GENIEv3_G21_11a_00_000", "NUWRO_SF", "NEUT562", "GENIEv3_G18_10d_00_000", "GENIEv3_G18_10X_00_000"):
        for flav, pdg in (("nue", 12), ("nuebar", -12), ("numu", 14), ("numubar", -14)):
            p = f"T2K_NC1piplus_samples/{model}/T2KND_FHC_NC1pi_postfit_{flav}_CH_{model}_1M_0000_REGULAR_NUISFLAT.root"
            info = parse_nuisflat_filename(p)
            assert (info["kind"], info["config"], info["target_token"], info["nu_pdg_file"], info["replica"]) == (
                "experiment", model, "CH", pdg, 0
            )
            assert info["id"] > 0

    # Tutorial files (including OOD holdouts NEUT592 & NUWROv25.11.1 parseable with target_token="CH")
    for fname, cfg in (
        ("tutorial/GENIEv3_AR23_MINERvA_LE_FHC_numu_NUISFLAT.root", "GENIEv3_AR23"),
        ("tutorial/NEUT592_MINERvA_LE_FHC_numu_NUISFLAT.root", "NEUT592"),
        ("tutorial/NUWROv25.11.1_MINERvA_LE_FHC_numu_NUISFLAT.root", "NUWROv25.11.1"),
    ):
        info = parse_nuisflat_filename(fname)
        assert (info["kind"], info["config"], info["target_token"], info["nu_pdg_file"]) == ("tutorial", cfg, "CH", 14)

    # Verify nuisflat_files discovers all 3 flat suffixes and ignores _REGULAR.root / _REGULAR_NUIS.root!
    test_paths = [
        "Pittsburgh_Tensions2019/GENIE/G18_02a_02_11a/tensions-2019-MicroBooNE-numu-G18_02a_02_11a-NUISANCE.flat.root",
        "Pittsburgh_Tensions2019/NEUT/neut_minerva_numu_fhc_flat.root",
        "Pittsburgh_Tensions2019/NuWro/nuwro_microboone_numu_Ar_2mega_v2_NUISPREP_flat.root",
        "T2K_NC1piplus_samples/GENIEv3_AR23_20i_00_000/T2KND_FHC_NC1pi_postfit_numu_CH_GENIEv3_AR23_20i_00_000_1M_0000_REGULAR_NUISFLAT.root",
        "T2K_NC1piplus_samples/GENIEv3_AR23_20i_00_000/T2KND_FHC_NC1pi_postfit_numu_CH_GENIEv3_AR23_20i_00_000_1M_0000_REGULAR.root",
        "T2K_NC1piplus_samples/GENIEv3_AR23_20i_00_000/T2KND_FHC_NC1pi_postfit_numu_CH_GENIEv3_AR23_20i_00_000_1M_0000_REGULAR_NUIS.root",
        "tutorial/GENIEv3_AR23_MINERvA_LE_FHC_numu_NUISFLAT.root",
        "tutorial/NEUT592_MINERvA_LE_FHC_numu_NUISFLAT.root",
        "tutorial/NUWROv25.11.1_MINERvA_LE_FHC_numu_NUISFLAT.root",
    ]
    for rel in test_paths:
        fp = tmp_path / rel
        fp.parent.mkdir(parents=True, exist_ok=True)
        fp.write_bytes(b"")
    found = nuisflat_files(tmp_path, recursive=True)
    assert len(found) == 7  # excludes _REGULAR.root and _REGULAR_NUIS.root!



    # Energy filter keeps [0.11, 0.20) GeV and excludes 9-10 GeV
    enu = np.array([0.115, 0.166, 0.199, 0.25, 8.99, 9.0, 9.5, 10.0], dtype=np.float64)
    lep = np.full(len(enu), 13, dtype=np.int64)
    keep, cnts = row_keep_mask(enu, lep, NuisflatOptions(exclude_energy_ranges_GeV=((9.0, 10.0),)))
    assert keep.tolist() == [True, True, True, True, True, False, False, False]
    assert cnts["n_dropped_energy_window"] == 3



def test_deterministic_schedule_8_ranks_disjoint_shards_and_offsets(tmp_path: Path):
    """Verify 8-rank DeterministicSchedule assigns identical channels, strictly distinct shards when S>=8,
    and strictly disjoint contiguous row slices when S<8 (no overlap modulo shard length).
    """
    shard_dir = tmp_path / "shards"
    shard_dir.mkdir(parents=True)
    chan_counts = {"nu14_Ar40": 20, "nu14_C12": 8, "nu14_p": 3, "nu14_n": 1}
    for ch, n_sh in chan_counts.items():
        for i in range(n_sh):
            (shard_dir / f"ar_mix_{ch}_train_{i:04d}.pt").write_bytes(b"")

    reg = {"channels": {ch: {"channel_weight": 0.25} for ch in chan_counts}}
    sched = DeterministicSchedule(tmp_path, reg, seed=20261203)
    world_size = 8
    n_micro = 2
    micro_rows = 512
    shard_len = 500_000

    for step in range(40):
        for m_i in range(n_micro):
            assignments = [sched.slot(step, r, m_i, world_size, n_micro, micro_rows) for r in range(world_size)]
            chans = {a[0] for a in assignments}
            assert len(chans) == 1, f"Cross-rank channel mismatch at step={step}, m_i={m_i}: {chans}"
            ch = next(iter(chans))
            n_sh = chan_counts[ch]
            shards = [a[1] for a in assignments]
            if n_sh >= world_size:
                assert len(set(shards)) == world_size, f"Shard collision for {ch} (S={n_sh}) at step={step}"
            else:
                # Group offsets per shared shard and verify strictly disjoint windows modulo shard_len
                by_sh: dict[str, list[int]] = {}
                for _, sh, off in assignments:
                    by_sh.setdefault(sh, []).append(off % shard_len)
                for sh, offs in by_sh.items():
                    offs_sorted = sorted(offs)
                    for a_off, b_off in zip(offs_sorted[:-1], offs_sorted[1:]):
                        assert (b_off - a_off) >= micro_rows, f"Overlapping row slices on {sh}: {offs_sorted}"


def test_ddp_env_bridge_fast_flat_grad_async_and_ema_parity(monkeypatch, cpu_m2_env):
    """Verify Slurm/torchrun DDP env resolution, 8-rank FastFlatGrad async K + async C parity, and EMA/convex-mix."""
    # 1. _resolve_ddp_env: torchrun vs Slurm srun bridge
    for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK", "SLURM_PROCID", "SLURM_NTASKS", "SLURM_LOCALID"):
        monkeypatch.delenv(k, raising=False)
    assert _resolve_ddp_env() == (False, 0, 1, 0)

    monkeypatch.setenv("SLURM_PROCID", "5")
    monkeypatch.setenv("SLURM_NTASKS", "8")
    monkeypatch.setenv("SLURM_LOCALID", "1")
    assert _resolve_ddp_env() == (True, 5, 8, 1)

    # 2. FastFlatGrad 8-rank async K-only (overlapping C) and async full C (overlapping MDS) exact parity
    p_k = nn.Parameter(torch.randn(32))
    p_z = nn.Parameter(torch.randn(8))
    p_c = nn.Parameter(torch.randn(24))

    class _FakeWork:
        def __init__(self, fn):
            self._fn = fn
            self.waited = False

        def wait(self):
            if not self.waited:
                self._fn()
                self.waited = True

    def _fake_all_reduce(tensor, async_op=False):
        # Simulates summing 8 identical ranks (exact x8 scaling)
        if async_op:
            return _FakeWork(lambda: tensor.mul_(8.0))
        tensor.mul_(8.0)
        return None

    k_flat = FastFlatGrad([p_k, p_z], world=8, zmap_params=[p_z], compute_noise=False)
    c_flat = FastFlatGrad([p_c], world=8, compute_noise=False)
    k_flat.zero()
    c_flat.zero()
    g_k0 = torch.arange(1, 33, dtype=torch.float32)
    g_z0 = torch.arange(1, 9, dtype=torch.float32) * 0.5
    g_c0 = torch.arange(1, 25, dtype=torch.float32) * 0.25
    p_k.grad.copy_(g_k0)
    p_z.grad.copy_(g_z0)
    p_c.grad.copy_(g_c0)

    with patch("nutmeg.m2.fast.trainer_fast.dist.all_reduce", side_effect=_fake_all_reduce):
        k_flat.start_async_k_only()
        # Simulate MDS penalty adding to zmap grad AFTER K async all-reduce has already started!
        g_mds = torch.ones(8, dtype=torch.float32) * 0.1
        p_z.grad.add_(g_mds)
        c_flat.start_async()
        k_flat()
        c_flat()

    assert torch.allclose(p_k.grad, 8.0 * g_k0)
    assert torch.allclose(p_z.grad, 8.0 * (g_z0 + g_mds))
    assert torch.allclose(p_c.grad, 8.0 * g_c0)
    assert k_flat.noise is None and c_flat.noise is None

    # 3. Single-sync apply_zprime_convex_mixture balanced label draws + sfac masking
    worlds = [
        {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "AR23", "share": 0.5, "selection": "incl"},
        {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "SuSAv2", "share": 0.5, "selection": "incl"},
    ]
    zmap = _TestZMap(n_worlds=2, zdim=16, ndial=4, seed=99)
    mds = ObservableMDS(worlds, device="cpu")
    rows_b = {
        "zp_world": torch.tensor([0] * 20 + [1] * 20, dtype=torch.long),
        "zp_dial": torch.zeros(40, 1, 4, dtype=torch.float32),
        "zp_sfac": torch.ones(40, dtype=torch.float64),
    }
    out_b, mix_mask, w_mult = apply_zprime_convex_mixture(rows_b, zmap, mds, "nu14_Ar40", step=5, mix_frac=0.20, seed=123)
    assert int(mix_mask.sum().item()) == 8  # 4 per label!
    assert (out_b["zp_world"][mix_mask] == -1).all()
    assert (out_b["zp_sfac"][mix_mask] == 0.0).all()
    assert (w_mult[~mix_mask] == 1.0).all()

    # 4. ParameterEMA update & swap parity
    mod = nn.Linear(4, 2)
    ema = ParameterEMA(mod, decay=0.99)
    w_before = mod.weight.detach().clone()
    with torch.no_grad():
        mod.weight.add_(1.0)
    ema.update(mod)
    backup = ema.swap_into(mod)
    assert not torch.allclose(mod.weight, w_before + 1.0)
    ema.restore_from(mod, backup)
    assert torch.allclose(mod.weight, w_before + 1.0)


def test_rate_every_horvitz_thompson_unbiased_and_zero_grad_masking(cpu_m2_env):
    """Verify --rate-every R Horvitz-Thompson exact gradient unbiasedness over period 1..R,
    zero off-step ChannelRateManager calls, windowed C_rate logging, and strict has_abs_rate=False masking.
    """
    from nutmeg.m2.composition import ChannelRateManager
    from nutmeg.m2.trainer import rate_step_schedule

    # 1. Schedule invariants for R=8 over full period 1..8 and log_every=50 window
    scales = []
    for step in range(1, 9):
        run_r, ht, want_st = rate_step_schedule(step, 8, rate_loss_weight=0.10, is_log_step=(step == 1))
        scales.append(ht)
        if step < 8:
            assert (run_r, ht, want_st) == (False, 0.0, False)
        else:
            assert (run_r, ht, want_st) == (True, 8.0, True)
    assert abs(sum(scales) / 8.0 - 1.0) < 1e-12

    # Windowed stats across steps 1..50 (log_every=50 not divisible by R=8): 6 active steps logged!
    active_50 = [
        s
        for s in range(1, 51)
        if rate_step_schedule(s, 8, rate_loss_weight=0.10, is_log_step=(s in (1, 50)))[2]
    ]
    assert active_50 == [8, 16, 24, 32, 40, 48]

    # R=1 keeps stats sync ONLY on is_log_step; weight=0 runs no_grad only on is_log_step
    assert rate_step_schedule(7, 1, rate_loss_weight=0.10, is_log_step=False) == (True, 1.0, False)
    assert rate_step_schedule(50, 1, rate_loss_weight=0.10, is_log_step=True) == (True, 1.0, True)
    assert rate_step_schedule(7, 8, rate_loss_weight=0.0, is_log_step=False) == (False, 0.0, False)
    assert rate_step_schedule(50, 8, rate_loss_weight=0.0, is_log_step=True) == (True, 0.0, True)

    # 2. Exact gradient parity over 8 steps on real SharedC76Multi + ChannelRateManager
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=2, zdim=16, ndial=4, seed=77)
    c = make_multichan_composition(
        ucat, zmap, channels=["nu14_Ar40"], device="cpu", seed=19, small=True, rate_head=True, e_lo=0.11, e_hi=9.0
    )
    with torch.no_grad():
        c.rate_head.net[-1].weight.fill_(0.05)
    reg = {
        "e_lo": 0.11,
        "e_hi": 9.0,
        "worlds": [
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GENIE",
                "release": "3.4.0",
                "tune": "AR23",
                "s_mode": "stock",
                "has_abs_rate": True,
                "rate_total_1e38": 120.0,
                "e_lo": 0.11,
                "e_hi": 9.0,
            },
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GENIE",
                "release": "3.4.0",
                "tune": "NORM_ONLY",
                "s_mode": "flux_tilt",
                "has_abs_rate": False,
            },
        ],
    }
    rate_mgr = ChannelRateManager(reg, device="cpu", e_lo=0.11, e_hi=9.0)
    rows_abs = {
        "zp_world": torch.zeros(16, dtype=torch.long),
        "zp_w": torch.ones(16, dtype=torch.float64),
        "zp_smode": torch.ones(16, dtype=torch.long),
        "zp_dial": torch.zeros(16, 1, 4, dtype=torch.float32),
    }

    def _accum_grads(rate_every: int):
        c.zero_grad(set_to_none=True)
        zmap.zero_grad(set_to_none=True)
        calls = 0
        for step in range(1, 9):
            run_r, ht, want_st = rate_step_schedule(step, rate_every, rate_loss_weight=0.10, is_log_step=(step == 8))
            if run_r:
                calls += 1
                loss_r, st = rate_mgr.loss_and_stats(c, "nu14_Ar40", rows_abs, global_batch=64, want_stats=want_st)
                assert st["n_rows"] == 16
                (0.10 * ht * loss_r).backward()
        return (
            calls,
            [p.grad.detach().clone() for p in c.rate_head.parameters()],
            zmap.e_name.weight.grad.detach().clone(),
        )

    calls_1, g_rh_1, g_z_1 = _accum_grads(rate_every=1)
    calls_8, g_rh_8, g_z_8 = _accum_grads(rate_every=8)
    assert calls_1 == 8 and calls_8 == 1
    assert any(float(g.abs().max().item()) > 0.0 for g in g_rh_1)
    assert float(g_z_1[0].abs().max().item()) > 0.0 and float(g_z_1[1].abs().max().item()) == 0.0
    for g1, g8 in zip(g_rh_1, g_rh_8):
        assert torch.allclose(g8, g1, atol=1e-6, rtol=1e-6)
    assert torch.allclose(g_z_8, g_z_1, atol=1e-6, rtol=1e-6)

    # 3. Strict has_abs_rate=False zero-grad masking even with ht_scale=8.0
    c.zero_grad(set_to_none=True)
    rows_norm = {
        "zp_world": torch.ones(16, dtype=torch.long),
        "zp_w": torch.ones(16, dtype=torch.float64),
        "zp_smode": torch.full((16,), 3, dtype=torch.long),
        "zp_dial": torch.zeros(16, 1, 4, dtype=torch.float32),
    }
    loss_n, st_n = rate_mgr.loss_and_stats(c, "nu14_Ar40", rows_norm, global_batch=64, want_stats=True)
    assert float(loss_n.item()) == 0.0 and st_n["n_rows"] == 0 and not loss_n.requires_grad


@pytest.mark.slow
def test_gauge_anchor_cache_batched_parity_stagger_and_diverse_refs(cpu_m2_env):
    """Verify batched GaugeAnchorCache.get_ref_log_pcc matches serial evaluation (including partial cert
    and AssertionError fallback), channel-staggered buckets spread refreshes, and select_diverse_ref_worlds
    picks family-diverse deduplicated inclusive worlds.
    """
    import nutmeg.m2.option3_fast as opt3
    from nutmeg.m2.option3_fast import GaugeAnchorCache, fast_p_cc_nograd
    from nutmeg.m2.trainer import select_diverse_ref_worlds

    # 1. Family-diverse inclusive reference selection (excludes held_out, dial_world, CC-only, duplicates)
    reg = {
        "worlds": [
            {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "AR23", "selection": "incl"},
            {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "AR23", "selection": "incl"},  # dup
            {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "SuSAv2", "selection": "incl"},
            {"channel": "nu14_Ar40", "name": "GiBUU", "release": "2025", "tune": "default", "selection": "cc"},  # cc
            {"channel": "nu14_Ar40", "name": "NEUT", "release": "5.6.2", "tune": "default", "selection": "incl"},
            {"channel": "nu14_Ar40", "name": "NuWro", "release": "21.09", "tune": "default", "selection": "incl"},
            {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "dial", "selection": "incl", "dial_world": True},
            {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.2.0", "tune": "OOD", "selection": "incl", "held_out": True},
            # Single-family channel should fall back to filling distinct tunes
            {"channel": "nu14_p", "name": "GENIE", "release": "3.4.0", "tune": "T1", "selection": "incl"},
            {"channel": "nu14_p", "name": "GENIE", "release": "3.4.0", "tune": "T2", "selection": "incl"},
        ]
    }
    refs = select_diverse_ref_worlds(reg, ["nu14_Ar40", "nu14_p"], max_refs=3)
    assert refs["nu14_Ar40"] == [0, 4, 5]  # GENIE + NEUT + NuWro!
    assert refs["nu14_p"] == [8, 9]

    # 2. Channel-staggered bucketing stays constant for refresh_every steps and spreads channels
    gc_stag = GaugeAnchorCache(refresh_every=1600, stagger_channels=True)
    chans = ["nu14_Ar40", "nu-14_Ar40", "nu12_Ar40", "nu14_C12", "nu14_p"]
    refresh_steps = {}
    for ch in chans:
        b0 = gc_stag._bucket(ch, 0)
        first_change = next(s for s in range(1, 1601) if gc_stag._bucket(ch, s) != b0)
        refresh_steps[ch] = first_change
        # Constant across the entire next refresh_every window
        b1 = gc_stag._bucket(ch, first_change)
        assert gc_stag._bucket(ch, first_change + 1599) == b1
        assert gc_stag._bucket(ch, first_change + 1600) == b1 + 1
    assert len(set(refresh_steps.values())) == len(chans)

    # 3. Single batched fast_p_cc_nograd parity vs serial per-world calls on real SharedC76Multi
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=41)
    c = make_multichan_composition(
        ucat, zmap, channels=["nu14_Ar40"], device="cpu", seed=23, small=True, rate_head=False, e_lo=0.11, e_hi=9.0
    )
    e_query = torch.tensor([0.15, 0.45, 1.2, 3.8, 8.2], dtype=torch.float64)

    batched_calls: list[int] = []
    real_fn = fast_p_cc_nograd

    def _spy_pcc(model, init, **kw):
        batched_calls.append(int(init["s"].shape[0]))
        return real_fn(model, init, **kw)

    gc_batch = GaugeAnchorCache(refresh_every=400, prune=1e-4, beam=16, tol=3.0, n_anchor_grid=6)
    with patch.object(opt3, "fast_p_cc_nograd", side_effect=_spy_pcc):
        lp_batched = gc_batch.get_ref_log_pcc(c, "nu14_Ar40", [0, 1, 2], e_query, step=10)
        # Cached hit on same bucket triggers 0 new calls
        lp_cached = gc_batch.get_ref_log_pcc(c, "nu14_Ar40", [0, 1, 2], e_query, step=11)

    assert batched_calls == [18]  # ONE call of 3 worlds x 6 grid points!
    assert lp_batched is not None and torch.equal(lp_batched, lp_cached)

    # Compare against exact serial per-world evaluation using the same E_grid
    _, e_grid, _ = gc_batch._ref_cache["nu14_Ar40"]
    serial_curves = []
    with c.reaction("nu14_Ar40"):
        for wi in (0, 1, 2):
            init_w = opt3._make_energy_grid_init(c, "nu14_Ar40", wi, e_grid, torch.device("cpu"))
            res_w = real_fn(c, init_w, prune=1e-4, beam=16)
            serial_curves.append(res_w["logP"].double())
    ref_serial = torch.logsumexp(torch.stack(serial_curves, dim=0), dim=0) - math.log(3.0)
    idx = torch.searchsorted(e_grid, e_query.clamp(e_grid[0], e_grid[-1]), right=True).clamp(1, len(e_grid) - 1)
    t = ((e_query - e_grid[idx - 1]) / (e_grid[idx] - e_grid[idx - 1]).clamp_min(1e-12)).clamp(0.0, 1.0)
    lp_serial = ref_serial[idx - 1] + t * (ref_serial[idx] - ref_serial[idx - 1])
    assert torch.allclose(lp_batched, lp_serial, atol=1e-5, rtol=1e-5)

    # 4. Partial-certification filtering + AssertionError fallback to serial
    def _mock_partial_cert(model, init, **kw):
        zw = init["zp_world"]
        e_vals = (init["s"] - init["mass"][:, 1] ** 2) / (2.0 * init["mass"][:, 1])
        # World 1 fails certification (huge bound), worlds 0 & 2 pass with deterministic logP
        lp = -0.3 - 0.1 * zw.double() - 0.02 * e_vals.double()
        bnd = torch.where(zw == 1, torch.full_like(lp, 10.0), torch.zeros_like(lp))
        return dict(logP=lp, bound=bnd)

    gc_cert = GaugeAnchorCache(refresh_every=100, tol=1e-3, n_anchor_grid=5)
    with patch.object(opt3, "fast_p_cc_nograd", side_effect=_mock_partial_cert):
        lp_cert = gc_cert.get_ref_log_pcc(c, "nu14_Ar40", [0, 1, 2], e_query, step=10)
    # Must equal log-mean-exp of worlds {0, 2} ONLY!
    gc_ref02 = GaugeAnchorCache(refresh_every=100, tol=1e-3, n_anchor_grid=5)
    with patch.object(opt3, "fast_p_cc_nograd", side_effect=_mock_partial_cert):
        lp_02 = gc_ref02.get_ref_log_pcc(c, "nu14_Ar40", [0, 2], e_query, step=10)
    assert torch.allclose(lp_cert, lp_02, atol=1e-12, rtol=1e-12)

    fb_sizes: list[int] = []

    def _mock_overflow_fallback(model, init, **kw):
        n_q = int(init["s"].shape[0])
        fb_sizes.append(n_q)
        if n_q > 5:
            raise AssertionError("simulated max_paths overflow")
        return _mock_partial_cert(model, init, **kw)

    gc_fb = GaugeAnchorCache(refresh_every=100, tol=1e-3, n_anchor_grid=5)
    with patch.object(opt3, "fast_p_cc_nograd", side_effect=_mock_overflow_fallback):
        lp_fb = gc_fb.get_ref_log_pcc(c, "nu14_Ar40", [0, 1, 2], e_query, step=10)
    assert fb_sizes == [15, 5, 5, 5]
    assert torch.allclose(lp_fb, lp_02, atol=1e-12, rtol=1e-12)


def test_leg2_speedup_flags_resume_contract_and_max_resident(monkeypatch):
    """Verify --max-resident LRU eviction, seamless Leg 2 --resume contract compatibility with Leg 1
    checkpoint.pt (no cadence/prefetch flags in contract!), and Slurm launcher defaults.
    """
    import ast
    import inspect
    from collections import OrderedDict

    import nutmeg.m2.trainer as tr_mod

    # 1. Worker LRU strictly respects configurable max_resident via _load_shard_in_worker

    class _FakeTab:
        def __init__(self, raw, dev, *args, **kwargs):
            self.raw = raw

        def __len__(self):
            return 10

    import nutmeg.m2.training.prefetch as pref_mod
    import nutmeg.m2.training.setup_run as setup_mod

    fake_state = dict(lru=OrderedDict(), max_resident=3, parse65_dir="")
    monkeypatch.setattr(pref_mod, "_WORKER_STATE", fake_state)
    monkeypatch.setattr(pref_mod, "RaggedTable", _FakeTab)
    monkeypatch.setattr(pref_mod, "Cand", lambda *a, **kw: None)
    monkeypatch.setattr(pref_mod, "side_path_65", lambda p, s, d="": p)
    monkeypatch.setattr(pref_mod, "rid_base", lambda p: 0)
    load_calls: list[str] = []

    def _fake_load(path, **kw):
        load_calls.append(str(path))
        return {"p": str(path)}

    monkeypatch.setattr(pref_mod.torch, "load", _fake_load)
    for idx in range(5):
        tr_mod._load_shard_in_worker(f"shard_{idx}.pt")
    assert list(fake_state["lru"].keys()) == ["shard_2.pt", "shard_3.pt", "shard_4.pt"]
    # Re-reading a resident shard hits LRU with 0 new disk loads and moves it to MRU
    tr_mod._load_shard_in_worker("shard_2.pt")
    assert len(load_calls) == 5
    assert list(fake_state["lru"].keys()) == ["shard_3.pt", "shard_4.pt", "shard_2.pt"]

    # Verify _init_prefetch_worker accepts max_resident parameter with legacy default 24
    sig = inspect.signature(tr_mod._init_prefetch_worker)
    assert "max_resident" in sig.parameters
    assert sig.parameters["max_resident"].default == 24

    # 2. Trainer contract dict MUST NOT include cadence/prefetch knobs (100% Leg 1 -> Leg 2 --resume parity!)
    tr_src = Path(setup_mod.__file__).read_text()
    tree = ast.parse(tr_src)
    contract_keys: set[str] | None = None
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and node.targets[0].id == "contract"
            and isinstance(node.value, ast.Call)
        ):
            contract_keys = {kw.arg for kw in node.value.keywords if kw.arg is not None}
            break
    assert contract_keys is not None
    forbidden_resume_breakers = {
        "rate_every",
        "pcc_every",
        "pcc_refresh_every",
        "mds_every",
        "prefetch_workers",
        "prefetch_depth",
        "prefetch_timeout",
        "max_resident",
    }
    assert contract_keys.isdisjoint(forbidden_resume_breakers), (
        f"Cadence/prefetch flags leaked into checkpoint contract (would break Leg 2 resume!): "
        f"{contract_keys & forbidden_resume_breakers}"
    )



def test_numpy_ipc_tree_roundtrip_and_zero_torch_storage_pickle(monkeypatch):
    """Verify _to_np_tree / _from_np_tree and _prepare_microbatch_ipc / _unpack_microbatch_ipc
    preserve exact dtypes/shapes/values across all PyTorch dtypes (including bfloat16, bool, int16/32/64,
    float16/32/64, strided views, 0-d scalars, empty tensors, nested dicts/lists/tuples, and raw ndarrays)
    while emitting ZERO PyTorch storage/DupFd references in pickled bytes.
    """
    import pickle

    import nutmeg.m2.trainer as tr_mod

    raw_np = np.array([1.5, -2.25], dtype=np.float32)
    base_strided = torch.arange(24, dtype=torch.int32).view(4, 6)[:, ::2]  # non-contiguous view
    payload = (
        "nu14_Ar40",
        {
            "t_bool": torch.tensor([True, False, True], dtype=torch.bool),
            "t_u8": torch.tensor([0, 7, 255], dtype=torch.uint8),
            "t_i16": torch.tensor([-32000, 0, 1234], dtype=torch.int16),
            "t_i32": base_strided,
            "t_i64": torch.tensor([-9999999999, 42], dtype=torch.int64),
            "t_f16": torch.tensor([0.25, -3.5], dtype=torch.float16),
            "t_f32": torch.tensor([[1.25, -0.5], [3.75, 0.0]], dtype=torch.float32),
            "t_f64": torch.tensor([math.pi, -math.e], dtype=torch.float64),
            "t_bf16": torch.tensor([1.0, -2.5, 0.125, 65504.0], dtype=torch.bfloat16),
            "t_scalar": torch.tensor(7, dtype=torch.int64),
            "t_empty_bf16": torch.empty(0, 3, dtype=torch.bfloat16),
        },
        {
            "nested_list": [torch.tensor([1, 2], dtype=torch.int32), None, "tag", 3.25],
            # 2-tuple whose element 0 is a tensor MUST NOT trip string tag checks!
            "tensor_pair": (torch.tensor([1.0, 2.0]), torch.tensor([False, True])),
            "raw_np": raw_np,
        },
        {"geo_sub": (12, {"bf": torch.tensor([[0.5, -1.0]], dtype=torch.bfloat16)})},
    )

    packed = tr_mod._to_np_tree(payload)
    blob = pickle.dumps(packed, protocol=pickle.HIGHEST_PROTOCOL)
    # Zero PyTorch tensor/storage/DupFd pickle reducers in serialized IPC stream!
    assert b"torch" not in blob
    assert b"rebuild_tensor" not in blob
    assert b"resource_sharer" not in blob

    unpacked = tr_mod._unpack_microbatch_ipc(pickle.loads(blob))
    ch_out, rows_out, phys_out, geo_out = unpacked
    assert ch_out == "nu14_Ar40"
    for key, ref_t in payload[1].items():
        got_t = rows_out[key]
        assert torch.is_tensor(got_t), f"Expected torch.Tensor for {key}"
        assert got_t.dtype == ref_t.dtype, f"Dtype mismatch for {key}: {got_t.dtype} != {ref_t.dtype}"
        assert got_t.shape == ref_t.shape, f"Shape mismatch for {key}: {got_t.shape} != {ref_t.shape}"
        assert torch.equal(got_t, ref_t), f"Value mismatch for {key}"

    assert torch.equal(phys_out["nested_list"][0], payload[2]["nested_list"][0])
    assert phys_out["nested_list"][1:] == [None, "tag", 3.25]
    assert isinstance(phys_out["tensor_pair"], tuple) and len(phys_out["tensor_pair"]) == 2
    assert torch.equal(phys_out["tensor_pair"][0], payload[2]["tensor_pair"][0])
    assert torch.equal(phys_out["tensor_pair"][1], payload[2]["tensor_pair"][1])
    assert isinstance(phys_out["raw_np"], np.ndarray) and np.array_equal(phys_out["raw_np"], raw_np)
    assert geo_out["geo_sub"][0] == 12
    assert geo_out["geo_sub"][1]["bf"].dtype == torch.bfloat16
    assert torch.equal(geo_out["geo_sub"][1]["bf"], payload[3]["geo_sub"][1]["bf"])

    # End-to-end _prepare_microbatch_ipc wrapper delegates to _prepare_microbatch_worker cleanly
    import nutmeg.m2.training.prefetch as pref_mod

    monkeypatch.setattr(pref_mod, "_prepare_microbatch_worker", lambda *a: payload)
    ipc_out = tr_mod._prepare_microbatch_ipc("nu14_Ar40", "dummy.pt", 0, 4, 1)
    rt = tr_mod._unpack_microbatch_ipc(pickle.loads(pickle.dumps(ipc_out)))
    assert torch.equal(rt[1]["t_bf16"], payload[1]["t_bf16"])


def test_vectorized_channel_rate_manager_exact_parity_and_cache(cpu_m2_env):
    """Verify vectorized ChannelRateManager (cached static B_perp + batched grid/grid_cc/integral groups)
    matches the exact per-world serial reference to < 1e-13 in both loss value and parameter gradients,
    caches B_perp with zero recomputation on subsequent steps, preserves strict has_abs_rate=False
    zero-grad masking and s_head detaching on integral worlds, and handles rate_knots=1 (n_shape=0).
    """
    from nutmeg.m2.composition import ChannelRateManager, _huber_mse

    ucat, _ = cpu_m2_env
    reg = {
        "e_lo": 0.11,
        "e_hi": 9.0,
        "worlds": [
            # w=0,1: grid sharing grid A; w=2: grid_cc sharing grid A
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GENIE",
                "release": "3.2.0",
                "tune": "G18_10a",
                "s_mode": "grid",
                "has_abs_rate": True,
                "s_term": {
                    "mode": "grid",
                    "grid": {
                        "E": [0.25, 0.5, 1.0, 2.0, 4.0],
                        "Delta": [0.25, 0.25, 0.5, 1.0, 2.0],
                        "log_sigma_grid_1e38": [1.5, 2.5, 3.4, 4.2, 4.9],
                    },
                },
            },
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "NEUT",
                "release": "5.6.2",
                "tune": "default",
                "s_mode": "grid",
                "has_abs_rate": True,
                "s_term": {
                    "mode": "grid",
                    "grid": {
                        "E": [0.25, 0.5, 1.0, 2.0, 4.0],
                        "Delta": [0.25, 0.25, 0.5, 1.0, 2.0],
                        "log_sigma_grid_1e38": [1.4, 2.4, 3.3, 4.1, 4.8],
                    },
                },
            },
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GiBUU",
                "release": "2025",
                "tune": "default",
                "s_mode": "grid_cc",
                "has_abs_rate": True,
                "s_term": {
                    "mode": "grid_cc",
                    "grid": {
                        "E": [0.25, 0.5, 1.0, 2.0, 4.0],
                        "Delta": [0.25, 0.25, 0.5, 1.0, 2.0],
                        "log_sigma_grid_1e38": [1.1, 2.1, 3.0, 3.8, 4.5],
                    },
                },
            },
            # w=3: grid with a distinct energy grid B
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "NuWro",
                "release": "21.09",
                "tune": "default",
                "s_mode": "grid",
                "has_abs_rate": True,
                "s_term": {
                    "mode": "grid",
                    "grid": {
                        "E": [0.3, 1.5, 6.0],
                        "Delta": [0.5, 1.5, 3.0],
                        "log_sigma_grid_1e38": [1.8, 3.7, 5.2],
                    },
                },
            },
            # w=4,5: integral on [0.11, 9.0) sharing quadrature support
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GENIE",
                "release": "3.4.0",
                "tune": "AR23",
                "s_mode": "stock",
                "has_abs_rate": True,
                "rate_total_1e38": 115.0,
                "e_lo": 0.11,
                "e_hi": 9.0,
            },
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GENIE",
                "release": "3.4.0",
                "tune": "SuSAv2",
                "s_mode": "stock",
                "has_abs_rate": True,
                "rate_total_1e38": 128.0,
                "e_lo": 0.11,
                "e_hi": 9.0,
            },
            # w=6: legacy integral on [0.20, 9.0) with distinct per-world e_lo_w
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GENIE",
                "release": "3.4.0",
                "tune": "tuneA",
                "s_mode": "stock",
                "has_abs_rate": True,
                "rate_total_1e38": 122.0,
                "e_lo": 0.20,
                "e_hi": 9.0,
            },
            # w=7: normalized flux_tilt (has_abs_rate=False -> MUST get exact 0.0 gradient!)
            {
                "channel": "nu14_Ar40",
                "target": ARGON,
                "name": "GENIE",
                "release": "3.0.6",
                "tune": "NORM_ONLY",
                "s_mode": "flux_tilt",
                "has_abs_rate": False,
            },
        ],
    }

    zmap = _TestZMap(n_worlds=8, zdim=16, ndial=4, seed=101)
    c = make_multichan_composition(
        ucat, zmap, channels=["nu14_Ar40"], device="cpu", seed=31, small=True, rate_head=True, rate_knots=5, e_lo=0.11, e_hi=9.0
    )
    # Populate non-zero rate_head & s_head weights so all gradient paths (rate_head, s_head, zmap) are non-trivial
    with torch.no_grad():
        torch.manual_seed(55)
        c.rate_head.net[2].weight.normal_(0.0, 0.1)
        c.rate_head.net[2].bias.normal_(0.0, 0.05)
        c.s_head.weight.normal_(0.0, 0.1)
        c.s_head.bias.normal_(0.0, 0.05)

    # Promote model to float64 to isolate mathematical parity free of FP32 BLAS sgemm-vs-sgemv noise
    c_f64 = c.double()
    zmap_f64 = zmap.double()
    c_f64.__dict__["_zp_map"] = zmap_f64

    rate_mgr = ChannelRateManager(reg, device="cpu", e_lo=0.11, e_hi=9.0)
    rows = {
        "zp_world": torch.tensor([0, 0, 1, 2, 2, 2, 3, 4, 4, 5, 6, 7, 7, 7], dtype=torch.long),
        "zp_w": torch.linspace(0.7, 1.35, 14, dtype=torch.float64),
        "zp_smode": torch.tensor([4, 4, 4, 5, 5, 5, 4, 1, 1, 1, 1, 3, 3, 3], dtype=torch.long),
        "zp_dial": torch.zeros(14, 1, 4, dtype=torch.float64),
    }
    lpc_map = {2: torch.tensor([-0.35, -0.30, -0.28, -0.25, -0.22], dtype=torch.float64)}

    def _serial_reference(c_m, rm, rows_in, lpc_in):
        zw = rows_in["zp_world"]
        w_row = rows_in["zp_w"]
        elig = rm.has_abs_rate_tbl[zw]
        counts = torch.zeros(rm.n_worlds, dtype=torch.long).scatter_add_(0, zw, elig.long()).tolist()
        w_sums = torch.zeros(rm.n_worlds, dtype=torch.float64).scatter_add_(0, zw, torch.where(elig, w_row, torch.zeros_like(w_row)))
        u_list = [wi for wi, n_w in enumerate(counts) if n_w > 0 and wi in rm.specs]
        h1_all = c_m.prefix_h1("nu14_Ar40", torch.tensor(u_list, dtype=torch.long))
        terms, ell_vals, n_ws = [], [], []
        for idx_u, wi in enumerate(u_list):
            sp = rm.specs[wi]
            h1_i = h1_all[idx_u : idx_u + 1]
            _, th = c_m.rate_head(h1_i)
            sm = rm.smooth_weight * c_m.rate_head.smoothness_penalty(th[0])
            if sp["kind"] in ("grid", "grid_cc"):
                ls, _ = c_m._log_sigma_from_h1("nu14_Ar40", h1_i, sp["e_grid"][None, :])
                ls1 = ls[0] + (lpc_in[wi] if sp["kind"] == "grid_cc" else 0.0)
                ell = (sp["weights"] * _huber_mse(ls1 - sp["log_sigma_grid"], rm.huber_delta)).sum() + sm
            else:
                ls, _ = c_m._log_sigma_from_h1("nu14_Ar40", h1_i, sp["e_quad"][None, :], detach_s_head=True)
                l_int = torch.logsumexp(ls[0] + sp["log_w_quad"], dim=0)
                ell = _huber_mse(l_int - sp["log_rate_total"], rm.huber_delta) + sm + rm.integral_shape_l2 * th[0].pow(2).sum()
            terms.append((w_sums[wi] * ell) / 64.0)
            ell_vals.append(float(ell.detach().item()))
            n_ws.append(counts[wi])
        raw_sum = sum(v * n_w for v, n_w in zip(ell_vals, n_ws))
        return torch.stack(terms).sum(), raw_sum, sum(n_ws)

    # 1. Serial reference pass
    c_f64.zero_grad(set_to_none=True)
    zmap_f64.zero_grad(set_to_none=True)
    loss_ref, raw_ref, n_ref = _serial_reference(c_f64, rate_mgr, rows, lpc_map)
    loss_ref.backward()
    g_rh_ref = [p.grad.detach().clone() for p in c_f64.rate_head.parameters()]
    g_sh_ref = c_f64.s_head.weight.grad.detach().clone()
    g_z_ref = zmap_f64.e_name.weight.grad.detach().clone()

    # 2. Vectorized pass 1 (populates B_perp cache: exactly 4 unique grids/supports, not 7!)
    b_perp_calls = 0
    orig_eval_bp = c_f64.rate_head.eval_b_perp

    def _spy_bp(e_t):
        nonlocal b_perp_calls
        b_perp_calls += 1
        return orig_eval_bp(e_t)

    c_f64.zero_grad(set_to_none=True)
    zmap_f64.zero_grad(set_to_none=True)
    with patch.object(c_f64.rate_head, "eval_b_perp", side_effect=_spy_bp):
        loss_vec, st_vec = rate_mgr.loss_and_stats(
            c_f64, "nu14_Ar40", rows, lpc_map=lpc_map, step=400, pcc_warmup=300, global_batch=64, want_stats=True
        )
        loss_vec.backward()
        g_rh_vec = [p.grad.detach().clone() for p in c_f64.rate_head.parameters()]
        g_sh_vec = c_f64.s_head.weight.grad.detach().clone()
        g_z_vec = zmap_f64.e_name.weight.grad.detach().clone()
        assert b_perp_calls == 4  # grid A, grid B, quad [0.11, 9.0), quad [0.20, 9.0)

        # Pass 2: 100% cache hit -> ZERO eval_b_perp calls!
        loss_vec2, st_vec2 = rate_mgr.loss_and_stats(
            c_f64, "nu14_Ar40", rows, lpc_map=lpc_map, step=401, pcc_warmup=300, global_batch=64, want_stats=False
        )
        assert b_perp_calls == 4
        assert abs(float(loss_vec2.item()) - float(loss_vec.item())) == 0.0
        assert st_vec2["n_rows"] == n_ref

    # Exact < 1e-13 parity on loss, stats, rate_head grads, s_head grads, and zmap grads!
    assert abs(float(loss_vec.item()) - float(loss_ref.item())) < 1e-13
    assert abs(st_vec["loss_sum"] - raw_ref) < 1e-13
    assert st_vec["n_rows"] == n_ref == 11
    for gv, gr in zip(g_rh_vec, g_rh_ref):
        assert torch.allclose(gv, gr, atol=1e-13, rtol=1e-13)
    assert torch.allclose(g_sh_vec, g_sh_ref, atol=1e-13, rtol=1e-13)
    assert torch.allclose(g_z_vec, g_z_ref, atol=1e-13, rtol=1e-13)
    # Strict has_abs_rate=False zero-grad masking on w=7!
    assert float(g_z_vec[7].abs().max().item()) == 0.0
    assert all(float(g_z_vec[w_i].abs().max().item()) > 0.0 for w_i in range(7))

    # 3. Verify integral-only batch detaches s_head completely (exact 0.0 grad on s_head)
    c_f64.zero_grad(set_to_none=True)
    rows_int_only = {
        "zp_world": torch.tensor([4, 5, 6, 7], dtype=torch.long),
        "zp_w": torch.ones(4, dtype=torch.float64),
        "zp_smode": torch.tensor([1, 1, 1, 3], dtype=torch.long),
        "zp_dial": torch.zeros(4, 1, 4, dtype=torch.float64),
    }
    l_int_only, st_int = rate_mgr.loss_and_stats(c_f64, "nu14_Ar40", rows_int_only, global_batch=64, want_stats=True)
    l_int_only.backward()
    assert st_int["n_rows"] == 3
    assert c_f64.s_head.weight.grad is None

    # 4. Verify pure has_abs_rate=False batch returns exact 0.0 with zero autograd graph
    rows_norm_only = {
        "zp_world": torch.tensor([7, 7], dtype=torch.long),
        "zp_w": torch.ones(2, dtype=torch.float64),
        "zp_smode": torch.tensor([3, 3], dtype=torch.long),
        "zp_dial": torch.zeros(2, 1, 4, dtype=torch.float64),
    }
    l_norm, st_norm = rate_mgr.loss_and_stats(c_f64, "nu14_Ar40", rows_norm_only, global_batch=64, want_stats=True)
    assert float(l_norm.item()) == 0.0 and st_norm["n_rows"] == 0 and not l_norm.requires_grad

    # 5. Verify rate_knots=1 (n_shape=0) batched M_grp > 1 broadcasting works cleanly
    c_k1 = make_multichan_composition(
        ucat, _TestZMap(n_worlds=8, zdim=16, ndial=4, seed=101),
        channels=["nu14_Ar40"], device="cpu", seed=31, small=True, rate_head=True, rate_knots=1, e_lo=0.11, e_hi=9.0
    )
    rows_f32 = dict(rows, zp_dial=torch.zeros(14, 1, 4, dtype=torch.float32))
    l_k1, st_k1 = rate_mgr.loss_and_stats(
        c_k1, "nu14_Ar40", rows_f32, lpc_map=lpc_map, step=400, pcc_warmup=300, global_batch=64, want_stats=True
    )
    assert math.isfinite(float(l_k1.item())) and st_k1["n_rows"] == 11
    l_k1.backward()


# ===========================================================================


# Promoted from private/tests/test_high_e_nextleg.py


# ===========================================================================


def _synthetic_numu_ar40_log_sigma(e_gev: np.ndarray) -> np.ndarray:
    """Smooth, physically realistic nu_mu-Ar40 log(sigma_tot / 1e-38 cm^2) across [0.11, 30.0] GeV.

    Combines threshold suppression near 0.11-0.35 GeV, QE/2p2h/Delta(1232) curvature across
    0.5-2.5 GeV, and a smooth DIS linear-in-E plateau (sigma/E ~ 0.68) across 3.0-30.0 GeV.
    """
    e = np.asarray(e_gev, dtype=np.float64)
    sig_over_e = (
        0.04
        + 0.64 / (1.0 + np.exp(-(np.log(e) - math.log(0.26)) / 0.32))
        + 0.28 * np.exp(-0.5 * ((np.log(e) - math.log(0.85)) / 0.45) ** 2)
        + 0.12 * np.exp(-0.5 * ((np.log(e) - math.log(1.65)) / 0.35) ** 2)
    )
    return np.log(40.0 * e * sig_over_e)


def test_rate_head_k7_vs_k5_across_011_to_30gev():
    """Verify RateHeadM2(rate_knots=7) preserves exact B-spline orthonormality and sharply beats K=5 on [0.11, 30.0] GeV."""
    rh7 = RateHeadM2(d=64, rate_knots=7, e_lo=0.11, e_hi=30.0)
    rh5 = RateHeadM2(d=64, rate_knots=5, e_lo=0.11, e_hi=30.0)
    assert rh7.rate_knots == 7 and rh7.n_shape == 6
    assert rh5.rate_knots == 5 and rh5.n_shape == 4

    # 1. Exact continuous zero-mean & L2 orthonormality across all 4 cubic knot spans of K=7 in log E
    gx, gw = np.polynomial.legendre.leggauss(32)
    le_lo, le_hi = math.log(0.11), math.log(30.0)
    breaks = np.linspace(le_lo, le_hi, 5, dtype=np.float64)
    le_pts = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(breaks[:-1], breaks[1:])])
    dle_w = np.concatenate([0.5 * (b - a) * gw for a, b in zip(breaks[:-1], breaks[1:])])
    b_perp7 = rh7.eval_b_perp(torch.tensor(np.exp(le_pts), dtype=torch.float64)).numpy()
    assert np.max(np.abs(dle_w @ b_perp7)) < 1e-13
    gram7 = (b_perp7 * dle_w[:, None]).T @ b_perp7 / (le_hi - le_lo)
    assert np.max(np.abs(gram7 - np.eye(6))) < 1e-13

    # Monotone roughness ordering across all 6 modes
    rough7 = [float(rh7.smoothness_penalty(torch.eye(6, dtype=torch.float64)[j]).item()) for j in range(6)]
    assert rough7[0] < 1e-6 and rough7 == sorted(rough7)

    # 2. Direct approximation comparison: sharp curvature across 0.11-3.0 GeV + smooth 3.0-30.0 GeV span
    e_eval = np.exp(np.linspace(math.log(0.11), math.log(30.0), 400, dtype=np.float64))
    y_true = _synthetic_numu_ar40_log_sigma(e_eval)
    # Subtract linear-in-E baseline (analogous to log(2*M_T*p_C(s)) carrying the coarse scale)
    baseline = np.log(40.0 * e_eval)
    residual = y_true - baseline
    e_t = torch.tensor(e_eval, dtype=torch.float64)

    def _fit_metrics(rh: RateHeadM2) -> tuple[float, float, float, float]:
        phi = np.column_stack([np.ones_like(e_eval), rh.eval_b_perp(e_t).numpy()])
        coef, *_ = np.linalg.lstsq(phi, residual, rcond=None)
        pred = phi @ coef
        err = pred - residual
        low_m = e_eval <= 3.0
        hi_m = e_eval >= 3.0
        return (
            float(np.sqrt(np.mean(err ** 2))),
            float(np.sqrt(np.mean(err[low_m] ** 2))),
            float(np.sqrt(np.mean(err[hi_m] ** 2))),
            float(np.max(np.abs(err))),
        )

    rms5_all, rms5_low, rms5_hi, max5 = _fit_metrics(rh5)
    rms7_all, rms7_low, rms7_hi, max7 = _fit_metrics(rh7)
    # K=7 achieves >2.4x tighter RMS across both [0.11, 3.0] and [3.0, 30.0] GeV and >4x lower peak error!
    assert rms7_all < 0.45 * rms5_all, f"Expected K=7 ({rms7_all:.4f}) << K=5 ({rms5_all:.4f})"
    assert rms7_low < 0.45 * rms5_low, f"Expected K=7 low-E ({rms7_low:.4f}) << K=5 ({rms5_low:.4f})"
    assert rms7_hi < 0.50 * rms5_hi and rms7_hi < 0.025, f"Expected smooth 3-30 GeV K=7 ({rms7_hi:.4f}) << K=5 ({rms5_hi:.4f})"
    assert max7 < 0.25 * max5, f"Expected K=7 max err ({max7:.4f}) << K=5 ({max5:.4f})"

    # 3. Verify gradient-based training of RateHeadM2(K=7) converges cleanly on [0.11, 30.0] GeV
    torch.manual_seed(42)
    h1_fixed = torch.randn(1, 64, dtype=torch.float32)
    opt = torch.optim.Adam(rh7.parameters(), lr=3e-2)
    res_t = torch.tensor(residual, dtype=torch.float64)
    for _ in range(180):
        opt.zero_grad()
        pred_d = rh7.delta_log_sigma(h1_fixed, e_t.unsqueeze(0))[0]
        _, th_sh = rh7(h1_fixed)
        loss = (pred_d - res_t).pow(2).mean() + 1e-4 * rh7.smoothness_penalty(th_sh[0])
        loss.backward()
        opt.step()
    with torch.no_grad():
        pred_final = rh7.delta_log_sigma(h1_fixed, e_t.unsqueeze(0))[0].numpy()
    fit_rms_all = float(np.sqrt(np.mean((pred_final - residual) ** 2)))
    fit_rms_hi = float(np.sqrt(np.mean((pred_final[e_eval >= 3.0] - residual[e_eval >= 3.0]) ** 2)))
    assert fit_rms_all < 0.03 and fit_rms_hi < 0.025


def test_rate_head_k5_vs_k7_vs_k8_across_011_to_50gev():
    """Benchmark RateHeadM2 K=5 vs K=7 vs K=8 on [0.11, 50.0] GeV and verify K=8 low-E advantage + K=5->K=8 projection."""
    rh5 = RateHeadM2(d=64, rate_knots=5, e_lo=0.11, e_hi=50.0)
    rh7 = RateHeadM2(d=64, rate_knots=7, e_lo=0.11, e_hi=50.0)
    rh8 = RateHeadM2(d=64, rate_knots=8, e_lo=0.11, e_hi=50.0)
    assert rh8.rate_knots == 8 and rh8.n_shape == 7

    # 1. Exact continuous zero-mean & L2 orthonormality across all 5 cubic knot spans of K=8 in log E
    gx, gw = np.polynomial.legendre.leggauss(32)
    le_lo, le_hi = math.log(0.11), math.log(50.0)
    breaks = np.linspace(le_lo, le_hi, 6, dtype=np.float64)
    le_pts = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(breaks[:-1], breaks[1:])])
    dle_w = np.concatenate([0.5 * (b - a) * gw for a, b in zip(breaks[:-1], breaks[1:])])
    b_perp8 = rh8.eval_b_perp(torch.tensor(np.exp(le_pts), dtype=torch.float64)).numpy()
    assert np.max(np.abs(dle_w @ b_perp8)) < 1e-13
    gram8 = (b_perp8 * dle_w[:, None]).T @ b_perp8 / (le_hi - le_lo)
    assert np.max(np.abs(gram8 - np.eye(7))) < 1e-13
    rough8 = [float(rh8.smoothness_penalty(torch.eye(7, dtype=torch.float64)[j]).item()) for j in range(7)]
    assert rough8[0] < 1e-6 and rough8 == sorted(rough8)

    # 2. Direct approximation benchmark across [0.11, 50.0] GeV (2.66 decades)
    e_eval = np.exp(np.linspace(math.log(0.11), math.log(50.0), 600, dtype=np.float64))
    residual = _synthetic_numu_ar40_log_sigma(e_eval) - np.log(40.0 * e_eval)
    e_t = torch.tensor(e_eval, dtype=torch.float64)

    def _fit_metrics(rh: RateHeadM2) -> tuple[float, float, float, float]:
        phi = np.column_stack([np.ones_like(e_eval), rh.eval_b_perp(e_t).numpy()])
        coef, *_ = np.linalg.lstsq(phi, residual, rcond=None)
        err = phi @ coef - residual
        return (
            float(np.sqrt(np.mean(err ** 2))),
            float(np.sqrt(np.mean(err[e_eval <= 3.0] ** 2))),
            float(np.sqrt(np.mean(err[e_eval >= 3.0] ** 2))),
            float(np.max(np.abs(err))),
        )

    rms5_all, rms5_low, rms5_hi, max5 = _fit_metrics(rh5)
    rms7_all, rms7_low, rms7_hi, max7 = _fit_metrics(rh7)
    rms8_all, rms8_low, rms8_hi, max8 = _fit_metrics(rh8)

    # Both K=7 and K=8 crush K=5 across [0.11, 50.0] GeV (>2.8x RMS, >6x peak error)
    assert rms7_all < 0.38 * rms5_all and max7 < 0.18 * max5
    assert rms8_all < 0.32 * rms5_all and max8 < 0.16 * max5
    assert rms7_hi < 0.020 and rms8_hi < 0.020
    # K=8 places internal knots at 0.37 & 1.27 GeV, cutting sharp [0.11, 3.0] GeV low-E RMS >=20% below K=7!
    assert rms8_all < 0.90 * rms7_all, f"Expected K=8 ({rms8_all:.4f}) < K=7 ({rms7_all:.4f}) on [0.11, 50]"
    assert rms8_low < 0.80 * rms7_low, f"Expected K=8 low-E ({rms8_low:.4f}) << K=7 ({rms7_low:.4f})"
    assert max8 < max7

    # 3. Cross-domain warm-start Galerkin projection: K=5 [0.11, 9.0] -> K=8 [0.11, 50.0]
    rh5_src = RateHeadM2(d=32, rate_knots=5, e_lo=0.11, e_hi=9.0)
    with torch.no_grad():
        torch.manual_seed(99)
        rh5_src.net[0].weight.normal_(0.0, 0.10)
        rh5_src.net[2].weight.normal_(0.0, 0.05)
        rh5_src.net[2].bias.copy_(torch.tensor([3.4, 0.18, -0.09, 0.04, -0.02]))
    rh8_dst = RateHeadM2(d=32, rate_knots=8, e_lo=0.11, e_hi=50.0)
    proj_sd = project_rate_head_knots_state_dict(
        rh5_src.state_dict(), rh8_dst, prefix="", src_e_lo=0.11, src_e_hi=9.0, tail_roughness_reg=1e-2
    )
    rh8_dst.load_state_dict(proj_sd, strict=True)
    torch.manual_seed(7)
    h1 = torch.randn(4, 32)
    e_ov = torch.exp(torch.linspace(math.log(0.11), math.log(9.0), 128, dtype=torch.float64))
    d5 = rh5_src.delta_log_sigma(h1, e_ov.unsqueeze(0))
    d8 = rh8_dst.delta_log_sigma(h1, e_ov.unsqueeze(0))
    assert float((d8 - d5).pow(2).mean().sqrt().item()) < 0.025
    e_tail = torch.exp(torch.linspace(math.log(9.0), math.log(50.0), 64, dtype=torch.float64))
    d8_tail = rh8_dst.delta_log_sigma(h1, e_tail.unsqueeze(0))
    # Smooth linear/natural continuation over [9.0, 50.0] GeV (no cubic boundary blow-up!)
    assert torch.isfinite(d8_tail).all() and float((d8_tail - d5[:, -1:]).abs().max().item()) < 4.5


def test_backward_compatible_k5_checkpoint_loading_and_k7_projection(cpu_m2_env):
    """Verify K=5 strict load, pre-rate->K=7 zero-offset load, and exact Galerkin K=5->K=7 warm-start projection."""
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4)

    # Build a trained-looking K=5 model on [0.11, 9.0) GeV
    c_k5 = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=11, small=True, rate_head=True, rate_knots=5, e_lo=0.11, e_hi=9.0
    )
    with torch.no_grad():
        torch.manual_seed(321)
        c_k5.s_head.weight.normal_(0.0, 0.08)
        c_k5.rate_head.net[0].weight.normal_(0.0, 0.10)
        c_k5.rate_head.net[2].weight.normal_(0.0, 0.05)
        c_k5.rate_head.net[2].bias.copy_(torch.tensor([3.4, 0.18, -0.09, 0.04, -0.02]))
    sd_k5 = {k: v.clone() for k, v in c_k5.state_dict().items()}

    # (a) K=5 -> K=5 strict load is bitwise exact
    c_k5_reload = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=99, small=True, rate_head=True, rate_knots=5, e_lo=0.11, e_hi=9.0
    )
    load_multichan_c_state_dict(c_k5_reload, sd_k5)
    for k, v in sd_k5.items():
        assert torch.equal(c_k5_reload.state_dict()[k], v)

    # (b) Pre-rate-head checkpoint -> K=7 model loads strictly with zero-offset init
    sd_pre_rate = {k: v for k, v in sd_k5.items() if not k.startswith("rate_head.")}
    c_k7 = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=55, small=True, rate_head=True, rate_knots=7, e_lo=0.11, e_hi=9.0
    )
    incomp = load_multichan_c_state_dict(c_k7, sd_pre_rate)
    assert len(incomp.missing_keys) > 0 and all(k.startswith("rate_head.") for k in incomp.missing_keys)
    assert torch.equal(c_k7.s_head.weight, c_k5.s_head.weight)
    assert torch.all(c_k7.rate_head.net[2].weight == 0.0) and torch.all(c_k7.rate_head.net[2].bias == 0.0)

    # (c) K=5 -> K=7 WITHOUT projection flag raises strict RuntimeError (no silent shape mismatch!)
    with pytest.raises(RuntimeError):
        load_multichan_c_state_dict(c_k7, sd_k5, allow_rate_knots_projection=False)

    # (d) K=5 -> K=7 WITH explicit Galerkin projection preserves log_sigma_tot(E) across [0.11, 9.0) AND preserves all non-rate weights!
    load_multichan_c_state_dict(c_k7, sd_k5, allow_rate_knots_projection=True, src_rate_e_lo=0.11, src_rate_e_hi=9.0)
    assert torch.equal(c_k7.s_head.weight, c_k5.s_head.weight)
    e_probe = torch.exp(torch.linspace(math.log(0.11), math.log(9.0), 128, dtype=torch.float64))
    for wi in (0, 1, 2):
        ls5, _ = c_k5.predict_log_sigma_tot("nu14_Ar40", e_probe, wi)
        ls7, _ = c_k7.predict_log_sigma_tot("nu14_Ar40", e_probe, wi)
        max_diff = float((ls7 - ls5).abs().max().item())
        assert max_diff < 5e-3, f"K=5->K=7 Galerkin projection drifted by {max_diff:.5f} on world {wi}"

    # (e) Cross-domain projection: K=5 on [0.11, 9.0] -> K=7 on [0.11, 30.0] matches over [0.11, 9.0] overlap
    #     AND extrapolates smoothly over (9.0, 30.0] with no boundary blow-up!
    rh7_30 = RateHeadM2(d=c_k5.rate_head.d, rate_knots=7, e_lo=0.11, e_hi=30.0)
    proj_sd = project_rate_head_knots_state_dict(
        c_k5.rate_head.state_dict(), rh7_30, prefix="", src_e_lo=0.11, src_e_hi=9.0
    )
    rh7_30.load_state_dict(proj_sd, strict=True)
    h1_test = c_k5.prefix_h1("nu14_Ar40", torch.tensor([0, 1, 2]))
    d5 = c_k5.rate_head.delta_log_sigma(h1_test, e_probe.unsqueeze(0))
    d7 = rh7_30.delta_log_sigma(h1_test, e_probe.unsqueeze(0))
    rms_ov = float((d7 - d5).pow(2).mean().sqrt().item())
    max_ov = float((d7 - d5).abs().max().item())
    assert rms_ov < 0.025 and max_ov < 0.06, f"Cross-domain overlap drift: rms={rms_ov:.4f}, max={max_ov:.4f}"
    e_tail = torch.exp(torch.linspace(math.log(9.0), math.log(30.0), 64, dtype=torch.float64))
    d7_tail = rh7_30.delta_log_sigma(h1_test, e_tail.unsqueeze(0))
    # Smooth natural continuation: tail stays bounded near the 9.0 GeV value (no blow-up!)
    assert float((d7_tail - d5[:, -1:]).abs().max().item()) < 3.5


def test_legacy_e_hi_w_8gev_cap_bit_identical_default_and_high_e_supplements(tmp_path: Path, cpu_m2_env):
    """Verify default stream_a_v2 is bit-identical when cap is off, legacy_e_hi_cap=8.0 caps ONLY legacy GENIE banks,
    and high-E supplement banks ingest cleanly with shared (name, release, tune) labels."""
    genie_ar = tmp_path / "genie_ar"
    genie_c = tmp_path / "genie_c"
    ar_recoil = "h5_shards_1M_v2_coherent_recoil_fix_20260724"
    _write_dummy_flat_h5(genie_ar / "G18_10a_02_11a/lane" / ar_recoil / "train/s0.h5", 14, ARGON, 0.20, 9.0, 1.0e-8)
    _write_dummy_flat_h5(genie_ar / "G18_10a_no_res/lane" / ar_recoil / "train/s0.h5", 14, ARGON, 0.20, 9.0, 0.8e-8)
    _write_dummy_flat_h5(genie_c / "train/s0.h5", 14, CARBON, 0.20, 9.0, 0.3e-8)

    stream_a_ar = tmp_path / "ar40_stream_a"
    _write_dummy_flat_h5(stream_a_ar / "AR23_20i_00_000/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 0.11, 9.0, 1.1e-8)
    _write_dummy_flat_h5(stream_a_ar / "G21_11a_00_000/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 0.11, 9.0, 1.05e-8)

    common = dict(
        nuis_root=str(tmp_path / "empty_nuis"),
        genie_ar_root=str(genie_ar),
        genie_c_root=str(genie_c),
        dial_root=str(tmp_path / "no_dial"),
        dial_table=str(tmp_path / "no_dial.npz"),
        stream_a_ar40_root=str(stream_a_ar),
        stream_a_nuisance_root=str(tmp_path / "empty_unseen"),
        campaign_profile="stream_a_v2",
        channels=["nu14_Ar40", "nu14_C12"],
    )

    # 1. Default (legacy_e_hi_cap=None): bit-identical stream_a_v2 (no legacy_e_hi_cap key, e_hi_w=9.0)
    plan_default = make_multichan_plan(str(tmp_path / "plan_default.json"), **common)
    assert "legacy_e_hi_cap" not in plan_default
    by_def = {w["tag"]: w for w in plan_default["worlds"]}
    assert by_def["nu14_Ar40__tuneA"]["e_hi_w"] == DEFAULT_E_HI
    assert by_def["nu14_C12__tuneA"]["e_hi_w"] == DEFAULT_E_HI

    # 2. Explicit legacy_e_hi_cap=8.0 on [0.11, 9.0): caps legacy GENIE banks at 8.0, leaves AR23/SuSAv2 at 9.0!
    plan_cap = make_multichan_plan(str(tmp_path / "plan_cap.json"), legacy_e_hi_cap=LEGACY_GENIE_E_HI_CAP, **common)
    assert plan_cap["legacy_e_hi_cap"] == 8.0
    by_cap = {w["tag"]: w for w in plan_cap["worlds"]}
    for leg_tag in ("nu14_Ar40__tuneA", "nu14_Ar40__no_res", "nu14_C12__tuneA"):
        assert by_cap[leg_tag]["e_lo_w"] == 0.20
        assert by_cap[leg_tag]["e_hi_w"] == 8.0
        assert by_cap[leg_tag]["s_term"]["support"] == [0.20, 8.0]
        # Integrated rate over [0.20, 8.0) is strictly smaller than over [0.20, 9.0)
        assert by_cap[leg_tag]["rate_total_1e38"] < by_def[leg_tag]["rate_total_1e38"]
    assert by_cap["nu14_Ar40__ar23_20i"]["e_hi_w"] == 9.0
    assert by_cap["nu14_Ar40__g21_11a_susa"]["e_hi_w"] == 9.0

    # 3. Attempting e_hi=25.0 without allow_high_e_beyond_9_gev OR without legacy_e_hi_cap<=8.0 MUST fail!
    with pytest.raises(ValueError, match="9-10 GeV"):
        make_multichan_plan(str(tmp_path / "bad1.json"), e_hi=25.0, **common)
    with pytest.raises(ValueError, match="legacy_e_hi_cap"):
        make_multichan_plan(str(tmp_path / "bad2.json"), e_hi=25.0, allow_high_e_beyond_9_gev=True, **common)

    # 4. High-E supplement ingestion on [0.11, 25.0) GeV with legacy_e_hi_cap=8.0
    sup_root = tmp_path / "high_e_sup"
    _write_dummy_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_02_11a_8to10GeV_flat/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 8.0, 10.0, 4.0e-9)
    _write_dummy_flat_h5(sup_root / "p1_numu_Ar40_G18_10a_02_11a_10to25GeV_invE/h5_shards_1M_v2/train/s0.h5", 14, ARGON, 10.0, 25.0, 9.0e-9)
    _write_dummy_flat_h5(sup_root / "p2_numu_C12_AR23_20i_00_000_8to10GeV_flat/h5_shards_1M_v2/train/s0.h5", 14, CARBON, 8.0, 10.0, 1.2e-9)
    _write_dummy_flat_h5(sup_root / "p2_numu_C12_AR23_20i_00_000_10to25GeV_invE/h5_shards_1M_v2/train/s0.h5", 14, CARBON, 10.0, 25.0, 2.5e-9)

    plan_hi = make_multichan_plan(
        str(tmp_path / "plan_hi.json"),
        e_hi=25.0,
        legacy_e_hi_cap=8.0,
        high_e_supplement_root=str(sup_root),
        allow_high_e_beyond_9_gev=True,
        **common,
    )
    assert (plan_hi["e_lo"], plan_hi["e_hi"]) == (STREAM_A_E_LO, 25.0)
    by_hi = {w["tag"]: w for w in plan_hi["worlds"]}
    assert by_hi["nu14_Ar40__tuneA"]["e_hi_w"] == 8.0
    assert by_hi["nu14_Ar40__tuneA_highe_8to10"]["e_lo_w"] == 8.0
    assert by_hi["nu14_Ar40__tuneA_highe_8to10"]["e_hi_w"] == 10.0
    assert by_hi["nu14_Ar40__tuneA_highe_8to10"]["has_abs_rate"] is True
    assert by_hi["nu14_Ar40__tuneA_highe_invE"]["s_mode"] == "flux_tilt"
    assert by_hi["nu14_Ar40__tuneA_highe_invE"]["e_lo_w"] == 10.0
    assert by_hi["nu14_Ar40__tuneA_highe_invE"]["e_hi_w"] == 25.0
    assert by_hi["nu14_Ar40__tuneA_highe_invE"]["has_abs_rate"] is False
    # Shared (name, release, tune) label stitching between [0.2, 8.0), [8.0, 10.0), and [10.0, 25.0)!
    lbl_base = (by_hi["nu14_Ar40__tuneA"]["name"], by_hi["nu14_Ar40__tuneA"]["release"], by_hi["nu14_Ar40__tuneA"]["tune"])
    lbl_8_10 = (by_hi["nu14_Ar40__tuneA_highe_8to10"]["name"], by_hi["nu14_Ar40__tuneA_highe_8to10"]["release"], by_hi["nu14_Ar40__tuneA_highe_8to10"]["tune"])
    lbl_inv = (by_hi["nu14_Ar40__tuneA_highe_invE"]["name"], by_hi["nu14_Ar40__tuneA_highe_invE"]["release"], by_hi["nu14_Ar40__tuneA_highe_invE"]["tune"])
    assert lbl_base == lbl_8_10 == lbl_inv
    # Registry serializes cleanly for high-E plan
    reg_hi = make_registry_from_plan(plan_hi)
    assert reg_hi["e_hi"] == 25.0 and reg_hi["legacy_e_hi_cap"] == 8.0


def test_e_hi_w_8gev_two_sided_interval_mass_and_zero_above8_gradient_pull(cpu_m2_env):
    """Prove ChannelSTermsManager applies exact two-sided [0.20, 8.0) log_s_interval_mass with ZERO gradient pull above 8 GeV."""
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=2, zdim=16, ndial=4, seed=101)
    c = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=13, small=True, rate_head=True, e_lo=0.11, e_hi=9.0
    )
    with torch.no_grad():
        torch.manual_seed(77)
        nn.init.normal_(c.s_head.weight, 0.0, 0.05)

    reg = {
        "e_lo": 0.11,
        "e_hi": 9.0,
        "worlds": [
            {"tag": "legacy_cap8", "channel": "nu14_Ar40", "name": "GENIE", "release": "ours", "tune": "G18_10a", "share": 0.5, "s_term": {"mode": "stock", "support": [0.20, 8.0]}, "e_lo_w": 0.20, "e_hi_w": 8.0},
            {"tag": "full_011_9", "channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "AR23", "share": 0.5, "s_term": {"mode": "stock", "support": [0.11, 9.0]}, "e_lo_w": 0.11, "e_hi_w": 9.0},
        ],
    }
    sterms = ChannelSTermsManager(reg, device="cpu")
    assert set(sterms.trunc_worlds_by_channel["nu14_Ar40"].keys()) == {0}
    h1_batch = c.prefix_h1("nu14_Ar40", torch.tensor([0, 1], dtype=torch.long))
    lz_a = c.s_log_interval_mass(h1_batch, "nu14_Ar40", 0.20, 8.0)
    lz_q = sterms.s_log_interval_mass_quad(c, "nu14_Ar40", h1_batch, 0.20, 8.0)
    assert float((lz_a - lz_q).abs().max().item()) < 1e-12

    # Zero gradient pull on mass strictly above 8.0 GeV when training a [0.20, 8.0)-capped world
    u_a = (0.20 - 0.11) / (9.0 - 0.11)
    u_b = (8.00 - 0.11) / (9.0 - 0.11)
    logit_hi = torch.tensor(0.0, dtype=torch.float64, requires_grad=True)
    # Component 0 sits inside [0.5, 5.0] (y ~ 0.0); component 1 sits deep inside (8.5, 8.95) (y ~ +4.5, sigma=0.05)
    a_s = torch.stack([torch.tensor(0.0, dtype=torch.float64), logit_hi])[None, :]
    mu_s = torch.tensor([[0.0, 5.5]], dtype=torch.float64)
    ls_s = torch.tensor([[math.log(0.45), math.log(0.05)]], dtype=torch.float64)

    e_obs = torch.tensor([0.5, 1.2, 2.8, 4.5, 6.8], dtype=torch.float64)
    u_obs = (e_obs - 0.11) / (9.0 - 0.11)
    y_obs = torch.log(u_obs) - torch.log1p(-u_obs)
    z_obs = (y_obs[:, None] - mu_s) * torch.exp(-ls_s)
    lpk = -z_obs - ls_s - 2.0 * torch.nn.functional.softplus(-z_obs)
    lp_y = torch.logsumexp(torch.log_softmax(a_s, dim=-1) + lpk, dim=-1)
    nll_raw = -(lp_y - torch.log(u_obs) - torch.log1p(-u_obs) - math.log(9.0 - 0.11)).mean()
    log_z = log_s_interval_mass(a_s, mu_s, ls_s, u_a, u_b)[0]

    (grad_raw,) = torch.autograd.grad(nll_raw, logit_hi, retain_graph=True)
    assert float(grad_raw.item()) > 0.35
    (grad_cap8,) = torch.autograd.grad(nll_raw + log_z, logit_hi)
    assert abs(float(grad_cap8.item())) < 1e-10


def test_load_rate_campaign_spec_100gev_inv_e_power_law(tmp_path: Path):
    """Verify load_rate_campaign_spec & load_spline_xsec_table integrate a 100 GeV spline XML over [10, 50] GeV 1/E."""
    from nutmeg.data.rate_contract import _flux_values, load_rate_campaign_spec
    from nutmeg.data.rate_normalization import load_spline_xsec_table

    sp_dir = tmp_path / "splines_100gev"
    sp_dir.mkdir(parents=True, exist_ok=True)
    e_knots = np.geomspace(0.05, 100.0, 64)
    knot_xml = "\n".join(f"    <knot><E>{e:.6f}</E><xsec>{1e-10 * e:.6e}</xsec></knot>" for e in e_knots)
    xml_path = sp_dir / "gxspl_numu_Ar40_G18_10a_02_11a.xml"
    xml_path.write_text(
        '<?xml version="1.0"?>\n<genie_xsec_spline_list version="3.00" uselog="0">\n'
        '  <spline name="genie::Test/nu:14;tgt:1000180400;proc:Weak[CC],DIS;" nknots="64">\n'
        f"{knot_xml}\n  </spline>\n</genie_xsec_spline_list>\n",
        encoding="utf-8",
    )
    tbl = load_spline_xsec_table([xml_path], name_regexes=[r"nu:14;tgt:1000180400;"])
    assert tbl.energy_max == pytest.approx(100.0)

    spec_payload = {
        "schema_version": "1.0",
        "campaign": "high_e_10to50_invE",
        "max_final_particles": 120,
        "groups": [
            {
                "group_id": 0,
                "name": "numu_Ar40_10to50_invE",
                "projectile_pdg": 14,
                "target_pdg": 1000180400,
                "process_scope": "CC+NC",
                "absolute_calibrated": True,
                "absolute_normalization_mode": "integral_anchor",
                "absolute_normalization": {
                    "source": "spline_xml_absolute",
                    "spline_xml": [str(xml_path)],
                    "spline_name_regexes": [r"nu:14;tgt:1000180400;"],
                },
                "exposure_domain": {
                    "bounds": {"projectile_energy_GeV": [10.0, 50.0]},
                },
                "flux": {"kind": "power_law", "params": {"power": -1.0, "reference_GeV": 10.0}},
                "event_weight": {"kind": "genie_wght"},
            }
        ],
    }
    spec_path = tmp_path / "spec_50_e2e.json"
    spec_path.write_text(json.dumps(spec_payload), encoding="utf-8")
    loaded = load_rate_campaign_spec(spec_path)
    assert loaded.payload["max_final_particles"] == 120
    assert loaded.payload["groups"][0]["absolute_calibrated"] is True
    assert float(loaded.payload["normalization"][0]["integral_target"]) > 0.0
    e_test = np.linspace(10.0, 50.0, 16)
    fv = _flux_values(loaded.payload["groups"][0], e_test)
    assert np.allclose(fv / fv[0], e_test[0] / e_test, rtol=1e-12)


def test_calibrated_inv_e_flux_rate_bins_extraction_supervision_and_audit(tmp_path: Path, cpu_m2_env):
    """End-to-end test: calibrated 10-50 GeV 1/E H5 bank extracts exact flux_rate_bins, trains C.s_head + C.rate_head
    with zero leak on uncalibrated normalized flux_tilt banks, and audit_high_e_rate_coverage fails closed when missing."""
    import math

    import h5py

    from nutmeg.m2.builder import (
        _GEV2_TO_1E38,
        _extract_calibrated_flux_bank_rate,
        audit_high_e_rate_coverage,
        stamp_world_abs_rate_metadata,
    )
    from nutmeg.m2.composition import (
        ChannelRateManager,
        resolve_world_rate_spec,
    )

    ucat, _ = cpu_m2_env
    # Build synthetic calibrated 10-50 GeV 1/E H5 where true sigma(E) = 38.0 * E (exact linear DIS on Ar40!)
    # Under phi(E) = 10/E, phi(E)*sigma(E) = 380.0 (constant in E!), so events are UNIFORM in E in [10, 50]!
    c_dis = 38.0
    e_lo_b, e_hi_b = 10.0, 50.0
    exp_true = 10.0 * math.log(e_hi_b / e_lo_b)
    r_phi_1e38 = 10.0 * c_dis * (e_hi_b - e_lo_b)  # 15200.0
    it_gev2 = r_phi_1e38 / _GEV2_TO_1E38

    h5_cal = tmp_path / "cal_10to50_invE.h5"
    rng = np.random.default_rng(20261206)
    n_ev = 64000
    e_ev = rng.uniform(e_lo_b, e_hi_b, size=n_ev)
    with h5py.File(h5_cal, "w") as f:
        ng = f.create_group("rate").create_group("normalization")
        ng.create_dataset("absolute_calibrated", data=np.array([True]))
        ng.create_dataset("integral_target", data=np.array([it_gev2], dtype=np.float64))
        ng.create_dataset("exposure", data=np.array([exp_true], dtype=np.float64))
        ng.create_dataset(
            "source",
            data=np.array([b"spline_xml_absolute:test;energy_GeV=[10,50];flux=power_law:{'power': -1.0, 'reference_GeV': 10.0}"]),
        )
        tg = f.create_group("train")
        ip4 = np.zeros((n_ev, 2, 4), dtype=np.float32)
        ip4[:, 0, 0] = e_ev.astype(np.float32)
        ip4[:, 0, 3] = e_ev.astype(np.float32)
        tg.create_dataset("initial_p4", data=ip4)
        ipdg = np.tile(np.array([14, ARGON], dtype=np.int64), (n_ev, 1))
        tg.create_dataset("initial_pdg", data=ipdg)
        tg.create_group("rate").create_dataset("rate_event_weight", data=np.ones(n_ev, dtype=np.float64))

    ok, frb = _extract_calibrated_flux_bank_rate(
        str(h5_cal), 14, ARGON, e_lo=10.0, e_hi=50.0, n_bins=8, min_bin_weight=50.0
    )
    assert ok is True and frb is not None
    assert abs(frb["rate_total_1e38"] - r_phi_1e38) / r_phi_1e38 < 1e-6
    assert frb["flux_kind"] == "power_law" and frb["flux_power"] == -1.0 and frb["flux_reference_gev"] == 10.0
    assert len(frb["edges"]) == 9 and len(frb["log_int_target_1e38"]) == 8

    # Exposure mismatch MUST fail closed
    h5_bad = tmp_path / "bad_exp.h5"
    with h5py.File(h5_bad, "w") as f:
        ng = f.create_group("rate").create_group("normalization")
        ng.create_dataset("absolute_calibrated", data=np.array([True]))
        ng.create_dataset("integral_target", data=np.array([it_gev2], dtype=np.float64))
        ng.create_dataset("exposure", data=np.array([exp_true * 2.5], dtype=np.float64))
        ng.create_dataset(
            "source",
            data=np.array([b"spline_xml_absolute:test;flux=power_law:{'power': -1.0, 'reference_GeV': 10.0}"]),
        )
    ok_bad, frb_bad = _extract_calibrated_flux_bank_rate(str(h5_bad), 14, ARGON, e_lo=10.0, e_hi=50.0)
    assert ok_bad is False and frb_bad is None

    # Build 3-world registry: w0 = [0.2, 8.0) stock, w1 = [10, 50) calibrated flux_tilt, w2 = [0.2, 9.0) normalized flux_tilt
    w0 = dict(
        tag="ar40_base", channel="nu14_Ar40", projectile=14, target=ARGON,
        name="GENIE", release="r1", tune="T1", share=0.5,
        s_term=dict(mode="stock", support=[0.2, 8.0]),
        has_abs_rate=True, rate_total_1e38=c_dis * 0.5 * (8.0**2 - 0.2**2),
    )
    w1 = dict(
        tag="ar40_10_50_cal", channel="nu14_Ar40", projectile=14, target=ARGON,
        name="GENIE", release="r1", tune="T1", share=0.25,
        normalized_only=False,
        s_term=dict(mode="flux_tilt", flux=dict(support=[10.0, 50.0])),
        source=dict(glob=str(h5_cal), weight_col="rate/rate_event_weight"),
    )
    stamp_world_abs_rate_metadata(w1, inspect_h5=True, default_e_lo=0.11, default_e_hi=50.0)
    assert w1["has_abs_rate"] is True and "flux_rate_bins" in w1["s_term"]
    assert resolve_world_rate_spec(w1)["kind"] == "flux_calibrated_bins"

    w2 = dict(
        tag="ar40_norm_flux", channel="nu14_Ar40", projectile=14, target=ARGON,
        name="NEUT", release="r2", tune="T2", share=0.25,
        normalized_only=True,
        s_term=dict(mode="flux_tilt", flux=dict(support=[0.2, 9.0])),
        source=dict(glob=str(h5_cal), weight_col="rate/rate_event_weight"),
    )
    stamp_world_abs_rate_metadata(w2, inspect_h5=True, default_e_lo=0.11, default_e_hi=50.0)
    assert w2["has_abs_rate"] is False
    assert resolve_world_rate_spec(w2)["has_abs_rate"] is False

    reg = dict(e_lo=0.11, e_hi=50.0, allow_high_e_beyond_9_gev=True, worlds=[w0, w1, w2])
    cov_ok = audit_high_e_rate_coverage(reg, fail_if_missing=True)
    assert cov_ok["ok"] is True and cov_ok["n_high_e_abs_rate_worlds"] == 1

    # Missing high-E abs rate coverage MUST fail closed!
    w1_uncal = dict(w1, has_abs_rate=False, s_term=dict(mode="flux_tilt", flux=dict(support=[10.0, 50.0])))
    with pytest.raises(ValueError, match="High-E rate coverage audit FAILED"):
        audit_high_e_rate_coverage(dict(reg, worlds=[w0, w1_uncal, w2]), fail_if_missing=True)

    # ChannelRateManager: calibrated flux_tilt trains BOTH s_head + rate_head (with overdetermined w0 shape_l2=False),
    # while normalized flux_tilt (w2, smode=3) produces EXACT 0.0 loss and 0.0 gradient!
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=42)
    c = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=17, small=True,
        rate_head=True, rate_knots=8, e_lo=0.11, e_hi=50.0, allow_high_e_beyond_9_gev=True,
    )
    rm = ChannelRateManager(reg, device="cpu", e_lo=0.11, e_hi=50.0)
    assert rm.is_calibrated_flux_tbl.tolist() == [False, True, False]
    assert rm.specs[0]["use_shape_l2"] is False  # overdetermined via w1 sibling!

    # Normalized flux_tilt (w2, zp_smode=3) -> exact 0.0 loss & 0.0 grad!
    rows_norm = dict(zp_world=torch.tensor([2, 2, 2, 2]), zp_smode=torch.tensor([3, 3, 3, 3]))
    loss_n, st_n = rm.loss_and_stats(c, "nu14_Ar40", rows_norm)
    assert float(loss_n.item()) == 0.0 and st_n["n_rows"] == 0 and not loss_n.requires_grad

    # Calibrated flux_tilt (w1, zp_smode=3) -> positive loss & non-zero grad into rate_head ONLY
    # (detach_s_head=True keeps C.s_head strictly governed by event-level energy MLE across all energies!).
    c.zero_grad()
    rows_cal = dict(zp_world=torch.tensor([1, 1, 1, 1]), zp_smode=torch.tensor([3, 3, 3, 3]))
    loss_c, st_c = rm.loss_and_stats(c, "nu14_Ar40", rows_cal)
    assert float(loss_c.item()) > 0.0 and st_c["n_rows"] == 4
    loss_c.backward()
    rh_g = sum(float(p.grad.abs().sum().item()) for p in c.rate_head.parameters() if p.grad is not None)
    sh_g = sum(float(p.grad.abs().sum().item()) for p in c.s_head.parameters() if p.grad is not None)
    assert rh_g > 0.0 and sh_g == 0.0


# ===========================================================================


# Promoted from private/tests/test_m2_high_e_adaptation_plumbing.py


# ===========================================================================


def test_external_ch_flux_and_stage1_50gev(tmp_path: Path) -> None:
    t2k_dir = PUBLIC_REPO_ROOT / "data" / "experimental" / "t2k_nd280_cc0pi_stv_2018"
    min_dir = PUBLIC_REPO_ROOT / "data" / "experimental" / "minerva_le_cc0pi_ch"
    if t2k_dir.exists():
        fl9 = ExternalFluxSpectrum.load_t2k_2016(t2k_dir, e_min_support=0.11, e_max_support=MODEL_E_MAX_GEV)
        fl50 = ExternalFluxSpectrum.load_t2k_2016(t2k_dir, e_min_support=0.11, e_max_support=50.0)
        assert fl50.phi_frac_in_support >= fl9.phi_frac_in_support
        assert fl50.phi_frac_in_support > 0.99
    if min_dir.exists():
        fm9 = ExternalFluxSpectrum.load_minerva_le_2016(min_dir, e_min_support=0.11, e_max_support=MODEL_E_MAX_GEV)
        fm50 = ExternalFluxSpectrum.load_minerva_le_2016(min_dir, e_min_support=0.11, e_max_support=50.0)
        # 50 GeV closes the ~8.27% MINERvA flux tail above 9 GeV
        assert fm9.phi_frac_in_support < 0.95
        assert fm50.phi_frac_in_support > 0.995

    with pytest.raises(ValueError):
        C12LogSplineRateShift(e_lo_gev=0.11, e_hi_gev=50.0, n_knots=5)
    sp = C12LogSplineRateShift(e_lo_gev=0.11, e_hi_gev=50.0, n_knots=5, allow_high_e_beyond_9_gev=True)
    d, b = sp.eval_delta_and_basis(np.array([0.5, 5.0, 20.0]))
    assert d.shape == (3,) and b.shape == (3, 5)



def test_fast_score_channel_include_s_loss_toggle(cpu_m2_env) -> None:
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=4, zdim=16, ndial=4)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=["nu14_Ar40"],
        device=torch.device("cpu"),
        seed=42,
        small=True,
        s_loss=True,
        joint_support=True,
        compile_fast=False,
        rate_head=True,
        rate_knots=16,
        rate_mode="direct_log_sigma_over_e",
        e_lo=0.11,
        e_hi=50.0,
        allow_high_e_beyond_9_gev=True,
    )
    assert c.rate_head is not None
    assert c.rate_head.rate_mode == "direct_log_sigma_over_e"
    assert c.rate_head.rate_knots == 16
    assert c.rate_head.out_proj is not None
    assert c.rate_head.net is None

    pdg_list = ucat["pdg"].tolist()
    c_mu = pdg_list.index(13)
    c_p = pdg_list.index(2212)
    c_cl39 = pdg_list.index(1000170390)

    tbl = c.reactions["nu14_Ar40"]
    mt = float(tbl.target_mass)
    e_nu = torch.tensor([1.5, 3.0], dtype=torch.float64)
    s_t = mt * mt + 2.0 * mt * e_nu
    W_t = torch.sqrt(s_t)
    p4_init = torch.zeros((2, 2, 4), dtype=torch.float64)
    p4_init[:, 0, 0] = e_nu
    p4_init[:, 0, 3] = e_nu
    p4_init[:, 1, 0] = mt
    rows = {
        "initial_p4": p4_init.float(),
        "initial_pdg": torch.tensor([[14, 1000180400]], dtype=torch.long).expand(2, 2).clone(),
        "initial_species_id": torch.tensor([[7, 0]], dtype=torch.long).expand(2, 2).clone(),
        "initial_masses": torch.tensor([[0.0, mt]], dtype=torch.float32).expand(2, 2).clone(),
        "initial_mask": torch.ones((2, 2), dtype=torch.bool),
        "W": W_t.float(),
        "kmag": (e_nu * mt / W_t).float(),
        "classes": torch.tensor([[c_mu, c_p, c_cl39, 0]], dtype=torch.long).expand(2, 4).clone(),
        "slot_mask": torch.tensor([[True, True, True, False]], dtype=torch.bool).expand(2, 4).clone(),
        "variable": torch.zeros((2, 4), dtype=torch.bool),
        "modes": torch.zeros((2, 4), dtype=torch.long),
        "fixed_mass": torch.tensor([[0.1056583755, 0.93827205896, 36.290, 0.0]], dtype=torch.float32).expand(2, 4).clone(),
        "scalars": torch.stack([e_nu.log().float(), W_t.log().float()], dim=-1),
        "zp_world": torch.full((2,), -1, dtype=torch.long),
        "zp_dial": torch.zeros((2, 1, 4), dtype=torch.float32),
        "zp_free": torch.zeros((2, 1, 16), dtype=torch.float32, requires_grad=True),
        "zp_sfac": torch.ones((2,), dtype=torch.float64),
    }

    nll_with_s, info_with_s = c.fast_score_channel("nu14_Ar40", rows, want_mds_cache=False, include_s_loss=True)
    nll_no_s, info_no_s = c.fast_score_channel("nu14_Ar40", rows, want_mds_cache=False, include_s_loss=False)
    assert torch.all(~info_with_s["masked_truth"])
    assert torch.all(torch.isfinite(nll_with_s)) and torch.all(torch.isfinite(nll_no_s))
    assert torch.allclose(nll_with_s - nll_no_s, info_with_s["nll_s"], atol=1e-10)
    assert torch.allclose(nll_no_s, info_no_s["nll_list"], atol=1e-10)



# ===========================================================================


# Promoted from private/tests/test_track12_and_5a_speedups.py


# ===========================================================================


def test_ensure_geo_chunk_on_device_and_take_geo_chunks_budgets() -> None:
    """Verify shallow-copy autograd isolation in ensure_geo_chunk_on_device and exact event budgets."""
    w_cpu = torch.arange(6, dtype=torch.float64)
    r_sub = {"W": w_cpu, "slot_mask": torch.ones((6, 4), dtype=torch.bool)}
    phys = {"P": torch.zeros((6, 4), dtype=torch.float64)}
    geo = {"row_ok": torch.ones(6, dtype=torch.bool)}

    rows_d, phys_d, geo_d = ensure_geo_chunk_on_device(r_sub, phys, geo, torch.device("cpu"))
    assert rows_d is not r_sub
    assert rows_d["W"].data_ptr() == w_cpu.data_ptr()
    assert phys_d is phys and geo_d is geo

    # Attaching differentiable zp_free must NOT mutate cached r_sub
    rows_d["zp_free"] = torch.zeros((6, 1, 16), requires_grad=True)
    assert "zp_free" not in r_sub

    # Meta device triggers non-mutating copy
    rows_m, phys_m, geo_m = ensure_geo_chunk_on_device(r_sub, phys, geo, torch.device("meta"))
    assert rows_m["W"].device.type == "meta"
    assert phys_m["P"].device.type == "meta"
    assert geo_m["row_ok"].device.type == "meta"
    assert r_sub["W"].device.type == "cpu"

    # Event budgets (4096, 8192, 16384) at score_chunk=2048
    chunks_2048 = [({"W": torch.ones(2048)}, {}, {}) for _ in range(12)]
    for budget in (4096, 8192, 16384):
        sel = take_geo_chunks_up_to_events(chunks_2048, budget)
        assert sum(int(c[0]["W"].shape[0]) for c in sel) == budget
        assert len(sel) == budget // 2048
