"""CPU unit and end-to-end tests for native M2 multi-channel RateHeadM2 and normalized-data safety."""
from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np
import pytest
import torch
import torch.nn as nn

from nutmeg.m2.builder import (
    _GEV2_TO_1E38,
    _attach_grid_abs_rate_targets,
    make_registry_from_plan,
    stamp_world_abs_rate_metadata,
)
from nutmeg.m2.channels import (
    ARGON,
    DEFAULT_E_HI,
    DEFAULT_E_LO,
    PROTON,
    TARGET_INFO,
)
from nutmeg.m2.composition import (
    ChannelRateManager,
    RateHeadM2,
    load_multichan_c_state_dict,
    load_multichan_network_state_dict,
    make_multichan_composition,
    resolve_world_rate_spec,
)
from nutmeg.m2.kinematics import MultiKinematicsContext
from nutmeg.m2.trainer import ParameterEMA, _upgrade_optimizer_state_for_rate_head
from nutmeg.m2.zprime_upgrades import (
    ChannelSTermsManager,
    ObservableMDS,
    apply_zprime_convex_mixture,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
S67_DIR = (
    REPO_ROOT / "nutmeg/_runtime"
)
S76_DIR = (
    REPO_ROOT / "nutmeg/_runtime"
)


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
    """Install fast CPU runtime shims for archived NERSC-only modules so make_multichan_composition(small=True) runs in <50ms."""
    native_dict, ucat = _build_compact_test_catalog()
    for p_dir in (str(S67_DIR), str(S76_DIR)):
        if p_dir not in sys.path:
            monkeypatch.syspath_prepend(p_dir)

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
        def __init__(self, zdim: int, width: int):
            super().__init__()
            self.net = nn.Sequential(nn.Linear(zdim, width), nn.GELU(), nn.Linear(width, width))
            # Non-zero small init in unit tests so z' gradients flow immediately on step 1!
            nn.init.normal_(self.net[2].weight, 0.0, 0.05)
            nn.init.zeros_(self.net[2].bias)

        def forward(self, z: torch.Tensor) -> torch.Tensor:
            return self.net(z)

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


def _make_valid_cc_ar40_rows(
    ucat: dict,
    energies_gev: torch.Tensor,
    world_ids: torch.Tensor,
    *,
    zp_smode: torch.Tensor,
    zp_sfac: torch.Tensor,
    zp_scell: torch.Tensor | None = None,
    ndial: int = 4,
    zdim: int = 16,
) -> dict[str, torch.Tensor]:
    """Construct exact charge/baryon/lepton-conserving nu_mu + Ar40 -> mu-(13) + p(2212) + Cl39(1000170390) rows."""
    b_len = int(len(energies_gev))
    mt = TARGET_INFO[ARGON].mass
    e_d = energies_gev.double()
    s = mt * mt + 2.0 * mt * e_d
    w_inv = s.sqrt()

    pdg_list = ucat["pdg"].tolist()
    c_mu = pdg_list.index(13)
    c_p = pdg_list.index(2212)
    c_cl39 = pdg_list.index(1000170390)

    p4_init = torch.zeros((b_len, 2, 4), dtype=torch.float64)
    p4_init[:, 0, 0] = e_d
    p4_init[:, 0, 3] = e_d
    p4_init[:, 1, 0] = mt

    classes = torch.tensor([[c_mu, c_p, c_cl39, 0]] * b_len, dtype=torch.long)
    slot_mask = torch.tensor([[True, True, True, False]] * b_len, dtype=torch.bool)
    variable = torch.zeros((b_len, 4), dtype=torch.bool)
    modes = torch.zeros((b_len, 4), dtype=torch.long)
    fixed_mass = torch.tensor([[0.1056583755, 0.93827205896, 36.290, 0.0]] * b_len, dtype=torch.float32)

    return dict(
        initial_p4=p4_init.float(),
        initial_pdg=torch.tensor([[14, ARGON]] * b_len, dtype=torch.long),
        initial_species_id=torch.tensor([[7, 0]] * b_len, dtype=torch.long),
        initial_masses=torch.tensor([[0.0, mt]] * b_len, dtype=torch.float32),
        initial_mask=torch.ones((b_len, 2), dtype=torch.bool),
        W=w_inv.float(),
        kmag=(e_d * mt / w_inv).float(),
        classes=classes,
        slot_mask=slot_mask,
        variable=variable,
        modes=modes,
        fixed_mass=fixed_mass,
        scalars=torch.stack([e_d.log().float(), w_inv.log().float()], dim=-1),
        zp_world=world_ids.long(),
        zp_dial=torch.zeros((b_len, 1, ndial), dtype=torch.float32),
        zp_free=torch.zeros((b_len, 1, zdim), dtype=torch.float32),
        zp_sel=torch.zeros(b_len, dtype=torch.long),
        zp_w=torch.ones(b_len, dtype=torch.float64),
        zp_smode=zp_smode.long(),
        zp_sfac=zp_sfac.double(),
        zp_scell=torch.full((b_len,), -1, dtype=torch.long) if zp_scell is None else zp_scell.long(),
    )


def test_rate_head_bspline_orthonormality_and_zero_init(cpu_m2_env):
    """Verify continuous log-E B-spline zero-mean & L2 orthonormality and exact zero-offset initialization."""
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4)
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=("nu14_Ar40", "nu14_p"),
        device="cpu",
        seed=5,
        small=True,
        rate_head=True,
        rate_knots=5,
    )
    rh = c.rate_head
    assert isinstance(rh, RateHeadM2)
    assert rh.rate_knots == 5 and rh.n_shape == 4
    assert float(rh.log_i_ref.item()) == 0.0
    assert torch.all(rh.net[2].weight == 0.0) and torch.all(rh.net[2].bias == 0.0)

    # Exact piecewise Gauss-Legendre integral across the two smooth knot spans [log(0.2), mid] and [mid, log(9.0)]
    gx, gw = np.polynomial.legendre.leggauss(64)
    le_lo, le_hi = math.log(DEFAULT_E_LO), math.log(DEFAULT_E_HI)
    le_mid = 0.5 * (le_lo + le_hi)
    le_pts = np.concatenate(
        [
            0.5 * (le_mid - le_lo) * gx + 0.5 * (le_mid + le_lo),
            0.5 * (le_hi - le_mid) * gx + 0.5 * (le_hi + le_mid),
        ]
    )
    dle_w = np.concatenate([0.5 * (le_mid - le_lo) * gw, 0.5 * (le_hi - le_mid) * gw])
    e_pts = torch.tensor(np.exp(le_pts), dtype=torch.float64)
    b_perp = rh.eval_b_perp(e_pts).numpy()  # [128, 4]

    int_b = dle_w @ b_perp
    gram = (b_perp * dle_w[:, None]).T @ b_perp / (le_hi - le_lo)
    assert np.max(np.abs(int_b)) < 1e-13, f"Non-zero log-E integral: {int_b}"
    assert np.max(np.abs(gram - np.eye(4))) < 1e-13, f"Non-orthonormal Gram:\n{gram}"

    # Roughness ordering: mode 0 (linear log-E tilt) is smoothest, mode 3 is wiggliest
    rough_eigs = [
        float(rh.smoothness_penalty(torch.eye(4, dtype=torch.float64)[j]).item())
        for j in range(4)
    ]
    assert rough_eigs[0] < 1e-6 and rough_eigs == sorted(rough_eigs)

    # Fresh RateHeadM2 outputs exact 0.0 offset so sigma_tot(E) == 2 * M_T * p_C(s(E))
    e_grid = torch.linspace(0.25, 8.75, 40, dtype=torch.float64)
    for ch in ("nu14_Ar40", "nu14_p"):
        lsig_on, sig_on = c.predict_log_sigma_tot(ch, e_grid, 0)
        h1 = c.prefix_h1(ch, 0)
        delta_0 = rh.delta_log_sigma(h1, e_grid.unsqueeze(0))
        assert torch.all(delta_0 == 0.0)
        assert torch.allclose(sig_on, torch.exp(lsig_on), rtol=1e-14, atol=1e-14)
        # Integral of 2 * M_T * p_C(s(E)) over [0.2, 9.0) equals 1.0
        e_q = torch.tensor(0.5 * (9.0 - 0.2) * gx + 0.5 * (9.0 + 0.2), dtype=torch.float64)
        w_q = torch.tensor(0.5 * (9.0 - 0.2) * gw, dtype=torch.float64)
        _, sig_q = c.predict_log_sigma_tot(ch, e_q, 0)
        assert math.isclose(float((sig_q * w_q).sum().item()), 1.0, rel_tol=1e-4, abs_tol=1e-4)


def test_backward_compatible_ckpt_loading_and_resume_strictness(cpu_m2_env):
    """Test 1: Pre-rate-head state_dict missing ONLY rate_head.* loads strictly & resets zero-offset init,
    while any non-rate_head missing key, partial rate_head corruption, or unexpected key raises RuntimeError."""
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4)
    c_src = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=17, small=True, rate_head=False
    )
    assert c_src.rate_head is None
    with torch.no_grad():
        c_src.s_head.weight.normal_(0.0, 0.12)
    pre_rate_c_sd = {k: v.clone() for k, v in c_src.state_dict().items()}
    assert not any(k.startswith("rate_head.") for k in pre_rate_c_sd)

    c_dst = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=99, small=True, rate_head=True, rate_knots=5
    )
    # Perturb rate_head away from zero so we verify reset_zero_offset_init runs on pre-rate-head load!
    with torch.no_grad():
        c_dst.rate_head.net[2].weight.fill_(0.75)
        c_dst.rate_head.net[2].bias.fill_(-0.5)
        c_dst.rate_head.log_i_ref.fill_(2.5)

    incomp = load_multichan_c_state_dict(c_dst, pre_rate_c_sd)
    assert sorted(incomp.missing_keys) == sorted(k for k in c_dst.state_dict() if k.startswith("rate_head."))
    assert incomp.unexpected_keys == []
    assert torch.equal(c_dst.s_head.weight, c_src.s_head.weight)
    assert torch.all(c_dst.rate_head.net[2].weight == 0.0)
    assert torch.all(c_dst.rate_head.net[2].bias == 0.0)
    assert float(c_dst.rate_head.log_i_ref.item()) == 0.0

    # Also verify top-level ModuleDict.load_state_dict(..., strict=True), ParameterEMA, and optimizer upgrade!
    k_dummy = nn.Linear(8, 4)
    ctx_dummy = nn.Linear(8, 8)
    net_old = nn.ModuleDict({"composition": c_src, "kinematics": k_dummy, "context": ctx_dummy, "zmap": zmap})
    opt_old = torch.optim.Adam(
        [
            {"params": list(k_dummy.parameters()) + list(ctx_dummy.parameters()) + list(zmap.parameters()), "lr": 2e-3},
            {"params": [p for p in c_src.parameters() if p not in set(zmap.parameters())], "lr": 1e-3},
        ]
    )
    (k_dummy.weight.sum() + c_src.s_head.weight.sum()).backward()
    opt_old.step()
    ema_old = ParameterEMA(net_old)
    ema_old.update(net_old)
    old_ckpt_model = {k: v.clone() for k, v in net_old.state_dict().items()}
    old_ckpt_ema = ema_old.state_dict()
    old_ckpt_opt = opt_old.state_dict()

    c_res = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=3, small=True, rate_head=True, rate_knots=5
    )
    net_new = nn.ModuleDict({"composition": c_res, "kinematics": nn.Linear(8, 4), "context": nn.Linear(8, 8), "zmap": zmap})
    # Direct strict=True load (used by M2MultichanRuntime & validation scripts) AND explicit helper must both work!
    net_new.load_state_dict(dict(old_ckpt_model), strict=True)
    load_multichan_network_state_dict(net_new, old_ckpt_model)
    ema_new = ParameterEMA(net_new)
    ema_new.load_state_dict(old_ckpt_ema, torch.device("cpu"))
    assert any("composition.rate_head." in k for k in ema_new.shadow)
    ema_backup = ema_new.swap_into(net_new)
    assert "composition.rate_head.net.2.weight" in ema_backup
    ema_new.restore_from(net_new, ema_backup)

    c_res_params = [p for p in c_res.parameters() if p not in set(zmap.parameters())]
    opt_new = torch.optim.Adam(
        [
            {"params": list(net_new["kinematics"].parameters()) + list(net_new["context"].parameters()) + list(zmap.parameters()), "lr": 2e-3},
            {"params": c_res_params, "lr": 1e-3},
        ]
    )
    opt_new.load_state_dict(_upgrade_optimizer_state_for_rate_head(old_ckpt_opt, c_res, len(c_res_params)))

    # Strict failure checks: (a) missing non-rate_head key, (b) partial rate_head key, (c) unexpected key
    bad_missing = dict(pre_rate_c_sd)
    bad_missing.pop("s_head.weight")
    with pytest.raises(RuntimeError, match="s_head.weight"):
        load_multichan_c_state_dict(c_dst, bad_missing)
    with pytest.raises(RuntimeError, match="s_head.weight"):
        c_dst.load_state_dict(bad_missing, strict=True)

    bad_partial = dict(pre_rate_c_sd)
    bad_partial["rate_head.net.0.weight"] = c_dst.rate_head.net[0].weight.detach().clone()
    with pytest.raises(RuntimeError, match="rate_head"):
        load_multichan_c_state_dict(c_dst, bad_partial)
    with pytest.raises(RuntimeError):
        c_dst.load_state_dict(bad_partial, strict=True)

    bad_unexp = dict(pre_rate_c_sd)
    bad_unexp["unexpected_layer.weight"] = torch.zeros(2, 2)
    with pytest.raises(RuntimeError, match="unexpected_layer.weight"):
        load_multichan_c_state_dict(c_dst, bad_unexp)
    with pytest.raises(RuntimeError, match="unexpected_layer.weight"):
        c_dst.load_state_dict(bad_unexp, strict=True)


@pytest.mark.slow
def test_training_on_abs_rate_worlds_recovers_sigma_tot_under_2pct(cpu_m2_env):
    """Test 2: Training on has_abs_rate=True mono/grid and flat-sigma stock worlds reduces C_rate loss
    and recovers truth sigma_tot(E) to < 2% across [0.2, 9.0) GeV (plus grid_cc warmup gating)."""
    ucat, zp_st = cpu_m2_env
    torch.manual_seed(123)
    np.random.seed(123)

    # World 0: mono/grid (zp_smode=4) with symmetric 0.20 GeV bins across [0.2, 9.0) and rising sigma_0(E) = 38 * E^0.65
    n_grid = 44
    e_knots = DEFAULT_E_LO + (np.arange(n_grid, dtype=np.float64) + 0.5) * ((DEFAULT_E_HI - DEFAULT_E_LO) / n_grid)
    sig0_true_1e38 = 38.0 * (e_knots**0.65)
    sig0_nuc = sig0_true_1e38 * 1.0e-38 / 40.0
    blk0 = zp_st.grid_block(e_knots, sig0_nuc, "test_mono_grid")
    _attach_grid_abs_rate_targets(blk0, ARGON)

    # World 1: flat-sigma stock world (zp_smode=1) with constant sigma_1(E) = 24.0 (10^-38 cm^2/Ar)
    sig1_flat = 24.0
    rt1_true = sig1_flat * (DEFAULT_E_HI - DEFAULT_E_LO)  # 211.2

    # World 2: grid_cc world (zp_smode=5, GiBUU-like CC cross section = 0.72 * sigma_tot)
    pcc_true = np.full_like(e_knots, 0.72)
    sig2_tot_true = 30.0 * (e_knots**0.45)
    sig2_cc_nuc = (sig2_tot_true * pcc_true) * 1.0e-38 / 40.0
    blk2 = zp_st.grid_block(e_knots, sig2_cc_nuc, "test_gibuu_cc_grid")
    _attach_grid_abs_rate_targets(blk2, ARGON)

    registry = dict(
        zdim=16,
        ndial=4,
        channels={"nu14_Ar40": dict(channel_weight=1.0)},
        worlds=[
            stamp_world_abs_rate_metadata(
                dict(
                    tag="ar_mono",
                    channel="nu14_Ar40",
                    projectile=14,
                    target=ARGON,
                    name="GENIE",
                    release="3.2",
                    tune="monoA",
                    share=0.4,
                    selection="incl",
                    s_mode="grid",
                    s_term=dict(mode="grid", grid=blk0),
                    held_out=False,
                    dial_world=False,
                ),
                inspect_h5=False,
            ),
            stamp_world_abs_rate_metadata(
                dict(
                    tag="ar_flatsig",
                    channel="nu14_Ar40",
                    projectile=14,
                    target=ARGON,
                    name="NuWro",
                    release="25",
                    tune="flatB",
                    share=0.4,
                    selection="incl",
                    s_mode="stock",
                    s_term=dict(mode="stock"),
                    rate_total_1e38=rt1_true,
                    held_out=False,
                    dial_world=False,
                ),
                inspect_h5=False,
            ),
            stamp_world_abs_rate_metadata(
                dict(
                    tag="ar_gibuu_cc",
                    channel="nu14_Ar40",
                    projectile=14,
                    target=ARGON,
                    name="GiBUU",
                    release="2025",
                    tune="ccC",
                    share=0.2,
                    selection="cc",
                    s_mode="grid_cc",
                    s_term=dict(mode="grid_cc", grid=blk2),
                    held_out=False,
                    dial_world=False,
                ),
                inspect_h5=False,
            ),
        ],
    )

    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=70011)
    c = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=11, small=True, rate_head=True, rate_knots=5
    )
    with torch.no_grad():
        c.zp_inj.net[2].weight.normal_(0.0, 0.05)
    sterms = ChannelSTermsManager(registry, device="cpu")
    rate_mgr = ChannelRateManager(registry, device="cpu", huber_delta=2.0, smooth_weight=1e-4)

    # Verify grid_cc gating during warmup (step <= pcc_warmup -> exact 0 loss & 0 grad on grid_cc-only batch!)
    rows_cc_only = _make_valid_cc_ar40_rows(
        ucat,
        torch.tensor(e_knots[:8], dtype=torch.float64),
        torch.full((8,), 2, dtype=torch.long),
        zp_smode=torch.full((8,), 5, dtype=torch.long),
        zp_sfac=torch.zeros(8, dtype=torch.float64),
        zp_scell=torch.arange(8, dtype=torch.long),
    )
    l_warm, st_warm = rate_mgr.loss_and_stats(
        c, "nu14_Ar40", rows_cc_only, step=10, pcc_warmup=300, lpc_map={2: torch.log(torch.tensor(pcc_true))}
    )
    assert st_warm["n_rows"] == 0 and float(l_warm.item()) == 0.0 and not l_warm.requires_grad

    # Joint training of Worlds 0, 1, and 2 (after pcc_warmup)
    lpc_cert = {2: torch.tensor(np.log(pcc_true), dtype=torch.float64)}
    n0, n1, n2 = n_grid, 256, n_grid
    rng_tr = np.random.default_rng(71234)
    u_strat = (np.arange(n1, dtype=np.float64) + 0.5) / n1
    e_w1_init = DEFAULT_E_LO + u_strat * (DEFAULT_E_HI - DEFAULT_E_LO)
    e_batch_init = torch.tensor(np.concatenate([e_knots, e_w1_init, e_knots]), dtype=torch.float64)
    w_batch = torch.tensor([0] * n0 + [1] * n1 + [2] * n2, dtype=torch.long)
    smode_batch = torch.tensor([4] * n0 + [1] * n1 + [5] * n2, dtype=torch.long)
    sfac_batch = torch.tensor([0.0] * n0 + [1.0] * n1 + [0.0] * n2, dtype=torch.float64)
    scell_batch = torch.tensor(list(range(n0)) + [-1] * n1 + list(range(n2)), dtype=torch.long)
    rows_tr = _make_valid_cc_ar40_rows(
        ucat, e_batch_init, w_batch, zp_smode=smode_batch, zp_sfac=sfac_batch, zp_scell=scell_batch
    )

    zmap_ids = {id(p) for p in zmap.parameters()}
    uniq_params = [p for p in c.parameters() if id(p) not in zmap_ids] + list(zmap.parameters())
    opt_full = torch.optim.Adam(uniq_params, lr=3e-3)
    node_w = sterms.node_worlds("nu14_Ar40")

    _, st_init = rate_mgr.loss_and_stats(
        c, "nu14_Ar40", rows_tr, lpc_map=lpc_cert, step=350, pcc_warmup=300, global_batch=len(e_batch_init)
    )
    init_rate_loss = float(st_init["mean_loss"])
    assert init_rate_loss > 1.0

    # Phase 1 (20 steps): full end-to-end joint fast_score_channel (C_list + C_mode + C_s + s_ext + C_rate)
    for step_i in range(1, 21):
        opt_full.zero_grad(set_to_none=True)
        cnll, c_info = c.fast_score_channel("nu14_Ar40", rows_tr, node_worlds=node_w)
        ok_c = torch.isfinite(cnll) & ~c_info["masked_truth"]
        lpn = sterms.logp_nodes_from_hs(c, "nu14_Ar40", c_info["_hs_nodes"])
        s_ext, _ = sterms.s_extra(
            "nu14_Ar40",
            rows_tr["zp_world"],
            rows_tr["initial_p4"][:, 0, 0],
            rows_tr["zp_scell"],
            lpn,
            lpc_cert,
            ok_c,
        )
        loss_c = (cnll + s_ext).mean()
        loss_r, _ = rate_mgr.loss_and_stats(
            c,
            "nu14_Ar40",
            rows_tr,
            ok_c=ok_c,
            lpc_map=lpc_cert,
            step=300 + step_i,
            pcc_warmup=300,
            global_batch=len(e_batch_init),
        )
        (loss_c + loss_r).backward()
        opt_full.step()

    # Phase 2 (850 steps): cosine-annealed prefix s_head + s_ext + C_rate convergence across all 3 worlds
    opt = torch.optim.Adam(uniq_params, lr=5e-3)
    n_polish = 850
    final_rate_loss = init_rate_loss
    mt_ar = TARGET_INFO[ARGON].mass
    e_all_f64 = e_batch_init.clone()
    sfac_all = rows_tr["zp_sfac"].double()
    ok_all = torch.ones(len(e_batch_init), dtype=torch.bool)
    w_idx_3 = torch.tensor([0, 1, 2], dtype=torch.long)

    for step_i in range(1, n_polish + 1):
        lr_now = 1e-5 + 0.5 * (5e-3 - 1e-5) * (1.0 + math.cos(math.pi * step_i / n_polish))
        for pg in opt.param_groups:
            pg["lr"] = lr_now
        u_jit = (np.arange(n1, dtype=np.float64) + rng_tr.random(n1)) / n1
        e_w1_now = torch.as_tensor(DEFAULT_E_LO + u_jit * (DEFAULT_E_HI - DEFAULT_E_LO), dtype=torch.float64)
        e_all_f64[n0 : n0 + n1] = e_w1_now
        s_all = mt_ar * mt_ar + 2.0 * mt_ar * e_all_f64

        opt.zero_grad(set_to_none=True)
        h1_3 = c.prefix_h1("nu14_Ar40", w_idx_3)
        with c.reaction("nu14_Ar40"):
            lps_rows, _ = c.s_logpdf(h1_3[rows_tr["zp_world"]], s_all)
        nll_s_rows = -lps_rows * sfac_all
        lpn = sterms.logp_nodes_from_hs(c, "nu14_Ar40", h1_3[node_w])
        s_ext, _ = sterms.s_extra(
            "nu14_Ar40",
            rows_tr["zp_world"],
            e_all_f64,
            rows_tr["zp_scell"],
            lpn,
            lpc_cert,
            ok_all,
        )
        loss_c = (nll_s_rows + s_ext).mean()
        loss_r, st_r = rate_mgr.loss_and_stats(
            c,
            "nu14_Ar40",
            rows_tr,
            ok_c=ok_all,
            lpc_map=lpc_cert,
            step=400 + step_i,
            pcc_warmup=300,
            global_batch=len(e_batch_init),
        )
        (loss_c + loss_r).backward()
        opt.step()
        final_rate_loss = float(st_r["mean_loss"])

    assert final_rate_loss < 1e-3 * init_rate_loss, f"C_rate did not converge: {init_rate_loss} -> {final_rate_loss}"

    e_eval = torch.tensor(e_knots, dtype=torch.float64)
    _, sig0_pred = c.predict_log_sigma_tot("nu14_Ar40", e_eval, 0)
    rel_err_0 = (sig0_pred.detach().numpy() - sig0_true_1e38) / sig0_true_1e38
    assert float(np.max(np.abs(rel_err_0))) < 0.02, f"World 0 mono max rel err >= 2%: {np.max(np.abs(rel_err_0)):.4%}"

    e_eval_flat = torch.linspace(0.35, 8.65, 24, dtype=torch.float64)
    _, sig1_pred = c.predict_log_sigma_tot("nu14_Ar40", e_eval_flat, 1)
    rel_err_1 = (sig1_pred.detach().numpy() - sig1_flat) / sig1_flat
    assert float(np.max(np.abs(rel_err_1))) < 0.02, f"World 1 flat-sigma max rel err >= 2%: {np.max(np.abs(rel_err_1)):.4%}"

    _, sig2_pred = c.predict_log_sigma_tot("nu14_Ar40", e_eval, 2)
    rel_err_2 = (sig2_pred.detach().numpy() - sig2_tot_true) / sig2_tot_true
    assert float(np.max(np.abs(rel_err_2))) < 0.02, f"World 2 grid_cc max rel err >= 2%: {np.max(np.abs(rel_err_2)):.4%}"


def test_normalized_data_produces_exact_zero_rate_head_gradients(cpu_m2_env):
    """Test 3: Training on normalized (has_abs_rate=False: flux_tilt, off, dial_world, normalized_only,
    legacy worlds.json, and mix_mask zp_world==-1) data produces EXACT 0.0 gradient norm on all
    c.rate_head parameters and zero rate-gradient leak into ZMap/C while C.s_head, C_list, and K update normally."""
    ucat, zp_st = cpu_m2_env
    torch.manual_seed(77)

    fb = zp_st.flux_block(
        np.array([0.2, 1.5, 3.5, 6.0, 9.0]),
        np.array([0.35, 0.40, 0.18, 0.07]),
        source="normalized_exp_flux",
    )
    legacy_grid = zp_st.grid_block(np.linspace(0.5, 4.5, 8), np.full(8, 1.0e-38), "legacy_no_abs_flag")
    # Intentionally omit has_abs_rate / log_sigma_grid_1e38 on legacy_grid!

    worlds = [
        stamp_world_abs_rate_metadata(
            dict(
                tag="norm_flux_tilt",
                channel="nu14_Ar40",
                projectile=14,
                target=ARGON,
                name="GENIE",
                release="3.2",
                tune="expA",
                share=0.35,
                selection="incl",
                s_mode="flux_tilt",
                s_term=dict(mode="flux_tilt", flux=fb),
                held_out=False,
                dial_world=False,
            ),
            inspect_h5=False,
        ),
        stamp_world_abs_rate_metadata(
            dict(
                tag="norm_off",
                channel="nu14_Ar40",
                projectile=14,
                target=ARGON,
                name="NEUT",
                release="5.8",
                tune="condB",
                share=0.35,
                selection="incl",
                s_mode="off",
                s_term=dict(mode="off"),
                held_out=False,
                dial_world=False,
            ),
            inspect_h5=False,
        ),
        stamp_world_abs_rate_metadata(
            dict(
                tag="norm_dial",
                channel="nu14_Ar40",
                projectile=14,
                target=ARGON,
                name="GENIE",
                release="3.2",
                tune="expA",
                share=0.15,
                selection="incl",
                s_mode="stock",
                s_term=dict(mode="stock"),
                rate_total_1e38=350.0,  # dial_world=True must STILL force has_abs_rate=False!
                held_out=False,
                dial_world=True,
            ),
            inspect_h5=False,
        ),
        dict(
            # Legacy worlds.json entry without has_abs_rate / rate_total_1e38 / log_sigma_grid_1e38
            tag="legacy_grid_world",
            channel="nu14_Ar40",
            projectile=14,
            target=ARGON,
            name="NuWro",
            release="25",
            tune="legC",
            share=0.15,
            selection="incl",
            s_mode="grid",
            s_term=dict(mode="grid", grid=legacy_grid),
            held_out=False,
            dial_world=False,
        ),
    ]
    for w in worlds:
        assert resolve_world_rate_spec(w)["has_abs_rate"] is False

    registry = dict(zdim=16, ndial=4, channels={"nu14_Ar40": dict(channel_weight=1.0)}, worlds=worlds)
    zmap = _TestZMap(n_worlds=len(worlds), zdim=16, ndial=4, seed=70099)
    c = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=21, small=True, rate_head=True, rate_knots=5
    )
    # Set NON-ZERO weights on BOTH layers of c.rate_head so zero-init cannot hide any gradient leak!
    with torch.no_grad():
        c.rate_head.net[0].weight.normal_(0.0, 0.2)
        c.rate_head.net[2].weight.normal_(0.0, 0.2)
        c.rate_head.net[2].bias.normal_(0.0, 0.1)
    rh_snapshot = {k: v.detach().clone() for k, v in c.rate_head.state_dict().items()}

    ctx = MultiKinematicsContext(ucat, width=32, heads=4, layers=1)
    k_head = nn.Linear(32, 4)  # stand-in kinematic scoring head reading MultiKinematicsContext

    with torch.no_grad():
        c.zp_inj.net[2].weight.normal_(0.0, 0.05)
    sterms = ChannelSTermsManager(registry, device="cpu")
    rate_mgr = ChannelRateManager(registry, device="cpu")
    mds = ObservableMDS(worlds, lam=0.03, rows=16, seed=5)

    b_len = 32
    e_rows = torch.linspace(0.4, 8.2, b_len, dtype=torch.float64)
    w_rows = torch.tensor([0] * 12 + [1] * 10 + [2] * 6 + [3] * 4, dtype=torch.long)
    smode_rows = torch.tensor([3] * 12 + [0] * 10 + [1] * 6 + [4] * 4, dtype=torch.long)
    sfac_rows = torch.tensor([1.0] * 12 + [0.0] * 10 + [1.0] * 6 + [0.0] * 4, dtype=torch.float64)
    scell_rows = torch.tensor([-1] * 28 + [0, 1, 2, 3], dtype=torch.long)
    rows = _make_valid_cc_ar40_rows(
        ucat, e_rows, w_rows, zp_smode=smode_rows, zp_sfac=sfac_rows, zp_scell=scell_rows
    )
    rows["zp_dial"][22:28, 0, 0] = 0.75  # active dial vector on dial_world rows

    rows_eff, mix_mask, mix_w_mult = apply_zprime_convex_mixture(
        rows, zmap, mds, "nu14_Ar40", step=3, mix_frac=0.25, seed=91
    )
    assert bool(mix_mask.any()) and bool((rows_eff["zp_world"][mix_mask] == -1).all())

    node_w = sterms.node_worlds("nu14_Ar40")
    cnll, c_info = c.fast_score_channel("nu14_Ar40", rows_eff, node_worlds=node_w)
    ok_c = torch.isfinite(cnll) & ~c_info["masked_truth"]
    lpn = sterms.logp_nodes_from_hs(c, "nu14_Ar40", c_info["_hs_nodes"])
    s_ext, _ = sterms.s_extra(
        "nu14_Ar40", rows["zp_world"], rows["initial_p4"][:, 0, 0], rows["zp_scell"], lpn, {}, ok_c & ~mix_mask
    )

    loss_rate, r_stats = rate_mgr.loss_and_stats(
        c, "nu14_Ar40", rows, mix_mask=mix_mask, ok_c=ok_c, step=10, pcc_warmup=0, global_batch=b_len
    )
    assert r_stats["n_rows"] == 0
    assert float(loss_rate.item()) == 0.0
    assert not loss_rate.requires_grad

    ident, _, _, mem, _, _ = ctx("nu14_Ar40", c.reactions["nu14_Ar40"], rows_eff)
    loss_k = k_head(ident.mean(dim=1) + mem.mean(dim=1)).pow(2).mean()
    total_loss = loss_k + ((cnll + s_ext) * mix_w_mult).mean() + 0.10 * loss_rate

    zmap_ids_n = {id(p) for p in zmap.parameters()}
    opt = torch.optim.Adam(
        [p for p in c.parameters() if id(p) not in zmap_ids_n]
        + list(ctx.parameters())
        + list(k_head.parameters())
        + list(zmap.parameters()),
        lr=1e-3,
    )
    opt.zero_grad()
    total_loss.backward()

    # Hard assertion: EXACT 0.0 gradient norm on EVERY c.rate_head parameter!
    for name, p in c.rate_head.named_parameters():
        max_abs_g = 0.0 if p.grad is None else float(p.grad.abs().max().item())
        assert max_abs_g == 0.0, f"Non-zero gradient on c.rate_head.{name}: {max_abs_g}"

    # Meanwhile C.s_head, C_list (head & mode_head), K/context, and ZMap ALL have finite non-zero gradients!
    assert c.s_head.weight.grad is not None and float(c.s_head.weight.grad.abs().max().item()) > 0.0
    assert c.head.weight.grad is not None and float(c.head.weight.grad.abs().max().item()) > 0.0
    assert c.mode_head.weight.grad is not None and float(c.mode_head.weight.grad.abs().max().item()) > 0.0
    assert k_head.weight.grad is not None and float(k_head.weight.grad.abs().max().item()) > 0.0
    assert ctx.initial_features.weight.grad is not None and float(ctx.initial_features.weight.grad.abs().max().item()) > 0.0
    assert zmap.e_name.weight.grad is not None and float(zmap.e_name.weight.grad.abs().max().item()) > 0.0

    opt.step()
    for k, v_before in rh_snapshot.items():
        assert torch.equal(c.rate_head.state_dict()[k], v_before), f"c.rate_head.{k} drifted on normalized batch!"


def test_mixed_batch_updates_rate_head_exclusively_from_abs_rate_world(cpu_m2_env):
    """Test 4: Mixed batch containing has_abs_rate=True and has_abs_rate=False worlds updates rate_head
    exclusively from the rate-informative world with exact zero cross-talk from normalized worlds."""
    ucat, zp_st = cpu_m2_env
    torch.manual_seed(99)

    e_knots = np.linspace(0.4, 8.4, 12, dtype=np.float64)
    blk_abs = zp_st.grid_block(e_knots, (42.0 * (e_knots**0.5)) * 1e-38 / 40.0, "abs_grid")
    _attach_grid_abs_rate_targets(blk_abs, ARGON)
    fb_norm = zp_st.flux_block(np.array([0.2, 3.0, 9.0]), np.array([0.7, 0.3]), source="norm_flux")

    worlds = [
        stamp_world_abs_rate_metadata(
            dict(
                tag="w0_abs_grid",
                channel="nu14_Ar40",
                projectile=14,
                target=ARGON,
                name="GENIE",
                release="3.2",
                tune="abs0",
                share=0.5,
                selection="incl",
                s_mode="grid",
                s_term=dict(mode="grid", grid=blk_abs),
                held_out=False,
                dial_world=False,
            ),
            inspect_h5=False,
        ),
        stamp_world_abs_rate_metadata(
            dict(
                tag="w1_norm_flux",
                channel="nu14_Ar40",
                projectile=14,
                target=ARGON,
                name="NEUT",
                release="5.8",
                tune="norm1",
                share=0.3,
                selection="incl",
                s_mode="flux_tilt",
                s_term=dict(mode="flux_tilt", flux=fb_norm),
                held_out=False,
                dial_world=False,
            ),
            inspect_h5=False,
        ),
        stamp_world_abs_rate_metadata(
            dict(
                tag="w2_norm_off",
                channel="nu14_Ar40",
                projectile=14,
                target=ARGON,
                name="NuWro",
                release="25",
                tune="norm2",
                share=0.2,
                selection="incl",
                s_mode="off",
                s_term=dict(mode="off"),
                held_out=False,
                dial_world=False,
            ),
            inspect_h5=False,
        ),
    ]
    registry = dict(zdim=16, ndial=4, channels={"nu14_Ar40": dict(channel_weight=1.0)}, worlds=worlds)
    zmap = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=70123)
    c = make_multichan_composition(
        ucat, zmap, channels=("nu14_Ar40",), device="cpu", seed=33, small=True, rate_head=True, rate_knots=5
    )
    with torch.no_grad():
        c.zp_inj.net[2].weight.normal_(0.0, 0.05)
        c.rate_head.net[2].weight.normal_(0.0, 0.15)
    rate_mgr = ChannelRateManager(registry, device="cpu")

    # Build mixed batch: 8 rows of w0 (abs), 8 rows of w1 (norm flux), 6 rows of w2 (norm off), 4 mix_mask rows (-1)
    rows_abs_only = _make_valid_cc_ar40_rows(
        ucat,
        torch.tensor(e_knots[:8], dtype=torch.float64),
        torch.zeros(8, dtype=torch.long),
        zp_smode=torch.full((8,), 4, dtype=torch.long),
        zp_sfac=torch.zeros(8, dtype=torch.float64),
        zp_scell=torch.arange(8, dtype=torch.long),
    )
    e_mixed = torch.cat([torch.tensor(e_knots[:8], dtype=torch.float64), torch.linspace(0.5, 7.5, 18, dtype=torch.float64)])
    w_mixed = torch.tensor([0] * 8 + [1] * 8 + [2] * 6 + [-1] * 4, dtype=torch.long)
    smode_mixed = torch.tensor([4] * 8 + [3] * 8 + [0] * 6 + [1] * 4, dtype=torch.long)
    sfac_mixed = torch.tensor([0.0] * 8 + [1.0] * 8 + [0.0] * 10, dtype=torch.float64)
    scell_mixed = torch.tensor(list(range(8)) + [-1] * 18, dtype=torch.long)
    rows_mixed = _make_valid_cc_ar40_rows(
        ucat, e_mixed, w_mixed, zp_smode=smode_mixed, zp_sfac=sfac_mixed, zp_scell=scell_mixed
    )
    mix_mask = w_mixed < 0

    # 1. Compute reference rate loss & gradients on ONLY the 8 has_abs_rate=True rows (with fixed global_batch=64)
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    loss_ref, st_ref = rate_mgr.loss_and_stats(c, "nu14_Ar40", rows_abs_only, global_batch=64)
    loss_ref.backward()
    rh_grads_ref = {n: p.grad.detach().clone() for n, p in c.rate_head.named_parameters()}
    z0_grad_ref = zmap.e_name.weight.grad[0].detach().clone()
    assert float(z0_grad_ref.abs().max().item()) > 0.0

    # 2. Compute rate loss & gradients on the MIXED batch (even after perturbing normalized worlds' weights & z'!)
    with torch.no_grad():
        zmap.e_name.weight[1].normal_(5.0, 2.0)
        zmap.e_name.weight[2].normal_(-4.0, 2.0)
    rows_mixed["zp_w"][8:] = 9.5  # huge weights on normalized rows must have ZERO effect!

    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    loss_mix, st_mix = rate_mgr.loss_and_stats(c, "nu14_Ar40", rows_mixed, mix_mask=mix_mask, global_batch=64)
    loss_mix.backward()

    assert st_mix["n_rows"] == st_ref["n_rows"] == 8
    assert torch.equal(loss_mix.detach(), loss_ref.detach())
    for n, p in c.rate_head.named_parameters():
        assert torch.equal(p.grad, rh_grads_ref[n]), f"Cross-talk detected in c.rate_head.{n}!"
    assert torch.equal(zmap.e_name.weight.grad[0], z0_grad_ref)
    assert float(zmap.e_name.weight.grad[1].abs().max().item()) == 0.0
    assert float(zmap.e_name.weight.grad[2].abs().max().item()) == 0.0


def test_builder_stamps_has_abs_rate_and_h5_targets(tmp_path):
    """Verify builder.py H5v2 inspection for /rate/normalization/integral_target, sigma_kept, and normalized banks."""
    # 1. H5v2 bank with /rate/normalization/integral_target (e.g. GENIE uniform [0.2, 10.0) bank)
    h5_rate = tmp_path / "genie_rate.h5"
    with h5py.File(h5_rate, "w") as f:
        g = f.create_group("train")
        e = np.concatenate([np.linspace(0.25, 8.75, 90), np.linspace(9.10, 9.90, 10)]).astype(np.float32)
        p4 = np.zeros((100, 2, 4), dtype=np.float32)
        p4[:, 0, 0] = e
        g.create_dataset("initial_p4", data=p4)
        g.create_dataset("initial_pdg", data=np.tile([14, ARGON], (100, 1)))
        rg = g.create_group("rate")
        rg.create_dataset("rate_event_weight", data=np.ones(100, dtype=np.float64))
        rnorm = f.create_group("rate/normalization")
        rnorm.create_dataset("integral_target", data=np.array([1.0e-8], dtype=np.float64))

    w_genie = dict(
        tag="ar_tuneA",
        channel="nu14_Ar40",
        projectile=14,
        target=ARGON,
        s_mode="stock",
        s_term=dict(mode="stock"),
        source=dict(glob=str(h5_rate), weight_col="rate/rate_event_weight"),
    )
    stamp_world_abs_rate_metadata(w_genie, inspect_h5=True)
    assert w_genie["has_abs_rate"] is True
    expected_rt = 0.90 * 1.0e-8 * _GEV2_TO_1E38
    assert math.isclose(w_genie["rate_total_1e38"], expected_rt, rel_tol=1e-6)
    assert math.isclose(w_genie["log_rate_total_1e38"], math.log(expected_rt), rel_tol=1e-9)

    # 2. Normalized H5v2 bank where sigma_kept_cm2_per_nucleon == 0.0 -> has_abs_rate MUST be False!
    h5_norm = tmp_path / "norm_bank.h5"
    with h5py.File(h5_norm, "w") as f:
        g = f.create_group("train")
        p4 = np.zeros((20, 2, 4), dtype=np.float32)
        p4[:, 0, 0] = 1.5
        g.create_dataset("initial_p4", data=p4)
        g.create_dataset("initial_pdg", data=np.tile([14, PROTON], (20, 1)))
        sf = f.create_group("source_files")
        sf.create_dataset("sigma_kept_cm2_per_nucleon", data=np.array([0.0], dtype=np.float64))
        sf.create_dataset("n_rows_this_split", data=np.array([20], dtype=np.int64))

    w_norm = dict(
        tag="p_norm",
        channel="nu14_p",
        projectile=14,
        target=PROTON,
        s_mode="stock",
        s_term=dict(mode="stock"),
        source=dict(glob=str(h5_norm), weight_col="metadata/wght"),
    )
    stamp_world_abs_rate_metadata(w_norm, inspect_h5=True)
    assert w_norm["has_abs_rate"] is False and w_norm["rate_total_1e38"] is None

    # 3. Registry preservation check
    plan_mock = dict(
        contract="m2_multichan_v1",
        zdim=16,
        ndial=4,
        dial_names=["d0", "d1", "d2", "d3"],
        seed=1,
        cap=10.0,
        holdout_gibuu=False,
        remnant_smear={},
        s_quadrature={},
        channels={"nu14_Ar40": {}, "nu14_p": {}},
        plan_sha256="abc",
        worlds=[
            dict(w_genie, name="GENIE", release="3", tune="A", selection="incl", weights="unit", share=0.5, held_out=False, dial_world=False, note="", source=dict(w_genie["source"], harmonise=[])),
            dict(w_norm, name="GENIE", release="3", tune="N", selection="incl", weights="unit", share=0.5, held_out=False, dial_world=False, note="", source=dict(w_norm["source"], harmonise=[])),
        ],
    )
    reg = make_registry_from_plan(plan_mock)
    assert reg["worlds"][0]["has_abs_rate"] is True
    assert reg["worlds"][1]["has_abs_rate"] is False


def test_rate_head_low_e_011_bspline_orthogonality_and_legacy_020_checkpoint_parity(cpu_m2_env):
    """Verify RateHeadM2 & s_head exact quadrature closure at e_lo=0.11 and seamless legacy e_lo=0.20 reload."""
    from nutmeg.m2.channels import STREAM_A_E_LO, resolve_energy_support

    ucat, _ = cpu_m2_env
    # 1. Legacy 0.20 checkpoint loads strictly via resolve_energy_support defaulting to (0.2, 9.0)
    zmap0 = _TestZMap(n_worlds=3, zdim=16, ndial=4, seed=701)
    c_legacy = make_multichan_composition(
        ucat, zmap0, channels=["nu14_Ar40"], device="cpu", seed=11, small=True, rate_head=True
    )
    assert (c_legacy.e_lo, c_legacy.e_hi) == (DEFAULT_E_LO, DEFAULT_E_HI)
    legacy_contract = {"version": "m2_multichan_trainer_v1", "rate_head": True}
    e_lo_leg, e_hi_leg = resolve_energy_support(legacy_contract)
    assert (e_lo_leg, e_hi_leg) == (DEFAULT_E_LO, DEFAULT_E_HI)

    c_reload = make_multichan_composition(
        ucat, zmap0, channels=["nu14_Ar40"], device="cpu", seed=99, small=True, rate_head=True, e_lo=e_lo_leg, e_hi=e_hi_leg
    )
    load_multichan_c_state_dict(c_reload, c_legacy.state_dict())
    for k_name, v_orig in c_legacy.state_dict().items():
        assert torch.equal(v_orig, c_reload.state_dict()[k_name])

    # Also verify pre-rate-head 0.20 checkpoint (rate_head.* stripped) loads cleanly with zero-offset init
    sd_pre_rh = {k: v.clone() for k, v in c_legacy.state_dict().items() if not k.startswith("rate_head.")}
    c_from_pre = make_multichan_composition(
        ucat, zmap0, channels=["nu14_Ar40"], device="cpu", seed=77, small=True, rate_head=True, e_lo=e_lo_leg, e_hi=e_hi_leg
    )
    load_multichan_c_state_dict(c_from_pre, sd_pre_rh)
    e_probe = torch.tensor([0.25, 1.0, 5.0], dtype=torch.float64)
    h1_probe = c_from_pre.prefix_h1("nu14_Ar40", 0)
    assert float(c_from_pre.rate_head.delta_log_sigma(h1_probe, e_probe[None, :]).abs().max().item()) == 0.0

    # 2. New Stream A e_lo=0.11: B-spline zero-mean + L2 orthonormality + s_head density closure (< 1e-12)
    c_low = make_multichan_composition(
        ucat,
        zmap0,
        channels=["nu14_Ar40"],
        device="cpu",
        seed=17,
        small=True,
        rate_head=True,
        rate_knots=5,
        e_lo=STREAM_A_E_LO,
        e_hi=DEFAULT_E_HI,
    )
    assert abs(c_low.e_lo - 0.11) < 1e-12 and abs(c_low.rate_head.e_lo - 0.11) < 1e-12
    assert abs(c_low.reactions["nu14_Ar40"].e_lo - 0.11) < 1e-12

    # Check continuous B_perp(log E) zero-mean & L2 orthonormality on [0.11, 9.0) via composite GL quadrature
    gx, gw = np.polynomial.legendre.leggauss(16)
    breaks = np.linspace(math.log(0.11), math.log(9.0), 17)
    le_q = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(breaks[:-1], breaks[1:])])
    w_q = np.concatenate([0.5 * (b - a) * gw for a, b in zip(breaks[:-1], breaks[1:])])
    span = math.log(9.0 / 0.11)
    b_vals = c_low.rate_head.eval_b_perp(torch.as_tensor(np.exp(le_q), dtype=torch.float64)).numpy()
    mean_b = (w_q[:, None] * b_vals).sum(axis=0) / span
    gram_b = (b_vals * (w_q / span)[:, None]).T @ b_vals
    assert float(np.max(np.abs(mean_b))) < 1e-12
    assert float(np.max(np.abs(gram_b - np.eye(4)))) < 1e-12

    # Check s_head density closure via smooth logit-u GL quadrature on [0.11, 9.0) vs exact CDF (< 1e-12)
    # (note: RateHeadM2 is zero-init so predict_log_sigma_tot == log(2 M_T p_C(s(E))))
    y_lo, y_hi = math.log(1e-5 / (1.0 - 1e-5)), math.log((1.0 - 1e-5) / 1e-5)
    y_breaks = np.linspace(y_lo, y_hi, 33)
    y_q = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(y_breaks[:-1], y_breaks[1:])])
    wy_q = np.concatenate([0.5 * (b - a) * gw for a, b in zip(y_breaks[:-1], y_breaks[1:])])
    u_q = 1.0 / (1.0 + np.exp(-y_q))
    e_q = 0.11 + (9.0 - 0.11) * u_q
    de_q = (9.0 - 0.11) * u_q * (1.0 - u_q) * wy_q
    _, sig_q = c_low.predict_log_sigma_tot("nu14_Ar40", torch.as_tensor(e_q, dtype=torch.float64), 0)
    integral_quad = float((sig_q.detach().numpy() * de_q).sum())
    h1_low = c_low.prefix_h1("nu14_Ar40", 0)
    e_a_ref = 0.11 + (9.0 - 0.11) * 1e-5
    e_b_ref = 9.0 - (9.0 - 0.11) * 1e-5
    exact_mass = float(torch.exp(c_low.s_log_interval_mass(h1_low, "nu14_Ar40", e_a_ref, e_b_ref)).item())
    assert abs(integral_quad - exact_mass) < 1e-12
    assert abs(integral_quad - 1.0) < 1e-5


def test_channel_rate_manager_per_world_e_lo_w_unbiased_and_zero_grad_normalized(cpu_m2_env):
    """Verify per-world [e_lo_w, 9.0) integral quadrature in ChannelRateManager and exact zero-grad masking."""
    ucat, _ = cpu_m2_env
    zmap = _TestZMap(n_worlds=5, zdim=16, ndial=4, seed=702)
    c = make_multichan_composition(
        ucat, zmap, channels=["nu14_Ar40"], device="cpu", seed=19, small=True, rate_head=True, e_lo=0.11, e_hi=9.0
    )

    # Exact target integrals for world 0 (e_lo_w=0.20) and world 1 (e_lo_w=0.11) under zero-init RateHeadM2:
    # Under zero-init RateHeadM2, sigma_tot(E) = 2 M_T p_C(s(E)), so int_{e_lo_w}^{9.0} sigma_tot(E) dE == P(E in [e_lo_w, 9.0))!
    h1_w0 = c.prefix_h1("nu14_Ar40", 0)
    h1_w1 = c.prefix_h1("nu14_Ar40", 1)
    true_int_w0 = float(torch.exp(c.s_log_interval_mass(h1_w0, "nu14_Ar40", 0.20, 9.0)).item())
    true_int_w1 = float(torch.exp(c.s_log_interval_mass(h1_w1, "nu14_Ar40", 0.11, 9.0)).item())
    assert true_int_w0 < 0.99999  # nontrivial sub-0.20 mass exists under random s_head init!
    assert abs(true_int_w1 - 1.0) < 1e-12

    reg = {
        "e_lo": 0.11,
        "e_hi": 9.0,
        "worlds": [
            {"tag": "w0_legacy020", "channel": "nu14_Ar40", "target": ARGON, "s_term": {"mode": "stock", "support": [0.20, 9.0]}, "e_lo_w": 0.20, "e_hi_w": 9.0, "has_abs_rate": True, "rate_total_1e38": true_int_w0},
            {"tag": "w1_streama011", "channel": "nu14_Ar40", "target": ARGON, "s_term": {"mode": "stock", "support": [0.11, 9.0]}, "e_lo_w": 0.11, "e_hi_w": 9.0, "has_abs_rate": True, "rate_total_1e38": true_int_w1},
            {"tag": "w2_unseen_flux", "channel": "nu14_Ar40", "target": ARGON, "s_term": {"mode": "flux_tilt"}, "has_abs_rate": False, "normalized_only": True},
            {"tag": "w3_off", "channel": "nu14_Ar40", "target": ARGON, "s_term": {"mode": "off"}, "has_abs_rate": False},
            {"tag": "w4_dial", "channel": "nu14_Ar40", "target": ARGON, "s_term": {"mode": "stock", "support": [0.20, 9.0]}, "dial_world": True, "has_abs_rate": False},
        ],
    }
    mgr = ChannelRateManager(reg, device="cpu", smooth_weight=0.0, integral_shape_l2=0.0)
    assert abs(mgr.specs[0]["e_lo_w"] - 0.20) < 1e-12
    assert abs(mgr.specs[1]["e_lo_w"] - 0.11) < 1e-12

    # 1. Exact zero loss when targets equal the true per-world integrals (proves unbiased per-world quadrature!)
    rows_abs = {
        "zp_world": torch.tensor([0, 0, 1, 1], dtype=torch.long),
        "zp_smode": torch.tensor([1, 1, 1, 1], dtype=torch.long),
        "zp_w": torch.ones(4, dtype=torch.float64),
    }
    loss_stats, st = mgr.loss_and_stats(c, "nu14_Ar40", rows_abs, global_batch=4, want_stats=True)
    loss_fast, st_fast = mgr.loss_and_stats(c, "nu14_Ar40", rows_abs, global_batch=4, want_stats=False)
    assert abs(float(loss_stats.item())) < 1e-12
    assert abs(float(loss_stats.item()) - float(loss_fast.item())) < 1e-15
    assert st["n_rows"] == 4 and st_fast["n_rows"] == 4

    # 2. Strict zero-grad isolation on flux_tilt, off, dial_world, and mix_mask rows
    c.zero_grad(set_to_none=True)
    zmap.zero_grad(set_to_none=True)
    rows_norm = {
        "zp_world": torch.tensor([2, 3, 4, 0], dtype=torch.long),
        "zp_smode": torch.tensor([3, 0, 1, 1], dtype=torch.long),
        "zp_dial": torch.tensor([[[0, 0, 0, 0]], [[0, 0, 0, 0]], [[0.5, 0, 0, 0]], [[0, 0, 0, 0]]], dtype=torch.float32),
        "zp_w": torch.ones(4, dtype=torch.float64),
    }
    mix_mask = torch.tensor([False, False, False, True], dtype=torch.bool)
    loss_n, st_n = mgr.loss_and_stats(c, "nu14_Ar40", rows_norm, mix_mask=mix_mask, global_batch=4)
    assert float(loss_n.item()) == 0.0 and st_n["n_rows"] == 0 and not loss_n.requires_grad
    for p in list(c.parameters()) + list(zmap.parameters()):
        assert p.grad is None


def test_rate_head_bspline_nullspace_sign_invariance() -> None:
    """Verify even/odd B-spline mode signs are invariant under arbitrary nullspace rotations and match v0.1 k=16 parity."""
    from nutmeg.m2.models.rate_head import (
        _build_orthonormal_log_e_bspline_transform,
        _eval_clamped_bspline_np,
    )

    rng = np.random.default_rng(20261217)
    u_dense = np.linspace(0.0, 1.0, 256, dtype=np.float64)
    gx, gw = np.polynomial.legendre.leggauss(16)

    for k_tot in (5, 8, 12, 16, 20):
        knots_ref, m_ref, _, deg = _build_orthonormal_log_e_bspline_transform(k_tot)
        s_dense, _ = _eval_clamped_bspline_np(u_dense, k_tot, deg)
        b_ref = s_dense @ m_ref

        if k_tot == 16:
            # v0.1 checkpoint parity: j=1 is negative at u=0; other even modes j=3,5,7,9,11,13 are positive.
            assert b_ref[0, 1] < -1.5
            for j_pos in (3, 5, 7, 9, 11, 13):
                assert b_ref[0, j_pos] > 1.5

        n_int = k_tot - deg - 1
        breaks = np.linspace(0.0, 1.0, n_int + 2, dtype=np.float64)
        u_quad = np.concatenate([0.5 * (b - a) * gx + 0.5 * (a + b) for a, b in zip(breaks[:-1], breaks[1:])])
        w_quad = np.concatenate([0.5 * (b - a) * gw for a, b in zip(breaks[:-1], breaks[1:])])
        s_quad, _ = _eval_clamped_bspline_np(u_quad, k_tot, deg)
        c_vec = s_quad.T @ w_quad
        g_mat = 0.5 * (((s_quad * w_quad[:, None]).T @ s_quad) + ((s_quad * w_quad[:, None]).T @ s_quad).T)
        _, _, vt = np.linalg.svd(c_vec.reshape(1, k_tot), full_matrices=True)
        n_null0 = vt[1:, :].T

        for _ in range(50):
            q_rand, _ = np.linalg.qr(rng.standard_normal((k_tot - 1, k_tot - 1)))
            n_null = n_null0 @ q_rand
            g_sub = 0.5 * (n_null.T @ g_mat @ n_null + (n_null.T @ g_mat @ n_null).T)
            l_sub = np.linalg.cholesky(g_sub)
            q0 = np.linalg.solve(l_sub, n_null.T).T
            b0_dense = s_dense @ q0
            d2_b0 = b0_dense[2:] - 2.0 * b0_dense[1:-1] + b0_dense[:-2]
            r0 = 0.5 * (d2_b0.T @ d2_b0 + (d2_b0.T @ d2_b0).T)
            _, vec_r = np.linalg.eigh(r0)
            m_rot = q0 @ vec_r
            b_rot = s_dense @ m_rot
            for j in range(k_tot - 1):
                col = b_rot[:, j]
                slope = float(col[-1] - col[0])
                if abs(slope) > 1e-3:
                    if slope < 0.0:
                        m_rot[:, j] = -m_rot[:, j]
                else:
                    edge_val = 0.5 * float(col[0] + col[-1])
                    ref_val = edge_val if abs(edge_val) > 1e-3 else float(col[int(np.argmax(np.abs(col)))])
                    want_negative = k_tot == 16 and j == 1
                    if (ref_val > 0.0) if want_negative else (ref_val < 0.0):
                        m_rot[:, j] = -m_rot[:, j]
            b_fin = s_dense @ m_rot
            cos_sim = np.sum(b_ref * b_fin, axis=0) / (
                np.linalg.norm(b_ref, axis=0) * np.linalg.norm(b_fin, axis=0)
            )
            assert np.all(cos_sim > 0.999999), f"Sign/basis mismatch for k={k_tot}: min cos={cos_sim.min()}"
