"""Self-contained H5 v2 event bank reader, 277-entry stock IdentityCatalog, and BRC shard packer.

Fixes the 4-stage ``open_env_multichan()`` / ``build_ar.env()`` crash by constructing the 277-entry
stock ``IdentityCatalog`` and ``H5V2EventBank`` directly in-memory from wheel-bundled
``nutmeg.m2.reference/stock_open_catalog_v1.json`` and ``nutmeg.data.vocab.particle_registry_v2_species_table``,
with zero ``sys.path`` hacks, zero ``t21c.build()`` calls, and zero ``${NUTMEG_WORK_DIR}`` literals.
"""
from __future__ import annotations

import copy
import json
import os
from importlib import resources
from typing import Any

import h5py
import numpy as np
import torch

from nutmeg.data import full_event_cm_phase_space as geometry
from nutmeg.data.full_event_cm_preparation import TargetPreparer
from nutmeg.data.full_event_cm_targets import (
    COMPLETE_FIRST,
    IdentityCatalog,
    ledger,
    physical_properties,
)
from nutmeg.data.vocab import make_dynamic_nucleus_properties, particle_registry_v2_species_table

from .. import brc, brc_peel
from ..geometry.masks import DEFAULT_SLOT_CAP, validate_slot_cap
from .world_registry import PDG_MASS_FALLBACK, harmonise, hashed_normals, salt_of, smear_lab

INIT_KEYS: tuple[str, ...] = (
    "initial_p4",
    "initial_mask",
    "initial_species_id",
    "initial_properties",
    "projectile_index",
    "initial_masses",
)
HIGH_E_SHELL_REL_TOL: float = 2e-6
HIGH_E_BRC_ROUNDTRIP_ABS_TOL: float = 1e-6
HIGH_E_BRC_ROUNDTRIP_REL_TOL: float = 1e-6


class FatalPackingError(Exception):
    pass


class H5V2EventBank:
    """Fast slice/index reader for v2 ``gst_event_shard`` HDF5 event banks."""

    def __init__(self, path: str | os.PathLike[str], split: str = "train", *, weight_dataset: str = "metadata/wght"):
        self.path = os.fspath(path)
        self.split = str(split)
        self.weight_dataset = str(weight_dataset)
        with h5py.File(self.path, "r") as f:
            if self.split not in f:
                raise KeyError(f"Split {self.split!r} not found in {self.path}")
            g = f[self.split]
            self.rows = int(len(g["initial_p4"]))
            sem = g.attrs.get("population_remnant_excitation_semantics", f.attrs.get("population_remnant_excitation_semantics", "effective_closure"))
            self.default_ion_role = 1 if str(sem) == "physical_excitation" else 2

    def read(self, indices: np.ndarray | slice) -> dict[str, torch.Tensor]:
        if isinstance(indices, slice):
            idx = np.arange(*indices.indices(self.rows), dtype=np.int64)
        else:
            idx = np.asarray(indices, dtype=np.int64)
        n = len(idx)
        if n == 0:
            raise ValueError("H5V2EventBank.read requires at least one row index")
        lo, hi = int(idx.min()), int(idx.max()) + 1
        rel = idx - lo

        def _take(ds) -> np.ndarray:
            # Slice contiguous bounding window once, then gather in RAM (10-50x faster than h5py fancy indexing).
            return np.asarray(ds[lo:hi])[rel]

        with h5py.File(self.path, "r") as f:
            g = f[self.split]
            ip4 = _take(g["initial_p4"])
            ipdg = _take(g["initial_pdg"]).astype(np.int64)
            imask = _take(g["initial_mask"]).astype(bool) if "initial_mask" in g else np.ones((n, 2), dtype=bool)
            pidx = _take(g["projectile_index"]).astype(np.int64) if "projectile_index" in g else np.zeros(n, dtype=np.int64)
            fp4 = _take(g["final_p4"])
            fpdg = _take(g["final_pdg"]).astype(np.int64)
            fmask = _take(g["final_mask"]).astype(bool)

            if self.weight_dataset and self.weight_dataset in g:
                w = _take(g[self.weight_dataset]).astype(np.float64)
            elif "event_loss_weight" in g:
                w = _take(g["event_loss_weight"]).astype(np.float64)
            elif "metadata" in g and "wght" in g["metadata"]:
                w = _take(g["metadata"]["wght"]).astype(np.float64)
            else:
                w = np.ones(n, dtype=np.float64)

            diag = g["diagnostics"] if "diagnostics" in g else None
            if "was_truncated" in g:
                trunc = _take(g["was_truncated"]).astype(bool)
            elif diag is not None and "was_truncated" in diag:
                trunc = _take(diag["was_truncated"]).astype(bool)
            else:
                trunc = np.zeros(n, dtype=bool)

            rem_pres = _take(g["remnant_present"]).astype(bool) if "remnant_present" in g else np.zeros(n, dtype=bool)
            rem_a = _take(g["remnant_A"]).astype(np.int64) if "remnant_A" in g else np.zeros(n, dtype=np.int64)
            rem_z = _take(g["remnant_Z"]).astype(np.int64) if "remnant_Z" in g else np.zeros(n, dtype=np.int64)
            rem_approx = _take(g["remnant_mass_approximated"]).astype(bool) if "remnant_mass_approximated" in g else np.zeros(n, dtype=bool)
            rem_vaz = _take(g["remnant_valid_AZ"]).astype(bool) if "remnant_valid_AZ" in g else np.ones(n, dtype=bool)
            rem_vcl = _take(g["remnant_valid_closure"]).astype(bool) if "remnant_valid_closure" in g else np.ones(n, dtype=bool)

            if "target_recoil_present" in g:
                tr_pres = _take(g["target_recoil_present"]).astype(bool)
            elif diag is not None and "target_recoil_present" in diag:
                tr_pres = _take(diag["target_recoil_present"]).astype(bool)
            else:
                tr_pres = np.zeros(n, dtype=bool)

            if "target_recoil_matches_closure" in g:
                tr_match = _take(g["target_recoil_matches_closure"]).astype(bool)
            elif diag is not None and "target_recoil_matches_closure" in diag:
                tr_match = _take(diag["target_recoil_matches_closure"]).astype(bool)
            else:
                tr_match = np.ones(n, dtype=bool)

            if "remnant_semantic_role" in g:
                rem_role = _take(g["remnant_semantic_role"]).astype(np.int64)
            else:
                rem_role = np.where(rem_a == 1, 0, self.default_ion_role).astype(np.int64)

            out: dict[str, torch.Tensor] = dict(
                initial_p4=torch.from_numpy(ip4),
                initial_pdg=torch.from_numpy(ipdg),
                initial_mask=torch.from_numpy(imask),
                projectile_index=torch.from_numpy(pidx),
                final_p4=torch.from_numpy(fp4),
                final_pdg=torch.from_numpy(fpdg),
                final_mask=torch.from_numpy(fmask),
                event_loss_weight=torch.from_numpy(w),
                was_truncated=torch.from_numpy(trunc),
                remnant_present=torch.from_numpy(rem_pres),
                remnant_A=torch.from_numpy(rem_a),
                remnant_Z=torch.from_numpy(rem_z),
                remnant_mass_approximated=torch.from_numpy(rem_approx),
                remnant_valid_AZ=torch.from_numpy(rem_vaz),
                remnant_valid_closure=torch.from_numpy(rem_vcl),
                remnant_semantic_role=torch.from_numpy(rem_role),
                target_recoil_present=torch.from_numpy(tr_pres),
                target_recoil_matches_closure=torch.from_numpy(tr_match),
                source_row_id=torch.from_numpy(idx.copy()),
            )
            if "remnant_p3" in g:
                out["remnant_p3"] = torch.from_numpy(_take(g["remnant_p3"]))
            if "remnant_p4" in g:
                out["remnant_p4"] = torch.from_numpy(_take(g["remnant_p4"]))
            if "final_p3" in g:
                out["final_p3"] = torch.from_numpy(_take(g["final_p3"]))
        return out


class _StockPackingModelStub:
    """Lightweight read-only packing descriptor replacing the legacy V12 ``t21c.build()`` model."""

    def __init__(self, catalog: IdentityCatalog, capacity: int = DEFAULT_SLOT_CAP):
        self.catalog = catalog
        self.capacity = int(capacity)
        self.topology_factorization = COMPLETE_FIRST
        self.energy_bounds: tuple[float, float] = (0.2, 8.999999)
        self.generic_chart = True
        self.angular_diagnostic_enabled = False

    @staticmethod
    def angular_masks(_classes: torch.Tensor, target: dict[str, Any]) -> dict[str, Any]:
        return target


class ModelView:
    """Read-only proxy overriding ``catalog`` on ``_StockPackingModelStub``."""

    def __init__(self, m: Any, catalog: IdentityCatalog):
        self._m = m
        self.catalog = catalog

    def __getattr__(self, k: str) -> Any:
        return getattr(self._m, k)


def build_stock_identity_catalog() -> IdentityCatalog:
    """Construct the exact 277-entry stock ``IdentityCatalog`` in-memory from bundled reference JSON."""
    raw = json.loads(
        resources.files("nutmeg.m2.reference").joinpath("stock_open_catalog_v1.json").read_text(encoding="utf-8")
    )
    pdgs, refs = raw["pdg"], raw["reference_mass"]
    tbl = particle_registry_v2_species_table()
    entries: list[dict[str, Any]] = []
    for i in range(1, len(pdgs)):
        p = int(pdgs[i])
        if abs(p) < 1000000000:
            entries.append(dict(pdg=p, role=0, modes=[dict(kind="fixed")]))
        elif i == 31:
            entries.append(
                dict(
                    pdg=p,
                    role=1,
                    modes=[dict(kind="fixed"), dict(kind="physical_excitation", provenance="stock_open_catalog_v1")],
                )
            )
        else:
            entries.append(
                dict(
                    pdg=p,
                    role=2,
                    modes=[dict(kind="fixed"), dict(kind="effective_closure", provenance="stock_open_catalog_v1")],
                )
            )
    ns = dict(
        kind="genie_target_rest_removal_v1",
        target_pdg=1000180400,
        projectile_pdg=14,
        fermi_domain_max_GeV=1.0,
        energy_max_GeV=9.0,
        provenance="stock_open_catalog_v1",
    )
    cat = IdentityCatalog(tbl, entries, nuclear_support=ns)
    ref_t = torch.tensor(refs, dtype=torch.float64)
    with torch.no_grad():
        cat.reference_mass.copy_(ref_t)
        cat.mode_value[:, 0].copy_(ref_t)
    return cat


def extend_identity_catalog(stock: IdentityCatalog, unified_catalog: dict[str, Any]) -> IdentityCatalog:
    """Extend 277-entry stock ``IdentityCatalog`` with open nuclear remnants and optional ``nu_e`` (PDG=12)."""
    has_nue = bool(((unified_catalog["pdg"] == 12) & ~unified_catalog["nuc"]).any())
    nue_idx = int(unified_catalog["nue_class"]) if has_nue else len(unified_catalog["pdg"])
    pdg_o = unified_catalog["pdg"][:nue_idx].detach().cpu().long()
    ref_o = unified_catalog["ref"][:nue_idx].detach().cpu().double()
    q_o = unified_catalog["q"][:nue_idx].detach().cpu().long()
    ga_o = unified_catalog["ground_allowed"][:nue_idx].detach().cpu().bool()
    cmin_o = unified_catalog["continuum_min"][:nue_idx].detach().cpu().double()
    L = len(stock.pdg)
    if not (torch.equal(pdg_o[:L], stock.pdg.long()) and torch.equal(ref_o[:L], stock.reference_mass.double())):
        raise ValueError("unified_catalog does not extend stock IdentityCatalog")

    table = stock.table
    ext = copy.deepcopy(stock, memo={id(table): table, id(stock.nuclear_support): stock.nuclear_support})
    new_pdgs = pdg_o[L:]
    if len(new_pdgs) > 0:
        Z, A = q_o[L:, 0], q_o[L:, 1]
        props = torch.tensor(
            [
                list(make_dynamic_nucleus_properties(int(a), int(z), float(m)).encoded(schema_version=table.property_schema_version))
                for z, a, m in zip(Z.tolist(), A.tolist(), ref_o[L:].tolist())
            ],
            dtype=stock.properties.dtype,
        )
        sids = torch.tensor([table.encode_pdg(int(p)) for p in new_pdgs.tolist()], dtype=stock.species_id.dtype)
        roles = torch.full((len(new_pdgs),), 2, dtype=stock.role.dtype)
        quantum = torch.stack([3 * Z, 3 * A, torch.zeros_like(Z), torch.zeros_like(Z), torch.zeros_like(Z)], 1).to(stock.quantum.dtype)
        mv = torch.stack([ref_o[L:], cmin_o[L:]], 1).to(stock.mode_value.dtype)
        mvar = torch.tensor([False, True]).expand(len(new_pdgs), 2).clone()
        mvalid = torch.stack([ga_o[L:], torch.ones_like(ga_o[L:])], 1)
        for i, (p, ga) in enumerate(zip(new_pdgs.tolist(), ga_o[L:].tolist())):
            ext.index[int(p), 2] = L + i
            modes = ([{"kind": "fixed", "provenance": "open_remnant91 ref"}] if ga else []) + [
                {"kind": "effective_closure", "provenance": "open_remnant91 max(removal floor, continuum_min)"}
            ]
            ext.entries.append(dict(pdg=int(p), role=2, modes=modes, open_class=L + i, ground_allowed=bool(ga)))
            ext.mode_kinds.append([m["kind"] for m in modes])
        bufs = dict(
            pdg=torch.cat([stock.pdg, new_pdgs.to(stock.pdg.dtype)]),
            role=torch.cat([stock.role, roles]),
            reference_mass=torch.cat([stock.reference_mass, ref_o[L:]]),
            properties=torch.cat([stock.properties, props]),
            species_id=torch.cat([stock.species_id, sids]),
            quantum=torch.cat([stock.quantum, quantum]),
            mode_value=torch.cat([stock.mode_value, mv]),
            mode_variable=torch.cat([stock.mode_variable, mvar]),
            mode_valid=torch.cat([stock.mode_valid, mvalid]),
        )
    else:
        bufs = {
            k: getattr(stock, k).clone()
            for k in ("pdg", "role", "reference_mass", "properties", "species_id", "quantum", "mode_value", "mode_variable", "mode_valid")
        }

    if has_nue:
        pr12 = physical_properties(table, 12)
        nue_prop = torch.tensor(list(pr12.encoded(schema_version=table.property_schema_version)), dtype=stock.properties.dtype)
        nue_q = torch.tensor(ledger(pr12), dtype=stock.quantum.dtype)
        nue_sid = torch.tensor([table.encode_pdg(12)], dtype=stock.species_id.dtype)
        i_m12 = int(((stock.pdg == -12) & (stock.role == 0)).nonzero()[0, 0].item())
        bufs = dict(
            pdg=torch.cat((bufs["pdg"], torch.tensor([12], dtype=stock.pdg.dtype))),
            role=torch.cat((bufs["role"], torch.tensor([0], dtype=stock.role.dtype))),
            reference_mass=torch.cat((bufs["reference_mass"], torch.tensor([0.0], dtype=stock.reference_mass.dtype))),
            properties=torch.cat((bufs["properties"], nue_prop[None])),
            species_id=torch.cat((bufs["species_id"], nue_sid)),
            quantum=torch.cat((bufs["quantum"], nue_q[None])),
            mode_value=torch.cat((bufs["mode_value"], stock.mode_value[i_m12 : i_m12 + 1])),
            mode_variable=torch.cat((bufs["mode_variable"], stock.mode_variable[i_m12 : i_m12 + 1])),
            mode_valid=torch.cat((bufs["mode_valid"], stock.mode_valid[i_m12 : i_m12 + 1])),
        )
        ext.index[(12, 0)] = nue_idx
        ext.entries.append(dict(pdg=12, role=0, modes=[{"kind": "fixed", "provenance": "massless_neutrino_nue"}], open_class=nue_idx))
        ext.mode_kinds.append(["fixed"])

    keys_sorted = {k_: rank + 1 for rank, k_ in enumerate(sorted(ext.index))}
    pl, rl = bufs["pdg"].tolist(), bufs["role"].tolist()
    bufs["identity_key"] = torch.tensor([0] + [keys_sorted[(p, r)] for p, r in zip(pl[1:], rl[1:])], dtype=stock.identity_key.dtype)
    for k, v in bufs.items():
        setattr(ext, k, v)
    ext.open_legacy_count = L
    return ext


_STOCK_ENV_CACHE: dict[tuple[str, int], dict[str, Any]] = {}
_OPEN_ENV_CACHE: dict[tuple[int, int], tuple[dict[str, Any], dict[str, Any]]] = {}


def build_stock_packing_env(dev: str = "cpu", *, slot_cap: int = DEFAULT_SLOT_CAP) -> dict[str, Any]:
    """Build (and cache) the self-contained stock 277-entry packing environment."""
    cap = validate_slot_cap(slot_cap)
    key = (str(dev), cap)
    hit = _STOCK_ENV_CACHE.get(key)
    if hit is not None:
        return hit
    stock_cat = build_stock_identity_catalog()
    m = _StockPackingModelStub(stock_cat, capacity=cap)
    tp = TargetPreparer(stock_cat, cap, COMPLETE_FIRST, device=dev)
    env = dict(
        m=m,
        tp=tp,
        geometry=geometry,
        Bank=H5V2EventBank,
        subset=subset_rows,
        brc=brc,
        peel=brc_peel,
        brc_kmag=brc.brc_kmag,
        scalar_context=brc.scalar_context,
        INIT_KEYS=INIT_KEYS,
        banks={},
    )
    _STOCK_ENV_CACHE[key] = env
    return env


def open_env_multichan(unified_catalog: dict[str, Any], *, slot_cap: int = DEFAULT_SLOT_CAP) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return ``(stock_env, extended_env)`` for ``unified_catalog`` and ``slot_cap in {33, 64, 120}``."""
    cap = validate_slot_cap(slot_cap)
    key = (id(unified_catalog), cap)
    hit = _OPEN_ENV_CACHE.get(key)
    if hit is not None:
        return hit
    stock_env = build_stock_packing_env("cpu", slot_cap=cap)
    ext_cat = extend_identity_catalog(stock_env["m"].catalog, unified_catalog)
    tp_ext = TargetPreparer(ext_cat, cap, COMPLETE_FIRST, device="cpu")
    ext_env = dict(stock_env, tp=tp_ext, m=ModelView(stock_env["m"], ext_cat))
    pair = (stock_env, ext_env)
    _OPEN_ENV_CACHE[key] = pair
    return pair


def subset_rows(d: dict[str, Any], idx) -> dict[str, Any]:
    n = None
    for v in d.values():
        if torch.is_tensor(v) and v.dim():
            n = v.shape[0]
            break
    return {k: (v[idx] if torch.is_tensor(v) and v.dim() and v.shape[0] == n else v) for k, v in d.items()}


def _build_targets_skip_unknown(E: dict[str, Any], raw: dict[str, torch.Tensor], stats: dict[str, Any]):
    n = len(raw["initial_p4"])
    try:
        t = E["tp"].build_targets(raw)
        ns = t.get("nuclear_support_valid")
        if ns is not None and not bool(ns.all()):
            stats["support_cut"] = stats.get("support_cut", 0) + int((~ns).sum())
            keep = ns.nonzero().flatten()
            if not len(keep):
                return None, np.arange(0), 0
            t = {k: (v[keep] if torch.is_tensor(v) and v.dim() and len(v) == n else v) for k, v in t.items()}
            return t, keep.numpy(), 0
        return t, np.arange(n), 0
    except (ValueError, KeyError) as exc:
        if n == 1:
            msg = str(exc)
            if "unsupported full-event identity" in msg:
                stats["identity_cut"] = stats.get("identity_cut", 0) + 1
                code = msg.split("PDG=")[1].split(",")[0] if "PDG=" in msg else msg[:40]
                stats["identity_skipped"][code] = stats["identity_skipped"].get(code, 0) + 1
                return None, np.arange(0), 0
            return None, np.arange(0), 1
        h = n // 2
        a = _build_targets_skip_unknown(E, subset_rows(raw, slice(0, h)), stats)
        b = _build_targets_skip_unknown(E, subset_rows(raw, slice(h, n)), stats)
        parts = [(t_p, k_p + o) for (t_p, k_p, _), o in ((a, 0), (b, h)) if t_p is not None and len(k_p)]
        if not parts:
            return None, np.arange(0), a[2] + b[2]
        t_cat = {
            k: torch.cat([p[0][k] for p in parts]) if torch.is_tensor(parts[0][0][k]) else parts[0][0][k]
            for k in parts[0][0]
        }
        return t_cat, np.concatenate([p[1] for p in parts]), a[2] + b[2]


def convert_rows_pack(E: dict[str, Any], raw: dict[str, torch.Tensor], stats: dict[str, Any], *, high_e: bool = False) -> dict[str, torch.Tensor] | None:
    """Convert raw H5 batch dict -> encoded BRC table dict (supporting both ``<9 GeV`` and high-E ``<=50 GeV``)."""
    tp, m = E["tp"], E["m"]
    w = raw["event_loss_weight"]
    bad = (
        raw["was_truncated"]
        | raw["remnant_mass_approximated"]
        | (raw["target_recoil_present"] & ~raw["target_recoil_matches_closure"])
        | ~torch.isfinite(w)
        | (w < 0)
    )
    stats["flag_cut"] += int(bad.sum())
    ids = np.flatnonzero(~bad.numpy())
    if not len(ids):
        return None
    raw = subset_rows(raw, ids)
    t, kept, ndrop = _build_targets_skip_unknown(E, raw, stats)
    stats["build_exception"] += ndrop
    if t is None:
        return None
    raw = subset_rows(raw, kept)
    if "nuclear_support_valid" in t and not bool(t["nuclear_support_valid"].all()):
        raise FatalPackingError("new nuclear support counterexample; never filter it")

    if high_e:
        p4_d = t["p4"].double()
        m_d = t["masses"].double()
        sm_b = t["slot_mask"].bool()
        var_b = t["variable"].bool()
        shell_res = (p4_d[..., 0].square() - p4_d[..., 1:].square().sum(-1) - m_d.square()).abs()
        shell_tol_scaled = (HIGH_E_SHELL_REL_TOL * p4_d[..., 0].square()).clamp_min(1e-5)
        shell_ok = t["shell_valid"] | ((shell_res <= shell_tol_scaled) | ~sm_b | var_b).all(-1)
        rad_clip = t["radial_clipped"].any(1) if "radial_clipped" in t else torch.zeros_like(shell_ok)
        ok_t = (t["valid"] | (~t["shell_valid"] & shell_ok)) & shell_ok & t["closure_valid"] & t["ledger_valid"] & ~t["unsupported_boundary"] & ~rad_clip
        stats["target_cut"] += int((~ok_t).sum())
        t = subset_rows(t, ok_t)
        raw = subset_rows(raw, ok_t)
        if not len(raw["initial_p4"]):
            return None
    else:
        ok_t = t["valid"] & t["shell_valid"] & t["closure_valid"] & t["ledger_valid"] & ~t["unsupported_boundary"] & ~t["radial_clipped"].any(1)
        stats["target_cut"] += int((~ok_t).sum())
        t = subset_rows(t, ok_t)
        raw = subset_rows(raw, ok_t)
        if not len(raw["initial_p4"]):
            return None
        d = tp.decode(t)
        tol = geometry.ABS_TOL + geometry.REL_TOL * t["p4"].abs()
        ok_rt = d["valid"] & ((d["p4"] - t["p4"]).abs() <= tol).all(-1).all(-1)
        stats["roundtrip_cut"] += int((~ok_rt).sum())
        t = subset_rows(t, ok_rt)
        raw = subset_rows(raw, ok_rt)
        if not len(raw["initial_p4"]):
            return None

    b = tp.prepare_initial(raw)
    ref = m.catalog.reference_mass[t["classes"]]
    proj = brc_peel.project_truth(t["p4"], t["masses"], t["slot_mask"], t["P"], t["basis"])
    e = brc.encode(proj["p4_cm"], t["masses"], t["slot_mask"], proj["W"], t["fixed_mass"], t["mass_lower"], t["variable"], ref)
    ok_brc = (e["valid"] & proj["converged"]) if high_e else (t["valid"] & e["valid"] & proj["converged"])
    stats["brc_cut"] += int((~ok_brc).sum())
    sel = ok_brc.nonzero().flatten()
    if not len(sel):
        return None
    t = subset_rows(t, sel)
    b = subset_rows(b, sel)
    ref = ref[sel]
    proj_p4_cm = proj["p4_cm"][sel].double()
    e = {k: (v[sel] if torch.is_tensor(v) and v.dim() and len(v) == len(ok_brc) else v) for k, v in e.items()}

    t = m.angular_masks(t["classes"], t)
    north = torch.zeros_like(e["direction"])
    north[..., 2] = 1
    dm = t["direction_mask"].to(e["direction"].device)
    radial = e["radial"].to(t["radial"]).masked_fill(~t["radial_mask"], 0)
    direction = torch.where(dm[..., None], e["direction"], north).to(t["direction"])
    mass_coordinate = e["mass_coordinate"].to(t["mass_coordinate"]).masked_fill(~t["mass_mask"], 0)

    r = torch.arange(len(sel))
    pidx = b["projectile_index"].long()
    beam = b["initial_p4"][r, pidx]
    kmag = brc.brc_kmag(beam, t["P"], t["W"])
    scal = brc.scalar_context(b["initial_p4"][r, pidx, 0], t["W"])
    pdg = m.catalog.pdg[t["classes"]].abs()
    role0 = m.catalog.role[t["classes"]] == 0
    lep = ((pdg == 13) | (pdg == 14)) & t["slot_mask"].bool() & role0
    out: dict[str, torch.Tensor] = dict(
        **{k: b[k] for k in INIT_KEYS},
        classes=t["classes"].to(torch.int16),
        modes=t["modes"].to(torch.int16),
        fixed_mass=t["fixed_mass"].float(),
        variable=t["variable"].bool(),
        slot_mask=t["slot_mask"].bool(),
        scalars=scal.float(),
        weight=b["event_loss_weight"].float(),
        lead=lep[:, 0],
        lep_ok=lep.sum(1) == 1,
        lep_slot=lep.long().argmax(1).to(torch.int8),
        fixed_mass64=t["fixed_mass"].double(),
        mass_lower=t["mass_lower"].double(),
        reference=ref.double(),
        kmag=kmag.double(),
        W=t["W"].double(),
        P=t["P"].double(),
        basis=t["basis"].double(),
        beam=beam.double(),
        source_row_id=b["source_row_id"].to(torch.int64),
    )
    out["initial_species_id"] = out["initial_species_id"].to(torch.int32)
    out["projectile_index"] = out["projectile_index"].to(torch.int8)
    out["initial_masses"] = out["initial_masses"].float()

    dec = brc.decode(
        radial.double(), direction.double(), mass_coordinate.double(), out["fixed_mass64"], out["mass_lower"],
        out["variable"], out["slot_mask"], out["P"], out["basis"], reference_mass=out["reference"],
    )
    ok_dec = dec["valid"]
    stats["decode_cut"] += int((~ok_dec).sum())
    if high_e:
        rt_diff = (dec["p4_cm"].double() - proj_p4_cm).masked_fill(~out["slot_mask"][..., None], 0.0).abs()
        rt_tol = HIGH_E_BRC_ROUNDTRIP_ABS_TOL + HIGH_E_BRC_ROUNDTRIP_REL_TOL * proj_p4_cm.abs()
        ok_rt = (rt_diff <= rt_tol).all(-1).all(-1)
        stats["roundtrip_cut"] += int((ok_dec & ~ok_rt).sum())
        ok_final = ok_dec & ok_rt
        if not bool(ok_final.any()):
            return None
    else:
        ok_final = ok_dec
    out = {k: v[ok_final] for k, v in out.items()}
    out["p"] = dec["p4_cm"][ok_final]
    return out


def make_rows_pack(
    E: dict[str, Any],
    path: str,
    world_tag: str,
    *,
    weight_col: str = "metadata/wght",
    start: int = 0,
    stop: int | None = None,
    chunk: int = 16384,
    rows_idx: np.ndarray | None = None,
    harmonise_rules: tuple[str, ...] = (),
    seed: int = 20261122,
    split: str = "train",
    e_lo: float = 0.2,
    e_hi: float = 9.0,
    e0_col: bool = True,
    high_e: bool = False,
    rsmear: tuple[float, int] | None = None,
) -> tuple[dict[str, torch.Tensor] | None, dict[str, Any]]:
    """Read and BRC-encode an H5 v2 shard window using packing environment ``E``."""
    key = (path, weight_col, split)
    if key not in E["banks"]:
        E["banks"][key] = H5V2EventBank(path, split, weight_dataset=weight_col)
    bank: H5V2EventBank = E["banks"][key]
    stop_eff = bank.rows if stop is None else int(stop)
    idx_all = np.arange(start, stop_eff, dtype=np.int64) if rows_idx is None else np.asarray(rows_idx, dtype=np.int64)
    with h5py.File(path, "r") as f:
        g = f[split]
        energy = g["initial_p4"][:, 0, 0][idx_all] if rows_idx is not None else g["initial_p4"][start:stop_eff, 0, 0]
        wcol = g[weight_col][:] if (weight_col and weight_col in g) else None
        wraw = wcol[idx_all] if wcol is not None else np.ones(len(idx_all), dtype=np.float64)

    e_lo_f, e_hi_f = float(e_lo), float(e_hi)
    if high_e:
        venergy = np.isfinite(energy) & (energy >= e_lo_f) & (energy < e_hi_f)
    else:
        low_m, high_m = E["m"].energy_bounds
        venergy = np.isfinite(energy) & (energy >= max(e_lo_f, float(low_m))) & (energy <= float(high_m)) & (energy < min(e_hi_f, 9.0))

    stats: dict[str, Any] = dict(
        world=world_tag, source=path, weight_col=weight_col, rows_in=int(len(idx_all)), energy_kept=int(venergy.sum()),
        species_cut=0, species_skipped={}, flag_cut=0, build_exception=0, target_cut=0, roundtrip_cut=0, brc_cut=0,
        decode_cut=0, identity_cut=0, identity_skipped={}, support_cut=0,
    )
    cat = E["m"].catalog
    known = set(int(x) for x in cat.pdg.tolist())
    g4_m = {
        int(p): float(m_v)
        for p, r, m_v in zip(cat.pdg.tolist(), cat.role.tolist(), cat.reference_mass.tolist())
        if r == 0 and abs(int(p)) < 1000000000
    }
    tabs = []
    sel = idx_all[venergy]
    wsel = wraw[venergy]
    esel = energy[venergy]
    pos = {int(r): i for i, r in enumerate(sel.tolist())}
    for s in range(0, len(sel), chunk):
        ids = sel[s : s + chunk]
        raw = bank.read(ids)
        if harmonise_rules:
            cols = ("final_pdg", "final_p4", "final_mask", "initial_p4", "source_row_id", "remnant_A")
            ev = {k: raw[k].numpy() for k in cols if k in raw}
            out_h, keep_h, _ = harmonise(ev, harmonise_rules, seed=seed, masses={**PDG_MASS_FALLBACK, **g4_m})
            raw = dict(
                raw,
                final_pdg=torch.from_numpy(out_h["final_pdg"]),
                final_p4=torch.from_numpy(out_h["final_p4"]),
                final_mask=torch.from_numpy(out_h["final_mask"]),
            )
            if not keep_h.all():
                k_idx = np.flatnonzero(keep_h)
                if not len(k_idx):
                    continue
                raw = subset_rows(raw, k_idx)
        if rsmear is not None and float(rsmear[0]) > 0:
            ip = raw["initial_p4"].double().numpy()
            fp = raw["final_p4"].double().numpy()
            fm = raw["final_mask"].numpy().astype(bool)
            V = (fp * fm[..., None]).sum(1)
            A_r = raw["remnant_A"].double().numpy()
            p_tgt = raw["initial_pdg"][:, 1].long().numpy()
            A_t = np.where(p_tgt >= 1000000000, (p_tgt // 10) % 1000, np.where((p_tgt == 2212) | (p_tgt == 2112), 1, 0))
            Z_t = np.where(p_tgt >= 1000000000, (p_tgt // 10000) % 1000, np.where(p_tgt == 2212, 1, 0))
            intact = raw["remnant_present"].numpy().astype(bool) & (raw["remnant_A"].long().numpy() == A_t) & (raw["remnant_Z"].long().numpy() == Z_t)
            r_sm = smear_lab(
                ip[:, 0, 0], V, ip[:, 1, 0], A_r, float(rsmear[0]),
                e_lo=e_lo_f, e_hi=e_hi_f,
                draws=hashed_normals(raw["source_row_id"].long().numpy(), seed, int(rsmear[1]), salt_of(world_tag, os.path.basename(path))),
                exempt=intact, f32=raw["initial_p4"].dtype == torch.float32,
            )
            ip_new = ip.copy()
            ip_new[:, 0, 0] = r_sm["E_new"]
            ip_new[:, 0, 3] = r_sm["E_new"]
            ip_new[:, 0, 1:3] = 0.0
            raw = dict(raw, initial_p4=torch.from_numpy(ip_new).to(raw["initial_p4"].dtype))

        # Skip final-state PDGs outside catalog
        fpdg_t = raw["final_pdg"]
        fmask_t = raw["final_mask"].bool()
        bad_codes = sorted(set(int(x) for x in fpdg_t[fmask_t].tolist()) - known)
        if bad_codes:
            bad_m = torch.zeros(len(fpdg_t), dtype=torch.bool)
            for c_bad in bad_codes:
                hit = ((fpdg_t == c_bad) & fmask_t).any(1)
                stats["species_skipped"][str(c_bad)] = stats["species_skipped"].get(str(c_bad), 0) + int(hit.sum())
                bad_m |= hit
            stats["species_cut"] += int(bad_m.sum())
            keep_sp = (~bad_m).nonzero().flatten()
            if not len(keep_sp):
                continue
            raw = subset_rows(raw, keep_sp)

        cat.nuclear_support.validate_initial(raw)
        t = convert_rows_pack(E, raw, stats, high_e=high_e)
        if t is not None:
            t["zp_raw_weight"] = torch.tensor([float(wsel[pos[int(r)]]) for r in t["source_row_id"].tolist()], dtype=torch.float64)
            if e0_col:
                t["zp_E0"] = torch.tensor([float(esel[pos[int(r)]]) for r in t["source_row_id"].tolist()], dtype=torch.float64)
            tabs.append(t)

    if not tabs:
        stats.update(rows_out=0)
        return None, stats
    tab = {k: torch.cat([x[k] for x in tabs]) for k in tabs[0]}
    e0 = tab["initial_p4"][:, 0, 0]
    stats.update(rows_out=int(len(e0)), max_E0=float(e0.max()), min_E0=float(e0.min()), rows_9_10=int(((e0 >= 9.0) & (e0 < 10.0)).sum()))
    if not high_e:
        assert stats["rows_9_10"] == 0 and stats["max_E0"] < 9.0, "energy exclusion violated"
    return tab, stats
