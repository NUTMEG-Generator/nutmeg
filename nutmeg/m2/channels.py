"""Physical reaction channels, target metadata, and unified open nuclear catalog."""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path

import torch

# Exact target PDGs and standardized rest masses (GeV), verified identical
# across all 9 NUISANCE H5 v2 configurations and our GENIE banks.
ARGON = 1000180400
CARBON = 1000060120
OXYGEN = 1000080160
PROTON = 2212
NEUTRON = 2112

NUCLEON_ENERGY_MAX_GEV = math.hypot(0.9395654204788153, 1.0)
RECOIL_TOLERANCE_GEV = 5e-5
ELECTRON_MASS_GEV = 0.00051099895

DEFAULT_E_LO = 0.2
DEFAULT_E_HI = 9.0
STOCK_CONTINUUM_FLOOR_E_REF_GEV = DEFAULT_E_HI
STREAM_A_E_LO = 0.11
MAX_ALLOWED_E_HI = 9.0
LEGACY_GENIE_E_HI_CAP = 8.0
HIGH_E_MAX_E_HI = 50.0


def _mapping_allows_high_e(source: Mapping | None) -> bool:
    """Return True iff ``source`` explicitly opts into high-E (>9 GeV) support."""
    if not isinstance(source, Mapping):
        return False
    containers: list[Mapping] = []
    if isinstance(source.get("contract"), Mapping):
        containers.append(source["contract"])
    if isinstance(source.get("energy_support"), Mapping):
        containers.append(source["energy_support"])
    containers.append(source)
    for obj in containers:
        if obj.get("allow_high_e_beyond_9_gev") is True:
            return True
        cap = obj.get("legacy_e_hi_cap")
        if cap is not None:
            try:
                cap_f = float(cap)
            except (TypeError, ValueError):
                continue
            if math.isfinite(cap_f) and cap_f <= LEGACY_GENIE_E_HI_CAP + 1e-12:
                return True
    return False


def resolve_energy_support(
    source: Mapping | None = None,
    *,
    default_e_lo: float = DEFAULT_E_LO,
    default_e_hi: float = DEFAULT_E_HI,
    allow_high_e_beyond_9_gev: bool | None = None,
) -> tuple[float, float]:
    """Resolve global projectile-energy support ``(e_lo, e_hi)`` in GeV from a plan/registry/contract/checkpoint.

    Legacy artifacts lacking explicit ``e_lo``/``e_hi`` default to ``(DEFAULT_E_LO=0.2, DEFAULT_E_HI=9.0)``.
    Enforces strict ``9-10 GeV`` exclusion (``e_hi <= 9.0 GeV``) unless high-E support (up to
    ``HIGH_E_MAX_E_HI = 50.0 GeV``) is explicitly opted in via ``allow_high_e_beyond_9_gev=True`` or
    explicit high-E metadata (``allow_high_e_beyond_9_gev: True`` or ``legacy_e_hi_cap <= 8.0``) on ``source``.
    """
    e_lo = float(default_e_lo)
    e_hi = float(default_e_hi)
    if isinstance(source, Mapping):
        candidates: list[Mapping] = []
        if isinstance(source.get("contract"), Mapping):
            candidates.append(source["contract"])
        if isinstance(source.get("energy_support"), Mapping):
            candidates.append(source["energy_support"])
        candidates.append(source)
        found_lo = False
        found_hi = False
        for obj in candidates:
            if not found_lo:
                for k in ("e_lo", "E_lo"):
                    if obj.get(k) is not None:
                        e_lo = float(obj[k])
                        found_lo = True
                        break
            if not found_hi:
                for k in ("e_hi", "E_hi"):
                    if obj.get(k) is not None:
                        e_hi = float(obj[k])
                        found_hi = True
                        break
    allow_hi = _mapping_allows_high_e(source) if allow_high_e_beyond_9_gev is None else bool(allow_high_e_beyond_9_gev)
    if not (math.isfinite(e_lo) and math.isfinite(e_hi)):
        raise ValueError(f"Non-finite energy support: e_lo={e_lo}, e_hi={e_hi}")
    if e_lo <= 0.0 or e_lo >= e_hi:
        raise ValueError(f"Invalid energy support: require 0 < e_lo < e_hi, got ({e_lo}, {e_hi})")
    if allow_hi:
        if e_hi > HIGH_E_MAX_E_HI + 1e-12:
            raise ValueError(
                f"Projectile energy upper bound e_hi={e_hi} GeV exceeds maximum supported {HIGH_E_MAX_E_HI} GeV"
            )
    elif e_hi > MAX_ALLOWED_E_HI + 1e-12:
        raise ValueError(
            f"Projectile energy upper bound e_hi={e_hi} GeV violates strict 9-10 GeV exclusion (max {MAX_ALLOWED_E_HI} GeV)"
        )
    return e_lo, e_hi


def resolve_world_energy_support(
    world: Mapping,
    *,
    default_e_lo: float = DEFAULT_E_LO,
    default_e_hi: float = DEFAULT_E_HI,
    allow_high_e_beyond_9_gev: bool = False,
) -> tuple[float, float]:
    """Resolve per-world projectile-energy support ``(e_lo_w, e_hi_w)`` clamped inside global ``[default_e_lo, default_e_hi]``."""
    e_lo_g, e_hi_g = resolve_energy_support(
        None,
        default_e_lo=default_e_lo,
        default_e_hi=default_e_hi,
        allow_high_e_beyond_9_gev=allow_high_e_beyond_9_gev,
    )
    st = world.get("s_term") if isinstance(world.get("s_term"), Mapping) else {}
    e_lo_w: float | None = None
    e_hi_w: float | None = None

    for container in (world, st):
        if e_lo_w is None:
            for k in ("e_lo_w", "e_lo", "E_lo"):
                if container.get(k) is not None:
                    e_lo_w = float(container[k])
                    break
        if e_hi_w is None:
            for k in ("e_hi_w", "e_hi", "E_hi"):
                if container.get(k) is not None:
                    e_hi_w = float(container[k])
                    break

    sup = st.get("support")
    if isinstance(sup, (list, tuple)) and len(sup) == 2:
        if e_lo_w is None and sup[0] is not None:
            e_lo_w = float(sup[0])
        if e_hi_w is None and sup[1] is not None:
            e_hi_w = float(sup[1])

    lo_val = e_lo_g if e_lo_w is None else max(e_lo_g, float(e_lo_w))
    hi_val = e_hi_g if e_hi_w is None else min(e_hi_g, float(e_hi_w))
    max_hi = HIGH_E_MAX_E_HI if allow_high_e_beyond_9_gev else MAX_ALLOWED_E_HI
    if e_hi_w is not None and float(e_hi_w) > max_hi + 1e-12:
        raise ValueError(
            f"World {world.get('id', '?')} upper bound e_hi_w={e_hi_w} GeV violates "
            + (f"max high-E bound ({HIGH_E_MAX_E_HI} GeV)" if allow_high_e_beyond_9_gev else "strict 9-10 GeV exclusion")
        )
    if lo_val >= hi_val:
        raise ValueError(
            f"World {world.get('id', '?')} has empty energy support [{lo_val}, {hi_val}) inside [{e_lo_g}, {e_hi_g})"
        )
    return lo_val, hi_val


@dataclass(frozen=True)
class TargetSpec:
    pdg: int
    name: str
    A: int
    Z: int
    mass: float
    free: bool
    allow_null_residual: bool

    def support_s(self, e_lo: float = DEFAULT_E_LO, e_hi: float = DEFAULT_E_HI, proj_mass: float = 0.0) -> tuple[float, float]:
        s_lo = proj_mass * proj_mass + self.mass * self.mass + 2.0 * self.mass * float(e_lo)
        s_hi = proj_mass * proj_mass + self.mass * self.mass + 2.0 * self.mass * float(e_hi)
        return s_lo, s_hi


TARGET_INFO: dict[int, TargetSpec] = {
    ARGON: TargetSpec(
        pdg=ARGON,
        name="Ar40",
        A=40,
        Z=18,
        mass=37.21552658081055,
        free=False,
        allow_null_residual=False,
    ),
    CARBON: TargetSpec(
        pdg=CARBON,
        name="C12",
        A=12,
        Z=6,
        mass=11.1748628616333,
        free=False,
        allow_null_residual=True,
    ),
    OXYGEN: TargetSpec(
        pdg=OXYGEN,
        name="O16",
        A=16,
        Z=8,
        mass=14.89508056640625,
        free=False,
        allow_null_residual=True,
    ),
    PROTON: TargetSpec(
        pdg=PROTON,
        name="p",
        A=1,
        Z=1,
        mass=0.9382720589637756,
        free=True,
        allow_null_residual=True,
    ),
    NEUTRON: TargetSpec(
        pdg=NEUTRON,
        name="n",
        A=1,
        Z=0,
        mass=0.9395654201507568,
        free=True,
        allow_null_residual=True,
    ),
}

# All 18 NUISANCE neutrino (projectile, target) channels.
NUISANCE_CHANNELS: dict[str, tuple[int, int]] = {
    "nu14_Ar40": (14, ARGON),
    "nu-14_Ar40": (-14, ARGON),
    "nu12_Ar40": (12, ARGON),
    "nu-12_Ar40": (-12, ARGON),
    "nu14_C12": (14, CARBON),
    "nu-14_C12": (-14, CARBON),
    "nu12_C12": (12, CARBON),
    "nu-12_C12": (-12, CARBON),
    "nu14_O16": (14, OXYGEN),
    "nu-14_O16": (-14, OXYGEN),
    "nu12_O16": (12, OXYGEN),
    "nu-12_O16": (-12, OXYGEN),
    "nu14_p": (14, PROTON),
    "nu-14_p": (-14, PROTON),
    "nu12_p": (12, PROTON),
    "nu-12_p": (-12, PROTON),
    "nu14_n": (14, NEUTRON),
    "nu-14_n": (-14, NEUTRON),
}

# Full channel table including electron-scattering channels for unified M2 compatibility.
CHANNELS: dict[str, tuple[int, int]] = {
    **NUISANCE_CHANNELS,
    "e11_Ar40": (11, ARGON),
    "e11_C12": (11, CARBON),
    "e11_O16": (11, OXYGEN),
    "e11_p": (11, PROTON),
}

# Default sampling weights across the 18 NUISANCE neutrino channels (sum == 1.0):
# - nu14_Ar40 anchor: 28% (carries our GENIE tuneA + tuneA_dial + hf_qel + no_res + all 9 NUISANCE)
# - Other 3 Ar40 flavors: 6.0% each (18%)
# - C12 x 4 flavors: 5.5% each (22%)
# - O16 x 4 flavors: 5.5% each (22%)
# - H1 proton x 4 flavors: 3.0% (nu14/nu-14) + 1.5% (nu12/nu-12) (9%)
# - Free neutron x 2 flavors: 0.5% each (1%)
DEFAULT_CHANNEL_WEIGHTS: dict[str, float] = {
    "nu14_Ar40": 0.280,
    "nu-14_Ar40": 0.060,
    "nu12_Ar40": 0.060,
    "nu-12_Ar40": 0.060,
    "nu14_C12": 0.055,
    "nu-14_C12": 0.055,
    "nu12_C12": 0.055,
    "nu-12_C12": 0.055,
    "nu14_O16": 0.055,
    "nu-14_O16": 0.055,
    "nu12_O16": 0.055,
    "nu-12_O16": 0.055,
    "nu14_p": 0.030,
    "nu-14_p": 0.030,
    "nu12_p": 0.015,
    "nu-12_p": 0.015,
    "nu14_n": 0.005,
    "nu-14_n": 0.005,
}

# Default shard counts (1M rows per shard, or 500k for minor free-nucleon channels) -> ~53M unique rows total.
DEFAULT_CHANNEL_ROWS: dict[str, int] = {
    "nu14_Ar40": 16_000_000,
    "nu-14_Ar40": 3_000_000,
    "nu12_Ar40": 3_000_000,
    "nu-12_Ar40": 3_000_000,
    "nu14_C12": 3_000_000,
    "nu-14_C12": 3_000_000,
    "nu12_C12": 3_000_000,
    "nu-12_C12": 3_000_000,
    "nu14_O16": 3_000_000,
    "nu-14_O16": 3_000_000,
    "nu12_O16": 3_000_000,
    "nu-12_O16": 3_000_000,
    "nu14_p": 1_000_000,
    "nu-14_p": 1_000_000,
    "nu12_p": 500_000,
    "nu-12_p": 500_000,
    "nu14_n": 500_000,
    "nu-14_n": 500_000,
}

# Explicitly forbidden pseudo-remnant PDG from GENIEv3_G18_10c INCL++ (25 events in NUISANCE).
FORBIDDEN_PDGS = frozenset({999990010})


def cc_lepton_pdg(projectile: int) -> int | None:
    """Outgoing charged-lepton PDG identifying CC events for a neutrino projectile."""
    return {14: 13, -14: -13, 12: 11, -12: -11}.get(int(projectile))


def lepton_family_codes(projectile: int) -> tuple[int, int]:
    """|PDG| pair of the primary outgoing lepton family for en50._LEP / K91 charts."""
    ap = abs(int(projectile))
    if ap in (11, 12):
        return (11, 12)
    if ap in (13, 14):
        return (13, 14)
    raise ValueError(f"Unsupported projectile PDG for lepton family: {projectile}")


def projectile_mass(projectile: int) -> float:
    return ELECTRON_MASS_GEV if abs(int(projectile)) == 11 else 0.0


def channel_support(channel: str, e_lo: float = DEFAULT_E_LO, e_hi: float = DEFAULT_E_HI) -> dict:
    proj, tgt = CHANNELS[channel]
    spec = TARGET_INFO[tgt]
    m1 = 0.0  # H5 reference banks store E = pz for massless neutrino and ultra-relativistic e-
    s_lo, s_hi = spec.support_s(e_lo=e_lo, e_hi=e_hi, proj_mass=m1)
    return dict(
        channel=channel,
        projectile=proj,
        target=tgt,
        m1=m1,
        m2=spec.mass,
        E_lo=float(e_lo),
        E_hi=float(e_hi),
        s_lo=s_lo,
        s_hi=s_hi,
        frame="target_rest",
    )


def append_light_remnants(catalog):
    """Append A=1 light effective residuals (n=2112, p=2212) as role-2 classes."""
    codes = (2112, 2212)
    ordinary = torch.stack([(catalog.pdg == pdg).nonzero()[0, 0] for pdg in codes])
    new_classes = torch.arange(len(catalog.pdg), len(catalog.pdg) + len(codes))
    az = catalog.azcls.clone()
    if not bool((az[1, :2] < 0).all()):
        raise ValueError("Light remnants already present in azcls")
    az[1, :2] = new_classes
    return replace(
        catalog,
        pdg=torch.cat((catalog.pdg, catalog.pdg[ordinary])),
        ref=torch.cat((catalog.ref, catalog.ref[ordinary])),
        q=torch.cat((catalog.q, catalog.q[ordinary])),
        nuc=torch.cat((catalog.nuc, torch.ones(2, dtype=torch.bool))),
        azcls=az,
        nucA=torch.cat((catalog.nucA, torch.ones(2, dtype=torch.long))),
        nucZ=torch.cat((catalog.nucZ, torch.arange(2, dtype=torch.long))),
        nucCls=torch.cat((catalog.nucCls, new_classes)),
        nucRef=torch.cat((catalog.nucRef, catalog.ref[ordinary])),
        continuum_min=torch.cat((catalog.continuum_min, torch.zeros(2, dtype=torch.double))),
        ground_allowed=torch.cat((catalog.ground_allowed, torch.ones(2, dtype=torch.bool))),
        proxy_class=torch.cat((catalog.proxy_class, ordinary)),
        mass_source=catalog.mass_source + ("stock_nucleon_mass",) * 2,
        reachable=catalog.reachable + ((1, 0), (1, 1)),
    )


def append_nue_particle(catalog):
    """Append ordinary nu_e (PDG=12, role=0, mass=0, q=(0,0,+1,0)) to the unified open catalog.

    Stock V12 nu_mu-Ar40 catalog includes -12 (anti-nu_e), 14 (nu_mu), -14 (anti-nu_mu),
    11, -11, 13, -13, but omitted 12 (nu_e). Appending 12 with proxy_class = cls(-12)
    gives full CC + NC support for all four neutrino flavors while keeping K91's stock
    en50._LEP e-family lepton chart (|PDG| in {11, 12}) 100% consistent.
    """
    m12 = ((catalog.pdg == -12) & ~catalog.nuc).nonzero().flatten()
    if len(m12) != 1:
        raise ValueError(f"Expected 1 ordinary -12 class in catalog, found {len(m12)}")
    proxy_idx = m12[0:1]
    return replace(
        catalog,
        pdg=torch.cat((catalog.pdg, torch.tensor([12], dtype=catalog.pdg.dtype))),
        ref=torch.cat((catalog.ref, torch.tensor([0.0], dtype=catalog.ref.dtype))),
        q=torch.cat((catalog.q, torch.tensor([[0, 0, 1, 0]], dtype=catalog.q.dtype))),
        nuc=torch.cat((catalog.nuc, torch.tensor([False], dtype=torch.bool))),
        continuum_min=torch.cat((catalog.continuum_min, torch.tensor([0.0], dtype=catalog.continuum_min.dtype))),
        ground_allowed=torch.cat((catalog.ground_allowed, torch.tensor([True], dtype=torch.bool))),
        proxy_class=torch.cat((catalog.proxy_class, proxy_idx.to(catalog.proxy_class.dtype))),
        mass_source=catalog.mass_source + ("massless_neutrino_nue",),
    )


def compute_closure_rank(pdg: torch.Tensor, ref: torch.Tensor, nuc: torch.Tensor) -> torch.Tensor:
    """Compute exact integer rank matching full_event_cm_targets dependent/closure-slot order.

    Training shards built via ``full_event_cm_targets.build_targets`` / ``pack_complete_topology``
    always place the active slot maximizing ``(is_nuclear_remnant, reference_mass, pdg)`` at the
    final closure slot ``n - 1`` (which K91's free chooser holds fixed). Padding index ``0`` gets
    rank ``-1`` so active particles always outrank padding.
    """
    pdg_cpu = pdg.detach().cpu().long()
    ref_cpu = ref.detach().cpu().double()
    nuc_cpu = nuc.detach().cpu().bool()
    n_cls = int(pdg_cpu.numel())
    rank = torch.full((n_cls,), -1, dtype=torch.long)
    if n_cls <= 1:
        return rank
    keys = [
        (int(nuc_cpu[i].item()), float(ref_cpu[i].item()), int(pdg_cpu[i].item()), i)
        for i in range(1, n_cls)
    ]
    keys.sort()
    for r_idx, (_, _, _, cid) in enumerate(keys):
        rank[cid] = r_idx
    return rank


_UNIFIED_CATALOG_CACHE: dict | None = None


def stock_argon_continuum_floor(
    a: torch.Tensor,
    *,
    energy_max: float = STOCK_CONTINUUM_FLOOR_E_REF_GEV,
) -> torch.Tensor:
    """Exact V12 stock Ar40 IdentityCatalog.mode_value[:, 1] continuum lower bound.

    Matches ``NuclearRemovalSupport.mass_floor(A, 9.0)`` in
    ``nutmeg/data/full_event_cm_nuclear_support.py`` to 0.0 ULP using the float64
    Ar40 ground mass (37.21552621572881 GeV). Non-zero exclusively for ``A in [33, 40]``.
    """
    from ..data.ordered_cm_phase_space import lookup_remnant_ground_mass

    ar40_mass = float(
        lookup_remnant_ground_mass(
            torch.tensor(40), torch.tensor(18), dtype=torch.float64
        ).ground_mass_GeV
    )
    a_f = a.to(dtype=torch.float64)
    e_max = float(energy_max)
    lab_floor = (
        ar40_mass - (40.0 - a_f) * NUCLEON_ENERGY_MAX_GEV - RECOIL_TOLERANCE_GEV
    ).clamp_min(0.0)
    span = ar40_mass + 2.0 * e_max - lab_floor
    return (lab_floor.square() - span.square()).clamp_min(0.0).sqrt()


def build_unified_open_catalog(*, force_rebuild: bool = False) -> dict:
    """Build the unified open nuclear catalog covering Ar40, C12, O16, A=1 residuals, and nu_e (12).

    Restores the stock V12 E = 9.0 GeV Ar40 continuum_min lower bound on the stock
    A in [33, 40] nuclear residual classes (matching IdentityCatalog.mode_value[:, 1]),
    preserves open Ar40 continuum_min=ref on stock_size..argon_open_count, appends all
    (A, Z) with A in 2..16 not already present (with target-rest floor continuum_min=0),
    appends A=1 effective residual entries (n=2112, p=2212), and appends ordinary nu_e
    (PDG=12) so all 4 neutrino flavors have complete CC + NC support. Uses v2 disk cache.
    """
    global _UNIFIED_CATALOG_CACHE
    if _UNIFIED_CATALOG_CACHE is not None and not force_rebuild:
        return _UNIFIED_CATALOG_CACHE

    from .kinematics import _standalone_cache_dir, ensure_m2_standalone_env

    ensure_m2_standalone_env()

    import lb65
    from open_remnant91 import catalog as orc

    # Ensure lb65.PARTICLE_Q registers nu_e (12) cleanly.
    lb65.PARTICLE_Q.setdefault(12, (0, 0, 1, 0))

    stock_cat_path = Path(__file__).resolve().parent / "reference" / "stock_open_catalog_v1.json"
    disk_cache: Path | None = None
    if stock_cat_path.is_file():
        raw_bytes = stock_cat_path.read_bytes()
        sig = hashlib.sha256(raw_bytes).hexdigest()[:16]
        disk_cache = _standalone_cache_dir() / f"nutmeg_unified_open_catalog_v2_{sig}.pt"
        if not force_rebuild and disk_cache.is_file():
            try:
                out = torch.load(disk_cache, map_location="cpu", weights_only=False)
                if (
                    isinstance(out, dict)
                    and "closure_rank" in out
                    and "nue_class" in out
                    and out.get("stock_continuum_floor_e_ref_gev") == float(STOCK_CONTINUUM_FLOOR_E_REF_GEV)
                ):
                    _UNIFIED_CATALOG_CACHE = out
                    return out
            except Exception:
                pass
        stock_data = json.loads(raw_bytes.decode("utf-8"))
        mapping = {
            "pdg": torch.tensor(stock_data["pdg"], dtype=torch.long),
            "reference_mass": torch.tensor(stock_data["reference_mass"], dtype=torch.float64),
        }
    else:
        from zp.build_world import _ar

        base = _ar().env("cpu")["m"].catalog
        mapping = {"pdg": base.pdg.detach().cpu(), "reference_mass": base.reference_mass.detach().cpu()}

    orig_count = len(orc.build_catalog(mapping, lb65.PARTICLE_Q).pdg)
    original_reach = orc.reachable_identities

    def extended_reachable(quanta):
        existing = original_reach(quanta)
        light_nuclei = {(a, z) for a in range(2, 17) for z in range(a + 1)}
        return existing + tuple(sorted(light_nuclei.difference(existing)))

    orc.reachable_identities = extended_reachable
    try:
        expanded = orc.build_catalog(mapping, lb65.PARTICLE_Q)
    finally:
        orc.reachable_identities = original_reach

    # Restore stock V12 role-2 Ar40 continuum lower bounds baked into
    # IdentityCatalog.mode_value[:, 1] at E_max = 9.0 GeV (strictly stock nuclear
    # residual classes in expanded.nucCls with 0 < cid < stock_size, never ordinary
    # role-0 Ar40 idx=31). Bit-identical for E <= 9.0 GeV and all A <= 32 targets;
    # prevents A in [33, 40] continuum floors from collapsing to 0 above 9.0 GeV.
    stock_nuc_mask = (expanded.nucCls > 0) & (expanded.nucCls < expanded.stock_size)
    stock_nuc_cls = expanded.nucCls[stock_nuc_mask]
    stock_nuc_a = expanded.nucA[stock_nuc_mask]
    expanded.continuum_min[stock_nuc_cls] = stock_argon_continuum_floor(stock_nuc_a).to(
        dtype=expanded.continuum_min.dtype
    )

    expanded.continuum_min[orig_count:] = 0.0
    expanded = append_light_remnants(expanded)
    expanded = append_nue_particle(expanded)
    out = vars(expanded)
    out["argon_open_count"] = orig_count
    out["nue_class"] = int(len(out["pdg"]) - 1)
    out["closure_rank"] = compute_closure_rank(out["pdg"], out["ref"], out["nuc"])
    out["stock_continuum_floor_e_ref_gev"] = float(STOCK_CONTINUUM_FLOOR_E_REF_GEV)
    if disk_cache is not None:
        try:
            tmp = disk_cache.with_suffix(f".pt.tmp{os.getpid()}")
            torch.save(out, tmp)
            os.replace(tmp, disk_cache)
        except OSError:
            pass
    _UNIFIED_CATALOG_CACHE = out
    return out
