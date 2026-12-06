"""Opt-in adapter for expanded physical remnant IDs with frozen final V2 C and K."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Callable

import torch


def require(value, message):
    if not bool(value):
        raise ValueError(message)


def subset(rows, indices, n):
    return {k: v[indices] for k, v in rows.items() if torch.is_tensor(v) and v.ndim and len(v) == n}


def resolve_catalog(topo):
    """Build the one registered remnant envelope from native C class IDs."""
    import lb65
    from .catalog import build_catalog

    tables = topo.tables()
    stock = {"pdg": tables.pdg.detach().cpu(), "reference_mass": tables.ref.detach().cpu()}
    return build_catalog(stock, lb65.PARTICLE_Q)


@torch.no_grad()
def v12_identity_table(m, stock, catalog):
    """Apply the frozen V12 property/role encoder to the actual appended nuclei."""
    from nutmeg.data.vocab import make_dynamic_nucleus_properties

    catalog = catalog if isinstance(catalog, Mapping) else vars(catalog)
    first = len(stock)
    table = m.catalog.table
    dev = stock.device
    masses = catalog["ref"][first:].detach().cpu().tolist()
    codes = catalog["pdg"][first:].detach().cpu().tolist()
    az = catalog["q"][first:, :2].detach().cpu().tolist()
    require(len(codes) > 0, "Expanded catalog has no additional physical identity")
    records = [
        make_dynamic_nucleus_properties(A, Z, mass).encoded(
            schema_version=table.property_schema_version
        )
        for (Z, A), mass in zip(az, masses, strict=True)
    ]
    properties = torch.tensor(records, dtype=m.catalog.properties.dtype, device=dev)
    ids = torch.tensor([table.encode_pdg(p) for p in codes], dtype=torch.long, device=dev)
    roles = torch.full_like(ids, 2)
    embedding = m.identity_projection(
        torch.cat((m.species_encoder(ids, properties), m.role_embedding(roles)), -1)
    )
    require(torch.isfinite(embedding).all(), "Expanded physical V12 identity is nonfinite")
    return torch.cat((stock, embedding.to(stock)), dim=0)


def k_input_builder(stock_build, m, stock_table, catalog):
    """Return an opt-in native FS encoder builder. K class-only internals use safe aliases."""
    catalog = catalog if isinstance(catalog, Mapping) else vars(catalog)
    identity = v12_identity_table(m, stock_table, catalog)
    aliases = catalog["proxy_class"].to(stock_table.device).long()
    n = len(stock_table)

    def prepare(m_arg, table, rows, width):
        classes = rows["classes"].long()
        if not bool((classes >= n).any()):
            return stock_build(m_arg, table, rows, width)
        require(
            table.data_ptr() == stock_table.data_ptr(),
            "Opt-in builder attached to different stock V12 table",
        )
        bt, enc, M = stock_build(m_arg, identity, rows, width)
        physical = bt["classes"]
        return (
            dict(
                bt, physical_classes=physical, classes=aliases[physical.long()].to(physical.dtype)
            ),
            enc,
            M,
        )

    return prepare


def physical_c_rows(bt):
    """Recover actual physical labels before C loss when K has stock-index aliases."""
    if "physical_classes" not in bt:
        return bt
    return dict(bt, classes=bt["physical_classes"])


def tensor_rows(rows, device):
    return {k: v.to(device) for k, v in rows.items() if torch.is_tensor(v)}


@dataclass
class OpenRemnant91:
    """Native physical catalog and V12 features, with stock-size K chooser internals."""

    runtime: object
    k: torch.nn.Module
    c: torch.nn.Module
    catalog: dict
    row_builder: Callable

    def __post_init__(self):
        self.catalog = self.catalog if isinstance(self.catalog, Mapping) else vars(self.catalog)
        dev = self.runtime.device
        self.pdg_table = self.catalog["pdg"].to(dev).long()
        self.q_table = self.catalog["q"].to(dev).long()
        self.nucleus = self.catalog["nuc"].to(dev).bool()
        self.proxy = self.catalog["proxy_class"].to(dev).long()
        self.references = self.catalog["ref"].to(dev).double()
        self.ground_allowed = self.catalog["ground_allowed"].to(dev).bool()
        self.continuum_min = self.catalog["continuum_min"].to(dev).double()
        self.legacy_count = int(self.runtime.table.shape[0])
        require(
            torch.equal(
                self.proxy[: self.legacy_count], torch.arange(self.legacy_count, device=dev)
            ),
            "The adapter cannot remap any frozen class",
        )
        require(
            torch.equal(
                self.pdg_table[: self.legacy_count], self.runtime.m.catalog.pdg.to(dev).long()
            ),
            "Stock K and expanded C PDG tables differ",
        )
        new = self.proxy[self.legacy_count :]
        require(
            ((new >= 0) & (new < self.legacy_count)).all() and self.nucleus[new].all(),
            "A new remnant must have a valid supported nuclear K proxy",
        )
        require(
            self.nucleus[self.legacy_count :].all(), "Only nuclear remnant entries may be appended"
        )
        self.k_builder = k_input_builder(
            self.runtime.FS.enc_inputs_mb, self.runtime.m, self.runtime.table, self.catalog
        )

    @property
    def device(self):
        return self.runtime.device

    def _row_identity(self, source):
        rows = tensor_rows(source, self.device)
        classes, mask = rows["classes"].long(), rows["slot_mask"].bool()
        n = mask.sum(1)
        j = torch.arange(mask.shape[1], device=self.device)
        require(
            (n > 1).all() and (mask == (j < n[:, None])).all(),
            "Expected packed event ending in a remnant",
        )
        require(
            ((classes >= 0) & (classes < len(self.proxy))).all(),
            "Physical class outside resolved catalog",
        )
        rem = n - 1
        a = torch.arange(len(classes), device=self.device)
        new = (classes >= self.legacy_count) & mask
        require(
            (~new | (j == rem[:, None])).all(),
            "Unseen nucleus may only occupy the dependent remnant slot",
        )
        require(
            self.nucleus[classes[a, rem]].all(), "Every row requires a physical nuclear remnant"
        )
        require(
            ((rows["initial_p4"][:, 0, 0] >= 0.2) & (rows["initial_p4"][:, 0, 0] < 9.0)).all(),
            "Outside the registered incoming energy support",
        )
        if bool(new.any()):
            self._validate_new_mass(rows, classes, new)
        return rows, classes, mask, rem

    def _validate_new_mass(self, rows, classes, new):
        c = classes[new]
        mode = rows["modes"][new].long()
        ref = self.references[c]
        require(
            ((mode == 0) | (mode == 1)).all()
            and torch.equal(rows["variable"][new].bool(), mode == 1),
            "Expanded physical remnant mode and variable flag disagree",
        )
        require(
            ((mode == 1) | self.ground_allowed[c]).all(),
            "Unbound/unknown new nucleus cannot use ground mode",
        )
        require(
            torch.equal(rows["reference"][new].double(), ref),
            "Wrong physical remnant reference mass",
        )
        rows_from_source = new.nonzero(as_tuple=True)[0]
        tables = self.c.tables()
        energy = tables.energy(rows["W"][rows_from_source].double())
        lower = tables.continuum_floor(c, energy)
        expected = torch.where(mode == 1, lower, ref)
        require(
            torch.equal(rows["fixed_mass64"][new].double(), expected)
            and torch.equal(rows["mass_lower"][new].double(), expected),
            "New remnant physical support does not match expanded C",
        )

    def _prepare_k(self, source):
        rows, classes, mask, _ = self._row_identity(source)
        width = int(mask.sum(1).max())
        bt, enc, width = self.k_builder(self.runtime.m, self.runtime.table, rows, width)
        physical = classes[:, :width]
        return bt, enc, width, physical, mask[:, :width]

    def pdg(self, rows):
        c = rows["classes"].long().to(self.device)
        return self.pdg_table[c].masked_fill(~rows["slot_mask"].to(self.device).bool(), 0)

    @torch.no_grad()
    def draw_k(self, rows, seed):
        """Return every attempt and also native emitted-order physical rows for scoring."""
        from night_chart import generated_groups
        from night_draws.support import signed_mass_margin
        from eval24 import to_lab

        bt, enc, M, physical, mask = self._prepare_k(rows)
        K = self.k
        g = [torch.Generator(device=self.device).manual_seed(seed + i) for i in range(3)]
        p, st = K.sample(enc, self.runtime.C.chart(bt, M), g[0], g[1], gen_c63=g[2])
        b = len(p)
        n = mask.sum(1)
        a = torch.arange(b, device=self.device)
        perm = st["c63_perm"].long()
        safe = perm.clamp(0, M - 1)
        placed = torch.arange(M, device=self.device)[None].expand(b, M)
        roster = (perm.sort(1).values == placed).all(1) & (perm[a, n - 1] == n - 1)
        roster &= ((self.proxy[physical.gather(1, safe)] == st["c63_cls"].long()) | ~mask).all(1)
        cls = physical.gather(1, safe)
        pdg = self.pdg_table[cls].masked_fill(~mask, 0)
        remm = p[a, n - 1].double()
        var = bt["variable"][a, n - 1].bool()
        floor = bt["mass_lower"][a, n - 1].double()
        support = (~var | (signed_mass_margin(remm, floor) > 0)) & (remm[:, 0] > 0)
        finite = (torch.isfinite(p).all(2) | ~mask).all(1)
        positive = ((p[..., 0] > 0) | ~mask).all(1)
        fixed = bt["fixed_mass64"].gather(1, safe).double()
        var_all = bt["variable"].gather(1, safe).bool()
        shell = (
            (
                (
                    p[..., 0].double().square()
                    - p[..., 1:].double().square().sum(2)
                    - fixed.square()
                ).abs()
                <= 2e-8
            )
            | ~mask
            | var_all
        ).all(1)
        ledger = (self.q_table[cls] * mask[..., None]).sum(1)
        exact = (ledger == ledger.new_tensor((18, 40, 0, 1))).all(1)
        cm_total = p.double().masked_fill(~mask[..., None], 0.0).sum(1)
        residual = cm_total.clone()
        residual[:, 0] -= bt["W"].double()
        close = residual.abs().amax(1)
        lab = to_lab(p.double(), bt["P"], bt["basis"]).masked_fill(~mask[..., None], 0.0)
        incoming = bt["initial_p4"].double().sum(1)
        lab_close = (lab.sum(1) - incoming).abs().amax(1)
        lab_pos = ((lab[..., 0] > 0) | ~mask).all(1)
        layout = generated_groups.layout(st)[2]
        flags = dict(
            native=st["fail"].bool(),
            nonfinite=~finite,
            roster=~roster,
            remnant_support=~support,
            positive_energy=~positive,
            on_shell=~shell,
            ledger=~exact,
            closure=~(close <= 1e-9),
            lab_closure=~(lab_close <= 1e-9),
            lab_positive_energy=~lab_pos,
            group_layout=~layout,
            vm_exhausted=st["vm_exhausted"] > 0,
        )
        fail = torch.stack(tuple(flags.values())).any(0)
        valid = (~fail).nonzero().flatten()
        scored = None
        if len(valid):
            scored = generated_groups.emission_rows(
                subset(bt, valid, b), p[valid], subset(st, valid, b)
            )
            scored["classes"] = cls[valid].to(bt["classes"].dtype)
        return dict(
            p4_cm=p,
            p4_lab=lab,
            lab_closure_max_abs_GeV=lab_close,
            physical_classes=cls,
            pdg=pdg,
            slot_mask=mask,
            flags=flags,
            fail=fail,
            valid=valid,
            scored_rows=scored,
            input_p4=bt["initial_p4"],
            frame_p4=bt["P"],
            frame_basis=bt["basis"],
            ledger=ledger,
            closure_max_abs_GeV=close,
            stats=st,
            requested_physical_classes=physical,
            k_proxy_classes=bt["classes"].long(),
        )

    def score(self, rows):
        """Strict teacher forcing. Return native C and K likelihoods and the geometry mask."""
        from night_chart import generated_groups

        source, classes, mask, rem = self._row_identity(rows)
        c, terms = self.c.nll_rows(source)
        ledger = (self.q_table[classes] * mask[..., None]).sum(1)
        dep = classes[torch.arange(len(rem), device=self.device), rem]
        outgoing = ledger - self.q_table[dep]
        residual = ledger.new_tensor((18, 40, 0, 1)) - outgoing
        ledger_ok = self.c.tables().remnant(residual) == dep
        c = torch.where(ledger_ok, c, torch.inf)
        bt, enc, M, _, _ = self._prepare_k(source)
        if "g61_top" in bt and "g61_sub" in bt:
            with generated_groups.builder_capacity(bt):
                geo = self.runtime.geometry(bt, M)
        else:
            geo = self.runtime.geometry(bt, M)
        result = torch.full((len(c),), torch.inf, dtype=torch.float64, device=self.device)
        valid = geo["row_ok"] & torch.isfinite(c)
        if bool(valid.any()):
            # Geometry carries packed group indices. Only score the full supplied batch when
            # all rows qualify, or rebuild geometry on the eligible rows.
            if not bool(valid.all()):
                keep = valid.nonzero().flatten()
                eligible = subset(source, keep, len(c))
                bb, ee, ww, _, _ = self._prepare_k(eligible)
                if "g61_top" in bb and "g61_sub" in bb:
                    with generated_groups.builder_capacity(bb):
                        gg = self.runtime.geometry(bb, ww)
                else:
                    gg = self.runtime.geometry(bb, ww)
                require(
                    gg["row_ok"].all(), "Geometry validity changed while isolating failed attempts"
                )
                fit, _ = self.k.nll(ee, gg)
                result[keep] = fit
            else:
                result, _ = self.k.nll(enc, geo)
        good = valid & torch.isfinite(result)
        return dict(
            c_nll=c,
            k_nll=result,
            joint_nll=c + result,
            valid=good,
            geometry=geo["row_ok"],
            ledger_ok=ledger_ok,
            c_terms=terms,
        )

    def training_loss(self, rows):
        """Opt-in differentiable C+K fit term on complete, admitted training rows."""
        result = self.score(rows)
        require(
            result["valid"].all(),
            "At least one supplied training row is outside expanded C/K support",
        )
        return result["joint_nll"].mean()

    @torch.no_grad()
    def sample(self, rows, seed):
        """Native free-s C with expanded strict support, followed by adapted K."""
        gen = torch.Generator(device=self.device).manual_seed(seed)
        native, top = native_c_sample(self.c, tensor_rows(rows, self.device), gen)
        live = (~top["dead"]).nonzero().flatten()
        draw = None
        if len(live):
            before = subset(native, live, len(top["dead"]))
            created = subset(top, live, len(top["dead"]))
            physical = self.row_builder(before, created)
            draw = self.draw_k(physical, seed + 1)
        return dict(c=top, source_indices=live, k=draw)


@torch.no_grad()
def native_c_sample(c, rows, gen):
    """Use native free-s row preparation and retain the complete native C probability tape."""
    import topo76
    from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
    from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context
    from night_draws.exact_topology import _row_context

    def rebuilt(s):
        return topo76.rows_with_s(rows, s.to(rows["W"].device), brc_kmag, scalar_context)

    def prepare(s):
        return {k: v.to(c.cls.weight.device) for k, v in topo76.init_features(rebuilt(s)).items()}

    token = _row_context.set((c, prepare))
    try:
        top = c.sample(topo76.init_features(rows), gen, free_s=True)
    finally:
        _row_context.reset(token)
    return rebuilt(top["s"]), top


def native_load(path, device="cuda"):
    """Resolve a V2 arm on its native immutable runtime before any open support."""
    import os
    import sys

    import eval91
    from runtime91 import Runtime

    model, info = eval91.open_model(str(path), dev=device, for_open_remnant=True)
    c = info["topo"]
    contract = info["contract"]
    require(
        contract.get("az91", {}).get("mode") == "vm" and getattr(c, "exact_topology91", None),
        "Expanded-remnant runtime requires native strict V2",
    )
    r = Runtime.__new__(Runtime)
    r.device = torch.device(device)
    r.T, r.C, r.m, r.table = (info[k] for k in ("T", "C", "m", "table"))
    r.FS, r.GF = (eval91.mdl65._CACHE[k] for k in ("FS", "GF"))
    r.rule, r.switch = r.C.rule_of(r.T.CONFIG), r.C.switch_of(r.T.CONFIG)
    import t29

    paths = (t29.T24, os.path.join(t29.T24, "source"))
    for value in paths:
        if value not in sys.path:
            sys.path.insert(0, value)
    model._val59 = True
    model.cmp_eps = 0.0
    return r, model, c, info


def from_native(runtime, k, c, catalog=None):
    """Install expanded C and the physical K adapter on one already loaded V2 pair."""
    from .composition import build_rows, install

    catalog = resolve_catalog(c) if catalog is None else catalog
    install(c, catalog)
    return OpenRemnant91(runtime, k, c, catalog, lambda rows, out: build_rows(c, rows, out))


def load_arm(path, device="cuda"):
    """Open the experimental V2 generator through its explicit opt-in entrypoint."""
    r, k, c, info = native_load(path, device)
    return from_native(r, k, c), info
