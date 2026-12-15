"""World coverage declarations, STerms Gauss-Legendre energy quadrature, harmonisation, and rsmear.

De-vendored from ``zp/{worlds,sterm,rsmear,harmonise,loss,open_rows}.py`` with wheel-safe
``importlib.resources`` lookup of ``g4_masses.json``.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from importlib import resources
from typing import Any

import numpy as np
import torch

CAP: float = 10.0
SEL: dict[str, int] = {"incl": 0, "cc": 1}
S_MODES_LEGACY: tuple[str, ...] = ("on", "weighted", "off")
STERM_VERSION: str = "sterm-v1"
STERM_MODES: dict[str, int] = {"off": 0, "stock": 1, "weighted": 2, "flux_tilt": 3, "grid": 4, "grid_cc": 5}
S_LO, S_HI = 0.2, 9.0
DEFAULT_ORDER, DEFAULT_MAX_PANEL = 4, 0.05


@dataclass
class World:
    tag: str
    name: str
    release: str
    tune: str
    selection: str = "incl"
    s_mode: str = "on"
    weights: str = "unit"
    e_range: tuple[float, float] = (0.2, 9.0)
    aug_cc: float = 0.0
    dials: torch.Tensor | None = None
    note: str = ""

    def check(self) -> None:
        assert self.selection in SEL and self.s_mode in S_MODES_LEGACY and self.weights in ("unit", "raw"), self
        if self.dials is not None:
            assert self.weights == "raw", "dial universes are weighted by their reweighting weights"


def vocab_from_worlds(worlds: list[World]):
    names: list[str] = []
    releases: list[str] = []
    tunes: list[str] = []
    for w in worlds:
        for lst, v in ((names, w.name), (releases, w.release), (tunes, w.tune)):
            if v not in lst:
                lst.append(v)
    parts = [[names.index(w.name), releases.index(w.release), tunes.index(w.tune)] for w in worlds]
    return names, releases, tunes, parts


def capped_weights(raw: torch.Tensor, world: torch.Tensor, n_worlds: int, cap: float = CAP) -> tuple[torch.Tensor, torch.Tensor]:
    raw_d = raw.double()
    ones = torch.ones_like(raw_d)
    s = torch.zeros(n_worlds, dtype=raw_d.dtype, device=raw_d.device).index_add_(0, world, raw_d)
    n = torch.zeros(n_worlds, dtype=raw_d.dtype, device=raw_d.device).index_add_(0, world, ones)
    mean = s / n.clamp_min(1)
    w = (raw_d / mean[world].clamp_min(1e-300)).clamp_max(cap)
    s2 = torch.zeros(n_worlds, dtype=raw_d.dtype, device=raw_d.device).index_add_(0, world, w * w)
    s1 = torch.zeros(n_worlds, dtype=raw_d.dtype, device=raw_d.device).index_add_(0, world, w)
    return w, s1 * s1 / s2.clamp_min(1e-300)


def combine_losses(nll_k, nll_list, nll_s, s_mode, w_cond, w_s, ok):
    tot = nll_k.double() + nll_list.double() + torch.where(s_mode.bool(), nll_s.double(), torch.zeros_like(nll_s.double()))
    tz = torch.where(
        ok,
        w_cond.double() * (nll_k.double() + nll_list.double())
        + torch.where(s_mode.bool(), w_s.double() * nll_s.double(), torch.zeros_like(tot)),
        torch.zeros_like(tot),
    )
    den = torch.where(ok, w_cond.double(), torch.zeros_like(tot)).sum()
    return tot, tz.sum() / den.clamp_min(1e-300)


# ---------------------------------------------------------------------------
# STerms: Gauss-Legendre s-marginal quadrature & flux/grid normalizers
# ---------------------------------------------------------------------------
def s_of_E(E, m2: float):
    return m2 * m2 + 2.0 * np.asarray(E, dtype=np.float64) * m2


def gl_nodes(breaks, order: int = DEFAULT_ORDER):
    x, w = np.polynomial.legendre.leggauss(int(order))
    a, b = np.asarray(breaks[:-1], np.float64), np.asarray(breaks[1:], np.float64)
    E = (0.5 * (b - a))[:, None] * x[None, :] + (0.5 * (a + b))[:, None]
    W = (0.5 * (b - a))[:, None] * w[None, :]
    return E.reshape(-1), W.reshape(-1), np.repeat(np.arange(len(a)), len(x))


def panel_breaks(lo: float, hi: float, edge_lists=(), max_panel: float = DEFAULT_MAX_PANEL) -> np.ndarray:
    pts = [lo, hi]
    for e in edge_lists:
        e_arr = np.asarray(e, np.float64)
        pts += e_arr[(e_arr > lo) & (e_arr < hi)].tolist()
    pts_u = np.unique(np.round(np.asarray(pts, np.float64), 12))
    out = [pts_u[0]]
    for a, b in zip(pts_u[:-1], pts_u[1:]):
        n = max(1, int(math.ceil((b - a) / max_panel - 1e-9)))
        out += (a + (b - a) * np.arange(1, n + 1) / n).tolist()
    return np.asarray(out, np.float64)


def grid_cells(E_grid, lo: float = S_LO, hi: float = S_HI) -> tuple[np.ndarray, np.ndarray]:
    E = np.unique(np.round(np.asarray(E_grid, np.float64), 6))
    mid = 0.5 * (E[1:] + E[:-1])
    edges = np.concatenate([[E[0] - (mid[0] - E[0])], mid, [E[-1] + (E[-1] - mid[-1])]])
    keep = (E >= lo) & (E < hi)
    idx = np.flatnonzero(keep)
    ed = np.clip(edges[idx[0] : idx[-1] + 2], lo, hi)
    return E[keep], ed


def flux_sha(edges, values) -> str:
    h = hashlib.sha256()
    h.update(np.asarray(edges, np.float64).tobytes())
    h.update(np.asarray(values, np.float64).tobytes())
    return h.hexdigest()


def flux_block(edges, values, source: str, lo: float = S_LO, hi: float = S_HI) -> dict[str, Any]:
    e = np.asarray(edges, np.float64)
    v = np.asarray(values, np.float64)
    n = len(v)
    e = e[: n + 1]
    keep = (e[1:] > lo) & (e[:-1] < hi)
    i0, i1 = np.flatnonzero(keep)[[0, -1]]
    return dict(
        kind="histogram",
        support=[lo, hi],
        edges=e[i0 : i1 + 2].tolist(),
        values=v[i0 : i1 + 1].tolist(),
        source=source,
        sha256_full=flux_sha(edges, values),
        n_bins_full=int(n),
        n_bins_support=int(i1 - i0 + 1),
    )


def set_counts(blk: dict[str, Any], n_rows, source: str = "table_counts") -> dict[str, Any]:
    n = np.asarray(n_rows, np.float64)
    t = np.asarray(blk["sigma"], np.float64) * np.asarray(blk["Delta"], np.float64)
    c = np.where(n > 0, t / np.where(n > 0, n, 1.0), 0.0)
    c *= n.sum() / max((n * c).sum(), 1e-300)
    blk["cell_w"] = c.tolist()
    blk["cell_w_source"] = source
    blk["cell_n"] = n.tolist()
    blk["empty_cells"] = int((n <= 0).sum())
    return blk


def grid_block(E_grid, sigma, sigma_source: str, lo: float = S_LO, hi: float = S_HI, n_rows=None) -> dict[str, Any]:
    E = np.round(np.asarray(E_grid, np.float64), 6)
    o = np.argsort(E)
    E, sg = E[o], np.asarray(sigma, np.float64)[o]
    Ek, ed = grid_cells(E, lo, hi)
    sk = sg[np.isin(E, Ek)]
    d = np.diff(ed)
    blk: dict[str, Any] = dict(
        kind="grid",
        support=[float(ed[0]), float(ed[-1])],
        E=Ek.tolist(),
        edges=ed.tolist(),
        Delta=d.tolist(),
        sigma=sk.tolist(),
        sigma_source=sigma_source,
        cell_w_source="bank_estimate",
        cell_w=None,
    )
    set_counts(blk, n_rows if n_rows is not None else np.ones(len(Ek)), source="bank_estimate" if n_rows is None else "table_counts")
    return blk


def cell_of(E0, edges) -> np.ndarray:
    ed = np.asarray(edges, np.float64)
    i = np.searchsorted(ed, np.asarray(E0, np.float64), side="right") - 1
    return np.where((i >= 0) & (i < len(ed) - 1), i, -1)


def row_columns(term: dict[str, Any], E_row, E0) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor]:
    n = len(E_row)
    mode = term["mode"]
    sm = torch.full((n,), STERM_MODES[mode], dtype=torch.long)
    sc = torch.full((n,), -1, dtype=torch.long)
    sf: torch.Tensor | None = None
    if mode == "flux_tilt":
        sf = torch.ones(n, dtype=torch.float64)
    elif mode in ("grid", "grid_cc"):
        sf = torch.zeros(n, dtype=torch.float64)
        c = cell_of(np.asarray(E0, np.float64), term["grid"]["edges"])
        if (c < 0).any():
            raise ValueError(f"{int((c < 0).sum())} rows of a grid world outside grid support")
        sc = torch.as_tensor(c, dtype=torch.long)
    return sm, sf, sc


class STerms:
    """Differentiable Gauss-Legendre s-marginal quadrature for flux-tilted and monoenergetic grid worlds."""

    def __init__(self, terms, m2: float, order: int = DEFAULT_ORDER, max_panel: float = DEFAULT_MAX_PANEL, lo: float = S_LO, hi: float = S_HI, device="cpu", labels=None):
        self.terms, self.m2, self.order, self.max_panel, self.lo, self.hi = terms, float(m2), int(order), float(max_panel), lo, hi
        self.dev = torch.device(device)
        self.labels = labels or {}
        edges = []
        for t in terms:
            if t is None:
                continue
            if t["mode"] == "flux_tilt":
                edges.append(t["flux"]["edges"])
            elif t["mode"] in ("grid", "grid_cc"):
                edges.append(t["grid"]["edges"])
        br = panel_breaks(lo, hi, edges, max_panel)
        E, wE, _ = gl_nodes(br, order)
        self.breaks = br
        self.E_np, self.wE_np = E, wE
        f64 = dict(dtype=torch.float64, device=self.dev)
        self.E_nodes = torch.as_tensor(E, **f64)
        self.s_nodes = torch.as_tensor(s_of_E(E, self.m2), **f64)
        self.log_ds = torch.as_tensor(np.log(2.0 * self.m2 * wE), **f64)
        self.W = len(terms)
        self.mode = torch.tensor([STERM_MODES[t["mode"]] if t else 0 for t in terms], dtype=torch.long, device=self.dev)
        self.tab: dict[int, dict[str, Any]] = {}
        self.cc_worlds: list[int] = []
        pcc_E = None
        for wi, t in enumerate(terms):
            if t is None or t["mode"] in ("off", "stock", "weighted"):
                continue
            if t["mode"] == "flux_tilt":
                fe = np.asarray(t["flux"]["edges"], np.float64)
                fv = np.asarray(t["flux"]["values"], np.float64)
                lo_, hi_ = t["flux"].get("support", [lo, hi])
                ov = np.clip(np.minimum(fe[1:], hi_) - np.maximum(fe[:-1], lo_), 0, None)
                norm = float((fv * ov).sum())
                phi = np.where(
                    (E >= max(fe[0], lo_)) & (E < min(fe[-1], hi_)),
                    fv[np.clip(np.searchsorted(fe, E, side="right") - 1, 0, len(fv) - 1)] / norm,
                    0.0,
                )
                with np.errstate(divide="ignore"):
                    lpn = np.log(phi)
                self.tab[wi] = dict(
                    mode="flux_tilt",
                    log_phi_nodes=torch.as_tensor(lpn, **f64),
                    fe=torch.as_tensor(fe, **f64),
                    log_fv=torch.as_tensor(np.log(np.where(fv > 0, fv / norm, 1e-300)), **f64),
                    lo=float(lo_),
                    hi=float(hi_),
                    norm=norm,
                )
            else:
                g = t["grid"]
                ed = np.asarray(g["edges"], np.float64)
                cid = cell_of(E, ed)
                C = len(ed) - 1
                memb = torch.zeros(C, len(E), dtype=torch.bool, device=self.dev)
                ok = cid >= 0
                memb[torch.as_tensor(cid[ok], device=self.dev), torch.as_tensor(np.flatnonzero(ok), device=self.dev)] = True
                self.tab[wi] = dict(
                    mode=t["mode"],
                    memb=memb,
                    in_support=torch.as_tensor(ok, device=self.dev),
                    node_cell=torch.as_tensor(cid, device=self.dev),
                    cell_w=torch.as_tensor(np.asarray(g["cell_w"], np.float64), **f64),
                    edges=ed,
                    C=C,
                )
                if t["mode"] == "grid_cc":
                    self.cc_worlds.append(wi)
                    pcc_E = np.asarray(g["E"], np.float64) if pcc_E is None else pcc_E
        self.pcc_E = None if pcc_E is None else torch.as_tensor(pcc_E, **f64)

    @classmethod
    def from_registry(cls, reg: dict[str, Any], m2: float, device="cpu", order=None, max_panel=None, lo=None, hi=None) -> "STerms":
        q = reg.get("s_quadrature", {})
        lo_eff = float(reg.get("e_lo", S_LO) if lo is None else lo)
        hi_eff = float(reg.get("e_hi", S_HI) if hi is None else hi)
        terms, labels = [], {}
        for wi, w in enumerate(reg["worlds"]):
            st = w.get("s_term")
            if w.get("held_out") or float(w.get("share", 1) or 0) == 0:
                st = dict(mode="off")
            elif st is None:
                sm = w.get("s_mode", "on")
                st = dict(mode={"on": "stock", "off": "off", "weighted": "weighted"}[sm])
            terms.append(st)
            labels.setdefault((w.get("name"), w.get("release"), w.get("tune")), []).append(wi)
        return cls(
            terms,
            m2,
            order=order or q.get("order", DEFAULT_ORDER),
            max_panel=max_panel or q.get("max_panel", DEFAULT_MAX_PANEL),
            lo=lo_eff,
            hi=hi_eff,
            device=device,
            labels=labels,
        )

    def node_labels(self):
        need = set(self.tab)
        return {k: [w for w in v if w in need] for k, v in self.labels.items() if any(w in need for w in v)}

    def contract(self) -> dict[str, Any]:
        out: dict[str, Any] = dict(
            version=STERM_VERSION,
            support=[self.lo, self.hi],
            quadrature=dict(
                rule="gauss_legendre_panels",
                order=self.order,
                max_panel_GeV=self.max_panel,
                nodes=int(len(self.E_np)),
                panels=int(len(self.breaks) - 1),
            ),
            worlds=[],
        )
        for t in self.terms:
            d: dict[str, Any] = dict(mode=t["mode"] if t else "off")
            if t and t["mode"] == "flux_tilt":
                d["flux"] = {k: t["flux"][k] for k in ("kind", "support", "source", "sha256_full", "n_bins_full", "n_bins_support")}
            if t and t["mode"] in ("grid", "grid_cc"):
                g = t["grid"]
                d["grid"] = dict(cells=len(g["E"]), support=g["support"], sigma_source=g["sigma_source"], cell_w_source=g["cell_w_source"])
            out["worlds"].append(d)
        return out

    def _lp(self, logp_nodes, wi: int) -> torch.Tensor:
        lp = logp_nodes[wi]
        return lp.to(self.E_nodes.dtype) if torch.is_tensor(lp) else torch.as_tensor(lp, dtype=torch.float64, device=self.dev)

    def log_Z(self, wi: int, logp_nodes) -> torch.Tensor:
        t = self.tab[wi]
        return torch.logsumexp(self._lp(logp_nodes, wi) + t["log_phi_nodes"] + self.log_ds, 0)

    def log_phi(self, wi: int, E: torch.Tensor) -> torch.Tensor:
        t = self.tab[wi]
        Ed = E.to(torch.float64)
        k = (torch.searchsorted(t["fe"], Ed, right=True) - 1).clamp(0, len(t["log_fv"]) - 1)
        inside = (Ed >= max(float(t["fe"][0]), t["lo"])) & (Ed < min(float(t["fe"][-1]), t["hi"]))
        return torch.where(inside, t["log_fv"][k], torch.full_like(Ed, -math.inf))

    def log_cell_probs(self, wi: int, logp_nodes, log_pcc=None) -> torch.Tensor:
        t = self.tab[wi]
        a = self._lp(logp_nodes, wi) + self.log_ds
        if t["mode"] == "grid_cc":
            lc = log_pcc[wi]
            lc = lc.to(torch.float64) if torch.is_tensor(lc) else torch.as_tensor(lc, dtype=torch.float64, device=self.dev)
            if lc.shape[0] == t["C"]:
                lc = torch.where(t["in_support"], lc[t["node_cell"].clamp_min(0)], torch.full_like(a, -math.inf))
            a = a + lc
        a = torch.where(t["in_support"], a, torch.full_like(a, -math.inf))
        neg = torch.full_like(a, -math.inf)
        cell = torch.logsumexp(torch.where(t["memb"], a[None, :], neg[None, :]), 1)
        return cell - torch.logsumexp(a, 0)

    def s_extra(self, world: torch.Tensor, E_row: torch.Tensor, scell: torch.Tensor, logp_nodes, log_pcc=None) -> torch.Tensor:
        w_t = world.to(self.dev).long()
        e_t = E_row.to(self.dev, torch.float64)
        c_t = scell.to(self.dev).long()
        out = torch.zeros(len(w_t), dtype=torch.float64, device=self.dev)
        for wi, t in self.tab.items():
            m = w_t == wi
            if not bool(m.any()):
                continue
            if t["mode"] == "flux_tilt":
                val = self.log_Z(wi, logp_nodes) - self.log_phi(wi, e_t[m])
                if not bool(torch.isfinite(val).all()):
                    raise ValueError(f"world {wi}: row outside flux support or non-finite log Z")
            else:
                c = c_t[m]
                if bool((c < 0).any()) or bool((c >= t["C"]).any()):
                    raise ValueError(f"world {wi}: grid row without valid zp_scell")
                lP = self.log_cell_probs(wi, logp_nodes, log_pcc)
                val = t["cell_w"][c] * (-lP[c])
            out = out.index_put((m.nonzero().flatten(),), val)
        return out

    def s_total(self, world, nll_s_stock, sfac, E_row, scell, logp_nodes, log_pcc=None) -> torch.Tensor:
        return sfac.to(torch.float64) * nll_s_stock.to(torch.float64) + self.s_extra(world, E_row, scell, logp_nodes, log_pcc)


# ---------------------------------------------------------------------------
# Final-state harmonisation & residual-nucleus energy smearing (rsmear-v2)
# ---------------------------------------------------------------------------
HARMONISE_VERSION = "harmonise-v1"
PDG_MASS_FALLBACK: dict[int, float] = {
    22: 0.0, 11: 0.00051099895, -11: 0.00051099895, 13: 0.1056583755, -13: 0.1056583755,
    12: 0.0, -12: 0.0, 14: 0.0, -14: 0.0, 111: 0.1349768, 211: 0.13957039, -211: 0.13957039,
    130: 0.497611, 310: 0.497611, 311: 0.497611, -311: 0.497611, 321: 0.493677, -321: 0.493677,
    411: 1.86966, 421: 1.86484, 431: 1.96835, 2112: 0.93956542052, -2112: 0.93956542052,
    2212: 0.93827208816, -2212: 0.93827208816, 3112: 1.197449, 3122: 1.115683, -3122: 1.115683,
    3212: 1.192642, 3222: 1.18937, 4122: 2.28646, 4212: 2.45265, 4222: 2.45397, 221: 0.547862,
}
_STRANGENESS = {
    321: 1, 311: 1, -321: -1, -311: -1, 3122: -1, -3122: 1, 3112: -1, 3212: -1, 3222: -1,
    -3112: 1, -3212: 1, -3222: 1, 3312: -2, 3322: -2, 431: 1, -431: -1,
}
_ETA_MODES = [((22, 22), 0.3936), ((111, 111, 111), 0.3257), ((211, -211, 111), 0.2302), ((211, -211, 22), 0.0428), ((11, -11, 22), 0.0069)]
M_AR40 = 37.21552658081055
E_NMAX = math.hypot(0.9395654204788153, 1.0)
SUPPORT_TOL = 5e-5


def load_g4_masses() -> dict[int, float]:
    try:
        raw = json.loads(resources.files("nutmeg.m2.reference").joinpath("g4_masses.json").read_text(encoding="utf-8"))
        m = {int(k): float(v) for k, v in raw["masses"].items()}
        m.setdefault(221, PDG_MASS_FALLBACK[221])
        return m
    except Exception:
        return dict(PDG_MASS_FALLBACK)


def _boost_np(p4: np.ndarray, beta: np.ndarray) -> np.ndarray:
    b2 = float(beta @ beta)
    if b2 <= 0:
        return p4
    g = 1.0 / math.sqrt(1.0 - b2)
    bp = p4[..., 1:] @ beta
    gamma2 = (g - 1.0) / b2
    out = np.empty_like(p4)
    out[..., 0] = g * (p4[..., 0] + bp)
    out[..., 1:] = p4[..., 1:] + (gamma2 * bp + g * p4[..., 0])[..., None] * beta
    return out


def _two_body_np(M: float, m1: float, m2: float, rng) -> tuple[np.ndarray, np.ndarray]:
    p = math.sqrt(max(0.0, (M * M - (m1 + m2) ** 2) * (M * M - (m1 - m2) ** 2))) / (2 * M)
    c = rng.uniform(-1, 1)
    phi = rng.uniform(0, 2 * math.pi)
    s = math.sqrt(1 - c * c)
    n = np.array([s * math.cos(phi), s * math.sin(phi), c])
    return np.array([math.sqrt(p * p + m1 * m1), *(p * n)]), np.array([math.sqrt(p * p + m2 * m2), *(-p * n)])


def _three_body_np(M: float, ms: list[float], rng) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    m1, m2, m3 = ms
    tmax = M - m1 - m2 - m3

    def pq(a: float, b: float, c: float) -> float:
        return math.sqrt(max(0.0, (a * a - (b + c) ** 2) * (a * a - (b - c) ** 2))) / (2 * a)

    wmax = pq(M, m1 + m2, m3) * pq(m1 + m2 + tmax, m1, m2)
    while True:
        m12 = m1 + m2 + rng.uniform() * tmax
        if m12 + m3 > M:
            continue
        if rng.uniform() * wmax <= pq(M, m12, m3) * pq(m12, m1, m2):
            break
    p12, p3 = _two_body_np(M, m12, m3, rng)
    a, b = _two_body_np(m12, m1, m2, rng)
    beta = p12[1:] / p12[0]
    return _boost_np(a, beta), _boost_np(b, beta), p3


def harmonise(ev: dict[str, Any], rules, seed: int = 20261122, masses: dict[int, float] | None = None):
    mass_tbl = load_g4_masses() if masses is None else masses
    rule_set = set(rules)
    pdg = ev["final_pdg"].copy()
    p4 = ev["final_p4"].astype(np.float64).copy()
    mask = ev["final_mask"].copy()
    N, _ = pdg.shape
    rid = ev.get("source_row_id", np.arange(N))
    keep = np.ones(N, bool)
    rec: dict[str, Any] = dict(version=HARMONISE_VERSION, rules=sorted(rule_set), events=int(N))
    if "neutral_kaon" in rule_set:
        nk = np.isin(pdg, (130, 310)) & mask
        rows = np.flatnonzero(nk.any(1))
        det = amb = 0
        for i in rows:
            slots = np.flatnonzero(nk[i])
            s_rest = sum(_STRANGENESS.get(int(c), 0) for c in pdg[i][mask[i]] if c not in (130, 310))
            n = len(slots)
            cands = [np.array([1 if (b >> j) & 1 else -1 for j in range(n)]) for b in range(2**n)]
            tot = np.array([abs(s_rest + c.sum()) for c in cands])
            best = [c for c, t in zip(cands, tot) if t == tot.min()]
            sums = {int(c.sum()) for c in best}
            if len(best) == 1 or (len(sums) == 1 and tot.min() == 0):
                det += n
            else:
                amb += n
            rng_i = np.random.default_rng([int(seed) & 0xFFFFFFFF, int(rid[i]) & 0xFFFFFFFF])
            pick = best[int(rng_i.integers(len(best)))]
            pdg[i, slots] = np.where(pick > 0, 311, -311)
        rec["neutral_kaon"] = dict(events=int(len(rows)), kaons=int(nk.sum()), determined=int(det), ambiguous=int(amb))
    if "eta_decay" in rule_set:
        bf = np.array([b for _, b in _ETA_MODES])
        bf = bf / bf.sum()
        rows = np.flatnonzero(((pdg == 221) & mask).any(1))
        modes = {str(m_): 0 for m_, _ in _ETA_MODES}
        overflow = 0
        for i in rows:
            rng_i = np.random.default_rng([(int(seed) + 1) & 0xFFFFFFFF, int(rid[i]) & 0xFFFFFFFF])
            slots = list(np.flatnonzero((pdg[i] == 221) & mask[i]))
            free = list(np.flatnonzero(~mask[i]))
            for s in slots:
                k = int(rng_i.choice(len(_ETA_MODES), p=bf))
                ds = _ETA_MODES[k][0]
                modes[str(ds)] += 1
                P = p4[i, s]
                Minv = math.sqrt(max(P[0] ** 2 - P[1:] @ P[1:], 0.0))
                ms = [mass_tbl[d] for d in ds]
                if Minv <= sum(ms):
                    keep[i] = False
                    break
                parts = _two_body_np(Minv, *ms, rng_i) if len(ds) == 2 else _three_body_np(Minv, ms, rng_i)
                beta = P[1:] / P[0]
                parts_b = [_boost_np(q, beta) for q in parts]
                if len(free) < len(ds) - 1:
                    keep[i] = False
                    overflow += 1
                    break
                targets = [s] + [free.pop(0) for _ in range(len(ds) - 1)]
                for t_, d, q in zip(targets, ds, parts_b):
                    pdg[i, t_] = d
                    p4[i, t_] = q
                    mask[i, t_] = True
        rec["eta_decay"] = dict(events=int(len(rows)), modes=modes, dropped_slot_overflow=int(overflow))
    if "mass_shell" in rule_set:
        moved = 0
        for code in np.unique(pdg[mask]):
            c_int = int(code)
            if c_int not in mass_tbl:
                continue
            sel = (pdg == c_int) & mask
            p3 = p4[..., 1:][sel]
            E_new = np.sqrt((p3 * p3).sum(-1) + mass_tbl[c_int] ** 2)
            moved += int((np.abs(E_new - p4[..., 0][sel]) > 2e-6).sum())
            p4[..., 0][sel] = E_new
        if "remnant_A" in ev:
            P0 = ev["initial_p4"].astype(np.float64).sum(1)
            p4_old = ev["final_p4"].astype(np.float64)
            A_r = ev["remnant_A"].astype(np.float64)
            floor = M_AR40 - (40 - A_r) * E_NMAX - SUPPORT_TOL
            e_old = P0[:, 0] - (p4_old[..., 0] * ev["final_mask"]).sum(1)
            e_new = P0[:, 0] - (p4[..., 0] * mask).sum(1)
            keep_e = (e_new < floor) & (e_old >= floor) & (pdg == ev["final_pdg"]).all(1) & (mask == ev["final_mask"]).all(1)
            for i in np.flatnonzero(keep_e):
                for s in np.flatnonzero(mask[i]):
                    m_ = mass_tbl.get(int(pdg[i, s]))
                    if m_ is None:
                        continue
                    E0, q = p4_old[i, s, 0], p4_old[i, s, 1:]
                    pn = float(np.sqrt(q @ q))
                    if E0 < m_ or pn == 0:
                        keep[i] = False
                        break
                    p4[i, s, 0] = E0
                    p4[i, s, 1:] = q * (math.sqrt(E0 * E0 - m_ * m_) / pn)
        rec["mass_shell"] = dict(particles_moved=moved)
    out = dict(ev, final_pdg=pdg, final_p4=p4, final_mask=mask)
    rec["kept"] = int(keep.sum())
    return out, keep, rec


def splitmix64_np(x) -> np.ndarray:
    arr = np.asarray(x, dtype=np.uint64)
    with np.errstate(over="ignore"):
        z = arr + np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return z ^ (z >> np.uint64(31))


def salt_of(*parts) -> int:
    h = hashlib.sha256("|".join(str(p) for p in parts).encode("utf-8")).hexdigest()
    return int(h[:15], 16)


def hashed_normals(keys, seed: int, variant: int, salt: int = 0, k: int = 20) -> np.ndarray:
    k_u = np.asarray(keys, dtype=np.int64).astype(np.uint64)
    base = splitmix64_np(
        splitmix64_np(splitmix64_np(np.uint64(int(seed) & 0x7FFFFFFFFFFFFFFF)) ^ np.uint64(int(variant) & 0x7FFFFFFFFFFFFFFF))
        ^ np.uint64(int(salt) & 0x7FFFFFFFFFFFFFFF)
    )
    h = splitmix64_np(k_u ^ base)
    j = np.arange(k, dtype=np.uint64)
    with np.errstate(over="ignore"):
        a = splitmix64_np(h[:, None] ^ (np.uint64(2) * j[None, :] + np.uint64(1)) * np.uint64(0xD6E8FEB86659FD93))
        b = splitmix64_np(h[:, None] ^ (np.uint64(2) * j[None, :] + np.uint64(2)) * np.uint64(0xD6E8FEB86659FD93))
    u1 = ((a >> np.uint64(11)).astype(np.float64) + 1.0) * (2.0**-53)
    u2 = (b >> np.uint64(11)).astype(np.float64) * (2.0**-53)
    return np.sqrt(-2.0 * np.log(u1)) * np.cos(2.0 * np.pi * u2)


def smear_lab(E, V, M_A, A_r, sigma: float, *, e_lo: float = 0.2, e_hi: float = 9.0, max_tries: int = 20, trunc: float = 3.0, draws=None, exempt=None, f32: bool = False, e_only=None):
    E_a = np.asarray(E, dtype=np.float64)
    V_a = np.asarray(V, dtype=np.float64)
    M_a = np.broadcast_to(np.asarray(M_A, dtype=np.float64), E_a.shape)
    Ar_a = np.broadcast_to(np.asarray(A_r, dtype=np.float64), E_a.shape)
    a = M_a - V_a[:, 0]
    b = V_a[:, 3]
    c = V_a[:, 1] ** 2 + V_a[:, 2] ** 2
    m2 = 2 * E_a * (a + b) + a * a - b * b - c
    m = np.sqrt(np.clip(m2, 0.0, None))
    floor_E = M_AR40 - (40.0 - Ar_a) * E_NMAX - SUPPORT_TOL
    delta = np.zeros_like(E_a)
    tries = np.zeros(E_a.shape, dtype=np.int64)
    done = np.zeros(E_a.shape, dtype=bool)
    En = E_a.copy()
    ex = np.zeros(E_a.shape, bool) if exempt is None else np.asarray(exempt, bool)
    eo = np.zeros(E_a.shape, bool) if e_only is None else (np.asarray(e_only, bool) & ~ex)
    if sigma <= 0:
        return dict(E_new=En, delta=delta, m_r=m, m_r_new=m, tries=tries, kept0=np.zeros(E_a.shape, bool), exempt=ex, e_only=eo, version="rsmear-v2")
    for t_ in range(max_tries):
        todo = ~done
        if not todo.any():
            break
        d = np.clip(draws[todo, t_] * sigma, -trunc * sigma, trunc * sigma)
        mn = m[todo] + d
        en = E_a[todo] + (mn * mn - m2[todo]) / (2 * (a[todo] + b[todo]))
        er = en + a[todo]
        if f32:
            e32 = en.astype(np.float32)
            ok = (e32 >= np.float32(e_lo)) & (e32 < np.float32(e_hi)) & (er >= floor_E[todo]) & (mn > 0)
        else:
            ok = (en >= e_lo) & (en < e_hi) & (er >= floor_E[todo]) & (mn > 0)
        if eo.any():
            eot = eo[todo]
            en = np.where(eot, E_a[todo] + d, en)
            ec = en.astype(np.float32) if f32 else en
            lo_, hi_ = (np.float32(e_lo), np.float32(e_hi)) if f32 else (e_lo, e_hi)
            ok = np.where(eot, (ec >= lo_) & (ec < hi_), ok)
        idx = np.flatnonzero(todo)
        tries[idx] += 1
        acc = idx[ok]
        delta[acc], En[acc], done[acc] = d[ok], en[ok], True
    if ex.any():
        delta[ex], En[ex], tries[ex] = 0.0, E_a[ex], 0
    mrn = np.sqrt(np.clip(2 * En * (a + b) + a * a - b * b - c, 0.0, None))
    if eo.any():
        mrn = np.where(eo, m, mrn)
    return dict(E_new=En, delta=delta, m_r=m, m_r_new=mrn, tries=tries, kept0=~done & ~ex, exempt=ex, e_only=eo, version="rsmear-v2")


def to_proxy_remnants(d: dict[str, Any], proxy: torch.Tensor, *, stock_size: int = 277) -> int:
    """Replace open-catalog remnant classes ``>= stock_size`` in-place with ``proxy`` and stash ``zp_rem_phys``."""
    if "zp_rem_phys" in d:
        return int((d["zp_rem_phys"] >= 0).sum())
    if "off" in d and d["classes"].dim() == 1:
        off = d["off"]
        last = off[1:] - 1
        c = d["classes"].long()
        phys = c[last].clone()
        isopen = phys >= stock_size
        d["zp_rem_phys"] = torch.where(isopen, phys, torch.full_like(phys, -1)).to(torch.int32)
        c[last[isopen]] = proxy[phys[isopen]]
        d["classes"] = c.to(d["classes"].dtype)
        return int(isopen.sum())
    n = d["slot_mask"].sum(1)
    ar = torch.arange(len(n))
    c = d["classes"].long()
    phys = c[ar, n - 1].clone()
    isopen = phys >= stock_size
    d["zp_rem_phys"] = torch.where(isopen, phys, torch.full_like(phys, -1)).to(torch.int32)
    c[ar[isopen], (n - 1)[isopen]] = proxy[phys[isopen]]
    d["classes"] = c.to(d["classes"].dtype)
    return int(isopen.sum())
