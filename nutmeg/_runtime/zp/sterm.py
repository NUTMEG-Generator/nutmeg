"""UQ front E, M2 (RUNCARD_M2.md (a), item P3): the s term of every world under ONE contract.

Contract. p(s | z') (C's s head) is the projectile-energy law under a FLAT reference flux on [0.2, 9) GeV, i.e. proportional to
sigma_tot(E | world) x dE/ds. Each bank is scored against its own flux-tilted, exactly normalised version of that one law; the
flux is an input to the loss, never learned. Kinematics: neutrino massless along +z, target at rest (mass m2):
    s = m2^2 + 2 E m2,   ds = 2 m2 dE.
Modes (registry `s_term.mode`; per-row column `zp_smode` = MODES[mode]):
    off         no s term (stock C term x 0).
    stock       -log p(s_row | z')                                    (tune A, hf_qel: flat flux, sigma-sampled events).
    weighted    w_s x [-log p(s_row | z')]                            (no_res: flat E, weight ~ sigma(E); M1's mode).
    flux_tilt   -log [ phi(E_row) p(s_row | z') / Z_phi(z') ],  Z_phi = INT phi(E(s)) p(s | z') ds   over the support
                (DUNE ND flux banks; phi = the bank's source_files/flux_hist_*, piecewise constant per bin, normalised to unit
                integral in E over the support, so -log phi(E_row) is a constant per row and the value is an NLL density in s).
    grid        weighted categorical over the grid cells of a monoenergetic bank:
                -c_i log P_i(z'),  P_i = INT_cell_i p ds / INT_grid_support p ds,   i = the row's cell (from the PRE-smear beam
                energy, column zp_scell), c_i = sigma_i Delta_i / SUM_{table rows at i} zp_w, normalised so that
                SUM_rows zp_w c_i = number of rows. The expected loss is then proportional to SUM_i sigma_i Delta_i (-log P_i),
                minimised at P_i ~ sigma_i Delta_i, i.e. by the flat-flux law integrated over the cell. (Card: w_i ~ sigma_i
                Delta_i / n_i; with zp_w = 1, SUM zp_w = n_i.)
    grid_cc     the same with p(s | z') P(CC | s, z') (GiBUU: CC only, option 3; D3 recommended form):
                P_i = INT_cell_i p P(CC) ds / INT_grid_support p P(CC) ds. P(CC | s, z') comes from the trainer (zp/conly.p_cc
                prefix sum), either at every node or once per cell (piecewise constant in the cell: the cheap form).
Why the cell comes from the pre-smear energy: under the M2 residual smear (R1, sigma = 10 MeV in the beam energy) a mono row's
served E' is off the grid by ~ sigma, which is the grid spacing at low E, so its cell cannot be recovered from E'. The source
cell is a property of the bank (which energy was generated); the s law the model learns is the sigma-convolved one, whose cell
integral differs from sigma_i Delta_i by O(sigma^2 sigma''), negligible against the 10 MeV-1 GeV structure of sigma_tot(E).

Quadrature. One node set for all worlds: Gauss-Legendre of order `order` on panels whose breakpoints are the union of the
support edges, every flux-bin edge and every grid-cell edge inside the support, with panels no longer than `max_panel` GeV.
phi is constant and the cell indicator is 0/1 inside each panel, so the only quadrature error is that of a smooth p(s) on
<= max_panel-wide panels (tests: |log Z| and |log P_i| errors < 1e-7 at the defaults, on smooth and 30 MeV-peaked densities;
 the per-cell P(CC) form differs from the per-node form by ~2e-3 in log P_i on a smooth P(CC)).

Interface for the trainer (trainzp_m2.py, written elsewhere):
    T = STerms.from_registry(reg, m2=<target mass GeV>, device=..)    # reg = worlds.json dict (registry with s_term blocks)
    T.E_nodes [Q], T.s_nodes [Q]: where to evaluate log p(s | z') (GeV, GeV^2). Worlds sharing a label share z', so evaluate
        once per label: T.node_labels() -> {label_key: [world indices]}.
    T.pcc_E [C_cc]: the GiBUU grid energies at which P(CC | s, z') is wanted in the per-cell form (T.cc_worlds).
    extra = T.s_extra(world[B], E_row[B], scell[B], logp_nodes, log_pcc=None)   -> [B] float64
        the term to ADD to a row's C loss when C's own stock s term is kept with the row's zp_sfac (the build sets zp_sfac =
        1 for flux_tilt, 0 for grid / grid_cc / off, as for stock / weighted rows in M1). Then for every mode:
            row's total s loss = zp_sfac * nll_s_stock + extra
        equals the definition above (stock / weighted / off: extra = 0; flux_tilt: extra = log Z_phi - log phi(E_row);
        grid / grid_cc: extra = c_i (-log P_i)). The row's conditional weight zp_w multiplies the whole C row as before.
        logp_nodes: dict {world index: [Q] tensor of log p(s_q | z'_world)} (or a [W, Q] tensor), with gradient;
        log_pcc: dict {world index: [Q] or [C] tensor of log P(CC | s, z')} for grid_cc worlds.
    T.s_total(world, nll_s_stock, sfac, E_row, scell, logp_nodes, log_pcc) = sfac * nll_s_stock + s_extra(...)  (for tests and
        for a trainer that switches C's internal s term off).
    T.contract() -> the fields written into the snapshot's zp_contract (mode per world, flux source + sha256, quadrature).
Invariance: every term depends on p(s | z') only through ratios p / INT p (tested: adding a constant to log p leaves
grid / grid_cc unchanged and changes flux_tilt only through -log p(s_row), exactly as the stock term).
"""
from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import torch

VERSION = 'sterm-v1'
MODES = {'off': 0, 'stock': 1, 'weighted': 2, 'flux_tilt': 3, 'grid': 4, 'grid_cc': 5}
S_LO, S_HI = 0.2, 9.0                 # beam-energy support of the model, upper edge excluded
DEFAULT_ORDER, DEFAULT_MAX_PANEL = 4, 0.05


def s_of_E(E, m2):
    return m2 * m2 + 2.0 * np.asarray(E, dtype=np.float64) * m2


def gl_nodes(breaks, order=DEFAULT_ORDER):
    """Gauss-Legendre nodes / weights (in E) on the panels [breaks[k], breaks[k+1]); returns (E [Q], wE [Q], panel [Q])."""
    x, w = np.polynomial.legendre.leggauss(int(order))
    a, b = np.asarray(breaks[:-1], np.float64), np.asarray(breaks[1:], np.float64)
    E = (0.5 * (b - a))[:, None] * x[None, :] + (0.5 * (a + b))[:, None]
    W = (0.5 * (b - a))[:, None] * w[None, :]
    return E.reshape(-1), W.reshape(-1), np.repeat(np.arange(len(a)), len(x))


def panel_breaks(lo, hi, edge_lists=(), max_panel=DEFAULT_MAX_PANEL):
    pts = [lo, hi]
    for e in edge_lists:
        e = np.asarray(e, np.float64)
        pts += e[(e > lo) & (e < hi)].tolist()
    pts = np.unique(np.round(np.asarray(pts, np.float64), 12))
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil((b - a) / max_panel - 1e-9)))
        out += (a + (b - a) * np.arange(1, n + 1) / n).tolist()
    return np.asarray(out, np.float64)


def grid_cells(E_grid, lo=S_LO, hi=S_HI):
    """Cells of a monoenergetic grid: edges at the midpoints between neighbouring energies; the outer edges half a spacing
    beyond the end points; clipped to [lo, hi). Only energies inside [lo, hi) are kept. Returns (E_kept [C], edges [C+1])."""
    E = np.unique(np.round(np.asarray(E_grid, np.float64), 6))
    mid = 0.5 * (E[1:] + E[:-1])
    edges = np.concatenate([[E[0] - (mid[0] - E[0])], mid, [E[-1] + (E[-1] - mid[-1])]])
    keep = (E >= lo) & (E < hi)
    idx = np.flatnonzero(keep)
    ed = np.clip(edges[idx[0]: idx[-1] + 2], lo, hi)
    return E[keep], ed


def flux_sha(edges, values):
    h = hashlib.sha256()
    h.update(np.asarray(edges, np.float64).tobytes()); h.update(np.asarray(values, np.float64).tobytes())
    return h.hexdigest()


def flux_block(edges, values, source, lo=S_LO, hi=S_HI):
    """Registry block of a histogram flux (piecewise constant per bin), restricted to the bins that overlap [lo, hi)."""
    e = np.asarray(edges, np.float64); v = np.asarray(values, np.float64)
    n = len(v)
    e = e[:n + 1]
    keep = (e[1:] > lo) & (e[:-1] < hi)
    i0, i1 = np.flatnonzero(keep)[[0, -1]]
    return dict(kind='histogram', support=[lo, hi], edges=e[i0:i1 + 2].tolist(), values=v[i0:i1 + 1].tolist(), source=source,
                sha256_full=flux_sha(edges, values), n_bins_full=int(n), n_bins_support=int(i1 - i0 + 1))


def grid_block(E_grid, sigma, sigma_source, lo=S_LO, hi=S_HI, n_rows=None):
    """Registry block of a monoenergetic grid. sigma: per grid energy (same order as E_grid). n_rows (optional): SUM of zp_w
    of the table rows per kept cell; without it c_i is the bank estimate sigma_i Delta_i / mean, set exactly by `set_counts`."""
    E = np.round(np.asarray(E_grid, np.float64), 6)
    o = np.argsort(E); E = E[o]; sg = np.asarray(sigma, np.float64)[o]
    Ek, ed = grid_cells(E, lo, hi)
    keep = np.isin(E, Ek)
    sk = sg[keep]
    d = np.diff(ed)
    blk = dict(kind='grid', support=[float(ed[0]), float(ed[-1])], E=Ek.tolist(), edges=ed.tolist(), Delta=d.tolist(), sigma=sk.tolist(),
               sigma_source=sigma_source, cell_w_source='bank_estimate', cell_w=None)
    set_counts(blk, n_rows if n_rows is not None else np.ones(len(Ek)), source='bank_estimate' if n_rows is None else 'table_counts')
    return blk


def set_counts(blk, n_rows, source='table_counts'):
    """c_i = sigma_i Delta_i / n_i, normalised so that SUM_i n_i c_i = SUM_i n_i (unit mean weight over rows). n_i = SUM of zp_w of
    the rows at cell i (a cell with n_i = 0 gets c_i = 0; recorded)."""
    n = np.asarray(n_rows, np.float64)
    t = np.asarray(blk['sigma'], np.float64) * np.asarray(blk['Delta'], np.float64)
    c = np.where(n > 0, t / np.where(n > 0, n, 1.0), 0.0)
    c *= n.sum() / max((n * c).sum(), 1e-300)
    blk['cell_w'] = c.tolist(); blk['cell_w_source'] = source; blk['cell_n'] = n.tolist()
    blk['empty_cells'] = int((n <= 0).sum())
    return blk


def cell_of(E0, edges):
    """Cell index of a pre-smear (grid) beam energy; -1 outside the grid support."""
    ed = np.asarray(edges, np.float64)
    i = np.searchsorted(ed, np.asarray(E0, np.float64), side='right') - 1
    return np.where((i >= 0) & (i < len(ed) - 1), i, -1)


class STerms:
    """Static tables of every world's s term on one shared node set (float64). See the module docstring for the interface."""

    def __init__(self, terms, m2, order=DEFAULT_ORDER, max_panel=DEFAULT_MAX_PANEL, lo=S_LO, hi=S_HI, device='cpu', labels=None):
        self.terms, self.m2, self.order, self.max_panel, self.lo, self.hi = terms, float(m2), int(order), float(max_panel), lo, hi
        self.dev = torch.device(device)
        self.labels = labels or {}
        edges = []
        for t in terms:
            if t is None:
                continue
            if t['mode'] == 'flux_tilt':
                edges.append(t['flux']['edges'])
            elif t['mode'] in ('grid', 'grid_cc'):
                edges.append(t['grid']['edges'])
        br = panel_breaks(lo, hi, edges, max_panel)
        E, wE, _ = gl_nodes(br, order)
        self.breaks = br
        self.E_np, self.wE_np = E, wE
        f64 = dict(dtype=torch.float64, device=self.dev)
        self.E_nodes = torch.as_tensor(E, **f64)
        self.s_nodes = torch.as_tensor(s_of_E(E, self.m2), **f64)
        self.log_ds = torch.as_tensor(np.log(2.0 * self.m2 * wE), **f64)       # quadrature weight in s
        self.W = len(terms)
        self.mode = torch.tensor([MODES[t['mode']] if t else 0 for t in terms], dtype=torch.long, device=self.dev)
        self.tab = {}
        self.cc_worlds = []
        pcc_E = None
        for wi, t in enumerate(terms):
            if t is None or t['mode'] in ('off', 'stock', 'weighted'):
                continue
            if t['mode'] == 'flux_tilt':
                fe = np.asarray(t['flux']['edges'], np.float64); fv = np.asarray(t['flux']['values'], np.float64)
                lo_, hi_ = t['flux'].get('support', [lo, hi])
                # unit integral in E over the support (partial first / last bins counted by their overlap)
                ov = np.clip(np.minimum(fe[1:], hi_) - np.maximum(fe[:-1], lo_), 0, None)
                norm = float((fv * ov).sum())
                phi = lambda x, fe=fe, fv=fv, norm=norm: np.where(
                    (x >= max(fe[0], lo_)) & (x < min(fe[-1], hi_)),
                    fv[np.clip(np.searchsorted(fe, x, side='right') - 1, 0, len(fv) - 1)] / norm, 0.0)
                with np.errstate(divide='ignore'):
                    lpn = np.log(phi(E))
                self.tab[wi] = dict(mode='flux_tilt', log_phi_nodes=torch.as_tensor(lpn, **f64), fe=torch.as_tensor(fe, **f64),
                                    log_fv=torch.as_tensor(np.log(np.where(fv > 0, fv / norm, 1e-300)), **f64),
                                    lo=float(lo_), hi=float(hi_), norm=norm)
            else:
                g = t['grid']
                ed = np.asarray(g['edges'], np.float64)
                cid = cell_of(E, ed)
                C = len(ed) - 1
                memb = torch.zeros(C, len(E), dtype=torch.bool, device=self.dev)
                ok = cid >= 0
                memb[torch.as_tensor(cid[ok], device=self.dev), torch.as_tensor(np.flatnonzero(ok), device=self.dev)] = True
                cw = np.asarray(g['cell_w'], np.float64)
                self.tab[wi] = dict(mode=t['mode'], memb=memb, in_support=torch.as_tensor(ok, device=self.dev), node_cell=torch.as_tensor(cid, device=self.dev),
                                    cell_w=torch.as_tensor(cw, **f64), edges=ed, C=C)
                if t['mode'] == 'grid_cc':
                    self.cc_worlds.append(wi)
                    pcc_E = np.asarray(g['E'], np.float64) if pcc_E is None else pcc_E
        self.pcc_E = None if pcc_E is None else torch.as_tensor(pcc_E, **f64)

    # ------------------------------------------------------------------ construction from the registry
    @classmethod
    def from_registry(cls, reg, m2, device='cpu', order=None, max_panel=None):
        q = reg.get('s_quadrature', {})
        terms, labels = [], {}
        for wi, w in enumerate(reg['worlds']):
            st = w.get('s_term')
            if w.get('held_out') or float(w.get('share', 1) or 0) == 0:
                st = dict(mode='off')                       # held-out / share-0 worlds: no s term, no node evaluation
            elif st is None:                                  # M1-style registry: s_mode only
                sm = w.get('s_mode', 'on')
                st = dict(mode={'on': 'stock', 'off': 'off', 'weighted': 'weighted'}[sm])
            terms.append(st)
            labels.setdefault((w.get('name'), w.get('release'), w.get('tune')), []).append(wi)
        return cls(terms, m2, order=order or q.get('order', DEFAULT_ORDER), max_panel=max_panel or q.get('max_panel', DEFAULT_MAX_PANEL),
                   device=device, labels=labels)

    def node_labels(self):
        """{(name, release, tune): [world indices]} of the worlds that need log p at the nodes (one evaluation per label)."""
        need = set(self.tab)
        return {k: [w for w in v if w in need] for k, v in self.labels.items() if any(w in need for w in v)}

    def contract(self):
        out = dict(version=VERSION, support=[self.lo, self.hi], quadrature=dict(rule='gauss_legendre_panels', order=self.order,
                   max_panel_GeV=self.max_panel, nodes=int(len(self.E_np)), panels=int(len(self.breaks) - 1)), worlds=[])
        for wi, t in enumerate(self.terms):
            d = dict(mode=t['mode'] if t else 'off')
            if t and t['mode'] == 'flux_tilt':
                d['flux'] = {k: t['flux'][k] for k in ('kind', 'support', 'source', 'sha256_full', 'n_bins_full', 'n_bins_support')}
            if t and t['mode'] in ('grid', 'grid_cc'):
                g = t['grid']
                d['grid'] = dict(cells=len(g['E']), support=g['support'], sigma_source=g['sigma_source'], cell_w_source=g['cell_w_source'])
            out['worlds'].append(d)
        return out

    # ------------------------------------------------------------------ per-world pieces (differentiable)
    def _lp(self, logp_nodes, wi):
        lp = logp_nodes[wi]
        return lp.to(self.E_nodes.dtype) if torch.is_tensor(lp) else torch.as_tensor(lp, dtype=torch.float64, device=self.dev)

    def log_Z(self, wi, logp_nodes):
        t = self.tab[wi]
        return torch.logsumexp(self._lp(logp_nodes, wi) + t['log_phi_nodes'] + self.log_ds, 0)

    def log_phi(self, wi, E):
        t = self.tab[wi]
        E = E.to(torch.float64)
        k = (torch.searchsorted(t['fe'], E, right=True) - 1).clamp(0, len(t['log_fv']) - 1)
        inside = (E >= max(float(t['fe'][0]), t['lo'])) & (E < min(float(t['fe'][-1]), t['hi']))
        return torch.where(inside, t['log_fv'][k], torch.full_like(E, -math.inf))

    def log_cell_probs(self, wi, logp_nodes, log_pcc=None):
        """[C] log P_i for a grid / grid_cc world."""
        t = self.tab[wi]
        a = self._lp(logp_nodes, wi) + self.log_ds
        if t['mode'] == 'grid_cc':
            lc = log_pcc[wi]
            lc = lc.to(torch.float64) if torch.is_tensor(lc) else torch.as_tensor(lc, dtype=torch.float64, device=self.dev)
            if lc.shape[0] == t['C']:                          # per cell, piecewise constant in the cell
                lc = torch.where(t['in_support'], lc[t['node_cell'].clamp_min(0)], torch.full_like(a, -math.inf))
            a = a + lc
        a = torch.where(t['in_support'], a, torch.full_like(a, -math.inf))
        neg = torch.full_like(a, -math.inf)
        cell = torch.logsumexp(torch.where(t['memb'], a[None, :], neg[None, :]), 1)
        return cell - torch.logsumexp(a, 0)

    # ------------------------------------------------------------------ per-row terms
    def s_extra(self, world, E_row, scell, logp_nodes, log_pcc=None):
        """[B] float64: the term ADDED to the row's C loss (C keeps zp_sfac * its stock nll_s). Rows of worlds whose mode needs
        nodes must have their world's logp_nodes; a grid row with scell < 0 raises."""
        world = world.to(self.dev).long(); E_row = E_row.to(self.dev, torch.float64); scell = scell.to(self.dev).long()
        out = torch.zeros(len(world), dtype=torch.float64, device=self.dev)
        for wi, t in self.tab.items():
            m = world == wi
            if not bool(m.any()):
                continue
            if t['mode'] == 'flux_tilt':
                val = self.log_Z(wi, logp_nodes) - self.log_phi(wi, E_row[m])
                if not bool(torch.isfinite(val).all()):
                    raise ValueError(f'world {wi}: a row outside its flux support (phi = 0) or a non-finite log Z')
            else:
                c = scell[m]
                if bool((c < 0).any()) or bool((c >= t['C']).any()):
                    raise ValueError(f'world {wi}: grid row without a valid zp_scell')
                lP = self.log_cell_probs(wi, logp_nodes, log_pcc)
                val = t['cell_w'][c] * (-lP[c])
            out = out.index_put((m.nonzero().flatten(),), val)
        return out

    def s_total(self, world, nll_s_stock, sfac, E_row, scell, logp_nodes, log_pcc=None):
        return sfac.to(torch.float64) * nll_s_stock.to(torch.float64) + self.s_extra(world, E_row, scell, logp_nodes, log_pcc)


def row_columns(term, E_row, E0):
    """Build-time per-row columns of one world: (zp_smode [N] int64, zp_sfac_stock [N] float64 or None, zp_scell [N] int64).
    zp_sfac_stock is the factor on C's stock s term for the new modes (flux_tilt 1, grid / grid_cc 0); None = keep the M1 rule
    (stock 1, weighted = normalised weight, off 0)."""
    n = len(E_row)
    mode = term['mode']
    sm = torch.full((n,), MODES[mode], dtype=torch.long)
    sc = torch.full((n,), -1, dtype=torch.long)
    sf = None
    if mode == 'flux_tilt':
        sf = torch.ones(n, dtype=torch.float64)
    elif mode in ('grid', 'grid_cc'):
        sf = torch.zeros(n, dtype=torch.float64)
        c = cell_of(np.asarray(E0, np.float64), term['grid']['edges'])
        if (c < 0).any():
            raise ValueError(f"{int((c < 0).sum())} rows of a grid world outside the grid support (pre-smear energies)")
        sc = torch.as_tensor(c, dtype=torch.long)
    return sm, sf, sc


def describe(reg):
    """Short human-readable summary of the s terms of a registry (for receipts / logs)."""
    out = []
    for w in reg['worlds']:
        st = w.get('s_term') or {}
        g = st.get('grid') or {}
        f = st.get('flux') or {}
        out.append(dict(tag=w['tag'], mode=st.get('mode', w.get('s_mode')), cells=len(g.get('E', [])) or None,
                        flux_bins=f.get('n_bins_support'), sigma_source=g.get('sigma_source'), cell_w_source=g.get('cell_w_source')))
    return json.loads(json.dumps(out))
