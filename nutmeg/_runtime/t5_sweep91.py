"""Constrained sweeps from held-out GENIE rows, scored through the K91 model.

Run under the reference recipe with run91.sh. Each trajectory preserves the
incoming event context, boosts a reconstructed final state back to that context
and measures weight gradients of the full event log likelihood. JSON files are
trajectory checkpoints. A missing trajectory makes the receipt fail.
"""
from __future__ import annotations

import argparse
import csv
import glob
import hashlib
import json
import math
import os
from pathlib import Path

import torch

import census91 as C91

import bld59 as B59
import bld63
import chart91 as H
import geom91 as G
from contract91 import DEFAULT_SCALES
from t4_rows91 import paired_models, write_json


SCALES = DEFAULT_SCALES
REQUIRED = {
    "photon-soft", "polar-north", "polar-south", "rest-k2", "rest-k3", "variable-remnant",
    "gamma-opening-angle", "QC-low", "QC-high", "xs-low", "xs-high",
    "Q-comove-low", "Q-comove-high", "Q-comove-massless-low", "Q-comove-massless-high",
    "Q-noncomove-low", "Q-noncomove-high", "Q-crossover-low", "Q-crossover-high",
    "Q-massless-low", "Q-massless-high", "partner-y-low", "partner-y-high", "swap-room",
}


def batch_row(batch, b, size):
    return {
        k: (v[b:b + 1] if isinstance(v, torch.Tensor) and v.ndim and v.shape[0] == size else v)
        for k, v in batch.items()
    }


def invariant_excess(p, mass):
    return H.mass_excess(G.sum_internal_kmm(G.pair_kmm_matrix(
        p[None], mass[None], torch.ones_like(mass[None], dtype=torch.bool)
    )), mass.sum()[None])[0][0]


def norm(v):
    return torch.linalg.vector_norm(v, dim=-1)


def resize_system(old, old_masses, floor, parent, parent_mass, excess):
    """Keep the original subsystem's rest directions and scale its momenta.

    Any dependent mass excess is scaled with the kinetic energy toward the
    threshold. Remaining energy is computed without subtracting fixed masses.
    """
    if len(old) == 1:
        return parent
    old_total = old.sum(0, keepdim=True)
    old_excess = invariant_excess(old, old_masses)
    old_mass = (old_masses.sum() + old_excess)[None]
    inv = G.brc.inverse_boost_matrix(old_total, old_mass)[0]
    directions = torch.einsum("ij,nj->ni", inv, old)[:, 1:]
    directions = torch.cat((directions[:-1], -directions[:-1].sum(0, keepdim=True)))
    moving = norm(directions)
    remnant_excess = (old_masses - floor).clamp_min(0)
    lo = torch.zeros_like(excess)
    hi = torch.ones_like(excess)

    def rest(scale):
        masses = floor + scale * remnant_excess
        spatial = scale * moving
        energy = torch.hypot(masses, spatial)
        safe = torch.where(energy + masses > 0, energy + masses, 1.0)
        available = (scale * remnant_excess + spatial * (spatial / safe)).sum()
        return energy, available

    for _ in range(30):
        if rest(hi)[1] >= excess:
            break
        hi = 2 * hi
    for _ in range(110):
        mid = 0.5 * (lo + hi)
        if rest(mid)[1] < excess:
            lo = mid
        else:
            hi = mid
    scale = 0.5 * (lo + hi)
    energies, _ = rest(scale)
    own = torch.cat((energies[:, None], scale * directions), dim=-1)
    lab = torch.einsum("ij,nj->ni", G.brc.boost_matrix(parent, parent_mass)[0], own)
    return lab


def emit(R, M, m1, m2, gap, u, phi):
    ps = H.pstar(gap, m1, m2)
    direction = G.P.direction_from_mercator(u, phi)
    return G.G.emit(
        G.brc.boost_matrix(R, M), G.brc.frame(R, M), M, m1, m2,
        torch.hypot(m1, ps), ps, direction
    )


def states(bt, geo, b):
    n = int(geo["n"][b])
    p = bt["p"][b, :n].double()
    m = geo["m"][b, :n].clone()
    actual = m.clone()
    if geo["var_dep"][b]:
        actual[-1] = G.P.mass_of(p[-1][None])[0]
    return p, m, actual


def finish(old, system, children, R):
    value = old.clone()
    value[system] = children
    # Close the complete event by assigning any final rounding residual to
    # the dependent member of the perturbed system.
    value[system[-1]] += (R - children.sum(0, keepdim=True))[0]
    return value


def plain_path(bt, geo, b, j, label):
    p, masses, actual = states(bt, geo, b)
    R, M = p[j:].sum(0, keepdim=True), geo["Mj"][b, j:j + 1]
    floor = geo["lo"][b, j:j + 1]
    m1 = masses[j:j + 1]
    kap = geo["kap"][b, j:j + 1]
    mn = geo["Mnext"][b, j:j + 1]
    u, phi = geo["u"][b, j:j + 1], geo["phi"][b, j:j + 1]

    def transform(gap):
        new_u, new_mn = u, mn
        e1 = gap * kap
        if label == "photon-soft":
            up = e1 * (kap + 2 * floor)
            high = M - m1
            new_mn = torch.sqrt(high.square() - up)
        elif label in {"rest-k2", "rest-k3", "variable-remnant"}:
            new_mn = floor + e1
        else:
            value = torch.as_tensor(gap, dtype=p.dtype)
            absolute_u = 0.5 * (torch.log1p(-value) - torch.log(value))
            # These strings identify archived trajectories. The native direction
            # has n_z = -tanh(u), so the first one approaches the negative axis.
            new_u = torch.full_like(u, absolute_u if label == "polar-north" else -absolute_u)
        rest_excess = new_mn - floor
        if label in {"rest-k2", "rest-k3", "variable-remnant"}:
            rest_excess = e1
        if label == "photon-soft":
            excess = up / (M - m1 + new_mn)
        else:
            excess = kap - rest_excess
        q, other = emit(R, M, m1, new_mn, excess, new_u, phi)
        children = resize_system(p[j + 1:], actual[j + 1:], masses[j + 1:], other, new_mn, rest_excess[0])
        return finish(p, list(range(j, len(p))), torch.cat((q, children)), R)

    return transform


def pair_path(bt, geo, b, j, i, label, *, swap=False):
    p, masses, actual = states(bt, geo, b)
    R, M = p[j:].sum(0, keepdim=True), geo["Mj"][b, j:j + 1]
    emit_index = j + int(swap)
    children = [i for i in range(j, len(p)) if i != emit_index]
    lo = masses[children].sum()[None]
    pi, mi, mj = p[i:i + 1], masses[i:i + 1], masses[emit_index:emit_index + 1]
    fixed = torch.tensor([len(children) == 1 and not bool(geo["var_dep"][b])])
    geom = G.partner_geometry91(R, M, pi, mi, mj, lo, fixed)
    partner = G.partner_encode91(R, M, pi, p[emit_index:emit_index + 1],
                                 mi, mj, lo, fixed, torch.ones_like(lo), SCALES)
    psi = partner["psi"]
    low, high = geom["Qlo"], geom["Qhi"].clamp_max(G.QMAX)
    kk = H.kmm(pi[:, 0], pi[:, 1:], mi, p[emit_index:emit_index + 1, 0],
               p[emit_index:emit_index + 1, 1:], mj)
    original_q = H.mass_excess(kk, mi + mj)[0]
    if swap:
        # Locate a pair inside the physical face where the upper energy
        # window is capped and a variation can approach Emax.
        candidates = torch.linspace(0.03, 0.97, 33, dtype=p.dtype)
        for f in candidates:
            candidate = low + (high - low) * f
            massgap = candidate * (candidate + 2 * (mi + mj)) / 2
            _, _, width, separation = G.energy_window_details91(
                massgap, geom["Ep"], geom["w"], mi, mj, geom["Emax"], fixed
            )
            if separation.item() == 0 and width.item() > 0:
                original_q = candidate
                break
        else:
            raise ValueError("no capped swap face")

    def transform(gap):
        y = torch.full_like(low, 0.5)
        yhi = torch.full_like(low, 0.5)
        Q = original_q
        if label.startswith("Q-") and label.endswith("-low"):
            Q = low + (high - low) * gap
        elif label.startswith("Q-") and label.endswith("-high"):
            Q = high - (high - low) * gap
        elif label == "partner-y-low":
            y, yhi = torch.full_like(low, gap), torch.full_like(low, 1 - gap)
        else:
            y, yhi = torch.full_like(low, 1 - gap), torch.full_like(low, gap)
        dec = G.partner_decode91(R, M, pi, mi, mj, lo, fixed, Q, y, psi, yhi=yhi)
        if not dec["ok"].item():
            raise ValueError("partner decode lost the required edge")
        rest_mass = torch.sqrt(lo.square() + dec["above"])
        rest_excess = dec["above"] / (rest_mass + lo)
        rest = R - dec["pj"]
        rebuilt = resize_system(p[children], actual[children], masses[children], rest, rest_mass, rest_excess[0])
        return finish(p, [emit_index, *children], torch.cat((dec["pj"], rebuilt)), R)

    return transform


def object_path(bt, geo, b, j, obj, rest, label, *, top=None):
    p, masses, actual = states(bt, geo, b)
    system = obj + rest
    R = p[system].sum(0, keepdim=True)
    M = actual[system].sum()[None] + invariant_excess(p[system], actual[system])
    q, s = p[obj].sum(0, keepdim=True), p[rest].sum(0, keepdim=True)
    mo_floor, rest_floor = masses[obj].sum()[None], masses[rest].sum()[None]
    rest_excess = (actual[rest] - masses[rest]).sum() + invariant_excess(p[rest], actual[rest])
    E, v, _, _ = G.P.rest_view(R, M, q)
    u, phi = G.P.mercator_from_direction(v / norm(v)[:, None])
    kap = M - mo_floor - rest_floor
    upper = kap if top is None else torch.minimum(kap, top)

    def transform(gap):
        if label == "gamma-opening-angle":
            # Fix equal photon energies in the parent rest frame. Then
            # opening angle alpha gives M_C = E_C sin(alpha/2).
            frac = math.sin(gap * 0.5)
            rest_mass = rest_floor + rest_excess
            ap = (M.square() - rest_mass.square()) / (2 * M)
            qc = (2 * ap * frac) / (1 + torch.sqrt(1 - 2 * ap / M * frac * frac))
            mo = qc
            composite, remaining = emit(R, M, mo, rest_mass, kap - qc - rest_excess, u, phi)
            own = torch.einsum("nij,nj->ni", G.brc.inverse_boost_matrix(R, M), composite)
            axis = own[:, 1:] / norm(own[:, 1:])[:, None]
            first, _ = G.P.transverse_basis(axis)
            v1 = 0.5 * (own[:, 1:] + mo[:, None] * first)
            v2 = 0.5 * (own[:, 1:] - mo[:, None] * first)
            photons = torch.cat((torch.cat((own[:, :1] / 2, v1), dim=-1),
                                 torch.cat((own[:, :1] / 2, v2), dim=-1)))
            outer = G.brc.boost_matrix(R, M)[0]
            obj_new = torch.einsum("ij,nj->ni", outer, photons)
        else:
            qc = upper * gap if label.endswith("-low") else upper * (1 - gap)
            mo = mo_floor + qc
            # Let the remaining fiber move to threshold as the object takes the room.
            available = (kap - qc).clamp_min(0)
            residual = available * (rest_excess / (kap - invariant_excess(p[obj], actual[obj]))).clamp(0, 1)
            rest_mass = rest_floor + residual
            composite, remaining = emit(R, M, mo, rest_mass, available - residual, u, phi)
            obj_new = resize_system(p[obj], actual[obj], masses[obj], composite, mo, qc[0])
            rest_excess_now = residual
        if label == "gamma-opening-angle":
            rest_excess_now = rest_excess
        rest_new = resize_system(p[rest], actual[rest], masses[rest], remaining, rest_mass, rest_excess_now)
        return finish(p, system, torch.cat((obj_new, rest_new)), R)

    return transform


def paths_for_rows(bt, geo, selected):
    import bld59 as B59

    nrows = len(geo["n"])
    for b in range(nrows):
        if not bool(geo["row_ok"][b]):
            continue
        n = int(geo["n"][b])
        for j in range(n - 1):
            if not geo["split_ok"][b, j]:
                continue
            labels = ["polar-north", "polar-south"]
            if geo["zpres"][b, j]:
                if geo["m"][b, j] == 0:
                    labels.append("photon-soft")
                if n - j == 3:
                    labels.append("rest-k2")
                if n - j == 4:
                    labels.append("rest-k3")
                if n - j == 2 and geo["var_dep"][b]:
                    labels.append("variable-remnant")
            for name in labels:
                if name in selected:
                    yield name, b, plain_path(bt, geo, b, j, name), dict(slot=j)
        if n >= 3:
            j = n - 3
            labels = ["QC-low", "QC-high"]
            if bool((geo["m"][b, j:j + 2] == 0).all()):
                labels.append("gamma-opening-angle")
            for name in labels:
                if name in selected and ((geo["trow"] == b) & geo["cok"] & geo["cwin"]).any():
                    yield name, b, object_path(bt, geo, b, j, [j, j + 1], [j + 2], name), dict(slot=j)
        terms = geo["c62"]
        if not (selected & {"xs-low", "xs-high"}) or not terms["NT"]:
            continue
        members = terms["t_ok"] & terms["t_comp"] & (terms["t_b"] == b)
        for k in members.nonzero().flatten().tolist():
            bits, j = int(terms["t_xbits"][k]), int(terms["t_j"][k])
            obj = [i for i in range(n) if bits & (1 << i)]
            # Outer class-first objects inherit the full system when their
            # prefix begins at slot zero. Nested systems are selected by their
            # specific integer composition and are covered separately.
            if int(terms["t_kind"][k]) != B59.CM.K_OT or j != 0 or not obj:
                continue
            rest = [i for i in range(n) if i not in obj]
            if not rest:
                continue
            p, masses, _ = states(bt, geo, b)
            top = torch.minimum(
                torch.as_tensor([B59.CM.DELTA], dtype=p.dtype),
                B59.CM.MCAP - masses[obj].sum()[None]
            )
            for name in ("xs-low", "xs-high"):
                if name in selected:
                    yield name, b, object_path(
                        bt, geo, b, j, obj, rest, name, top=top
                    ), dict(slot=j, object_members=obj, term=k)
    for k in (geo["pwin_ok"] & geo["pdata_ok"] & ~geo["pfixed"]).nonzero().flatten().tolist():
        b, j, i = (int(geo[key][k]) for key in ("pb", "pj", "pi"))
        p, masses, _ = states(bt, geo, b)
        R, M = p[j:].sum(0, keepdim=True), geo["Mj"][b, j:j + 1]
        mi, mj = masses[i:i + 1], masses[j:j + 1]
        w = G.partner_geometry91(R, M, p[i:i + 1], mi, mj,
                                 geo["lo"][b, j:j + 1], torch.tensor([False]))
        comoving_separation = float(w["Emax"] - mj * w["Ep"] / mi) if float(mi) > 0 else None
        if float(mi + mj) == 0:
            category = "massless"
        elif bool(w["threshold"]):
            category = "comove" if float(mj) > 0 else "comove-massless"
            if float(mj) > 0 and comoving_separation < 1e-3:
                category = "crossover"
        else:
            category = "noncomove"
        labels = [f"Q-{category}-low", f"Q-{category}-high", "partner-y-high", "partner-y-low"]
        for name in labels:
            if name in selected and (not name.endswith("high") or not name.startswith("Q-") or float(w["Qhi"]) <= G.QMAX):
                yield name, b, pair_path(bt, geo, b, j, i, name), dict(slot=j, partner=i,
                    comoving_separation_GeV=comoving_separation)
    if "swap-room" in selected:
        for k in (geo["swin_ok"] & geo["sdata_ok"]).nonzero().flatten().tolist():
            b = int(geo["trow"][geo["st"][k]])
            j, i = int(geo["n"][b]) - 3, int(geo["si"][k])
            try:
                path = pair_path(bt, geo, b, j, i, "swap-room", swap=True)
            except ValueError:
                continue
            yield "swap-room", b, path, dict(slot=j, partner=i)


def chart_is_valid(coord, name, seed):
    j = seed["slot"]
    if name in {"QC-low", "QC-high", "gamma-opening-angle"}:
        return bool(((coord["trow"] == 0) & coord["cok"] & coord["cwin"]).any())
    if name == "swap-room":
        return bool(((coord["si"] == seed["partner"]) & coord["sdata_ok"] & coord["swin_ok"]).any())
    if name.startswith("Q-") or name.startswith("partner-y-"):
        ix = (coord["pj"] == j) & (coord["pi"] == seed["partner"])
        return bool((ix & coord["pdata_ok"] & coord["pwin_ok"]).any())
    if name.startswith("xs-"):
        term = coord["c62"]
        if not term["NT"]:
            return False
        objbits = sum(1 << i for i in seed["object_members"])
        return bool(((term["t_xbits"] == objbits) & term["t_comp"] & term["t_ok"]).any())
    return bool(coord["split_ok"][0, j])


def measured_gap(coord, name, seed, physical):
    j = seed["slot"]
    if name == "photon-soft":
        ps, m = coord["ps"][0, j], coord["m"][0, j]
        return float(ps * (ps / (torch.hypot(ps, m) + m))), "GeV"
    if name.startswith("polar-"):
        return float(torch.sigmoid(-2 * coord["u"][0, j].abs())), "unitless"
    if name in {"rest-k2", "rest-k3", "variable-remnant"}:
        p, m = physical[j + 1:], coord["m"][0, j + 1:len(physical)].clone()
        lo = m.sum()
        if coord["var_dep"][0]:
            m[-1] = G.P.mass_of(p[-1:])
        delta = m.sum() - lo
        return float(delta + invariant_excess(p, m)), "GeV"
    if name.startswith("Q-") or name.startswith("partner-y-"):
        pair = ((coord["pj"] == j) & (coord["pi"] == seed["partner"])).nonzero().flatten()
        if len(pair) != 1 or not coord["pdata_ok"][pair[0]]:
            return None, None
        k = pair[0]
        if name.startswith("partner-y-"):
            y = coord["pyE"][k]
            return float(1 - y if name.endswith("-high") else y), "unitless"
        Q = coord["pQphys"][k]
        edge = coord["pQphyshi"][k] - Q if name.endswith("-high") else Q - coord["pQphyslo"][k]
        return float(edge), "GeV"
    if name == "swap-room":
        q, p = physical[j], physical[-1]
        ma, md = coord["m"][0, j], coord["m"][0, len(physical) - 1]
        excess, mass = G.pair_excess(q[None], p[None], ma[None], md[None])
        return float(excess[0] * (mass[0] + ma + md) / (2 * coord["Mj"][0, j])), "GeV"
    if name.startswith("QC-"):
        Q, high = coord["cQphys"][0], coord["cQphyshi"][0]
        return float(high - Q if name.endswith("-high") else Q), "GeV"
    if name.startswith("xs-"):
        members = seed["object_members"]
        m = coord["m"][0, members]
        Q = invariant_excess(physical[members], m)
        if name.endswith("-high"):
            max_design = min(float(B59.CM.DELTA), float(B59.CM.MCAP) - float(m.sum()))
            rem = coord["m"][0, [k for k in range(len(physical)) if k not in members]]
            max_physical = float(coord["Mj"][0, j]) - float(m.sum() + rem.sum())
            Q = min(max_design, max_physical) - Q
        return float(Q), "GeV"
    return None, None


def score(model, batch, enc, physical, row_width, name, seed):
    incoming = batch["p"][0].double().sum(0)
    pad = batch["p"].clone().double()
    pad[0, :len(physical)] = physical
    energy_momentum_residual = float((physical.sum(0) - incoming).abs().max())
    coord = C91.GF.geometry({**batch, "p": pad}, row_width, C91.RULE, switch=C91.SWITCH)
    if not bool(coord["row_ok"][0]):
        bad_splits = torch.nonzero(coord["act"][0] & ~coord["split_ok"][0]).flatten()
        details = {}
        for key in ("m", "lo", "kap", "Mj", "Mnext", "ps", "u", "logY", "z91", "zlo", "zhi", "var_dep"):
            x = coord[key][0]
            selected = x[None] if x.ndim == 0 else x[bad_splits]
            details[key] = [float(z) if torch.isfinite(z) else None for z in selected]
        return dict(closure=energy_momentum_residual, log_density=None, gradient_norm=None,
                    status="geometry-invalid", invalid_splits=bad_splits.tolist(), split_values=details)
    target_valid = chart_is_valid(coord, name, seed)
    nll, aux = model.nll(enc, coord, diag=True)
    value = -nll.sum()
    if not torch.isfinite(value):
        return dict(
            closure=energy_momentum_residual, log_density=None, gradient_norm=None, status="density-invalid",
            invalid_terms=[int(i) for i, z in enumerate(aux.get("c63_ls", []).flatten())
                           if not torch.isfinite(z)] if "c63_ls" in aux else [],
            target_valid=target_valid,
        )
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    gradients = torch.autograd.grad(value, [p for _, p in trainable], allow_unused=True)
    local = [(name, g.detach().double().square().sum()) for (name, _), g in zip(trainable, gradients) if g is not None]
    norm2 = sum(v for _, v in local)
    finite = bool(torch.isfinite(norm2))
    report = dict(closure=energy_momentum_residual, log_density=float(value.detach()),
                  gradient_norm=float(norm2.sqrt()) if finite else None,
                  target_valid=target_valid,
                  status=("finite" if target_valid else "target-channel-invalid") if finite else "gradient-invalid")
    gap, unit = measured_gap(coord, name, seed, physical)
    report["actual_gap"] = gap if gap is not None and math.isfinite(gap) else None
    report["actual_gap_unit"] = unit
    if name == "gamma-opening-angle" or not finite:
        sizes = [(None if not torch.isfinite(v) else float(v.sqrt()), key) for key, v in local]
        report["largest_weight_gradients"] = sorted(sizes, key=lambda v: math.inf if v[0] is None else v[0], reverse=True)[:6]
        for key in ("kin63", "logg_plain", "tail_G", "lp_split", "c63_ls"):
            if key in aux:
                report[key] = [float(z) if torch.isfinite(z) else None for z in aux[key].detach().flatten()]
        for key in ("cQphys", "cQ", "ccD", "clogYD", "clogrho", "cok", "cwin"):
            if key in coord:
                report[key] = [float(z) if torch.isfinite(z) else None for z in coord[key].flatten()]
        groups = coord["c62"]
        report["group_terms"] = {
            key: [float(z) if torch.isfinite(z) else None for z in groups[key].flatten()]
            for key in ("t_kind", "t_j", "t_xbits", "t_z", "t_Mo", "t_M", "t_c", "t_logY", "t_logrho",
                        "t_xs", "t_xshi", "t_ok", "t_role")
            if key in groups
        }
    return report


def score_path(model, batch, enc, path, name, seed, ncoarse, nfine):
    values = torch.logspace(-1, -14, ncoarse, dtype=torch.float64).tolist()
    # Keep the full coarse trace. Add log-midpoints adaptively where the
    # coarse gradient grows or a point changes its validity state.
    trace = {}
    for level in range(2):
        for gap in values:
            if gap in trace:
                continue
            try:
                p = path(gap)
            except ValueError as exc:
                trace[gap] = dict(status="decode-invalid", detail=str(exc))
                continue
            trace[gap] = score(model, batch, enc, p, batch["slot_mask"].shape[1], name, seed)
            if name == "gamma-opening-angle":
                j = seed["slot"]
                R = p[j:].sum(0, keepdim=True)
                M = G.P.mass_of(R)
                B = G.brc.inverse_boost_matrix(R, M)[0]
                a = torch.einsum("ij,nj->ni", B, p[j:j + 2])[:, 1:]
                unit = a / norm(a)[:, None]
                distance = min(1.0, float(0.5 * norm(unit[0] - unit[1])))
                trace[gap]["actual_opening_angle_cm"] = 2 * math.asin(distance)
        ordered = sorted(trace, reverse=True)
        intervals = []
        for left, right in zip(ordered[:-1], ordered[1:]):
            a, b = trace[left], trace[right]
            ga = a.get("gradient_norm") or 0.0
            gb = b.get("gradient_norm") or 0.0
            priority = abs(math.log1p(ga) - math.log1p(gb))
            if a["status"] != b["status"]:
                priority += 100.0
            intervals.append((priority, math.sqrt(left * right)))
        values = [gap for _, gap in sorted(intervals, reverse=True)[:nfine]]
    trace = [dict(target=gap, **trace[gap]) for gap in sorted(trace, reverse=True)]
    finite = [r for r in trace if r["status"] == "finite"]
    tail = finite[-5:]
    if len(tail) >= 2:
        first, last = tail[0], tail[-1]
        decades = math.log10(first["target"] / last["target"])
        tail_density_growth = (last["log_density"] - first["log_density"]) / decades
        gradient_growth = (
            math.log10(1 + last["gradient_norm"]) - math.log10(1 + first["gradient_norm"])
        ) / decades
    else:
        tail_density_growth = gradient_growth = None
    return dict(**seed, points=trace, finite_count=len(finite),
                tail_density_growth_nats_per_decade=tail_density_growth,
                tail_gradient_growth_log10_per_decade=gradient_growth,
                max_log_density=max((r["log_density"] for r in finite), default=None),
                max_weight_gradient_norm=max((r["gradient_norm"] for r in finite), default=None),
                max_closure=max((r.get("closure", 0) for r in trace), default=None),
                all_finite=len(finite) == len(trace))


def write_traces(output, outcomes):
    fields = ["trajectory", "shard_row", "target", "actual_gap", "actual_gap_unit", "actual_opening_angle_cm",
              "closure", "log_density", "gradient_norm", "status"]
    with (output / "sweep_points.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fields, extrasaction="ignore")
        writer.writeheader()
        for name, row in outcomes.items():
            for point in row["points"]:
                writer.writerow({"trajectory": name, "shard_row": row["shard_row"], **point})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("outdir", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--limit", type=int, default=500_000)
    parser.add_argument("--chunk", type=int, default=256)
    parser.add_argument("--gamma-row", type=int)
    parser.add_argument("--coarse", type=int, default=40)
    parser.add_argument("--refinement", type=int, default=12)
    parser.add_argument("--select", action="append", choices=sorted(REQUIRED))
    args = parser.parse_args()
    if args.fresh == (args.checkpoint is not None):
        parser.error("select exactly one checkpoint or --fresh")
    wanted = set(args.select or REQUIRED)
    args.outdir.mkdir(parents=True, exist_ok=True)
    filename = Path(__file__)
    source = [filename] + [filename.with_name(f"{stem}.py") for stem in
                           ("chart91", "geom91", "groupgeom91", "k91", "nll91", "t4_rows91", "c2f91", "sampler91", "tmol91", "vm91", "flow91", "contract91")]
    fingerprint = {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in source}
    config = {**vars(args), "outdir": str(args.outdir), "checkpoint": str(args.checkpoint),
              "source": fingerprint}
    receipt = args.outdir / "run.json"
    state = json.loads(receipt.read_text()) if receipt.exists() else {"config": config, "next": 0}
    if state["config"] != config:
        parser.error("checkpoint belongs to a different sweep")
    _, model = paired_models(args.checkpoint, args.fresh)
    G.install(SCALES)
    matches = glob.glob(os.path.join(os.environ["SC_SHARDS"], "ar_*0005.pt"))
    if len(matches) != 1:
        raise RuntimeError(f"expected a unique held-out shard 0005, found {matches}")
    fs, gf = C91.FS, C91.GF
    context = type("Stream", (), dict(dev=C91.dev, props=None))()
    table = fs.ShardStream._load(context, matches[0])
    end = min(args.limit, len(table))
    left = {name for name in wanted if not (args.outdir / f"{name}.json").exists()}
    for start in range(state["next"], end, args.chunk):
        if not left:
            break
        idx = torch.arange(start, min(start + args.chunk, end))
        rows = table.gather(idx)
        max_energy = float(rows["initial_p4"][:, 0, 0].max())
        if max_energy >= 9:
            raise ValueError(f"projectile energy exclusion violated at {start}: {max_energy}")
        rows = C91.bld65.with_parse(rows, 1 + start // args.chunk)
        rows, _ = bld63.reorder_rows(rows)
        if left == {"gamma-opening-angle"}:
            count = rows["slot_mask"].sum(1)
            row = torch.arange(len(idx))
            a, b, dep = (count - 3).clamp_min(0), (count - 2).clamp_min(0), (count - 1).clamp_min(0)
            fixed = rows["fixed_mass64"]
            variable = rows["variable"]
            eligible = (count >= 3) & (fixed[row, a] == 0) & (fixed[row, b] == 0) & ~variable[row, dep]
            if not eligible.any():
                state["next"] = int(idx[-1]) + 1
                write_json(receipt, state)
                if start % (8 * args.chunk) == 0:
                    print(f"searched {state['next']:,}/{end:,} held-out rows for a fixed two-photon tail", flush=True)
                continue
            last_index = int(idx[-1]) + 1
            rows = {k: v[eligible] for k, v in rows.items()}
            idx = idx[eligible]
        else:
            last_index = int(idx[-1]) + 1
        mslots = int(rows["slot_mask"].sum(1).max())
        bt, enc, mslots = fs.enc_inputs_mb(C91.m_ctx, C91.table, rows, mslots)
        geo = gf.geometry(bt, mslots, C91.RULE, switch=C91.SWITCH)
        for name, b, path, seed in paths_for_rows(bt, geo, left):
            if name not in left:
                continue
            if name == "gamma-opening-angle" and args.gamma_row is not None and int(idx[b]) != args.gamma_row:
                continue
            B = len(idx)
            seed.update(shard_row=int(idx[b]), projectile_GeV=float(rows["initial_p4"][b, 0, 0]))
            result = score_path(model, batch_row(bt, b, B), tuple(x[b:b + 1] for x in enc),
                                path, name, seed, args.coarse, args.refinement)
            write_json(args.outdir / f"{name}.json", result)
            left.remove(name)
            print(f"{name} row={int(idx[b])} finite={result['finite_count']}/{len(result['points'])}", flush=True)
        state["next"] = last_index
        write_json(receipt, state)
        if start % (8 * args.chunk) == 0:
            print(f"searched {state['next']:,}/{end:,} held-out rows, {len(left)} trajectories left", flush=True)
    outcomes = {name: json.loads((args.outdir / f"{name}.json").read_text()) for name in sorted(wanted - left)}
    write_traces(args.outdir, outcomes)
    summary = {name: {k: v for k, v in data.items() if k != "points"} for name, data in outcomes.items()}
    result = dict(
        shard=matches[0], rows_searched=state["next"], missing=sorted(left), paths=summary,
        all_finite=not left and all(x["all_finite"] for x in outcomes.values())
    )
    write_json(args.outdir / "summary.json", result)
    print(result, flush=True)
    return 0 if result["all_finite"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
