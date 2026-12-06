"""Preserve the kinetic excess of a sampled residual before its mass rounds onto its floor."""
from types import MethodType

import torch


def carried_excess(raw_gap, mass, floor, previous_floor, sampled_gap):
    # Emission order can permute the remaining particles, which changes summation roundoff.
    # Only the identical physical remainder can inherit the preceding split's mass excess.
    eps = torch.finfo(mass.dtype).eps
    scale = torch.maximum(mass.abs(),previous_floor.abs())
    compare = 64 * eps * scale
    use = (torch.isfinite(sampled_gap) & (sampled_gap > 0) & ((floor-previous_floor).abs() <= compare)
           & (raw_gap.abs() <= compare) & ((raw_gap-sampled_gap).abs() <= compare))
    return torch.where(use,sampled_gap,raw_gap), use


def trace_split(model, j, ids, values):
    if not hasattr(model,"night_recoil_trace"):
        return
    row, samples = model.night_recoil_trace
    if row >= len(ids) or not bool(ids[row]):
        return
    samples.append({"j":j,**{key:float(value[row]) for key,value in values.items()}})


def encode_massive_remnant(recoil, floor, above, active):
    """Round an interior sampled mass to a physically supported four-vector.

    Keep the spatial momentum. Choose the closest representable energy to the
    sampled mass-shell energy, rounding toward the interior at the open floor.
    Only ambiguous sub-ULP massive-boundary cases with a known inverse are eligible.
    """
    from night_draws.support import signed_mass_margin
    eps = torch.finfo(recoil.dtype).eps
    E = recoil[:,0]
    tiny = active & (floor > 0) & (above > 0) & (above <= 64 * eps * E.square())
    rows = tiny.nonzero().flatten()
    if not len(rows):
        return recoil
    delta = signed_mass_margin(recoil[rows], floor[rows])
    eligible = (delta <= 0) & ((above[rows] - delta).abs() <= 256 * eps * E[rows].square())
    rows, delta = rows[eligible], delta[eligible]
    if not len(rows):
        return recoil
    # sqrt(E^2 + discrepancy) - E, evaluated without losing the discrepancy.
    original = E[rows]
    difference = above[rows] - delta
    nearest = original + difference / (torch.sqrt(original.square() + difference) + original)
    candidate = recoil[rows].clone()
    candidate[:,0] = nearest
    rounded_outside = signed_mass_margin(candidate, floor[rows]) <= 0
    candidate[:,0] = torch.where(rounded_outside, torch.nextafter(nearest, torch.full_like(nearest, torch.inf)), nearest)
    result = recoil.clone()
    result[rows] = candidate
    return result


def prepare(carry, encode, zero_floor=False, photon_shell=False, internal_zero=False):
    from sampler91 import replace_once
    def amend(src,ns):
        ns.update(night_carried=carried_excess,night_trace=trace_split,night_encode=encode_massive_remnant)
        src = replace_once(src, "        stats['_note'] = note",
            "        previous_floor91 = torch.full_like(W, torch.nan)\n"
            "        sampled_gap91 = torch.full_like(W, torch.nan)\n"
            "        stats['_note'] = note")
        original = "            kap = Mu - mj - loj"
        assignment = "kap = corrected91" if carry else "kap = raw_gap91"
        src = replace_once(src, original, original+"\n"
            "            raw_gap91 = kap\n"
            "            corrected91, carried91 = night_carried(kap, Mu, mj + loj, previous_floor91, sampled_gap91)\n"
            "            "+assignment)
        if carry:
            for old in (
                "self._partner_geometry91(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mj[bi], loj[bi], fixedE[bi])",
                "self._partner_geometry91(Ru[bi], Mu[bi], p[bi, ii], m[bi, ii], mb, ma + md, torch.zeros_like(mb, dtype=torch.bool))",
            ):
                src = replace_once(src, old, old[:-1] + ", kinetic_excess=kap[bi])")
            old = "fixedE[bi], fiber91[bi], gen_x)"
            src = replace_once(src, old, "fixedE[bi], fiber91[bi], gen_x, kinetic_excess=kap[bi])")
        if encode:
            src = replace_once(src, "        stats['_note'] = note",
                "        stats['remnant_energy_rounding91'] = torch.zeros_like(W)\n"
                "        stats['_note'] = note")
            old = "                pj, rec = G.emit(Lb, Bj, Mu, mj, Mnext, E, ps, nb)"
            src = replace_once(src,old,old+"\n"
                "                before_energy91 = rec[:,0]\n"
                "                rec = night_encode(rec, loj, emitted_above91, em & last & var_dep & ~fail)\n"
                "                stats['remnant_energy_rounding91'] = torch.maximum("
                "stats['remnant_energy_rounding91'], (rec[:,0]-before_energy91).abs())")
        if zero_floor:
            from night_draws.zero_floor import emit_terminal
            ns["night_zero_floor"] = emit_terminal
            mark = "        stats['remnant_energy_rounding91'] = torch.zeros_like(W)"
            src = replace_once(src,mark,mark+"\n        stats['zero_floor_displacement91'] = torch.zeros_like(W)")
            mark = "                before_energy91 = rec[:,0]"
            src = replace_once(src,mark,
                "                zero_original91 = rec\n"
                "                rec = night_zero_floor(rec, Lb, Bj, nb, Mu, mj, Mnext, ps, loj, em & last & var_dep & ~fail)\n"
                "                stats['zero_floor_displacement91'] = torch.maximum(stats['zero_floor_displacement91'], "
                "(rec-zero_original91).abs().amax(1))\n"+mark)
        if photon_shell:
            from night_draws.zero_floor import encode_terminal_photon
            ns["night_terminal_photon"] = encode_terminal_photon
            mark = "                pj, rec = G.emit(Lb, Bj, Mu, mj, Mnext, E, ps, nb)"
            src = replace_once(src,mark,mark+"\n"
                "                pj = night_terminal_photon(pj, mj, loj, em & last & var_dep & ~fail)")
        if internal_zero:
            mark = "        stats['zero_floor_displacement91'] = torch.zeros_like(W)"
            src = replace_once(src,mark,mark+"\n        stats['internal_recoil_displacement91'] = torch.zeros_like(W)")
            mark = "                before_energy91 = rec[:,0]"
            src = replace_once(src,mark,
                "                raw_internal91 = rec\n"
                "                rec = night_zero_floor(rec, Lb, Bj, nb, Mu, mj, Mnext, ps, loj, em & ~last & ~fail)\n"
                "                stats['internal_recoil_displacement91'] = torch.maximum(stats['internal_recoil_displacement91'], "
                "(rec-raw_internal91).abs().amax(1))\n"+mark)
        line = "                Mc = torch.where(em & ~bad, Mnext, Mc)"
        src = replace_once(src,line,
            "                gap = emitted_above91 / (Mnext + loj).clamp_min(G91.TINY)\n"
            "                night_trace(self, j, em, dict(M=Mu, m=mj, lo=loj, raw=raw_gap91, "
            "previous_floor=previous_floor91, previous_gap=sampled_gap91, corrected=corrected91, "
            "used=carried91, above=emitted_above91, up=emitted_up91, Mnext=Mnext, "
            "next_gap=gap, fail=bad, forced=forced, plain=is_plain, pair=is_pair))\n"
            "                sampled_gap91 = torch.where(em & ~bad, gap, sampled_gap91)\n"
            "                previous_floor91 = torch.where(em & ~bad, loj, previous_floor91)\n"+line)
        return src
    return amend


def install(model, *, carry=True, encode=False, trace_row=None, zero_floor=False, photon_shell=False, internal_zero=False):
    from sampler91 import _compile_parent
    if "_sample63" in model.__dict__ or "night_recoil_trace" in model.__dict__:
        raise ValueError("The model already has a residual-mass override")
    sample = MethodType(_compile_parent(prepare(carry,encode,zero_floor,photon_shell,internal_zero)),model)
    if trace_row is not None:
        model.night_recoil_trace = (trace_row, [])
    model._sample63 = sample

    def undo():
        del model._sample63
        if trace_row is not None:
            del model.night_recoil_trace
    return undo
