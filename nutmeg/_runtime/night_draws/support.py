"""Read the signed mass excess of a measured massive remnant near a chart boundary."""
import torch


def signed_mass_margin(p, floor):
    """Compute E² - |p|² - floor² from the original floating-point components.

    Each square contributes its rounding error using Dekker's two-product.
    Two-sum retains the error of adding high terms with opposite signs.
    """
    values = torch.cat((p, floor[:,None]),dim=1)
    squares = values.square()
    split = (2**27 + 1.) * values
    high = split - (split - values)
    low = values - high
    residuals = ((high.square() - squares) + 2 * high * low) + low.square()
    total = squares[:,0].clone()
    error = residuals[:,0].clone()
    for j in range(1, values.shape[1]):
        item = -squares[:,j]
        rounded = total + item
        other = rounded - total
        lost = (total - (rounded - other)) + (item - other)
        error = error + (lost - residuals[:,j])
        total = rounded
    return total + error


def install(*, include_zero=False, local_terminal=False):
    import geom91 as G
    original = G.repair_local_recoils
    def repair(p, Ptot, free, vardep, m, lo, kap, above, up, dep, actual_m, mat, above_stable):
        previous = original(p, Ptot, free, vardep, m, lo, kap, above, up, dep, actual_m, mat, above_stable)
        eps = torch.finfo(p.dtype).eps
        tol = 2 * p.shape[1] * eps * p.abs().sum(dim=1)
        coherent = ((p.sum(1) - Ptot).abs() <= tol).all(-1)
        narrow = kap.abs() <= 64 * eps * Ptot[:,0,None].abs()
        invalid = (kap <= 0) | (above <= 0) | (up <= 0)
        eligible = lo >= 0 if include_zero else lo > 0
        use = vardep & eligible & narrow & invalid & coherent[:,None]
        if local_terminal:
            # Internal prefix subtraction can yield a spacelike parent. The chart replaces
            # it with a neutral unit vector before evaluating kap, so inspect the real prefix.
            pairs = (vardep & eligible & coherent[:,None]).nonzero(as_tuple=True)
            b,j = pairs
            prefix = Ptot[b] - (p.cumsum(1)[b,j]-p[b,j])
            invalid_parent = (prefix[:,0] <= 0) | (G.P.mass_of(prefix) <= 0)
            use[b,j] = invalid[b,j] | invalid_parent
            # The base geometry already supplies some zero-floor terminal repairs.
            use[previous[0],previous[1]] = False
        row, slot = use.nonzero(as_tuple=True)
        if not len(row):
            return previous
        recoil = p[row,dep[row]]
        emitted = p[row,slot]
        floor = lo[row,slot]
        delta = signed_mass_margin(recoil, floor)
        recoil_mass = torch.sqrt(floor.square() + delta.clamp_min(0))
        gap = torch.where(floor == 0,recoil_mass,delta / (recoil_mass + floor))
        kmm = G.H.kmm(emitted[:,0], emitted[:,1:], m[row,slot], recoil[:,0], recoil[:,1:],recoil_mass)
        excess, mass = G.H.mass_excess(kmm, m[row,slot] + recoil_mass)
        valid = (delta > 0) & (excess > 0) & torch.isfinite(mass)
        if local_terminal:
            shell_error = signed_mass_margin(emitted,m[row,slot]).abs()
            measured_shell = shell_error <= 128*eps*torch.maximum(emitted[:,0].square(),m[row,slot].square())
            valid &= measured_shell & (emitted[:,0]>0) & (recoil[:,0]>0)
        extra = (row,slot,emitted+recoil,mass,gap+excess,delta,excess * (2 * recoil_mass + excess))
        return tuple(torch.cat((old,new[valid])) for old,new in zip(previous, extra))
    G.repair_local_recoils = repair
    return lambda: setattr(G,"repair_local_recoils",original)
