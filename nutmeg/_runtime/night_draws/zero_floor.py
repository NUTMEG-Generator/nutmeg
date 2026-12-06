"""Emit a soft variable recoil on its sampled mass shell in the parent's rest frame."""
import torch

from night_draws.support import signed_mass_margin


def emit_terminal(recoil, boost, basis, direction, parent_mass, daughter_mass,
                  remnant_mass, pstar, floor, active):
    """Use the sampled p* and Mnext when a zero-floor terminal is sensitive to subtraction."""
    eligible = active & (floor == 0) & (remnant_mass > 0)
    idx = eligible.nonzero().flatten()
    if not len(idx):
        return recoil
    original = recoil[idx]
    raw_margin = signed_mass_margin(original,floor[idx])
    epsilon = torch.finfo(parent_mass.dtype).eps
    at_threshold = (parent_mass[idx]-daughter_mass[idx]).abs() <= 64*epsilon*parent_mass[idx].abs()
    idx = idx[at_threshold | (raw_margin <= 0) | (original[:,0] <= 0)]
    if not len(idx):
        return recoil
    normal = torch.einsum('bij,bj->bi',basis[idx],direction[idx])
    spatial = -pstar[idx,None]*normal
    energy = torch.hypot(torch.linalg.vector_norm(spatial,dim=1),remnant_mass[idx])
    vector = torch.einsum('bij,bj->bi',boost[idx],torch.cat((energy[:,None],spatial),dim=1))
    # A boost can round an almost lightlike vector outside the open mass support.
    # Encode its known positive invariant and its computed spatial momentum together.
    uncertain = (signed_mass_margin(vector,floor[idx]) <= 0) | (vector[:,0] <= 0)
    if uncertain.any():
        sub = idx[uncertain]
        candidate = vector[uncertain].clone()
        nearest = torch.hypot(torch.linalg.vector_norm(candidate[:,1:],dim=1),remnant_mass[sub])
        candidate[:,0] = nearest
        outside = signed_mass_margin(candidate,floor[sub]) <= 0
        candidate[:,0] = torch.where(outside,torch.nextafter(nearest,torch.full_like(nearest,torch.inf)),nearest)
        vector[uncertain] = candidate
    result = recoil.clone()
    result[idx] = vector
    return result


def encode_terminal_photon(photon, daughter_mass, floor, active):
    """Re-encode the known null shell after cancellation in an emitted soft terminal photon."""
    eligible = active & (daughter_mass == 0) & (floor == 0) & (photon[:,0] > 0)
    idx = eligible.nonzero().flatten()
    if not len(idx):
        return photon
    candidate = photon[idx]
    margin = signed_mass_margin(candidate, floor[idx])
    eps = torch.finfo(photon.dtype).eps
    outside = margin.abs() > 32 * eps * candidate[:,0].square()
    idx = idx[outside]
    if not len(idx):
        return photon
    revised = photon.clone()
    revised[idx,0] = torch.linalg.vector_norm(photon[idx,1:],dim=1)
    return revised
