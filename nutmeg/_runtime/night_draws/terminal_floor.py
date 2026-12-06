"""Use the physical terminal-particle floor throughout chart building and emission."""
import torch

from night_draws.support import signed_mass_margin


def exclusive_suffix_mass(mass,mask):
    """Sum only masses strictly after the current slot; the last summand survives exactly."""
    included=mass.masked_fill(~mask,0).flip(1).cumsum(1).flip(1)
    return torch.cat((included[:,1:],torch.zeros_like(included[:,:1])),dim=1)


def install(*, include_zero=False):
    import geofast33 as gf
    import geom91
    native_geometry=gf.tf_geometry
    legacy_suffix=geom91.brc.suffix_mass
    geom91.brc.suffix_mass=exclusive_suffix_mass

    def measured_geometry(p,mask,fixed,lower,variable,reference,kmag,*args,**kwargs):
        out=native_geometry(p,mask,fixed,lower,variable,reference,kmag,*args,**kwargs)
        dep=(mask.sum(1)-1).clamp_min(0).long()
        row=torch.arange(len(mask),device=mask.device)
        floor=lower[row,dep].double()
        floor_eligible = floor >= 0 if include_zero else floor > 0
        selected=row[variable[row,dep].bool() & (dep>0) & floor_eligible]
        if len(selected):
            excess=signed_mass_margin(p[selected,dep[selected]].double(),floor[selected])
            inside=(excess>0)
            if include_zero:
                inside &= p[selected,dep[selected],0]>0
            outside=selected[~inside]
            out["row_ok"][outside]=False
            out["split_ok"][outside,dep[outside]-1]=False
        return out

    gf.tf_geometry=measured_geometry
    def undo():
        gf.tf_geometry=native_geometry
        geom91.brc.suffix_mass=legacy_suffix
    return undo
