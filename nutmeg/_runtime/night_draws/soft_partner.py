"""Resolve the soft massive-pair lower branch using separate kinetic energies."""
import torch


def install():
    import geom91 as G

    old=G.partner_window91

    def window(Ep,w,mi,mj,Emax,fixedE,*,Tmax=None):
        result=old(Ep,w,mi,mj,Emax,fixedE,Tmax=Tmax)
        if Tmax is None:
            return result
        possible=result["soft"] & (mi>0)&(mj>0)&~fixedE&(Tmax>0)
        # E_p and E_max can both round to their rest masses.  The
        # equivalent comoving predicate compares nonnegative kinetic parts.
        mass_shell_energy=torch.hypot(w,mi)
        Ti=w*(w/(mass_shell_energy+mi).clamp_min(G.TINY))
        physical=mj*Ti <= mi*Tmax
        change=possible & (physical!=result["threshold"])
        if not bool(change.any()):
            return result
        gap=G.comoving_gap(Emax,result["pmax"],Ep,w,mi,mj)
        low=torch.where(physical,0.,gap)
        qlo,mlo=G.H.mass_excess(low,mi+mj)
        values=dict(threshold=physical,k_lo=low,K_lo=low+mi*mj,Qlo=qlo,m_lo=mlo)
        return {**result,**{name:torch.where(change,val,result[name]) for name,val in values.items()}}

    G.partner_window91=window
    return lambda:setattr(G,"partner_window91",old)
