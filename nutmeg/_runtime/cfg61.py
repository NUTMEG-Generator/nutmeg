"""Test 61: config M0fRgEWTP = M0fRgEWT + parsed composites (pret61). install(cfg33) registers it process-locally (cfg33.py
on disk untouched), configures the structure family (cmp61.configure: SC_SIG61) and makes cfg33.model_class return
pret61.PRET for it."""
from __future__ import annotations


def install(C):
    import cmp61
    cmp61.configure()
    if 'M0fRgEWTP' not in C.CONFIGS:
        C.CONFIGS['M0fRgEWTP'] = dict(C.CONFIGS['M0fRgEWT'], cmp61=True)
    if getattr(C.model_class, '_cfg61', False):
        return
    orig = C.model_class

    def model_class(config):
        if isinstance(config, str) and C.CONFIGS[config].get('cmp61'):
            import pret61
            return pret61.PRET
        return orig(config)
    model_class._cfg61 = True
    for a in ('_pret52', '_idx52', '_cfg59'):
        if getattr(orig, a, False):
            setattr(model_class, a, True)
    C.model_class = model_class


def attach_species(mdl, dev):
    """The pret61 sampler's class -> species-code table (not a parameter or buffer: state dicts unchanged)."""
    import bld61
    if hasattr(mdl, '_spc'):
        mdl._spc = bld61.spc_table(dev)
