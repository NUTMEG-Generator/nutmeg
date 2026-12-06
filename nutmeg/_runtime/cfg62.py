"""Test 62: config M0fRgEWTP62 = M0fRgEWT + parsed composites with class-first structure heads (pret62). install(cfg33)
registers it process-locally (cfg33.py on disk untouched), configures the structure family and the class vocabulary
(cmp62.configure: SC_SIG61, SC_VOC62) and makes cfg33.model_class return pret62.PRET for it. cfg61's M0fRgEWTP (the Test 61'
model, used read-only by the R0 readout) is registered too."""
from __future__ import annotations


def install(C):
    import cfg61
    cfg61.install(C)
    import cmp62
    cmp62.configure()
    if 'M0fRgEWTP62' not in C.CONFIGS:
        C.CONFIGS['M0fRgEWTP62'] = dict(C.CONFIGS['M0fRgEWT'], cmp62=True)
    if getattr(C.model_class, '_cfg62', False):
        return
    orig = C.model_class

    def model_class(config):
        if isinstance(config, str) and C.CONFIGS[config].get('cmp62'):
            import pret62
            return pret62.PRET
        return orig(config)
    model_class._cfg62 = True
    for a in ('_pret52', '_idx52', '_cfg59', '_cfg61'):
        if getattr(orig, a, False):
            setattr(model_class, a, True)
    C.model_class = model_class


def attach_species(mdl, dev):
    import cfg61
    cfg61.attach_species(mdl, dev)
