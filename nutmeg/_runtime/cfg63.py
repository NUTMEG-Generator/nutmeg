"""Test 63 O1: config M0fRgEWTO63 = M0fRgEWTP62 (T51 + parsed composites, Test 62 2b kinematics with the xcls62 excess-head class
embedding) in OBJECT ORDER (DESIGN63): rows permuted into the flattened object order (bld63), the class gate / member pointer /
inner decisions replaced by the chooser over species + VOC62 classes (pret63). install(cfg33) registers it process-locally
(after cfg62) and makes cfg33.model_class return pret63.PRET for it."""
from __future__ import annotations


def install(C):
    import cfg62
    cfg62.install(C)
    if 'M0fRgEWTO63' not in C.CONFIGS:
        C.CONFIGS['M0fRgEWTO63'] = dict(C.CONFIGS['M0fRgEWTP62'], o63=True)
    if getattr(C.model_class, '_cfg63', False):
        return
    orig = C.model_class

    def model_class(config):
        if isinstance(config, str) and C.CONFIGS[config].get('o63'):
            import pret63
            return pret63.PRET
        return orig(config)
    model_class._cfg63 = True
    for a in ('_pret52', '_idx52', '_cfg59', '_cfg61', '_cfg62'):
        if getattr(orig, a, False):
            setattr(model_class, a, True)
    C.model_class = model_class


def attach_species(mdl, dev):
    import cfg62
    cfg62.attach_species(mdl, dev)
