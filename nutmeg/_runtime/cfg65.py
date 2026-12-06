"""Test 65 configs (DESIGN65 / PREREG65): O65A, O65B, O65C, O65D, registered process-locally on cfg33 (after cfg63).

Every config is M0fRgEWTO63 (O1: T51 chain + parsed composites in object order, chooser over species + classes) plus
  o65         the arm letter (model class: A / B = pret63.PRET (counts given), C / D = F's free-chooser class pret65f.PRET)
  aux_heads   SC_AUX_HEADS=1: the complete-component aux trains only the channel heads (aux65)
  ch_hidden   SC_CH_HIDDEN=h: chooser hidden width (O1: 256; Test 65: 512 in every arm; fork_rng-seeded init kept)
  no_cluster  SC_NO_CLUSTER=1 / no_tr SC_NO_TR=1: cluster / TR channels removed (chan65)
The values are read from the environment at install() and stored in the config dict, so the model constructor gets them as
keyword arguments and the final arm file's 'options' records them. The B / D parse (SC_PARSE65, bld65) and the VOC65
vocabulary (SC_VOC62 pointed at VOC65.json, SC_SIG61 at its structure family) are batch-builder / process settings, recorded
in the trainer contract (contract['t65']).
With every switch unset, O65A's model is bitwise the O1 build (check65 REF): the class only adds methods that dispatch to
the base when off.

Evaluation (agent E, INTERFACE65_M.md): setup(contract) then build_eval(ck)."""
from __future__ import annotations

import os
import sys

ARMS = ('A', 'B', 'C', 'D')
R = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
HERE = os.path.dirname(os.path.abspath(__file__))
_CLS = {}


def switches(env=None):
    E = (env or os.environ).get
    ah = E('SC_AUX_HEADS', '0')                 # '1' = second head pass (aux65.AuxHeads), 'gate' = cotangent gate (AuxGate)
    assert ah in ('0', '1', 'gate'), ah
    return dict(aux_heads=ah != '0', aux_mode='gate' if ah == 'gate' else 'pass2', ch_hidden=int(E('SC_CH_HIDDEN', '256')),
                no_cluster=E('SC_NO_CLUSTER', '0') == '1', no_tr=E('SC_NO_TR', '0') == '1')


def t65_record(config):
    """The contract record of the Test 65 settings (trainer): arm, model switches and the B / D parse / vocabulary paths."""
    E = os.environ.get
    d = dict(arm=config[-1], **switches())
    for k in ('SC_PARSE65', 'SC_VOC62', 'SC_SIG61', 'SC_PARSE65_STUB', 'SC_PARSE65_PI', 'SC_C65_K', 'SC_VAL_DRAWS'):
        if E(k):
            d[k] = E(k)
    if d['arm'] in ('C', 'D'):
        fp = f65_fingerprint()
        if fp is not None:
            d['f65'] = fp
    return d


def class_for(arm):
    """The model class of an arm: base (O1 for A / B, F's free chooser for C / D) + aux65.AuxHeads + chan65.Chan."""
    if arm in _CLS:
        return _CLS[arm]
    import aux65
    import chan65
    import chooser63 as CH
    import pret63
    if arm in ('A', 'B'):
        base = pret63.PRET
    else:                                      # INTERFACE65_F: the free chooser is a mixin over pret63 (C) or the B setup (D);
        import pret65f                         # here D = the same free class with B's channel removal (Chan flags), and
        base = pret65f.make(pret63.PRET)       # AuxHeads / Chan stay outermost so their nll / hooks wrap F's

    class PRET65(aux65.AuxHeads, aux65.AuxGate, chan65.Chan, base):
        def __init__(self, context_width, capacity, n_modes, **kw):
            a = kw.pop('o65', arm)
            ah = bool(kw.pop('aux_heads', False))
            am = str(kw.pop('aux_mode', 'pass2'))
            chh = int(kw.pop('ch_hidden', CH.HIDDEN))
            nc, nt = bool(kw.pop('no_cluster', False)), bool(kw.pop('no_tr', False))
            if a in ('C', 'D'):
                kw['ch_hidden'] = chh                  # F's chooser takes its width
            super().__init__(context_width, capacity, n_modes, **kw)
            if a in ('A', 'B') and chh != CH.HIDDEN:   # O1's chooser rebuilt at the new width (own fork_rng seed: the global
                old = self.ch63                        # RNG stream, hence every other module's initialisation, is untouched)
                n_tok = int(self.encoder.norm.normalized_shape[0])
                self.ch63 = CH.Chooser(self.gru.hidden_size, n_tok, n_tok, n_types=old.n_types, n_extra=old.n_extra, hidden=chh)
            self.o65, self.aux_heads, self.aux_mode, self.ch_hidden, self.no_cluster, self.no_tr = a, ah, am, chh, nc, nt
            if nc:
                self.clusters = False
    PRET65.__name__ = PRET65.__qualname__ = 'PRET65' + arm
    _CLS[arm] = PRET65
    return PRET65


def install(C):
    """Register O65A..D (switch values from the environment now) and route cfg33.model_class to class_for. Idempotent."""
    import cfg63
    cfg63.install(C)
    base = C.CONFIGS['M0fRgEWTO63']
    sw = switches()
    for arm in ARMS:
        C.CONFIGS['O65' + arm] = dict(base, o65=arm, **sw)
    if getattr(C.model_class, '_cfg65', False):
        return
    orig = C.model_class

    def model_class(config):
        if isinstance(config, str) and C.CONFIGS[config].get('o65'):
            return class_for(C.CONFIGS[config]['o65'])
        return orig(config)
    model_class._cfg65 = True
    for a_ in ('_pret52', '_idx52', '_cfg59', '_cfg61', '_cfg62', '_cfg63'):
        if getattr(orig, a_, False):
            setattr(model_class, a_, True)
    C.model_class = model_class


def install_geometry_pre(GF, config):
    """Before bld62 / bld63 (INTERFACE65_F): C / D: free65.install_geometry(GF) (free-mode suffix bounds in the inner T51
    and bld59 term geometry). No-op for A / B and other configs."""
    import cfg33 as C
    if C.CONFIGS.get(config, {}).get('o65') in ('C', 'D'):
        import free65
        free65.install_geometry(GF)


def install_geometry(FS, GF, config):
    """After bld63.install (training process for the validation chunks, and the builder process): B / D: bld65 (the
    probabilistic parse in fastsc.finish, outermost); C / D: free65.install_objects(GF) (geo['c65o'])."""
    import cfg33 as C
    arm = C.CONFIGS.get(config, {}).get('o65')
    if arm is None:
        return
    if os.environ.get('SC_PARSE65'):
        import bld65
        bld65.install(FS)
    if arm in ('C', 'D'):
        import free65
        free65.install_objects(GF)


def f65_fingerprint():
    """F's lb65 table fingerprint for the resume contract (C / D), if pret65f / free65 expose one."""
    for mod in ('pret65f', 'free65', 'lb65'):
        try:
            M_ = __import__(mod)
        except ImportError:
            continue
        fn = getattr(M_, 'fingerprint', None)
        if fn is not None:
            return fn()
    return None


# ================================================================================================ evaluation (agent E)
def setup(contract=None, arm=None):
    """sys.path / environment for building an O65 checkpoint on CPU (call BEFORE importing cfg33 & co.). The switches and
    the vocabulary come from the contract's t65 record (else the arm defaults of the launch: aux heads on, chooser 512,
    B / D without cluster / TR)."""
    t = dict((contract or {}).get('t65') or {})
    arm = arm or t.get('arm') or (contract or {}).get('arm')
    assert arm in ARMS, arm
    for p_ in (R + '/test52_trainer_speed', R + '/test59_recursive_subsystems/source'):
        if p_ not in sys.path:
            sys.path.append(p_)
    if HERE not in sys.path:
        sys.path.insert(0, HERE)
    os.environ['SC_CH62'] = '0'; os.environ['SC_XSCLS62'] = '1'
    os.environ.setdefault('T29_DEVICE', 'cpu')
    os.environ['SC_SIG61'] = t.get('SC_SIG61', R + '/test61_parsed_composites/s12/results/SIG61.json')
    os.environ['SC_VOC62'] = t.get('SC_VOC62', R + '/test62_signature_first/results/VOC62.json')
    if t.get('SC_PARSE65'):
        os.environ['SC_PARSE65'] = t['SC_PARSE65']
    os.environ['SC_AUX_HEADS'] = ('gate' if t.get('aux_mode') == 'gate' else '1') if t.get('aux_heads', True) else '0'
    os.environ['SC_CH_HIDDEN'] = str(t.get('ch_hidden', 512))
    os.environ['SC_NO_CLUSTER'] = '1' if t.get('no_cluster', arm in ('B', 'D')) else '0'
    os.environ['SC_NO_TR'] = '1' if t.get('no_tr', arm in ('B', 'D')) else '0'
    os.environ['SC_CONFIG'] = 'O65' + arm
    return arm


def build_eval(ck, ema=True, dev='cpu'):
    """The model of an O65 snapshot / resume file (keys model, ema, contract) or arm file (state / final_state, contract):
    trainsc65.build_model with the contract's sizes, weights loaded (EMA for a snapshot when ema), eval mode. Call setup()
    first, in a process that builds only this arm family (the class vocabulary is process-global)."""
    import torch
    import trainsc65 as T
    c = ck['contract']
    cfg = c['config']
    T.CONFIG = cfg
    import t29
    m, table0 = t29.build_m(dev)

    def num(x):
        x = float(x)
        return int(x) if x == int(x) else x
    tw = num(c.get('trunk_width', c.get('width', 1)))
    hw = num(c.get('head_width', tw))
    mdl, _ = T.build_model(m, tw, int(c.get('depth', 1)), seed=0, head_width=hw)
    if isinstance(c.get('t70'), dict):                 # Test 70: the stabilisers recorded in the contract (stab70; as the trainer)
        import stab70
        stab70.install(mdl, c['t70'])
    if c.get('arm') in ('C', 'D'):                     # F: the sampler places picked species with the lane's identity table
        import pret65f
        pret65f.attach_identity(mdl, m, table0)
    if 'model' in ck:
        sd = {k: v.detach().cpu().clone() for k, v in ck['model'].items()}
        if ema and ck.get('ema') is not None:
            names = [n for n, _ in mdl.named_parameters()]
            assert len(names) == len(ck['ema']), (len(names), len(ck['ema']))
            for n_, t_ in zip(names, ck['ema']):
                assert sd[n_].shape == t_.shape, n_
                sd[n_] = t_.detach().cpu().clone()
    else:
        sd = ck['final_state']
    mdl.load_state_dict(sd)
    mdl.__dict__.pop('_sc48_absent_val', None)
    import cfg33 as C
    if C.CONFIGS[cfg].get('cmp62'):
        import cfg62
        cfg62.attach_species(mdl, dev)
    return mdl.to(dev).eval()
