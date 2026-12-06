"""Test 65 evaluation: the ONE place where a checkpoint becomes a CPU model (any arm kind). One kind per process.
  peek(path)        -> (kind, contract, obj)   kind 'g64' (Test 64 O1, config M0fRgEWTO63: built by Test 64's evalG/gbuild.py from
                       sourceG, exactly as leakgenG / nll64b) or 't65' (a Test 65 arm: source65 + agent M's eval interface)
  open_model(path)  -> mdl (eval, CPU, strict load of the EMA weights / arm state), info dict:
                       kind, arm ('g64ref' | 'A'..'D'), free (C / D generate the species), prob (B / D: S0P parse), step, config,
                       contract, m (t29 model tables), table, C (cfg33), PC (pret63c), T (trainer module)
  arm_of(contract)  -> 'g64ref' | 'A' | 'B' | 'C' | 'D'
  ema_state(mdl, obj)  EMA weights of a training snapshot ({model, ema, contract, step}) or the 'state' of an evaluation arm.
Test 65 contracts: INTERFACE65_M.md. Until cfg65.build_eval exists, t65 arms raise a clear error."""
import os
import sys

R = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
G64 = R + '/test64_o1_capacity_grid'
G65 = R + '/test65_free_chooser_prob_groups'
SRC64 = G64 + '/sourceG'
SRC65 = os.environ.get('G65_SRC', G65 + '/source65')
G66 = R + '/test66_free_chooser_envelope'
SRC66 = os.environ.get('G66_SRC', G66 + '/source66')      # Test 66 (E / Ep): source65 + the envelope switch SC_ENV66
G67 = R + '/test67_factorised_topology'
SRC67 = os.environ.get('G67_SRC', G67 + '/source67')      # Test 67 (F): source65 + topology block T (topo67, lb67; INTERFACE67.md)
G70 = R + '/test70_stabilised_F'
SRC70 = os.environ.get('G70_SRC', G70 + '/source70')      # Test 70 (Fs): source68 + DESIGN70 stabilisers (contract 't70'; stab70)
G73 = R + '/test73_scratch_noclip'
SRC73 = os.environ.get('G73_SRC', G73 + '/source73')      # Test 73 (Fn / Fc): source70 + SC_QKCAP72 (contract 't72' = attention cap)
G76 = R + '/test76_initial_tokens'
SRC76 = os.environ.get('G76_SRC', G76 + '/source76')      # Test 76 (G2): source74 + C (topo76: initial tokens, generated s; contract 't76')
G64_CONFIGS = ('M0fRgEWTO63',)
_KIND = None


def peek(path):
    import torch
    obj = torch.load(path, map_location='cpu', weights_only=False)
    c = obj['contract']
    kind = 'g64' if c.get('config') in G64_CONFIGS and not c.get('arm') else 't65'     # O65A..D (INTERFACE65_M)
    return kind, c, obj


def arm_of(contract):
    a = contract.get('arm')
    if a:
        return str(a)
    return 'g64ref' if contract.get('config') in G64_CONFIGS else '?'


def setup(kind):
    """sys.path / env (before any model import), as leakgenG / nll64b; the Test 65 tree for t65 arms."""
    global _KIND
    assert _KIND in (None, kind), ('one model kind per process', _KIND, kind)
    _KIND = kind
    os.environ['G64_SRC'] = SRC64 if kind == 'g64' else SRC65
    os.environ['SC_CH62'] = '0'; os.environ['SC_XSCLS62'] = '1'
    os.environ.setdefault('SC_T', R + '/test46_scaling_speed')
    os.environ.setdefault('T29_DEVICE', 'cpu')
    if kind == 'g64':
        os.environ['SC_SIG61'] = R + '/test61_parsed_composites/s12/results/SIG61.json'
        os.environ['SC_VOC62'] = R + '/test62_signature_first/results/VOC62.json'
    if kind == 'g64':
        os.environ['SC_CONFIG'] = 'M0fRgEWTO63'
    else:
        return None                              # Test 65 arms: cfg65.setup (in _install_t65) owns the paths / env
    if G64 + '/evalG' not in sys.path:
        sys.path.insert(0, G64 + '/evalG')
    import gbuild
    gbuild.SRC = os.environ['G64_SRC']
    if gbuild.SRC not in sys.path:
        sys.path.insert(0, gbuild.SRC)
    return gbuild


def _install_g64():
    import trainsc64 as T  # noqa: F401  (paths and installs, as leakgenG)
    import cfg33 as C
    import pret52
    import tr52, tr51
    tr51.tf_tr = tr52.tf_tr
    pret52.install_idx(C)
    import cfg62, cfg63
    cfg62.install(C); cfg63.install(C)
    import pret63c as PC
    return T, C, PC


FAST65 = dict(SC_TR52='1', SC_PRET52='1', SC_IDX52='1', SC_NODES52='1')   # the launch's exact-speed switches (Test 64 / 65 recipe)


def src_of(contract, path=None):
    """Code tree of a Test 65 / 66 arm (one per process): Test 66's source66 when the contract records the envelope switch
    (env66_delta, top level or in the t65 record) or the checkpoint / its source snapshot lies under the Test 66 run tree;
    else source65 (every Test 65 arm, unchanged). An explicit G65_SRC in the environment wins."""
    if os.environ.get('G65_SRC'):
        return SRC65
    t = contract.get('t65') if isinstance(contract.get('t65'), dict) else {}
    srcs = [str(x) for x in (path, contract.get('g65_src')) if x]
    if isinstance(contract.get('t76'), dict) or any(x.startswith(G76 + '/') for x in srcs):
        return SRC76                                           # Test 76: G2 (source76 = source74 + topo76)
    if isinstance(contract.get('t72'), dict) or any(x.startswith(G73 + '/') for x in srcs):
        if isinstance(contract.get('t72'), dict):                # the cap patches pret31.PRET.pool when trainsc65 is imported
            os.environ['SC_QKCAP72'] = str(contract['t72']['qkcap'])
        return SRC73                                           # Test 73: Fn / Fc (source73 = source70 without the cap)
    if isinstance(contract.get('t70'), dict) or any(x.startswith(G70 + '/') for x in srcs):
        return SRC70                                           # Test 70: Fs's tree (stab70 applied by its cfg65.build_eval)
    if isinstance(contract.get('t67'), dict) or any(x.startswith(G67 + '/') for x in srcs):
        return SRC67                                           # Test 67: F's tree (shadows source65's modules)
    if contract.get('env66_delta') is not None or t.get('env66_delta') is not None or any(x.startswith(G66 + '/') for x in srcs):
        return SRC66
    return SRC65


def _install_t65(contract, path=None):
    """INTERFACE65_M: cfg65.setup(contract) BEFORE the cfg33 imports (switches + vocabulary + SC_PARSE65 from the contract's t65
    record; one arm per process), then the trainer's geometry / model-class install sequence in trainsc65.main's order
    (check65.installs + cfg65.install_geometry_pre for C / D), so evaluation geometry = the trainer's validation geometry.
    The code tree is src_of(contract, path): source66 for Test 66 arms, source65 otherwise."""
    src = src_of(contract, path)
    if src != SRC65:
        assert os.path.exists(os.path.join(src, 'cfg65.py')), ('Test 66 / 67 arm but no code tree', src)
        os.environ['G64_SRC'] = src
    _CACHE['src'] = src
    if src not in sys.path:
        sys.path.insert(0, src)
    try:
        import cfg65
    except ImportError as e:
        raise RuntimeError('Test 65 arm: %s/cfg65.py not importable yet: %s' % (src, e))
    cfg65.setup(contract=contract)
    for k, v in FAST65.items():
        os.environ.setdefault(k, v)
    import trainsc65 as T
    import cfg33 as C
    CONFIG = contract['config']
    T.CONFIG = CONFIG
    import fastsc as FS
    import geofast33 as GF
    import pret31
    import pret32
    GF.install([pret31, pret32])
    cf = C.CONFIGS[CONFIG]
    if cf.get('rec'):
        import rec49
        rec49.install_geometry(GF)
    if cf.get('w50'):
        import en50
        en50.install_geometry(GF)
    import nodes52
    nodes52.install()
    cfg65.install_geometry_pre(GF, CONFIG)
    if cf.get('cmp62'):
        import bld62
        bld62.STRUCT_ONLY = False
        bld62.install_geometry(GF)
        if cf.get('o63'):
            import bld63
            bld63.install(FS, GF)
        cfg65.install_geometry(FS, GF, CONFIG)
    if cf.get('tr'):
        import tr52
        tr52.install_geometry(GF)
    import pret52
    pret52.install(C)
    import geoidx52
    geoidx52.install_geometry(GF)
    pret52.install_idx(C)
    import cfg62, cfg63
    cfg62.install(C)
    cfg63.install(C)
    cfg65.install(C)
    import pret63c as PC
    _CACHE['FS'], _CACHE['GF'] = FS, GF
    return T, C, PC


def ema_state(mdl, obj):
    if 'final_state' in obj:                    # an evaluation arm, or a trainer's <tag>_ema.pt (finG: final_state = EMA)
        return obj['final_state']
    if 'state' in obj:
        return obj['state']
    names = [n for n, _ in mdl.named_parameters()]
    ema = obj.get('ema')
    assert ema is not None and len(ema) == len(names), (len(names), None if ema is None else len(ema))
    sd = {k: v.detach().cpu().clone() for k, v in obj['model'].items()}
    for n, t in zip(names, ema):
        assert sd[n].shape == t.shape, n
        sd[n] = t.detach().cpu().clone()
    return sd


_CACHE = {}


def prepare(path):
    """peek + setup + installs, once per process (the installs patch modules: never twice): (kind, contract, obj, T, C, PC)."""
    kind, c, obj = peek(path)
    if 'inst' not in _CACHE:
        _CACHE['gbuild'] = setup(kind)
        if kind == 'g64':
            T, C, PC = _install_g64()
            T.CONFIG = c['config']
        else:
            T, C, PC = _install_t65(c, path)
        _CACHE['inst'] = (kind, T, C, PC, c.get('arm'))
    k0, T, C, PC, a0 = _CACHE['inst']
    assert k0 == kind and a0 == c.get('arm'), ('one arm per process (cfg65 switches are read at install)', k0, a0, kind, c.get('arm'))
    return kind, c, obj, T, C, PC


def open_model(path, dev='cpu'):
    kind, c, obj, T, C, PC = prepare(path)
    import torch
    import t29
    if 'm' not in _CACHE:
        _CACHE['m'] = t29.build_m(torch.device(dev))
    m, table = _CACHE['m']
    if kind == 'g64':
        mdl = _CACHE['gbuild'].build(m, c)
        sd = ema_state(mdl, obj)
        mdl.load_state_dict(sd)
        mdl.eval()
        import cfg63
        cfg63.attach_species(mdl, torch.device(dev))
    else:
        import cfg65
        mdl = cfg65.build_eval(obj, ema=True, dev=dev)       # EMA weights of a snapshot, or the arm file's final_state
        sd = ema_state(mdl, obj)
        if c.get('arm') in ('C', 'D') and mdl.__dict__.get('_f65_id') is None:
            import pret65f                                    # INTERFACE65_F: the free sampler needs the identity tables
            pret65f.attach_identity(mdl, m, table)
        if isinstance(c.get('t67'), dict) or isinstance(c.get('t76'), dict):   # Test 67's T / Test 76's C (INTERFACE67.md)
            import fact67
            _CACHE['topo'], _CACHE['topo_state'] = fact67.load_topo(c, obj, dev)
            if isinstance(c.get('t76'), dict):                # Test 76: fixed s (default) or free s (the eval arm's contract 't76_s')
                _CACHE['topo'].free_s = c.get('t76_s') == 'free'
    vas = obj.get('val_at_save')
    L_ = obj.get('log')
    if isinstance(L_, list) and L_ and isinstance(L_[-1], dict) and isinstance(L_[-1].get('val_ema'), dict):
        vas = dict(raw=vas, ema=L_[-1]['val_ema'].get('nll'), step=L_[-1].get('step'))     # trainer's own EMA validation
    arm = arm_of(c)
    info = dict(kind=kind, arm=arm, free=arm in ('C', 'D') or bool(c.get('free')), prob=arm in ('B', 'D') or bool(c.get('prob')),
                step=obj.get('step'), config=c.get('config'), contract=c, path=path, m=m, table=table, C=C, PC=PC, T=T, state=sd,
                val_at_save=vas, src=_CACHE.get('src'))
    if isinstance(c.get('t67'), dict) or isinstance(c.get('t76'), dict):   # Test 67 / 76: species from T / C, kinematics from K
        info.update(fact=True, topo=_CACHE['topo'], topo_state=_CACHE['topo_state'], free_s=bool(getattr(_CACHE['topo'], 'free_s', False)))
    return mdl, info


def oracle_of(arm):
    """Test 67 amendment 1: the arm whose B' an 'oracle' eval arm (Fo) reuses on the true lists (arms65.json 'oracle_of'), else None."""
    if not arm:
        return None
    import json
    a = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arms65.json')))['arms'].get(arm) or {}
    return a.get('oracle_of')


def make_arm(src, out, arm=None):
    """Evaluation arm (EMA weights, state only, the snapshot's own keys) of a training snapshot or an existing arm:
    {state, final_state, step, contract}. arm (optional, the eval arm name): an oracle arm (Test 67's Fo) drops T -- the contract
    loses t67 (recorded as t67_oracle_of), so the arm is an ordinary counts-given B' that generates on the true lists; its code
    tree stays source67 through g65_src (the snapshot path under the Test 67 tree)."""
    import torch
    mdl, info = open_model(src)
    sd = {k: v.detach().cpu().clone() for k, v in info['state'].items()}
    obj = dict(state=sd, final_state=sd, step=info['step'], contract=dict(info['contract'], ema=0.999, g65_src=src),
               val_at_save=info.get('val_at_save'))
    ora = oracle_of(arm)
    if arm and isinstance(info['contract'].get('t76'), dict):    # Test 76: arms65.json 'free_s' -> the eval arm samples s with C
        import json
        a76 = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'arms65.json')))['arms'].get(arm) or {}
        obj['contract']['t76_s'] = 'free' if a76.get('free_s') else 'fixed'
    if info.get('fact') and ora:                  # Test 67 amendment 1 (Fo): F's own B', no topology block
        obj['contract'].pop('t67', None)
        obj['contract']['t67_oracle_of'] = ora
    elif info.get('fact'):                        # Test 67: the evaluation weights of T (the snapshot's topo_ema, else topo_model)
        obj['topo_ema'] = info['topo_state']
    torch.save(obj, out + '.tmp'); os.replace(out + '.tmp', out)
    return info


if __name__ == '__main__':                      # python mdl65.py SNAPSHOT.pt OUT_ARM.pt [EVAL_ARM_NAME]
    i = make_arm(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
    print('ARM65', sys.argv[2], 'kind', i['kind'], 'arm', i['arm'], 'step', i['step'], 'config', i['config'], 'from', sys.argv[1], flush=True)
