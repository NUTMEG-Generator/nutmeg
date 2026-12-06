"""Test 64 evaluation: the one place where an O1 capacity-grid checkpoint is (re)built on CPU (sourceG).
  setup()          sys.path / env as the Test 63 O1 lane (sourceG first, test52 + test59 source appended; SC_CH62=0,
                   SC_XSCLS62=1, SC_SIG61, SC_VOC62) -- call BEFORE importing cfg33 & co.
  install(C, eval_map)  cfg62 + cfg63 (M0fRgEWTO63) registered on cfg33; pret63c.EVAL_MAP (draws in the standard slot format)
  build(m, contract, seed=0)  the model of a trainsc64 contract: trunk width (trunk_width, else width), head width
                   (head_width, else the trunk width), depth (GRU + encoder layers). width_opts / build_model below are
                   trainsc64.py's (copied verbatim, so the lane process does not import the trainer); check_against_trainer()
                   verifies the copy against trainsc64 itself (parameter names and shapes) for a contract.
Configs other than M0fRgEWTO63 (C, C', B1 references) are not built here."""
import os
import sys

R = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
SRC = os.environ.get('G64_SRC', R + '/test64_o1_capacity_grid/sourceG')


def setup():
    for p_ in (R + '/test52_trainer_speed', R + '/test59_recursive_subsystems/source'):
        if p_ not in sys.path:
            sys.path.append(p_)
    if SRC not in sys.path:
        sys.path.insert(0, SRC)
    os.environ['SC_CH62'] = '0'; os.environ['SC_XSCLS62'] = '1'
    os.environ.setdefault('SC_SIG61', R + '/test61_parsed_composites/s12/results/SIG61.json')
    os.environ.setdefault('SC_VOC62', R + '/test62_signature_first/results/VOC62.json')
    os.environ.setdefault('T29_DEVICE', 'cpu')


def install(C, eval_map=True):
    import cfg62
    cfg62.install(C)
    import cfg63
    cfg63.install(C)
    import pret63c
    pret63c.EVAL_MAP = bool(eval_map)
    for mod in ('cfg62', 'cfg63', 'pret63', 'pret63c'):
        f = sys.modules[mod].__file__ if mod in sys.modules else None
        assert f is None or os.path.dirname(os.path.abspath(f)) == SRC, (mod, f, SRC)


def width_opts(w, head_w=None):
    """trainsc64.width_opts (verbatim)."""
    hw = w if head_w is None else head_w
    o = {}
    if w != 1:
        o.update(gru=int(128 * w), width=int(64 * w))
    if hw != 1:
        o.update(hidden=int(512 * hw), xi_hidden=int(512 * hw), pair_hidden=int(256 * hw), q_hidden=int(384 * hw))
    if w != 1 and hw == w:                    # the original key order (bitwise the same options dict)
        o = dict(gru=int(128 * w), hidden=int(512 * w), xi_hidden=int(512 * w), pair_hidden=int(256 * w), q_hidden=int(384 * w),
                 width=int(64 * w))
    return o


def _build_model(C, config, m, width=1, depth=1, seed=1, warm=False, head_width=None):
    """trainsc64.build_model (verbatim, with C / CONFIG passed in)."""
    import torch
    import torch.nn as nn
    o = dict(width_opts(width, head_width))
    if depth != 1:
        o['encoder_layers'] = int(depth)
    mdl, loaded = C.build(m, config, seed=seed, warm=warm, opts=o)
    if depth != 1:
        assert not warm, 'the v3 warm start exists only at depth 1'
        g = mdl.gru
        n_rec = 0
        if getattr(mdl, 'rec', False):
            import rec49
            n_rec = int(getattr(mdl, 'n_gru_extra', rec49.D_REC))
        torch.manual_seed(seed + 7919)
        base = nn.GRU(g.input_size - n_rec, g.hidden_size, num_layers=int(depth), batch_first=True)
        if n_rec:
            st = torch.get_rng_state()
            wide = nn.GRU(g.input_size, g.hidden_size, num_layers=int(depth), batch_first=True)
            torch.set_rng_state(st)
            with torch.no_grad():
                for name, p in wide.named_parameters():
                    q = getattr(base, name)
                    if name == 'weight_ih_l0':
                        p.zero_(); p[:, :q.shape[1]] = q
                    else:
                        p.copy_(q)
            base = wide
        mdl.gru = base
    return mdl, loaded


def sizes(contract):
    def num(x):
        x = float(x)
        return int(x) if x == int(x) else x
    tw = num(contract.get('trunk_width', contract.get('width', 1)))
    hw = num(contract.get('head_width', tw))
    return tw, hw, int(contract.get('depth', 1))


def build(m, contract, seed=0):
    import cfg33 as C
    cfg = contract.get('config', 'M0f')
    assert cfg == 'M0fRgEWTO63', cfg
    tw, hw, d = sizes(contract)
    mdl, _ = _build_model(C, cfg, m, tw, d, seed=seed, head_width=hw)
    return mdl


def check_against_trainer(m, contract):
    """Parameter names / shapes of build() == trainsc64.build_model's for this contract (run in a separate process)."""
    import trainsc64 as T
    T.CONFIG = contract['config']
    tw, hw, d = sizes(contract)
    ref, _ = T.build_model(m, tw, d, seed=0, head_width=hw)
    mine = build(m, contract)
    a = [(n, tuple(p.shape)) for n, p in ref.named_parameters()]
    b = [(n, tuple(p.shape)) for n, p in mine.named_parameters()]
    return a == b, len(a), sum(p.numel() for p in mine.parameters())
