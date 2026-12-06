"""Load run contracts through the reference eval76 entry points with strict state loading."""
import os
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
E65 = os.environ.get('E65', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test76_initial_tokens/eval76')
for path in (E65, os.environ.get('SC_S90', str(HERE.parent / 'source90')), str(HERE)):
    if path not in sys.path:
        sys.path.insert(0, path)

from contract91 import validate
from night_chart import precision
import mdl65

# mdl65's own installer caches one cfg65 arm family per process.
_original = mdl65.prepare
_peek = mdl65.peek
_native_open_model = mdl65.open_model
_restore_geometry = None


def peek(path):
    kind, contract, obj = _peek(path)
    validate(contract)
    return kind, contract, obj


mdl65.peek = peek


def prepare(path):
    global _restore_geometry
    kind, contract, obj, trainer, config, pc = _original(path)
    record = validate(contract)
    width_mode = precision.partner_width_mode(
        record.get('precision91') if record else None,
        checkpoint_mode=record.get('partner_width91') if record else None,
    )
    if _restore_geometry is not None:
        _restore_geometry()
        _restore_geometry = None
    reference_builder = getattr(trainer.build_model, '_base_for91', trainer.build_model)
    trainer.build_model = reference_builder
    base = contract.get('k90')
    if base is None:
        return kind, contract, obj, trainer, config, pc
    import k90
    if record is not None:
        import geom91
        restore_chart = geom91.install(record['chart91']['scales'])
        _restore_geometry = restore_chart
        if 'precision91' in record:
            try:
                restore_precision = precision.geometry(record['precision91'], partner_width=width_mode)
            except BaseException:
                restore_chart()
                _restore_geometry = None
                raise

            def _restore_geometry():
                restore_precision()
                restore_chart()

    def build_model(*args, **kwargs):
        mdl, loaded = reference_builder(*args, **kwargs)
        tr = base.get('trunk', {})
        opts = {k: tr[k] for k in ('layers', 'heads', 'ff_mult', 'out_gain', 'learn_gain') if k in tr}
        k90.install(mdl, dict(opts, mem=base.get('mem', True)), mode=base['mode'], seed=base['seed'])
        if record is not None:
            import k91
            k91.install(mdl, record, seed=9100 + int(contract['seed']))
            if width_mode != "reference":
                mdl.partner_width_implementation91 = width_mode
        offset = contract.get('stag90') or {}
        if offset.get('mode') == 'fn':
            _offset(mdl, offset['a'], offset['s'])
        return mdl, loaded

    build_model._base_for91 = reference_builder
    trainer.build_model = build_model
    return kind, contract, obj, trainer, config, pc


def _offset(mdl, a, s):
    import torch
    original = mdl.flow_raw
    ca, sa = math.cos(s), math.sin(s)
    def flow_raw(*args):
        raw, alpha = original(*args)
        start = mdl.flow_L * 3 * mdl.flow_K
        re, im = raw[..., start::2] + 1.0, raw[..., start+1::2]
        rot = torch.stack((ca * re - sa * im - 1.0, sa * re + ca * im), dim=-1)
        return torch.cat((raw[..., :start], rot.flatten(-2)), -1), alpha - a
    mdl.flow_raw = flow_raw


mdl65.prepare = prepare


def open_model(path, dev='cpu', *, for_open_remnant=False):
    model, info = _native_open_model(path, dev=dev)
    if 'open_remnant91' in info['contract'] and not for_open_remnant:
        raise ValueError('This checkpoint uses the expanded nuclear catalog. Load it with the open_remnant91 adapter.')
    if 'topology91' in info['contract']:
        from night_draws import exact_topology
        exact_topology.install(info['topo'])
    return model, info


mdl65.open_model = open_model
