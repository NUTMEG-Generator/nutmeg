"""Replay frozen W1 sweep endpoints and identify the parameters with largest gradients."""
from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import math
from pathlib import Path
import sys

import t5_sweep91 as T
import torch


SELECT = ('photon-soft', 'xs-low', 'Q-noncomove-low')


def score_with_parameters(model, batch, enc, physical, width, name, seed):
    function = torch.autograd.grad
    names = [name for name, t in model.named_parameters() if t.requires_grad]
    sizes = {}
    module_sizes = defaultdict(float)
    atan2 = torch.atan2
    angles = []

    def track_angle(y, x, *args, **kwargs):
        angle = atan2(y, x, *args, **kwargs)
        caller = sys._getframe(1).f_code.co_name
        if caller not in ('flow_raw', 'unpack') or not angle.requires_grad:
            return angle
        norm = torch.hypot(x.detach().double(), y.detach().double())
        item = dict(kind='final_reference' if caller == 'flow_raw' else 'interlayer_shift')
        angles.append(item)

        def accumulate(grad):
            grad = grad.detach().double().abs()
            active = (grad > 0) & torch.isfinite(grad) & (norm > 0) & torch.isfinite(norm)
            if bool(active.any()):
                ratio = grad[active] / norm[active]
                j = ratio.argmax()
                item.update(active=int(active.sum()), min_active_vector_norm=float(norm[active].min()),
                            vector_norm_at_max=float(norm[active][j]), angle_grad_at_max=float(grad[active][j]),
                            max_vector_chain_norm=float(ratio[j]))
            return None

        angle.register_hook(accumulate)
        return angle

    def capture(*args, **kwargs):
        gradients = function(*args, **kwargs)
        assert len(names) == len(gradients)
        for key, value in zip(names, gradients):
            if value is not None:
                total = float(value.detach().double().square().sum())
                sizes[key] = math.sqrt(total)
                module_sizes[key.split('.')[0]] += total
        return gradients

    torch.autograd.grad = capture
    torch.atan2 = track_angle
    try:
        report = T.score(model, batch, enc, physical, width, name, seed)
    finally:
        torch.autograd.grad = function
        torch.atan2 = atan2
    report['learned_atan2'] = angles
    report['phi_flow_gradient_norm'] = math.sqrt(module_sizes.get('phi_flow', 0.0))
    report['largest_weight_gradients'] = sorted(sizes.items(), key=lambda p: -p[1])[:10]
    report['largest_modules'] = sorted(((key, math.sqrt(value)) for key, value in module_sizes.items()),
                                       key=lambda p: -p[1])[:8]
    return report


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trace_dir',type=Path)
    parser.add_argument('written',type=Path)
    parser.add_argument('--compare-v1',action='store_true')
    parser.add_argument('--select',choices=SELECT,action='append')
    args = parser.parse_args()
    trace_dir, written = args.trace_dir, args.written
    selection = tuple(args.select or SELECT)
    receipt = json.loads((trace_dir / 'run.json').read_text())
    config = receipt['config']
    source = Path(T.__file__).parent
    for name, expected in config['source'].items():
        assert hashlib.sha256((source / name).read_bytes()).hexdigest() == expected, name
    summary = json.loads((trace_dir / 'summary.json').read_text())
    _, model = T.paired_models(Path(config['checkpoint']), False)
    T.G.install(T.SCALES)
    ctx = type('Stream', (), dict(dev=T.C91.dev, props=None))()
    table = T.C91.FS.ShardStream._load(ctx, summary['shard'])
    Mb0 = config['chunk']
    assert all(summary['paths'][n]['shard_row'] < Mb0 for n in selection)
    rows = table.gather(torch.arange(Mb0))
    rows = T.C91.bld65.with_parse(rows, 1)
    rows, _ = T.bld63.reorder_rows(rows)
    width = int(rows['slot_mask'].sum(1).max())
    bt, enc, width = T.C91.FS.enc_inputs_mb(T.C91.m_ctx, T.C91.table, rows, width)
    geo = T.C91.GF.geometry(bt, width, T.C91.RULE, switch=T.C91.SWITCH)
    paths = {}
    for name, b, path, seed in T.paths_for_rows(bt, geo, set(selection)):
        expected = summary['paths'][name]
        if name not in paths and b == expected['shard_row'] and all(expected[k] == seed[k] for k in seed):
            paths[name] = (b, path, seed)
    assert set(paths) == set(selection)
    report = {'sweep': str(trace_dir), 'source': config['source'], 'trajectories': {}}
    for name in selection:
        b, path, seed = paths[name]
        row = T.batch_row(bt, b, Mb0)
        renc = tuple(x[b:b+1] for x in enc)
        original = json.loads((trace_dir / (name + '.json')).read_text())
        items = []
        for point in original['points'][-6:]:
            actual = score_with_parameters(model, row, renc, path(point['target']), width, name, seed)
            assert actual['status'] == 'finite', (name, actual['status'])
            if args.compare_v1:
                mode = model.az91_mode
                model.az91_mode = 'stag'
                try:
                    staged = score_with_parameters(model, row, renc, path(point['target']), width, name, seed)
                finally:
                    model.az91_mode = mode
                assert staged['status'] == 'finite', (name, staged['status'])
                actual['v1_staggered_same_weights'] = staged
            actual.update(target=point['target'], original_log_density=point['log_density'],
                          original_gradient_norm=point['gradient_norm'])
            items.append(actual)
            print(name, point['target'], actual['gradient_norm'], actual['largest_modules'][:3],
                  actual.get('v1_staggered_same_weights',{}).get('gradient_norm'), flush=True)
        report['trajectories'][name] = dict(shard_row=b, seed=seed, points=items)
        T.write_json(written, report)


if __name__ == '__main__':
    main()
