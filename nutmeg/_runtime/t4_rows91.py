"""Held-out shard 0005 comparison. Run via run91.sh under the reference K90 recipe."""
from __future__ import annotations

import argparse
import glob
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import time

import census91 as C91  # exact shard/parse and reference geometry installs
import torch

import bld63
import geom91
from contract91 import DEFAULT_SCALES

TOL = 1e-3


def reduce_max(values, row, n):
    dst = torch.zeros(n, dtype=values.dtype, device=values.device)
    return dst.scatter_reduce_(0, row, values, reduce='amax')


def compare(old, new, oldok, newok, rows, n):
    both = oldok & newok & torch.isfinite(old) & torch.isfinite(new)
    invalid = (oldok != newok) | ((oldok & newok) & ~both)
    delta = torch.where(both, (old - new).abs(), torch.zeros_like(old))
    return reduce_max(torch.where(invalid, torch.inf, delta).reshape(-1), rows.reshape(-1), n)


def row_delta(a, b, a_valid, b_valid):
    valid = a_valid & b_valid & torch.isfinite(a) & torch.isfinite(b)
    return torch.where(valid, (a - b).abs(), torch.inf)


def _reference_radial(geo, free):
    w = geom91.brc.mass_window(geo['kap'].clamp_min(0), geo['lo'], geo['A'])
    _, dz, valid = C91.G.eps_to_z(geo['xi'], w, geo['lo'], geo['A'])
    return torch.where(free & valid, dz.log(), 0.0)


def jacobian_deltas(g0, g1):
    """Local chart Jacobian diagnostics with a constant coordinate-head factor."""
    n, M = g0['act'].shape
    row = torch.arange(n, device=g0['act'].device)
    rows = row[:, None].expand(n, M)
    free = g0['zpres'] & ~(g0['last'] & g0['var_dep'][:, None])
    old = g0['logrho_plain'] - _reference_radial(g0, free)
    ans = {'jac_plain': compare(old, g1['logrho_plain'], g0['split_ok'], g1['split_ok'], rows, n)}
    for prefix, rr, k, f in [('p', g0['pb'], 'pdata_ok', g0['pfixed']), ('s', g0['trow'][g0['st']], 'sdata_ok', None)]:
        y = g0[prefix + 'yE'].clamp(1e-15, 1 - 1e-15)
        dy = y.log() + torch.log1p(-y)
        if f is not None:
            dy = torch.where(f, 0.0, dy)
        old_mask = g0[k] & g0[prefix + 'win_ok'] & (g0[prefix + 'Q'] <= geom91.QMAX)
        new_mask = g1[k] & g1[prefix + 'win_ok']
        ans['jac_' + prefix] = compare(g0[prefix + 'logrho'] + dy, g1[prefix + 'logrho'], old_mask, new_mask, rr, n)
    ans['jac_composite'] = compare(g0['clogrho'], g1['clogrho'], g0['cok'], g1['cok'], g0['trow'], n)
    a, b = g0['c62'], g1['c62']
    if a['NT']:
        kz = a['t_zpres'] & ~a['t_hp'] & ~a['t_remx']
        source = {key: a['t_' + key] for key in ('kap', 'lo', 'A', 'xi')}
        rho = a['t_logrho'] - _reference_radial(source, kz)
        val = b['t_logrho'] - torch.where(b['t_comp'], b['t_xlogjac'], 0.0)
        if 't_xlogjac2' in b:
            val = val - torch.where(b['t_remx'], b['t_xlogjac2'], 0.0)
        ans['jac_group'] = compare(rho, val, a['t_ok'], b['t_ok'], a['t_b'], n)
    return ans


def score_deltas(reference, candidate, enc, g0, g1, *, match_angle=False, norm_probe=False, raw=None):
    loss0, a = reference.nll(enc, g0, diag=True)
    new = [('', *candidate.nll(enc, g1, diag=True))]
    if raw is not None:
        raw.update(reference=torch.where(g0['row_ok'], -loss0, torch.nan),
                   candidate=torch.where(g1['row_ok'], -new[0][1], torch.nan))
    if match_angle:
        from pret31 import free_vm, equivariant_vm

        def physical(function, *args):
            logits, mu, kappa = function(*args)
            mu, kappa = mu.double(), kappa.double()
            return logits, kappa * mu.cos(), kappa * mu.sin()

        free, equiv = candidate._free91, candidate._equivariant91
        candidate._free91 = lambda *args: physical(free_vm, *args)
        candidate._equivariant91 = lambda *args: physical(equivariant_vm, *args)
        try:
            new.append(('_match_angle', *candidate.nll(enc, g1, diag=True)))
            if norm_probe:
                import tmol91
                from pret31 import mol_log_prob

                normalized = tmol91.log_prob
                tmol91.log_prob = lambda x, params, lo, hi: mol_log_prob(x, *params)
                try:
                    new.append(('_untrunc_diagnostic', *candidate.nll(enc, g1, diag=True)))
                finally:
                    tmol91.log_prob = normalized
        finally:
            candidate._free91, candidate._equivariant91 = free, equiv

    n, m = g0['act'].shape
    dev = g0['act'].device
    row = torch.arange(n, device=dev)
    rows = row[:, None].expand(n, m)
    result = {}
    for tag, loss1, b in new:
        result['logp' + tag] = row_delta(loss0, loss1, g0['row_ok'], g1['row_ok'])
        result['kin' + tag] = row_delta(a['kin63'], b['kin63'], g0['row_ok'], g1['row_ok'])
        for key in ('lp_split', 'logg_plain', 'Gg', 'tail_G', 'c63_ls'):
            if key not in a:
                continue
            x, y = a[key], b[key]
            if key == 'tail_G':
                rr = g0['trow'][:, None].expand_as(x)
            elif key == 'c63_ls':
                rr = g0['c62']['t_b']
            elif x.ndim == 3:
                rr = rows[..., None].expand_as(x)
            else:
                rr = rows
            result[key + tag] = compare(x, y, torch.isfinite(x), torch.isfinite(y), rr, n)
            if key == 'Gg':
                result['logg_partner' + tag] = compare(x[..., 1:], y[..., 1:], torch.isfinite(x[..., 1:]),
                                                        torch.isfinite(y[..., 1:]), rr[..., 1:], n)
        if 'tail_G' in a:
            for name, i in [('tail_plain', slice(0, 1)), ('tail_partner', slice(1, m + 1)),
                            ('tail_swap', slice(m + 1, -1)), ('tail_composite', slice(-1, None))]:
                x, y = a['tail_G'][:, i], b['tail_G'][:, i]
                rr = g0['trow'][:, None].expand_as(x)
                result[name + tag] = compare(x, y, torch.isfinite(x), torch.isfinite(y), rr, n)
    return result


def nearest_by_row(geo):
    active = geo['split_ok']
    free = active & geo['zpres']
    n = len(active)
    pole = torch.sigmoid(-2 * geo['u'].abs()).masked_fill(~active, torch.inf)
    T = (geo['ps'].square() / (torch.hypot(geo['ps'], geo['m']) + geo['m'])).masked_fill(~active, torch.inf)
    above = (geo['Mnext'] - geo['lo']).masked_fill(~free, torch.inf)
    nearest = {'plain_pole_distance': pole.amin(1), 'plain_Tstar': T.amin(1), 'plain_rest_excess': above.amin(1)}

    def put(name, values, row, ok):
        dst = torch.full((n,), torch.inf, dtype=values.dtype, device=values.device)
        nearest[name] = dst.scatter_reduce_(0, row, values.masked_fill(~ok | ~torch.isfinite(values), torch.inf), reduce='amin')

    for prefix, row in [('p', geo['pb']), ('s', geo['trow'][geo['st']])]:
        ok = geo[prefix + 'data_ok']
        q, low, high = (geo[prefix + s] for s in ('Q', 'Qlo', 'Qhi'))
        put(prefix + '_Q_edge', torch.minimum(q - low, high - q), row, ok)
        y = geo[prefix + 'yE']
        put(prefix + '_yE_edge', torch.minimum(y, 1 - y), row, ok)
    q = geo['cQ']
    put('composite_Q_edge', torch.minimum(q, geo['cQhi'] - q), geo['trow'], geo['cok'])
    terms = geo['c62']
    if terms['NT']:
        q = terms['t_xs']
        put('group_xs_edge', torch.minimum(q, terms['t_xshi'] - q), terms['t_b'], terms['t_ok'] & terms['t_comp'])
        if 't_xs2' in terms:
            q = terms['t_xs2']
            put('group_rest_xs_edge', torch.minimum(q, terms['t_xshi2'] - q), terms['t_b'],
                terms['t_ok'] & terms['t_remx'])
    return nearest


def paired_models(checkpoint, fresh, device='cpu'):
    """Build the registered native scoring path and copy weights for V0."""
    import copy
    import cfg62
    import k91
    import stab70

    if fresh:
        width, depth, head_width, seed = 2, 2, 2, 1
        state = None
        t70 = dict(rms=os.environ.get('SC_RMS70') == '1', tanh=os.environ.get('SC_TANH70') == '1',
                   dmax=float(os.environ.get('SC_DMAX70', '0')), wd=float(os.environ.get('SC_WD70', '0')),
                   wd_mods=os.environ.get('SC_WD70_MODS', 'role59,xin59,xs_head'),
                   aux_cos=os.environ.get('SC_AUX_COS70') == '1')
        k90 = None
    else:
        obj = torch.load(checkpoint, map_location='cpu', weights_only=False)
        c = obj['contract']
        width = c.get('trunk_width', c['width'])
        depth, head_width, seed = c['depth'], c['head_width'], c['seed']
        t70, k90 = c.get('t70'), c['k90']
        state = obj.get('final_state')
        if state is None:
            state = obj.get('ema')
        if state is None:
            raise ValueError(f'checkpoint has no EMA state: {checkpoint}')
    ref, _ = C91.T.build_model(C91.m_ctx, width=width, depth=depth, seed=seed, head_width=head_width)
    if k90 is not None:
        assert ref.k90_mem == k90['mem']
        assert ref.gru.hidden_size == k90['trunk']['hidden']
    if t70 is not None:
        stab70.install(ref, t70)
    if state is not None:
        ref.load_state_dict(state, strict=True)
    ref = ref.to(device).eval()
    cfg62.attach_species(ref, torch.device(device))
    candidate = copy.deepcopy(ref)
    from contract91 import FIELDS
    mode = {'chart91': dict(**FIELDS, scales=DEFAULT_SCALES), 'az91': {'mode': 'none'}}
    k91.install(candidate, mode)
    shapes = {name: list(param.shape) for name, param in ref.named_parameters()
              if name in ('head_z.0.weight', 'head_c.0.weight', 'phi_flow.0.weight', 'xi_head.mlp.0.weight')}
    audit = dict(width=width, depth=depth, head_width=head_width, seed=seed, t70=t70,
                 head_z_front=type(ref.head_z[0]).__name__, head_c_shapes=shapes,
                 phi_flow_front=type(ref.phi_flow[0]).__name__, gru_hidden=ref.gru.hidden_size)
    print('T4/T5 scoring model', str(checkpoint) if checkpoint else 'fresh', audit, flush=True)
    # pret63's wrapper normally skips diag on the underlying compiled loss.
    for model in (ref, candidate):
        fn = type(model)._nll51
        model._nll51c = lambda enc, geo, aux=0., fn=fn, model=model: fn(model, enc, geo, aux=aux, diag=True)
        model._t4_native91 = audit
    return ref, candidate

def write_json(path, data):
    temp = path.with_suffix('.tmp')
    op = gzip.open if path.suffix == '.gz' else open
    with op(temp, 'wt', **({'compresslevel': 1} if path.suffix == '.gz' else {})) as f:
        json.dump(data, f, allow_nan=False, separators=(',', ':'))
    temp.replace(path)


def read_json(path):
    op = gzip.open if path.suffix == '.gz' else open
    with op(path, 'rt') as f:
        return json.load(f)


def source_id():
    base = Path(__file__).parent
    files = ('t4_rows91.py', 'chart91.py', 'geom91.py', 'groupgeom91.py', 'k91.py', 'nll91.py',
             'flow91.py', 'vm91.py', 'tmol91.py', 'c2f91.py', 'sampler91.py', 'contract91.py', 'census91.py')
    return {f: hashlib.sha256((base / f).read_bytes()).hexdigest() for f in files if (base / f).exists()}



def move_tree(value, device):
    if isinstance(value, torch.Tensor):
        return value.to(device)
    if isinstance(value, dict):
        return {k: move_tree(v, device) for k, v in value.items()}
    if isinstance(value, tuple):
        return tuple(move_tree(v, device) for v in value)
    if isinstance(value, list):
        return [move_tree(v, device) for v in value]
    return value


def score_suite(models, enc, g0, g1, args, raw=None):
    values = {}
    for model_key, pair in models.items():
        row_values = {} if raw is not None else None
        dd = score_deltas(*pair, enc, g0, g1, match_angle=args.match_angle, norm_probe=args.norm_probe, raw=row_values)
        if raw is not None:
            raw[model_key or 'model'] = row_values
        values.update({(model_key + '/' if model_key else '') + k: v for k, v in dd.items()})
    return values


def parity_checks(cpu, gpu):
    result = {}
    for k in [key for key in cpu if key.rsplit('/', 1)[-1] == 'logp']:
        a, b = cpu[k], gpu[k].cpu()
        finite = torch.isfinite(a) & torch.isfinite(b)
        delta = (a[finite] - b[finite]).abs()
        result[k] = dict(max_abs_delta_change=float(delta.max()) if len(delta) else None,
                         pass_disagreements=int(((a < TOL) != (b < TOL)).sum()),
                         finite_disagreements=int((torch.isfinite(a) != torch.isfinite(b)).sum()))
    return result


@torch.no_grad()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('outdir', type=Path)
    p.add_argument('--chunk', type=int, default=2048)
    p.add_argument('--shard', default='0005', help='four-digit source shard number')
    p.add_argument('--limit', type=int, default=1_000_000)
    p.add_argument('--device', default='cpu', choices=('cpu', 'cuda'))
    p.add_argument('--gpu-geometry', action='store_true', help='run both native geometry builders and scoring on the A100')
    p.add_argument('--parity', action='store_true', help='one-chunk paired inference timing and gate parity')
    p.add_argument('--max-chunks', type=int, default=0, help='finish this many new chunks and return')
    p.add_argument('--wave-seconds', type=float, default=0, help='return after the first chunk ending past this duration')
    p.add_argument('--checkpoint', type=Path)
    p.add_argument('--suite', nargs=2, type=Path, metavar=('W1', 'S1'),
                   help='evaluate W1, S1, and fresh weights using shared geometry')
    p.add_argument('--fresh', action='store_true')
    p.add_argument('--match-angle', action='store_true')
    p.add_argument('--norm-probe', action='store_true')
    p.add_argument('--probe', action='store_true', help='fixed random subset before multiplicity sorting')
    args = p.parse_args()
    if args.gpu_geometry and (args.device != 'cuda' or args.parity):
        p.error('--gpu-geometry requires CUDA without the CPU-geometry parity probe')
    if args.parity and (args.device != 'cuda' or args.max_chunks != 1):
        p.error('--parity requires --device=cuda and --max-chunks=1')
    if not (len(args.shard) == 4 and args.shard.isascii() and args.shard.isdecimal()):
        p.error('--shard must be four ASCII digits')
    paths = glob.glob(os.path.join(os.environ['SC_SHARDS'], f'ar_*{args.shard}.pt'))
    assert len(paths) == 1, paths
    args.outdir.mkdir(parents=True, exist_ok=True)
    fp = args.outdir / 'contract.json'
    if args.suite and (args.checkpoint is not None or args.fresh):
        p.error('--suite already includes all three models')
    model_specs = (dict(W1=(args.suite[0], False), S1=(args.suite[1], False), fresh=(None, True))
                   if args.suite else {'': (args.checkpoint, args.fresh)} if args.checkpoint or args.fresh else {})
    config = dict(science='K91 chart91 v1, O65B K90 reference, V0 candidate, native checkpoint t70 and species attached',
                  shard=str(Path(paths[0]).resolve()), shard_size=Path(paths[0]).stat().st_size,
                  models={key: {'checkpoint': str(ck), 'checkpoint_bytes': None if ck is None else ck.stat().st_size,
                                'fresh': fresh} for key, (ck, fresh) in model_specs.items()},
                  chunk=args.chunk, limit=args.limit, probe=args.probe, match_angle=args.match_angle,
                  norm_probe=args.norm_probe, source=source_id(), scales=DEFAULT_SCALES, device=args.device,
                  gpu_geometry=args.gpu_geometry, parity=args.parity)
    if fp.exists():
        assert read_json(fp) == config
    else:
        write_json(fp, config)
    source = hashlib.sha256(json.dumps(config['source'], sort_keys=True).encode()).hexdigest()
    fs, gf = C91.FS, C91.GF
    original_geometry = gf.tf_geometry
    restore = geom91.install(DEFAULT_SCALES)
    new_geometry = gf.tf_geometry
    context = type('Stream', (), dict(dev=C91.dev, props=None))()
    tab = fs.ShardStream._load(context, paths[0])
    stop = min(len(tab), args.limit)
    selected = torch.randperm(len(tab), generator=torch.Generator().manual_seed(91))[:stop] if args.probe else torch.arange(len(tab))
    order = selected[torch.argsort(tab.n[selected], stable=True)]
    models = {key: paired_models(ck, fresh, args.device) for key, (ck, fresh) in model_specs.items()}
    parity_models = {key: paired_models(ck, fresh) for key, (ck, fresh) in model_specs.items()} if args.parity else {}
    start = time.monotonic()
    audit = {key or 'model': pair[0]._t4_native91 for key, pair in models.items()}
    audit_path = args.outdir / 'scoring_models.json'
    if audit_path.exists():
        assert read_json(audit_path) == audit
    else:
        write_json(audit_path, audit)
    print(f'shard {paths[0]} available={len(tab)} target={stop} models={list(model_specs)} source={source}', flush=True)
    progress = args.outdir / 'progress.json'
    if progress.exists():
        summary = read_json(progress)
        assert summary['source'] == source and summary['science'] == config['science']
    else:
        summary = dict(rows=0, passes={}, checked={}, nonfinite={}, valid_geometry={}, numeric_repairs={}, source=source, science=config['science'])
    assert 0 <= summary['rows'] <= stop
    if summary['rows'] < stop:
        assert summary['rows'] % args.chunk == 0
    wave_chunks = 0
    for off in range(summary['rows'], stop, args.chunk):
        result = args.outdir / f'{off:07d}.json.gz'
        if result.exists():
            report = read_json(result)
            assert report['source'] == source and report['science'] == config['science']
        else:
            idx = order[off:min(off + args.chunk, stop)]
            stage = time.monotonic()
            rows = tab.gather(idx)
            emax = float(rows['initial_p4'][:, 0, 0].max())
            assert emax < 9, (off, emax)
            rows = C91.bld65.with_parse(rows, off // args.chunk + 1)
            rows, _ = bld63.reorder_rows(rows)
            Mb = int(rows['slot_mask'].sum(1).max())
            bt, enc, Mb = fs.enc_inputs_mb(C91.m_ctx, C91.table, rows, Mb)
            if args.gpu_geometry:
                bt, enc = move_tree((bt, enc), 'cuda')
            gf.tf_geometry = original_geometry
            # Group geometry observes process-local function swaps too.
            restore()
            g0 = gf.geometry(bt, Mb, C91.RULE, switch=C91.SWITCH)
            restore = geom91.install(DEFAULT_SCALES)
            gf.tf_geometry = new_geometry
            original = geom91.partner_encode91
            captured = []
            if os.environ.get('T4_DIAGNOSTIC'):
                def capture(*args, **kwargs):
                    out = original(*args, **kwargs)
                    captured.append((out, args))
                    return out
                geom91.partner_encode91 = capture
            try:
                g1 = gf.geometry(bt, Mb, C91.RULE, switch=C91.SWITCH)
            finally:
                geom91.partner_encode91 = original
            if os.environ.get('T4_DIAGNOSTIC'):
                missing = g0['pdata_ok'] & g0['pwin_ok'] & (g0['pQ'] <= geom91.QMAX) & ~g1['pdata_ok']
                raw, call = captured[0]
                for i in missing.nonzero().flatten()[:8].tolist():
                    print('partner reduction', {key: float(g0[key][i]) for key in
                          ('pQ', 'pQlo', 'pQhi', 'pyE', 'pfixed', 'pwin_ok')},
                          {key: float(raw[key][i]) for key in ('Q','Qlo','Qhi','yE','width','rho','t','win')},
                          dict(M=float(call[1][i]), floor=float(call[6][i]), fiber=float(call[8][i]),
                               masses=g0['m'][g0['pb'][i]].tolist(), n=int(g0['n'][g0['pb'][i]]),
                               slot=int(g0['pj'][i]), vd=bool(g0['var_dep'][g0['pb'][i]])), flush=True)
            delta = {k:v.cpu() for k,v in jacobian_deltas(g0, g1).items()}
            geom_seconds = time.monotonic() - stage
            raw = {}
            model_stage = time.monotonic()
            if args.device == 'cuda':
                moved = move_tree((enc, g0, g1), 'cuda')
                torch.cuda.synchronize()
                transfer_seconds = time.monotonic() - model_stage
                model_stage = time.monotonic()
                scored = score_suite(models, *moved, args, raw=raw)
                torch.cuda.synchronize()
                model_seconds = time.monotonic() - model_stage
                scored_cpu = {k: v.cpu() for k, v in scored.items()}
            else:
                transfer_seconds = 0.0
                scored_cpu = score_suite(models, enc, g0, g1, args, raw=raw)
                model_seconds = time.monotonic() - model_stage
            delta.update(scored_cpu)
            free = g1['zpres'] & ~(g1['last'] & g1['var_dep'][:, None]) & g1['act']
            tiny_free = free & (g1['kap'].abs() <= (64 * torch.finfo(torch.float64).eps) * bt['W'][:, None].abs())
            report = dict(rows=len(idx), max_projectile_GeV=emax, passes={}, checked={}, nonfinite={}, outliers=[],
                          source=source, science=config['science'],
                          valid_geometry=dict(reference=int(g0['row_ok'].sum()), candidate=int(g1['row_ok'].sum())),
                          numeric_repairs=dict({k: int(g1[k].sum()) for k in (
                            'local_repair91', 'pnull_low_repair', 'snull_low_repair', 'psoft_energy', 'ssoft_energy') if k in g1},
                            tiny_free_before_suffix_check=int(tiny_free.sum())),
                          row_indices=idx.tolist(),
                          log_density={arm: {kind: [x if math.isfinite(x) else None for x in v.tolist()]
                                             for kind, v in vals.items()} for arm, vals in raw.items()},
                          timings=dict(geometry_seconds=geom_seconds, gpu_geometry=args.gpu_geometry, transfer_seconds=transfer_seconds,
                                       model_seconds=model_seconds, device=args.device))
            if args.parity:
                stage = time.monotonic()
                cpu_scores = score_suite(parity_models, enc, g0, g1, args)
                report['timings']['cpu_model_seconds'] = time.monotonic() - stage
                report['gate_parity'] = parity_checks(cpu_scores, scored_cpu)
                print('CPU/GPU benchmark', report['timings'], report['gate_parity'], flush=True)
            for key, d in delta.items():
                report['passes'][key] = int((d < TOL).sum())
                report['nonfinite'][key] = int((~torch.isfinite(d)).sum())
                report['checked'][key] = len(d)
            headline = tuple(k for k in delta if k.rsplit('/', 1)[-1].startswith('logp')) if models else tuple(delta)
            flagged = torch.stack([~torch.isfinite(delta[k]) | (delta[k] >= TOL) for k in headline]).any(0)
            nearest = {key: v.tolist() for key, v in nearest_by_row(g0).items()}
            delta_rows = {key: v.tolist() for key, v in delta.items()}
            for b in flagged.nonzero().flatten().tolist():
                report['outliers'].append(dict(row=int(idx[b]),
                    nearest={key: value[b] for key, value in nearest.items() if value[b] not in (float('inf'), float('-inf'))},
                    deltas={k: v[b] if math.isfinite(v[b]) else None for k, v in delta_rows.items()}))
            write_json(result, report)
        summary['rows'] += report['rows']
        for key in ('passes', 'checked', 'nonfinite', 'valid_geometry', 'numeric_repairs'):
            for name, value in report[key].items():
                summary[key][name] = summary[key].get(name, 0) + value
        write_json(progress, summary)
        wave_chunks += 1
        elapsed = time.monotonic() - start
        scores = {key: summary['passes'][key] for key in summary['passes']
                  if key.rsplit('/', 1)[-1].startswith('logp')}
        print(f"{summary['rows']}/{stop} rows in {elapsed:.1f}s {scores!r}", flush=True)
        if summary['rows'] < stop and (
            (args.max_chunks and wave_chunks >= args.max_chunks)
            or (args.wave_seconds and elapsed >= args.wave_seconds)
        ):
            return
    summary.update(available=len(tab), threshold_nats=TOL, source=source, science=config['science'],
                   fractions={k: v / summary['checked'][k] for k, v in summary['passes'].items()})
    write_json(args.outdir / 'summary.json', summary)
    print(summary, flush=True)


if __name__ == '__main__':
    main()
