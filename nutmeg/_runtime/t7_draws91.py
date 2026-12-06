"""Fresh or 2,500-update V1 own draws, scored in generated order with generated groups."""
import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import time

import torch

from runtime91 import HERE, RUN, Runtime, atomic_json, digest, result_path


def drawn_groups(stats, mask):
    """Convert sampler bitsets, which refer to emission slots, to the teacher-forcing layout."""
    import bld61
    B, M = mask.shape
    top = stats.get('c59_top', mask.new_zeros((B, M), dtype=torch.long))
    sub = torch.cat([stats.get(k, torch.zeros_like(top)) for k in ('c59_sub', 'c61_rem')], 1)
    dev = mask.device
    tt = torch.zeros(B, bld61.NT_ROW, dtype=torch.long, device=dev)
    ss = torch.zeros(B, bld61.NT_ROW, bld61.NSUB, dtype=torch.long, device=dev)
    valid = top != 0
    it = valid.long().cumsum(1) - 1
    b, k = valid.nonzero(as_tuple=True)
    if len(b):
        tt[b, it[b,k]] = top[b,k]
    inside = (sub[:, None] != 0) & ((tt[:, :, None] & sub[:, None]) == sub[:, None])
    if not torch.equal(inside.sum(1), (sub != 0).long()):
        raise ValueError('each generated inner group must belong to a unique top group')
    ix = inside.long().cumsum(2) - 1
    b, k, h = inside.nonzero(as_tuple=True)
    ss[b, k, ix[b,k,h]] = sub[b,h]
    return tt, ss


def emission_rows(bt, p, st):
    import bld63
    perm = st['c63_perm'].long()
    rows = dict(bt)
    for key in bld63.SLOT_KEYS:
        if key in rows:
            src = rows[key]
            ix = perm.reshape(perm.shape + (1,) * (src.ndim - 2)).expand_as(src)
            rows[key] = src.gather(1, ix)
    rows['p'] = p.double()
    rows['p_true'] = p.double()
    rows['lep_slot'] = perm.argsort(1).gather(1,bt['lep_slot'].long()[:, None])[:, 0]
    rows['g61_top'], rows['g61_sub'] = drawn_groups(st, rows['slot_mask'])
    assert torch.equal(rows['classes'][rows['slot_mask']].long(),st['c63_cls'][rows['slot_mask']].long())
    return rows


def select(rows, idx, n):
    return {k:v[idx] for k,v in rows.items() if torch.is_tensor(v) and v.shape[:1] == (n,)}


def model_digest(module):
    from hashlib import sha256
    fingerprint = sha256()
    for name, value in module.state_dict().items():
        fingerprint.update(f'{name}:{value.dtype}:{tuple(value.shape)}:{digest(value)}\n'.encode())
    return fingerprint.hexdigest()


def draw_witness(rows, index):
    """Keep only the small event needed to reconstruct a failed or extreme draw."""
    keys = ('source_row_id', 'W', 'kmag', 'initial_p4', 'initial_species_id', 'initial_mask',
            'classes', 'modes', 'slot_mask', 'variable', 'fixed_mass64', 'mass_lower', 'reference',
            'lep_slot', 'p', 'g61_top', 'g61_sub', 'emission_permutation', 'emitted_classes')
    def clean(value):
        if isinstance(value, list):
            return [clean(v) for v in value]
        return None if isinstance(value, float) and not math.isfinite(value) else value
    return {k:clean(rows[k][index].detach().cpu().tolist()) for k in keys if k in rows}


def own_draws(args):
    import fact67
    import check88
    import topo76
    dev = torch.device(args.device)
    rt = args.runtime
    path = args.checkpoint or RUN / 'arms/g90k_W1_ema.pt'
    ck = torch.load(path, map_location='cpu',weights_only=False,mmap=True)
    if args.checkpoint:
        if ck['contract'].get('az91',{}).get('mode') != 'stag' or ck.get('step') != 2500:
            raise ValueError('T7b requires the 2,500-update V1 snapshot')
        mdl = rt.model(path)
        topo, _ = fact67.load_topo(ck['contract'], ck, dev)
    else:
        mdl = rt.model(seed=1)
        with torch.random.fork_rng(devices=[dev] if dev.type == 'cuda' else []):
            torch.manual_seed(6701)
            topo = topo76.build_topo(ck['contract']['t76'], dev).to(dev)
    mdl.eval()
    topo.eval()
    topo.free_s = True
    os.environ['FACT76_FREE_OK'] = '1'
    topology_support = None
    if os.environ.get('SC_EXACT_TOPOLOGY91') == '1':
        from night_draws import exact_topology
        topology_support = exact_topology.configure(topo)
    mdl.__dict__['_val59'] = True
    mdl.cmp_eps = 0.0
    # C samples s, species and remnant mode from its own recorded support.
    # Only the incoming projectile/target identities are taken from validation rows.
    reference = check88.val_rows(rt.T, rt.C, 8192)
    nref = len(reference['W'])
    tag = '2500' if args.checkpoint else 'fresh'
    if args.fused:
        if dev.type != 'cuda':
            raise ValueError('The optional inverse kernels require CUDA')
        import fast91
        fast91.install(mode=args.fused)
    signature = dict(model=tag, checkpoint=str(path) if args.checkpoint else None, seed=args.seed, draws=args.draws,
                     batch=args.batch, device=args.device, azimuth=mdl.az91_mode, scales=mdl.chart91_scales,
                     fused=args.fused, code=code_id(args.fused), kinematics=model_digest(mdl), topology=model_digest(topo),
                     reference_id=digest(reference.get('source_row_id')))
    precision = getattr(mdl, 'precision91', None)
    if topology_support is not None:
        signature['topology_support'] = topology_support
    chooser = getattr(mdl, 'chooser91', None)
    if chooser is not None:
        signature['chooser91'] = dict(chooser)
    if precision:
        from night_chart import generated_groups
        from night_draws.support import signed_mass_margin
        signature['precision91'] = dict(precision)
    out = result_path(args.out)
    report = json.loads(out.read_text()) if out.exists() else dict(signature=signature,attempts=0,failed_draws=0,
                    dead_topologies=0,invalid_geometry=0,nonfinite_logp=0,nonfinite_gradient_chunks=0,
                    max_logp=None,max_logp_K=None,max_closure=0.0,examples=[])
    if report['signature'] != signature:
        raise ValueError('T7 resume contract differs; use a separate output for a different experiment')
    t0, start = time.monotonic(), report['attempts']
    prior_seconds = report.get('elapsed_s', 0.0)
    pins = ('classes','slot_mask','variable','W','initial_p4','kmag','initial_species_id','initial_mask')
    while report['attempts'] < args.draws:
        at = report['attempts']
        n = min(args.batch,args.draws-at)
        idx = (at + torch.arange(n)) % nref
        rows = {k:v.to(dev) for k,v in select(reference,idx,nref).items()}
        gens = [torch.Generator(device=dev).manual_seed(args.seed + (at//args.batch)*5 + j) for j in range(4)]
        rows, ts = fact67.sample_rows(topo, rows, gens[0])
        dead = ts['c67_dead'].to(dev).bool()
        count_dead = int(dead.sum())
        report['dead_topologies'] += count_dead
        good = (~dead).nonzero().flatten()
        active = len(good)
        if active:
            rows = {k:v.to(dev)[good] for k,v in rows.items() if torch.is_tensor(v) and v.shape[:1]==(n,)}
            with torch.no_grad():
                bt, enc, M = rt.inputs(rows)
                p, st = mdl.sample(enc,rt.C.chart(bt,M),gens[1],gens[2],gen_c63=gens[3])
            mask = bt['slot_mask'].bool()
            fail = st['fail'].bool() | ~(torch.isfinite(p).all(-1) | ~mask).all(1)
            count_failed = int(fail.sum())
            report['failed_draws'] += count_failed
            if count_failed and len(report['examples']) < 24:
                bad_rows = fail.nonzero().flatten()[:12]
                partial = dict(bt, p=p, emission_permutation=st['c63_perm'], emitted_classes=st['c63_cls'])
                report['examples'].append(dict(start=at, failed_indices=good[bad_rows].tolist(),
                    kinds=st['fail_kind'][bad_rows].tolist(), splits=st['fail_split'][bad_rows].tolist(),
                    partial_draws=[draw_witness(partial,j) for j in bad_rows[:2].tolist()]))
            ids = (~fail).nonzero().flatten()
            valid_n = len(ids)
            if valid_n:
                good_bt, good_st = select(bt,ids,active),select(st,ids,active)
                pack = generated_groups.emission_rows if precision else emission_rows
                scored = pack(good_bt,p[ids],good_st)
                mask = scored['slot_mask']
                if precision:
                    ix = torch.arange(valid_n, device=dev)
                    dep = mask.sum(1).long() - 1
                    floor = scored['mass_lower'][ix,dep].double()
                    var = scored['variable'][ix,dep].bool() & (floor > 0) & (dep > 0)
                    delta = signed_mass_margin(scored['p'][ix[var],dep[var]], floor[var])
                    support = report.setdefault('massive_remnant', dict(assessed=0, at_or_below_floor=0,
                                                outward_rounded=0, max_energy_adjustment_GeV=0.0))
                    support['assessed'] += int(var.sum())
                    outside = delta <= 0
                    support['at_or_below_floor'] += int(outside.sum())
                    if outside.any() and 'first_outside' not in support:
                        row = ix[var][outside][0]
                        support['first_outside'] = dict(start=at, index=int(good[ids[row]]),
                                                        witness=draw_witness(scored,row))
                    displacement = good_st.get('remnant_energy_rounding91')
                    if displacement is not None:
                        support['outward_rounded'] += int((displacement > 0).sum())
                        support['max_energy_adjustment_GeV'] = max(support['max_energy_adjustment_GeV'],
                                                                  float(displacement.max()))
                    if precision['version'] >= 4:
                        zrows = ix[scored['variable'][ix,dep].bool() & (floor == 0) & (dep > 0)]
                        zvec = scored['p'][zrows,dep[zrows]].double()
                        zdelta = signed_mass_margin(zvec, floor[zrows])
                        zbad = ~(zdelta > 0) | ~(zvec[:,0] > 0)
                        zrec = report.setdefault('zero_floor_remnant',dict(assessed=0, outside=0,
                                           adjusted=0, max_four_vector_adjustment_GeV=0.))
                        zrec['assessed'] += len(zrows)
                        zrec['outside'] += int(zbad.sum())
                        if zbad.any() and 'first_outside' not in zrec:
                            row = zrows[zbad][0]
                            zrec['first_outside'] = dict(start=at,index=int(good[ids[row]]),witness=draw_witness(scored,row))
                        moved = good_st['zero_floor_displacement91']
                        zrec['adjusted'] += int((moved > 0).sum())
                        zrec['max_four_vector_adjustment_GeV'] = max(zrec['max_four_vector_adjustment_GeV'],float(moved.max()))
                total = (scored['p'] * mask[...,None]).sum(1)
                total[:,0] -= scored['W'].double()
                report['max_closure'] = max(report['max_closure'],float(total.abs().max()))
                bt, enc, M = rt.inputs(scored)
                with generated_groups.builder_capacity(scored) if precision else nullcontext():
                    geo = rt.geometry(bt,M)
                k, _ = mdl.nll(enc,geo)
                c, _ = topo.nll_rows({q:scored[q] for q in pins})
                lp = -(k+c)
                finite = torch.isfinite(lp)
                report['invalid_geometry'] += int((~geo['row_ok']).sum())
                report['nonfinite_logp'] += int((~finite).sum())
                for key, values in (('max_logp',lp),('max_logp_K',-k)):
                    subset = values[torch.isfinite(values) & geo['row_ok']]
                    if subset.numel():
                        peak = float(subset.detach().max())
                        if report[key] is None or peak > report[key]:
                            report[key] = peak
                            eligible = torch.isfinite(values) & geo['row_ok']
                            which = torch.where(eligible, values.detach(), -torch.inf).argmax()
                            report[key + '_row'] = dict(start=at, index=int(good[ids[which]]),
                                joint=float(lp[which].detach()), kinematics=float(-k[which].detach()),
                                topology=float(-c[which].detach()), slots=int(mask[which].sum()),
                                witness=draw_witness(scored,which))
                mdl.zero_grad(set_to_none=True)
                topo.zero_grad(set_to_none=True)
                lp.sum().backward()
                bad = [key for mod in (mdl,topo) for key,p in mod.named_parameters()
                       if p.grad is not None and not torch.isfinite(p.grad).all()]
                if bad:
                    report['nonfinite_gradient_chunks'] += 1
                if (bad or not finite.all() or not geo['row_ok'].all()) and len(report['examples']) < 20:
                    invalid = (~(finite & geo['row_ok'])).nonzero().flatten()
                    report['examples'].append(dict(start=at,bad_parameters=bad[:12],
                        invalid_indices=good[ids[invalid]].tolist()[:100],
                        witnesses=[draw_witness(scored,j) for j in invalid[:2].tolist()]))
        report['attempts'] += n
        report['passed'] = (report['attempts'] == args.draws and not any(report[k] for k in
            ('failed_draws','dead_topologies','invalid_geometry','nonfinite_logp','nonfinite_gradient_chunks')))
        if precision:
            report['passed'] &= report.get('massive_remnant', {}).get('at_or_below_floor', 0) == 0
            report['passed'] &= report.get('zero_floor_remnant', {}).get('outside', 0) == 0
        elapsed = time.monotonic()-t0
        report['elapsed_s'] = prior_seconds + elapsed
        stop = args.max_seconds is not None and elapsed >= args.max_seconds
        report['stop_reason'] = ('requested_draws' if report['attempts'] == args.draws else
                                 'time_budget' if stop else 'in_progress')
        atomic_json(out,report)
        if at == start or report['attempts'] == args.draws or (at//args.batch)%8 == 0:
            print('T7',report['attempts'],'draws',round((report['attempts']-start)/(time.monotonic()-t0),1),'rows/s',
                  {k:report[k] for k in ('failed_draws','dead_topologies','invalid_geometry','nonfinite_logp',
                                          'nonfinite_gradient_chunks','max_logp')},flush=True)
        if stop:
            print(report['stop_reason'], report['attempts'], 'attempts after', round(elapsed, 1), 's', flush=True)
            break
    return report['passed']


def code_id(fused=None):
    from hashlib import sha256
    files = ('t7_draws91','chart91','c2f91','tmol91','vm91','flow91','geom91','groupgeom91','nll91','k91','sampler91')
    if fused:
        files += ('fast91',)
    if os.environ.get('SC_EXACT_TOPOLOGY91') == '1':
        files += ('night_draws/exact_topology',)
    if os.environ.get('SC_CHOOSER91') == '1':
        files += ('night_chart/chooser',)
    policy = int(os.environ.get('SC_PRECISION91', '0'))
    if policy:
        files += tuple('night_chart/' + name for name in (
            'precision','generated_groups','mol_distances','sampler','regular_grid','tiny_bounded','partner'))
        files += ('night_draws/support',)
        if policy >= 2:
            files += ('night_draws/recoil',)
        if policy >= 3:
            files += ('night_draws/terminal_floor',)
        if policy >= 4:
            files += ('night_draws/zero_floor',)
        if policy >= 8:
            files += ('night_draws/soft_partner',)
        if policy >= 9:
            files += ('night_draws/group_xs',)
    return sha256(b''.join((HERE/(k+'.py')).read_bytes() for k in files)).hexdigest()


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--device',default='cuda',choices=('cpu','cuda'))
    parser.add_argument('--draws',type=int,default=4_000_000)
    parser.add_argument('--batch',type=int,default=1024)
    parser.add_argument('--max-seconds',type=float,help='Checkpoint and stop after this much sampling time in this invocation.')
    parser.add_argument('--fused',choices=('polar','shifted','both'),help='Opt-in CUDA diagnostic using the fused inverses.')
    parser.add_argument('--seed',type=int,default=917071)
    parser.add_argument('--checkpoint',type=Path)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.draws < 1 or args.batch < 1 or (args.max_seconds is not None and not (0 < args.max_seconds < math.inf)):
        parser.error('draw count, batch size and time budget must be positive')
    os.environ.update(SC_CHART91='1',SC_AZ91='stag',SC_K90='1')
    from tempfile import TemporaryDirectory
    temp_calibration = None
    if args.checkpoint:
        from contract91 import validate
        saved = torch.load(args.checkpoint, weights_only=False, map_location='cpu', mmap=True)
        record = validate(saved['contract'])
        if record is None or record['az91']['mode'] != 'stag' or saved.get('step') != 2500:
            raise ValueError('T7b requires the 2,500-update V1 snapshot')
        os.environ['SC_CHART91_SCALES'] = json.dumps(record['chart91']['scales'])
        policy = str(record.get('precision91', {}).get('version', 0))
        if 'SC_PRECISION91' in os.environ and os.environ['SC_PRECISION91'] != policy:
            raise ValueError('Requested precision policy differs from the saved training checkpoint')
        os.environ['SC_PRECISION91'] = policy
        exact = '1' if 'topology91' in record else '0'
        if os.environ.get('SC_EXACT_TOPOLOGY91', exact) != exact:
            raise ValueError('Requested categorical support differs from the saved training checkpoint')
        os.environ['SC_EXACT_TOPOLOGY91'] = exact
        from night_chart import chooser
        saved_chooser = record.get('chooser91')
        if 'SC_CHOOSER91' in os.environ or 'SC_CHOOSER91_CALIB' in os.environ:
            if chooser.parse() != saved_chooser:
                raise ValueError('Requested chooser features differ from the saved training checkpoint')
        elif saved_chooser is not None:
            temp_calibration = TemporaryDirectory(prefix='k91-saved-chooser-')
            calibration = Path(temp_calibration.name) / 'record.json'
            calibration.write_text(json.dumps({'record': saved_chooser}))
            os.environ.update(SC_CHOOSER91='1', SC_CHOOSER91_CALIB=str(calibration))
        del saved
    try:
        args.runtime=Runtime(device=args.device)
        raise SystemExit(0 if own_draws(args) else 1)
    finally:
        if temp_calibration is not None:
            temp_calibration.cleanup()
