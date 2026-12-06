"""UQ front E: the STANDING EVALUATION GATE (23 Nov 2026). New file.

An evaluation build of a trained G4 (zp.evalzp.load_zp for z' snapshots, open_remnant91.integration.load_arm for stock arms) must
reproduce the TRAINER's own logged validation of that snapshot, or nothing it scores or samples is trusted.

    from zp import evalgate
    rec = evalgate.check(snapshot, ctx, zc)          # zc = None for a stock arm; raises GateFailure outside tolerance

What is reproduced (trainzp91 / trainsc91 main, same code for both):
  C  topo_validate(): rows VALS[0][vidx] (the validation table after the parse draw 0 and the object reorder), keys
     (zp_*, classes, slot_mask, variable, W, initial_p4, kmag, initial_species_id, initial_mask), tmdl.nll_rows in chunks
     of 2048 -> mean nll / nll_s / nll_list over finite, unmasked rows. Logged: log[step]['topo_val(_ema)'].
  K  validate(): VALS = [bld63.reorder_rows(bld65.with_parse(val, bld65.VAL_CODE + d))[0] for d < SC_VAL_DRAWS] on
     val = train33.load('val.pt', order=cfg33.order_of(config)) + bld65.attach_table(SC_PARSE65 of the contract);
     z' payload of the registry's val_world (zp.trainer_hooks.add_val_payload); vidx = randperm(len, Generator(7))[:8192];
     chunks = fastsc.Producer's length buckets, 2048 rows per chunk, FS.enc_inputs_mb + GF.geometry(rule, switch);
     nll = type(K).nll(K, enc, geo) eager in FP32 (_val59 on, cmp_eps 0) -> per-draw mean over geometry-valid finite rows.
     Logged: log[step]['val(_ema)']['draws'][d], 'H' (= mean c65_H over vidx; checked exactly).
Tolerances (CPU FP32 here vs the trainer's A100; nats per row, on the means):
  C: |nll|, |nll_list| <= 1e-4, |nll_s| <= 1e-5. The trainer's C validation (topo_validate) runs with TF32 ON; the CPU-vs-A100
     difference of M1's snapshots 5000..52000 is random in sign, |diff| 2.4e-6..2.6e-5 in nll / nll_list, <= 1.4e-6 in nll_s
     (results/evalgate/series_m1_*.json); stock 62400: -9.0e-6. The defect this gate exists for (z' at every C position) moves
     nll by +5.5e-2. (Step 52000 alone meets 1e-5: -4.7e-6.)
  K: |draw d| <= 1e-4 for every draw checked (the trainer's K validation ran in plain FP32: TF32 off); rows / bad exactly equal.
     Observed: a smooth drift of the CPU-vs-A100 difference with training, -1.1e-5 (5000) .. +5.7e-5 (52000), same sign for raw
     and EMA and every draw; stock 62400 +7.2e-5..+7.8e-5 (thin margin; unverified without a GPU, but common to stock: not z');
     H to 1e-12 (no model involved: proves vidx, the parse table and the row order).
Cost: C ~1-2 min, K ~3-5 min per draw on 8 CPU threads. Default draws=(0,): draw 0 on all 8192 rows against the logged
draws[0] (a trainer-logged number, deterministic: the parse draw is a hash of the row id and VAL_CODE). draws='all' checks 4.
Cache: a PASS is written to <cache>/<sha16>.<srchash12>.<flags>.s<structure8>.json (cache = $ZP_EVALGATE_CACHE, default
<ZP_ROOT>/evalgate/cache, ZP_ROOT default ${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/zprime_front_e) and reused when the snapshot
bytes, the evaluation sources (hash of the files listed in SOURCES), the flags and the build's STRUCTURE fingerprint (C's MRO,
C's instance-level callables and what its forward wraps, K's class and encoder.scalar class: structure()) agree, so a pass of
the trained build never covers, e.g., a legacy-path build. The cache is device-blind (a CPU pass covers a CUDA load of the same
build); certification is at the validation label (tune A, d = 0, sel = 0, sfac = 1, stock remnants): other labels / dials are
covered by the structure, not by a number. A failure is never cached.
override=True: on failure (or missing references) log a loud stderr line and return the record with status 'OVERRIDDEN'.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time

import torch

TOL_C = 1e-4      # C nll / nll_list (TF32-on noise in the trainer's C validation: observed |diff| up to 2.6e-5 over 10 snapshots)
TOL_C_S = 1e-5    # C nll_s (observed |diff| <= 1.4e-6)
TOL_K = 1e-4
TOL_H = 1e-12
NV = 8192
VAL_SEED = 7
C_KEYS = ('zp_world', 'zp_dial', 'zp_free', 'zp_sel', 'zp_sfac', 'classes', 'slot_mask', 'variable', 'W', 'initial_p4', 'kmag',
          'initial_species_id', 'initial_mask')
HERE = os.path.dirname(os.path.abspath(__file__))
ZPS = os.path.dirname(HERE)
SOURCES = ('zp/evalzp.py', 'zp/evalgate.py', 'zp/install.py', 'zp/zmap.py', 'zp/trainer_hooks.py', 'zp/open_rows.py',
           'cbucket91.py', 'eval91.py', 'k91.py', 'open_remnant91/integration.py', 'open_remnant91/composition.py',
           'open_remnant91/catalog.py', 'night_draws/exact_topology.py',
           'zp/m2.py', 'zp/evalzp_m2.py', 'zp/sterm.py', 'zp/conly.py')          # M2 (24 Nov): the M2 build's sources


class GateFailure(RuntimeError):
    pass


def _say(*a):
    print('EVALGATE', *a, file=sys.stderr, flush=True)


# ============================================================================================== identity / cache
def file_sha(path, _memo={}):
    st = os.stat(path)
    key = (os.path.realpath(path), st.st_size, st.st_mtime_ns)
    if key not in _memo:
        h = hashlib.sha256()
        with open(path, 'rb') as f:
            for b in iter(lambda: f.read(1 << 24), b''):
                h.update(b)
        _memo[key] = h.hexdigest()
    return _memo[key]


def source_hash():
    h = hashlib.sha256()
    for rel in SOURCES:
        p = os.path.join(ZPS, rel)
        h.update(rel.encode())
        h.update(open(p, 'rb').read() if os.path.exists(p) else b'<missing>')
    return h.hexdigest()


def cache_dir():
    z = os.environ.get('ZP_ROOT', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/zprime_front_e')
    return os.environ.get('ZP_EVALGATE_CACHE') or os.path.join(z, 'evalgate', 'cache')


def structure(ctx, zc):
    """Fingerprint of the evaluation build's structure (enters the cache key, so a pass of one build never covers another):
    C's MRO, its instance-level callables and what its instance forward wraps; K's class and encoder.scalar's class."""
    c, k = ctx.c, ctx.k

    def name(v):
        f = getattr(v, '__wrapped__', None)
        f = getattr(f, '__func__', f)
        return getattr(v, '__qualname__', type(v).__name__) + (f' <wraps {getattr(f, "__qualname__", "?")}>' if f is not None else '')
    rec = dict(c_mro=[t.__module__ + '.' + t.__name__ for t in type(c).__mro__[:4]],
               c_instance={kk: name(v) for kk, v in sorted(c.__dict__.items()) if callable(v) and not isinstance(v, torch.nn.Module)
                           and not kk.startswith('__')},
               k_class=type(k).__module__ + '.' + type(k).__name__,
               k_scalar=type(k.encoder.scalar).__module__ + '.' + type(k.encoder.scalar).__name__, zp=zc is not None)
    if getattr(zc, 'contract_sha', None) is not None:     # M2 (24 Nov): the contract (c_mode, route, s-term hook ...) is
        rec['zp_contract_sha256'] = zc.contract_sha        # part of the build; instance flags are invisible to the callables
        rec['c_mode_drop'] = bool(getattr(c, '_c_mode_drop', False))
    return rec, hashlib.sha256(json.dumps(rec, sort_keys=True).encode()).hexdigest()


def logged_entry(ck):
    step = ck.get('step')
    hits = [e for e in (ck.get('log') or []) if isinstance(e, dict) and e.get('step') == step and isinstance(e.get('val'), dict)]
    return step, (hits[-1] if hits else None)


# ============================================================================================== the trainer's validation rows
def trainer_val(ctx, contract, zc=None, n_draws=4, nv=NV):
    """VALS (n_draws parse draws), vidx, val_H, vprod exactly as trainsc91 / trainzp91 main build them (rank 0)."""
    rt = ctx.runtime
    dev = rt.device
    E = os.environ
    p65 = (contract.get('t65') or {}).get('SC_PARSE65')
    if not p65:
        raise GateFailure('contract has no t65.SC_PARSE65: validation parse table unknown')
    ds = str((contract.get('t59') or {}).get('SC_DATA_SEED', '1'))
    old = {k: E.get(k) for k in ('SC_PARSE65', 'SC_DATA_SEED')}
    E['SC_PARSE65'], E['SC_DATA_SEED'] = p65, ds
    try:
        import bld63
        import bld65
        import train33 as T33
        C = rt.C
        val = T33.load('val.pt', dev, order=C.order_of(contract['config']))
        bld65.attach_table(val, 'val.pt', 'val', dev)
        val_H = val['c65_H'].double()
        VALS = [bld63.reorder_rows(bld65.with_parse(val, bld65.VAL_CODE + d_))[0] for d_ in range(int(n_draws))]
    finally:
        for k, v in old.items():
            if v is None:
                E.pop(k, None)
            else:
                E[k] = v
    if zc is not None:
        from .trainer_hooks import add_val_payload
        for v_ in VALS:
            add_val_payload(v_, zc)
    gv = torch.Generator().manual_seed(VAL_SEED)
    vidx = torch.randperm(len(VALS[0]['p']), generator=gv)[:nv].to(dev)
    vprod = rt.FS.Producer(rt.m, rt.table, VALS[0], VALS[0], rt.rule, rt.switch, 2, None, chunked=True)
    return dict(VALS=VALS, vidx=vidx, val_H=val_H, vprod=vprod, H=float(val_H[vidx].mean()))


@torch.no_grad()
def val_chunks(ctx, tv, vrows):
    """trainsc91.main.val_chunks: per-length-bucket chunks of 2048; returns [(enc, geo, row positions in vidx order)]."""
    rt = ctx.runtime
    vprod, vidx = tv['vprod'], tv['vidx']
    n = vprod.n_pla[vidx]
    o = torch.argsort(n, stable=True)
    cat = {k: v[vidx] for k, v in vrows.items() if torch.is_tensor(v)}
    b = torch.bucketize(n[o], vprod.edges_t)
    counts = torch.bincount(b, minlength=len(vprod.edges)).tolist()
    out, s = [], 0
    for k, c in enumerate(counts):
        if c == 0:
            continue
        for s2 in range(s, s + c, 2048):
            idx = o[s2:min(s + c, s2 + 2048)]
            rows = {kk: v[idx] for kk, v in cat.items()}
            bt, enc, Mb = rt.FS.enc_inputs_mb(rt.m, rt.table, rows, min(vprod.edges[k], rows['slot_mask'].shape[1]))
            out.append((enc, rt.GF.geometry(bt, Mb, rt.rule, switch=rt.switch), idx))
        s += c
    return out


@torch.no_grad()
def k_validate(ctx, tv, draws=(0,)):
    """trainsc91.main.validate for the listed draws: per draw (mean, rows, bad, per-row nll [NV] in vidx order, ok [NV])."""
    K = ctx.k
    K.eval()
    eps_ = getattr(K, 'cmp_eps', None)
    K.__dict__['_val59'] = True
    if eps_ is not None:
        K.cmp_eps = 0.0
    tf = (torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    res = {}
    try:
        for d in draws:
            per = torch.full((len(tv['vidx']),), float('nan'), dtype=torch.float64)
            okv = torch.zeros(len(tv['vidx']), dtype=torch.bool)
            tot, okr = [], []
            for enc, geo, idx in val_chunks(ctx, tv, tv['VALS'][d]):
                a, _ = type(K).nll(K, enc, geo)
                tot.append(a.double()); okr.append(geo['row_ok'] & torch.isfinite(a))
                per[idx.cpu()] = a.double().cpu(); okv[idx.cpu()] = (geo['row_ok'] & torch.isfinite(a)).cpu()
            t_, ok = torch.cat(tot), torch.cat(okr)
            res[d] = dict(nll=float(t_[ok].mean()), rows=int(ok.sum()), bad=int((~ok).sum()), per=per, ok=okv)
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf
    return res


@torch.no_grad()
def c_validate(ctx, tv):
    """trainsc91.main.topo_validate on the current weights of C: dict(nll, rows, masked_truth, nll_s, nll_list, per rows)."""
    T = ctx.c
    T.eval()
    vidx = tv['vidx']
    vv = {k: v[vidx] for k, v in tv['VALS'][0].items() if torch.is_tensor(v) and k in C_KEYS}
    tot, mk, ns_, nl76 = [], [], [], []
    for a_ in range(0, len(vidx), 2048):
        nl_, inf_ = T.nll_rows({k: v[a_:a_ + 2048] for k, v in vv.items()})
        tot.append(nl_); mk.append(inf_['masked_truth'])
        if 'nll_s' in inf_:
            ns_.append(inf_['nll_s']); nl76.append(inf_['nll_list'])
    tot, mk = torch.cat(tot), torch.cat(mk)
    okv = torch.isfinite(tot) & ~mk
    res = dict(nll=float(tot[okv].mean()), rows=int(okv.sum()), masked_truth=int(mk.sum()), per=tot.double().cpu(), ok=okv.cpu())
    if ns_:
        ns_, nl76 = torch.cat(ns_), torch.cat(nl76)
        res.update(nll_s=float(ns_[okv].mean()), nll_list=float(nl76[okv].mean()))
    return res


# ============================================================================================== the gate
def compare(logged_c, logged_k, got_c, got_k, H_logged, H_got, draws):
    fails, diffs = [], {}
    if H_logged is not None:
        diffs['H'] = H_got - H_logged
        if abs(diffs['H']) > TOL_H:
            fails.append(f"H {H_got!r} vs logged {H_logged!r}")
    if got_c is not None:
        for key in ('nll', 'nll_s', 'nll_list'):
            if key in logged_c:
                diffs[f'C_{key}'] = got_c[key] - logged_c[key]
                tol = TOL_C_S if key == 'nll_s' else TOL_C
                if not abs(diffs[f'C_{key}']) <= tol:
                    fails.append(f"C {key} {got_c[key]:.9f} vs logged {logged_c[key]:.9f} (|diff| {abs(diffs[f'C_{key}']):.2e} > {tol})")
        for key in ('rows', 'masked_truth'):
            if logged_c.get(key) is not None and got_c[key] != logged_c[key]:
                fails.append(f'C {key} {got_c[key]} vs logged {logged_c[key]}')
    for d in draws:
        ref = logged_k['draws'][d] if 'draws' in logged_k else logged_k['nll']
        g = got_k[d]
        diffs[f'K_draw{d}'] = g['nll'] - ref
        if not abs(diffs[f'K_draw{d}']) <= TOL_K:
            fails.append(f"K draw {d} {g['nll']:.9f} vs logged {ref:.9f} (|diff| {abs(diffs[f'K_draw{d}']):.2e} > {TOL_K})")
        if g['rows'] != logged_k['rows'] or g['bad'] != logged_k['bad']:
            fails.append(f"K draw {d} rows/bad {g['rows']}/{g['bad']} vs logged {logged_k['rows']}/{logged_k['bad']}")
    if len(draws) == len(logged_k.get('draws', [None])):
        diffs['K_mean'] = sum(got_k[d]['nll'] for d in draws) / len(draws) - logged_k['nll']
    return fails, diffs


def check(snapshot, ctx, zc=None, *, weights='ema', draws=(0,), override=False, use_cache=True, components=('C', 'K'),
          save_rows=None, nv=NV):
    """Run the C and K reproductions on the built (ctx, zc) and refuse (GateFailure) outside the tolerances.
    weights: 'ema' compares with the logged topo_val_ema / val_ema, 'raw' with topo_val / val (the caller built that weight set).
    draws: K parse draws to reproduce ((0,) default; 'all'). save_rows: path to torch.save per-row nll / ok (diagnostics)."""
    t0 = time.time()
    ck = torch.load(snapshot, map_location='cpu', weights_only=False)
    contract = ck['contract']
    if getattr(type(ctx.c), 'zp_m2', False) or 'zp_contract' in ck or 'zp_m2' in contract:   # M2 (24 Nov): contract REQUIRED
        from . import m2 as ZM2
        ct = getattr(zc, 'contract', None)
        try:
            ZM2.validate_contract(ct)
        except ValueError as e:
            raise GateFailure(f'M2 build without a valid zp_contract: {e}')
        if ct.get('sha256') != ck.get('zp_contract', {}).get('sha256') and not getattr(zc, 'contract_override', False):
            raise GateFailure('M2 build: its zp_contract is not the snapshot\'s')
    step, ent = logged_entry(ck)
    del ck
    kind = 'zp' if zc is not None else 'stock'
    sfx = '_ema' if weights == 'ema' else ''
    sha = file_sha(snapshot)
    src = source_hash()
    if draws == 'all':
        draws = tuple(range(len(ent['val'].get('draws', [0])))) if ent else (0, 1, 2, 3)
    draws = tuple(int(d) for d in draws)
    srec, shash = structure(ctx, zc)
    flags = f"{kind}.{weights}.{''.join(components)}.d{''.join(map(str, draws))}.s{shash[:8]}" + (f'.nv{nv}' if nv != NV else '')
    cpath = os.path.join(cache_dir(), f'{sha[:16]}.{src[:12]}.{flags}.json')
    if use_cache and os.path.exists(cpath):
        rec = json.load(open(cpath))
        if rec.get('status') == 'PASS' and rec.get('sha256') == sha and rec.get('source_hash') == src and rec.get('structure') == srec:
            _say(f'PASS (cached {cpath}) {os.path.basename(snapshot)} step {step}')
            return dict(rec, cached=True)
    rec = dict(snapshot=os.path.abspath(snapshot), sha256=sha, source_hash=src, kind=kind, weights=weights, step=step, draws=list(draws),
               components=list(components), tol=dict(C=TOL_C, C_s=TOL_C_S, K=TOL_K, H=TOL_H), nv=nv, structure=srec)
    if ent is None or f'val{sfx}' not in ent or ('C' in components and f'topo_val{sfx}' not in ent):
        msg = f'no logged validation at the snapshot step {step} in its log: nothing to reproduce'
        return _fail(rec, [msg], override)
    logged_k, logged_c = ent[f'val{sfx}'], ent.get(f'topo_val{sfx}')
    n_draws = max(len(logged_k.get('draws', [0])), max(draws) + 1)
    tv = trainer_val(ctx, contract, zc, n_draws=n_draws, nv=nv)
    got_c = c_validate(ctx, tv) if 'C' in components else None
    got_k = k_validate(ctx, tv, draws) if 'K' in components else {}
    fails, diffs = compare(logged_c or {}, logged_k, got_c, got_k, logged_k.get('H'), tv['H'], draws if 'K' in components else ())
    rec.update(logged=dict(C=logged_c, K={k: logged_k[k] for k in ('nll', 'rows', 'bad', 'H', 'draws') if k in logged_k}),
               got=dict(C=None if got_c is None else {k: v for k, v in got_c.items() if k not in ('per', 'ok')},
                        K={str(d): {k: v for k, v in g.items() if k not in ('per', 'ok')} for d, g in got_k.items()}, H=tv['H']),
               diffs=diffs, seconds=round(time.time() - t0, 1))
    if save_rows:
        torch.save(dict(vidx=tv['vidx'].cpu(), C=None if got_c is None else dict(per=got_c['per'], ok=got_c['ok']),
                        K={d: dict(per=g['per'], ok=g['ok']) for d, g in got_k.items()}), save_rows)
    if fails:
        return _fail(rec, fails, override)
    rec['status'] = 'PASS'
    if use_cache:
        try:
            os.makedirs(cache_dir(), exist_ok=True)
            tmp = cpath + f'.tmp{os.getpid()}'
            json.dump(rec, open(tmp, 'w'), indent=1)
            os.replace(tmp, cpath)
            rec['cache'] = cpath
        except OSError as e:                                # a pass that cannot be cached is still a pass (it reruns next time)
            _say(f'pass record not written ({e}); the gate will rerun on the next load')
    _say(f"PASS {os.path.basename(snapshot)} step {step} {flags} diffs " + json.dumps({k: float(f'{v:.3g}') for k, v in diffs.items()}))
    return rec


def _fail(rec, fails, override):
    rec.update(status='FAIL', failures=fails)
    if override:
        rec['status'] = 'OVERRIDDEN'
        _say('!' * 30 + ' GATE FAILED AND OVERRIDDEN (debugging only; results from this model are NOT trusted) ' + '!' * 30)
        for f in fails:
            _say('  ' + f)
        return rec
    raise GateFailure('evaluation path does not reproduce the trainer: ' + '; '.join(fails) + f" [{rec.get('snapshot')}]")


def check_stock(snapshot=None, dev='cpu', **kw):
    """The same gate on a stock open-remnant arm through open_remnant91.integration.load_arm (Tests 93 / 95's adapter)."""
    from open_remnant91.integration import load_arm
    snapshot = snapshot or os.environ['ARMZP']
    ctx, _ = load_arm(snapshot, dev)
    ctx.k.eval(); ctx.c.eval()
    return check(snapshot, ctx, None, **kw)
