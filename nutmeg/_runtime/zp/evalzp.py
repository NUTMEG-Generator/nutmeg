"""UQ front E: load a trained z′ G4 snapshot (trainzp91) for scoring / sampling, built EXACTLY as the trainer built it.

    ctx, zc, info = load_zp(snapshot, worlds_json, dev)                  # EMA weights, trained C path, gated
    ctx, zc, info = load_zp(..., weights='raw')                          # the raw (non-EMA) weights of the snapshot
    ctx, zc, info = load_zp(..., c_path='legacy_all_positions')          # OLD behaviour (before 23 Nov): reproduce old numbers only
Scoring a row at label j: zp_world = any registry entry with that label (zp_dial = 0).

Build sequence = trainzp91's (main, lines ~740-760), for the contract that wrote the snapshot:
  C: topo76.TopoModel76 -> night_draws.exact_topology.install -> cbucket91.install (iff the run had SC_C_BUCKET91=1, read from
     the run's own START record / train json; refused if it cannot be read) -> open_remnant91.composition.install ->
     zp z' install on C (ZTopo class swap + instance nll / sample wrapped).
  K: the trainer's build_model (k90 + k91 inside, stab70) -> zp ZScalar on encoder.scalar (+ zp_map, zp_inj registered last).
DEFECT FIXED (23 Nov 2026). In training, cbucket91 put `forward` in C's INSTANCE dict before the z' class swap, so the mixin's
ZTopo.forward (z' added at the token / EOS positions) never ran: M1's C saw z' at the three PREFIX positions only (i1, i2, s;
ZTopo.embed_prefix). The old load_zp installed no cbucket and so evaluated z' at EVERY position: a function never trained.
c_path='trained' (default) installs cbucket91 in the trainer's order, so C's forward is the native TopoModel76.forward (cbucket's
wrapper) and z' enters at the prefix only, for nll AND sample. c_path='legacy_all_positions' rebuilds the old function; it never
runs or records the evaluation gate (zp.evalgate) and says so on stderr.
On CUDA the trainer used cprefix91's serial mass prefix (verified bitwise equal to the eager FP64 prefix on first use); here
the eager prefix runs (same values).
Weights: 'ema' = the snapshot's EMA lists (K: ck['ema'], C: ck['topo_ema_list']; checked tensor by tensor against the built
modules' parameter order, z' tails included); 'raw' = ck['model'] / ck['topo_model'] (strict state-dict loads).
Gate: zp.evalgate.check reproduces the trainer's logged validation (C topo_val and K val at the snapshot's step) with this
build and refuses (raises) outside the stated tolerances; a pass is cached per (snapshot sha, evaluation-source hash, flags).
The gate always runs (cached); gate_override=True turns a FAILING / missing gate into a loud stderr line for debugging only
(the info dict records status 'OVERRIDDEN'); there is no other way past it except the legacy path.
M2 (24 Nov 2026): a snapshot of the M2 trainer (zp.m2.is_m2_snapshot: resume-contract marker zp_m2, a zp_m2 START record,
a zp_contract, or a C state dict with zp_inj and no zp_sel) is built FROM ITS CONTRACT by zp.evalzp_m2.load_zp_m2, and
refused when the contract is missing or incomplete; everything below is the M1 path, unchanged."""
from __future__ import annotations

import json
import os
import sys
import tempfile

import torch

C_PATHS = ('trained', 'legacy_all_positions')


def run_record(snapshot):
    """The trainer's settings for the run that wrote `snapshot` (<run>/arms/<tag>[.snap_N].pt): every START record of
    <run>/train.log for <tag> (one per (re)start) and the final settings of <run>/results/train_<tag>.json, if present.
    Returns dict(c_bucket91=bool, c_serial_prefix91=bool, sources=[...]); raises if no record is found or they disagree."""
    arms = os.path.dirname(os.path.abspath(snapshot))
    run = os.path.dirname(arms)
    base = os.path.basename(snapshot)
    tag = base.split('.snap_')[0] if '.snap_' in base else base[:-3].removesuffix('_ema')
    recs, src = [], []
    lp = os.path.join(run, 'train.log')
    if os.path.exists(lp):
        with open(lp) as f:
            for line in f:
                if line.startswith(f'{tag} START {{'):
                    recs.append(json.loads(line[len(f'{tag} START '):]))
                    src.append(lp)
    jp = os.path.join(run, 'results', f'train_{tag}.json')
    if os.path.exists(jp):
        st = json.load(open(jp)).get('settings')
        if isinstance(st, dict):
            recs.append(st)
            src.append(jp)
    if not recs:
        raise RuntimeError(f'load_zp: no trainer record (START line / train json) for {tag} under {run}: cannot tell whether C '
                           'was trained with cbucket91 (SC_C_BUCKET91); refusing to guess')
    out = {}
    for key in ('c_bucket91', 'c_serial_prefix91'):
        vals = {bool(r.get(key, False)) for r in recs}
        if len(vals) != 1:
            raise RuntimeError(f'load_zp: trainer records disagree on {key}: {vals} ({src})')
        out[key] = vals.pop()
    out['sources'] = sorted(set(src))
    out['tag'] = tag
    return out


def assert_structure(ctx, c_bucket, c_path='trained'):
    """Instance-dict / MRO structure of the built pair = the trainer's install sequence (covers every label by construction)."""
    import topo76
    from . import install as ZI
    c, k = ctx.c, ctx.k
    mro = type(c).__mro__
    assert mro[1] is ZI.ZTopo and issubclass(type(c), topo76.TopoModel76), mro
    for name in ('nll', 'sample', 'nll_rows', 'tables'):
        assert name in c.__dict__, f'C instance method {name} missing'
    assert hasattr(c, 'exact_topology91') and hasattr(c, '_open_rows91'), 'exact_topology / composition not installed on C'
    fwd = c.__dict__.get('forward')
    if c_path == 'trained' and c_bucket:
        assert fwd is not None, "trained C path: cbucket91's instance forward missing"
        inner = getattr(fwd, '__wrapped__', None)
        assert getattr(inner, '__func__', None) is topo76.TopoModel76.forward, \
            "cbucket91's forward does not wrap the native TopoModel76.forward (the z' token injection would run)"
    elif c_path == 'trained':
        raise AssertionError('trained without cbucket91: z\' would enter every position; no such contract is known')
    else:
        assert fwd is None and type(c).forward is ZI.ZTopo.forward, 'legacy path expects the mixin forward'
    assert isinstance(k.encoder.scalar, ZI.ZScalar), "K: encoder.scalar is not the z' ZScalar"
    return True


def _zp_param_names(mod_names):
    return [n for n in mod_names if n.startswith('zp_')]


def start_records(snapshot):
    """Every START record of the snapshot's run (<run>/train.log), [] if none (no check here; run_record checks)."""
    arms = os.path.dirname(os.path.abspath(snapshot))
    base = os.path.basename(snapshot)
    tag = base.split('.snap_')[0] if '.snap_' in base else base[:-3].removesuffix('_ema')
    lp = os.path.join(os.path.dirname(arms), 'train.log')
    out = []
    if os.path.exists(lp):
        with open(lp) as f:
            for line in f:
                if line.startswith(f'{tag} START {{'):
                    out.append(json.loads(line[len(f'{tag} START '):]))
    return out


def load_zp(snapshot, worlds_json, dev='cpu', tmpdir=None, *, weights='ema', c_path='trained', gate_override=False,
            gate_kw=None):
    from . import m2 as ZM2
    ck_ = torch.load(snapshot, map_location='cpu', weights_only=False)
    m2 = ZM2.is_m2_snapshot(ck_, start_records(snapshot))
    del ck_
    if m2:                                                   # M2: the contract builds the model (refused without one)
        if c_path != 'trained':
            raise ValueError('load_zp: an M2 snapshot has one C path, the one its contract names')
        from .evalzp_m2 import load_zp_m2
        return load_zp_m2(snapshot, worlds_json, dev, tmpdir, weights=weights, gate_override=gate_override, gate_kw=gate_kw)
    from open_remnant91.integration import from_native, native_load
    from . import install as ZI
    from .trainer_hooks import ZPContext
    assert weights in ('ema', 'raw') and c_path in C_PATHS, (weights, c_path)
    rec = run_record(snapshot)
    c_bucket = rec['c_bucket91']
    ck = torch.load(snapshot, map_location='cpu', weights_only=False)
    zc = ZPContext(worlds_json, dev, seed=0)                 # same vocabulary / parts as training (from the registry)
    # z' parameter counts in registration order (built on throw-away modules of the right shapes)
    nk = len(list(zc.zmap.parameters())) + 4                 # zp_map params + zp_inj (2 Linear: 4 tensors)
    nc = 4 + 1                                               # C: zp_inj (4) + zp_sel (1)
    ema_k, ema_c = ck['ema'], ck['topo_ema_list']
    tail_k, tail_c = ema_k[-nk:], ema_c[-nc:]
    strip = dict(ck)
    strip['ema'] = ema_k[:-nk]
    strip['topo_ema_list'] = ema_c[:-nc]
    for key in ('model', 'topo_model'):
        if isinstance(ck.get(key), dict):
            strip[key] = {k: v for k, v in ck[key].items() if not k.startswith('zp_')}
    if isinstance(ck.get('topo_ema'), dict):
        strip['topo_ema'] = {k: v for k, v in ck['topo_ema'].items() if not k.startswith('zp_')}
    tmpdir = tmpdir or tempfile.mkdtemp(prefix='zpeval_', dir='/tmp')
    tp = os.path.join(tmpdir, os.path.basename(snapshot))
    torch.save(strip, tp)
    try:
        r, k, c, info = native_load(tp, dev)                 # K (trainer build_model) + C with exact_topology installed
    finally:
        os.remove(tp)
    if c_path == 'trained' and c_bucket:                     # the trainer's order: exact_topology -> cbucket91 -> composition
        from cbucket91 import install as install_c_bucket91
        install_c_bucket91(c)
    ctx = from_native(r, k, c)                               # composition.install + the open-remnant K adapter
    ZI.install_ctx(ctx, zc.zmap)                             # z' on K, then on C (after its support installs), builders
    kp = [p for n, p in ctx.k.named_parameters() if n.startswith('zp_')]
    cp = [p for n, p in ctx.c.named_parameters() if n.startswith('zp_')]
    assert len(kp) == nk and len(cp) == nc, (len(kp), nk, len(cp), nc)
    with torch.no_grad():
        for p, t in zip(kp, tail_k):
            assert p.shape == t.shape, (p.shape, t.shape)
            p.copy_(t.to(p))
        for p, t in zip(cp, tail_c):
            assert p.shape == t.shape, (p.shape, t.shape)
            p.copy_(t.to(p))
        if weights == 'raw':
            ctx.k.load_state_dict({kk: v.to(dev) for kk, v in ck['model'].items()}, strict=True)
            ctx.c.load_state_dict({kk: v.to(dev) for kk, v in ck['topo_model'].items()}, strict=True)
    # the EMA lists are in the trainer's parameter order (params = list(mdl.parameters()), tparams = list(tmdl.parameters())):
    # check the built modules' order and values tensor by tensor (EMA) / against the state dicts (raw)
    ref_k = ema_k if weights == 'ema' else [ck['model'][n] for n, _ in ctx.k.named_parameters()]
    ref_c = ema_c if weights == 'ema' else [ck['topo_model'][n] for n, _ in ctx.c.named_parameters()]
    pk, pc = list(ctx.k.parameters()), list(ctx.c.parameters())
    assert len(pk) == len(ref_k) and len(pc) == len(ref_c), (len(pk), len(ref_k), len(pc), len(ref_c))
    assert all(p.shape == t.shape and torch.equal(p.detach().cpu(), t.cpu()) for p, t in zip(pk, ref_k)), 'K weights != snapshot'
    assert all(p.shape == t.shape and torch.equal(p.detach().cpu(), t.cpu()) for p, t in zip(pc, ref_c)), 'C weights != snapshot'
    # world_parts buffer must match the registry (it is rebuilt from it; check against the snapshot's raw model copy)
    wp = ck['model'].get('zp_map.world_parts')
    if wp is not None:
        assert torch.equal(wp.to(zc.zmap.world_parts), zc.zmap.world_parts), 'registry differs from the trained world parts'
    from .open_rows import OpenRows
    zc.open = OpenRows(ctx.runtime.m, ctx.runtime.table, ctx.catalog)
    ctx.k.eval(); ctx.c.eval()
    assert_structure(ctx, c_bucket, c_path)
    out = dict(info, ema_step=ck.get('step'), nk=nk, nc=nc, weights=weights, c_path=c_path, c_bucket91=c_bucket,
               run_record=rec['sources'])
    del ck, strip
    if c_path != 'trained':
        print(f'LOAD_ZP LEGACY C PATH ({c_path}): z\' at every C input position, NOT the trained function; evaluation gate '
              'not run, no pass recorded. Use only to reproduce numbers made before 23 Nov 2026.', file=sys.stderr, flush=True)
        out['gate'] = dict(status='skipped_legacy')
    else:
        from . import evalgate
        out['gate'] = evalgate.check(snapshot, ctx, zc, weights=weights, override=gate_override, **(gate_kw or {}))
    return ctx, zc, out


def score_rows(ctx, zc, rows, world_index, chunk=512):
    """Rows (padded, proxy form) at registry entry world_index (z' of its label, d = 0, s term off): per-row C and K NLL."""
    from .install import add_payload
    from .open_rows import OpenRows
    out_c, out_k, ok = [], [], []
    n = len(rows['W'])
    for a in range(0, n, chunk):
        r = {k: v[a:a + chunk] for k, v in rows.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == n}
        r = {k: v for k, v in r.items() if not k.startswith('zp_') or k == 'zp_rem_phys'}
        r = add_payload(r, world_index, zc.ndial, zc.zdim, sel=0, sfac=0.0)
        r = {k: v.to(ctx.device) for k, v in r.items()}
        with torch.no_grad():
            c, _ = ctx.c.nll_rows(OpenRows.c_rows(r))
            bt, enc, M = ctx.runtime.FS.enc_inputs_mb(ctx.runtime.m, ctx.runtime.table, r, int(r['slot_mask'].sum(1).max()))
            from .install import pack
            enc = enc[:5] + (torch.cat((enc[5], pack(bt, zc.zmap).to(enc[5])), 1),) if enc[5].shape[1] == ctx.k.encoder.scalar[0].in_features else enc
            enc = zc.open.open_identity(enc, bt)
            geo = ctx.runtime.geometry(bt, M)
            good = geo['row_ok']
            k = torch.full((len(good),), float('inf'), dtype=torch.float64, device=good.device)
            if bool(good.all()):
                k, _ = ctx.k.nll(enc, geo)
            elif bool(good.any()):                               # as the adapter: rebuild on the geometry-valid rows
                keep = good.nonzero().flatten()
                r2 = {kk: v[keep] for kk, v in r.items()}
                bt2, enc2, M2 = ctx.runtime.FS.enc_inputs_mb(ctx.runtime.m, ctx.runtime.table, r2, int(r2['slot_mask'].sum(1).max()))
                enc2 = enc2[:5] + (torch.cat((enc2[5], pack(bt2, zc.zmap).to(enc2[5])), 1),)
                enc2 = zc.open.open_identity(enc2, bt2)
                k2, _ = ctx.k.nll(enc2, ctx.runtime.geometry(bt2, M2))
                k[keep] = k2.double()
        out_c.append(c.cpu()); out_k.append(k.cpu()); ok.append(good.cpu() & torch.isfinite(c.cpu()) & torch.isfinite(k.cpu()))
    return torch.cat(out_c), torch.cat(out_k), torch.cat(ok)
