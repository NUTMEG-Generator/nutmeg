"""UQ front E, M2 (24 Nov 2026), P8: load an M2 snapshot (trainzp_m2.py) built FROM ITS CONTRACT (zp_contract), not from logs.
zp.evalzp.load_zp dispatches here whenever zp.m2.is_m2_snapshot is true; a snapshot that is M2 by any marker but has no valid
zp_contract is REFUSED (zp.m2.validate_contract). M1 snapshots keep zp.evalzp's log-based path unchanged.

Build sequence = trainzp_m2's (zp.m2.build_c's order on the native-loaded C):
  K + C: open_remnant91.integration.native_load on the snapshot with the z' tails stripped (eval91's build of the trainer's K
         and C, exact_topology installed); C: conly._install_nll + the contract's c_mode -> cbucket91 -> composition
         (from_native) -> zp.m2.install_c (prefix-only ZTopoM2, no zp_sel, the s-term hook named in the contract);
  K: zp.install.install_k (ZScalar) and the builders, as M1.
Weights: EMA lists (ck['ema'], ck['topo_ema_list']) or the raw state dicts; z' tails: K = zp_map + zp_inj, C = zp_inj (4).
The registry used is the contract's registry, and its sha256 must match (or pass worlds_json explicitly with the same bytes).
Gate: zp.evalgate.check with the contract's validation size (valn) and the contract hash in the cache key."""
from __future__ import annotations

import os
import sys
import tempfile

import torch


def load_zp_m2(snapshot, worlds_json=None, dev='cpu', tmpdir=None, *, weights='ema', gate=True, gate_override=False,
               gate_kw=None, contract_override=None):
    from open_remnant91.integration import from_native, native_load
    from . import install as ZI
    from . import m2 as ZM2
    from . import conly
    assert weights in ('ema', 'raw'), weights
    ck = torch.load(snapshot, map_location='cpu', weights_only=False)
    ct = ck.get('zp_contract') if contract_override is None else contract_override
    ZM2.validate_contract(ct)                                    # refuses a missing / incomplete / edited contract
    if not ZM2.is_m2_snapshot(ck):
        raise ValueError('load_zp_m2: not an M2 snapshot')
    if isinstance(ck.get('contract'), dict) and ck['contract'].get('zp_m2', {}).get('sha256') not in (None, ct.get('sha256')):
        if contract_override is None:
            raise ValueError('load_zp_m2: zp_contract sha256 != the resume contract marker zp_m2.sha256')
    reg = worlds_json or ct['registry']['path']
    if ZM2.file_sha(reg) != ct['registry']['sha256']:
        raise ValueError(f'load_zp_m2: registry {reg} sha256 != the contract registry sha256')
    zc = ZM2.ZPContextM2(reg, dev, seed=0)
    nk = len(list(zc.zmap.parameters())) + 4
    nc = 4                                                       # C: zp_inj only (no zp_sel in M2)
    ema_k, ema_c = ck['ema'], ck['topo_ema_list']
    tail_k, tail_c = ema_k[-nk:], ema_c[-nc:]
    strip = dict(ck)
    strip['contract'] = {k: v for k, v in ck['contract'].items() if k != 'zp_m2'}     # eval91 knows the stock keys only
    strip.pop('zp_contract', None); strip.pop('zp_mds', None)
    strip['ema'] = ema_k[:-nk]
    strip['topo_ema_list'] = ema_c[:-nc]
    for key in ('model', 'topo_model'):
        if isinstance(ck.get(key), dict):
            strip[key] = {k: v for k, v in ck[key].items() if not k.startswith('zp_')}
    if isinstance(ck.get('topo_ema'), dict):
        strip['topo_ema'] = {k: v for k, v in ck['topo_ema'].items() if not k.startswith('zp_')}
    tmpdir = tmpdir or tempfile.mkdtemp(prefix='zpeval_m2_', dir='/tmp')
    tp = os.path.join(tmpdir, os.path.basename(snapshot))
    torch.save(strip, tp)
    try:
        r, k, c, info = native_load(tp, dev)
    finally:
        os.remove(tp)
    # C exactly as zp.m2.build_c: exact_topology (native_load) -> _install_nll + mode -> cbucket91 -> composition -> z'
    conly._install_nll(c)
    c._c_mode_drop = ct['c_mode'] == 'drop'
    c._c_film = False
    assert ct['c_bucket91'] is True
    from cbucket91 import install as install_c_bucket91
    install_c_bucket91(c)
    ctx = from_native(r, k, c)
    inj_k = ZI.install_k(ctx.k, zc.zmap, seed=7001)
    zc.inj_k = inj_k
    ZM2.install_c(ctx.c, zc, seed=0)
    zc.sterms, zc.sterm_rec = ZM2.sterms(zc.cfg, float(ctx.c.support['m2']), dev)    # the s terms of the contract's registry
    zc.pcc_cache = {}
    for key in ('sha256', 'version'):
        if zc.sterm_rec[key] != ct['s_term_impl'][key]:
            raise ValueError(f"load_zp_m2: zp/sterm.py {key} {zc.sterm_rec[key]} != the contract's {ct['s_term_impl'][key]}")
    ZI.patch_builders(zc.zmap)
    kb0 = ctx.k_builder

    def k_builder(m, table, rows, width):
        bt, enc, M = kb0(m, table, rows, width)
        if 'zp_world' not in bt or enc[5].shape[1] != ctx.k.encoder.scalar[0].in_features:
            return bt, enc, M
        p = ZI.pack(bt, zc.zmap).to(enc[5])
        return bt, enc[:5] + (torch.cat((enc[5], p), 1),), M

    ctx.k_builder = k_builder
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
    ref_k = ema_k if weights == 'ema' else [ck['model'][n] for n, _ in ctx.k.named_parameters()]
    ref_c = ema_c if weights == 'ema' else [ck['topo_model'][n] for n, _ in ctx.c.named_parameters()]
    pk, pc = list(ctx.k.parameters()), list(ctx.c.parameters())
    assert len(pk) == len(ref_k) and len(pc) == len(ref_c), (len(pk), len(ref_k), len(pc), len(ref_c))
    assert all(p.shape == t.shape and torch.equal(p.detach().cpu(), t.cpu()) for p, t in zip(pk, ref_k)), 'K weights != snapshot'
    assert all(p.shape == t.shape and torch.equal(p.detach().cpu(), t.cpu()) for p, t in zip(pc, ref_c)), 'C weights != snapshot'
    wp = ck['model'].get('zp_map.world_parts')
    if wp is not None:
        assert torch.equal(wp.to(zc.zmap.world_parts), zc.zmap.world_parts), 'registry differs from the trained world parts'
    from .open_rows import OpenRows
    zc.open = OpenRows(ctx.runtime.m, ctx.runtime.table, ctx.catalog)
    zc.contract = ct
    zc.contract_sha = ct.get('sha256')
    zc.contract_override = contract_override is not None          # tests only (gate power); recorded in the info
    ctx.k.eval(); ctx.c.eval()
    ZM2.assert_structure_c(ctx.c)
    assert isinstance(ctx.k.encoder.scalar, ZI.ZScalar), "K: encoder.scalar is not the z' ZScalar"
    out = dict(info, ema_step=ck.get('step'), nk=nk, nc=nc, weights=weights, c_path='m2_prefix', c_mode=ct['c_mode'],
               zp_contract=ct, m2=True, contract_override=contract_override is not None)
    del ck, strip
    if gate:
        from . import evalgate
        kw = dict(gate_kw or {})
        kw.setdefault('nv', int(ct.get('valn', evalgate.NV)))
        out['gate'] = evalgate.check(snapshot, ctx, zc, weights=weights, override=gate_override, **kw)
    else:
        print('LOAD_ZP_M2: evaluation gate NOT run (gate=False); nothing scored from this build is trusted', file=sys.stderr, flush=True)
        out['gate'] = dict(status='not_run')
    return ctx, zc, out
