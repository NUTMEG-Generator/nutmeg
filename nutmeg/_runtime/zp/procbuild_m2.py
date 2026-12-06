"""UQ front E, M2 (night of 24 Nov 2026): the canonical K chunk built on the BUILDER PROCESS.

procbuild88p.ProcPrefetch (Test 88's builder process, unchanged and imported, not copied) with one addition in the child: the
producer's produce() returns, for every chunk (bt, enc, Mb, geo), a 5th element zp.m2.canon_build(...) = (bt_C, raw enc_C,
geo_C, n): the real rows followed by the precomputed canaries of width Mb, encoded and given their geometry by the SAME
functions the producer uses for the real rows. The canary rows are selected ONCE in the trainer (zp.m2.Canary.precompute,
before this process starts) and handed over in the spawn config as CPU tensors; the child never selects. The trainer applies
zp.m2.canon_finish (payload + open identity) and checks the result bitwise against the in-update build at its first update and
every 50 (ZPCANON lines). The canonical build draws no random numbers and reads no stream state, so the batches, the
generator and the stream states handed to the trainer are those of procbuild88p.
"""
from __future__ import annotations

import os
import sys

import torch
import torch.multiprocessing as tmp


STOCK_BLOCK_SHA256 = '82d176a653d8dd2d50a2b2b30918a4b3c9ecaddcb3ad6bd19ad75531ae5b1176'   # procbuild88p._child's install block
_START = "        GF.install([pret31, pret32])\n"
_END = "        if os.environ.get('SC_K88', '0') == '1':"


def child_with_shared_installer():
    """procbuild88p._child with its geometry-install block (pinned by sha256) replaced by zp.gfchain.install_wrappers: the
    SAME installer function the trainer calls. Refuses (RuntimeError) if the stock block changed."""
    import hashlib
    import inspect
    import procbuild88p as PB
    src = inspect.getsource(PB._child)
    a, b = src.index(_START), src.index(_END)
    sha = hashlib.sha256(src[a:b].encode()).hexdigest()
    if sha != STOCK_BLOCK_SHA256:
        raise RuntimeError(f'procbuild88p._child install block changed (sha256 {sha}); zp.gfchain must be re-derived from it')
    new = src[:a] + ("        __import__('zp.gfchain', fromlist=['install_wrappers']).install_wrappers("
                     "FS, GF, C, os.environ.get('SC_CONFIG', 'M0f'), child_sidecars=_attach_sidecars)\n") + src[b:]
    new = new.replace('def _child(cfg, conn):', 'def _child_gf(cfg, conn):', 1)
    ns = dict(PB.__dict__)
    exec(compile(new, PB.__file__ + ':_child_gf (zp.procbuild_m2)', 'exec'), ns)
    return ns['_child_gf']


def _child_m2(cfg, conn):
    for p_ in reversed(cfg['path']):
        if p_ not in sys.path:
            sys.path.insert(0, p_)
    import fastsc as FS
    import procbuild88p as PB
    rows_cpu = cfg.pop('canon_rows')
    base = FS.StreamProducer.produce
    box = {}

    def produce(self):
        import geofast33 as GF                                  # the child's GF, with every install PB._child made
        import json as _json
        from zp import m2 as ZM2
        if 'rows' not in box:                                   # once, after PB._child set the device and made its installs
            dev = torch.device('cuda', cfg['device'])
            ZM2.builder_numeric().apply()                       # the shared builder settings (SC_ZP_BUILDER_TF32 / SC_ZP_DETERMINISTIC)
            box['rows'] = {W: {k: v.to(dev) for k, v in r.items()} for W, r in rows_cpu.items()}
            box['fp'] = ZM2.fingerprint(FS, GF, dev)
            print('G4m2 ZPNUM r%d ' % cfg['rank'] + _json.dumps(dict(process='builder_child', numeric=ZM2.numeric_settings(dev),
                  fingerprint=box['fp'][0], chain=box['fp'][1])), flush=True)
            exd = os.environ.get('SC_ZP_EXAMPLES_SAVE', '')         # per-class example chunks (built HERE, on the GPU, as IPC delivers)
            box['exd'] = exd
            if exd:
                os.makedirs(exd, exist_ok=True)
                spec = os.environ.get('SC_ZP_NI_PROBE', '1:0:4:1')
                wrote = []
                if spec:                                            # the deliberate NI >= 2 batch from a separate stream
                    with torch.no_grad():
                        for ch in ZM2.ni_probe(FS, self.m, self.table, self.rule, self.switch, cfg['spaths'], cfg['seed'],
                                               cfg['batch'], cfg['chunked'], dev, spec):
                            bC, eC, gC, n = ZM2.canon_build(FS, GF, self.m, self.table, self.rule, self.switch, box['rows'], ch[0], ch[2])
                            wrote.append(ZM2.save_example(exd, bC, eC, gC, n, dict(source='ni_probe', spec=spec, rank=cfg['rank'])))
                    torch.cuda.empty_cache()
                with open(os.path.join(exd, f"probe_done_r{cfg['rank']}"), 'w') as f_:
                    f_.write(_json.dumps(dict(wrote=wrote)))
                print('G4m2 ZPEXAMPLE r%d ' % cfg['rank'] + _json.dumps(dict(probe=spec, wrote=wrote)), flush=True)
        out = base(self)
        with torch.no_grad():
            res = [tuple(ch) + (ZM2.canon_build(FS, GF, self.m, self.table, self.rule, self.switch, box['rows'], ch[0], ch[2]), box['fp'][0])
                   for ch in out]
        if box.get('exd'):                                          # every class this child meets, once
            for ch in res:
                bC, eC, gC, n = ch[4]
                w_ = ZM2.save_example(box['exd'], bC, eC, gC, n, dict(source='training', rank=cfg['rank']))
                if w_:
                    print('G4m2 ZPEXAMPLE r%d ' % cfg['rank'] + _json.dumps(dict(training_batch=True, wrote=w_)), flush=True)
        return res
    FS.StreamProducer.produce = produce
    if os.environ.get('SC_ZP_GF_ORDER', 'builder') == 'builder':
        child_with_shared_installer()(cfg, conn)                 # the shared installer (zp.gfchain), as in the trainer
    else:
        PB._child(cfg, conn)


class ProcPrefetchM2:
    """procbuild88p.ProcPrefetch with the canonical chunk built in the child (see the module docstring)."""

    def __init__(self, *, canon_rows, spaths, rank, world, device, seed, pool, restore, gen_state, batch, chunked, step0, U,
                 path, ring=3, margin=2.0):
        import procbuild88p as PB
        self._PB = PB
        self.dev = torch.device('cuda', device)
        self.evs = [torch.cuda.Event(interprocess=True) for _ in range(ring)]
        cfg = dict(spaths=spaths, rank=rank, world=world, device=device, seed=seed, pool=pool, restore=restore,
                   gen_state=gen_state.cpu(), batch=batch, chunked=chunked, step0=step0, U=U, path=list(path),
                   event_handles=[e.ipc_handle() for e in self.evs], margin=margin, canon_rows=canon_rows)
        ctx = tmp.get_context('spawn')
        self.conn, child_conn = ctx.Pipe()
        self.proc = ctx.Process(target=_child_m2, args=(cfg, child_conn), daemon=False)
        self.proc.start()
        child_conn.close()
        self.slots = None
        self.states, self.stream_states = {}, {}
        self.held = None

    _recv = lambda self: self._PB.ProcPrefetch._recv(self)                        # noqa: E731
    get = lambda self: self._PB.ProcPrefetch.get(self)                            # noqa: E731
    close = lambda self: self._PB.ProcPrefetch.close(self)                        # noqa: E731
