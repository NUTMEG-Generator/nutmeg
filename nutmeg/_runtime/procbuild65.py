"""Test 65 copy of procbuild64.py: the builder child also registers cfg65 (O65A..D) and, after every other wrapper,
installs cfg65.install_geometry (B / D: bld65, the probabilistic parse drawn in fastsc.finish from the S0P candidates that
bld65.attach_stream attaches to every loaded shard; C / D: F's free-mode geometry), and sets bld65.STEP to the update being
built before each draw. procbuild64 docstring:
Test 64 copy of test63 sourceO/procbuild63.py: the builder child also installs acc64 (SC_ACCUM exact accumulation).
Test 63 O1 copy of procbuild62.py: the builder child also registers cfg63 and, for o63 configs, installs bld63 (rows
permuted into the flattened object order in fastsc.finish; geo['c63']). procbuild62 docstring:
Test 62 copy of procbuild61.py (config M0fRgEWTP62: cfg62 / bld62 class-first path programs, shards carry their Test 61
sidecar groups; SC_HEAD62=1: structure-only geometry, bld62.STRUCT_ONLY). procbuild61 docstring:
Test 61 copy of procbuild59.py (config M0fRgEWTP: cfg61 / bld61, shards carry their sidecar groups). Original:
Test 59 copy of procbuild52.py (identical except: the child registers config M0fRgEWTC (cfg59) and installs the composite
geometry bld59 for cmp59 configs, after every other wrapper).
SPEED52 copy of procbuild48.py: identical except that the child installs tr52 (instead of tr51) when SC_TR52=1
geoidx52 (last) when SC_IDX52=1, nodes52 when SC_NODES52=1; SC_PROC_LOWPRIO=1 gives the builder a below-normal MPS client priority.
SPEED48: the batch builder in its own process (one per training rank, same GPU).

Why: fastsc.Prefetch runs the builder (row draw, frozen context encoder, float64 teacher-forcing geometry: ~2 700 small
kernels and ~15 host syncs per update) in a thread of the training process. The two threads share Python's interpreter
lock, and on one A100 the overlapped update took longer than builder + step run back to back (SPEED48 section 1).

What: ProcPrefetch has the same interface as fastsc.Prefetch (get() -> (step, generator state before the draw, chunks);
.states; close()) plus .stream_states (the shard-stream state before each step's draw, for exact resume). A spawned child
process runs the unchanged fastsc.StreamProducer (same code, same seeded generator and shard stream, so the drawn rows and
every geometry value are bitwise those of the thread version) and writes each batch into one slot of a small ring of GPU
byte buffers that it allocated once and shared once with the parent by CUDA IPC. Hand-over per update: the child
synchronises its own stream, then sends the slot index and the batch layout (shapes, dtypes, offsets, non-tensor leaves)
through a pipe; the parent rebuilds the tensors as views into the slot (each tensor contiguous: the only difference from
the thread version is the storage layout). The parent returns a slot after recording an inter-process CUDA event behind
the update that read it; the child waits for that event before overwriting the slot.
"""
from __future__ import annotations

import os
import sys
import traceback

import torch
import torch.multiprocessing as tmp

ALIGN = 256


# ------------------------------------------------------------------------------------------------ structure <-> leaves
def _flatten(x, tens):
    if torch.is_tensor(x):
        if x.is_cuda:
            tens.append(x)
            return ('T', len(tens) - 1)
        return ('C', x)
    if isinstance(x, dict):
        return ('D', [(k, _flatten(v, tens)) for k, v in x.items()])
    if isinstance(x, tuple):
        return ('U', [_flatten(v, tens) for v in x])
    if isinstance(x, list):
        return ('L', [_flatten(v, tens) for v in x])
    return ('V', x)


def _unflatten(s, tens):
    k, v = s
    if k == 'T':
        return tens[v]
    if k in ('C', 'V'):
        return v
    if k == 'D':
        return {kk: _unflatten(vv, tens) for kk, vv in v}
    if k == 'U':
        return tuple(_unflatten(vv, tens) for vv in v)
    return [_unflatten(vv, tens) for vv in v]


def _layout(tens):
    out, off = [], 0
    for t in tens:
        nb = t.numel() * t.element_size()
        out.append((t.dtype, tuple(t.shape), off, nb))
        off += (nb + ALIGN - 1) // ALIGN * ALIGN
    return out, off


def _views(slot, layout):
    return [slot[o:o + nb].view(dt).view(sh) for dt, sh, o, nb in layout]


# ------------------------------------------------------------------------------------------------ Test 61 sidecars
def _attach_sidecars(FS, bld61):
    """Every shard the stream loads (initial pool and swaps) gets its production-sidecar groups as row fields."""
    def _load(self, path):
        d = torch.load(path, map_location='cpu', weights_only=False)
        bld61.attach(d, bld61.side_path(path, 'train'))
        t = FS.RaggedTable(d, self.dev, props=self.props)
        t.path = path
        return t

    def _swap(self):
        th, box = self.pending
        th.join()
        self.pool.pop(0)
        bld61.attach(box['d'], bld61.side_path(box['path'], 'train'))
        t = FS.RaggedTable(box['d'], self.dev, props=self.props)
        t.path = box['path']
        self.pool.append(t)
        self._prefetch()
    FS.ShardStream._load = _load
    FS.ShardStream._swap = _swap


# ------------------------------------------------------------------------------------------------ child
def _child(cfg, conn):
    if os.environ.get('SC_PROC_LOWPRIO', '0') == '1':      # SPEED52: below-normal MPS client priority for the builder (set
        os.environ['CUDA_MPS_CLIENT_PRIORITY'] = '1'       # before this process creates its CUDA context; scheduling only)
    try:
        for p_ in reversed(cfg['path']):
            if p_ not in sys.path:
                sys.path.insert(0, p_)
        torch.cuda.set_device(cfg['device'])
        dev = torch.device('cuda', cfg['device'])
        import fastsc as FS
        import t29
        import cfg33 as C
        import geofast33 as GF
        import pret31
        import pret32
        import cfg62
        cfg62.install(C)
        import cfg63
        cfg63.install(C)
        import cfg65
        cfg65.install(C)                                              # Test 65: O65A..D
        m, table = t29.build_m(dev)
        GF.install([pret31, pret32])
        if C.CONFIGS[os.environ.get('SC_CONFIG', 'M0f')].get('rec'):     # Test 49 recoil input: geometry carries 'rec'
            import rec49
            rec49.install_geometry(GF)
        if C.CONFIGS[os.environ.get('SC_CONFIG', 'M0f')].get('w50'):     # Test 50 W arm: geometry carries 'wl50'
            import en50
            en50.install_geometry(GF)
        if C.CONFIGS[os.environ.get('SC_CONFIG', 'M0f')].get('tr'):      # Test 51 TR arm: geometry carries the TR entries
            if os.environ.get('SC_TR52', '0') == '1':                   # SPEED52: vectorised, bitwise-equal TR entries
                import tr52
                tr52.install_geometry(GF)
            else:
                import tr51
                tr51.install_geometry(GF)
        if os.environ.get('SC_NODES52', '0') == '1':                    # SPEED52: argmin rule nodes (bitwise-equal nodes)
            import nodes52
            nodes52.install()
        if os.environ.get('SC_IDX52', '0') == '1':                      # SPEED52: channel masks as indices (wraps last)
            import geoidx52
            geoidx52.install_geometry(GF)
        cfg65.install_geometry_pre(GF, os.environ.get('SC_CONFIG', 'M0f'))   # Test 65 C / D: before bld62 / bld63
        if C.CONFIGS[os.environ.get('SC_CONFIG', 'M0f')].get('cmp62'):    # Test 62: class-first structure (Test 61 sidecars)
            import bld61
            import bld62
            bld62.STRUCT_ONLY = os.environ.get('SC_HEAD62', '0') == '1'
            bld62.install_geometry(GF)
            if C.CONFIGS[os.environ.get('SC_CONFIG', 'M0f')].get('o63'):   # Test 63: object order
                import bld63
                bld63.install(FS, GF)
                import acc64
                acc64.install(FS)                                     # Test 64: SC_ACCUM (after bld63 wraps finish)
            _attach_sidecars(FS, bld61)
        cfg65.install_geometry(FS, GF, os.environ.get('SC_CONFIG', 'M0f'))   # Test 65 (outermost; no-op for other configs)
        import bld65
        if os.environ.get('SC_PARSE65'):                              # Test 65 B / D: S0P candidates instead of S0C groups
            bld65.attach_stream(FS)
        stream = FS.ShardStream(cfg['spaths'], cfg['rank'], cfg['world'], dev, cfg['seed'], K=cfg['pool'], restore=cfg['restore'])
        gen = torch.Generator(device=dev)
        gen.set_state(cfg['gen_state'])
        prod = FS.StreamProducer(m, table, stream, C.rule_of('M0f'), C.switch_of('M0f'), cfg['batch'], gen, chunked=cfg['chunked'])
        evs = [torch.cuda.Event.from_ipc_handle(dev, h) for h in cfg['event_handles']]
        R = len(evs)
        slots, free = None, list(range(R))
        for s in range(cfg['step0'] + 1, cfg['U'] + 1):
            gst = gen.get_state()
            sst = stream.state()
            _t0 = __import__('time').time()
            bld65.STEP[0] = s                                         # Test 65: the parse seed of this update
            ch = prod.produce()
            if os.environ.get('SC_C59_TIMING'):
                torch.cuda.synchronize()
                with open(os.environ['SC_C59_TIMING'] + f'.{cfg["rank"]}', 'a') as _f:
                    _f.write(f'{s} {__import__("time").time() - _t0:.3f} {__import__("time").time():.1f}\n')
            tens = []
            spec = _flatten(ch, tens)
            layout, nbytes = _layout(tens)
            if slots is None:                         # size the ring from the first real batch (no extra draws)
                cap = int(nbytes * cfg['margin']) + (1 << 20)
                slots = [torch.empty(cap, dtype=torch.uint8, device=dev) for _ in range(R)]
                conn.send(('slots', slots))
            if nbytes > slots[0].numel():
                raise RuntimeError(f'batch of {nbytes} bytes exceeds the slot capacity {slots[0].numel()} (raise SC_PROC_MARGIN)')
            while not free:
                msg = conn.recv()
                if msg is None:
                    return
                free.append(msg)
            k = free.pop(0)
            evs[k].synchronize()                      # the parent's update that read slot k has finished on the GPU
            dst = _views(slots[k], layout)
            torch._foreach_copy_(dst, tens) if tens else None
            torch.cuda.current_stream(dev).synchronize()
            conn.send(('batch', s, k, spec, [(dt, sh, o, nb) for dt, sh, o, nb in layout], gst, sst))
            del ch, tens, dst
        conn.send(('end',))
        while conn.recv() is not None:
            pass
    except EOFError:
        return
    except BaseException:
        try:
            conn.send(('error', traceback.format_exc()))
        except Exception:
            pass


# ------------------------------------------------------------------------------------------------ parent
class ProcPrefetch:
    """fastsc.Prefetch-compatible batch source backed by a builder process (see module docstring)."""

    def __init__(self, *, spaths, rank, world, device, seed, pool, restore, gen_state, batch, chunked, step0, U,
                 path, ring=3, margin=2.0):
        self.dev = torch.device('cuda', device)
        self.evs = [torch.cuda.Event(interprocess=True) for _ in range(ring)]
        cfg = dict(spaths=spaths, rank=rank, world=world, device=device, seed=seed, pool=pool, restore=restore,
                   gen_state=gen_state.cpu(), batch=batch, chunked=chunked, step0=step0, U=U, path=list(path),
                   event_handles=[e.ipc_handle() for e in self.evs], margin=margin)
        ctx = tmp.get_context('spawn')
        self.conn, child_conn = ctx.Pipe()
        self.proc = ctx.Process(target=_child, args=(cfg, child_conn), daemon=False)   # Test 59: the builder owns a worker pool
        self.proc.start()
        child_conn.close()
        self.slots = None
        self.states, self.stream_states = {}, {}
        self.held = None                              # slot read by the current update (returned at the next get())

    def _recv(self):
        msg = self.conn.recv()
        if msg[0] == 'error':
            raise RuntimeError('batch builder process failed:\n' + msg[1])
        return msg

    def get(self):
        cur = torch.cuda.current_stream(self.dev)
        if self.held is not None:                     # the previous update has been launched: free its slot behind it
            self.evs[self.held].record(cur)
            self.conn.send(self.held)
            self.held = None
        msg = self._recv()
        if msg[0] == 'slots':
            self.slots = msg[1]
            msg = self._recv()
        if msg[0] == 'end':
            raise RuntimeError('batch builder process reached the end of the schedule')
        _, s, k, spec, layout, gst, sst = msg
        tens = _views(self.slots[k], layout)
        chunks = _unflatten(spec, tens)
        self.states[s] = gst
        self.stream_states[s] = sst
        for d_ in (self.states, self.stream_states):
            d_.pop(s - 4, None)
        self.held = k
        return s, gst, chunks

    def close(self):
        try:
            self.conn.send(None)
        except Exception:
            pass
        self.proc.join(timeout=10)
        if self.proc.is_alive():
            self.proc.terminate()
            self.proc.join(timeout=5)
