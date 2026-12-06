"""Scaling-test training mechanics (test46_scaling_speed, 2 Nov 2026).

Same model and likelihood as M0f (test33_speed sources); faster mechanics:
  * length-chunked batches: one update draws B rows (half enriched, half plain, as train33), sorts them by particle count
    and evaluates them in a few chunks, each padded only to its own length edge (default edges 4, 6, 9, 14, 21, 33 slots).
    The update's gradient is the sum over chunks of the full-batch mean loss, i.e. the same gradient as one merged forward
    up to floating-point summation order. Padding to a fixed edge (not the chunk's own max) keeps the set of shapes small.
  * a prefetch thread builds the next update's chunks (index draw, encoder inputs, float64 geometry) on a side stream.
  * data parallel over ranks (torch.distributed): each rank draws its own rows from its own seeded generator, the loss is
    normalised by the GLOBAL batch, and one flat gradient all-reduce (sum) runs per update before clipping. Parameters that
    received no gradient on any rank keep grad = None (Adam skips them exactly as in the single-GPU trainer).
"""
from __future__ import annotations

import os
import queue
import sys
import threading

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
_CT = os.path.dirname(HERE)
T33 = os.environ.get('SC_T33', os.path.join(_CT, 'test33_speed'))
CF = os.environ.get('SC_CF', os.path.join(_CT, 'compile_fix_c2f'))
for p_ in (CF, T33):
    if p_ not in sys.path:
        sys.path.insert(0, p_)

import t29  # noqa: E402
import geofast33 as GF  # noqa: E402

def patch_c2f_small():
    """Work-around for an inductor bug (torch 2.13): a C2F head called on exactly ONE entry is compiled as a size-1
    specialised graph that passes a CPU scalar tensor to a CUDA Triton kernel ("CUDA driver error: invalid argument").
    Calls with fewer than 2 entries run the same method eagerly (torch.compiler.disable); larger calls are unchanged.
    Numerically exact (same function). Idempotent."""
    import c2f30
    H = c2f30.C2FHead
    if getattr(H, '_sc_small_patch', False):
        return
    orig = H.log_prob_xi
    eager = torch.compiler.disable(orig)

    def log_prob_xi(self, g, xi, xlo, xhi):
        if xi.shape[0] < 2:
            return eager(self, g, xi, xlo, xhi)
        return orig(self, g, xi, xlo, xhi)
    H.log_prob_xi = log_prob_xi
    H._sc_small_patch = True


def configure_compile():
    """compile_fix_c2f's cache settings + two robustness settings for long compiled runs (torch 2.13):
      * specialize_float = True: Python floats are baked as constants instead of becoming 0-d CPU tensor graph inputs. With
        float inputs, a graph specialised to a size-1 tensor copies them into CPU buffers and passes those to a CUDA Triton
        kernel ("CUDA driver error: invalid argument"; seen in qfeat and C2FHead.log_prob_xi on small chunks). Callers must
        pass per-update floats (the aux weight) as device tensors (aux_arg) or every new value recompiles.
      * recompile limit 64 (default 8), so no frame silently falls back to eager after the warm-up shapes."""
    import compilefix
    import torch._dynamo.config as dc
    compilefix.configure()
    dc.specialize_float = True
    for name in ('recompile_limit', 'cache_size_limit'):
        if hasattr(dc, name):
            setattr(dc, name, 64)
    if hasattr(dc, 'accumulated_recompile_limit'):
        dc.accumulated_recompile_limit = max(dc.accumulated_recompile_limit, 1024)
    patch_c2f_small()


def aux_arg(lam, dev):
    """The aux weight for model.nll: exactly 0.0 (a constant) once the warm-up ends, else a 0-d float64 device tensor."""
    return 0.0 if lam == 0 else torch.full((), float(lam), dtype=torch.float64, device=dev)


EDGES = tuple(int(x) for x in os.environ.get('SC_EDGES', '4,6,9,14,21,33').split(','))


@torch.no_grad()
def enc_inputs_mb(m, table, bt, Mb):
    """t29.enc_inputs on already-gathered rows bt, trimmed to a GIVEN slot count Mb (>= the rows' own max)."""
    M = bt['slot_mask'].shape[1]
    init = {k: bt[k] for k in t29.INIT_KEYS}
    init['projectile_index'] = init['projectile_index'].long()
    init['initial_species_id'] = init['initial_species_id'].long()
    memory, memory_mask, _ = m._context(init)
    classes = bt['classes'][:, :Mb].long()
    fixed = bt['fixed_mass'][:, :Mb].float()
    variable = bt['variable'][:, :Mb]
    identity = table[classes] + m.support_projection(torch.stack((torch.log1p(fixed), variable.to(fixed)), -1).to(table))
    enc = (identity, bt['modes'][:, :Mb].long(), bt['slot_mask'][:, :Mb], memory, memory_mask, bt['scalars'].float())
    return t29.trim(bt, Mb, M), enc, Mb


def finish(m, table, rows, Mb, rule, switch, trim_natural=False):
    """Encoder inputs + teacher-forcing geometry for rows; rows the geometry rejects (row_ok False, e.g. a first emission
    exactly on the beam axis, where the polar chart is singular) are DROPPED before the likelihood ever sees them. Masking
    them in the loss is not enough: their -inf chart values make NaN gradients through masked log-sum-exps. Returns
    (bt, enc, Mb, geo) with geo['_dropped'] = number of rows removed (0-d int64)."""
    if trim_natural:
        bt, enc, Mb = t29.enc_inputs(m, table, rows, torch.arange(len(rows['slot_mask']), device=rows['slot_mask'].device))
    else:
        bt, enc, Mb = enc_inputs_mb(m, table, rows, Mb)
    geo = GF.geometry(bt, Mb, rule, switch=switch)
    ok = geo['row_ok']
    nd = int((~ok).sum())                         # host sync, in the producer thread
    if nd:
        keep = ok.nonzero().flatten()
        rows = {k: v[keep] for k, v in rows.items()}
        if trim_natural:
            bt, enc, Mb = t29.enc_inputs(m, table, rows, torch.arange(len(keep), device=keep.device))
        else:
            bt, enc, Mb = enc_inputs_mb(m, table, rows, Mb)
        geo = GF.geometry(bt, Mb, rule, switch=switch)
        assert bool(geo['row_ok'].all()), 'geometry row_ok changed after dropping rejected rows'
    geo['_dropped'] = torch.tensor(nd, dtype=torch.int64, device=ok.device)
    return bt, enc, Mb, geo


class Producer:
    """Draws one update's rows and returns its chunks [(bt, enc, Mb, geo), ...] (ascending length)."""

    def __init__(self, m, table, enr, pla, rule, switch, batch, gen, edges=EDGES, chunked=True):
        self.m, self.table, self.enr, self.pla, self.rule, self.switch = m, table, enr, pla, rule, switch
        self.batch, self.gen, self.edges, self.chunked = batch, gen, tuple(edges), chunked
        self.dev = pla['p'].device
        self.keys = [k for k in pla if torch.is_tensor(pla[k])]
        self.n_enr = enr['slot_mask'].sum(1).to(torch.int32)
        self.n_pla = pla['slot_mask'].sum(1).to(torch.int32)
        self.edges_t = torch.tensor(self.edges, device=self.dev, dtype=torch.int32)
        M = pla['slot_mask'].shape[1]
        assert self.edges[-1] >= M or not chunked, f'last edge {self.edges[-1]} < table slot capacity {M}'

    @torch.no_grad()
    def draw(self):
        h = self.batch // 2
        ie = torch.randint(0, len(self.enr['p']), (h,), generator=self.gen, device=self.dev)
        ip = torch.randint(0, len(self.pla['p']), (self.batch - h,), generator=self.gen, device=self.dev)
        return ie, ip

    @torch.no_grad()
    def build(self, ie, ip):
        cat = {k: torch.cat((self.enr[k][ie], self.pla[k][ip])) for k in self.keys}
        if not self.chunked:
            return [finish(self.m, self.table, cat, None, self.rule, self.switch, trim_natural=True)]
        n = torch.cat((self.n_enr[ie], self.n_pla[ip]))
        order = torch.argsort(n, stable=True)
        b = torch.bucketize(n[order], self.edges_t)                 # n <= edges[b]
        counts = torch.bincount(b, minlength=len(self.edges)).tolist()   # one host sync (producer thread)
        out, s = [], 0
        for k, c in enumerate(counts):
            if c == 0:
                continue
            idx = order[s:s + c]; s += c
            rows = {kk: v[idx] for kk, v in cat.items()}
            out.append(finish(self.m, self.table, rows, min(self.edges[k], rows['slot_mask'].shape[1]), self.rule, self.switch))
        return out

    def produce(self):
        return self.build(*self.draw())


def _tensors(x, out):
    if torch.is_tensor(x):
        out.append(x)
    elif isinstance(x, dict):
        for v in x.values():
            _tensors(v, out)
    elif isinstance(x, (tuple, list)):
        for v in x:
            _tensors(v, out)
    return out


class Prefetch:
    """Producer thread on its own CUDA stream; items = (step, generator state BEFORE the step's draw, chunks)."""

    def __init__(self, producer, step0, U, depth=2):
        self.p, self.q, self.U = producer, queue.Queue(maxsize=depth), U
        self.stop_ev, self.err = threading.Event(), None
        self.states = {}                     # step -> generator state before that step's draw (exact resume)
        self.stream = torch.cuda.Stream(device=producer.dev)
        self.th = threading.Thread(target=self._run, args=(step0,), daemon=True)
        self.th.start()

    def _run(self, step0):
        try:
            with torch.no_grad(), torch.cuda.stream(self.stream):
                for s in range(step0 + 1, self.U + 1):
                    st = self.p.gen.get_state()
                    self.states[s] = st
                    self.states.pop(s - 4, None)
                    ch = self.p.produce()
                    ev = torch.cuda.Event(); ev.record(self.stream)
                    while not self.stop_ev.is_set():
                        try:
                            self.q.put((s, st, ch, ev), timeout=0.1); break
                        except queue.Full:
                            pass
                    if self.stop_ev.is_set():
                        return
        except BaseException as e:      # surfaced in the main thread
            self.err = e
            self.q.put(None)

    def get(self):
        it = self.q.get()
        if it is None:
            raise RuntimeError('prefetch thread failed') from self.err
        s, st, ch, ev = it
        cur = torch.cuda.current_stream(self.p.dev)
        cur.wait_event(ev)
        for t in _tensors(ch, []):
            if t.is_cuda:
                t.record_stream(cur)
        return s, st, ch

    def close(self):
        self.stop_ev.set()
        while self.th.is_alive():
            try:
                while True:
                    self.q.get_nowait()
            except queue.Empty:
                pass
            self.th.join(timeout=0.05)


class GradSync:
    """One flat SUM all-reduce of the gradients per update (no-op for world size 1). A parameter keeps grad = None only if
    no rank produced a gradient for it. Also records (|g_rank|^2, |g_global|^2) of the loss gradient (loss normalised by the
    global batch) for the gradient-noise-scale estimate (noise_scale())."""

    def __init__(self, params, world):
        self.params, self.world = list(params), world
        self.sizes = [p.numel() for p in self.params]
        dev = self.params[0].device
        self.flat = torch.zeros(sum(self.sizes), device=dev, dtype=torch.float32)
        self.has = torch.zeros(len(self.params), device=dev, dtype=torch.int32)
        self.noise = None

    def __call__(self):
        if self.world == 1:
            return
        import torch.distributed as dist
        o = 0
        hs = []
        for p, n in zip(self.params, self.sizes):
            g = p.grad
            if g is None:
                self.flat[o:o + n].zero_(); hs.append(0)
            else:
                self.flat[o:o + n].copy_(g.reshape(-1)); hs.append(1)
            o += n
        self.has.copy_(torch.tensor(hs, dtype=torch.int32), non_blocking=False)
        sl = self.flat.double().pow(2).sum()                 # |this rank's share of the summed gradient|^2
        dist.all_reduce(self.flat)
        sB = self.flat.double().pow(2).sum()                 # |global batch gradient|^2
        self.noise = torch.stack((sl, sB))                   # read by the trainer (gradient noise scale, McCandlish et al.)
        dist.all_reduce(self.has)
        has = self.has.tolist()
        o = 0
        for p, n, h in zip(self.params, self.sizes, has):
            if h:
                v = self.flat[o:o + n].view_as(p)
                if p.grad is None:
                    p.grad = v.clone()
                else:
                    p.grad.copy_(v)
            else:
                p.grad = None
            o += n


def noise_scale(sum_l, sum_B, n, B, world):
    """Simple gradient noise scale B_simple = tr(Sigma) / |G|^2 (McCandlish et al. 2018, appendix A) from n updates.
    sum_l = sum over updates of the MEAN over ranks of |g_rank|^2 and sum_B = sum of |g_global|^2, where g_rank is a rank's
    share of the gradient of (sum of row losses) / B. Per-rank mean-gradient estimate = (world) * g_rank (batch b = B/world)."""
    if n == 0 or world < 2:
        return None
    b = B / world
    gl2 = (world ** 2) * sum_l / n          # E|g_b|^2
    gB2 = sum_B / n                         # E|g_B|^2
    G2 = (B * gB2 - b * gl2) / (B - b)
    trS = (gl2 - gB2) / (1.0 / b - 1.0 / B)
    return dict(G2=G2, trSigma=trS, B_simple=(trS / G2) if G2 > 0 else float('inf'))


# ================================================================================================ ragged shards (big tables)
SLOT_KEYS = ('classes', 'modes', 'fixed_mass', 'fixed_mass64', 'mass_lower', 'reference', 'variable', 'p')


class RaggedTable:
    """One shard of the compact AR table on a device: per-slot fields stored flat for the event's own particles only
    (row r owns slots off[r] .. off[r] + n[r]); per-row fields as [N, ...]. gather(idx) returns the train33 padded table
    format ([B, M, ...] per-slot fields, slot_mask, zero padding) for the rows idx."""

    def __init__(self, d, dev, M=33, props=None):
        self.M, self.dev = M, dev
        self.n = d['n'].to(dev).long()
        self.off = d['off'].to(dev)
        self.slot = {k: d[k].to(dev) for k in SLOT_KEYS}
        skip = ('n', 'off', 'meta', 'props_ids', 'props')
        self.row = {k: v.to(dev) for k, v in d.items() if k not in SLOT_KEYS and k not in skip and torch.is_tensor(v)}
        if props is None and 'props_ids' in d:          # per-species initial-particle properties (shard-level table)
            ids = d['props_ids'].long()
            props = torch.zeros(int(ids.max()) + 1, d['props'].shape[-1], dtype=d['props'].dtype)
            props[ids] = d['props']
            props = props.to(dev)
        self.props = props

    def __len__(self):
        return len(self.n)

    def gather(self, idx):
        n = self.n[idx]
        ar = torch.arange(self.M, device=self.dev)
        valid = ar[None] < n[:, None]
        pos = torch.where(valid, self.off[idx][:, None] + ar[None], torch.zeros_like(valid, dtype=torch.long))
        out = {k: v[idx] for k, v in self.row.items()}
        for k, v in self.slot.items():
            g = v[pos]
            mask = valid.view(valid.shape + (1,) * (g.dim() - 2))
            out[k] = torch.where(mask, g, torch.zeros((), dtype=g.dtype, device=self.dev))
        out['slot_mask'] = valid
        if 'initial_properties' not in out and self.props is not None:
            out['initial_properties'] = self.props[out['initial_species_id'].long()]
        return out


class ShardStream:
    """Uniform sampling from a rotating pool of K ragged shards resident on the device (one rank's view of a big table).
    Shard order: a seeded permutation of this rank's shards (shards r, r + world, ...). Every swap_rows drawn rows the oldest
    resident shard is replaced by the next one, loaded from disk by a background thread. Rows are drawn uniformly over the
    union of resident shards (shard chosen with probability proportional to its size)."""

    def __init__(self, paths, rank, world, dev, seed, K=8, swap_rows=None, props=None, restore=None):
        import random
        paths = sorted(paths)
        # each rank owns shards r, r + world, ...; a subset smaller than the world is shared by every rank (own RNG streams)
        mine = [p for i, p in enumerate(paths) if i % world == rank] if len(paths) >= world else paths[:]
        K = max(1, min(K, len(mine)))
        rng = random.Random(seed * 1000 + rank)
        self.order = mine[:]; rng.shuffle(self.order)
        self.dev, self.K, self.props = dev, K, props
        self.pos = 0
        if restore is not None:                                # exact pool / order position from a resume file
            self.pos = restore['pos']
            self.pool = [self._load(p_) for p_ in restore['pool']]
        else:
            self.pool = [self._load(self._next()) for _ in range(K)]
        self.swap_rows = swap_rows or len(self.pool[0])        # default: one shard's worth of rows between swaps
        self.drawn = restore['drawn'] if restore is not None else 0
        self.pending = None
        if len(self.order) <= K:                               # the whole subset is resident: never swap
            self.swap_rows = float('inf')
        else:
            self._prefetch()

    def _next(self):
        p = self.order[self.pos % len(self.order)]; self.pos += 1
        return p

    def _load(self, path):
        t = RaggedTable(torch.load(path, map_location='cpu', weights_only=False), self.dev, props=self.props)
        t.path = path
        return t

    def _prefetch(self):
        import threading
        path = self._next()
        box = {'path': path}

        def run():
            box['d'] = torch.load(path, map_location='cpu', weights_only=False)
        th = threading.Thread(target=run, daemon=True); th.start()
        self.pending = (th, box)

    def _swap(self):
        th, box = self.pending
        th.join()
        self.pool.pop(0)
        t = RaggedTable(box['d'], self.dev, props=self.props)
        t.path = box['path']
        self.pool.append(t)
        self._prefetch()

    def __len__(self):
        return sum(len(t) for t in self.pool)

    def state(self):
        """Resume state: resident shard paths, the order position of the next shard to load (a pending prefetch is
        re-loaded on restore) and the rows drawn since the last swap."""
        return dict(pool=[t.path for t in self.pool], pos=self.pos - (1 if self.pending is not None else 0), drawn=self.drawn)

    def draw(self, h, gen):
        if self.drawn >= self.swap_rows:
            self._swap(); self.drawn = 0
        sizes = torch.tensor([len(t) for t in self.pool], device=self.dev, dtype=torch.float64)
        u = torch.rand(h, generator=gen, device=self.dev, dtype=torch.float64) * sizes.sum()
        cs = sizes.cumsum(0)
        which = torch.searchsorted(cs, u, right=True).clamp_max(len(self.pool) - 1)
        local = (u - torch.cat((torch.zeros(1, device=self.dev, dtype=torch.float64), cs[:-1]))[which]).long()
        counts = torch.bincount(which, minlength=len(self.pool)).tolist()
        order = torch.argsort(which, stable=True)
        parts, s = [], 0
        for k, c in enumerate(counts):
            if c:
                ii = order[s:s + c]; s += c
                parts.append(self.pool[k].gather(local[ii].clamp_max(len(self.pool[k]) - 1)))
        self.drawn += h
        return {k: torch.cat([p_[k] for p_ in parts]) for k in parts[0]}


class StreamProducer(Producer):
    """Producer over a big ragged table (ShardStream): each update draws `batch` i.i.d. rows from the resident shard pool
    (no enriched / plain split), then the same merged or length-chunked path as Producer."""

    def __init__(self, m, table, stream, rule, switch, batch, gen, edges=EDGES, chunked=True):
        self.m, self.table, self.stream, self.rule, self.switch = m, table, stream, rule, switch
        self.batch, self.gen, self.edges, self.chunked = batch, gen, tuple(edges), chunked
        self.dev = stream.dev
        self.edges_t = torch.tensor(self.edges, device=self.dev, dtype=torch.int32)

    @torch.no_grad()
    def produce(self):
        rows = self.stream.draw(self.batch, self.gen)
        e0 = float(rows['initial_p4'][:, 0, 0].max())        # actual-row support check, every update (producer thread)
        if not e0 < 9.0:
            raise RuntimeError(f'streamed row with projectile energy {e0} GeV >= 9: the 9-10 GeV exclusion is violated')
        if not self.chunked:
            return [finish(self.m, self.table, rows, None, self.rule, self.switch, trim_natural=True)]
        n = rows['slot_mask'].sum(1).to(torch.int32)
        order = torch.argsort(n, stable=True)
        b = torch.bucketize(n[order], self.edges_t)
        counts = torch.bincount(b, minlength=len(self.edges)).tolist()
        out, s = [], 0
        for k, c in enumerate(counts):
            if c == 0:
                continue
            idx = order[s:s + c]; s += c
            r = {kk: v[idx] for kk, v in rows.items()}
            out.append(finish(self.m, self.table, r, min(self.edges[k], r['slot_mask'].shape[1]), self.rule, self.switch))
        return out
