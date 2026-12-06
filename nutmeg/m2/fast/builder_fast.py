"""Builder & prefetch pipeline optimizations for M2 (ProcPrefetchM2).

Tier 1 (100% bitwise exact batches, generator states, and stream states):
  1. Single-pass canonical build (single_canon_build):
     Stock ProcPrefetchM2 runs FS.enc_inputs_mb + GF.geometry on the 1024-row base chunk
     (~164 ms) and then ZM2.canon_build runs FS.enc_inputs_mb + GF.geometry ALL OVER AGAIN
     on concat(bt, canaries) (~148 ms), and IPC-copies BOTH chunks (~312 ms total!).
     We intercept the innermost fastsc.finish inside the child so when SC_ZP_CANON=1,
     enc_inputs_mb + GF.geometry run ONCE on concat(bt, canaries), preserving exact
     rejected-row dropping (nd > 0 rebuilds cleanly) and reconstructing bt zero-copy
     from bC[:n] on the parent (cutting both builder compute and IPC bytes in half!).
  2. Multi-worker deterministic ProcPrefetchM2 (builder_workers >= 2):
     Because ~66% of the single-pass builder (~105 ms of ~155 ms) is single-threaded
     pure Python on CPU (bld62.programs + bld63.row_perms), spawning W=2 (or 3) sibling
     builder processes where worker w skips steps (s - 1) % W != w by advancing only
     stream.draw(B, gen) (<0.3 ms) keeps gen and stream states 100% BITWISE IDENTICAL
     while cutting effective builder wall-time by Wx (155 ms -> ~55-75 ms)!
  3. Optional CUDA_MPS_CLIENT_PRIORITY=1 for builder workers so their tiny kernels do
     not preempt training GEMMs/FlashAttention under MPS.
"""
from __future__ import annotations

import os
import sys
import traceback

import torch
import torch.multiprocessing as tmp


def _reconstruct_parent_chunks(chunks):
    """Expand compact single-canon chunks (where bt=None, geo has row_ok/_dropped) zero-copy."""
    out = []
    for ch in chunks:
        bt, enc, Mb, geo = ch[:4]
        if bt is None and len(ch) > 4 and ch[4] is not None:
            bC, eC, gC, n = ch[4]
            bt = {k: v[:n] for k, v in bC.items()}
            if geo is None:
                geo = dict(row_ok=gC["row_ok"][:n], _dropped=gC["_dropped"])
            else:
                geo = dict(geo, row_ok=gC["row_ok"][:n])
            ch = (bt, enc, Mb, geo) + tuple(ch[4:])
        out.append(ch)
    return out


def _child_m2_fast(cfg, conn):
    """Builder child with single-pass canon_build and optional worker sharding (worker_id / n_workers)."""
    if cfg.get("lowprio"):
        os.environ["CUDA_MPS_CLIENT_PRIORITY"] = "1"
    for p_ in reversed(cfg["path"]):
        if p_ not in sys.path:
            sys.path.insert(0, p_)

    import fastsc as FS
    import procbuild88p as PB

    rows_cpu = cfg.pop("canon_rows")
    single_canon = bool(cfg.pop("single_canon", True))
    worker_id = int(cfg.pop("worker_id", 0))
    n_workers = int(cfg.pop("n_workers", 1))
    box: dict = {}

    # We wrap PB._child's produce() loop via StreamProducer.produce and FS.finish.
    orig_produce = FS.StreamProducer.produce
    orig_fs_finish = FS.finish

    def _init_box(self_prod):
        import json as _json

        import geofast33 as GF
        from zp import m2 as ZM2

        dev = torch.device("cuda", cfg["device"])
        ZM2.builder_numeric().apply()
        box["rows"] = {W: {k: v.to(dev) for k, v in r.items()} for W, r in rows_cpu.items()}
        box["fp"] = ZM2.fingerprint(FS, GF, dev)
        if worker_id == 0:
            print(
                "G4m2 ZPNUM r%d " % cfg["rank"]
                + _json.dumps(
                    dict(
                        process="builder_child_fast",
                        worker=worker_id,
                        n_workers=n_workers,
                        single_canon=single_canon,
                        numeric=ZM2.numeric_settings(dev),
                        fingerprint=box["fp"][0],
                        chain=box["fp"][1],
                    )
                ),
                flush=True,
            )

    def _single_canon_finish(m, table, rows, Mb, rule, switch, trim_natural=False):
        """Drop-in for innermost fastsc.finish that runs enc_inputs_mb + GF.geometry ONCE on canon_rows."""
        import geofast33 as GF
        import t29
        from zp import m2 as ZM2

        dev = rows["slot_mask"].device
        M_orig = rows["slot_mask"].shape[1]
        if trim_natural:
            Mb_eff = int(rows["slot_mask"].sum(1).max())
        else:
            Mb_eff = int(Mb)
        bt_trim = t29.trim(rows, Mb_eff, M_orig)
        bC, eC, gC, n = ZM2.canon_build(FS, GF, m, table, rule, switch, box["rows"], bt_trim, Mb_eff)
        ok_real = gC["row_ok"][:n]
        nd = int((~ok_real).sum())
        if nd:
            keep = ok_real.nonzero().flatten()
            rows_k = {k: v[keep] for k, v in rows.items()}
            if trim_natural:
                Mb_eff = int(rows_k["slot_mask"].sum(1).max())
            bt_trim = t29.trim(rows_k, Mb_eff, M_orig)
            bC, eC, gC, n = ZM2.canon_build(FS, GF, m, table, rule, switch, box["rows"], bt_trim, Mb_eff)
            assert bool(gC["row_ok"][:n].all()), "geometry row_ok changed after dropping rejected rows"
        dropped_t = torch.tensor(nd, dtype=torch.int64, device=dev)
        # Store compact chunk: bt=None (parent slices bC[:n] zero-copy!), enc=None, geo={_dropped}
        gC["_dropped"] = dropped_t
        return (None, None, Mb_eff, dict(_dropped=dropped_t), (bC, eC, gC, n), box["fp"][0])

    # Hook FS.finish at the bottom of the wrapper chain (before bld65/bld63 wrap it)
    if single_canon:
        box["use_single"] = False

        def fast_base_finish(m, table, rows, Mb, rule, switch, trim_natural=False):
            if box.get("use_single"):
                return _single_canon_finish(m, table, rows, Mb, rule, switch, trim_natural=trim_natural)
            return orig_fs_finish(m, table, rows, Mb, rule, switch, trim_natural=trim_natural)

        FS.finish = fast_base_finish

    # Run our own child loop (matching procbuild88p._child verbatim, plus worker step-striding)
    try:
        dev = torch.device("cuda", cfg["device"])
        torch.cuda.set_device(dev)
        import cfg33 as C
        import cfg62
        import cfg63
        import cfg65
        import geofast33 as GF
        import pret31  # noqa: F401
        import pret32  # noqa: F401
        import t29

        cfg62.install(C)
        cfg63.install(C)
        cfg65.install(C)
        # Shared installer (identical to zp.procbuild_m2.child_with_shared_installer + trainzp_m2 K91 hook)
        from contract91 import parse_env as _parse91
        _rec91 = _parse91()
        if _rec91 is not None:
            import geom91
            if not getattr(geom91, "_m2_fast_installed", False):
                geom91.install(_rec91["chart91"]["scales"])
                if "precision91" in _rec91:
                    from night_chart import precision
                    precision.geometry(_rec91["precision91"], partner_width=_rec91.get("partner_width91", "reference"))
                geom91._m2_fast_installed = True

        import bld65

        m, table = t29.build_m(dev)
        from zp import gfchain as ZGF
        ZGF.install_wrappers(FS, GF, C, os.environ.get("SC_CONFIG", "M0f"), child_sidecars=PB._attach_sidecars)
        if os.environ.get("SC_PARSE65"):
            bld65.attach_stream(FS)
        stream = FS.ShardStream(
            cfg["spaths"], cfg["rank"], cfg["world"], dev, cfg["seed"], K=cfg["pool"], restore=cfg["restore"]
        )
        gen = torch.Generator(device=dev)
        gen.set_state(cfg["gen_state"])
        prod = FS.StreamProducer(
            m, table, stream, C.rule_of("M0f"), C.switch_of("M0f"), cfg["batch"], gen, chunked=cfg["chunked"]
        )
        _init_box(prod)

        evs = [torch.cuda.Event.from_ipc_handle(dev, h) for h in cfg["event_handles"]]
        R = len(evs)
        slots, free = None, list(range(R))

        for s in range(cfg["step0"] + 1, cfg["U"] + 1):
            gst = gen.get_state()
            sst = stream.state()
            if n_workers > 1 and ((s - 1) % n_workers != worker_id):
                # Advance gen and stream deterministically without running bld65/bld63/geometry!
                with torch.no_grad():
                    _ = stream.draw(cfg["batch"], gen)
                continue

            bld65.STEP[0] = s
            if single_canon:
                box["use_single"] = True
                try:
                    with torch.no_grad():
                        ch = orig_produce(prod)
                finally:
                    box["use_single"] = False
            else:
                from zp import m2 as ZM2
                with torch.no_grad():
                    out = orig_produce(prod)
                    ch = [
                        tuple(c_)
                        + (
                            ZM2.canon_build(FS, GF, prod.m, prod.table, prod.rule, prod.switch, box["rows"], c_[0], c_[2]),
                            box["fp"][0],
                        )
                        for c_ in out
                    ]

            tens = []
            spec = PB._flatten(ch, tens)
            layout, nbytes = PB._layout(tens)
            if slots is None:
                cap = int(nbytes * cfg["margin"]) + (1 << 20)
                slots = [torch.empty(cap, dtype=torch.uint8, device=dev) for _ in range(R)]
                conn.send(("slots", slots))
            if nbytes > slots[0].numel():
                raise RuntimeError(
                    f"batch of {nbytes} bytes exceeds slot capacity {slots[0].numel()} (raise SC_PROC_MARGIN)"
                )
            while not free:
                msg = conn.recv()
                if msg is None:
                    return
                free.append(msg)
            k = free.pop(0)
            evs[k].synchronize()
            dst = PB._views(slots[k], layout)
            if tens:
                torch._foreach_copy_(dst, tens)
            torch.cuda.current_stream(dev).synchronize()
            conn.send(("batch", s, k, spec, [(dt, sh, o, nb) for dt, sh, o, nb in layout], gst, sst))
            del ch, tens, dst

        conn.send(("end",))
        while conn.recv() is not None:
            pass
    except EOFError:
        return
    except BaseException:
        try:
            conn.send(("error", traceback.format_exc()))
        except Exception:
            pass


class FastProcPrefetchM2:
    """Drop-in replacement for zp.procbuild_m2.ProcPrefetchM2 with single-pass canon & multi-worker pool.

    Preserves the exact ProcPrefetch interface:
      .get() -> (step, gen_state, chunks)
      .states[step], .stream_states[step]
      .close()
    All worker processes are cleanly shut down on close() or atexit.
    """

    def __init__(
        self,
        *,
        canon_rows,
        spaths,
        rank,
        world,
        device,
        seed,
        pool,
        restore,
        gen_state,
        batch,
        chunked,
        step0,
        U,
        path,
        ring=3,
        margin=2.0,
        single_canon=True,
        n_workers=2,
        lowprio=True,
    ):
        import atexit

        import procbuild88p as PB

        self._PB = PB
        self.dev = torch.device("cuda", device)
        self.n_workers = max(1, int(n_workers))
        self.single_canon = bool(single_canon)
        self.next_step = int(step0) + 1
        self.states = {}
        self.stream_states = {}

        # Per-worker ring slots (2 slots per worker is ample when W >= 2, 3 when W == 1)
        per_ring = ring if self.n_workers == 1 else max(2, min(ring, 2))
        ctx = tmp.get_context("spawn")
        self.workers = []
        gen_cpu = gen_state.cpu()
        for wid in range(self.n_workers):
            evs = [torch.cuda.Event(interprocess=True) for _ in range(per_ring)]
            cfg = dict(
                spaths=spaths,
                rank=rank,
                world=world,
                device=device,
                seed=seed,
                pool=pool,
                restore=restore,
                gen_state=gen_cpu,
                batch=batch,
                chunked=chunked,
                step0=step0,
                U=U,
                path=list(path),
                event_handles=[e.ipc_handle() for e in evs],
                margin=margin,
                canon_rows=canon_rows,
                single_canon=self.single_canon,
                worker_id=wid,
                n_workers=self.n_workers,
                lowprio=lowprio,
            )
            p_conn, c_conn = ctx.Pipe()
            proc = ctx.Process(target=_child_m2_fast, args=(cfg, c_conn), daemon=True)
            proc.start()
            c_conn.close()
            self.workers.append(dict(proc=proc, conn=p_conn, evs=evs, slots=None, held=None))
        self._closed = False
        atexit.register(self.close)

    def _recv(self, w):
        msg = w["conn"].recv()
        if msg[0] == "error":
            raise RuntimeError("fast batch builder process failed:\n" + msg[1])
        return msg

    def get(self):
        wid = (self.next_step - 1) % self.n_workers
        w = self.workers[wid]
        cur = torch.cuda.current_stream(self.dev)
        if w["held"] is not None:
            w["evs"][w["held"]].record(cur)
            w["conn"].send(w["held"])
            w["held"] = None
        msg = self._recv(w)
        if msg[0] == "slots":
            w["slots"] = msg[1]
            msg = self._recv(w)
        assert msg[0] == "batch", msg[0]
        _, s, k, spec, layout, gst, sst = msg
        assert s == self.next_step, (s, self.next_step, wid)
        self.next_step += 1
        w["held"] = k
        views = self._PB._views(w["slots"][k], layout)
        chunks = self._PB._unflatten(spec, views)
        if self.single_canon:
            chunks = _reconstruct_parent_chunks(chunks)
        self.states[s] = gst
        self.stream_states[s] = sst
        self.states.pop(s - 4, None)
        self.stream_states.pop(s - 4, None)
        return s, gst, chunks

    def close(self):
        if self._closed:
            return
        self._closed = True
        for w in self.workers:
            try:
                if w["held"] is not None:
                    w["evs"][w["held"]].record(torch.cuda.current_stream(self.dev))
                    w["conn"].send(w["held"])
                    w["held"] = None
                w["conn"].send(None)
            except Exception:
                pass
        for w in self.workers:
            try:
                w["proc"].join(timeout=10)
                if w["proc"].is_alive():
                    w["proc"].terminate()
                    w["proc"].join(timeout=5)
            except Exception:
                pass
            try:
                w["conn"].close()
            except Exception:
                pass


def install_fast_builder(cfg, *, single_canon_override: bool | None = None):
    """Replace zp.procbuild_m2.ProcPrefetchM2 with FastProcPrefetchM2 per M2FastConfig."""
    from zp import procbuild_m2 as PBM2

    if getattr(PBM2, "_m2_fast_installed", False):
        return
    PBM2._orig_ProcPrefetchM2 = PBM2.ProcPrefetchM2
    single_canon = bool(cfg.single_canon_build) if single_canon_override is None else bool(single_canon_override)
    n_workers = int(cfg.builder_workers)
    lowprio = bool(cfg.builder_lowprio)

    def _factory(**kwargs):
        return FastProcPrefetchM2(
            single_canon=single_canon,
            n_workers=n_workers,
            lowprio=lowprio,
            **kwargs,
        )

    PBM2.ProcPrefetchM2 = _factory
    PBM2._m2_fast_installed = True
