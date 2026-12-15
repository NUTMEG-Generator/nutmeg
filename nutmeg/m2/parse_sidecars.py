"""Slot-cap-aware S0C (parse61) & S0P (s0p) sidecar parser wrapper for ``nutmeg.m2``.

CLI:
    python -m nutmeg.m2.parse_sidecars --slot-cap {33,64,120} <parser_inputs_dir> <parse_out_dir> <workers>
    python -m nutmeg.m2.parse_sidecars --proxy <out_dir>

All Numba 128-bit candidate/enumeration/signature kernels live in
``nutmeg.m2.data.sidecar_kernels`` and are re-exported here for backward compatibility.
"""
from __future__ import annotations

import argparse
import glob
import os
import shutil
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .channels import build_unified_open_catalog
from .config import resolve_work_dir
from .data.sidecar_kernels import (
    EXACT_MAX,
    H0,
    K1,
    KF,
    LOGR,
    M64,
    MAXITEM,
    MAXOBJ,
    MAXP,
    NCC,
    NEXACT,
    NMC,
    NODE_CAP,
    Q1,
    QMAX,
    RREL,
    T,
    cand_range128,
    enum_rows128,
    row_enum128,
    signatures128,
    warmup_cap120_kernels,
)
from .slot_cap import (
    DEFAULT_SLOT_CAP,
    SUPPORTED_SLOT_CAPS,
    install_k_data_slot_cap,
    uses_mask128,
    validate_slot_cap,
)


def _runs_root() -> Path:
    """Resolve the work-directory ``runs/`` root (never leaves shell syntax unexpanded)."""
    return resolve_work_dir() / "runs"


def link_all(src: str | Path, dst: str | Path, skip_prefix: str = "train__") -> None:
    """Symlink non-training ``.npz`` sidecars from ``src`` into ``dst`` (idempotent)."""
    src_p = Path(src)
    dst_p = Path(dst)
    dst_p.mkdir(parents=True, exist_ok=True)
    if not src_p.is_dir():
        return
    for entry in os.listdir(src_p):
        if not entry.startswith(skip_prefix) and entry.endswith(".npz"):
            target = dst_p / entry
            if not target.exists():
                os.symlink(src_p / entry, target)


def write_proxy_class_table(out_dir: str | Path) -> Path:
    """Save the unified open-catalog ``proxy_class`` tensor to ``out_dir/proxy_class.pt``."""
    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    proxy = torch.as_tensor(build_unified_open_catalog()["proxy_class"], dtype=torch.long)
    dst = out_p / "proxy_class.pt"
    torch.save(proxy, dst)
    return dst


def proxy_tables(mixed: str | Path, out: str | Path) -> tuple[str, int]:
    """Map open-catalog class indices (>= 277) to stock proxy nuclei for frozen S0C/S0P parsers."""
    mixed_str = str(mixed)
    out_p = Path(out)
    paths = sorted(glob.glob(os.path.join(mixed_str, "ar_*.pt")))
    need: list[str] = []
    for p in paths:
        d = torch.load(p, map_location="cpu", weights_only=False)
        if int(d["classes"].max()) >= 277:
            need.append(p)
    if not need:
        return mixed_str, 0
    pc = out_p / "proxy_class.pt"
    if pc.is_file():
        proxy = torch.load(pc, map_location="cpu", weights_only=True).long()
    else:
        proxy = torch.as_tensor(build_unified_open_catalog()["proxy_class"], dtype=torch.long)
    pdir = out_p / "_proxy_tables"
    pdir.mkdir(parents=True, exist_ok=True)
    for p in paths:
        q = pdir / os.path.basename(p)
        if q.exists():
            continue
        if p in need:
            d = torch.load(p, map_location="cpu", weights_only=False)
            c = d["classes"].long()
            d["classes"] = proxy[c].to(d["classes"].dtype)
            torch.save(d, q)
        else:
            os.symlink(p, q)
    return str(pdir), len(need)


def _init_parse_worker(slot_cap: int) -> None:
    """Install ``slot_cap`` guard inside every worker process (fork or spawn)."""
    install_k_data_slot_cap(validate_slot_cap(slot_cap))


def _chained_worker_init(slot_cap: int, orig_init: Callable, orig_args: tuple) -> None:
    _init_parse_worker(slot_cap)
    orig_init(*orig_args)


def _wrap_pool_context(mp_mod: Any, slot_cap: int):
    """Wrap ``mp.get_context`` so every ``Pool`` runs ``_init_parse_worker(slot_cap)``."""
    orig_get_context = mp_mod.get_context

    def _patched_get_context(method: str | None = None):
        ctx = orig_get_context(method)

        class _CtxProxy:
            def __getattr__(self, name: str):
                return getattr(ctx, name)

            def Pool(self, processes=None, initializer=None, initargs=(), **kwargs):
                if initializer is None:
                    return ctx.Pool(
                        processes=processes,
                        initializer=_init_parse_worker,
                        initargs=(int(slot_cap),),
                        **kwargs,
                    )
                return ctx.Pool(
                    processes=processes,
                    initializer=_chained_worker_init,
                    initargs=(int(slot_cap), initializer, tuple(initargs)),
                    **kwargs,
                )

        return _CtxProxy()

    return orig_get_context, _patched_get_context


def _wrap_k_prep_slot_guard(orig_prep: Callable, max_slots: int, *, mask_hi64: bool) -> Callable:
    """Guard ``t61core.prep`` against exceeding ``max_slots`` and optionally mask ``local >= 64``."""

    def _guarded_prep(d: dict[str, Any], *args: Any, **kwargs: Any):
        enc = orig_prep(d, *args, **kwargs)
        off = np.asarray(d["off"], dtype=np.int64)
        nrow = np.diff(off)
        if nrow.size > 0 and int(nrow.max()) > max_slots:
            raise ValueError(
                f"Parser input row has {int(nrow.max())} slots, exceeding slot_cap guard max_slots={max_slots}"
            )
        if mask_hi64 and len(d["p"]) > 0:
            local = np.arange(len(d["p"]), dtype=np.int64) - np.repeat(off[:-1], nrow)
            hi64 = local >= 64
            if bool(hi64.any()):
                enc = dict(enc)
                enc["elig"] = np.asarray(enc["elig"], dtype=np.bool_) & ~hi64
        return enc

    return _guarded_prep


def patch_prod61_for_slot_cap(prod61_mod: Any, slot_cap: int) -> None:
    """Install ``slot_cap`` guards on an imported ``prod61`` module before ``prod61.main()``."""
    cap = validate_slot_cap(slot_cap)
    install_k_data_slot_cap(cap)
    if cap == DEFAULT_SLOT_CAP:
        return
    if uses_mask128(cap):
        prod61_mod.K.prep = _wrap_k_prep_slot_guard(prod61_mod.K.prep, max_slots=128, mask_hi64=True)
    else:
        prod61_mod.K.prep = _wrap_k_prep_slot_guard(prod61_mod.K.prep, max_slots=64, mask_hi64=False)


def _sum_by(k: np.ndarray, w: np.ndarray):
    if len(k) == 0:
        return [], []
    u, inv = np.unique(k, return_inverse=True)
    return u.tolist(), np.bincount(inv, weights=w).tolist()


def _prod65_job_cap120(args: tuple[str, str, str]) -> dict[str, Any]:
    """Top-level picklable 128-bit ``prod65._job`` replacement emitting ``c_mask`` + ``c_mask_hi``."""
    import prod65  # type: ignore[import-not-found]

    kind, path, outdir = args
    t0 = time.time()
    d, padded = prod65.load_source(kind, path)
    tl = time.time() - t0
    n_rows = len(d["off"]) - 1
    e0 = d["E0"]
    rec: dict[str, Any] = dict(
        kind=kind,
        source=path,
        rows=int(n_rows),
        slots=int(len(d["p"])),
        E0_max=float(e0.max()) if len(e0) else 0.0,
        rows_9_10=int(((e0 >= 9) & (e0 < 10)).sum()),
        s0p128=True,
        slot_cap=120,
    )
    enc = prod65.K.prep(d, seed=0)
    off = np.asarray(d["off"], dtype=np.int64)
    nrow = np.diff(off)
    if nrow.size > 0 and int(nrow.max()) > 128:
        raise ValueError(f"S0P128: row has {int(nrow.max())} > 128 slots in {path}")
    rec["rows_gt64"] = int((nrow > 64).sum())

    g_cfg = prod65.G
    tab = g_cfg["tab"]
    t1 = time.time()
    cap_buf = max(2 * n_rows, 4096) + MAXITEM
    while True:
        cc_arr = np.zeros((n_rows, NCC), np.int64)
        c_int = np.zeros((cap_buf, 3), np.int64)
        c_mask = np.zeros(cap_buf, np.uint64)
        c_mask_h = np.zeros(cap_buf, np.uint64)
        c_f = np.zeros((cap_buf, 5), np.float64)
        c_inn = np.zeros((cap_buf, 3), np.int64)
        nc = cand_range128(
            0, n_rows, enc["p"], enc["code"], enc["msl"], enc["off"], enc["elig"],
            tab["row2"], tab["row3"], tab["bump_of"], tab["ptab"],
            g_cfg["pline"], g_cfg["on"], tab["b_tok"], g_cfg["row_qhi"],
            g_cfg["seedmax"], g_cfg["pmin"], g_cfg["pobj"], g_cfg["use_pi"],
            cc_arr, c_int, c_mask, c_mask_h, c_f, c_inn,
        )
        if nc >= 0:
            break
        cap_buf *= 2
    tc = time.time() - t1
    c_int, c_mask, c_mask_h, c_f, c_inn = c_int[:nc], c_mask[:nc], c_mask_h[:nc], c_f[:nc], c_inn[:nc]
    c_row = c_int[:, 0]
    c_ptr = np.searchsorted(c_row, np.arange(n_rows + 1)).astype(np.int64)
    t2 = time.time()
    qtop = np.zeros(nc, np.float64)
    qin = np.zeros(nc, np.float64)
    h_arr = np.zeros(n_rows, np.float64)
    h_ex = np.zeros(n_rows, np.int8)
    cnt = np.zeros(NCC, np.int64)
    enum_rows128(
        n_rows, c_ptr, c_mask, c_mask_h, c_int[:, 1].copy(), c_inn,
        c_f[:, 2].copy(), c_f[:, 3].copy(), qtop, qin, h_arr, h_ex, cnt,
    )
    te = time.time() - t2
    t3 = time.time()
    sig, sigtab = signatures128(c_row, c_mask, c_inn, c_ptr, enc["code"], off, c_mask_hi=c_mask_h)
    c_s0c = np.zeros(nc, np.int8)
    c_s0conly = np.zeros(nc, np.int8)
    vclass = np.full(nc, -1, np.int16)
    if g_cfg.get("voc") is not None and nc:
        u, inv = np.unique(sig, return_inverse=True)
        lut = np.array(
            [
                g_cfg["voc"].get(
                    (tuple(sorted(sigtab[int(h)][0])), tuple(sorted(tuple(sorted(x)) for x in sigtab[int(h)][1]))),
                    -1,
                )
                for h in u.tolist()
            ],
            np.int16,
        )
        vclass = lut[inv]
    ts = time.time() - t3
    ncand = np.diff(c_ptr)
    side = dict(
        rows=np.int64(n_rows),
        layout=np.array("padded" if padded is not None else "ragged"),
        c_ptr=c_ptr,
        c_row=c_row.astype(np.int32),
        c_mask=c_mask,
        c_mask_hi=c_mask_h,
        c_level=c_int[:, 1].astype(np.int8),
        c_inner=c_inn.astype(np.int16),
        c_bump=c_int[:, 2].astype(np.int16),
        c_sig=sig,
        c_pi=c_f[:, 3].astype(np.float32),
        c_s=c_f[:, 2].astype(np.float64),
        c_P=c_f[:, 1].astype(np.float32),
        c_Q=c_f[:, 0].astype(np.float32),
        c_mass=c_f[:, 4].astype(np.float32),
        c_qtop=qtop.astype(np.float32),
        c_qin=qin.astype(np.float32),
        c_s0c=c_s0c,
        c_s0conly=c_s0conly,
        c_vclass=vclass,
        row_H=h_arr.astype(np.float32),
        row_Hexact=h_ex,
        row_ncand=ncand.astype(np.int16),
    )
    name = f"{kind}__{os.path.basename(path)[:-3]}.npz"
    tmp_path = os.path.join(outdir, name + ".tmp.npz")
    np.savez_compressed(tmp_path, **side)
    os.replace(tmp_path, os.path.join(outdir, name))
    rec.update(
        sidecar=name,
        cand=int(nc),
        cand_max=int(ncand.max()) if n_rows else 0,
        rows_with_cand=int((ncand > 0).sum()),
        cand_hi_nonzero=int((c_mask_h != 0).sum()),
        ncand_hist=np.bincount(np.minimum(ncand, 63), minlength=64).tolist(),
        cand_by_bump=np.bincount(c_int[:, 2][c_int[:, 2] >= 0], minlength=len(tab["b_sig"])).tolist(),
        qtop_by_bump=np.bincount(c_int[:, 2][c_int[:, 2] >= 0], weights=qtop[c_int[:, 2] >= 0], minlength=len(tab["b_sig"])).tolist(),
        pi_by_bump=np.bincount(c_int[:, 2][c_int[:, 2] >= 0], weights=c_f[c_int[:, 2] >= 0, 3], minlength=len(tab["b_sig"])).tolist(),
        qtop_by_sig={str(k): float(v) for k, v in zip(*_sum_by(sig, qtop))},
        pi_by_sig={str(k): float(v) for k, v in zip(*_sum_by(sig, c_f[:, 3]))},
        n_by_sig={str(k): int(v) for k, v in zip(*_sum_by(sig, np.ones(nc)))},
        H_sum=float(h_arr.sum()),
        H_max=float(h_arr.max()) if n_rows else 0.0,
        rows_H_approx=int((h_ex == 0).sum()),
        item_overflow=int(cc_arr[:, 7].sum()),
        comp_max=int(cnt[8]),
        rand_max=int(cnt[9]),
        mc_comps=int(cnt[10]),
        enum_packs=int(cnt[11]),
        s0c_only_appended=0,
        t_load=tl,
        t_cand=tc,
        t_enum=te,
        t_sig=ts,
        t_total=time.time() - t0,
    )
    rec["sigtab"] = {str(k): v for k, v in sigtab.items()}
    return rec


def _noop_warmup(*_args: Any, **_kwargs: Any) -> int:
    return 0


def patch_prod65_for_slot_cap(prod65_mod: Any, slot_cap: int) -> None:
    """Install ``slot_cap`` patchers on an imported ``prod65`` module before ``prod65.main()``."""
    cap = validate_slot_cap(slot_cap)
    install_k_data_slot_cap(cap)
    if cap == DEFAULT_SLOT_CAP:
        return
    if uses_mask128(cap):
        warmup_cap120_kernels()
        prod65_mod.K.prep = _wrap_k_prep_slot_guard(prod65_mod.K.prep, max_slots=128, mask_hi64=False)
        prod65_mod.signatures = signatures128
        prod65_mod._job = _prod65_job_cap120
        if hasattr(prod65_mod, "TC"):
            prod65_mod.TC.cand_range = _noop_warmup
            prod65_mod.TC.enum_rows = _noop_warmup
    else:
        prod65_mod.K.prep = _wrap_k_prep_slot_guard(prod65_mod.K.prep, max_slots=64, mask_hi64=False)


def run_parse_sidecars(
    parser_inputs_dir: str | Path,
    parse_out_dir: str | Path,
    workers: int,
    *,
    slot_cap: int = DEFAULT_SLOT_CAP,
) -> dict[str, Any]:
    """Run ``prod61`` + ``prod65`` sidecar parsing with ``slot_cap in {33, 64, 120}`` support."""
    import multiprocessing as mp

    cap = validate_slot_cap(slot_cap)
    mixed = str(parser_inputs_dir)
    out = str(parse_out_dir)
    nproc = str(int(workers))

    install_k_data_slot_cap(cap)
    os.makedirs(out, exist_ok=True)
    mixed_eff, nproxy = proxy_tables(mixed, out)
    print(
        f"parse_sidecars(slot_cap={cap}): input={mixed_eff} "
        f"({nproxy} shards with open-catalog remnants given as proxies)",
        flush=True,
    )
    p61 = os.path.join(out, "parse61")
    s0p = os.path.join(out, "s0p")
    runs_root = _runs_root()
    t61_dir = str(runs_root / "test61_parsed_composites")
    s0p_dir = str(runs_root / "test65_free_chooser_prob_groups" / "s0p")

    orig_get_context, patched_get_context = _wrap_pool_context(mp, cap)
    saved_argv = list(sys.argv)
    mp.get_context = patched_get_context
    try:
        if os.path.isdir(os.path.join(t61_dir, "parse")):
            link_all(os.path.join(t61_dir, "parse"), p61)
        else:
            os.makedirs(p61, exist_ok=True)

        if not glob.glob(os.path.join(p61, "train__ar_*.npz")):
            s61_scripts = os.path.join(t61_dir, "scripts_s0c")
            added_s61 = False
            if os.path.isdir(s61_scripts) and s61_scripts not in sys.path:
                sys.path.insert(0, s61_scripts)
                added_s61 = True
            try:
                import prod61  # type: ignore[import-not-found]

                patch_prod61_for_slot_cap(prod61, cap)
                prod61.TABLE = mixed_eff
                srcs0 = prod61.sources
                prod61.sources = lambda: [s for s in srcs0() if s[0] == "train"]
                tmp61 = os.path.join(out, "parse61_new")
                sys.argv = [
                    "prod61.py",
                    os.path.join(t61_dir, "results_s0c", "FREEZE61_S0C.json"),
                    os.path.join(t61_dir, "tables_s0c"),
                    tmp61, "0.8", "0.0005", nproc,
                ]
                prod61.main()
                for entry in os.listdir(tmp61):
                    if entry.startswith("train__"):
                        os.replace(os.path.join(tmp61, entry), os.path.join(p61, entry))
            finally:
                if added_s61 and s61_scripts in sys.path:
                    sys.path.remove(s61_scripts)
                for m_name in ("t61core", "t61parse", "prod61"):
                    sys.modules.pop(m_name, None)

        os.makedirs(os.path.join(s0p, "parse"), exist_ok=True)
        if os.path.isdir(s0p_dir):
            for entry in os.listdir(s0p_dir):
                if entry != "parse" and not os.path.exists(os.path.join(s0p, entry)):
                    os.symlink(os.path.join(s0p_dir, entry), os.path.join(s0p, entry))
        if os.path.isdir(os.path.join(s0p_dir, "parse")):
            link_all(os.path.join(s0p_dir, "parse"), os.path.join(s0p, "parse"))

        s65_scripts = os.path.join(s0p_dir, "scripts")
        added_s65 = False
        if os.path.isdir(s65_scripts) and s65_scripts not in sys.path:
            sys.path.insert(0, s65_scripts)
            added_s65 = True
        try:
            import prod65  # type: ignore[import-not-found]

            patch_prod65_for_slot_cap(prod65, cap)
            prod65.TABLE = mixed_eff
            prod65.S0C_PARSE = p61
            tdir = os.path.join(s0p_dir, "tables", "p015_q10")
            tmp65 = os.path.join(out, "s0p_new")
            sys.argv = [
                "prod65.py", tdir, tmp65, nproc, "--only", "train",
                "--off-json", os.path.join(tdir, "peakshape_v2a.json"),
                "--voc", os.path.join(s0p_dir, "VOC65.json"),
                "--version", "v2a",
            ]
            prod65.main()
            for entry in os.listdir(tmp65):
                if entry.startswith("train__"):
                    os.replace(os.path.join(tmp65, entry), os.path.join(s0p, "parse", entry))
        finally:
            if added_s65 and s65_scripts in sys.path:
                sys.path.remove(s65_scripts)
            for m_name in ("t61core", "t61parse", "t65cand", "prod65"):
                sys.modules.pop(m_name, None)
    finally:
        mp.get_context = orig_get_context
        sys.argv = saved_argv

    if nproxy and os.path.isdir(os.path.join(out, "_proxy_tables")):
        shutil.rmtree(os.path.join(out, "_proxy_tables"))

    return dict(
        slot_cap=cap,
        out=out,
        parse61=p61,
        s0p_parse=os.path.join(s0p, "parse"),
        mode="s0p128" if uses_mask128(cap) else "native64",
    )


def main(argv: list[str] | None = None, *, prog: str | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    if raw_argv and raw_argv[0] == "--proxy":
        if len(raw_argv) < 2:
            raise SystemExit("Usage: parse_sidecars --proxy <out_dir>")
        write_proxy_class_table(raw_argv[1])
        return 0

    p = argparse.ArgumentParser(
        prog=prog,
        description="Slot-cap-aware S0C (parse61) & S0P (s0p) sidecar parser wrapper for nutmeg.m2",
    )
    p.add_argument("--slot-cap", type=int, choices=SUPPORTED_SLOT_CAPS, default=DEFAULT_SLOT_CAP)
    p.add_argument("parser_inputs_dir", type=str)
    p.add_argument("parse_out_dir", type=str)
    p.add_argument("workers", type=int)
    args = p.parse_args(raw_argv)

    run_parse_sidecars(args.parser_inputs_dir, args.parse_out_dir, args.workers, slot_cap=args.slot_cap)
    return 0


__all__ = [
    "EXACT_MAX", "H0", "K1", "KF", "LOGR", "M64", "MAXITEM", "MAXOBJ", "MAXP",
    "NCC", "NEXACT", "NMC", "NODE_CAP", "Q1", "QMAX", "RREL", "T",
    "cand_range128", "enum_rows128", "link_all", "main",
    "patch_prod61_for_slot_cap", "patch_prod65_for_slot_cap", "proxy_tables",
    "row_enum128", "run_parse_sidecars", "signatures128", "warmup_cap120_kernels",
    "write_proxy_class_table",
]


if __name__ == "__main__":
    raise SystemExit(main())
