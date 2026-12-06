"""UQ front E, M2 (25 Nov 2026): the ONE installer of the batch-geometry wrapper chain, used by BOTH the trainer
(trainzp_m2.py, SC_ZP_GF_ORDER=builder) and the builder child (zp.procbuild_m2, which runs procbuild88p._child with its install
block replaced by this function; the replaced block is pinned by sha256, so a changed stock child refuses to start).

The order is the builder child's (procbuild88p._child, Test 88 ladder): GF.install, rec49, en50, TR (tr52 / tr51), nodes52,
geoidx52, cfg65 pre, bld62 (+ bld63 and, in the child only, acc64 on FS.finish), the child's shard sidecars, cfg65 outermost.
Before 25 Nov the trainer installed TR after bld62 and geoidx52 last, so its geometry (validation, warm-up, canaries) was a
different function from the one that built the training chunks: same values, different dict key order (check 2's 7 graphs).
The numeric settings the builds run under are zp.m2.builder_numeric; both enter zp.m2.fingerprint, compared at update 1."""
from __future__ import annotations

import os

BLOCK_SHA256 = None        # set by zp.procbuild_m2 from the stock child's block (recorded in the ZPNUM chain record)


def install_wrappers(FS, GF, C, config, child_sidecars=None):
    """Install the geometry wrapper chain on GF (and, for the child, acc64 / the sidecars on FS). Idempotent per GF where
    the stock installers are; call ONCE per process."""
    import pret31
    import pret32
    import cfg65
    GF.install([pret31, pret32])
    if C.CONFIGS[config].get('rec'):                                  # Test 49 recoil input: geometry carries 'rec'
        import rec49
        rec49.install_geometry(GF)
    if C.CONFIGS[config].get('w50'):                                  # Test 50 W arm: geometry carries 'wl50'
        import en50
        en50.install_geometry(GF)
    if C.CONFIGS[config].get('tr'):                                   # Test 51 TR arm: geometry carries the TR entries
        if os.environ.get('SC_TR52', '0') == '1':
            import tr52
            tr52.install_geometry(GF)
        else:
            import tr51
            tr51.install_geometry(GF)
    if os.environ.get('SC_NODES52', '0') == '1':                      # SPEED52: argmin rule nodes
        import nodes52
        nodes52.install()
    if os.environ.get('SC_IDX52', '0') == '1':                        # SPEED52: channel masks as indices
        import geoidx52
        geoidx52.install_geometry(GF)
    cfg65.install_geometry_pre(GF, config)                            # Test 65 C / D: before bld62 / bld63
    if C.CONFIGS[config].get('cmp62'):                                # Test 62: class-first structure
        import bld61
        import bld62
        bld62.STRUCT_ONLY = os.environ.get('SC_HEAD62', '0') == '1'
        bld62.install_geometry(GF)
        if C.CONFIGS[config].get('o63'):                              # Test 63: object order
            import bld63
            bld63.install(FS, GF)
            if child_sidecars is not None:                            # the child only (the trainer installs acc64 itself)
                import acc64
                acc64.install(FS)
        if child_sidecars is not None:
            child_sidecars(FS, bld61)
    elif C.CONFIGS[config].get('cmp61') and child_sidecars is None:   # the trainer's Test 61 branch (no child equivalent)
        import bld61
        bld61.install_geometry(GF)
    cfg65.install_geometry(FS, GF, config)                            # Test 65 (outermost; no-op for other configs)
    if os.environ.get('SC_ZP_GEO_SORT', '0') == '1':                  # 25 Nov: ONE canonical key order (OFF: the gate showed key order is not the cause)
        install_sorted(GF)


def _sorted(d):
    return {k: (_sorted(v) if isinstance(v, dict) else v) for k, v in sorted(d.items(), key=lambda kv: str(kv[0]))}


_SORTED = {}


def install_sorted(GF):
    """SC_ZP_GEO_SORT (default 0, not applied): GF.geometry returns its dict (and nested dicts) with the keys in sorted order. The wrappers
    insert keys in an order that depends on the batch's content (the r2* entries; 25 Nov), and dynamo guards a dict's key
    order: one canonical order removes that class of recompiles. Values are untouched (the same tensor objects)."""
    if _SORTED.get(id(GF)):
        return
    base = GF.geometry

    def geometry(bt, Mb, rule=None, switch=False):
        return _sorted(base(bt, Mb, rule, switch))
    GF.geometry = geometry
    _SORTED[id(GF)] = True
