"""Drop-in runtime launcher for trainzp_m2.py with toggleable m2_train_fast optimizations.

Usage:
    python -m nutmeg.m2.fast.runner /path/to/trainzp_m2.py [trainzp_m2 args...]
or under torchrun:
    torchrun --standalone --nproc_per_node=2 -m nutmeg.m2.fast.runner /path/to/trainzp_m2.py ...

Control via environment variables:
    M2_FAST_TIER=off|exact|bf16   (default: exact)
    plus individual M2_FAST_* overrides (see nutmeg/m2_train_fast/config.py).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path


def main(argv: list[str] | None = None):
    args = list(sys.argv[1:] if argv is None else argv)
    if not args:
        raise SystemExit("usage: runner.py /path/to/trainzp_m2.py [trainer args...]")
    script_path = os.path.abspath(args[0])
    if not os.path.isfile(script_path):
        raise FileNotFoundError(f"M2 trainer script not found: {script_path}")

    # Ensure m2_train_fast is importable as top-level `m2_train_fast` even after t29
    # imports the archived `nutmeg` package from test21c!
    pkg_parent = str(Path(__file__).resolve().parents[1])
    if pkg_parent not in sys.path:
        sys.path.insert(0, pkg_parent)

    from nutmeg.m2.fast.config import M2FastConfig
    from nutmeg.m2.fast.trainer_fast import configure_inductor, patch_trainzp_m2_source

    cfg = M2FastConfig.from_env(default_tier="exact")
    configure_inductor(cfg)

    rank = int(os.environ.get("RANK", "0"))
    if rank == 0:
        print("M2_FAST_CONFIG " + json.dumps(cfg.to_dict(), sort_keys=True), flush=True)

    src = Path(script_path).read_text(encoding="utf-8")
    patched_src = patch_trainzp_m2_source(src, cfg)

    script_dir = os.path.dirname(script_path)
    if script_dir not in sys.path:
        sys.path.insert(0, script_dir)
    os.environ["_M2_FAST_SCRIPT_DIR"] = script_dir
    sys.argv = [script_path] + args[1:]

    globs = {
        "__name__": "__main__",
        "__file__": script_path,
        "__package__": None,
        "__cached__": None,
        "_M2_FAST_CFG": cfg,
    }
    code = compile(patched_src, script_path + " [m2_train_fast]", "exec")
    exec(code, globs)


def _bootstrap_spawned_child_k91():
    """Ensure spawned builder children under SC_COMPILE=0 get trainzp_m2's K91 geometry hooks."""
    sdir = os.environ.get("_M2_FAST_SCRIPT_DIR")
    if not sdir or os.environ.get("SC_CHART91") != "1":
        return
    import multiprocessing as mp
    if mp.current_process().name == "MainProcess":
        return
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    try:
        from contract91 import parse_env
        rec91 = parse_env()
        if rec91 is not None:
            import geom91
            if not getattr(geom91, "_m2_fast_installed", False):
                geom91.install(rec91["chart91"]["scales"])
                if "precision91" in rec91:
                    from night_chart import precision
                    precision.geometry(rec91["precision91"], partner_width=rec91.get("partner_width91", "reference"))
                geom91._m2_fast_installed = True
    except Exception:
        pass


if __name__ == "__main__":
    main()
else:
    _bootstrap_spawned_child_k91()
