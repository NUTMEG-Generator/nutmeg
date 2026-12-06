"""Standalone NUTMEG M2/G4 numerical kernel runtime.

Installs a scoped ``sys.meta_path`` finder limited strictly to NUTMEG's
internal runtime module names so ``nutmeg.m2`` and ``nutmeg.uq`` work out of
the box on macOS and Linux with zero ``PYTHONPATH`` setup and zero shadowing
of external packages.
"""
from __future__ import annotations

import importlib.abc
import importlib.machinery
import sys
from pathlib import Path

_RUNTIME_DIR = Path(__file__).resolve().parent
_RUNTIME_MODULES: frozenset[str] = frozenset(['acc64', 'atb90', 'aux65', 'azimuth_partner', 'bld59', 'bld61', 'bld62', 'bld63', 'bld65', 'build_ar', 'c2f29', 'c2f30', 'c2f52', 'c2f91', 'cbucket91', 'census91', 'cfg32', 'cfg33', 'cfg61', 'cfg62', 'cfg63', 'cfg65', 'ch62', 'chan65', 'chart91', 'check65', 'check88', 'chooser63', 'cmp59', 'cmp61', 'cmp62', 'common', 'compilefix', 'contract91', 'cprefix91', 'drv93', 'dup93', 'en50', 'eval24', 'eval90s', 'eval91', 'fact67', 'fast91', 'fastsc', 'fixed93', 'flow30', 'flow91', 'free65', 'gbuild', 'geo59', 'geo63', 'geofast33', 'geoidx52', 'geom29', 'geom31', 'geom32', 'geom91', 'gn93', 'gn93core', 'groupgeom91', 'guard68', 'hold90', 'inv33', 'ipc88p', 'k88', 'k88parts', 'k90', 'k91', 'lb65', 'lb67', 'line_stats27', 'line_stats31', 'live65', 'matched_stream_resume', 'mdl65', 'night_chart', 'night_draws', 'nll91', 'nodes52', 'obj63', 'open_remnant91', 'pair_line_density', 'parse65', 'patch33', 'pdc29', 'pret31', 'pret32', 'pret33i', 'pret33s', 'pret49r', 'pret50', 'pret51', 'pret52', 'pret59', 'pret61', 'pret62', 'pret63', 'pret63c', 'pret65f', 'procbuild64', 'procbuild65', 'procbuild88p', 'prod61', 'prod65', 'rec49', 'rule93', 'runtime91', 'sampler91', 'sched32', 'sf90', 'stab70', 'stag90', 'stream_resume', 't21c', 't24', 't29', 't4_rows91', 't5_gradient91', 't5_sweep91', 't61core', 't61parse', 't61tab', 't65cand', 't7_draws91', 'tmol91', 'topo67', 'topo76', 'tr51', 'tr52', 'train24', 'train33', 'train_audit91', 'trainsc64', 'trainsc65', 'trainzp_m2', 'trunk90', 'vm91', 'w90', 'zp'])


class _NutmegRuntimeFinder(importlib.abc.MetaPathFinder):
    """Resolve only NUTMEG's allowlisted internal runtime modules from _runtime/."""

    def find_spec(self, fullname: str, path=None, target=None):
        top = fullname.split(".", 1)[0]
        if top not in _RUNTIME_MODULES:
            return None
        search_paths = [str(_RUNTIME_DIR)] if path is None else list(path)
        return importlib.machinery.PathFinder.find_spec(fullname, search_paths, target)


_INSTALLED = False


def install_runtime() -> None:
    """Register the scoped internal runtime finder (idempotent)."""
    global _INSTALLED
    if _INSTALLED:
        return
    if not any(isinstance(f, _NutmegRuntimeFinder) for f in sys.meta_path):
        # Insert after standard builtins/frozen finders and PathFinder so
        # explicit monkeypatches or user overrides always take precedence.
        sys.meta_path.append(_NutmegRuntimeFinder())
    _INSTALLED = True


install_runtime()
