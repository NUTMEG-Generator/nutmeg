"""Exact source patching of a parent method (Test 33). Each anchor must occur exactly once; the patched function is
compiled in the parent module's namespace, so it differs from the parent ONLY by the listed replacements."""
from __future__ import annotations

import inspect
import textwrap


def patched(module, cls, name, replacements, super_cls=None):
    src = inspect.getsource(getattr(cls, name))          # anchors match the parent file's own indentation
    for old, new in replacements:
        k = src.count(old)
        assert k == 1, f'{cls.__name__}.{name}: anchor found {k} times: {old[:80]!r}'
        src = src.replace(old, new)
    src = textwrap.dedent(src)
    if 'super()' in src:
        assert super_cls is not None, f'{name}: zero-argument super() needs super_cls'
        src = src.replace('super()', '__SUPER__(__SUPERCLS__, self)')
    ns = dict(vars(module))
    ns['__SUPER__'] = super
    ns['__SUPERCLS__'] = super_cls
    exec(compile(src, f'<patched {module.__name__}.{cls.__name__}.{name}>', 'exec'), ns)
    return ns[name]
