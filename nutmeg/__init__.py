"""NUTMEG — A Neural Neutrino Event Generator.

Exact-conservation multi-channel generative neutrino- and electron-nucleus
event generation, experimental data adaptation, and calibrated T1 x T2
uncertainty quantification.
"""
from __future__ import annotations

import importlib
import sys
import types
from typing import TYPE_CHECKING, Any

__version__ = "0.1.1"

__all__ = [
    "__version__",
    "AdaptationConfig",
    "AdaptationResult",
    "CustomExperimentalRelease",
    "EventBatch",
    "Generator",
    "adapt",
    "cross_section",
    "load",
    "load_release",
    "log_prob",
    "sample",
]

if TYPE_CHECKING:
    from nutmeg.adapt import AdaptationConfig as AdaptationConfig
    from nutmeg.adapt import AdaptationResult as AdaptationResult
    from nutmeg.adapt import CustomExperimentalRelease as CustomExperimentalRelease
    from nutmeg.api import EventBatch as EventBatch
    from nutmeg.api import Generator as Generator
    from nutmeg.api import adapt as adapt
    from nutmeg.api import cross_section as cross_section
    from nutmeg.api import load as load
    from nutmeg.api import load_release as load_release
    from nutmeg.api import log_prob as log_prob
    from nutmeg.api import sample as sample

_API_EXPORTS = frozenset(
    {
        "EventBatch",
        "Generator",
        "adapt",
        "cross_section",
        "load",
        "load_release",
        "log_prob",
        "sample",
    }
)

_ADAPT_EXPORTS = frozenset(
    {
        "AdaptationConfig",
        "AdaptationResult",
        "CustomExperimentalRelease",
    }
)


class _CallableAdaptProxy:
    """Callable proxy allowing both ``nutmeg.adapt(...)`` and ``nutmeg.adapt.<symbol>``."""

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        api_mod = importlib.import_module("nutmeg.api")
        return api_mod.adapt(*args, **kwargs)

    def __getattr__(self, item: str) -> Any:
        adapt_mod = importlib.import_module("nutmeg.adapt")
        return getattr(adapt_mod, item)

    def __dir__(self) -> list[str]:
        adapt_mod = importlib.import_module("nutmeg.adapt")
        return sorted(set(dir(adapt_mod)))

    def __repr__(self) -> str:
        return "<function nutmeg.adapt / module proxy 'nutmeg.adapt'>"


_ADAPT_PROXY = _CallableAdaptProxy()


class _NutmegModule(types.ModuleType):
    def __setattr__(self, name: str, value: Any) -> None:
        # When Python imports `nutmeg.adapt.*`, importlib sets `nutmeg.adapt = <module>`.
        # Keep `nutmeg.adapt` bound to `_ADAPT_PROXY` so both `nutmeg.adapt(...)` and
        # `nutmeg.adapt.<attr>` work regardless of import order.
        if name == "adapt" and isinstance(value, types.ModuleType):
            super().__setattr__("adapt", _ADAPT_PROXY)
            return
        super().__setattr__(name, value)


def __getattr__(name: str) -> Any:
    if name == "adapt":
        globals()["adapt"] = _ADAPT_PROXY
        return _ADAPT_PROXY
    if name in _API_EXPORTS:
        api_mod = importlib.import_module("nutmeg.api")
        val = getattr(api_mod, name)
        globals()[name] = val
        return val
    if name in _ADAPT_EXPORTS:
        adapt_mod = importlib.import_module("nutmeg.adapt")
        val = getattr(adapt_mod, name)
        globals()[name] = val
        return val
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals().keys()) | set(__all__))


sys.modules[__name__].__class__ = _NutmegModule
