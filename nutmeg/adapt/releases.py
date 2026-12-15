"""Thin re-export of the declarative :mod:`nutmeg.experiments` release registry."""
from __future__ import annotations

from nutmeg.experiments import (
    BUILTIN_RELEASES,
    RELEASE_PLUGINS,
    CustomExperimentalRelease,
    ExperimentalReleaseInfo,
    ExperimentalReleasePlugin,
    ExperimentalReleaseSpec,
    LoadedExperimentalRelease,
    ReleasePrediction,
    describe_release,
    get_release_plugin,
    list_builtin_releases,
    load_experimental_release,
)

__all__ = [
    "BUILTIN_RELEASES",
    "CustomExperimentalRelease",
    "ExperimentalReleaseInfo",
    "ExperimentalReleasePlugin",
    "ExperimentalReleaseSpec",
    "LoadedExperimentalRelease",
    "RELEASE_PLUGINS",
    "ReleasePrediction",
    "describe_release",
    "get_release_plugin",
    "list_builtin_releases",
    "load_experimental_release",
]
