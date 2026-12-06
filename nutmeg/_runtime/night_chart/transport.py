"""Native K90 checkpoint law expressed in stable K91 coordinates.

Physical likelihood and generation keep every native dependency: old
conditioning, grid boundaries and windows, circular heads, and routing.
The reported chart density is conditional on the same native channel. It
uses the K91 volume on that channel's common open coordinate chart.
"""
from __future__ import annotations

from threading import RLock
from types import MethodType

import torch

_BUILD_LOCK = RLock()
_KEY = "transport91"


def geometry(builder, scales, *args, **kwargs):
    """Geofast-compatible builder with both representations of the same event.

    Install in a dedicated worker/process, like the regular K91 builder.
    The underlying chart globals are restored before returning.
    """
    import geom91

    with _BUILD_LOCK:
        native = builder(*args, **kwargs)
        if _KEY in native or "z91" in native:
            raise ValueError("Expected an unmodified K90 geometry builder")
        undo = geom91.install(scales)
        try:
            chart = builder(*args, **kwargs)
        finally:
            undo()
    return {**native, _KEY: chart}


def _term(physical, log_measure, chart_ok):
    valid = torch.isfinite(physical) & torch.isfinite(log_measure) & chart_ok
    density = torch.where(valid, physical + log_measure, -torch.inf)
    return dict(log_conditional=density, log_measure=log_measure,
                log_physical=physical, chart_valid=valid,
                native_finite_but_chart_invalid=torch.isfinite(physical) & ~valid)


def _require_equal(native, chart, keys):
    for key in keys:
        if not torch.equal(native[key], chart[key]):
            raise ValueError(f"Transport geometry changes physical channel identity: {key}")


def scalar_terms(native, chart, info):
    """Term densities conditional on native routes; no projected route removal."""
    _require_equal(native, chart, ("act", "pb", "pj", "pi", "trow", "ta", "st", "si"))
    pb, pj, pi = (native[k] for k in ("pb", "pj", "pi"))
    result = {
        "plain": _term(info["Gg"][..., 0], chart["logrho_plain"],
                       chart["act"] & chart["split_ok"]),
        "partner": _term(info["Gg"][pb, pj, pi + 1], chart["plogrho"],
                         chart["pdata_ok"] & chart["pwin_ok"]),
    }
    M = native["act"].shape[1]
    tr, st, si = (native[k] for k in ("trow", "st", "si"))
    if len(tr):
        result["swap"] = _term(info["tail_G"][st, M + 1 + si], chart["slogrho"],
                               chart["sdata_ok"] & chart["swin_ok"])
        result["composite"] = _term(info["tail_G"][:, -1], chart["clogrho"],
                                    chart["cok"] & chart["cwin"])
    old_group, new_group = native["c62"], chart["c62"]
    if old_group["NT"] != new_group["NT"]:
        raise ValueError("Transport geometry changes physical group term count")
    if old_group["NT"]:
        _require_equal(old_group, new_group, ("path_row", "path_ref", "t_b", "t_j", "t_kind", "t_xbits"))
        opening = new_group["t_comp"]
        remainder = new_group.get("t_remx", torch.zeros_like(opening))
        rho = new_group["t_logrho"]
        rho = rho + torch.where(opening, (2 * new_group["t_Mo"]).log() - new_group["t_xlogjac"], 0.)
        if "t_xlogjac2" in new_group:
            rho = rho - torch.where(remainder, new_group["t_xlogjac2"], 0.)
        result["group"] = _term(info["c63_ls"], rho, new_group["t_ok"])
    return result


def install(model, *, report_chart_density=True):
    """Bind native inference to a dual geometry builder without changing its law.

    The native model's standard sample() draws in the original coordinates;
    applying geometry() to the emitted event is the forward transform into
    the K91 chart. No new weights, truncation, or random draws are introduced.
    nll() keeps its native physical density. With diag=True it also returns
    the per-channel conditional density and measure in K91 coordinates.
    """
    if not getattr(model, "k90", False) or getattr(model, "chart91_scales", None) is not None:
        raise ValueError("Exact reference transport requires a native K90 checkpoint")
    if "nll" in model.__dict__:
        raise ValueError("Model already has an instance likelihood override")
    original = model.nll

    def nll(self, enc, geo, *args, **kwargs):
        if _KEY not in geo:
            return original(enc, geo, *args, **kwargs)
        native = {k: v for k, v in geo.items() if k != _KEY}
        loss, result = original(enc, native, *args, **kwargs)
        if report_chart_density and kwargs.get("diag", False):
            chart = geo[_KEY]
            result = {**result, _KEY: scalar_terms(native, chart, result),
                      "transport91_row_ok": chart["row_ok"]}
        return loss, result

    model.nll = MethodType(nll, model)

    def undo():
        del model.nll

    return undo
