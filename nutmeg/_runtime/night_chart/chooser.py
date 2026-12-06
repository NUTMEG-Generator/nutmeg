"""Smooth bounded continuation of two standardized chooser-only inputs."""
from __future__ import annotations

import math
import os
from pathlib import Path
import re
import json


BASE = dict(version=1, feature="previous_standardized_radial_polar",
            continuation="tanh_c2", quantile=0.9999)
NUMERIC = ("z_cut", "c_cut", "z_width", "c_width")


def validate(record):
    expected = set(BASE) | set(NUMERIC) | {"calibration_id"}
    if (not isinstance(record, dict) or record.keys()!=expected
            or type(record["version"]) is not int
            or any(record[k]!=v for k,v in BASE.items())
            or not isinstance(record["calibration_id"], str)
            or not re.fullmatch("[0-9a-f]{64}", record["calibration_id"])):
        raise ValueError("Invalid chooser91 feature contract")
    if any(type(record[k]) not in (int,float) or not math.isfinite(record[k]) or record[k]<=0
           for k in NUMERIC):
        raise ValueError("Chooser cutoffs and widths must be finite and positive")
    for axis in ("z","c"):
        if record[f"{axis}_width"] != max(1., record[f"{axis}_cut"]/4):
            raise ValueError("Chooser continuation width disagrees with the registered rule")


def parse(env=None):
    env = os.environ if env is None else env
    switch = env.get("SC_CHOOSER91", "0")
    path = env.get("SC_CHOOSER91_CALIB")
    if switch not in ("0","1"):
        raise ValueError("SC_CHOOSER91 must be 0 or 1")
    if switch == "0":
        if path:
            raise ValueError("SC_CHOOSER91_CALIB requires SC_CHOOSER91=1")
        return None
    if env.get("SC_CHART91")!="1" or not path:
        raise ValueError("SC_CHOOSER91 requires learned K91 and a registered calibration receipt")
    result=json.loads(Path(path).read_text())["record"]
    validate(result)
    return result


def continuation(x, cut, width):
    import torch

    abs_x=x.abs()
    out=cut+width*torch.tanh((abs_x-cut)/width)
    return torch.where((abs_x<=cut) | ~x.isfinite(),x,out.copysign(x))


def install(model, record):
    """Scope the feature change to the single chooser used in both directions."""
    import torch

    validate(record)
    if not hasattr(model,"chart91_scales") or "chooser91" in model.__dict__:
        raise ValueError("Chooser continuation requires one installed K91 model")
    first=model.gru.hidden_size

    def input_hook(_, args):
        (features,)=args
        z=continuation(features[...,first:first+1],record["z_cut"],record["z_width"])
        c=continuation(features[...,first+1:first+2],record["c_cut"],record["c_width"])
        return (torch.cat((features[...,:first],z,c,features[...,first+2:]),-1),)

    handle=model.ch63.register_forward_pre_hook(input_hook)
    model.chooser91=dict(record)

    def undo():
        handle.remove()
        del model.chooser91

    return undo
