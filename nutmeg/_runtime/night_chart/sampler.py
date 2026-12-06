"""Opt-in two-distance MoL sampling, retaining the native learned likelihood."""
from __future__ import annotations

import inspect
import textwrap
from types import MethodType

from night_chart.mol_distances import sample as sample_distances
from sampler91 import Sampler91, replace_once


def _edit(name, changes, *, full_grid):
    base = getattr(Sampler91, name)
    src = textwrap.dedent(inspect.getsource(base))
    for before, after in changes:
        src = replace_once(src, before, after)
    namespace = dict(base.__globals__, sample_distances=sample_distances)
    if full_grid:
        from night_chart import regular_grid
        namespace["c2f91"] = regular_grid
    exec(compile(src, f"<night_chart.{name}>", "exec"), namespace)
    return namespace[name]


PLAIN = (
    ("cs = tmol91.sample(p, self.std_c(plo), self.std_c(phi), generator=gen)",
     "draw = sample_distances(p, self.std_c(plo), self.std_c(phi), generator=gen)\n"
     "    cs = draw.value"),
    ('u = H.polar_inverse(cs * self.scale[1].double() + self.loc[1].double(), Y, self.chart91_scales["e"])',
     'scale = self.scale[1].double()\n'
     '    u = H.polar_inverse_distances(draw.left * scale, draw.right * scale, Y, self.chart91_scales["e"])'),
)

DIRECTION = (
    ("cs = tmol91.sample(cpar, self.std_c(lo), self.std_c(hi), gen)",
     "draw = sample_distances(cpar, self.std_c(lo), self.std_c(hi), gen)\n"
     "    cs = draw.value"),
    PLAIN[1],
)

PAIR = (
    ("t = tmol91.sample(self.y_params(h, qf), tl, th, generator=gen)",
     "draw = sample_distances(self.y_params(h, qf), tl, th, generator=gen)\n"
     "    t = draw.value"),
    ('r0, fiber, sc["e_y"])\n    y, top',
     'r0, fiber, sc["e_y"],\n'
     '                                        lower_distance=draw.left, upper_distance=draw.right)\n'
     '    y, top'),
)

RADIAL = (
    ("zc = tmol91.sample((weights, mean, logs),", "draw = sample_distances((weights, mean, logs),"),
    ("ab, um = H.radial_inverse(zc * scale, *args, centered=True)",
     "zc = draw.value\n"
     "        ab, um = H.radial_inverse(draw.left * scale, *args, centered=True, upper_distance=draw.right * scale)"),
)


def install(model, *, full_grid=False):
    """Bind only sampler methods on one learned K91 model; return undo closure."""
    if not isinstance(model, Sampler91):
        raise ValueError("The distance sampler requires an installed learned K91 model")
    edits = {
        "_plain_direction91": PLAIN, "_draw_dir": DIRECTION,
        "_draw_pair91": PAIR, "_radial_draw91": RADIAL,
    }
    if any(name in model.__dict__ for name in edits):
        raise ValueError("Sampler already has instance-level overrides")
    prepared = {name: _edit(name, patches, full_grid=full_grid) for name, patches in edits.items()}
    for name, implementation in prepared.items():
        setattr(model, name, MethodType(implementation, model))

    def undo():
        for name in prepared:
            delattr(model, name)

    return undo
