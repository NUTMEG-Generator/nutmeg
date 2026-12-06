"""Optional C76 support normalization on the actually encoded CM budget."""
from copy import copy
from contextvars import ContextVar
from functools import wraps
import inspect
import os
import textwrap
from types import MethodType
from weakref import WeakSet

import torch

RECORD = dict(version=1, class_support="strict_positive_completion",
              mode_support="strict_positive_emission_room",
              mass_budget="stored_initial_p4_and_native_fp64_floor",
              continuous_s="native_draw_and_storage")

_active_models = WeakSet()
_row_context = ContextVar("exact_topology91_row_context", default=None)


def env_record(env):
    value = env.get("SC_EXACT_TOPOLOGY91", "0")
    if value not in ("0", "1"):
        raise ValueError("SC_EXACT_TOPOLOGY91 must be 0 or 1")
    return dict(RECORD) if value == "1" else None


def validate(record):
    if not isinstance(record, dict) or type(record.get("version")) is not int or record != RECORD:
        raise ValueError("Unknown exact C76 topology support contract")


def _row_encoder(model):
    current = _row_context.get()
    return current[1] if current is not None and current[0] is model else None


def _bind_rows(original):
    @wraps(original)
    def sample_rows(model, rows, gen):
        if model not in _active_models:
            return original(model, rows, gen)
        import topo76
        from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
        from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context

        def prepare(s):
            encoded = topo76.rows_with_s(rows, s.to(rows["W"].device), brc_kmag, scalar_context)
            return {k:v.to(model.cls.weight.device) for k,v in topo76.init_features(encoded).items()}

        token = _row_context.set((model, prepare))
        try:
            return original(model, rows, gen)
        finally:
            _row_context.reset(token)

    sample_rows._native_rows91 = original
    return sample_rows


def _patch(fn, changes, namespace=None):
    source = textwrap.dedent(inspect.getsource(fn))
    for before, after in changes:
        if source.count(before) != 1:
            raise RuntimeError(f"Unexpected archived {fn.__qualname__} source at {before!r}")
        source = source.replace(before, after)
    scope = dict(fn.__globals__)
    scope.update(namespace or {})
    exec(compile(source, inspect.getsourcefile(fn) + ":exact_topology91", "exec"), scope)
    return scope[fn.__name__]


def strict_tables(table):
    """Share immutable masses and DP tables; only its positivity comparisons change."""
    cl = type(table)
    new = copy(table)
    pivot = [
        ("Ma[:, None] + self.mtok[None] + lc[:, :NTOK] <= Wa[:, None] + TOL",
         "Ma[:, None] + self.mtok[None] + lc[:, :NTOK] < Wa[:, None]"),
        ("Ma + self.cfloor(Xa[:, 1], Ea) <= Wa + TOL", "Ma + self.cfloor(Xa[:, 1], Ea) < Wa"),
    ]
    new.masks = MethodType(_patch(cl.masks, pivot), new)
    mode = [
        ("M <= W + TOL", "M < W"),
        ("M + ref <= W + TOL", "M + ref < W"),
        ("M + self.floor(X[:, 1], E) <= W + TOL", "M + self.floor(X[:, 1], E) < W"),
    ]
    new.mode_masks = MethodType(_patch(cl.mode_masks, mode), new)
    return new


def _eager_mass_prefix(masses, n, Mc):
    # Match the sampler's successive additions, including rounding at the last ulp.
    use = torch.arange(masses.size(1), device=masses.device)[None] < n[:, None]
    cumulative = torch.zeros_like(Mc[:, 0])
    for index in range(masses.size(1)):
        cumulative = torch.where(use[:, index], cumulative + masses[:, index], cumulative)
        Mc[:, index + 1] = cumulative


def _strict_prefix(model, lists, n, init, *, mass_prefix=_eager_mass_prefix):
    import topo67

    Xc, Mc, jl, sl, live, W, E = topo67.TopoModel.prefix_states(model, lists, n, init)
    masses = model.tables().mtok[lists.clamp_min(0)]
    mass_prefix(masses, n, Mc)
    return Xc, Mc, jl, sl, live, W, E


def _verified_cuda_prefix():
    from cprefix91 import serial_prefix

    verified = False

    def run(masses, n, Mc):
        nonlocal verified
        if (not Mc.is_cuda or masses.dtype != torch.float64 or Mc.dtype != torch.float64
                or n.dtype not in (torch.int32, torch.int64)
                or masses.requires_grad or Mc.requires_grad):
            _eager_mass_prefix(masses, n, Mc)
            return
        if not verified:
            reference = Mc.clone()
            _eager_mass_prefix(masses, n, reference)
            serial_prefix(masses, n, Mc)
            if not torch.equal(reference.contiguous().view(torch.int64), Mc.contiguous().view(torch.int64)):
                raise RuntimeError("Strict C76 serial CUDA prefix differs from eager FP64")
            verified = True
        else:
            serial_prefix(masses, n, Mc)

    return run


def install(model, *, train_serial_prefix=False):
    """Install on one C76 instance and its standard fact67 row adapter."""
    import fact67
    import topo76

    if not isinstance(model, topo76.TopoModel76):
        raise TypeError("Strict discrete support requires native C76")
    names = ("tables", "sample", "nll", "exact_topology91")
    if any(name in model.__dict__ for name in names):
        raise ValueError("Conflicting C76 support installation")
    cls = type(model)
    mass_prefix = _verified_cuda_prefix() if train_serial_prefix and model.cls.weight.is_cuda else _eager_mass_prefix

    def score_prefix(model, lists, n, init):
        return _strict_prefix(model, lists, n, init, mass_prefix=mass_prefix)

    score = _patch(cls.nll, [
        ("topo67.TopoModel.prefix_states(self, lists, n, init)", "_strict_prefix(self, lists, n, init)"),
    ], {"_strict_prefix": score_prefix})
    draw = _patch(unwrapped(cls.sample), [
        ("    W = s.sqrt()",
         """    original_s = s
    prepare = _row_encoder(self)
    if free_s:
        if prepare is None:
            raise ValueError("Free-s exact C76 requires its fact67 encoded-row adapter")
        init = prepare(original_s)
        cls_i, m, X0 = self.initial(init)
        s = init['s'].double()
    W = init['W'].double()"""),
        ("lq=lq, s=s, W=W, lq_s=lps", "lq=lq, s=original_s, W=W, lq_s=lps"),
    ], {"_row_encoder": _row_encoder})
    original_tables = model.tables
    cache = {}

    def tables(self):
        raw = original_tables()
        if raw.dev not in cache:
            cache[raw.dev] = strict_tables(raw)
        return cache[raw.dev]

    model.tables = MethodType(tables, model)
    model.nll = MethodType(score, model)
    model.sample = MethodType(draw, model)
    model.exact_topology91 = dict(RECORD)
    _active_models.add(model)
    if not hasattr(fact67.sample_rows, "_native_rows91"):
        fact67.sample_rows = _bind_rows(fact67.sample_rows)

    def undo():
        _active_models.discard(model)
        if not _active_models and hasattr(fact67.sample_rows, "_native_rows91"):
            fact67.sample_rows = fact67.sample_rows._native_rows91
        for name in names:
            delattr(model, name)

    return undo


def unwrapped(fn):
    return inspect.unwrap(fn)


def configure(model):
    record = env_record(os.environ)
    if record is not None:
        install(model)
    return record
