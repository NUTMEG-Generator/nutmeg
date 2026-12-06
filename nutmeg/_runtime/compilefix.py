"""compile_fix_c2f: the torch.compile recipe for the AR-lane trainers (Test 33 M0f / M0fI / M1fG, Test 35 Skel35).

Cause of the old C2F shift (COMPILE_FIX.md): with dynamic=True, dynamo passes float attributes such as C2FHead.u0 / u1 / s /
du into the graph as runtime inputs. Inductor then bakes the clamp bound u0 into the kernel as a constant, guarded only by
a value guard that dynamo itself reports as an "unknown source". Inductor's FX-graph and AOTAutograd caches key on the
graph, in which u0 is still an input, so a later head of the same shape gets the kernel compiled for an earlier head. In
M1fG that meant dep_head_T (u0 = asinh(-40/s)) ran with t_head's u0 = 0. Turning both caches off makes every head compile
its own kernel; dynamo's guards already tell the heads apart.

    import compilefix
    compilefix.configure()          # BEFORE the first compiled call; also exports the env for spawned workers (dp2)
    compilefix.apply(mdl, 'nll')     # Test 33 models: the whole training forward, dynamic=True
    compilefix.apply(mdl, 'lj')      # Skel35: the log-joint
    compilefix.nll_canary(mdl, enc, geo, aux)   # optional start-of-run check against eager (no grad; raises on > 1e-3)

Equivalent environment for the shell (needed for dp2's spawned worker, which compiles its own copy):
    export TORCHINDUCTOR_FX_GRAPH_CACHE=0 TORCHINDUCTOR_AUTOGRAD_CACHE=0
"""
import os

SAFE_ENV = {'TORCHINDUCTOR_FX_GRAPH_CACHE': '0', 'TORCHINDUCTOR_AUTOGRAD_CACHE': '0'}


def configure():
    """Disable the two inductor caches that reuse a kernel across graphs differing only in a baked float. Idempotent."""
    os.environ.update(SAFE_ENV)
    import torch._functorch.config as fc
    import torch._inductor.config as ic
    ic.fx_graph_cache = False
    fc.enable_autograd_cache = False
    return state()


def state():
    import torch
    import torch._dynamo.config as dc
    import torch._functorch.config as fc
    import torch._inductor.config as ic
    return dict(torch=torch.__version__, fx_graph_cache=bool(ic.fx_graph_cache), autograd_cache=bool(fc.enable_autograd_cache),
                force_disable_caches=bool(ic.force_disable_caches), specialize_float=bool(dc.specialize_float),
                suppress_errors=bool(dc.suppress_errors),
                env={k: os.environ.get(k) for k in SAFE_ENV})


def is_safe():
    s = state()
    return not s['fx_graph_cache'] and not s['autograd_cache']


def _c2f_heads(mdl):
    import torch.nn as nn
    out = []
    for n, m in mdl.named_modules():
        if type(m).__name__ == 'C2FHead' and isinstance(m, nn.Module):
            out.append((n, m))
    return out


def apply(mdl, kind, dynamic=True, require_safe=True):
    """Compile part of a built model in place (parameter names unchanged). Kinds:
      nll        torch.compile(mdl.nll) - the whole Test 33 training forward (graph breaks allowed)
      nll_noc2f  as nll, with every C2FHead.log_prob_xi excluded (torch.compiler.disable): the fallback
      *_novm     suffix: every log_vm_mix runs eagerly (CPU-inductor gradient bug; not needed on the GPU)
      *_se       suffix: torch._dynamo.config.suppress_errors = True (a frame that fails to compile runs eagerly)
      c2f        only the C2F heads' log_prob_xi (one closure per head) - for the diagnosis
      lj         Skel35: torch.compile(mdl.log_joint) (the generative log-joint, top level included)
      lje        Skel35: lj + torch.compile(mdl.encode)
      top        Skel35: only mdl.top.nll (the M0fI-family top level); skeleton prior, xi heads and internal decays eager
      lj_noc2f   as lj with the C2F heads excluded
    Returns the number of compiled callables."""
    import torch
    if require_safe and not is_safe():
        raise RuntimeError('compilefix.apply: call compilefix.configure() first (inductor FX-graph / AOTAutograd caches are on)')
    comp = lambda f: torch.compile(f, dynamic=dynamic)
    n = 0
    base, *flags = kind.split('_')
    if 'noc2f' in flags:
        for _, h in _c2f_heads(mdl):
            h.log_prob_xi = torch.compiler.disable(h.log_prob_xi)
    if 'novm' in flags:
        disable_vm()
    if 'se' in flags:                 # a frame whose code generation fails runs eagerly instead of raising (Skel35 on Triton)
        import torch._dynamo.config as dc
        dc.suppress_errors = True
    if base == 'nll':
        mdl.nll = comp(mdl.nll); n += 1
    elif base == 'top':                   # Skel35: only the condensed-event top level (the M0fI-family training forward)
        mdl.top.nll = comp(mdl.top.nll); n += 1
    elif base in ('lj', 'lje'):
        mdl.log_joint = comp(mdl.log_joint); n += 1
        if base == 'lje':
            mdl.encode = comp(mdl.encode); n += 1
    elif base == 'c2f':
        for _, h in _c2f_heads(mdl):
            h.log_prob_xi = comp(h.log_prob_xi); n += 1
    else:
        raise ValueError(kind)
    return n


def disable_vm():
    """Run every module-level log_vm_mix (pret31 and the modules that imported it) eagerly. Needed only for CPU inductor:
    its backward returns a wrong gradient for a strided graph input (logit = o[..., 0]) of log_softmax + logsumexp
    (upstream/min_repro_strided_grad.py). Eager numerics are unchanged."""
    import sys
    import torch
    n = 0
    for mod in list(sys.modules.values()):
        f = vars(mod).get('log_vm_mix') if hasattr(mod, '__dict__') else None
        if callable(f) and getattr(f, '__name__', '') == 'log_vm_mix' and not getattr(f, '_cf_eager', False):
            g = torch.compiler.disable(f)
            g._cf_eager = True
            vars(mod)['log_vm_mix'] = g
            n += 1
    return n


def unapply(mdl):
    for name in ('nll', 'log_joint', 'encode'):
        if name in vars(mdl):
            delattr(mdl, name)
    if hasattr(mdl, 'top') and 'nll' in vars(mdl.top):
        delattr(mdl.top, 'nll')
    for _, h in _c2f_heads(mdl):
        if 'log_prob_xi' in vars(h):
            delattr(h, 'log_prob_xi')


def nll_canary(mdl, enc, geo, aux=0.0, tol=1e-3):
    """Start-of-run guard: compiled nll vs the eager class method on one batch (no grad). Returns the max |dNLL| over rows
    finite in both; raises if it exceeds tol or the non-finite pattern differs."""
    import torch
    with torch.no_grad():
        a, _ = type(mdl).nll(mdl, enc, geo, aux=aux)
        b, _ = mdl.nll(enc, geo, aux=aux)
    fa, fb = torch.isfinite(a), torch.isfinite(b)
    if not torch.equal(fa, fb):
        raise RuntimeError(f'compile canary: non-finite pattern differs ({int((fa != fb).sum())} rows)')
    d = float((a - b).abs()[fa].max()) if fa.any() else 0.0
    if d > tol:
        raise RuntimeError(f'compile canary: compiled nll differs from eager by {d:.3g} nats (> {tol})')
    return d


def counters():
    import torch
    from torch._dynamo.utils import counters as C
    out = {k: dict(v) for k, v in C.items() if k in ('stats', 'frames', 'recompiles', 'graph_break')}
    out['graph_break_total'] = int(sum(C.get('graph_break', {}).values()))
    try:
        ct = torch._dynamo.utils.compile_times(repr='raw')
        out['compile_s_total'] = float(sum(sum(v) for v in ct.values())) if isinstance(ct, dict) else None
    except Exception as e:  # noqa: BLE001
        out['compile_times_error'] = repr(e)
    return out
