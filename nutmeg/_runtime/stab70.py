"""Test 70 (DESIGN70) model-side stabilisers. Applied by trainsc65 (switches SC_RMS70 / SC_TANH70 / SC_DMAX70, recorded in the
contract as 't70') and by cfg65.build_eval (contract 't70'), so training, validation, evaluation and sampling run the same code.

M1 (rms): every module that reads the GRU state g or the role-shifted state gt = g + offset normalises those features with a
    parameter-free RMS norm. The first Linear of each such module is switched to RMSInLinear (same object, same parameters and
    names). gt / g readers (see pret31 / pret59 call sites; the state is always the first `gru` input features):
      head_z   (z MoL; input = g)                         head_c (t-code MoL; c_input = [g, fourier(z), logY, 0])
      xi_head  (xi C2F; its mlp input = [g, window, ...]) phi_flow (azimuth spline conditioner; [g, fourier(z), c, refw])
      phi_head (vM azimuth, used only when phi_flow is off) xin59 (composite excess input; [gt, sig means, sig, xfeat])
    Chain splits pass g, group splits gt (pret59._grole): both are normalised the same way.
M2 (tanh): role offset = tanh(role59([g, role])) (shadow pret59._grole reads mdl.t70_tanh).
M4 (dmax): spline knot slopes soft-capped to [1e-3, dmax] with d(raw 0) = 1 (shadow pret59.flow_raw / _tflow_raw read
    mdl.t70_dmax). Done by rewriting the slope entries of the conditioner output so that flow30's own map (1e-3 + softplus)
    returns the capped slope; flow30 itself is untouched (it is imported before the source directory is on sys.path)."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

M1_MODULES = ('head_z', 'head_c', 'xi_head', 'phi_flow', 'phi_head', 'xin59')
MIN_D = 1e-3                                   # flow30.MIN_D
C0 = math.log(math.expm1(1 - MIN_D))           # flow30: raw 0 -> derivative 1
P_CAP = 4                                      # sharpness of the soft cap (nearly the identity below dmax / 3)


def rms(x, eps=1e-6):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps)


class RMSInLinear(nn.Linear):
    """nn.Linear whose first n_norm70 input features are RMS-normalised before the matmul. No new parameters."""

    def forward(self, x):
        n = self.n_norm70
        x = rms(x) if n >= x.shape[-1] else torch.cat((rms(x[..., :n]), x[..., n:]), -1)
        return F.linear(x, self.weight, self.bias)


def _first_linear(mod):
    if isinstance(mod, nn.Linear):
        return mod
    if hasattr(mod, 'mlp'):                    # C2F head: its mlp reads [context, ...]
        mod = mod.mlp
    if isinstance(mod, nn.Sequential) and isinstance(mod[0], nn.Linear):
        return mod[0]
    raise TypeError(f'no first Linear in {type(mod)}')


def install_rms(mdl):
    """M1: switch the first Linear of every g / gt reader to RMSInLinear (in place). Returns {module: normalised features}."""
    G = mdl.gru.hidden_size
    done = {}
    for name in M1_MODULES:
        mod = getattr(mdl, name, None)
        if mod is None:
            continue
        lin = _first_linear(mod)
        assert lin.in_features >= G, (name, lin.in_features, G)
        if not isinstance(lin, RMSInLinear):
            lin.__class__ = RMSInLinear
        lin.n_norm70 = G
        done[name] = G
    return done


def slope_cap(d, dmax, p=P_CAP):
    """Smooth monotone cap of slopes d >= 1e-3 into (1e-3, dmax], with slope_cap(1) = 1 exactly."""
    u = (d / dmax).clamp(max=1e60)
    return d * ((1 + dmax ** -p) / (1 + u ** p)) ** (1.0 / p)


def cap_raw(raw, K, L, dmax):
    """Conditioner output [..., n_params] -> the same with every layer's K slope entries rewritten so that flow30's map
    1e-3 + softplus(r + C0) returns slope_cap(original slope). float64 (flow30 computes in float64 anyway)."""
    r = raw.double()
    idx = torch.cat([torch.arange(l * 3 * K + 2 * K, l * 3 * K + 3 * K, device=r.device) for l in range(L)])
    rd = r.index_select(-1, idx)
    d = slope_cap(MIN_D + F.softplus(rd + C0), dmax)
    y = (d - MIN_D).clamp_min(1e-300)
    rn = y + torch.log(-torch.expm1(-y)) - C0      # softplus^-1(y) - C0
    return r.index_copy(-1, idx, rn)


def install(mdl, cfg):
    """Apply a 't70' record {rms, tanh, dmax} to a model (training or evaluation). Returns what was applied."""
    out = {}
    if cfg.get('rms'):
        out['rms'] = install_rms(mdl)
    mdl.t70_tanh = bool(cfg.get('tanh'))
    mdl.t70_dmax = float(cfg.get('dmax') or 0.0)
    out.update(tanh=mdl.t70_tanh, dmax=mdl.t70_dmax)
    return out


def wd_params(mdl, mods):
    """M3: the weight matrices (dim >= 2, not embeddings) of the named top-level modules, with their names."""
    emb = {id(m.weight) for m in mdl.modules() if isinstance(m, nn.Embedding)}
    return [(n, p) for n, p in mdl.named_parameters() if n.split('.')[0] in mods and p.dim() >= 2 and id(p) not in emb]


def aux_cos(p, aux_lambda=0.3, end=0.3):
    """M5: aux weight lambda(p) = aux_lambda * (1 + cos(pi p / end)) / 2 for p < end, else 0."""
    return aux_lambda * 0.5 * (1 + math.cos(math.pi * p / end)) if p < end else 0.0
