"""UQ front E: install z' on a loaded G4 pair (C = TopoModel76 family, K = cfg65.PRET65B + K90 + K91). New file.

Nothing in the stock classes is edited; the install is per instance (K) or per class created here (C).

K. Every site that builds K's per-event vector calls `encoder.scalar(scalars)` (BRCEncoder.forward, chooser63.count_encode,
   pret65f.prefix_encode, pret65f._f65_encode_smp). install_k replaces that module by ZScalar, an nn.Sequential with the
   SAME children (state-dict keys unchanged), whose forward splits the scalars tensor:
       scalars [B, n0]            -> the stock Sequential, unchanged (stock rows, stock checkpoints, switches off)
       scalars [B, n0 + P]        -> stock(scalars[:, :n0]) + zk(z'), z' = zmap(payload)
   The payload P = [world index (float), dial vector (D), free z' (Z)] is appended to enc[5] by the patched batch builders
   (patch_builders), so z' travels with the rows through every builder, rebuild, chunking and the sampler.
C. ZTopo mixin (first in the MRO) on the C instance's class. nll(init, ...) and sample(init, ...) read the payload from
   init (zp_world, zp_dial, zp_free; topo76.init_features is patched to pass them through) and compute zc(z') [B, d] once;
   forward adds it to every input position (i1, i2, s, tokens). The value is scoped to the call (set and removed in a
   finally) and checked against the batch size at every forward.
Shared z'. One ZMap, registered on K only (K.zp_map); C holds an unregistered reference, so an optimiser over C's and K's
   parameters sees each parameter once. Its gradient gets both C's and K's loss.
"""
from __future__ import annotations

import types

import torch
import torch.nn as nn

from .zmap import Injection, ZMap, VERSION

PAYLOAD_KEYS = ('zp_world', 'zp_dial', 'zp_free', 'zp_sel', 'zp_sfac')
N_SEL = 4          # selection vocabulary: 0 inclusive (zero row, frozen), 1 CC = 'final state contains mu-, no nu_mu', 2-3 spare


# ============================================================================================== payload
def payload_width(zmap):
    return 1 + zmap.ndial + zmap.zdim


def pack(rows, zmap):
    """[B, P] float32 payload from the per-row columns (world [B], dial [B, 1, D], free [B, 1, Z] optional)."""
    w = rows['zp_world']
    B = len(w)
    dial = rows['zp_dial'].reshape(B, zmap.ndial).float()          # explicit widths: also valid for empty batches
    free = rows['zp_free'].reshape(B, zmap.zdim).float() if 'zp_free' in rows else torch.zeros(B, zmap.zdim, device=w.device)
    assert dial.shape[1] == zmap.ndial and free.shape[1] == zmap.zdim, (dial.shape, free.shape)
    return torch.cat((w.float()[:, None], dial, free), 1)


def unpack(p, zmap):
    D, Z = zmap.ndial, zmap.zdim
    assert p.shape[1] == 1 + D + Z, (p.shape, D, Z)
    return p[:, 0].round().long(), p[:, 1:1 + D], p[:, 1 + D:]


def z_of_payload(zmap, p):
    w, d, f = unpack(p, zmap)
    return zmap(w, d, f)


# ============================================================================================== K
class ZScalar(nn.Sequential):
    """The stock encoder.scalar Sequential (same children, same keys) + z' injection when the payload is present."""

    def forward(self, x):
        n0 = self[0].in_features
        if x.shape[-1] == n0:
            return super().forward(x)
        s = super().forward(x[..., :n0])
        zp = self.__dict__['_zp']                     # (zmap, injection); unregistered here, registered on K
        z = z_of_payload(zp[0], x[..., n0:].float()).to(s)
        return s + zp[1](z)


def install_k(k, zmap, seed=None):
    """K: zmap registered as k.zp_map, injection as k.zp_inj; encoder.scalar -> ZScalar. Returns the injection."""
    enc = k.encoder
    assert not isinstance(enc.scalar, ZScalar), "z' already installed on K"
    width = int(enc.scalar[-1].out_features)
    dev = enc.scalar[0].weight.device
    with torch.random.fork_rng(devices=[]):
        if seed is not None:
            torch.manual_seed(int(seed))
        inj = Injection(zmap.zdim, width).to(dev)
    k.add_module('zp_map', zmap.to(dev))
    k.add_module('zp_inj', inj)
    old = enc.scalar
    new = ZScalar(*list(old.children()))
    new.__dict__['_zp'] = (zmap, inj)
    enc.scalar = new
    k._zp_rec = dict(version=VERSION, zdim=zmap.zdim, ndial=zmap.ndial, k_width=width)
    return inj


# ============================================================================================== C
class ZTopo:
    """Mixin, first in the MRO of the C instance's class."""
    zp = True

    def _zp_call(self, init, fn, scoring=False):
        zm = self.__dict__['_zp_map']
        if 'zp_world' not in init:
            return fn()
        dev = self.cls.weight.device
        p = pack(init, zm).to(dev)
        zc = self.zp_inj(z_of_payload(zm, p).to(self.cls.weight))
        if 'zp_sel' in init:                              # selection on the final state (context S): C only
            zc = zc + self.zp_sel(init['zp_sel'].long().to(dev)).to(zc)
        saved = {k: self.__dict__.get(k) for k in ('_zp_now', '_zp_sfac')}
        self.__dict__['_zp_now'] = zc
        self.__dict__['_zp_sfac'] = init['zp_sfac'].to(dev).double() if (scoring and 'zp_sfac' in init) else None
        try:
            return fn()
        finally:
            for k, v in saved.items():
                if v is None:
                    self.__dict__.pop(k, None)
                else:
                    self.__dict__[k] = v

    def s_logpdf(self, hs, s):
        lps, inside = super().s_logpdf(hs, s)
        f = self.__dict__.get('_zp_sfac')
        if f is None:
            return lps, inside
        assert f.shape[0] == lps.shape[0], ("s factor batch != C batch", f.shape, lps.shape)
        return lps * f.to(lps), inside                    # per-row s-term factor: 0 grids / flux banks, w_s / w weighted-E

    def nll(self, init, *a, **kw):
        return self._zp_call(init, lambda: super(ZTopo, self).nll(init, *a, **kw), scoring=True)

    def sample(self, init, *a, **kw):
        return self._zp_call(init, lambda: super(ZTopo, self).sample(init, *a, **kw))

    def embed_prefix(self, cls_i, s, m):
        prefix, cf = super().embed_prefix(cls_i, s, m)
        zc = self.__dict__.get('_zp_now')
        if zc is None:
            return prefix, cf
        assert zc.shape[0] == prefix.shape[0], ("z' batch != C prefix batch", zc.shape, prefix.shape)
        return prefix + zc[:, None].to(prefix), cf

    def forward(self, prefix, cf, x_tok, feats):
        zc = self.__dict__.get('_zp_now')
        if zc is None or x_tok.shape[1] == 0:
            return super().forward(prefix, cf, x_tok, feats)
        # species / EOS token inputs get zc through the per-position additive stream that forward adds after s:
        # forward computes h[:, 2:] + cond(cf) + feat(feats); prefix positions 0..2 already carry zc (embed_prefix), so
        # add zc to positions 3.. by adding it to the token part of feats' linear term: done with a scoped wrapper of
        # self.feat (an nn.Linear, zero-initialised in stock C), which is called exactly once per forward.
        assert zc.shape[0] == prefix.shape[0], ("z' batch != C batch", zc.shape, prefix.shape)
        feat0 = self.feat
        L = prefix.shape[1] + x_tok.shape[1]

        def feat_z(f):
            out = feat0(f)                                  # [B, L - 2, d]: positions 2 .. L-1
            add = torch.zeros_like(out)
            add[:, 1:] = zc[:, None].to(out)                # positions 3 .. L-1 (position 2 = s, already in the prefix)
            return out + add

        self.__dict__['feat'] = feat_z                      # instance attribute shadows the registered module
        try:
            assert feats.shape[1] >= L - 2
            return super().forward(prefix, cf, x_tok, feats)
        finally:
            del self.__dict__['feat']


def install_c(c, zmap, seed=None):
    assert not getattr(c, 'zp', False), "z' already installed on C"
    d = int(c.cls.embedding_dim)
    dev = c.cls.weight.device
    with torch.random.fork_rng(devices=[]):
        if seed is not None:
            torch.manual_seed(int(seed))
        inj = Injection(zmap.zdim, d).to(dev)
    c.add_module('zp_inj', inj)
    sel = nn.Embedding(N_SEL, d, padding_idx=0).to(dev)
    nn.init.zeros_(sel.weight)                            # every selection starts as inclusive; row 0 stays zero (padding_idx)
    c.add_module('zp_sel', sel)
    c.__dict__['_zp_map'] = zmap
    base = type(c)
    c.__class__ = type(base.__name__ + 'Z', (ZTopo, base), dict(__module__=__name__))
    # night_draws.exact_topology installs nll / sample as INSTANCE methods (patched copies of the class's); they shadow the
    # mixin's, so wrap them in place (embed_prefix / forward are still looked up on the class by those copies).
    for name in ('nll', 'sample'):
        inst = c.__dict__.get(name)
        if inst is not None:
            def wrapped(init, *a, _f=inst, _sc=(name == 'nll'), **kw):
                return c._zp_call(init, lambda: _f(init, *a, **kw), scoring=_sc)
            c.__dict__[name] = wrapped
    c._zp_rec = dict(version=VERSION, zdim=zmap.zdim, c_width=d, wrapped_instance=[n for n in ('nll', 'sample') if n in c.__dict__])
    return inj


# ============================================================================================== builders
_PATCHED = {}


def patch_builders(zmap):
    """Route the payload from rows into C's init dict and K's enc[5]. Stock results where rows carry no payload."""
    import topo76
    import fastsc as FS
    import t29
    if _PATCHED:
        _PATCHED['zmap'][0] = zmap
        return
    box = [zmap]
    _PATCHED['zmap'] = box
    init0 = topo76.init_features

    def init_features(rows):
        out = init0(rows)
        if 'zp_world' in rows:
            for k in PAYLOAD_KEYS:
                if k in rows:
                    out[k] = rows[k]
        return out

    def with_payload(fn):
        def wrapped(m, table, rows, *a, **kw):
            bt, enc, Mb = fn(m, table, rows, *a, **kw)
            if 'zp_world' not in bt:
                return bt, enc, Mb
            p = pack(bt, box[0]).to(enc[5])
            return bt, enc[:5] + (torch.cat((enc[5], p), 1),), Mb
        wrapped._zp = True
        return wrapped

    _PATCHED['init_features'] = init0
    topo76.init_features = init_features
    for mod, name in ((FS, 'enc_inputs_mb'), (t29, 'enc_inputs')):
        f = getattr(mod, name)
        if not getattr(f, '_zp', False):
            _PATCHED[(mod.__name__, name)] = f
            setattr(mod, name, with_payload(f))


# ============================================================================================== one call on a loaded G4
def install_ctx(ctx, zmap, seed=7001):
    """Install z' on an OpenRemnant91 object (open_remnant91.integration.load_arm): K, C, the builders, and ctx's own
    captured K builder (built from the stock FS.enc_inputs_mb at load time). Returns (C injection, K injection)."""
    inj_k = install_k(ctx.k, zmap, seed=seed)
    inj_c = install_c(ctx.c, zmap, seed=seed + 1)
    patch_builders(zmap)
    kb0 = ctx.k_builder

    def k_builder(m, table, rows, width):
        bt, enc, M = kb0(m, table, rows, width)
        if 'zp_world' not in bt or enc[5].shape[1] != ctx.k.encoder.scalar[0].in_features:
            return bt, enc, M
        p = pack(bt, zmap).to(enc[5])
        return bt, enc[:5] + (torch.cat((enc[5], p), 1),), M

    ctx.k_builder = k_builder
    return inj_c, inj_k


def add_payload(rows, world, ndial, zdim, dial=None, free=None, sel=None, sfac=None):
    """Return rows + zp columns: world int or [B] tensor; dial [B, D] / None (zeros); free [B, Z] / None (zeros);
    sel [B] selection index (None: no column = inclusive); sfac [B] s-term factor (None: no column = stock s term)."""
    B = len(rows['W'])
    dev = rows['W'].device
    w = torch.full((B,), int(world), dtype=torch.long, device=dev) if not torch.is_tensor(world) else world.long().to(dev)
    d = torch.zeros(B, 1, ndial, device=dev) if dial is None else dial.reshape(B, 1, ndial).float().to(dev)
    f = torch.zeros(B, 1, zdim, device=dev) if free is None else free.reshape(B, 1, zdim).float().to(dev)
    out = dict(rows, zp_world=w, zp_dial=d, zp_free=f)
    if sel is not None:
        out['zp_sel'] = (torch.full((B,), int(sel), dtype=torch.long, device=dev) if not torch.is_tensor(sel) else sel.long().to(dev))
    if sfac is not None:
        out['zp_sfac'] = (torch.full((B,), float(sfac), dtype=torch.float64, device=dev) if not torch.is_tensor(sfac)
                          else sfac.double().to(dev))
    return out
