"""Free-z′ fits with Test 95's pinned solver (source_zp95, byte copy of source95; never edited). Front E, 23 Nov 2026.

The pinned drivers (gen93.py, drv93.py) call open_remnant91.integration.load_arm(ARM, dev). install() replaces that function, in
THIS process only, by a loader that:
  1. loads the M1 snapshot with z′ installed (zp.evalzp.load_zp; SC_ZP_SNAP, SC_ZP_REG);
  2. attaches the 16-number free parameter zmap.free_u, initial value from SC_ZP_Z0 (see z0_of) (zp.freefit.attach_free);
  3. freezes every K and C parameter except free_u (the solver collects requires_grad: K group = [free_u], C group = []);
  4. lifts the order chooser's detach (exact d(ce63)/dz′; zp.freefit.lift_chooser_detach) unless SC_ZP_LIFT=0;
  5. wraps ctx._row_identity / ctx.sample / ctx.score so every row set without payload columns gets the FREE-row payload
     (zp_world -1, dials 0; no zp_sel: inclusive; zp_sfac only if SC_ZP_SFAC is set, else the stock s term), so K and C read
     z′ = free_u everywhere;
  6. wraps fixed93.sample_fixed (gen93 --window pools) the same way: it bypasses ctx.sample and passes raw rows to C.
The ARM argument is ignored except for logging (the solver's own SC_P93_ARM must still name a file; point it at the snapshot).

SC_ZP_TRAIN (23-24 Nov): 'u' (default: only the 16 free z′ numbers, as before), 'weights' (the stock-architecture K and C weights
free, z′ modules frozen: z′ fixed at SC_ZP_Z0), 'weights_u' (weights and free_u). For a like-for-like stock fit set SC_ZP_LIFT=0 (the
stock solver has no lifted chooser path).
SC_ZP_WEIGHTS_FROM=<arm.pt> (24 Nov): after the M1 build, load the arm's K state ('state') and C state ('topo_ema') strictly: the
FITTED weights of a full-weight arm (and its free_u, which the K state carries), for its evaluation draws, a refreshed pool drawn
at the fitted point and the next round. Unset: the M1 snapshot's weights (z′ arms: set SC_ZP_Z0=<arm.pt> instead).
SC_ZP_Z0: 'mean' (mean of the trained label points, the proposal's default start), 'label:<registry tag>' (a label point, e.g.
label:tuneA), or a path to a .pt / .npy holding 16 numbers (a warm start, e.g. a previous arm's free_u)."""
from __future__ import annotations

import json
import os

import torch

from . import freefit as FF
from .install import add_payload

_STATE = {}


def z0_of(spec, zc, reg):
    zmap = zc.zmap
    tags = [w['tag'] for w in reg['worlds']]
    if spec in ('', 'mean'):
        trained = [i for i, w in enumerate(reg['worlds']) if not w.get('held_out')]
        lab = {}
        for i in trained:                                  # one entry per label (name, release, tune)
            w = reg['worlds'][i]
            lab.setdefault((w['name'], w['release'], w['tune']), i)
        return FF.label_mean(zmap, list(lab.values())), dict(z0='mean', labels=len(lab))
    if spec.startswith('label:'):
        t = spec.split(':', 1)[1]
        with torch.no_grad():
            z = zmap.label_z(torch.tensor([tags.index(t)], device=zmap.e_name.weight.device))[0].clone()
        return z, dict(z0=spec)
    v = torch.load(spec, map_location='cpu', weights_only=False) if spec.endswith('.pt') else torch.as_tensor(__import__('numpy').load(spec))
    if isinstance(v, dict):                                # a bare dict, or a solver arm (gn93.arm_object: K state under 'state')
        for d_ in (v, v.get('state') if isinstance(v.get('state'), dict) else {}):
            hit = d_.get('free_u', d_.get('zp_map.free_u'))
            if hit is not None:
                break
        assert hit is not None, f'SC_ZP_Z0={spec}: no free_u / zp_map.free_u at the top level or under state'
        v = hit
    return torch.as_tensor(v).float().reshape(-1), dict(z0=spec)


def _sfac():
    """SC_ZP_SFAC (23 Nov, superintendent's ruling for Step 2): unset / '' = the stock s term (no zp_sfac column, the earlier
    behaviour); a number f = every free row carries zp_sfac = f, i.e. C's s term x f in every score (0: s term OFF, the
    conditional-at-energy fit; sampling is unaffected, C draws s only with free_s and the pools fix the energy)."""
    v = os.environ.get('SC_ZP_SFAC', '')
    return None if v == '' else float(v)


_SFAC_TALLY = dict(rows=0, s_on=0, overridden=0, reported=False)


def _sfac_tally(out):
    """Count the free rows whose final payload has the s term ON (no zp_sfac column, or zp_sfac != 0); with SC_ZP_SFAC set the
    count must stay 0, else the run refuses (RuntimeError). One SFAC_CHECK line at the first call and at exit."""
    n = len(out['W'])
    on = n if 'zp_sfac' not in out else int((out['zp_sfac'] != 0).sum())
    _SFAC_TALLY['rows'] += n; _SFAC_TALLY['s_on'] += on
    if not _SFAC_TALLY['reported']:
        _SFAC_TALLY['reported'] = True
        import atexit
        atexit.register(_sfac_report)
        _sfac_report('first call')
    if _sfac() is not None and on:
        _sfac_report('REFUSED')
        raise RuntimeError(f'SFAC_CHECK REFUSED: {on} of {n} free rows carry the s term with SC_ZP_SFAC={_sfac()}')


def _sfac_report(when='exit'):
    t = _SFAC_TALLY
    print(f"SFAC_CHECK ({when}) SC_ZP_SFAC={_sfac()} free rows seen {t['rows']}, s term on {t['s_on']} "
          f"(fraction {t['s_on'] / max(t['rows'], 1):.6f}), payloads overridden {t['overridden']}", flush=True)


def _with_free(rows, zmap, dev=None):
    """Free-row payload. Rows WITHOUT payload get world -1 (+ zp_sfac if SC_ZP_SFAC is set). Rows that already carry a payload
    (pool tables keep their generation-time payload) are kept, except that with SC_ZP_SFAC set every FREE row (zp_world == -1)
    gets zp_sfac = SC_ZP_SFAC (override, 23 Nov: pools drawn before the switch carried no zp_sfac, so the switch was silently
    inactive on them). Labelled rows (zp_world >= 0) are never touched."""
    if not isinstance(rows, dict) or 'W' not in rows:
        return rows
    sf = _sfac()
    if 'zp_world' in rows:
        w = rows['zp_world']
        if not torch.is_tensor(w) or not bool((w == -1).all()):
            return rows
        out = rows
        if sf is not None and ('zp_sfac' not in rows or bool((rows['zp_sfac'] != sf).any())):
            out = dict(rows)
            out['zp_sfac'] = torch.full((len(rows['W']),), float(sf), dtype=torch.float64, device=rows['W'].device)
            _SFAC_TALLY['overridden'] += len(rows['W'])
    else:
        out = add_payload(rows, -1, zmap.ndial, zmap.zdim, sfac=sf)
    _sfac_tally(out)
    if dev is not None:
        out = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in out.items()}
    return out


def load_arm_zp(arm, dev):
    from .evalzp import load_zp
    snap, regp = os.environ['SC_ZP_SNAP'], os.environ['SC_ZP_REG']
    reg = json.load(open(regp))
    # load_zp imports open_remnant91.integration.load_arm at call time: with install() active that name is THIS function, so
    # without the swap below every call recursed, each level writing a 329 MB stripped snapshot to /tmp (tmpfs; OOM-killed
    # on the login node, 23 Nov port test). Run load_zp with the stock loader in place, then put the replacement back.
    import open_remnant91.integration as I
    cur = I.load_arm
    I.load_arm = getattr(I, '_load_arm_stock', cur)
    try:
        ctx, zc, info = load_zp(snap, regp, str(dev))
    finally:
        I.load_arm = cur
    z0, zinfo = z0_of(os.environ.get('SC_ZP_Z0', 'mean'), zc, reg)
    loaded = {('k', n): p.requires_grad for n, p in ctx.k.named_parameters()}
    loaded.update({('c', n): p.requires_grad for n, p in ctx.c.named_parameters()})
    FF.attach_free(zc.zmap, z0.to(zc.zmap.e_name.weight.device))
    wf = os.environ.get('SC_ZP_WEIGHTS_FROM', '')
    if wf:                                                 # a solver arm's FITTED K / C weights (full-weight arms: pools, rounds, evals)
        A_ = torch.load(wf, map_location='cpu', weights_only=False)
        dk = next(p.device for p in ctx.k.parameters())
        ctx.k.load_state_dict({k_: v_.to(dk) for k_, v_ in A_['state'].items()}, strict=True)
        ctx.c.load_state_dict({k_: v_.to(dk) for k_, v_ in A_['topo_ema'].items()}, strict=True)
        print(f'solverzp: K / C weights from {wf} (step {A_.get("step")}); free_u = {[round(float(x), 4) for x in zc.zmap.free_u[:4]]}...',
              flush=True)
        del A_
    mode = os.environ.get('SC_ZP_TRAIN', 'u')
    assert mode in ('u', 'weights', 'weights_u'), mode
    if mode == 'u':
        names = FF.freeze_all_but_free(ctx)
    else:
        names = _free_weights(ctx, loaded, with_u=(mode == 'weights_u'))
    lifted = FF.lift_chooser_detach() if os.environ.get('SC_ZP_LIFT', '1') == '1' else []
    zmap = zc.zmap
    ri0, sa0, sc0 = ctx._row_identity, ctx.sample, ctx.score
    ctx._row_identity = lambda source, *a, **kw: ri0(_with_free(source, zmap), *a, **kw)
    ctx.sample = lambda rows, *a, **kw: sa0(_with_free(rows, zmap, ctx.device), *a, **kw)
    ctx.score = lambda rows, *a, **kw: sc0(_with_free(rows, zmap, ctx.device), *a, **kw)
    ctx.zp_context = zc
    _wrap_fixed93(zmap)
    info = dict(info, zp=dict(snap=snap, reg=regp, trainable=names, lifted=lifted, arm_arg=arm, sfac=_sfac(), **zinfo,
                              z0_values=[round(float(x), 6) for x in z0.reshape(-1)]))
    _STATE.update(ctx=ctx, zc=zc)
    return ctx, info


def _free_weights(ctx, loaded, with_u=False):
    """SC_ZP_TRAIN = weights (FULL-WEIGHT fit, RUNCARD_FZ_FULLW.md): every K and C parameter that the loaded network had trainable
    (the stock-architecture weights) stays trainable, the z′ modules (zp_map incl. free_u, zp_inj, zp_sel) are frozen, so z′ is
    fixed at SC_ZP_Z0 (e.g. a label point); weights_u: the same plus free_u trainable. Returns the trainable names."""
    out = []
    for tag, m in (('k', ctx.k), ('c', ctx.c)):
        for n, p in m.named_parameters():
            zp = n.startswith('zp_') or '.zp_' in n
            on = (with_u and n.endswith('free_u')) or (not zp and loaded.get((tag, n), True))
            p.requires_grad_(bool(on))
            if on:
                out.append(f'{tag}.{n}')
    return out


def _wrap_fixed93(zmap):
    """Test 93's fixed-energy sampler (fixed93.sample_fixed, used by gen93 --window) takes the RAW cohort rows and calls
    c.sample(topo76.init_features(rows)) itself, not ctx.sample: without this wrapper C drew the topology with NO z′ (stock
    path, payload absent) while K (via ctx._row_identity) and the score saw the free z′, so lp0 was not the generation
    density (23 Nov port test). The wrapper adds the free-row payload to the rows first (fixed93 itself unchanged)."""
    try:
        import fixed93
    except ImportError:                                    # solver-only processes without the pinned pool sources: say so
        print('solverzp: fixed93 not importable, its sampler is NOT wrapped (fine for solves; pools need source_zp95 on sys.path)',
              flush=True)
        return
    f0 = getattr(fixed93, '_sample_fixed_stock', fixed93.sample_fixed)
    fixed93._sample_fixed_stock = f0

    def sample_fixed(ctx, rows, seed):
        return f0(ctx, _with_free(rows, zmap), seed)
    fixed93.sample_fixed = sample_fixed


def install():
    """Replace open_remnant91.integration.load_arm in this process (idempotent)."""
    import open_remnant91.integration as I
    if getattr(I.load_arm, '_zp', False):
        return
    load_arm_zp._zp = True
    I._load_arm_stock = I.load_arm
    I.load_arm = load_arm_zp
