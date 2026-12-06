"""Test 65 build checks (CPU, login node / CPU node) -> results/CHECKS65_T.json. Each section runs in its own process (the
switches are read when cfg65 registers the configs):
    python check65.py all          runs every section below in subprocesses and merges results/CHECKS65_T.json
  REF    O65A with every Test 65 switch off == the O1 ref build (M0fRgEWTO63, trunk w2 d2, heads w2, seed 1): state dict bitwise,
         identical SC_MUP multipliers, same parameter names / order
  CH512  SC_CH_HIDDEN=512: every tensor outside ch63 bitwise the O1 ref's (fork_rng-seeded chooser); chooser shapes
  TF     SC_AUX_HEADS=1 (chooser 256 so the two models are bitwise equal): one teacher-forced batch (val rows, S0C parse, object
         order) through trainsc64's path (M0fRgEWTO63, aux attached) and the heads-only path (O65A):
           loss values equal at lambda = 0 and lambda = 0.3 (float tolerance);
           gradients: heads (incl. sig, pair body, cluster, TR) equal to trainsc64's WITH the aux; trunk (encoder, step, role,
           GRU) equal to trainsc64's WITHOUT the aux; routers / chooser / composites equal in both;
           the aux term alone (lambda * aux65_sum) gives the trunk exactly zero gradient
  CHAN   SC_NO_CLUSTER=1 SC_NO_TR=1 (+ heads-only, chooser 512), O65B on the VOC62 vocabulary until VOC65 lands: TF batch finite,
         router columns = 1 + M (no cluster / TR), aux finite; CPU sampler smoke (no cluster / TR channel codes 4 / 5)
  PARSE  bld65 with pi_line = 1 on exactly S0C's chosen groups (a synthetic S0P sidecar built from the S0C val sidecar)
         reproduces A's parse: g61_top / g61_sub equal to bld61.side_groups', then identical object order and chooser steps
  STREAM the batch builder end to end (CPU, one training shard, SC_NSHARDS=1): the stream producer of A (S0C sidecars, as
         procbuild64) and of B (bld65 on synthetic S0P sidecars with pi = 1, SYNTH dir from synth65.py) draw the same rows and
         give identical encoder inputs, geometry and chooser steps (sections STREAM_A / STREAM_B write the batches)
  PARAMS parameter counts per arm (A, B; C, D once F's class exists)"""
import json
import os
import subprocess
import sys

R0 = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
HERE = os.path.dirname(os.path.abspath(__file__))
OUTD = os.path.join(os.path.dirname(HERE), 'results')
OUT = os.path.join(OUTD, 'CHECKS65_T.json')
BASE_ENV = dict(SC_T=R0 + '/test46_scaling_speed', SC_T52=R0 + '/test52_trainer_speed', SC_CH62='0', SC_XSCLS62='1',
                SC_SIG61=R0 + '/test61_parsed_composites/s12/results/SIG61.json',
                SC_VOC62=R0 + '/test62_signature_first/results/VOC62.json', T29_DEVICE='cpu', T23_INV=R0,
                T21C_PREP=R0 + '/test21c_brc_stage_a_gpu/prep', T32_DATA=R0 + '/test32_nested_decays/data',
                SC_TR52='1', SC_PRET52='1', SC_IDX52='1', SC_NODES52='1', PYTHONDONTWRITEBYTECODE='1')
SECTIONS = dict(
    REF=dict(SC_CONFIG='O65A'),
    CH512=dict(SC_CONFIG='O65A', SC_CH_HIDDEN='512'),
    TF=dict(SC_CONFIG='O65A', SC_AUX_HEADS='1'),
    CHAN=dict(SC_CONFIG='O65B', SC_AUX_HEADS='1', SC_CH_HIDDEN='512', SC_NO_CLUSTER='1', SC_NO_TR='1'),
    PARSE=dict(SC_CONFIG='O65A', SC_PARSE65_STUB='1'),
    STREAM_A=dict(SC_CONFIG='O65A', SC_NSHARDS='1'),
    STREAM_B=dict(SC_CONFIG='O65B', SC_NSHARDS='1', SC_NO_CLUSTER='1', SC_NO_TR='1'),
    STREAM=dict(SC_CONFIG='O65A'),
    STREAM_BS0C=dict(SC_CONFIG='O65B', SC_NSHARDS='1', SC_NO_CLUSTER='1', SC_NO_TR='1', SC_PARSE65_PI='s0c', REAL65='1'),
    STREAM_S0C=dict(SC_CONFIG='O65A', CMP65='BS0C'),
    REALB=dict(SC_CONFIG='O65B', SC_NSHARDS='1', SC_NO_CLUSTER='1', SC_NO_TR='1', SC_AUX_HEADS='1', SC_CH_HIDDEN='512',
               REAL65='1', VOC65='1'),
    PARAMS=dict(SC_CONFIG='O65A', SC_AUX_HEADS='1', SC_CH_HIDDEN='512'),
    TFG=dict(SC_CONFIG='O65A', SC_AUX_HEADS='gate'),
    TFGB=dict(SC_CONFIG='O65B', SC_AUX_HEADS='gate', SC_NO_CLUSTER='1', SC_NO_TR='1'),
    TFGC=dict(SC_CONFIG='O65C', SC_AUX_HEADS='gate', SC_CH_HIDDEN='512'),
    TFGD=dict(SC_CONFIG='O65D', SC_AUX_HEADS='gate', SC_CH_HIDDEN='512', SC_NO_CLUSTER='1', SC_NO_TR='1'))
TRUNK = ('encoder', 'step', 'role', 'gru')
ROUTER = ('ptr', 'ptr0', 'ptr_tr')
CHOOSER = ('ch63', 'ch65')
COMPOSITE = ('xs_head', 'xin59', 'role59', 'xcls62', 'rtr62')


def group(n):
    t = n.split('.')[0]
    for k, v in (('trunk', TRUNK), ('router', ROUTER), ('chooser', CHOOSER), ('composite', COMPOSITE)):
        if t in v:
            return k
    return 'heads'


def run_all():
    res = json.load(open(OUT)) if os.path.exists(OUT) else {}
    for sec, env in SECTIONS.items():
        e = dict(os.environ)
        for k in list(e):
            if k.startswith('SC_AUX') or k in ('SC_CH_HIDDEN', 'SC_NO_CLUSTER', 'SC_NO_TR', 'SC_PARSE65', 'SC_PARSE65_STUB'):
                e.pop(k)
        e.update(BASE_ENV); e.update(env)
        print('==', sec, env, flush=True)
        p = subprocess.run([sys.executable, os.path.abspath(__file__), sec], env=e, capture_output=True, text=True)
        out = [l for l in p.stdout.splitlines() if l.startswith('RESULT ')]
        if p.returncode != 0 or not out:
            res[sec] = dict(ok=False, error=(p.stderr or '')[-3000:])
        else:
            res[sec] = json.loads(out[-1][len('RESULT '):])
        print(sec, 'ok' if res[sec].get('ok') else 'FAIL', json.dumps(res[sec])[:600], flush=True)
        json.dump(res, open(OUT, 'w'), indent=1)
    print('CHECKS65 ->', OUT)


# ================================================================================================ shared setup (one section)
def setup():
    sys.path.insert(0, HERE)
    import torch
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
    import trainsc65 as T
    assert os.path.dirname(os.path.abspath(T.__file__)) == HERE
    return T


def installs(T, C):
    """The trainer's geometry / model-class install sequence (trainsc65.main, FAST switches of the launch)."""
    import fastsc as FS
    import geofast33 as GF
    import pret31
    import pret32
    GF.install([pret31, pret32])
    import rec49
    rec49.install_geometry(GF)
    import en50
    en50.install_geometry(GF)
    import nodes52
    nodes52.install()
    import cfg65
    cfg65.install_geometry_pre(GF, T.CONFIG)
    import bld62
    bld62.STRUCT_ONLY = False
    bld62.install_geometry(GF)
    import bld63
    bld63.install(FS, GF)
    cfg65.install_geometry(FS, GF, T.CONFIG)
    import tr52
    tr52.install_geometry(GF)
    import pret52
    pret52.install(C)
    import geoidx52
    geoidx52.install_geometry(GF)
    pret52.install_idx(C)
    import cfg62
    cfg62.install(C)
    import cfg63
    cfg63.install(C)
    cfg65.install(C)
    return FS, GF


def val_batch(T, C, FS, GF, m, table, n_grp=192, n_plain=64, parse=None):
    """One teacher-forced batch of validation rows (S0C parse, object order): n_grp rows with groups + n_plain without."""
    import torch
    import bld61
    import bld63
    import train33 as T33
    val = T33.load('val.pt', 'cpu', order=C.order_of(T.CONFIG))
    tops, subs, _ = bld61.side_groups(bld61.side_path('val.pt', 'val'), len(val['p']))
    val['g61_top'] = torch.from_numpy(tops); val['g61_sub'] = torch.from_numpy(subs)
    has = (val['g61_top'] != 0).any(1)
    idx = torch.cat((has.nonzero().flatten()[:n_grp], (~has).nonzero().flatten()[:n_plain]))
    rows = {k: v[idx] for k, v in val.items() if torch.is_tensor(v)}
    rows, st = bld63.reorder_rows(rows)
    Mb = int(rows['slot_mask'].sum(1).max())
    bt, enc, Mb = FS.enc_inputs_mb(m, table, rows, Mb)
    geo = GF.geometry(bt, Mb, C.rule_of(T.CONFIG), switch=C.switch_of(T.CONFIG))
    return bt, enc, Mb, geo, dict(rows=len(idx), rows_grp=int(has[idx].sum()), reorder=st)


def build(T, config, seed=1):
    T.CONFIG = config
    import t29
    m, table = t29.build_m('cpu')
    mdl, _ = T.build_model(m, 2, 2, seed=seed, head_width=2)
    import cfg33 as C
    if C.CONFIGS[config].get('cmp62'):
        import cfg62
        cfg62.attach_species(mdl, 'cpu')
    return mdl, m, table


# ================================================================================================ sections
def sec_ref():
    T = setup()
    import torch
    a, m, _ = build(T, 'M0fRgEWTO63')
    ma = T.mup_mults(a, m, 2, 1)
    b, _, _ = build(T, 'O65A')
    mb = T.mup_mults(b, m, 2, 1)
    sa, sb = a.state_dict(), b.state_dict()
    same = list(sa) == list(sb) and all(torch.equal(sa[k], sb[k]) for k in sa)
    names = [n for n, _ in a.named_parameters()] == [n for n, _ in b.named_parameters()]
    return dict(ok=bool(same and names and ma == mb), state_bitwise=same, n_tensors=len(sa), param_names_same=names,
                mup_multipliers_same=ma == mb, class_ref=type(a).__module__ + '.' + type(a).__name__,
                class_o65a=type(b).__module__ + '.' + type(b).__name__, aux_heads=b.aux_heads, ch_hidden=b.ch_hidden)


def sec_ch512():
    T = setup()
    import torch
    a, m, _ = build(T, 'M0fRgEWTO63')
    b, _, _ = build(T, 'O65A')
    sa, sb = a.state_dict(), b.state_dict()
    other = [k for k in sa if not k.startswith('ch63.')]
    same_other = list(other) == [k for k in sb if not k.startswith('ch63.')] and all(torch.equal(sa[k], sb[k]) for k in other)
    shapes = {k: list(v.shape) for k, v in sb.items() if k.startswith('ch63.')}
    zero_out = bool((b.ch63.species.weight == 0).all() and (b.ch63.extra.weight == 0).all())
    mb = T.mup_mults(b, m, 2, 1)
    return dict(ok=bool(same_other and b.ch63.trunk[0].out_features == 512 and zero_out), non_chooser_bitwise=same_other,
                chooser_shapes=shapes, chooser_out_layers_zero=zero_out,
                chooser_mup={k: round(v, 4) for k, v in mb.items() if k.startswith('ch63.')},
                params_ch63=sum(p.numel() for n, p in b.named_parameters() if n.startswith('ch63.')))


def _grads(mdl, enc, geo, aux, B):
    import torch
    mdl.zero_grad(set_to_none=True)
    tot, out = mdl.nll(enc, geo, aux=aux)
    ok = geo['row_ok'] & torch.isfinite(tot)
    L = torch.where(ok, tot, torch.zeros_like(tot)).sum() / B
    L.backward()
    g = {n: (p.grad.detach().clone() if p.grad is not None else torch.zeros_like(p)) for n, p in mdl.named_parameters()}
    return float(L), tot.detach().clone(), out, g


def _cmp(ga, gb, names):
    import torch
    num = sum(float((ga[n] - gb[n]).double().pow(2).sum()) for n in names)
    den = sum(float(gb[n].double().pow(2).sum()) for n in names)
    mx = max((float((ga[n] - gb[n]).abs().max()) for n in names), default=0.0)
    return dict(rel_l2=(num / den) ** 0.5 if den > 0 else (0.0 if num == 0 else float('inf')), max_abs=mx, norm=den ** 0.5,
                n=len(names))


def sec_tf():
    T = setup()
    import torch
    import cfg33 as C
    FS, GF = installs(T, C)
    X, m, table = build(T, 'M0fRgEWTO63')
    Y, _, _ = build(T, 'O65A')
    assert all(torch.equal(a_, b_) for a_, b_ in zip(X.state_dict().values(), Y.state_dict().values()))
    X.train(); Y.train()
    T.CONFIG = 'O65A'
    bt, enc, Mb, geo, info = val_batch(T, C, FS, GF, m, table)
    B = enc[0].shape[0]
    lam = torch.full((), 0.3, dtype=torch.float64)
    LX0, tX0, _, gX0 = _grads(X, enc, geo, 0.0, B)
    LY0, tY0, _, gY0 = _grads(Y, enc, geo, 0.0, B)
    LXl, tXl, _, gXl = _grads(X, enc, geo, lam, B)
    LYl, tYl, oY, gYl = _grads(Y, enc, geo, lam, B)
    names = [n for n, _ in Y.named_parameters()]
    G = {}
    for n in names:
        G.setdefault(group(n), []).append(n)
    # the aux term alone on the heads-only path: no trunk gradient at all
    Y.zero_grad(set_to_none=True)
    t0, o0 = Y.nll(enc, geo, aux=0.0)
    S = Y.aux65_sum(enc, geo, o0)
    okS = geo['row_ok'] & torch.isfinite(S)
    (0.3 * torch.where(okS, S, torch.zeros_like(S)).sum() / B).backward()
    trunk_aux = {n: (0.0 if p.grad is None else float(p.grad.abs().max())) for n, p in Y.named_parameters() if group(n) == 'trunk'}
    heads_aux = sum(float(p.grad.double().pow(2).sum()) for n, p in Y.named_parameters() if group(n) == 'heads' and p.grad is not None) ** 0.5
    router_aux = {n: (0.0 if p.grad is None else float(p.grad.abs().max())) for n, p in Y.named_parameters() if group(n) == 'router'}
    aux_old = (tXl - tX0)[geo['row_ok']].double() / 0.3
    aux_new = S.detach()[geo['row_ok']].double()
    res = dict(batch=info, B=B, loss=dict(lambda0=dict(trainsc64=LX0, heads_only=LY0, abs_diff=abs(LX0 - LY0)),
                                         lambda03=dict(trainsc64=LXl, heads_only=LYl, abs_diff=abs(LXl - LYl))),
               aux_sum=dict(per_row_max_abs_diff=float((aux_old - aux_new).abs().max()), mean=float(aux_new.mean())),
               grads=dict(
                   lambda0_all_equal=_cmp(gY0, gX0, names),
                   heads_vs_trainsc64_with_aux=_cmp(gYl, gXl, G['heads']),
                   trunk_vs_trainsc64_without_aux=_cmp(gYl, gX0, G['trunk']),
                   trunk_trainsc64_aux_effect=_cmp(gXl, gX0, G['trunk']),
                   heads_aux_effect=_cmp(gXl, gX0, G['heads']),
                   router_vs_trainsc64=_cmp(gYl, gXl, G['router']),
                   chooser_vs_trainsc64=_cmp(gYl, gXl, G['chooser']),
                   composite_vs_trainsc64=_cmp(gYl, gXl, G.get('composite', []))),
               aux_only=dict(trunk_max_abs_grad=max(trunk_aux.values()), router_max_abs_grad=max(router_aux.values()),
                             heads_grad_norm=heads_aux),
               groups={k: len(v) for k, v in G.items()})
    g_ = res['grads']
    tol = 1e-4
    res['ok'] = bool(res['loss']['lambda0']['abs_diff'] == 0.0 and res['loss']['lambda03']['abs_diff'] < 1e-6 * abs(LXl)
                     and g_['lambda0_all_equal']['rel_l2'] == 0.0
                     and g_['heads_vs_trainsc64_with_aux']['rel_l2'] < tol and g_['trunk_vs_trainsc64_without_aux']['rel_l2'] < tol
                     and g_['trunk_trainsc64_aux_effect']['rel_l2'] > 100 * tol
                     and g_['router_vs_trainsc64']['rel_l2'] < tol and g_['chooser_vs_trainsc64']['rel_l2'] < tol
                     and g_['composite_vs_trainsc64']['rel_l2'] < tol
                     and res['aux_only']['trunk_max_abs_grad'] == 0.0 and res['aux_only']['router_max_abs_grad'] == 0.0
                     and res['aux_only']['heads_grad_norm'] > 0)
    return res


def sec_tfg():
    """Gate variant (SC_AUX_HEADS=gate) against the second-pass version on the same model and batch (aux_mode toggled), and
    against trainsc64's semantics (A: vs the O1 model with the aux attached / without it)."""
    T = setup()
    import torch
    import cfg33 as C
    FS, GF = installs(T, C)
    cfg = T.CONFIG
    Y, m, table = build(T, cfg)
    assert Y.aux_mode == 'gate'
    Y.train()
    bt, enc, Mb, geo, info = val_batch(T, C, FS, GF, m, table)
    B = enc[0].shape[0]
    lam = torch.full((), 0.3, dtype=torch.float64)
    LG, tG, oG, gG = _grads(Y, enc, geo, lam, B)
    Y.aux_mode = 'pass2'
    LP, tP, oP, gP = _grads(Y, enc, geo, lam, B)
    Y.aux_mode = 'gate'
    names = [n for n, _ in Y.named_parameters()]
    G = {}
    for n in names:
        G.setdefault(group(n), []).append(n)
    res = dict(config=cfg, batch=info, loss=dict(gate=LG, pass2=LP, abs_diff=abs(LG - LP)),
               rows_max_abs_diff=float((tG - tP).abs().max()),
               grads={k: _cmp(gG, gP, v) for k, v in G.items()}, grads_all=_cmp(gG, gP, names))
    if cfg == 'O65A':                                   # and against trainsc64's model (bitwise-equal init)
        X, _, _ = build(T, 'M0fRgEWTO63'); X.train()
        T.CONFIG = cfg
        _, _, _, gX0 = _grads(X, enc, geo, 0.0, B)
        _, _, _, gXl = _grads(X, enc, geo, lam, B)
        res['vs_trainsc64'] = dict(heads_vs_with_aux=_cmp(gG, gXl, G['heads']), trunk_vs_without_aux=_cmp(gG, gX0, G['trunk']),
                                   router_vs=_cmp(gG, gXl, G['router']), chooser_vs=_cmp(gG, gXl, G['chooser']))
    tol = 1e-5
    res['ok'] = bool(res['loss']['abs_diff'] < 1e-9 * abs(LP) and all(v['rel_l2'] < tol for v in res['grads'].values()))
    return res


def sec_chan():
    T = setup()
    import torch
    import cfg33 as C
    FS, GF = installs(T, C)
    Y, m, table = build(T, 'O65B')
    Y.train()
    bt, enc, Mb, geo, info = val_batch(T, C, FS, GF, m, table)
    B = enc[0].shape[0]
    lam = torch.full((), 0.3, dtype=torch.float64)
    L, tot, out, g = _grads(Y, enc, geo, lam, B)
    M = out['Lg'].shape[1]
    cl_heads = [n for n in g if n.split('.')[0] in ('pair_in_cl', 'pair_in_tr', 'tr_e', 'tr_o', 'tr_bit', 'qout_head', 'ptr_tr')]
    dead = {n: float(g[n].abs().max()) for n in cl_heads}
    res = dict(batch=info, loss=L, finite_rows=int(torch.isfinite(tot).sum()), rows=B, Lg_cols=int(out['Lg'].shape[-1]), M=M,
               aux_finite=bool(torch.isfinite(out['aux65']).all()), grad_finite=all(bool(torch.isfinite(v).all()) for v in g.values()),
               removed_channel_heads_max_grad=max(dead.values()) if dead else None, clusters=Y.clusters, no_tr=Y.no_tr)
    # CPU sampler smoke: 48 val rows, no cluster (code 4) / TR (code 5) emissions
    try:
        import t29
        import train33 as T33
        import pret63c as PC
        val = T33.load('val.pt', 'cpu', order=C.order_of(T.CONFIG))
        tab = {k: v[:48] for k, v in val.items() if torch.is_tensor(v)}
        bt2, enc2, Mb2 = t29.enc_inputs(m, table, tab, torch.arange(48))
        ch = C.chart(bt2, Mb2)
        g1, g2 = torch.Generator().manual_seed(651), torch.Generator().manual_seed(658)
        g3 = torch.Generator().manual_seed(651 + PC.SEED_C63)
        Y.eval()
        with torch.no_grad():
            p, s = Y.sample(enc2, ch, g1, g2, gen_c63=g3)
        chn = s.get('channel')
        codes = sorted(set(int(x) for x in chn.flatten().tolist())) if chn is not None else None
        res['sampler'] = dict(rows=48, fail=int(s['fail'].sum()) if 'fail' in s else None, channel_codes=codes,
                              finite=bool(torch.isfinite(p[~torch.isnan(p)]).all()))
        res['sampler']['ok'] = codes is not None and 4 not in codes and 5 not in codes
    except Exception as ex:                                       # report, do not hide
        import traceback
        res['sampler'] = dict(ok=False, error=traceback.format_exc()[-1500:])
    res['ok'] = bool(res['finite_rows'] == B and res['Lg_cols'] == 1 + M and res['aux_finite'] and res['grad_finite']
                     and (res['removed_channel_heads_max_grad'] or 0.0) == 0.0 and res['sampler'].get('ok'))
    return res


def sec_parse():
    """Synthetic S0P sidecar from the S0C val sidecar (each S0C group one candidate, pi = 1, inner groups as level-1
    candidates referenced by their parent) -> bld65 draw == bld61.side_groups, then the same object order / steps."""
    T = setup()
    import numpy as np
    import torch
    import bld61
    import bld63
    import cfg33 as C
    FS, GF = installs(T, C)
    tmp = os.path.join(OUTD, 'check65_parse_tmp')
    os.makedirs(os.path.join(tmp, 'parse'), exist_ok=True)
    z = np.load(bld61.side_path('val.pt', 'val'))
    R = int(len(z['row_ptr']) - 1)
    g_row = z['g_row'].astype(np.int64); par = z['g_parent'].astype(np.int64); gid = z['g_gid'].astype(np.int64)
    msk = z['g_mask'].astype(np.uint64); fst = z['g_first'].astype(np.int64)
    o = np.lexsort((fst, g_row)); g_row, par, gid, msk, fst = g_row[o], par[o], gid[o], msk[o], fst[o]
    ptr = np.zeros(R + 1, np.int64); np.add.at(ptr, g_row + 1, 1); ptr = np.cumsum(ptr)
    loc = np.arange(len(g_row)) - ptr[g_row]
    key = {(int(r), int(g)): int(l) for r, g, l in zip(g_row, gid, loc)}
    inner = np.full((len(g_row), 3), -1, np.int64); nin = np.zeros(len(g_row), np.int64)
    for i in np.nonzero(par >= 0)[0]:
        pi_ = int(ptr[g_row[i]]) + key[(int(g_row[i]), int(par[i]))]
        if nin[pi_] < 3:
            inner[pi_, nin[pi_]] = loc[i]; nin[pi_] += 1
    level = np.where(nin > 0, 2, 1).astype(np.int8)
    np.savez(os.path.join(tmp, 'parse', 'val__val.npz'), c_ptr=ptr, c_row=g_row.astype(np.int32), c_mask=msk, c_level=level,
             c_inner=inner.astype(np.int16), c_bump=np.zeros(len(g_row), np.int16), c_vclass=np.full(len(g_row), -1, np.int16),
             c_pi=np.ones(len(g_row), np.float32), c_s=np.ones(len(g_row), np.float32), row_H=np.zeros(R, np.float32))
    os.environ['SC_PARSE65'] = tmp
    import importlib
    import bld65
    importlib.reload(bld65)
    import train33 as T33
    val = T33.load('val.pt', 'cpu', order=C.order_of(T.CONFIG))
    tops, subs, _ = bld61.side_groups(bld61.side_path('val.pt', 'val'), len(val['p']))
    A = dict(val, g61_top=torch.from_numpy(tops), g61_sub=torch.from_numpy(subs))
    Bv = bld65.attach_table(dict(val), 'val.pt', 'val', 'cpu')
    Bd = bld65.with_parse(Bv, bld65.VAL_CODE)
    eq_top = bool(torch.equal(Bd['g61_top'], A['g61_top'])); eq_sub = bool(torch.equal(Bd['g61_sub'], A['g61_sub']))
    # set equality per row (order-free), for diagnosis if the arrays differ
    def sets(t, s):
        return [sorted((int(t[b, k]), tuple(sorted(int(x) for x in s[b, k] if int(x)))) for k in range(t.shape[1]) if int(t[b, k]))
                for b in range(t.shape[0])]
    eq_sets = sets(Bd['g61_top'], Bd['g61_sub']) == sets(A['g61_top'], A['g61_sub'])
    has = (A['g61_top'] != 0).any(1)
    idx = torch.cat((has.nonzero().flatten()[:256], (~has).nonzero().flatten()[:64]))
    ra, sa = bld63.reorder_rows({k: v[idx] for k, v in A.items() if torch.is_tensor(v)})
    rb, sb = bld63.reorder_rows({k: v[idx] for k, v in Bd.items() if torch.is_tensor(v)})
    eq_rows = all(torch.equal(ra[k], rb[k]) for k in ra if k in rb) and set(ra) == set(rb)
    T.CONFIG = 'O65A'
    import t29
    m, table = t29.build_m('cpu')
    Mb = int(ra['slot_mask'].sum(1).max())
    bta, _, _ = FS.enc_inputs_mb(m, table, ra, Mb); btb, _, _ = FS.enc_inputs_mb(m, table, rb, Mb)
    ga = GF.geometry(bta, Mb, C.rule_of('O65A'), switch=False); gb = GF.geometry(btb, Mb, C.rule_of('O65A'), switch=False)
    oa, ob = ga['c63o'], gb['c63o']
    eq_steps = all((torch.equal(oa[k], ob[k]) if torch.is_tensor(oa[k]) else oa[k] == ob[k]) for k in oa)
    # determinism of the seeds and of a pi < 1 draw (same code -> same parse; another code -> another parse)
    Bv2 = dict(Bv); Bv2['c65_pi'] = torch.where(Bv['c65_n'][:, None] > torch.arange(Bv['c65_pi'].shape[1])[None], torch.full_like(Bv['c65_pi'], 0.5), Bv['c65_pi'])
    d1 = bld65.with_parse(Bv2, 1234)['g61_top']; d2 = bld65.with_parse(Bv2, 1234)['g61_top']; d3 = bld65.with_parse(Bv2, 1235)['g61_top']
    nz = int((A['g61_top'] != 0).sum())
    res = dict(rows=R, groups=int(len(g_row)), tops_S0C=nz, g61_top_equal=eq_top, g61_sub_equal=eq_sub, group_sets_equal=eq_sets,
               reordered_rows_equal=bool(eq_rows), chooser_steps_equal=bool(eq_steps), reorder_stats=dict(A=sa, B=sb),
               pi_half=dict(same_code_same_parse=bool(torch.equal(d1, d2)), other_code_differs=bool(not torch.equal(d1, d3)),
                            kept_fraction=float((d1 != 0).sum()) / max(nz, 1)),
               sampler='stub' if os.environ.get('SC_PARSE65_STUB') == '1' else 'parse65')
    res['ok'] = bool(eq_top and eq_sub and eq_rows and eq_steps and res['pi_half']['same_code_same_parse']
                     and res['pi_half']['other_code_differs'])
    return res


SYNTH = os.environ.get('SYNTH65', os.path.join(OUTD, 'synth65'))


S0P = R0 + '/test65_free_chooser_prob_groups/s0p'
if os.environ.get('VOC65') == '1':               # the real B / D vocabulary and structure family (before any cmp62 import)
    os.environ['SC_VOC62'] = S0P + '/VOC65.json'; os.environ['SC_SIG61'] = S0P + '/SIG65.json'


def _stream_batch(tag, parse):
    """One update's chunks from the shard stream on CPU (first shard, rank 0 of 1, seed 1), as the builder process does.
    REAL65=1: P's production sidecars (s0p/parse) instead of the synthetic ones."""
    if parse:
        os.environ['SC_PARSE65'] = S0P if os.environ.get('REAL65') == '1' else SYNTH   # before the installs (bld65.install)
    T = setup()
    import glob
    import torch
    import cfg33 as C
    FS, GF = installs(T, C)
    import t29
    import procbuild65 as PB
    import bld61
    import bld65
    m, table = t29.build_m('cpu')
    spaths = sorted(glob.glob(os.path.join(R0.replace('/runs', ''), 'data/ar_tables/numu_ar40_base500m_v1', 'ar_*.pt')))[:1]
    if parse:
        bld65.attach_stream(FS)
    else:
        PB._attach_sidecars(FS, bld61)
    stream = FS.ShardStream(spaths, 0, 1, torch.device('cpu'), 1, K=1)
    gen = torch.Generator().manual_seed(1001)
    prod = FS.StreamProducer(m, table, stream, C.rule_of('M0f'), C.switch_of('M0f'), 512, gen, chunked=False)
    bld65.STEP[0] = 7
    ch = prod.produce()
    torch.save(ch, os.path.join(OUTD, f'check65_stream_{tag}.pt'))
    bt, enc, Mb, geo = ch[0]
    return dict(ok=True, rows=int(bt['slot_mask'].shape[0]), Mb=int(Mb), groups=int((bt['g61_top'] != 0).sum()) if 'g61_top' in bt else None,
                o_n=int(geo['c63o']['o_n']), shard=spaths[0])


def sec_stream():
    import torch
    sys.path.insert(0, HERE)
    a = torch.load(os.path.join(OUTD, 'check65_stream_A.pt'), weights_only=False)
    b = torch.load(os.path.join(OUTD, f"check65_stream_{os.environ.get('CMP65', 'B')}.pt"), weights_only=False)

    def eq(x, y, path=''):
        if torch.is_tensor(x):
            same = torch.is_tensor(y) and x.shape == y.shape and x.dtype == y.dtype and (
                torch.equal(x, y) or (x.is_floating_point() and torch.allclose(x, y, rtol=0.0, atol=0.0, equal_nan=True)))
            return [] if same else [path]          # bitwise, NaN at the same places counted equal
        if isinstance(x, dict):
            bad = [path + '/' + str(k) + '(keys)' for k in set(x) ^ set(y)]
            for k in x:
                if k in y:
                    bad += eq(x[k], y[k], path + '/' + str(k))
            return bad
        if isinstance(x, (list, tuple)):
            if len(x) != len(y):
                return [path + '(len)']
            return sum((eq(u, v, f'{path}[{i}]') for i, (u, v) in enumerate(zip(x, y))), [])
        return [] if x == y else [path]
    bad = eq(a, b)
    return dict(ok=not bad, differences=bad[:40], n_diff=len(bad), rows=int(a[0][0]['slot_mask'].shape[0]),
                groups=int((a[0][0]['g61_top'] != 0).sum()), o_n=int(a[0][3]['c63o']['o_n']))


def sec_realb():
    """B on P's final sidecars and VOC65 / SIG65: one training batch (real pi draw) through the model (heads-only aux), the
    validation draws (4) with the exact entropy, and the class vocabulary."""
    r = _stream_batch('Breal', True)
    T = setup()
    import torch
    import cmp62
    import cfg33 as C
    import bld65
    import bld63
    cmp62.ensure()
    ch = torch.load(os.path.join(OUTD, 'check65_stream_Breal.pt'), weights_only=False)
    bt, enc, Mb, geo = ch[0]
    Y, m, table = build(T, 'O65B')
    Y.train()
    lam = torch.full((), 0.05, dtype=torch.float64)
    L, tot, out, g = _grads(Y, enc, geo, lam, enc[0].shape[0])
    o = geo['c63o']
    nc = int(o['ncat'])
    cls = (o['o_tgt'][o['o_tgt'] >= nc] - nc).tolist()
    import train33 as T33
    val = T33.load('val.pt', 'cpu', order=C.order_of('O65B'))
    bld65.attach_table(val, 'val.pt', 'val', 'cpu')
    H = float(val['c65_H'].double().mean())
    ng = []
    for d in range(4):
        vd, st = bld63.reorder_rows(bld65.with_parse(val, bld65.VAL_CODE + d))
        ng.append(int((vd['g61_top'] != 0).sum()))
    res = dict(stream=r, ncls=cmp62.NCLS, n_extra=int(Y.ch63.n_extra), loss=L, finite_rows=int(torch.isfinite(tot).sum()),
               rows=int(tot.shape[0]), grad_finite=all(bool(torch.isfinite(v).all()) for v in g.values()),
               aux65_mean=float(out['aux65'].mean()), batch_groups=int((bt['g61_top'] != 0).sum()),
               batch_class_counts={c_: cls.count(c_) for c_ in sorted(set(cls))}, val_rows=int(len(val['p'])),
               val_H_mean=H, val_groups_per_draw=ng, sampler=bld65._sampler().__module__)
    res['ok'] = bool(res['ncls'] == res['n_extra'] and res['finite_rows'] == res['rows'] and res['grad_finite'])
    return res


def sec_params():
    T = setup()
    res = {}
    for arm in ('A', 'B', 'C', 'D'):
        try:
            mdl, _, _ = build(T, 'O65' + arm)
        except Exception as ex:
            res[arm] = dict(error=repr(ex)[:300])
            continue
        cnt = {}
        for n, p in mdl.named_parameters():
            k = group(n)
            cnt[k] = cnt.get(k, 0) + p.numel()
        ch = getattr(mdl, 'ch63', None) or getattr(mdl, 'ch65', None)
        res[arm] = dict(total=sum(cnt.values()), parts=cnt, model_class=type(mdl).__name__, chooser=type(ch).__name__,
                        n_extra=int(getattr(ch, 'n_extra', -1)),
                        ch_hidden=int(ch.trunk[0].out_features) if hasattr(ch, 'trunk') else None)
    res['note'] = 'one process, VOC62 vocabulary for every arm; B / D on VOC65 (35 classes): pre65 counts 13,021,796 / 13,445,644'
    res['ok'] = 'total' in res['A'] and 'total' in res['B']
    return res


if __name__ == '__main__':
    if sys.argv[1] == 'all':
        run_all()
    else:
        r = dict(REF=sec_ref, CH512=sec_ch512, TF=sec_tf, TFG=sec_tfg, TFGB=sec_tfg, TFGC=sec_tfg, TFGD=sec_tfg, CHAN=sec_chan, PARSE=sec_parse, PARAMS=sec_params,
                 STREAM_A=lambda: _stream_batch('A', False), STREAM_B=lambda: _stream_batch('B', True), STREAM=sec_stream,
                 STREAM_BS0C=lambda: _stream_batch('BS0C', True), STREAM_S0C=sec_stream, REALB=sec_realb)[sys.argv[1]]()
        print('RESULT ' + json.dumps(r), flush=True)
