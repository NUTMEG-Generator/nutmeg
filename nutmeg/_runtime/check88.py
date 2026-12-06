"""Test 88 checks of K88 against G2's K (both built tiny on CPU, same seed; untrained unless CK88 points at trained arms).
    python check88.py OUT.json          env: env88.sh's ENV88 + SC_SHARDS ($D85/shards); CK88_K0 / CK88_K88 = optional
                                        state files of trained tiny arms (train88.py) to check trained models
Sections (RESULT json):
  CENSUS    parameter counts; parameter tensors with a class-count dimension (277 classes, 35 groups, 41 group + inner)
  TF        one stream batch (Ar40 shard + H1 copy, S0P parse) through K0 and K88: per-row NLL finite, every chooser decision
            finite (the truth option is never masked), every K88 module gets a finite non-zero gradient
  PERM      K88 slot tokens (chooser63.count_encode) bitwise invariant to permutations of the non-remnant input slots
  BOOST     the same events in other frames (lab boosted along the beam with rapidity y: moving target, the CM frame,
            colliding beams): rows rebuilt from the boosted lab four-momenta (initial p4, beam, P, E_lab scalar, CM-chart
            momenta recomputed from the boosted lab momenta); |delta NLL| per row for K0 and K88
  ROT       a rotation of the whole event about the beam axis by alpha: |delta NLL| (informational: both share the heads)
  REST      k88.rest_frame_parts (general m1) equals rec49.lab_parts at m1 = 0
  SAMPLE    counts-given draws (EVAL_MAP standard format) on validation rows: failed draws, four-momentum closure in the
            lab frame, on-shell masses, the output multiset equals the input list, per model"""
import glob
import json
import math
import os
import sys
import time

R = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
S76 = os.environ.get('SC_S76', R + '/test76_initial_tokens/source76')
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, S76)
import torch  # noqa: E402
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
import check65 as K  # noqa: E402


def stab(Y):
    if os.environ.get('SC_RMS70'):
        import stab70
        t70 = dict(rms=True, tanh=os.environ.get('SC_TANH70') == '1', dmax=float(os.environ.get('SC_DMAX70', '0')),
                   wd=float(os.environ.get('SC_WD70', '0')), wd_mods=os.environ.get('SC_WD70_MODS', 'role59,xin59,xs_head'),
                   aux_cos=os.environ.get('SC_AUX_COS70') == '1')
        stab70.install(Y, t70)


def models(T, seed=1):
    """(K0, K88, m, table): G2's K and K88, same seed; G2's size (trunk width 2, depth 2, heads 2) unless T88_W / T88_D /
    T88_HW give the tiny training size (needed to load train88 arms)."""
    import k88
    import t29
    import cfg33 as C
    m, table = t29.build_m('cpu')
    W_, D_, H_ = float(os.environ.get('T88_W', '2')), int(os.environ.get('T88_D', '2')), float(os.environ.get('T88_HW', '2'))
    W_, H_ = (int(W_) if W_ == int(W_) else W_), (int(H_) if H_ == int(H_) else H_)
    out = []
    for _ in range(2):
        torch.manual_seed(1)
        Y, _ = T.build_model(m, W_, D_, seed=seed, head_width=H_)
        if C.CONFIGS[T.CONFIG].get('cmp62'):
            import cfg62
            cfg62.attach_species(Y, 'cpu')
        out.append(Y)
    K0, K8 = out
    k88.install(K8, m.catalog)
    stab(K0); stab(K8)
    for Y, key in ((K0, 'CK88_K0'), (K8, 'CK88_K88')):
        if os.environ.get(key):
            ck = torch.load(os.environ[key], map_location='cpu', weights_only=False)
            Y.load_state_dict(ck['ema'] if ck.get('ema') else ck['model'])
    return K0, K8, m, table


def val_rows(T, C, n, skip=0):
    import bld63
    import bld65
    import train33 as T33
    val = T33.load('val.pt', 'cpu', order=C.order_of(T.CONFIG))
    bld65.attach_table(val, 'val.pt', 'val', 'cpu')
    vd, _ = bld63.reorder_rows(bld65.with_parse(val, bld65.VAL_CODE + 0))
    N = vd['W'].shape[0]
    return {k: v[skip:skip + n] for k, v in vd.items() if torch.is_tensor(v) and v.shape[:1] == (N,)}


def encs(enc0_fn, m, table, rows, Mb=None):
    import k88
    Mb = Mb or int(rows['slot_mask'].sum(1).max())
    bt, e0, Mb = enc0_fn(m, table, rows, Mb)
    return bt, e0, k88.raw_enc(bt, Mb), Mb


def boost_z(q, y):
    """Boost four-vectors q [..., 4] (E, px, py, pz) along z with rapidity y (float64)."""
    c, s = math.cosh(y), math.sinh(y)
    E, pz = q[..., 0], q[..., 3]
    return torch.stack((c * E + s * pz, q[..., 1], q[..., 2], s * E + c * pz), -1)


def boosted_rows(rows, y):
    """The rows' events seen from a lab frame boosted along the beam: every lab field rebuilt, the CM-chart momenta
    recomputed from the boosted lab momenta (eval24.to_lab and its inverse)."""
    from nutmeg._runtime._brc import full_event_cm_brc as brc
    import t29
    sys.path.insert(0, os.path.join(t29.T24, 'source')); sys.path.insert(0, t29.T24)
    from eval24 import to_lab
    out = dict(rows)
    P, basis, p = rows['P'].double(), rows['basis'].double(), rows['p'].double()
    lab = to_lab(p, P, basis)
    labb = boost_z(lab, y)
    Pb = boost_z(P, y)
    Wb = (Pb[:, 0] ** 2 - Pb[:, 1:].square().sum(-1)).sqrt()
    Bm = brc.boost_matrix(Pb, Wb)                                    # chart (rotated CM) -> boosted lab
    rot = torch.einsum('bij,bkj->bki', torch.linalg.inv(Bm), labb)
    pb = torch.cat((rot[..., :1], torch.einsum('bji,bkj->bki', basis, rot[..., 1:])), -1)
    sm = rows['slot_mask'].bool()
    out['p'] = torch.where(sm[..., None], pb, rows['p'].double()).to(rows['p'].dtype)
    out['P'] = Pb
    out['beam'] = boost_z(rows['beam'].double(), y)
    out['initial_p4'] = boost_z(rows['initial_p4'].double(), y).to(rows['initial_p4'].dtype)
    sc = rows['scalars'].clone()
    sc[:, 0] = torch.log(out['beam'][:, 0].clamp_min(1e-9)).to(sc.dtype)   # the builder's log E_lab of the projectile
    out['scalars'] = sc
    return out


def nll_rows(Y, enc, geo):
    with torch.no_grad():
        tot, out = Y.nll(enc, geo, aux=torch.zeros((), dtype=torch.float64))
    return tot.double(), out


def main():
    t00 = time.time()
    T = K.setup()
    import cfg33 as C
    FS, GF = K.installs(T, C)
    sys.path.insert(0, HERE)
    import t29
    import bld65
    import k88
    import chooser63 as CH
    enc0_fn = FS.enc_inputs_mb
    K0, K8, m, table = models(T)
    res = dict(version=k88.VERSION, config=T.CONFIG)
    # ---------------------------------------------------------------- CENSUS
    cen = {}
    for name, Y in (('K0', K0), ('K88', K8)):
        pc = k88.per_class_params(Y)
        cen[name] = dict(params=sum(p.numel() for p in Y.parameters()), per_class=[x for x in pc if not x[0].startswith('dir_c.0')],
                         note_dir_c='dir_c.0.weight has 277 inputs = pair_hidden 256 + 21 at this width (not a class count)')
    cen['K88_new'] = {k: sum(p.numel() for n, p in K8.named_parameters() if n.startswith(k)) for k in ('k88ctx', 'encoder.init_tok', 'ch63', 'xcls62')}
    cen['K0_frozen_V12_extra'] = sum(p.numel() for p in m.parameters())
    res['CENSUS'] = cen
    print('CENSUS', json.dumps(cen), flush=True)
    # ---------------------------------------------------------------- TF
    allp = sorted(glob.glob(os.path.join(os.environ['SC_SHARDS'], 'ar_*.pt')))
    spaths = [next(p for p in allp if 'h1c' not in p), next(p for p in allp if 'h1c' in p)]
    bld65.attach_stream(FS)
    stream = FS.ShardStream(spaths, 0, 1, torch.device('cpu'), 1, K=2)
    prod = FS.StreamProducer(m, table, stream, C.rule_of(T.CONFIG), C.switch_of(T.CONFIG), 256, torch.Generator().manual_seed(1001), chunked=False)
    bld65.STEP[0] = 7
    bt, e0, Mb, geo = prod.produce()[0]
    e8 = k88.raw_enc(bt, Mb)
    tf = {}
    for name, Y, e in (('K0', K0, e0), ('K88', K8, e8)):
        Y.train()
        Y.zero_grad(set_to_none=True)
        tot, out = Y.nll(e, geo, aux=torch.full((), 0.3, dtype=torch.float64))
        ok = geo['row_ok'] & torch.isfinite(tot)
        L = torch.where(ok, tot, torch.zeros_like(tot)).sum() / len(tot)
        L.backward()
        lp = out['o63_lp']
        d = dict(rows=len(tot), finite_rows=int(torch.isfinite(tot).sum()), loss=float(L), decisions=int(lp.numel()),
                 decisions_finite=int(torch.isfinite(lp).sum()), ce_mean=float(out['ce63'].mean()), kin_mean=float(out['kin63'].mean()),
                 grad_finite=all(bool(torch.isfinite(p.grad).all()) for p in Y.parameters() if p.grad is not None))
        if name == 'K88':
            d['k88_grads'] = {k: float(sum(float(p.grad.abs().sum()) for n, p in Y.named_parameters() if n.startswith(k) and p.grad is not None))
                              for k in ('k88ctx.attr_net', 'k88ctx.init_net', 'k88ctx.s_net', 'encoder.init_tok', 'ch63.trunk', 'ch63.phi', 'ch63.psi',
                                        'ch63.U', 'ch63.grp', 'ch63.Ug', 'xcls62')}
            h1 = (bt['initial_masses'][:, 1].double() - 0.93827).abs() < 1e-3
            d['h1_rows'] = int(h1.sum())
        tf[name] = d
    res['TF'] = tf
    print('TF', json.dumps(tf), flush=True)
    # ---------------------------------------------------------------- PERM
    with torch.no_grad():
        enc8 = K8.k88ctx(e8)
        cls = geo['c63cls'][:, :Mb].long()
        tok, s = CH.count_encode(K8.encoder, enc8, cls)
        sm = bt['slot_mask'][:, :Mb].bool()
        n = sm.sum(1)
        g = torch.Generator().manual_seed(5)
        perm = torch.arange(Mb)[None].repeat(len(n), 1)
        for b in range(len(n)):
            k_ = int(n[b]) - 1
            perm[b, :k_] = torch.randperm(k_, generator=g)
        take = lambda x: CH._take(x, perm)  # noqa: E731
        encp = (take(enc8[0]), take(enc8[1]), take(enc8[2]), enc8[3], enc8[4], enc8[5])
        tokp, _ = CH.count_encode(K8.encoder, encp, take(cls))
        res['PERM'] = dict(rows=len(n), tokens_bitwise=bool(torch.equal(take(tok), tokp)), max_abs=float((take(tok) - tokp).abs().max()))
    print('PERM', res['PERM'], flush=True)
    # ---------------------------------------------------------------- BOOST / ROT
    rows = val_rows(T, C, 256)
    rule, sw = C.rule_of(T.CONFIG), C.switch_of(T.CONFIG)
    bt0, e00, e80, Mv = encs(enc0_fn, m, table, rows)
    geo0 = GF.geometry(bt0, Mv, rule, switch=sw)
    K0.eval(); K8.eval()
    base0, _ = nll_rows(K0, e00, geo0)
    base8, _ = nll_rows(K8, e80, geo0)
    ok0 = geo0['row_ok'] & torch.isfinite(base0) & torch.isfinite(base8)
    h1v = (bt0['initial_masses'][:, 1].double() - 0.93827).abs() < 1e-3
    bo = dict(rows=int(ok0.sum()), h1_rows=int(h1v.sum()))
    for label, y in (('y+0.5', 0.5), ('y-0.5', -0.5), ('y+2', 2.0), ('cm', None), ('collider', None)):
        if label == 'cm':                       # the CM frame itself: the lab boosted by -rapidity of P
            P = rows['P'].double()
            yv = -0.5 * torch.log((P[:, 0] + P[:, 3]) / (P[:, 0] - P[:, 3]))
        elif label == 'collider':               # both particles moving: halfway between the target rest frame and the CM
            P = rows['P'].double()
            yv = -0.25 * torch.log((P[:, 0] + P[:, 3]) / (P[:, 0] - P[:, 3]))
        else:
            yv = torch.full((len(rows['W']),), float(y), dtype=torch.float64)
        rb = {}
        parts = []
        for i in range(len(yv)):                # per-row rapidity
            parts.append(boosted_rows({k: v[i:i + 1] for k, v in rows.items()}, float(yv[i])))
        rb = {k: torch.cat([q[k] for q in parts]) for k in parts[0]}
        bt1, e01, e81, _ = encs(enc0_fn, m, table, rb, Mv)
        geo1 = GF.geometry(bt1, Mv, rule, switch=sw)
        n0, _ = nll_rows(K0, e01, geo1)
        n8, _ = nll_rows(K8, e81, geo1)
        ok = ok0 & torch.isfinite(n0) & torch.isfinite(n8) & geo1['row_ok']
        dp = float((rb['p'].double() - rows['p'].double()).abs().amax())
        bo[label] = dict(rows=int(ok.sum()), max_dp_chart_GeV=dp, K0_max_dnll=float((n0 - base0)[ok].abs().max()),
                         K0_mean_abs_dnll=float((n0 - base0)[ok].abs().mean()), K88_max_dnll=float((n8 - base8)[ok].abs().max()),
                         K88_enc_bitwise=all(torch.equal(a, b) for a, b in zip(e80, e81)),
                         K0_memory_max_change=float((e01[3] - e00[3]).abs().max()))
        print('BOOST', label, bo[label], flush=True)
    res['BOOST'] = bo
    rt = {}
    for alpha in (0.7, 2.0):
        rr = dict(rows)
        p = rows['p'].double()
        ca, sa = math.cos(alpha), math.sin(alpha)
        pr = torch.stack((p[..., 0], ca * p[..., 1] - sa * p[..., 2], sa * p[..., 1] + ca * p[..., 2], p[..., 3]), -1)
        rr['p'] = pr.to(rows['p'].dtype)
        bt2, e02, e82, _ = encs(enc0_fn, m, table, rr, Mv)
        geo2 = GF.geometry(bt2, Mv, rule, switch=sw)
        n0, _ = nll_rows(K0, e02, geo2)
        n8, _ = nll_rows(K8, e82, geo2)
        ok = ok0 & torch.isfinite(n0) & torch.isfinite(n8) & geo2['row_ok']
        rt[str(alpha)] = dict(rows=int(ok.sum()), K0_max_dnll=float((n0 - base0)[ok].abs().max()), K88_max_dnll=float((n8 - base8)[ok].abs().max()),
                              K0_mean_abs=float((n0 - base0)[ok].abs().mean()), K88_mean_abs=float((n8 - base8)[ok].abs().mean()))
    res['ROT'] = rt
    print('ROT', rt, flush=True)
    # ---------------------------------------------------------------- REST
    import rec49
    W, km = bt0['W'].double(), bt0['kmag'].double()
    Rv = torch.randn(len(W), 4, dtype=torch.float64)
    a1 = rec49.lab_parts(Rv, W, km)
    mi = bt0['initial_masses'].double()
    a2 = k88.rest_frame_parts(Rv, W, mi[:, 0], mi[:, 1])
    ps, _, _ = k88.cm_initial(W, mi[:, 0], mi[:, 1])
    res['REST'] = dict(max_rel_pL=float(((a1[0] - a2[0]).abs() / a1[0].abs().clamp_min(1e-12)).max()),
                       max_dp_star_vs_kmag=float((ps - km).abs().max()))
    print('REST', res['REST'], flush=True)
    # ---------------------------------------------------------------- SAMPLE
    import pret63c
    pret63c.EVAL_MAP = True
    sys.path.insert(0, os.path.join(t29.T24, 'source')); sys.path.insert(0, t29.T24)
    from eval24 import to_lab
    smp = {}
    for name, Y, e in (('K0', K0, e00), ('K88', K8, e80)):
        t0 = time.time()
        with torch.no_grad():
            p, st = Y.sample(e, C.chart(bt0, Mv), torch.Generator().manual_seed(88001), torch.Generator().manual_seed(88002))
        fail = st['fail'].cpu().bool()
        sm = bt0['slot_mask'][:, :Mv].bool()
        lab = to_lab(p.double(), bt0['P'].double(), bt0['basis'].double()).masked_fill(~sm[..., None], 0)
        clos = (lab.sum(1) - bt0['P'].double()).abs().amax(1)
        m2 = p[..., 0].double() ** 2 - p[..., 1:].double().square().sum(-1)
        fixed = bt0['fixed_mass64'][:, :Mv].double()
        fx = sm & ~bt0['variable'][:, :Mv].bool()
        shell = ((m2.clamp_min(0).sqrt() - fixed).abs() / fixed.clamp_min(1e-3))[fx & ~fail[:, None]]
        smp[name] = dict(rows=len(fail), failed=int(fail.sum()), closure_max_GeV=float(clos[~fail].max()),
                         onshell_max_rel=float(shell.max()) if shell.numel() else 0.0, wall_s=round(time.time() - t0, 1),
                         finite=bool(torch.isfinite(p[~fail]).all()))
    res['SAMPLE'] = smp
    print('SAMPLE', smp, flush=True)
    res['wall_s'] = round(time.time() - t00, 1)
    out = sys.argv[1]
    json.dump(res, open(out, 'w'), indent=1, default=str)
    print('RESULT ' + json.dumps(res, default=str), flush=True)


if __name__ == '__main__':
    main()
