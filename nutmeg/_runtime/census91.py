"""Test 91 phase A2 (19 Nov 2026): scale census of the K chart's singular-point variables on GENIE training rows.

Rows: the K90 training stream's shards (SC_SHARDS of node90w4.sh kind g2: numu Ar40 base500m v1), read as the trainer reads
them: fastsc.RaggedTable + bld65 train sidecars (attach_stream's _load), then the trainer's wrapped fastsc.finish (bld65 parse
draw, bld63 object reorder, enc inputs, GF.geometry with every installed wrapper, row_ok drop). Actual-row 9-10 GeV check:
every chunk asserts projectile energy < 9 GeV (the shards' manifests say rows_9_10 = 0). Read-only on every reference tree.

On top of the trainer's geometry the census recomputes (float64, no_grad) the pair / tail quantities the geometry does not
return (Ehi - Elo, m window edges, psa, psC, psD, room Emax - E_b), with a cancellation-free pair mass (P4 form) beside the
reference one. Streaming: per variable the 4,096 smallest values and the count; the 1e-6 quantile is the ceil(1e-6 N)-th
smallest value. Writes OUT.json.
   census91.py OUT.json NSHARDS [CHUNK] [--probe]"""
import json
import math
import os
import sys
import time

E = os.environ.get
S88 = E('SC_S88', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test88_k_redesign/source88')
S90 = E('SC_S90', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test90k_transformer/source90')
sys.path.insert(0, S88)
sys.path.insert(0, S90)
import torch  # noqa: E402
torch.set_num_threads(int(E('OMP_NUM_THREADS', '8')))

T = __import__('trainsc90d')
import check65 as K  # noqa: E402
import cfg33 as C  # noqa: E402
FS, GF = K.installs(T, C)
import t29  # noqa: E402
import bld65  # noqa: E402
import k88parts  # noqa: E402
import acc64  # noqa: E402
import geom29 as G  # noqa: E402
import pdc29 as pdc  # noqa: E402
import cfg32 as C32  # noqa: E402
import geofast33 as GF33  # noqa: E402
from pdc29 import brc, mass_of, rest_view, mercator_from_direction  # noqa: E402
k88parts.install_data(FS, t29)
acc64.install(FS)
bld65.attach_stream(FS)
dev = torch.device('cpu')
m_ctx, table = t29.build_m(dev)
RULE, SWITCH = C.rule_of(T.CONFIG), C.switch_of(T.CONFIG)
KEEP = 4096
TINY = 1e-300


# ------------------------------------------------------------------------------------------------ cancellation-free pair
def kmm_stable(Ea, va, ma, Eb, vb, mb):
    """p_a.p_b - m_a m_b >= 0 as a sum of two non-negative terms (P4): (m_a E_b - m_b E_a)^2 / (E_a E_b - m_a m_b + |a||b|)
    + |a||b| |n_a - n_b|^2 / 2. Any common frame (the 3-vectors and energies of one frame)."""
    pa, pb = va.norm(dim=-1), vb.norm(dim=-1)
    na = va / pa.clamp_min(TINY)[..., None]
    nb = vb / pb.clamp_min(TINY)[..., None]
    t1 = (ma * Eb - mb * Ea).square() / (Ea * Eb - ma * mb + pa * pb).clamp_min(TINY)
    t2 = pa * pb * (na - nb).square().sum(-1) / 2
    return t1 + t2


def pair_index_x(p, mask, pb, pj, pi_, R, Mj, L, Bas, m, lo, fixedE, kap, Ru, kmag, QN):
    out = G.pair_index(p, mask, pb, pj, pi_, R, Mj, L, Bas, m, lo, fixedE, kap, Ru, kmag, QN)
    fE = fixedE[pb, pj]
    e = pdc.partner_encode(Ru[pb, pj], Mj[pb, pj], p[pb, pi_], p[pb, pj], m[pb, pi_], m[pb, pj], lo[pb, pj], fE)
    Ep, v, _, _ = rest_view(Ru[pb, pj], Mj[pb, pj], p[pb, pi_])
    Eb, vb, _, _ = rest_view(Ru[pb, pj], Mj[pb, pj], p[pb, pj])
    mi, mj = m[pb, pi_], m[pb, pj]
    kk = kmm_stable(Ep, v, mi, Eb, vb, mj)
    ms = ((mi + mj).square() + 2 * kk).sqrt()
    w = v.norm(dim=-1)
    comove = (mi > 0) & (mj * Ep <= e['Emax'] * mi) & ~fE
    out.update(x_m=e['m'], x_mst=ms, x_mlo=e['m_lo'], x_mhi=e['m_hi'], x_dE=e['Ehi'] - e['Elo'], x_comove=comove,
               x_ml=(mi == 0) & (mj == 0), x_mi0=mi == 0, x_mj0=mj == 0, x_room=e['Emax'] - e['E'], x_E=e['E'])
    return out


def tail_geometry_x(p, mask, n, dep, var_dep, m, lo, R, Mj, L, Bas, Ptot, kmag, QN):
    out = G.tail_geometry(p, mask, n, dep, var_dep, m, lo, R, Mj, L, Bas, Ptot, kmag, QN)
    tr = out['trow']
    a, b, d = n[tr] - 3, n[tr] - 2, n[tr] - 1
    Ra, Ma = R[tr, a], Mj[tr, a]
    ma, mb, md = m[tr, a], m[tr, b], m[tr, d]
    pa, pbb = p[tr, a], p[tr, b]
    QC, MC = G.pair_excess(pa, pbb, ma, mb)
    MC = ma + mb + QC
    kk = kmm_stable(pa[:, 0], pa[:, 1:], ma, pbb[:, 0], pbb[:, 1:], mb)
    MCs = ((ma + mb).square() + 2 * kk).sqrt()
    QCs = 2 * kk / (MCs + ma + mb).clamp_min(TINY)
    out.update(x_psC=G.pstar2(Ma, MC, md), x_psD=G.pstar2(MC, ma, mb), x_QCs=QCs, x_cml=(ma == 0) & (mb == 0),
               x_c1ml=(ma == 0) | (mb == 0))
    st_, si = out['st'], out['si']
    tt = tr[st_]
    e = pdc.partner_encode(Ra[st_], Ma[st_], p[tt, si], pbb[st_], m[tt, si], mb[st_], (ma + md)[st_],
                           torch.zeros_like(st_, dtype=torch.bool))
    Rp = (Ra - pbb)[st_]
    Mp = mass_of(Rp)
    Ep, v, _, _ = rest_view(Ra[st_], Ma[st_], p[tt, si])
    Eb, vb, _, _ = rest_view(Ra[st_], Ma[st_], pbb[st_])
    kk = kmm_stable(Ep, v, m[tt, si], Eb, vb, mb[st_])
    out.update(x_spsa=G.pstar2(Mp, ma[st_], md[st_]), x_sm=e['m'], x_smst=((m[tt, si] + mb[st_]).square() + 2 * kk).sqrt(),
               x_smlo=e['m_lo'], x_smhi=e['m_hi'], x_sdE=e['Ehi'] - e['Elo'], x_sroom=e['Emax'] - e['E'],
               x_sml=(m[tt, si] == 0) & (mb[st_] == 0), x_sa0=ma[st_] == 0,
               x_scomove=(m[tt, si] > 0) & (mb[st_] * Ep <= e['Emax'] * m[tt, si]), x_sEhiEmax=e['Emax'] - e['Ehi'])
    return out


tf_geometry_x = GF33.patched_fn(G, 'tf_geometry', [('torch.tensor([0.0, 0, 1], dtype=p.dtype, device=dev)', '_const_ez(dev, p.dtype)')],
                                extra=dict(_const_ez=lambda dev_, dt: GF33.const('ez', [0.0, 0, 1], dev_, dt),
                                           pair_index=pair_index_x, tail_geometry=tail_geometry_x))


# ------------------------------------------------------------------------------------------------ streaming minima
ACC = {}


def add(key, x):
    x = x.detach().double().flatten()
    x = x[~torch.isnan(x)]
    if not len(x):
        return
    a = ACC.setdefault(key, dict(v=torch.empty(0, dtype=torch.float64), n=0, zero=0, neg=0, inf=0))
    a['n'] += len(x)
    a['zero'] += int((x == 0).sum()); a['neg'] += int((x < 0).sum()); a['inf'] += int(torch.isinf(x).sum())
    v = torch.cat((a['v'], x))
    if len(v) > KEEP:
        v = torch.topk(v, KEEP, largest=False).values
    a['v'] = torch.sort(v).values


def summary():
    out = {}
    for k, a in sorted(ACC.items()):
        v, n = a['v'], a['n']
        if not len(v):
            continue
        r = max(int(math.ceil(1e-6 * n)), 1)
        q6 = float(v[min(r, len(v)) - 1])
        pos = v[v > 0]
        mn = float(v[0])
        mnp = float(pos[0]) if len(pos) else None
        sc = 10.0 ** math.floor(math.log10(mnp / 10)) if mnp else None
        out[k] = dict(n=n, min=mn, min_pos=mnp, q1e6=q6, zero=a['zero'], neg=a['neg'], inf=a['inf'],
                      smallest=[float(t) for t in v[:8]], scale=sc)
    return out


def species_name(mass):
    tab = [(0.0, 'massless'), (0.000511, 'e'), (0.105658, 'mu'), (0.13957, 'pi+-'), (0.134977, 'pi0'), (0.493677, 'K+-'),
           (0.497611, 'K0'), (0.547862, 'eta'), (0.938272, 'p'), (0.939565, 'n'), (1.115683, 'Lambda'), (1.18937, 'Sigma+'),
           (1.192642, 'Sigma0'), (1.197449, 'Sigma-'), (0.78265, 'omega')]
    best = min(tab, key=lambda t: abs(t[0] - mass))
    return best[1] if abs(best[0] - mass) < 2e-4 else f'm{mass:.4f}'


SPN = {}


def census_chunk(bt, Mb, geo):
    c = C32.chart(bt, Mb)
    p = bt['p'][:, :Mb]
    gx = tf_geometry_x(p, c['slot_mask'], c['fixed'], c['lower'], c['variable'], c['reference'], c['kmag'], W=c['W'])
    for k in ('split_ok', 'ps', 'u', 'z'):                       # the recomputed geometry is the trainer's (same code)
        assert torch.equal(gx[k].nan_to_num(7.0, 8.0, 9.0), geo[k].nan_to_num(7.0, 8.0, 9.0)), k
    ok = geo['act'] & geo['split_ok']
    m = geo['cst']['m']
    cls = bt['classes'][:, :Mb].long()
    ps = geo['ps']
    Tst = ps.square() / ((ps.square() + m.square()).sqrt() + m).clamp_min(TINY)
    hp = geo['zpres'] & geo['last'] & geo['var_dep'][:, None]
    mp = geo['zpres'] & ~hp
    fe = geo['fixedE']
    for name, sel in (('free', mp), ('vardep', hp), ('fixedE', fe)):
        s_ = ok & sel
        for cl in torch.unique(cls[s_]).tolist():
            s2 = s_ & (cls == cl)
            mm = float(m[s2][0])
            SPN[cl] = species_name(mm)
            add(f'Tstar/{name}/{SPN[cl]}', Tst[s2])
    # polar distance to either pole: s = (1 - cos th)/2 = sigmoid(2u), 1 - s = sigmoid(-2u); angle 2 asin(sqrt(s))
    def pole(tag, u):
        add(f'pole_s/{tag}', torch.sigmoid(2 * u)); add(f'pole_1ms/{tag}', torch.sigmoid(-2 * u))
        add(f'pole_angle/{tag}', 2 * torch.asin(torch.sigmoid(-2 * u.abs()).sqrt()))
    pole('plain', geo['u'][ok])
    # radial lower end (point 4) and fiber size of the rest at that split
    n = geo['n']
    jj = torch.arange(Mb)[None]
    nrest = (n[:, None] - 1 - jj)                               # bodies in R_{j+1} incl. the dependent
    dlo = geo['Mnext'] - geo['lo']
    for k_ in (2, 3, 4):
        s_ = ok & mp & ((nrest == k_) if k_ < 4 else (nrest >= k_))
        kt = f'k{k_}' + ('+' if k_ == 4 else '')
        add(f'Mnext_minus_lo/free/{kt}/vardep_row', dlo[s_ & geo['var_dep'][:, None]])
        add(f'Mnext_minus_lo/free/{kt}/fixeddep_row', dlo[s_ & ~geo['var_dep'][:, None]])
    add('xhi_minus_xi/vardep', (geo['xhi'] - geo['xi'])[ok & hp])
    add('xi_minus_xlo/vardep', (geo['xi'] - geo['xlo'])[ok & hp])
    # ---------------- partners (candidates whose split is valid; value mask pdata_ok)
    pb, pj = gx['pb'], gx['pj']
    pv = gx['pwin_ok'] & geo['split_ok'][pb, pj] & gx['pdata_ok']
    fr = pv & ~gx['pfixed']
    ml = gx['x_ml']
    add('partner_m_massless/free/ref', gx['x_m'][pv & ml & ~gx['pfixed']])
    add('partner_m_massless/free/stable', gx['x_mst'][pv & ml & ~gx['pfixed']])
    add('partner_m_massless/fixedE/ref', gx['x_m'][pv & ml & gx['pfixed']])
    add('partner_m_massless/fixedE/stable', gx['x_mst'][pv & ml & gx['pfixed']])
    add('partner_m_ref_minus_stable_abs', (gx['x_m'] - gx['x_mst']).abs()[pv & ml])
    for tag, s_ in (('comove', fr & gx['x_comove']), ('nocomove_massive_i', fr & ~gx['x_comove'] & ~gx['x_mi0']),
                    ('i_massless', fr & gx['x_mi0'] & ~ml), ('both_massless', fr & ml)):
        add(f'partner_m_minus_mlo/{tag}', (gx['x_mst'] - gx['x_mlo'])[s_])
        add(f'partner_mhi_minus_m/{tag}', (gx['x_mhi'] - gx['x_mst'])[s_])
        lo_side = (gx['x_mst'] - gx['x_mlo']) <= (gx['x_mhi'] - gx['x_mst'])
        add(f'partner_EhiElo/lower_edge/{tag}', gx['x_dE'][s_ & lo_side])
        add(f'partner_EhiElo/upper_edge/{tag}', gx['x_dE'][s_ & ~lo_side])
    add('partner_yE', gx['pyE'][fr]); add('partner_1m_yE', (1 - gx['pyE'])[fr])
    # ---------------- swap
    if len(gx['trow']):
        tr, ta = gx['trow'], gx['ta']
        sv = gx['swin_ok'] & geo['split_ok'][tr[gx['st']], ta[gx['st']]] & gx['sdata_ok']
        add('swap_m_massless/ref', gx['x_sm'][sv & gx['x_sml']]); add('swap_m_massless/stable', gx['x_smst'][sv & gx['x_sml']])
        add('swap_psa/a_massive', gx['x_spsa'][sv & ~gx['x_sa0']]); add('swap_psa/a_massless', gx['x_spsa'][sv & gx['x_sa0']])
        add('swap_room_Emax_minus_Eb', gx['x_sroom'][sv])
        add('swap_Emax_minus_Ehi', gx['x_sEhiEmax'][sv])
        add('swap_yE', gx['syE'][sv]); add('swap_1m_yE', (1 - gx['syE'])[sv])
        for tag, s_ in (('comove', sv & gx['x_scomove']), ('nocomove', sv & ~gx['x_scomove'])):
            add(f'swap_m_minus_mlo/{tag}', (gx['x_smst'] - gx['x_smlo'])[s_]); add(f'swap_mhi_minus_m/{tag}', (gx['x_smhi'] - gx['x_smst'])[s_])
            lo_side = (gx['x_smst'] - gx['x_smlo']) <= (gx['x_smhi'] - gx['x_smst'])
            add(f'swap_EhiElo/lower_edge/{tag}', gx['x_sdE'][s_ & lo_side]); add(f'swap_EhiElo/upper_edge/{tag}', gx['x_sdE'][s_ & ~lo_side])
        pole('swap_a', gx['su'][sv])
        cv = gx['cwin'] & geo['split_ok'][tr, ta] & gx['cok']
        for tag, s_ in (('both_massless', cv & gx['x_cml']), ('one_massless', cv & gx['x_c1ml'] & ~gx['x_cml']), ('massive', cv & ~gx['x_c1ml'])):
            add(f'comp_QC/{tag}/ref', gx['cQ'][s_]); add(f'comp_QC/{tag}/stable', gx['x_QCs'][s_])
            add(f'comp_psD/{tag}', gx['x_psD'][s_])
        add('comp_kapa_minus_QC', (gx['cQhi'] - gx['x_QCs'])[cv]); add('comp_psC', gx['x_psC'][cv])
        pole('comp_C', gx['cu'][cv]); pole('comp_D', gx['cuD'][cv])
    # ---------------- every massless pair of the event (CM frame, stable): superset of the all-massless groups' xs
    msk = bt['slot_mask'][:, :Mb].bool() & (m == 0)
    B = len(m)
    ii, kk2 = torch.triu_indices(Mb, Mb, 1)
    both = msk[:, ii] & msk[:, kk2]
    if bool(both.any()):
        bb, q = both.nonzero(as_tuple=True)
        a_, b_ = p[bb, ii[q]].double(), p[bb, kk2[q]].double()
        K2 = kmm_stable(a_[:, 0], a_[:, 1:], torch.zeros(len(bb), dtype=torch.float64), b_[:, 0], b_[:, 1:], torch.zeros(len(bb), dtype=torch.float64))
        add('event_massless_pair_mass_stable', (2 * K2).sqrt())
        na = a_[:, 1:] / a_[:, 1:].norm(dim=-1, keepdim=True); nb = b_[:, 1:] / b_[:, 1:].norm(dim=-1, keepdim=True)
        add('event_massless_pair_angle', 2 * torch.asin(((na - nb).norm(dim=-1) / 2).clamp(0, 1)))
        Qr, _ = G.pair_excess(a_, b_, torch.zeros(len(bb), dtype=torch.float64), torch.zeros(len(bb), dtype=torch.float64))
        add('event_massless_pair_mass_ref', Qr)
    # ---------------- composite (class-first) group terms
    c62 = geo.get('c62')
    if isinstance(c62, dict) and int(c62.get('NT', 0) or 0) and 't_ok' in c62:
        tok = c62['t_ok']
        tb = c62['t_b']
        comp = tok & c62['t_comp']
        mk = ((c62['t_xbits'][:, None] >> torch.arange(Mb)[None]) & 1).bool()          # composite members [NT, Mb]
        mrow = m[tb]
        nmem = mk.sum(1)
        nml = (mk & (mrow == 0)).sum(1)
        for tag, s_ in (('all_massless', comp & (nml == nmem)), ('some_massless', comp & (nml > 0) & (nml < nmem)),
                        ('massive', comp & (nml == 0))):
            for kk_, lab in ((2, 'n2'), (3, 'n3+')):
                s2 = s_ & ((nmem == 2) if kk_ == 2 else (nmem >= 3))
                add(f'group_xs/{tag}/{lab}', c62['t_xs'][s2])
                add(f'group_Mo/{tag}/{lab}', c62['t_Mo'][s2])
        zp = tok & c62['t_zpres'] & ~c62['t_hp']
        kap, lo_, A_, xi_ = c62['t_kap'], c62['t_lo'], c62['t_A'], c62['t_xi']
        Mn = xi_ + A_
        above = (Mn - lo_) * (Mn + lo_)
        span = kap * (kap + 2 * lo_)
        Msys = kap + c62['t_Mo'] + lo_
        add('group_split_Tstar/free_rest', ((span - above) / (2 * Msys))[zp])
        add('group_split_Mnext_minus_lo/free_rest', (Mn - lo_)[zp])
        hp_ = tok & c62['t_hp']
        add('group_split_xhi_minus_xi/vardep_rest', (c62['t_xhi'] - c62['t_xi'])[hp_])
        Y = c62['t_logY'][tok].exp()
        u = brc.u_from_tlin(c62['t_c'][tok], Y)
        pole('group_split', u)
    return gx


def main():
    out_path, nsh = sys.argv[1], int(sys.argv[2])
    chunk = int(sys.argv[3]) if len(sys.argv) > 3 and not sys.argv[3].startswith('--') else 4096
    probe = '--probe' in sys.argv
    import glob
    spaths = sorted(glob.glob(os.path.join(E('SC_SHARDS'), 'ar_*.pt')))[:nsh]

    class _S:                                                    # attach_stream's ShardStream._load on a bare object
        pass
    s0 = _S(); s0.dev = dev; s0.props = None
    t0 = time.time()
    rows_in = rows_used = dropped = 0
    e0max = 0.0
    bld65.STEP[0] = 0
    for si, path in enumerate(spaths):
        tab = FS.ShardStream._load(s0, path)
        N = len(tab)
        idx_all = torch.arange(N)
        nn_ = tab.n
        order = torch.argsort(nn_, stable=True)
        if probe:                                                # a random sample, then by length
            pr = torch.randperm(N, generator=torch.Generator().manual_seed(1))[:3 * chunk]
            order = pr[torch.argsort(nn_[pr], stable=True)]
        stop = min(N, 3 * chunk) if probe else N
        for s in range(0, stop, chunk):
            idx = order[s:s + chunk]
            rows = tab.gather(idx)
            e0 = float(rows['initial_p4'][:, 0, 0].max())
            assert e0 < 9.0, ('9-10 GeV row', e0, path)
            e0max = max(e0max, e0)
            Mb = int(rows['slot_mask'].sum(1).max())
            bld65.STEP[0] += 1
            bt, enc, Mb, geo = FS.finish(m_ctx, table, rows, Mb, RULE, SWITCH)
            rows_in += len(idx); rows_used += len(bt['slot_mask']); dropped += int(geo['_dropped'])
            if probe and s == 2 * chunk:
                print('geo keys', sorted(k for k in geo if not k.startswith('_')), flush=True)
                c62 = geo.get('c62')
                if isinstance(c62, dict):
                    print('c62 keys', sorted(c62.keys()), flush=True)
                print('bt keys', sorted(bt.keys()), flush=True)
            census_chunk(bt, Mb, geo)
            if (s // chunk) % 25 == 0:
                print(f'shard {si} {s}/{N} rows {rows_used} dropped {dropped} {time.time() - t0:.0f}s', flush=True)
        BLOB = dict(rows_in=rows_in, rows_used=rows_used, dropped=dropped, e0max=e0max, shards=[os.path.basename(p_) for p_ in spaths[:si + 1]],
                    seconds=time.time() - t0, species=SPN, keep=KEEP, census=summary())
        json.dump(BLOB, open(out_path, 'w'), indent=1)
        print('WROTE', out_path, 'after shard', si, flush=True)
    print('DONE', rows_used, f'{time.time() - t0:.0f}s', flush=True)


if __name__ == '__main__':
    main()
