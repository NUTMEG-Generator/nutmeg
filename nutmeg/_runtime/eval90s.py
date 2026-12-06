"""Test 90 S1 (coordinator 06:15): scar analysis of final models on the trainer's own 8,192 fixed validation rows (GPU, no training).
Called by trainsc90d.py when SC_EVAL90=OUT_PREFIX is set (after the validation rows are built, before any training):
    SC_EVAL90_ARMS=tag1=path1,tag2=path2,...   arm files (TAG_ema.pt: 'final_state' = the final EMA weights; else 'state')
For every model and every fixed parse draw of the validation (Test 65 draws; the trainer's validation = mean over draws of the
mean row NLL, FP32, eval mode), per row: total NLL; the split terms summed over active splits, with -lp_split =
(phi + c + xi/z of the plain channel) + router (-log prior of plain) + mixpost (log posterior of plain, <= 0); rest = total -
sum over splits (chooser, modes, everything outside the splits); router plain share prior and posterior (mean over active
splits). Row length = active splits + 1 (slots of the binary chart). Sharpness (draw 0): flow knot slopes of every layer
(q50 / q99 / q99.9 / max), the last layer's bin width at the data point (q0.001 / min), von Mises kappa (q50 / q99 / max), and
attention top weight (q50 / q99). Writes OUT_PREFIX.json (summaries) and OUT_PREFIX_<tag>.npz (per-row arrays, draw-averaged, with
the validation row index and the row's species classes)."""
import json
import math

import numpy as np
import torch

TERMS = ('nll', 'splits', 'phi', 'c', 'xi_z', 'router', 'mixpost', 'rest', 'share_prior', 'share_post')


def q(t, p):
    t = t.flatten().double()
    t = t[torch.isfinite(t)]
    if t.numel() == 0:
        return None
    if t.numel() > 4_000_000:
        t = t[torch.randperm(t.numel(), device=t.device)[:4_000_000]]
    return float(torch.quantile(t, p))


def run(mdl, VCHS, vprod, vidx, val0, dev, E):
    import pret31 as P31
    import flow30
    out_prefix = E('SC_EVAL90')
    arms = [a.split('=', 1) for a in E('SC_EVAL90_ARMS', '').split(',') if a]
    n = vprod.n_pla[vidx]
    order = torch.argsort(n, stable=True)
    rowidx = vidx[order].cpu().numpy()
    classes = val0['classes'][vidx[order]].cpu().numpy().astype(np.int16) if 'classes' in val0 else None
    summ = {}
    for tag, path in arms:
        use_ema = path.endswith('@ema')                  # Q1 (19 Nov 09:50): a snapshot's EMA list swapped in, as validate_ema
        path = path[:-4] if use_ema else path
        ck = torch.load(path, map_location='cpu', weights_only=False)
        sd = ck.get('final_state') or ck.get('state') or ck.get('model')
        mdl.load_state_dict(sd, strict=True)
        if use_ema:
            ema_ = ck['ema']
            ps_ = list(mdl.parameters())
            if len(ps_) != len(ema_):
                ps_ = [p_ for p_ in mdl.parameters() if p_.requires_grad]
            assert len(ps_) == len(ema_) and all(p_.shape == t_.shape for p_, t_ in zip(ps_, ema_)), (len(ps_), len(ema_))
            with torch.no_grad():
                for p_, t_ in zip(ps_, ema_):
                    p_.copy_(t_.to(p_))
        saved_val = ck.get('val_at_save')
        del ck
        mdl.eval()
        eps_ = getattr(mdl, 'cmp_eps', 0.0)
        mdl.__dict__['_val59'] = True
        if hasattr(mdl, 'cmp_eps'):
            mdl.cmp_eps = 0.0
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        per_draw, rows_acc = [], None
        spl = {}
        sharp = dict(slopes=[], widths=[], kappa=[], att=[], seam=[], pi=[], late=[])
        for di, VC_ in enumerate(VCHS):
            cols = {k: [] for k in TERMS}; oks, slots = [], []
            caps = {}
            if di == 0:
                fr0, po0, vm0 = type(mdl).flow_raw, type(mdl).pool, P31.equivariant_vm
                mods = [m_ for m_ in __import__('sys').modules.values() if m_ is not None and getattr(m_, 'equivariant_vm', None) is vm0]

                def flow_raw(self, g, zs, cs, ref, refw, pool):
                    raw, alpha = fr0(self, g, zs, cs, ref, refw, pool)
                    if g.dim() == 3:
                        caps.setdefault('flow', []).append((raw.detach(), alpha.detach()))
                    return raw, alpha

                def pool_tap(self, g, tok_i, feats_i, dir_i, valid):
                    qq = self.att_q(g); kk = self.att_k(torch.cat((tok_i, feats_i.to(self.dt)), -1))
                    a_ = ((kk * qq[:, None]).sum(-1) / math.sqrt(qq.shape[-1])).masked_fill(~valid, -1e9)
                    sharp['att'].append(torch.softmax(a_, -1).max(-1).values[valid.any(-1)].float())
                    return po0(self, g, tok_i, feats_i, dir_i, valid)

                def vm_tap(o, e1, e2=None):
                    r = vm0(o, e1, e2)
                    sharp['kappa'].append(r[2].detach().flatten().float())
                    return r
                type(mdl).flow_raw, type(mdl).pool = flow_raw, pool_tap
                for m_ in mods:
                    m_.equivariant_vm = vm_tap
            try:
                for enc, geo in VC_:
                    caps.pop('flow', None)
                    with torch.no_grad():
                        tot, out = type(mdl).nll(mdl, enc, geo, aux=0.0, diag=True)
                    ok = geo['row_ok'] & torch.isfinite(tot)
                    act = geo['act'] & geo['split_ok']
                    z = torch.zeros_like(out['lc'])
                    w = lambda x: torch.where(act, x, z).sum(1)
                    lsp = torch.where(act, -out['lp_split'], z).sum(1)
                    cols['nll'].append(tot.double()); cols['splits'].append(lsp.double())
                    cols['phi'].append(w(-out['lphi']).double()); cols['c'].append(w(-out['lc']).double())
                    cols['xi_z'].append(w(-(out['logg_plain'] - out['lc'] - out['lphi'])).double())
                    if 'Lg' in out:
                        lsm = out['Lg'] - torch.logsumexp(out['Lg'], -1, keepdim=True)
                        lpost = out['Lg'][..., 0] + out['Gg'][..., 0] - torch.logsumexp(out['Lg'] + out['Gg'], -1)
                        cols['router'].append(w(-lsm[..., 0]).double()); cols['mixpost'].append(w(lpost).double())
                        na = act.sum(1).clamp_min(1)
                        cols['share_prior'].append((w(lsm[..., 0].exp()) / na).double()); cols['share_post'].append((w(lpost.exp()) / na).double())
                    else:
                        for k in ('router', 'mixpost', 'share_prior', 'share_post'):
                            cols[k].append(torch.zeros_like(tot, dtype=torch.float64))
                    cols['rest'].append((tot.double() - lsp.double()))
                    oks.append(ok); slots.append(act.sum(1) + 1)
                    if di == 0 and E('SC_EVAL90_SPLITS', '0') == '1' and 'Lg' in out:      # T2 (19 Nov): per-split channel readout, draw 0
                        MX = 48
                        lsm_ = out['Lg'] - torch.logsumexp(out['Lg'], -1, keepdim=True)
                        jo_ = lsm_ + out['Gg']
                        ninf = torch.full_like(jo_[..., 0], -math.inf)
                        lpart = torch.logsumexp(jo_[..., 1:], -1) if jo_.shape[-1] > 1 else ninf      # log joint mass of the non-plain channels
                        lprior_part = torch.logsumexp(lsm_[..., 1:], -1) if jo_.shape[-1] > 1 else ninf
                        best = torch.where(torch.isfinite(jo_), jo_, torch.full_like(jo_, -1e30)).argmax(-1)
                        pk = lambda x, fill=0.0: torch.nn.functional.pad(torch.where(act, x.double(), torch.full_like(x.double(), fill)).float(), (0, MX - x.shape[1]), value=fill).cpu()
                        spl.setdefault('act', []).append(torch.nn.functional.pad(act, (0, MX - act.shape[1])).cpu())
                        for nm_, x_ in (('lp_split', out['lp_split']), ('lprior_plain', lsm_[..., 0]), ('logp_plain', out['Gg'][..., 0]), ('ljoint_plain', jo_[..., 0]),
                                        ('ljoint_part', lpart), ('lprior_part', lprior_part), ('lmix', torch.logsumexp(jo_, -1))):
                            spl.setdefault(nm_, []).append(pk(torch.nan_to_num(x_, nan=-1e30, neginf=-1e30, posinf=1e30)))
                        spl.setdefault('best', []).append(torch.nn.functional.pad(torch.where(act, best, torch.zeros_like(best)).to(torch.int16), (0, MX - act.shape[1])).cpu())
                        spl.setdefault('ok', []).append(ok.cpu())
                    if di == 0 and caps.get('flow'):
                        for raw, alpha in caps['flow']:
                            am = act & ok[:, None]
                            if raw.shape[:2] != am.shape:
                                continue
                            rw = raw[am].double(); al = alpha[am].double(); ph = geo['phi'][am].double()
                            layers, _ = flow30.unpack(rw, mdl.flow_K, mdl.flow_L)
                            sharp['slopes'].append(torch.cat([d_.flatten() for _, _, d_ in layers]).float())
                            wl, hl, dl = layers[-1]
                            y = flow30.wrap(ph - al)
                            k_ = torch.searchsorted(torch.cumsum(hl, -1).contiguous(), y[:, None].contiguous()).clamp_max(wl.shape[-1] - 1)   # 09:30 fix: height knots (inverse pass)
                            sharp['widths'].append(wl.gather(-1, k_)[:, 0].float())
                            # gauge of this model on these rows (Q1 / Q2): data within 0.3 rad of the seam (y = 0) / of pi
                            sharp['seam'].append((torch.minimum(y, 2 * math.pi - y) < 0.3).float()); sharp['pi'].append(((y - math.pi).abs() < 0.3).float())
                            jj_ = torch.arange(am.shape[1], device=am.device)[None, :].expand_as(am)[am]
                            sharp['late'].append(((jj_ >= 10) & ((act.sum(1, keepdim=True).expand_as(am) + 1)[am] >= 13)).float())
            finally:
                if di == 0:
                    type(mdl).flow_raw, type(mdl).pool = fr0, po0
                    for m_ in mods:
                        m_.equivariant_vm = vm0
            okc = torch.cat(oks)
            d = {k: torch.cat(v) for k, v in cols.items()}
            per_draw.append(float(d['nll'][okc].mean()))
            if rows_acc is None:
                rows_acc = {k: v.clone() for k, v in d.items()}; okall = okc.clone(); slotc = torch.cat(slots)
            else:
                for k in rows_acc:
                    rows_acc[k] += d[k]
                okall &= okc
        nd = len(VCHS)
        rows = {k: (v / nd) for k, v in rows_acc.items()}
        ok = okall
        res = dict(tag=tag, path=path, ema=use_ema, val_at_save=saved_val, val_nll=sum(per_draw) / nd, draws=per_draw, rows=int(ok.sum()))
        for cname, mk in (('all', torch.ones_like(ok)), ('le5', slotc <= 5), ('6to12', (slotc >= 6) & (slotc <= 12)), ('ge13', slotc >= 13)):
            m_ = ok & mk
            res[cname] = {k: float(rows[k][m_].mean()) for k in TERMS}
            res[cname]['rows'] = int(m_.sum())
        S = {k: (torch.cat(v) if v else torch.zeros(1)) for k, v in sharp.items() if k not in ('seam', 'pi', 'late')}
        res['sharp'] = dict(slope_q50=q(S['slopes'], 0.5), slope_q99=q(S['slopes'], 0.99), slope_q999=q(S['slopes'], 0.999), slope_max=float(S['slopes'].max()),
                            width_q001=q(S['widths'], 0.001), width_min=float(S['widths'].min()),
                            kappa_q50=q(S['kappa'], 0.5), kappa_q99=q(S['kappa'], 0.99), kappa_max=float(S['kappa'].max()),
                            att_q50=q(S['att'], 0.5), att_q99=q(S['att'], 0.99))
        if sharp['seam']:
            sm_, pi_, lt_ = torch.cat(sharp['seam']), torch.cat(sharp['pi']), torch.cat(sharp['late']).bool()
            res['gauge'] = dict(n=int(sm_.numel()), seam03=float(sm_.mean()), pi03=float(pi_.mean()),
                                seam03_late=float(sm_[lt_].mean()) if bool(lt_.any()) else None, pi03_late=float(pi_[lt_].mean()) if bool(lt_.any()) else None)
        summ[tag] = res
        a = res['all']
        print('GAUGE90', tag, json.dumps(res.get('gauge')), flush=True)
        print(f"EVAL90 {tag}: val {res['val_nll']:.4f} (draws {[round(x, 4) for x in per_draw]}) | phi {a['phi']:.4f} c {a['c']:.4f} xi_z {a['xi_z']:.4f} "
              f"router {a['router']:.4f} mixpost {a['mixpost']:.4f} rest {a['rest']:.4f} share prior/post {a['share_prior']:.4f}/{a['share_post']:.4f} | "
              f"le5 {res['le5']['nll']:.4f} 6-12 {res['6to12']['nll']:.4f} ge13 {res['ge13']['nll']:.4f} | {json.dumps({k: (round(v, 4) if v is not None else None) for k, v in res['sharp'].items()})}",
              flush=True)
        np.savez_compressed(f'{out_prefix}_{tag}.npz', rowidx=rowidx, slots=slotc.cpu().numpy(), ok=ok.cpu().numpy(),
                            classes=classes if classes is not None else np.zeros(1), **{k: rows[k].cpu().numpy() for k in TERMS})
        json.dump(summ, open(f'{out_prefix}.json', 'w'), indent=1)
        if spl:
            np.savez_compressed(f'{out_prefix}_{tag}_splits.npz', rowidx=rowidx, **{k: torch.cat(v).numpy() for k, v in spl.items()})
        mdl.__dict__['_val59'] = False
        if hasattr(mdl, 'cmp_eps'):
            mdl.cmp_eps = eps_
    print('EVAL90 done', flush=True)
