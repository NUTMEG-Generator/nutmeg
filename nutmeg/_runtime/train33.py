"""Test 33 training (Phase 1; ARCH_REVIEW_33.md sections 2.7 C / 4.1 / 4.7 as amended by RO32.md) = train32.py with cfg33 and
two modes:
  scratch   (no T33_FROM): the M0f recipe unchanged (v3 warm start, aux 0.3 -> 0 over 30 %, cosine LR, best-after-50 %);
            used for Test 33' (config M0fI) with the same update counts and batch stream (seed 1000 + SEED) as M0f1 / M0f2.
  finetune  (T33_FROM = a trained M0f arm .pt): load its evaluated state (strict for every shared tensor; only the new switch
            and gate modules start fresh), then UPDATES updates of the fine-tune recipe:
              loaded tensors LR/3, fresh tensors LR (1k warm-up x cosine to 0, as train32's warm / fresh groups);
              no plain warm-up aux (aux = 0) for both arms;
              M1fG only: lambda_T * auxT (lambda_T = 0.05 to 0.9U, then 0); floor eps = 2e-3 to 0.9U, linear to 0 at U;
              gate psi in its OWN Adam (LR 3e-4, 1k warm-up, constant), fitted ONLY by the EM M-step loss (pret33s.gate_loss);
              gradient clipping 5 for the gate and separately for everything else;
              look readouts (sched32.look30, opened rows) at T33_LOOK_STEP (default 5000) and at U; pre-registered stop at the
              5k look: mean dNLL(s*) on eta->pi+pi-(gg) look rows >= -2 nats -> exit 4 (no eval);
              the saved 'state' is the FINAL state (eps = 0); batch stream seed 3000 + SEED (same for the switch arm and its
              matched control = config M0f with the same T33_FROM).
Original Test 32 docstring:
Test 32 training = Test 31 train31.py (Test 30 recipe, FIXED update counts, exact checkpoint/resume at a wall budget) with the
Test 32 configs (cfg32: M0, E0, M1, E1 and the flow variants), the emission ORDER bound to the config, and the tail-switch
validation diagnostics.
  python train32.py TAG CONFIG SEED UPDATES [BATCH=512] [LR=1e-3]
Data: momentum order = Test 29 tables (train_enr, train_plain, val; t29.DATA) + Test 31 train_enr31 (T31_DATA); energy
order = the verified prep32 repack of the same rows ($T32_DATA/en/*.pt, which carry 'perm'). A config refuses tables of
the other order. The enriched half of every batch is drawn from train_enr u train_enr31 (T32_NO_ENR31=1: Test 30 data).
Exact resume: exit code 3 at the wall budget T30_BUDGET_S (model, optimizer, step, batch RNG, best state); rerun the same
command; the validation NLL after load is compared with the one at save (resume_check). Validation adds the switch
diagnostics: mean prefix hazard over valid switch points, mean teacher-forced P(switch | event), and the posterior-mean
switch position (val and >= 2-photon val rows). Test 31 docstring follows.
Test 30 docstring:
Test 30 training (one run per GPU): Test 29's recipe with a Test 30 CONFIG and FIXED update counts (no re-planning);
exact checkpoint/resume when the wall budget T30_BUDGET_S is reached (exit code 3; rerun the same command to resume).
  python train30.py TAG CONFIG SEED UPDATES [BATCH=512] [LR=1e-3]     CONFIG in {cfix, pfix, cflow, pflow}
Test 29 docstring:
Recipe: v3 warm start (encoder, step/role embeddings, GRU + 4 zero columns, plain c MoL) identical in both arms; Adam
(warm-started tensors at LR/3), 1000-update warm-up, cosine to 0; clip 5; FP32 (TF32 off). Loss = exact per-split
mixture NLL (common invariant measure) + lambda * complete-component warm-up (-sum_c log g_c), lambda 0.3 -> 0 linearly
over the first 30% of updates. Batches: half from the test24 species-enriched tables, half from whole unenriched
Test 21c train parts (topology-only enrichment). Validation (Test 21c val parts, whole) every UPDATES/40: mixture NLL,
plain-component (z, c) NLL in v3 units vs v3 on the same rows, partner usage on >= 2-photon rows. Best validation
mixture NLL after 50% of updates is kept. Env: T29_BUDGET_S (wall cap for the training loop; horizon re-planned at
update 300), T29_TINY=1 (smoke)."""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '8')))
import t29
import cfg33 as C
import pret33s
import sched32 as S
import geom29 as G
from c2f29 import eps_to_z
from nutmeg._runtime._brc.full_event_cm_brc_stage_a_polar import PolarStageABRC

FIELDS = C.TAB_KEYS + ('p',)


RUNS = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
T31_DATA = os.environ.get('T31_DATA', RUNS + '/test31_cluster_partners/data' if not t29.LOCAL else os.path.join(HERE, 'data'))
T32_DATA = os.environ.get('T32_DATA', os.path.join(HERE, 'data'))


def load(name, dev, nmax=None, root=None, order='momentum'):
    """A training / validation table of the config's ORDER (energy tables carry 'perm'; momentum tables must not)."""
    if order == 'energy':
        root = os.path.join(T32_DATA, 'en')
    t = torch.load(os.path.join(root or t29.DATA, name), map_location='cpu', weights_only=False)
    assert ('perm' in t) == (order == 'energy'), f'{name}: table order does not match the config order {order}'
    if nmax:
        t = {k: v[:nmax] for k, v in t.items()}
    return {k: v.to(dev) for k, v in t.items() if k in FIELDS}


@torch.no_grad()
def plain_zc_nll(geo, out):
    """Per-row plain-component (z, c) NLL in v3's raw units: -log f_z(z) - log f_c(c) summed over present values."""
    zp = geo['zpres'] & geo['split_ok']
    w = G.brc.mass_window(geo['kap'].clamp_min(0), geo['lo'], geo['A'])
    _, dz, okz = eps_to_z(geo['xi'], w, geo['lo'], geo['A'])
    lz = torch.where(zp & okz, out['lxi'] - torch.log(torch.where(okz, dz, torch.ones_like(dz))), torch.zeros_like(dz))
    lc = torch.where(geo['act'] & geo['split_ok'], out['lc'], torch.zeros_like(dz))
    return -(lz.sum(1) + lc.sum(1)), -lz.sum(1), -lc.sum(1)


def main():
    tag, config, seed, U = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
    arm = 'pret' if C.CONFIGS[config]['partners'] else 'control'
    batch = int(sys.argv[5]) if len(sys.argv) > 5 else 512
    lr = float(sys.argv[6]) if len(sys.argv) > 6 else 1e-3
    tiny = bool(os.environ.get('T29_TINY'))
    budget = float(os.environ.get('T30_BUDGET_S', 'inf'))
    dev = torch.device(os.environ.get('T29_DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu'))
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    m, table = t29.build_m(dev)
    rule = C.rule_of(config)
    switch = C.switch_of(config)
    order = C.order_of(config)
    enr = load('train_enr.pt', dev, 4096 if tiny else None, order=order)
    n_enr24 = len(enr['p'])
    if not os.environ.get('T32_NO_ENR31'):
        e31 = load('train_enr31.pt', dev, 4096 if tiny else None, root=T31_DATA, order=order)
        enr = {k: torch.cat((enr[k], e31[k])) for k in enr}
        del e31
    pla = load('train_plain.pt', dev, 4096 if tiny else None, order=order)
    val = load('val.pt', dev, order=order)
    t_load = time.time() - t0
    pdg = m.catalog.pdg.to(dev)
    vg = ((pdg[val['classes'].long()].masked_fill(~val['slot_mask'], 0) == 22).sum(1) >= 2)
    gv = torch.Generator().manual_seed(7)
    nv, ng = (int(x) for x in os.environ.get('T29_VALN', '1024,256' if tiny else '8192,2048').split(','))
    vidx = torch.randperm(len(val['p']), generator=gv)[:nv].to(dev)
    vgidx = torch.nonzero(vg).flatten()[:ng]
    mdl, loaded = C.build(m, config, seed=seed)
    src = os.environ.get('T33_FROM')
    ft = bool(src)
    gated = bool(C.CONFIGS[config].get('gate'))
    if ft:
        F0 = torch.load(src, map_location='cpu', weights_only=False)
        assert F0['config'] == 'M0f' and F0['seed'] == seed, f'T33_FROM {src}: config {F0["config"]} seed {F0["seed"]} (need M0f, {seed})'
        res_ = mdl.load_state_dict(F0['state'], strict=False)
        assert not res_.unexpected_keys, res_.unexpected_keys
        fresh_ok = ('sw_in.', 'sw_net.', 'sw_d.', 'tp_in.', 'tp_net.', 'ptr0_T.', 't_head.', 'dep_head_T.', 't_role.', 't_c.', 't_flow.',
                    't_phi.', 'pair_in_T.', 'pair_in_clT.', 'gate_net.')
        bad = [k for k in res_.missing_keys if not k.startswith(fresh_ok)]
        assert not bad, f'fine-tune: shared tensors missing from {src}: {bad[:5]}'
        loaded = [k for k in F0['state'] if k in dict(mdl.named_parameters())]
        ft_src = dict(path=src, step=F0.get('step'), updates=F0.get('updates'), fresh=sorted(res_.missing_keys))
        print(tag, 'FINETUNE from', src, 'step', F0.get('step'), 'fresh tensors', len(res_.missing_keys), flush=True)
        del F0
    else:
        ft_src = None
    mdl = mdl.to(dev).train()
    warm = set(loaded)
    # audit change 1: the switch hazard (sw_in, sw_net, hz) is frozen (LR 0) through the complete-component warm-up
    freeze = 0.0                     # Test 33: no hazard freeze (the gate is untangled and EM-fitted)
    rel = -1
    gate_params = [p_ for n_, p_ in mdl.named_parameters() if n_.startswith('gate_net.')]
    gate_ids = {id(p_) for p_ in gate_params}
    groups = S.param_groups(mdl, loaded, lr, freeze=False)
    for gr in groups:
        gr['params'] = [p_ for p_ in gr['params'] if id(p_) not in gate_ids]
    opt = torch.optim.Adam(groups)
    opt_g = torch.optim.Adam(gate_params, lr=0.0) if gate_params else None
    main_params = [p_ for p_ in mdl.parameters() if id(p_) not in gate_ids]
    GATE_LR = float(os.environ.get('T33_GATE_LR', '3e-4'))
    LAM_T = float(os.environ.get('T33_LAMBDA_T', '0.05'))
    EPS0 = float(os.environ.get('T33_EPS', '2e-3'))
    LOOK_STEP = int(os.environ.get('T33_LOOK_STEP', '5000'))
    LOOK_STOP = float(os.environ.get('T33_LOOK_STOP', '-2.0'))

    def ft_sched(step_):
        """(lambda_T, eps) of the fine-tune recipe at update step_."""
        a = 0.9 * U
        lamT = LAM_T if step_ <= a else 0.0
        eps = EPS0 if step_ <= a else EPS0 * max(0.0, (U - step_) / max(U - a, 1.0))
        return lamT, eps
    # audit change 2: the pre-registered 30% look (opened rows only: val + a fixed subset of train_enr)
    look_rows, look_res = [], None
    looks = {}
    if switch:
        look_rows = S.look_rows(val, m.catalog.pdg, 'val', max_rows=4096) + \
            S.look_rows({k: v[:n_enr24] for k, v in enr.items()}, m.catalog.pdg, 'train_enr', max_rows=2048)
        print(tag, 'LOOK rows', len(look_rows), 'look steps', LOOK_STEP, U, flush=True)
    # v3 reference NLL on the same validation rows (teacher forcing, raw (z, c) units)
    ck = t29.load_v3()
    v3 = PolarStageABRC(m.generator.context_width, m.generator.capacity, m.catalog.mode_value.shape[1], polar='tlin', lam=1.0,
                        **ck['options']).to(dev)
    v3.load_state_dict(ck['stage_a']); v3.eval()

    def batches(tab, idx, size):
        for s in range(0, len(idx), size):
            ii = idx[s:s + size]
            bt, enc, Mb = t29.enc_inputs(m, table, tab, ii)
            yield bt, enc, Mb, C.geometry(bt, Mb, rule, switch=switch)

    @torch.no_grad()
    def v3_nll(tab, idx):
        tot = []
        for bt, enc, Mb, geo in batches(tab, idx, 1024):
            pres = torch.stack((geo['zpres'], geo['act']), -1)
            a, parts = v3.nll(enc, torch.zeros_like(geo['act']).long(), geo['z'], geo['u'], pres, geo['frame'].float(),
                              (geo['logY'] - G.LOG_Y_SCALE).float())
            tot.append(torch.stack((a.double(), parts[..., 0].sum(1).double(), parts[..., 1].sum(1).double()), -1))
        return torch.cat(tot)

    v3_val = v3_nll(val, vidx)
    v3_val_g = v3_nll(val, vgidx)

    @torch.no_grad()
    def validate():
        mdl.eval()
        res = {}
        for name, idx, ref in (('val', vidx, v3_val), ('val_2gamma', vgidx, v3_val_g)):
            tot, zc, zz, cc, okr, pp, pr = [], [], [], [], [], [], []
            cp_, cq_ = [], []
            sh_, sp_, ss_ = [], [], []
            for bt, enc, Mb, geo in batches(val, idx, 1024):
                a, out = mdl.nll(enc, geo, diag=True)
                b, bz, bc = plain_zc_nll(geo, out)
                tot.append(a.double()); zc.append(b); zz.append(bz); cc.append(bc); okr.append(geo['row_ok'])
                if mdl.partners:
                    L, Gm = out['Lg'], out['Gg']
                    act = geo['act'] & geo['split_ok'] & (torch.isfinite(L[..., 1:]).any(-1))
                    pri = 1 - torch.softmax(L, -1)[..., 0]
                    post = 1 - torch.softmax(L + Gm, -1)[..., 0]
                    pp.append(pri[act]); pr.append(post[act])
                    if getattr(mdl, 'switch', False):
                        swin = geo['sw_win']
                        sh_.append(torch.exp(out['sw_logh'][swin]))
                        post = out['sw_post']
                        sp_.append(post[:, 1:].sum(1)[geo['row_ok']])
                        pos = (post[:, 1:] * torch.arange(post.shape[1] - 1, device=post.device)[None]).sum(1) / post[:, 1:].sum(1).clamp_min(1e-30)
                        ss_.append(pos[geo['row_ok'] & (post[:, 1:].sum(1) > 1e-6)])
                    if getattr(mdl, 'clusters', False):
                        Mx = geo['act'].shape[1]
                        cp_.append(torch.softmax(L, -1)[..., 1 + Mx:].sum(-1)[act]); cq_.append(torch.softmax(L + Gm, -1)[..., 1 + Mx:].sum(-1)[act])
            ok = torch.cat(okr)
            tot, zc, zz, cc = torch.cat(tot)[ok], torch.cat(zc)[ok], torch.cat(zz)[ok], torch.cat(cc)[ok]
            r = dict(nll=float(tot.mean()), plain_zc=float(zc.mean()), plain_z=float(zz.mean()), plain_c=float(cc.mean()),
                     v3_zc=float(ref[ok, 0].mean()), v3_z=float(ref[ok, 1].mean()), v3_c=float(ref[ok, 2].mean()), rows=int(ok.sum()))
            if pp:
                r['prior_partner'] = float(torch.cat(pp).mean()); r['post_partner'] = float(torch.cat(pr).mean())
            if sh_:
                r['prior_hazard'] = float(torch.cat(sh_).mean()); r['post_switch'] = float(torch.cat(sp_).mean())
                r['post_switch_position'] = float(torch.cat(ss_).mean()) if sum(len(x) for x in ss_) else float('nan')
            if cp_:
                r['prior_cluster'] = float(torch.cat(cp_).mean()); r['post_cluster'] = float(torch.cat(cq_).mean())
            res[name] = r
        mdl.train()
        return res

    gen = torch.Generator(device=dev).manual_seed((3000 if ft else 1000) + seed)
    log, best, best_val = [], None, float('inf')
    every = int(os.environ.get('T29_EVERY', '0')) or (max(U // 40, 100) if not tiny else 50)
    sync = torch.cuda.synchronize if dev.type == 'cuda' else (lambda: None)
    sync(); ts = time.time(); t_train = 0.0
    step, requested = 0, U
    h = batch // 2
    nbad = 0
    os.makedirs(os.path.join(HERE, 'arms'), exist_ok=True)
    rpath = os.path.join(HERE, 'arms', f'{tag}.resume.pt')
    resume_check = None
    gstats = dict(gate_loss=0.0, rows=0)

    def do_look(step_):
        """sched32.look30 at step_ (opened rows only); per-line summaries; written to results/LOOK_<tag>_<step>.json."""
        summ, dec, recs = S.look30(mdl, m, table, {'val': val, 'train_enr': enr}, look_rows, rule, C.geometry, t29.enc_inputs)
        eta = summ.get('by_line', {}).get('eta_pipipi0_gg', {})
        rec_ = dict(step=step_, summary=summ, decision_look30_rule=dec, updates=U, config=config, seed=seed, eps=float(mdl.eps_floor),
                    entries=[dict(rows=r[0], line=r[1], post=r[2], post_any=r[3], hazard=r[4], dNLL=r[5], ok=r[6]) for r in recs])
        os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
        json.dump(rec_, open(os.path.join(HERE, 'results', f'LOOK_{tag}_{step_}.json'), 'w'), indent=1)
        print(tag, 'LOOK', step_, json.dumps(dict(eta_pipipi0_gg=eta, pooled=summ.get('pooled'))), flush=True)
        return rec_, eta

    if os.path.exists(rpath):
        R = torch.load(rpath, map_location='cpu', weights_only=False)
        assert R['config'] == config and R['seed'] == seed and R['updates'] == U and R['batch'] == batch and R.get('rule') == rule and \
            R.get('order') == order and R.get('switch') == switch and R.get('from') == src, 'resume contract mismatch'
        mdl.load_state_dict(R['model']); opt.load_state_dict(R['opt'])
        if opt_g is not None:
            opt_g.load_state_dict(R['opt_g'])
        gen.set_state(R['gen'].to(gen.get_state().device) if R['gen'].device != gen.get_state().device else R['gen'])
        step, log, best_val, nbad, t_train = R['step'], R['log'], R['best_val'], R['nbad'], R['t_train']
        best = R['best']
        looks = R.get('looks', {})
        if gated:
            mdl.eps_floor = ft_sched(step)[1]
        v = validate()
        resume_check = dict(step=step, val_at_save=R['val_at_save'], val_after_load=v['val']['nll'],
                            abs_diff=abs(v['val']['nll'] - R['val_at_save']), resumes=R.get('resumes', 0) + 1)
        print(tag, 'RESUMED', json.dumps(resume_check), flush=True)
        sync(); ts = time.time()
    t_start = time.time()
    while step < U:
        if time.time() - t_start > budget:
            sync(); t_train += time.time() - ts
            v = validate()
            R = dict(model={k: x.detach().cpu() for k, x in mdl.state_dict().items()}, opt=opt.state_dict(),
                     opt_g=opt_g.state_dict() if opt_g is not None else None, gen=gen.get_state(), step=step,
                     log=log, best_val=best_val, best=best, nbad=nbad, t_train=t_train, config=config, seed=seed, updates=U, batch=batch,
                     rule=rule, order=order, switch=switch, val_at_save=v['val']['nll'], resumes=(resume_check or {}).get('resumes', 0),
                     looks=looks, freeze=freeze, **{'from': src})
            torch.save(R, rpath + '.tmp'); os.replace(rpath + '.tmp', rpath)
            print(tag, 'CHECKPOINT_FOR_RESUME at step', step, 'val', v['val']['nll'], flush=True)
            sys.exit(3)
        step += 1
        lam = 0.0 if ft else 0.3 * max(0.0, 1.0 - step / (0.3 * U))
        lamT, eps = ft_sched(step) if gated else (0.0, 0.0)
        if gated:
            mdl.eps_floor = eps
        S.set_lrs(opt, step, U, freeze)
        if opt_g is not None:
            for gr in opt_g.param_groups:
                gr['lr'] = GATE_LR * min(1.0, step / 1000)
        loss_sum, rows = 0.0, 0
        opt.zero_grad(set_to_none=True)
        if opt_g is not None:
            opt_g.zero_grad(set_to_none=True)
        for tab in (enr, pla):
            ii = torch.randint(0, len(tab['p']), (h,), generator=gen, device=dev)
            bt, enc, Mb = t29.enc_inputs(m, table, tab, ii)
            geo = C.geometry(bt, Mb, rule, switch=switch)
            tot, out = mdl.nll(enc, geo, aux=lam)
            ok = geo['row_ok'] & torch.isfinite(tot)
            nbad += int((~ok).sum())
            L = tot[ok].sum() / batch
            if gated:
                aT = out['auxT']
                L = L + lamT * aT[ok & torch.isfinite(aT)].sum() / batch
                lg_ = pret33s.gate_loss(out, geo)
                Lg = lg_[ok].sum() / batch
                L = L + Lg
                gstats['gate_loss'] += float(Lg) * batch; gstats['rows'] += int(ok.sum())
            L.backward()
            loss_sum += float(tot[ok].sum()); rows += int(ok.sum())
        gn = torch.nn.utils.clip_grad_norm_(main_params, 5.0)
        if not torch.isfinite(gn):
            raise FloatingPointError(f'nonfinite gradient at step {step}')
        opt.step()
        if opt_g is not None:
            gg = torch.nn.utils.clip_grad_norm_(gate_params, 5.0)
            if not torch.isfinite(gg):
                raise FloatingPointError(f'nonfinite gate gradient at step {step}')
            opt_g.step()
        if switch and look_rows and step in (LOOK_STEP, U) and str(step) not in looks:
            sync(); t_train += time.time() - ts
            rec_, eta = do_look(step)
            looks[str(step)] = dict(rec_, entries=None)
            if step == LOOK_STEP and step < U and eta.get('n', 0) > 0 and eta['dNLL_mean'] >= LOOK_STOP:
                state = {k: x.detach().cpu() for k, x in mdl.state_dict().items()}
                torch.save(dict(state=state, final_state=state, arm=arm, config=config, seed=seed, rule=rule, order=order, switch=switch, step=step,
                                updates=U, batch=batch, lr=lr, options=dict(t29.load_v3()['options']), v3=t29.V3, stopped_at_look=True, **{'from': src}),
                           os.path.join(HERE, 'arms', f'{tag}.stopped.pt'))
                json.dump(dict(tag=tag, config=config, seed=seed, updates=U, stopped_at_step=step, looks=looks, log=log, train_s=t_train,
                               s_per_update=t_train / max(step, 1), rule=f'stop iff mean dNLL(s*) on eta_pipipi0_gg look rows >= {LOOK_STOP}'),
                          open(os.path.join(HERE, 'results', f'train_{tag}.json'), 'w'), indent=1)
                if os.path.exists(rpath):
                    os.replace(rpath, rpath + '.stopped')
                print(tag, 'STOPPED_AT_LOOK', step, flush=True)
                sys.exit(4)
            ts = time.time()
        if step % every == 0 or step == U:
            sync(); t_train += time.time() - ts
            v = validate()
            rec = dict(step=step, train=loss_sum / max(rows, 1), lam=lam, lamT=lamT, eps=eps, lr=opt.param_groups[1]['lr'], grad_norm=float(gn),
                       s_per_update=t_train / step, wall=time.time() - t0, bad_rows=nbad, **{k: v[k] for k in v})
            if gated:
                rec['gate_loss'] = gstats['gate_loss'] / max(gstats['rows'], 1); gstats = dict(gate_loss=0.0, rows=0)
            log.append(rec)
            print(tag, json.dumps(rec), flush=True)
            if not ft and step >= 0.5 * U and v['val']['nll'] < best_val:
                best_val = v['val']['nll']
                best = dict(step=step, state={k: x.detach().cpu().clone() for k, x in mdl.state_dict().items()})
            ts = time.time()
    if ft or best is None:          # fine-tunes keep the FINAL state (eps = 0 at U)
        best = dict(step=step, state={k: x.detach().cpu().clone() for k, x in mdl.state_dict().items()})
        best_val = log[-1]['val']['nll'] if log else float('nan')
    os.makedirs(os.path.join(HERE, 'arms'), exist_ok=True); os.makedirs(os.path.join(HERE, 'results'), exist_ok=True)
    if os.path.exists(rpath):
        os.replace(rpath, rpath + '.done')
    ckpt = dict(state=best['state'], final_state={k: x.detach().cpu() for k, x in mdl.state_dict().items()}, arm=arm, config=config, seed=seed, rule=rule, order=order, switch=switch,
                step=best['step'], updates=U, batch=batch, lr=lr, options=dict(t29.load_v3()['options']), v3=t29.V3, freeze=freeze,
                finetune=ft_src, eps_final=float(getattr(mdl, 'eps_floor', 0.0)), **{'from': src})
    torch.save(ckpt, os.path.join(HERE, 'arms', f'{tag}.pt.tmp')); os.replace(os.path.join(HERE, 'arms', f'{tag}.pt.tmp'), os.path.join(HERE, 'arms', f'{tag}.pt'))
    res = dict(tag=tag, arm=arm, config=config, seed=seed, updates=U, updates_requested=requested, resume_check=resume_check, batch=batch, lr=lr, best_step=best['step'],
               best_val_nll=best_val, rows_enr=len(enr['p']), rows_enr24=n_enr24, rows_plain=len(pla['p']), rows_val=len(val['p']), load_s=t_load, rule=rule, order=order, switch=switch,
               train_s=t_train, wall_s=time.time() - t0, bad_rows=nbad, warm_loaded=sorted(warm), log=log, freeze=freeze, finetune=ft_src,
               looks=looks, gpu=torch.cuda.get_device_name(0) if dev.type == 'cuda' else 'cpu', params=sum(p.numel() for p in mdl.parameters()))
    json.dump(res, open(os.path.join(HERE, 'results', f'train_{tag}.json'), 'w'), indent=1)
    print('DONE', tag, best['step'], best_val, flush=True)

if __name__ == '__main__':
    main()
