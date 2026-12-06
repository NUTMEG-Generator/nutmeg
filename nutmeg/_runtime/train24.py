"""Test 24 training. Usage:
  python train24.py assemble                      -> prep/set_train.pt, prep/set_val.pt (truth CM momenta + encoder inputs)
  python train24.py TAG MODE UPDATES [BATCH] [LR]  MODE in A | A0 | B; writes arms/TAG.pt, results/train_TAG.json
Env: T24_BUDGET_S (wall cap; cosine re-planned at step 201), T24_OPTS (JSON model options)."""
import json, math, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, 'source'))
import torch
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '16')))
import t24
from t24 import t21c
from azimuth_partner import AzimuthPartner
import pair_line_density as pld

KEEP = t21c.INIT_KEYS + ('classes', 'modes', 'fixed_mass', 'variable', 'slot_mask', 'scalars')
DEC = ('radial_t', 'direction_t', 'mass_coordinate_t', 'fixed_mass64', 'mass_lower', 'P', 'basis', 'reference', 'variable', 'slot_mask')
V3 = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test21c_brc_stage_a_gpu/stage_a_selected_v3.pt'


def assemble(names, out):
    parts = []
    for nm in names:
        t = torch.load(os.path.join(HERE, 'prep', f'{nm}.pt'), map_location='cpu', weights_only=False)
        ok_all, p_all = [], []
        for s in range(0, len(t['z']), 8192):
            bt = {k: t[k][s:s + 8192] for k in DEC}
            d = t24.decode_truth(bt)
            ok_all.append(d['valid']); p_all.append(d['p4_cm'])
        ok = torch.cat(ok_all)
        d = {k: t[k][ok] for k in KEEP}
        d['p'] = torch.cat(p_all)[ok]
        parts.append(d)
    M = max(x['slot_mask'].shape[1] for x in parts)
    assert all(x['slot_mask'].shape[1] == M for x in parts), 'slot capacity differs across tables'
    tab = {k: torch.cat([x[k] for x in parts]) for k in parts[0]}
    torch.save(tab, out + '.tmp'); os.replace(out + '.tmp', out)
    return len(tab['p'])


def enc_inputs(m, table, tab, idx):
    bt = {k: v[idx] for k, v in tab.items()}
    Mb = int(bt['slot_mask'].sum(1).max())
    init = {k: bt[k] for k in t21c.INIT_KEYS}
    init['projectile_index'] = init['projectile_index'].long(); init['initial_species_id'] = init['initial_species_id'].long()
    with torch.no_grad():
        memory, memory_mask, _ = m._context(init)
        classes = bt['classes'][:, :Mb].long(); fixed = bt['fixed_mass'][:, :Mb]; variable = bt['variable'][:, :Mb]
        identity = table[classes] + m.support_projection(torch.stack((torch.log1p(fixed), variable.to(fixed)), -1).to(table))
    enc = (identity, bt['modes'][:, :Mb].long(), bt['slot_mask'][:, :Mb], memory, memory_mask, bt['scalars'])
    return bt, enc, Mb


def build_model(m, mode, opts=None):
    az = AzimuthPartner(m.generator.context_width, m.generator.capacity, m.catalog.mode_value.shape[1], mode=mode, **(opts or {}))
    ck = torch.load(V3, map_location='cpu', weights_only=False)['stage_a']
    enc = {k[len('inner.encoder.'):]: v for k, v in ck.items() if k.startswith('inner.encoder.')}
    if (opts or {}).get('width', 64) == 64 and (opts or {}).get('enc_layers', 1) == 1:
        az.encoder.load_state_dict(enc)
    return az


def main():
    if sys.argv[1] == 'assemble':
        tr = open(os.path.join(HERE, 'train_parts.txt')).read().split()
        va = open(os.path.join(HERE, 'val_parts.txt')).read().split()
        print('val', assemble(va, os.path.join(HERE, 'prep', 'set_val.pt')), flush=True)
        print('train', assemble(tr, os.path.join(HERE, 'prep', 'set_train.pt')), flush=True)
        return
    tag, mode, U = sys.argv[1], sys.argv[2], int(sys.argv[3])
    batch = int(sys.argv[4]) if len(sys.argv) > 4 else 256
    lr = float(sys.argv[5]) if len(sys.argv) > 5 else 1e-3
    opts = json.loads(os.environ.get('T24_OPTS', '{}'))
    budget = float(os.environ.get('T24_BUDGET_S', '1e9'))
    torch.manual_seed(1234)
    m = t21c.build()
    with torch.no_grad():
        table = m._identity(torch.arange(m.catalog.size))
    tr = torch.load(os.path.join(HERE, 'prep', 'set_train.pt'), weights_only=False, mmap=True)
    va = torch.load(os.path.join(HERE, 'prep', 'set_val.pt'), weights_only=False, mmap=True)
    pdg = m.catalog.pdg
    vg = (pdg[va['classes'].long()].masked_fill(~va['slot_mask'], 0) == 22).sum(1) >= 2
    g = torch.Generator().manual_seed(7)
    vidx = torch.randperm(len(va['p']), generator=g)[:3072]
    vgidx = torch.nonzero(vg).flatten()[:1024]
    az = build_model(m, mode, opts)
    opt = torch.optim.Adam(az.parameters(), lr=lr)
    N = len(tr['p']); t0 = time.time(); log = []; best = (math.inf, -1); st = None
    os.makedirs(os.path.join(HERE, 'arms'), exist_ok=True)

    def val():
        az.eval(); tot = []
        with torch.no_grad():
            for idx_set in (vidx, vgidx):
                s = 0.0; nsp = 0
                for a in range(0, len(idx_set), 512):
                    idx = idx_set[a:a + 512]
                    bt, enc, Mb = enc_inputs(m, table, va, idx)
                    l = az.nll(enc, bt['p'][:, :Mb], bt['slot_mask'][:, :Mb])
                    s += float(l.sum()); nsp += int((bt['slot_mask'].sum(1) - 1).clamp_min(0).sum())
                tot.append(s / max(nsp, 1))
        az.train(); return tot

    step = 0
    while step < U:
        lr_now = lr * min(1.0, (step + 1) / 300) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / U)))
        for gp in opt.param_groups:
            gp['lr'] = lr_now
        az.s_now.fill_(pld.width_schedule(step, U, az.s_start, az.s_end, 0.6))
        idx = torch.randint(0, N, (batch,), generator=g)
        bt, enc, Mb = enc_inputs(m, table, tr, idx)
        loss = az.nll(enc, bt['p'][:, :Mb], bt['slot_mask'][:, :Mb]).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(az.parameters(), 5.0)
        opt.step()
        step += 1
        if step == 201:
            spu = (time.time() - t0) / 200
            U2 = min(U, int((budget - 900) / spu)) if budget < 1e8 else U
            print(f'measured {spu:.3f} s/update -> updates = {U2}', flush=True)
            U = max(U2, 400)
        if step % 500 == 0 or step == U:
            v, vgam = val()
            rec = dict(step=step, train=float(loss), val=v, val_2gamma=vgam, s=float(az.s_now), lr=lr_now, wall=time.time() - t0)
            log.append(rec); print(json.dumps(rec), flush=True)
            if step >= 0.6 * U and v < best[0]:   # selection only once the atom width has reached its floor
                best = (v, step)
                torch.save(dict(state=az.state_dict(), mode=mode, opts=opts, step=step), os.path.join(HERE, 'arms', f'{tag}.pt.tmp'))
                os.replace(os.path.join(HERE, 'arms', f'{tag}.pt.tmp'), os.path.join(HERE, 'arms', f'{tag}.pt'))
    json.dump(dict(tag=tag, mode=mode, opts=opts, updates=U, batch=batch, lr=lr, best=best, log=log, rows=N, wall=time.time() - t0),
              open(os.path.join(HERE, 'results', f'train_{tag}.json'), 'w'), indent=1)
    print('DONE', tag, best, flush=True)


if __name__ == '__main__':
    main()
