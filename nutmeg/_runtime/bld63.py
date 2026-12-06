"""Test 63 O1 (object order, DESIGN63): batch builder side.

reorder_rows(rows): every row's slots are permuted into the FLATTENED OBJECT ORDER of obj63 (objects by descending CM |p| of
  their total momentum, a group's slots contiguous in its canonical internal order, the remnant last); per-slot fields are
  gathered, lep_slot is remapped, the sidecar groups (g61_top / g61_sub) are rewritten in the new slot bits (kept groups only),
  and rows['o63_perm'] holds new slot -> original slot. Rows without kept groups keep the ranked order (identity), so on them
  O1's inputs equal C''s.
install(FS, GF): fastsc.finish reorders before building (stream / builder process), GF.geometry adds geo['c63o'] and (geo63,
  C''s wrapper) geo['c63cls'], the slot classes the count encoder and the chooser read.
c63_geometry(bt, Mb, geo): the chooser's object steps on the (reordered) rows, row-major:
  o_b, o_j          row and first slot of the object (a group: its first slot)
  o_tgt             target option (chooser63 order): the slot's catalog class (free particle) or NCAT + VOC62 class (group)
  o_len             slots the object occupies
  o_cnt             remaining SPECIES-CODE counts of the independent slots j .. n-2 BEFORE the pick [NO, NSP] (class
                    admissibility; the chooser's own catalog-class counts come from chooser63.remaining_counts_tf)
  o_n, has          object steps; has_grp per row
Admissibility (in the model, counts only): a catalog class iff its remaining count > 0 (chooser63); VOC62 class c iff its top
multiset (species codes) <= o_cnt."""
from __future__ import annotations

import numpy as np
import torch

import bld61 as BL61
import cmp62 as CM
import obj63 as OB
from bld59 import _elig_bits

SLOT_KEYS = ('classes', 'modes', 'fixed_mass', 'variable', 'slot_mask', 'fixed_mass64', 'mass_lower', 'reference', 'p')
_installed = {}
CATALOG = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test59_recursive_subsystems/data/catalog_cache.pt'
_PDG = {}


def _spc(classes):
    dev = classes.device
    return BL61.spc_table(dev)[classes.long().clamp_min(0)]


def row_perms(rows):
    """CPU: (perm [N, M] int64 (identity where unchanged), new tops [N, NT_ROW], new subs [N, NT_ROW, NSUB], stats)."""
    CM.ensure()
    sm = rows['slot_mask']
    N, M = sm.shape
    perm = torch.arange(M).repeat(N, 1)
    tops = torch.zeros(N, BL61.NT_ROW, dtype=torch.int64)
    subs = torch.zeros(N, BL61.NT_ROW, BL61.NSUB, dtype=torch.int64)
    st = dict(rows=N, rows_grp=0, groups=0, kept=0, changed=0)
    if 'g61_top' not in rows:
        return perm, tops, subs, st
    gt = rows['g61_top'].cpu()
    has = (gt != 0).any(1)
    idx = has.nonzero().flatten().tolist()
    if not idx:
        return perm, tops, subs, st
    sel = torch.tensor(idx)
    p = rows['p'][sel.to(rows['p'].device)].double().cpu().numpy()
    sp = _spc(rows['classes'][sel.to(rows['classes'].device)]).cpu().numpy()
    n = sm[sel.to(sm.device)].sum(1).cpu().numpy().astype(np.int64)
    ls = rows['lep_slot'][sel.to(rows['lep_slot'].device)].cpu().numpy(); lok = rows['lep_ok'][sel.to(rows['lep_ok'].device)].cpu().numpy()
    eb = _elig_bits(n, ls, lok)
    gs_all = rows['g61_sub'].cpu()
    for i, b in enumerate(idx):
        nb = int(n[i])
        gs = [(int(gt[b, k]), tuple(int(x) for x in gs_all[b, k] if int(x))) for k in range(gt.shape[1]) if int(gt[b, k])]
        res = OB.row_objects(p[i, :nb], OB.minv(p[i, :nb]), sp[i, :nb], nb, int(eb[i]), gs)
        st['rows_grp'] += 1; st['groups'] += len(gs); st['kept'] += len(res['kept'])
        if res['perm'] != list(range(nb)):
            st['changed'] += 1
            perm[b, :nb] = torch.tensor(res['perm'])
        for k, (C, ss, _) in enumerate(res['kept'][:BL61.NT_ROW]):
            tops[b, k] = C
            for t, D in enumerate(ss[:BL61.NSUB]):
                subs[b, k, t] = D
    return perm, tops, subs, st


def reorder_rows(rows):
    perm, tops, subs, st = row_perms(rows)
    dev = rows['slot_mask'].device
    pg = perm.to(dev)
    out = dict(rows)
    for k in SLOT_KEYS:
        if k in rows:
            v = rows[k]
            ix = pg.view(pg.shape + (1,) * (v.dim() - 2)).expand_as(v)
            out[k] = v.gather(1, ix)
    if 'lep_slot' in rows:
        inv = torch.argsort(pg, 1)
        ls = rows['lep_slot'].long().clamp(0, pg.shape[1] - 1)
        out['lep_slot'] = inv.gather(1, ls[:, None])[:, 0].to(rows['lep_slot'].dtype)
    if 'g61_top' in rows:
        out['g61_top'] = tops.to(rows['g61_top'].device, rows['g61_top'].dtype)
        out['g61_sub'] = subs.to(rows['g61_sub'].device, rows['g61_sub'].dtype)
    out['o63_perm'] = pg
    return out, st


def c63_geometry(bt, Mb, geo):
    """Object steps of the (reordered) rows: free slots and the groups of bt['g61_top'] (contiguous by construction).
    Vectorised: every independent slot is a step except the non-first slots of a group; a group's first slot carries the
    target NSP + class and its length. Order: row-major, ascending slot."""
    CM.ensure()
    dev = bt['p'].device
    sm = bt['slot_mask'][:, :Mb].bool()
    B = sm.shape[0]
    n = sm.sum(1)
    ar = torch.arange(Mb, device=dev)[None]
    ind = sm & (ar < (n - 1)[:, None])                                   # independent slots
    sp = _spc(bt['classes'][:, :Mb]).clamp(0, CM.NSP - 1)
    oh = torch.nn.functional.one_hot(sp, CM.NSP) * ind[..., None]
    cnt = oh.flip(1).cumsum(1).flip(1)                                     # remaining species counts from slot j on (before the pick)
    step = ind.clone()
    ncat = int(BL61.spc_table(dev).shape[0])                              # chooser options: catalog classes, then NCAT + VOC62 class
    tgt = bt['classes'][:, :Mb].long().clamp_min(0)
    ln = torch.ones(B, Mb, dtype=torch.int64, device=dev)
    has = torch.zeros(B, dtype=torch.bool, device=dev)
    if 'g61_top' in bt:
        tops = bt['g61_top'].cpu().numpy(); subs = bt['g61_sub'].cpu().numpy()
        spn = sp.cpu().numpy()
        rows = np.nonzero((tops != 0).any(1))[0].tolist()
        if rows:
            st_np = step.cpu().numpy(); tg_np = tgt.cpu().numpy(); ln_np = ln.cpu().numpy()
            for b in rows:
                for k in range(tops.shape[1]):
                    C = int(tops[b, k])
                    if not C:
                        continue
                    mem = [i for i in range(Mb) if (C >> i) & 1]
                    assert mem == list(range(mem[0], mem[-1] + 1)), ('group not contiguous', b, C)
                    ss = tuple(int(x) for x in subs[b, k] if int(x))
                    cls = CM.class_of(C, ss, spn[b])
                    assert cls >= 0, ('kept group without a class', b, C)
                    st_np[b, mem[1:]] = False
                    tg_np[b, mem[0]] = ncat + cls
                    ln_np[b, mem[0]] = len(mem)
            step = torch.from_numpy(st_np).to(dev); tgt = torch.from_numpy(tg_np).to(dev); ln = torch.from_numpy(ln_np).to(dev)
            hb = torch.zeros(B, dtype=torch.bool); hb[rows] = True
            has = hb.to(dev)
    ob, oj = step.nonzero(as_tuple=True)
    return dict(o_n=int(len(ob)), o_b=ob, o_j=oj, o_tgt=tgt[ob, oj], o_len=ln[ob, oj], o_cnt=cnt[ob, oj], has_grp=has, ncat=ncat)


def install(FS, GF):
    """fastsc.finish reorders the rows first; GF.geometry adds c63. Idempotent per module."""
    if not _installed.get(('fs', id(FS))):
        base_finish = FS.finish

        def finish(m, table, rows, Mb, rule, switch, trim_natural=False):
            rows, _ = reorder_rows(rows)
            return base_finish(m, table, rows, Mb, rule, switch, trim_natural=trim_natural)
        FS.finish = finish
        _installed[('fs', id(FS))] = True
    if not _installed.get(('gf', id(GF))):
        import geo63
        geo63.install_geometry(GF)
        base = GF.geometry

        def geometry(bt, Mb, rule=None, switch=False):
            geo = base(bt, Mb, rule, switch)
            geo['c63o'] = c63_geometry(bt, Mb, geo)
            return geo
        GF.geometry = geometry
        _installed[('gf', id(GF))] = True
