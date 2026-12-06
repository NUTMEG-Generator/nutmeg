"""UQ front E: parse sidecars for mixed shards with the unchanged producers of Tests 61 (S0C groups, prod61.py) and 65 (S0P
candidates, prod65.py). Both read their training-shard directory from a module constant TABLE; prod65 also reads the S0C
sidecars (S0C_PARSE). Only those constants are redirected, in this process. Run with OMP_NUM_THREADS=1 (the producers fork
their pools after loading data with torch; threads in the parent deadlock the children).
    python -m zp.prod65_mixed MIXED_DIR OUT NPROC
OUT/parse61 = an S0C sidecar directory for SC_PARSE61 (links to the stock val / cohort / ext sidecars + train__ar_mix_*.npz);
OUT/s0p     = an s0p directory for SC_PARSE65 (links to every stock s0p entry except parse/; parse/ = links to the stock non-train
              sidecars + the new train sidecars)."""
import glob
import os
import shutil
import sys

R = '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs'
S0P = R + '/test65_free_chooser_prob_groups/s0p'
T61 = R + '/test61_parsed_composites'


def link_all(src, dst, skip_prefix='train__'):
    os.makedirs(dst, exist_ok=True)
    for e in os.listdir(src):
        if not e.startswith(skip_prefix) and e.endswith('.npz') and not os.path.exists(os.path.join(dst, e)):
            os.symlink(os.path.join(src, e), os.path.join(dst, e))


def proxy_tables(mixed, out):
    """The frozen parsers index a stock-size catalog (277 classes). Rows built with open-catalog remnants (class >= the stock
    size) are given to the parsers with each such remnant replaced by its stock proxy nucleus (open catalog proxy_class).
    Stated approximation: the parse looks for decay lines among hadrons; the remnant's identity enters only through that
    class index. Shards without open classes are linked unchanged. Returns the directory the parsers should read."""
    import torch
    paths = sorted(glob.glob(os.path.join(mixed, 'ar_*.pt')))
    need = []
    for p in paths:
        d = torch.load(p, map_location='cpu', weights_only=False)
        if int(d['classes'].max()) >= 277:
            need.append(p)
    if not need:
        return mixed, 0
    pc = os.path.join(out, 'proxy_class.pt')       # written in the G4 environment: python -m zp.prod65_mixed --proxy OUT
    if os.path.exists(pc):
        proxy = torch.load(pc).long()
    else:
        from .build_open import default_open_catalog
        proxy = torch.as_tensor(default_open_catalog()['proxy_class']).long()
    pdir = os.path.join(out, '_proxy_tables')
    os.makedirs(pdir, exist_ok=True)
    for p in paths:
        q = os.path.join(pdir, os.path.basename(p))
        if os.path.exists(q):
            continue
        if p in need:
            d = torch.load(p, map_location='cpu', weights_only=False)
            c = d['classes'].long()
            d['classes'] = proxy[c].to(d['classes'].dtype)
            torch.save(d, q)
        else:
            os.symlink(p, q)
    return pdir, len(need)


def main():
    if sys.argv[1] == '--proxy':
        import torch
        from . import build_world as BW
        BW._ar().env('cpu')                         # puts the pinned nutmeg tree on sys.path (as the table builder does)
        s76 = R + '/test76_initial_tokens/source76'
        if s76 not in sys.path:
            sys.path.append(s76)
        from .build_open import default_open_catalog
        os.makedirs(sys.argv[2], exist_ok=True)
        torch.save(torch.as_tensor(default_open_catalog()['proxy_class']).long(), os.path.join(sys.argv[2], 'proxy_class.pt'))
        return
    mixed, out, nproc = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(out, exist_ok=True)
    mixed, nproxy = proxy_tables(mixed, out)
    print(f'parse input: {mixed} ({nproxy} shards with open-catalog remnants given as proxies)', flush=True)
    p61, s0p = os.path.join(out, 'parse61'), os.path.join(out, 's0p')
    # ---- S0C (Test 61)
    link_all(os.path.join(T61, 'parse'), p61)
    if not glob.glob(os.path.join(p61, 'train__ar_mix_*.npz')):
        sys.path.insert(0, os.path.join(T61, 'scripts_s0c'))
        import prod61
        prod61.TABLE = mixed
        srcs0 = prod61.sources
        prod61.sources = lambda: [s for s in srcs0() if s[0] == 'train']
        tmp = os.path.join(out, 'parse61_new')
        sys.argv = ['prod61.py', os.path.join(T61, 'results_s0c', 'FREEZE61_S0C.json'), os.path.join(T61, 'tables_s0c'), tmp, '0.8',
                    '0.0005', nproc]
        prod61.main()
        for e in os.listdir(tmp):
            if e.startswith('train__'):
                os.replace(os.path.join(tmp, e), os.path.join(p61, e))
        sys.path.remove(os.path.join(T61, 'scripts_s0c'))
        for m in ('t61core', 't61parse', 'prod61'):
            sys.modules.pop(m, None)
    # ---- S0P (Test 65)
    os.makedirs(os.path.join(s0p, 'parse'), exist_ok=True)
    for e in os.listdir(S0P):
        if e != 'parse' and not os.path.exists(os.path.join(s0p, e)):
            os.symlink(os.path.join(S0P, e), os.path.join(s0p, e))
    link_all(os.path.join(S0P, 'parse'), os.path.join(s0p, 'parse'))
    sys.path.insert(0, os.path.join(S0P, 'scripts'))
    import prod65
    prod65.TABLE = mixed
    prod65.S0C_PARSE = p61
    tdir = os.path.join(S0P, 'tables', 'p015_q10')
    tmp = os.path.join(out, 's0p_new')
    sys.argv = ['prod65.py', tdir, tmp, nproc, '--only', 'train', '--off-json', os.path.join(tdir, 'peakshape_v2a.json'),
                '--voc', os.path.join(S0P, 'VOC65.json'), '--version', 'v2a']
    prod65.main()
    for e in os.listdir(tmp):
        if e.startswith('train__'):
            os.replace(os.path.join(tmp, e), os.path.join(s0p, 'parse', e))
    if nproxy:
        shutil.rmtree(os.path.join(out, '_proxy_tables'))     # temporary parser inputs (this run's own files)


if __name__ == '__main__':
    main()
