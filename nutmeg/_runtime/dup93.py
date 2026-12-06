"""Test 93: distinct-event gate (superintendent's rule, 22 Nov, after the seed bug that gave 65,536 distinct events x 16):
every pool / evaluation builder counts distinct generated events by a hash of their momenta (and log density when present) and
fails below 0.999 distinct, before anything reads the file.
    python dup93.py FILE [FILE ...]      (pool tables or evaluation draw files; the check runs ACROSS all files given)"""
import json
import sys

import torch

MIN_DISTINCT = 0.999


def row_hash(p, mask=None, lp=None):
    """int64 hash per event from its momenta (rounded to 1e-9 GeV) and, if given, its log density (1e-6)."""
    p = p.double()
    if mask is not None:
        p = p * mask[..., None].double()
    w = torch.arange(1, p.shape[1] * p.shape[2] + 1, dtype=torch.float64).view(1, p.shape[1], p.shape[2])
    h = torch.round((p * w).sum((1, 2)) * 1e9).long()
    h = h * 1000003 + torch.round(p.abs().sum((1, 2)) * 1e9).long()
    if lp is not None:
        h = h * 7919 + torch.round(lp.double() * 1e6).long()
    return h


def distinct(hashes):
    n = len(hashes)
    u = torch.unique(hashes)
    return dict(rows=n, distinct=len(u), fraction=len(u) / max(n, 1))


def file_hashes(path):
    x = torch.load(path, map_location='cpu', weights_only=False)
    if 'lab_model' in x:                                 # evaluation draw file: every non-failed draw
        lab, mask, fail = x['lab_model'], x['mask_model'], x['fail_model']
        D, N = fail.shape
        keep = ~fail.reshape(-1)
        return row_hash(lab.reshape(D * N, *lab.shape[2:])[keep], mask.reshape(D * N, -1)[keep])
    return row_hash(x['p'], x['slot_mask'], x.get('lp0'))


if __name__ == '__main__':
    h = torch.cat([file_hashes(f) for f in sys.argv[1:]])
    r = distinct(h)
    r['passed'] = r['fraction'] >= MIN_DISTINCT
    print('DUP93', json.dumps(dict(r, files=len(sys.argv) - 1)))
    sys.exit(0 if r['passed'] else 4)
