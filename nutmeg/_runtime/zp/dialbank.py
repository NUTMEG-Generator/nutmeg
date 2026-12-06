"""UQ front E, M2 (24 Nov 2026), P5: the dial-universe loader for the 10M multi-dial tune-A bank (REWEIGHT_H5.md). New file.

Bank format (EOS .../zp_reweight_multidial_20261123/h5_v2/, read 24 Nov):
  train/h5v2_zprw_numu_ar40_multidial_20261123_train_0000..0009.h5   H5 v2, 1M events each; coherent flag train/metadata/coh
  reweight_weights.h5 (sidecar, aligned row for row with the shards in index order):
    events/w [N, 8] f4, events/job [N] i4, events/event_in_job [N] i4, events/shard [N] i2, events/row_in_shard [N] i4
    draws/twk [1000, 8, 38] f8 (APPLIED tweaks, sigma units; NaN at the two intranuke cushions), draws/twk_raw, draws/amp
    [1000, 8], draws/dials [38] names, draws/included [38] bool; shards/file [10], shards/n_events, shards/row_start
Rules (RUNCARD_M2.md (b), decision D6):
  * per-row job draw: a row of job j carries ONE of job j's 8 draws, d = valid_draws(j)[h(seed, row id) mod n_valid(j)], a
    deterministic function of the row's id (survives builder processes, re-builds and resume);
  * the dial vector is draws/twk[j, d] with the INACTIVE dials set to 0. Default (aligned with the M2 table build, 24 Nov):
    COH_RULE_INACTIVE = the two cushions FrInel_pi, FrInel_N + MaCOHpi, R0COHpi (the bank's checks.json rule for coherent
    events at weight 1), i.e. 34 active dials; inactive=CUSHIONS gives the run card's 36. NaN never reaches the dial MLP;
  * coherent events (H5 metadata/coh == 1) get RAW weight 1 in every draw (their bank weights are invalid);
  * per-universe normalisation as zp/worlds.py: w <- w_raw / mean_j,d(w_raw) (mean over job j's events, coherent at 1), cap
    `cap` (zp/loss.py CAP = 10); the removed total-rate change mean_j,d is stored per universe (rate_ratio), not trained;
  * draws with amplitude >= drop_amp (1.5) and a zero-weight fraction above drop_zero_frac (5 %, non-coherent events) are
    dropped (never drawn); capped mixing dials are boundary values (twk = min(1, amp |n|)), flagged in the contract;
  * 100 of the 1,000 jobs (800 dial vectors) are HELD OUT: jobs 900-999 (= H5 shard 9; the table build's rule), or an
    explicit list / a seeded permutation (heldout_seed) when asked; rows of held-out jobs get keep = False.
Output columns per row (columns()): zp_dial [n, 1, 38] f4 (3-D on purpose: zmap.py / t29.trim), zp_w [n] f8, zp_dial_job [n]
i8, zp_dial_draw [n] i8 (the table build's names), zp_dial_rate [n] f8 (= rate_ratio of the row's universe). contract() is the registry's top-level 'dial'."""
from __future__ import annotations

import hashlib
import os

import numpy as np
import torch

CUSHIONS = ('FrInel_pi', 'FrInel_N')
COH_RULE_INACTIVE = CUSHIONS + ('MaCOHpi', 'R0COHpi')
MIXING = ('FrCEx_pi', 'FrInel_pi', 'FrAbs_pi', 'FrPiProd_pi', 'FrCEx_N', 'FrInel_N', 'FrAbs_N', 'FrPiProd_N')


def _mix64(x):
    """splitmix64 finaliser on uint64 numpy arrays."""
    x = np.asarray(x, dtype=np.uint64).copy()
    with np.errstate(over='ignore'):
        x ^= x >> np.uint64(30); x *= np.uint64(0xBF58476D1CE4E5B9)
        x ^= x >> np.uint64(27); x *= np.uint64(0x94D049BB133111EB)
        x ^= x >> np.uint64(31)
    return x


def row_hash(seed, row_id):
    with np.errstate(over='ignore'):
        return _mix64(_mix64(np.full(np.shape(row_id), int(seed) & 0xFFFFFFFFFFFFFFFF, dtype=np.uint64))
                      + np.asarray(row_id, dtype=np.int64).astype(np.uint64))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


class DialBank:
    def __init__(self, path, *, coh=None, n_heldout=100, heldout_seed=None, heldout_jobs=None, inactive=COH_RULE_INACTIVE, drop_amp=1.5,
                 drop_zero_frac=0.05, cap=10.0, dial_key='twk', with_sha=True):
        """path: reweight_weights.h5. coh: [N] bool (H5 metadata/coh of the bank rows in sidecar order) or None (read from
        the shards next to the sidecar, train/<shards/file>)."""
        import h5py
        self.path = os.path.abspath(path)
        with h5py.File(path, 'r') as f:
            self.names = [x.decode() if isinstance(x, bytes) else str(x) for x in f['draws/dials'][:]]
            self.twk = np.asarray(f[f'draws/{dial_key}'][:], dtype=np.float64)          # [J, 8, D]
            self.amp = np.asarray(f['draws/amp'][:], dtype=np.float64)                  # [J, 8]
            self.included = np.asarray(f['draws/included'][:], dtype=bool)
            self.w = np.asarray(f['events/w'][:], dtype=np.float64)                     # [N, 8]
            self.job = np.asarray(f['events/job'][:], dtype=np.int64)
            self.shard = np.asarray(f['events/shard'][:], dtype=np.int64)
            self.row_in_shard = np.asarray(f['events/row_in_shard'][:], dtype=np.int64)
            self.files = [x.decode() if isinstance(x, bytes) else str(x) for x in f['shards/file'][:]]
            self.row_start = np.asarray(f['shards/row_start'][:], dtype=np.int64)
            self.n_events = np.asarray(f['shards/n_events'][:], dtype=np.int64)
        J, K, D = self.twk.shape
        N = len(self.job)
        assert self.w.shape == (N, K) and self.amp.shape == (J, K) and len(self.names) == D, (self.w.shape, self.amp.shape, D)
        assert int(self.n_events.sum()) == N and np.all(self.row_start == np.concatenate(([0], np.cumsum(self.n_events)[:-1])))
        g = np.arange(N) - self.row_start[self.shard]
        assert np.array_equal(g, self.row_in_shard), 'sidecar rows are not in shard / file order'
        assert np.all(np.isfinite(self.w)) and np.all(self.w >= 0), 'non-finite or negative bank weights'
        if coh is None:
            coh = self._read_coh()
        coh = np.asarray(coh, dtype=bool)
        assert coh.shape == (N,), coh.shape
        self.coh = coh
        self.J, self.K, self.D, self.N = J, K, D, N
        self.dial_key = dial_key
        bad = [n for n in inactive if n not in self.names]
        assert not bad, ('unknown inactive dials', bad)
        self.inactive = list(inactive)
        self.active_mask = np.array([n not in self.inactive for n in self.names])
        vec = np.where(self.active_mask[None, None], self.twk, 0.0)
        assert np.all(np.isfinite(vec)), ('non-finite ACTIVE dial values (NaN would reach the dial MLP)',
                                          [self.names[i] for i in np.nonzero(~np.isfinite(vec).all((0, 1)))[0]])
        self.vec = vec.astype(np.float32)
        # per-universe statistics over each job's events (coherent at raw weight 1)
        wr = np.where(self.coh[:, None], 1.0, self.w)
        cnt = np.bincount(self.job, minlength=J).astype(np.float64)
        assert np.all(cnt > 0), 'a job without events'
        self.mean_w = np.stack([np.bincount(self.job, weights=wr[:, k], minlength=J) for k in range(K)], 1) / cnt[:, None]
        nc = ~self.coh
        ncnt = np.bincount(self.job[nc], minlength=J).astype(np.float64)
        zf = np.stack([np.bincount(self.job[nc], weights=(self.w[nc, k] == 0).astype(np.float64), minlength=J) for k in range(K)], 1)
        self.zero_frac = zf / np.maximum(ncnt, 1)[:, None]
        self.valid = ~((self.amp >= drop_amp - 1e-12) & (self.zero_frac > drop_zero_frac))
        assert np.all(self.valid.any(1)), 'a job with every draw dropped'
        self.drop_amp, self.drop_zero_frac, self.cap = float(drop_amp), float(drop_zero_frac), float(cap)
        if heldout_jobs is None:
            assert 0 <= int(n_heldout) < J, ('n_heldout must be < the number of jobs', n_heldout, J)
        if heldout_jobs is not None:                                       # explicit list
            self.heldout = np.sort(np.asarray(heldout_jobs, dtype=np.int64))
        elif heldout_seed is not None:                                     # seeded permutation (tests)
            self.heldout = np.sort(np.random.RandomState(int(heldout_seed)).permutation(J)[:int(n_heldout)])
        else:                                                              # default: the LAST n_heldout jobs (900-999)
            self.heldout = np.arange(J - int(n_heldout), J, dtype=np.int64)
        self.is_heldout = np.zeros(J, dtype=bool)
        self.is_heldout[self.heldout] = True
        self.heldout_seed = None if heldout_seed is None else int(heldout_seed)
        mix = np.array([n in MIXING for n in self.names])
        self.capped = (np.abs(self.twk) >= 1 - 1e-9) & mix[None, None]        # mixing dial at its boundary value 1
        self.sha = sha256(self.path) if with_sha else None

    def _read_coh(self):
        import h5py
        base = os.path.join(os.path.dirname(self.path), 'train')
        out = []
        for f_, n_ in zip(self.files, self.n_events):
            with h5py.File(os.path.join(base, f_), 'r') as f:
                c = np.asarray(f['train/metadata/coh'][:]).astype(bool)
            assert len(c) == n_, (f_, len(c), n_)
            out.append(c)
        return np.concatenate(out)

    def global_rows(self, shard_file, rows):
        """Sidecar row indices of `rows` (positions in the H5 shard named shard_file)."""
        i = self.files.index(os.path.basename(shard_file))
        rows = np.asarray(rows, dtype=np.int64)
        assert np.all((rows >= 0) & (rows < self.n_events[i])), 'row outside the shard'
        g = self.row_start[i] + rows
        assert np.all(self.shard[g] == i) and np.all(self.row_in_shard[g] == rows)
        return g

    def draw_of(self, g, row_id, seed):
        """Draw slot [n] of sidecar rows g for rows with ids row_id: a valid draw of the row's job, by hash(seed, row id)."""
        g = np.asarray(g, dtype=np.int64)
        j = self.job[g]
        nv = self.valid[j].sum(1)
        r = (row_hash(seed, row_id) % nv.astype(np.uint64)).astype(np.int64)
        order = np.argsort(~self.valid[j], axis=1, kind='stable')                # valid slots first, in slot order
        return order[np.arange(len(g)), r]

    def rows(self, g, row_id, seed):
        """Per-row columns for sidecar rows g (numpy dict): dial [n, D] f4, w [n] f8 (normalised, capped), job, draw,
        heldout [n] bool, rate [n] (the universe's removed total-rate ratio), coh [n]."""
        g = np.asarray(g, dtype=np.int64)
        j = self.job[g]
        d = self.draw_of(g, row_id, seed)
        raw = np.where(self.coh[g], 1.0, self.w[g, d])
        w = np.minimum(raw / self.mean_w[j, d], self.cap)
        dial = self.vec[j, d]
        assert np.all(np.isfinite(dial)) and np.all(np.isfinite(w))
        return dict(dial=dial, w=w, job=j, draw=d, heldout=self.is_heldout[j], rate=self.mean_w[j, d], coh=self.coh[g])

    def columns(self, tab, g, row_id, seed):
        """Set the dial-world columns on a row table (torch dict, n rows): zp_dial, zp_w, zp_dial_job, zp_dial_draw, zp_dial_rate.
        Returns keep [n] bool (False = held-out job: the caller drops those rows from the training world)."""
        r = self.rows(g, row_id, seed)
        n = len(g)
        tab['zp_dial'] = torch.from_numpy(r['dial']).reshape(n, 1, self.D).float()
        tab['zp_w'] = torch.from_numpy(r['w']).double()
        tab['zp_dial_job'] = torch.from_numpy(r['job']).long()
        tab['zp_dial_draw'] = torch.from_numpy(r['draw']).long()
        tab['zp_dial_rate'] = torch.from_numpy(r['rate']).double()
        return torch.from_numpy(~r['heldout'])

    def contract(self):
        dropped = [[int(a), int(b)] for a, b in zip(*np.nonzero(~self.valid))]
        return dict(source=self.path, sha256=self.sha, ndial=self.D, names=self.names,
                    active=[n for n, a in zip(self.names, self.active_mask) if a], inactive=list(self.inactive),
                    dial_key=self.dial_key, jobs=self.J, draws_per_job=self.K, events=self.N,
                    held_out_jobs=self.heldout.tolist(), heldout_jobs=self.heldout.tolist(), heldout_seed=self.heldout_seed,
                    n_heldout=int(len(self.heldout)), n_active=int(self.active_mask.sum()),
                    dropped_draws=dropped, drop_rule=dict(amp_ge=self.drop_amp, zero_frac_gt=self.drop_zero_frac),
                    capped_mixing_draws=int(self.capped.any(2).sum()),
                    coherent=dict(rule='raw weight 1 in every draw (bank weights INVALID, README 23 Nov)', events=int(self.coh.sum())),
                    normalisation='w / mean over the universe (job, draw), coherent at 1; cap %g; the mean is the rate ratio, '
                                  'stored, not trained' % self.cap,
                    draw_rule='one draw per row: valid draws of the row\'s job, index = splitmix64(seed, row id) mod n_valid',
                    inactive_rule='cushions + MaCOHpi / R0COHpi (bank checks.json coherent rule; = the M2 table)'
                                  if set(self.inactive) == set(COH_RULE_INACTIVE) else 'custom: %s' % list(self.inactive))
