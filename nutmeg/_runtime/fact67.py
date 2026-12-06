"""Test 67 evaluation adapter (INTERFACE67.md): arm F = topology block T (source67/topo67.py) + B' (a Test 65 O65B counts-given
model, Bp's recipe). The one place where the eval chain touches T; the process must have imported F's code tree first (mdl65 puts
source67 first on sys.path for a checkpoint whose contract carries 't67').
  is_fact(contract)           True when the contract records Test 67's T ('t67')
  load_topo(contract, obj)    T in eval mode with the checkpoint's topo_ema (else topo_model) weights; (T, state used)
  true_list_mode(rows)        the rows' TRUE topology as CATALOG classes: lists [B, 32] (non-remnant, -1 padded), mode [B] long
                              (1 = continuum remnant, 0 = ground: the table's 'variable' flag at the remnant slot); for building a
                              rows_from_sample input (T.sample's 'classes' are catalog classes) -- NOT for T.nll, which takes token
                              indices (INTERFACE67 v1 said classes; the implementation uses tokens)
  topo_nll(T, rows)           [B] float64 nats, -log p_T(true multiset, true mode | initial state) through T.nll_rows (topo67's own
                              targets_from_rows: token indices, layout asserted); +inf where the masks exclude the truth
  sample_rows(T, rows, gen)   (rows2, stats): T draws (list, mode) from the initial state; rows2 = topo67.rows_from_sample (every
                              slot field rebuilt for the sampled list; the truth momenta p kept for the readouts' truth side
                              only); stats [B]: c67_dead (must be 0), c67_mode, c67_n (slots incl. the remnant)"""
import torch

NLIST = 32


def is_fact(contract):
    return isinstance((contract or {}).get('t67'), dict) or isinstance((contract or {}).get('t76'), dict)


def _is76(T):
    return type(T).__name__ == 'TopoModel76'


def load_topo(contract, obj, dev='cpu'):
    if isinstance(contract.get('t76'), dict):              # Test 76: C of G2 (source76/topo76.py)
        import topo76
        T = topo76.build_topo(contract['t76'], torch.device(dev))
    else:
        import topo67
        T = topo67.build_topo(contract['t67'], torch.device(dev))
    sd = obj.get('topo_ema') if obj.get('topo_ema') is not None else obj.get('topo_model')
    assert sd is not None, 'Test 67 checkpoint without topo_ema / topo_model'
    T.load_state_dict(sd)
    T.eval()
    return T, {k: v.detach().cpu().clone() for k, v in sd.items()}


def true_list_mode(rows):
    cls = rows['classes'].long()
    sm = rows['slot_mask'].bool()
    B, M = cls.shape
    n = sm.sum(1).long()
    pos = torch.arange(M)[None]
    nonrem = sm & (pos < (n - 1)[:, None])          # live slots are a prefix; the remnant is the last live slot
    assert bool((sm == (pos < n[:, None])).all()), 'slot_mask is not a prefix'
    lists = torch.full((B, max(NLIST, M)), -1, dtype=torch.long)
    lists[:, :M] = torch.where(nonrem, cls, torch.full_like(cls, -1))
    assert bool((lists[:, NLIST:] < 0).all()), 'more than 32 non-remnant particles'
    mode = rows['variable'].bool()[torch.arange(B), (n - 1).clamp_min(0)].long()
    return lists[:, :NLIST].contiguous(), mode


def topo_nll(T, rows):
    """Test 76: C's list (+ mode) term only, i.e. -log p(list, mode | s), so a G2 total is the event given s (the s term is
    reported by the trainer's validation, nll_s); +inf where the masks exclude the truth or s lies outside the support."""
    with torch.no_grad():
        out = T.nll_rows(rows)
    nll = out[0] if isinstance(out, tuple) else out
    if _is76(T):
        nll = torch.where(torch.isfinite(nll), out[1]['nll_list'], nll)
    return nll.double().cpu()


def sample_rows(T, rows, gen):
    import topo67
    if _is76(T):                                     # Test 76: C draws (s), list and mode; free s rebuilds the initial state
        import os
        import topo76
        free = bool(getattr(T, 'free_s', False))
        assert not free or os.environ.get('FACT76_FREE_OK') == '1', 'free s: only consumers that use the draw\'s own initial state'
        with torch.no_grad():
            out = T.sample(topo76.init_features(rows), gen, free_s=free)
        if free:
            from nutmeg._runtime._brc.full_event_cm_brc_stage_a import brc_kmag
            from nutmeg._runtime._brc.full_event_cm_invariants_first import scalar_context
            rows = topo76.rows_with_s(rows, out['s'].to(rows['W'].device), brc_kmag, scalar_context)
        rows2 = topo67.rows_from_sample(rows, out)
        stats = dict(c67_dead=out['dead'].long().cpu(), c67_mode=out['mode'].long().cpu(), c67_n=out['n'].long().cpu(),
                     c76_s=out['s'].double().cpu())
        return rows2, stats
    with torch.no_grad():
        out = T.sample(topo67.init_features(rows), gen)
    rows2 = topo67.rows_from_sample(rows, out)
    stats = dict(c67_dead=out['dead'].long().cpu(), c67_mode=out['mode'].long().cpu(), c67_n=out['n'].long().cpu())
    return rows2, stats
