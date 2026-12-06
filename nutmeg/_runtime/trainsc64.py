"""Test 64 (7 Nov 2026) copy of test63 sourceO/trainsc63.py: the O1 capacity grid. Additions (all default off):
  SC_HEAD_W=h   head width multiplier, separate from the trunk width (CLI WIDTH, or SC_TRUNK_W). Trunk options {gru, width}
                follow the trunk width, head options {hidden, xi_hidden, pair_hidden, q_hidden} the head width (trainsc
                width_opts: gru 128w, width 64w, hidden 512w, xi 512w, pair 256w, q 384w). O1's composite modules size from
                the head options (xs_head: q_hidden; xin59 and xcls62: pair_hidden); role59 keeps its fixed 256 (as in O1).
                SC_MUP multipliers come from the width-1 reference with the same split (trunk 1, head 1). With h = WIDTH
                the build is bitwise the plain one. Recorded in the contract as head_width (and trunk_width).
  SC_TRUNK_W=t  overrides the CLI WIDTH as the trunk width.
  SC_SNAP_AT=a,b  exact resume snapshots also at these steps (Test 64: 1/3 and 2/3 of the schedule), next to SC_SNAP_EVERY.
  SC_ACCUM=k    exact k-part gradient accumulation per update (acc64; same rows, loss / B per part).
  SC_AUX_FLOOR=f  Test 64b (amendment 3): aux weight lambda = max(schedule, f) (aux_weight; not in the resume contract).
  SC_AUX_END=e, SC_AUX_FROM=s  Test 64b: from step s on, lambda falls linearly from the schedule's lambda(s) to 0 at step e
                (absolute steps). With SC_AUX_FLOOR / SC_AUX_END unset lambda is the original expression, bitwise.
  SC_RATE=1     rank 0 appends 'step unix_time max_mem_GiB' to results/rate_<TAG>.txt at every loss-log flush
                (SC_LL_N updates, default 200): steady s / update and peak memory for the smoke and the overnight logs.
Original header:
Test 63 O1 copy of trainsc62.py: config M0fRgEWTO63 (cfg63: object-order composites, pret63 / bld63 / procbuild63). With an
o63 config the rows are permuted into the flattened object order before the encoder inputs and the geometry (bld63.install
wraps fastsc.finish; the validation rows are reordered once at load) and the geometry carries the chooser's object steps
(geo['c63']). Everything else is trainsc62's (same switches, same resume contract). trainsc62 docstring follows.
Test 62 copy of trainsc61.py (61' tree; config M0fRgEWTP62: cfg62 / pret62 / bld62 / procbuild62, class-first structure
heads) with the Stage 2a head-training mode (all default OFF):
  SC_HEAD62=1   train ONLY the class-first structure heads (pret62.STRUCT62: gsig59, gtrunk59, gcls62, cemb62, ptr62, gin62)
              on a frozen trunk: SC_INIT_FROM's SC_INIT_KEY state is loaded WITHOUT its Test 61 structure heads (gsig59,
              gtrunk59, gopen59, pat59, ptr61, grem61), so the structure heads keep their fresh initialisation from SEED (the
              head seed); no warm_from_t51 (the excess head is the trunk's own). Every other parameter is frozen
              (requires_grad False) and the model stays in eval mode. Loss = the structure cross-entropy only (class gate,
              inner decisions, pointer steps on z's path; pret62.struct_nll on the GRU states of pret62.states62, which skips
              the kinematic densities). One Adam group at SC_EM_LR (no muP multiplier), the run's beta2 / clip / EMA / warm-up
              settings. Validation = the structure CE per event on the SC_VALN validation rows (raw and EMA).
  SC_STOP62=d   (with SC_HEAD62) stop at the first validation step s >= SC_MIN62 (3000) where |CE(s) - CE(s - 1000)| < d
              (raw-weight validation structure CE, nats / event; validation every SC_EVERY = 500); UPDATES is the maximum.
Test 61 copy of trainsc59.py (config M0fRgEWTP: cfg61 / pret61 / bld61 / procbuild61; the structure family
from SC_SIG61 (part of the resume contract); validation rows carry their production-sidecar groups). Original header:
Test 59 (5 Nov 2026): trainsc52.py + the Test 59 fine-tune recipe and composite training (all default OFF except the config):
  SC_CONFIG=M0fRgEWTC (cfg59: pret59 = M0fRgEWT + recursive committed subsystems; composite geometry bld59 in the builder and
              for the validation chunks). The control uses SC_CONFIG=M0fRgEWT through the same file (T51 recipe, gate off).
  SC_INIT_FROM=f  start (no resume file) from arm f's weights (key SC_INIT_KEY, default 'state'); new modules keep their
              initialisation (strict on every other key); pret59 then copies the trained pair head into the excess head.
  SC_LR_CONST=1   LR = base x min(1, step / SC_WARMUP) (no cosine).
  SC_NEW_LR=x     LR of the new NLL-trained composite modules (role59, xin59, xs_head) = x (x SC_MUP multipliers).
  SC_EM_LR=x      the gate / pattern heads (gsig59, gtrunk59, gopen59, pat59): own Adam group at LR x (no multiplier),
              trained ONLY by the EM M-step loss (pret59.em_loss after the NLL backward).
  SC_EPS0=e, SC_AUXC0=a  gate floor eps and composite complete-term weight, both linear from their value to 0 at 0.9 U.
  SC_DATA_SEED=s  batch-stream seed (default = SEED): the R arms share the control's stream; SEED sets the new modules' init.
Validation always runs the final model (eps = 0, no aux) eagerly.
SPEED52 (4 Nov 2026): trainsc48.py (unchanged, see below) plus two switches, both default OFF (with neither set this file trains
exactly as trainsc48.py, same resume contract, so it can resume a trainsc48 run or snapshot and vice versa):
  SC_TR52=1   the Test 51 two-reference teacher-forcing entries come from tr52.tf_tr (one vectorised pass over all splits)
              instead of tr51.tf_tr (a Python loop over splits), in the builder process (procbuild52) and for the validation
              chunks. Bitwise the same entries (eq52.py). Only for TR configs (M0fRgEWT).
  SC_PRET52=1 TR configs use pret52.PRET (pret51 with the TR block indexed by one integer index, taken from the builder's
              geo['r2vi'] under SC_TR52: no boolean-mask nonzero / host sync per TR array). Bitwise the same values; same
              parameters and state_dict as pret51 (checkpoints interchange).
  SC_IDX52=1  the likelihood's channel masks (plain hp / mp, partners, clusters, tail sv / cv) come as integer indices computed
              once per batch in the builder (geoidx52, installed last) and the model's nll is pret31's with x[mask] -> x[idx]
              (pret52.PRET50I / PRET51I; implies SC_PRET52). Bitwise the same values; no nonzero() host sync / graph break.
  SC_NODES52=1 the nn2X / nn3X pair-cluster nodes of the geometry (geofast33.rule_nodes) by repeated first-index argmin
              instead of torch.topk, computed once per batch for both rules (nodes52.py). Bitwise the same nodes (a batch with
              an exact tie at the top-k boundary or a NaN excess falls back to geofast33.rule_nodes). Builder only; any config.
  SC_PROC_LOWPRIO=1  (with SC_PROCBUILD under MPS) the builder process runs as a below-normal-priority MPS client
              (CUDA_MPS_CLIENT_PRIORITY=1), so the training step's kernels go first. Scheduling only: no numerical effect.
  SC_C2F52=1  every C2F head's first layer multiplies the context once per entry instead of once per level (c2f52.py). Same
              function; float32 summation order in that layer only (max |dNLL| per row ~1e-5, check52.py). Any config.
SPEED48 docstring follows.
SPEED48 (3 Nov 2026): test46_scaling_speed/trainsc.py plus per-update overhead fixes, each behind its own switch
(all default OFF, so with no SPEED48 variable set this file trains exactly as trainsc.py):
  SC_FLATGRAD=1     gradients are views into one flat buffer allocated once: backward accumulates straight into it and
                    the gradient all-reduce runs in place (no per-parameter copies, no .tolist() host sync). Parameters
                    that get no gradient get a zero gradient instead of None (identical whenever every parameter receives
                    a gradient, which holds for M0f at production batch sizes; the first update asserts it).
  SC_NOSYNC=1       no per-update host sync in the loop: the non-finite-gradient check runs on the device (fused Adam's
                    found_inf skips every update from the first non-finite one on, so the parameters stay at the last good
                    state) and is read every SC_SYNC_EVERY updates (default 50), when it raises; the wall-budget check also
                    runs every SC_SYNC_EVERY updates. Untimed schedules only (SC_TIME_S needs the per-update clock).
  SC_ABSENT_CACHE=1 the likelihood's absent-feature constants (-loc/scale of two fixed buffers, read with float() = a
                    host sync and a graph break on every call) are read once and cached. Exact.
  SC_PROCBUILD=1    the batch builder runs in its own process per rank (procbuild48.ProcPrefetch: same producer code,
                    generator and shard stream, so the same rows and geometry; batches handed over through a ring of GPU
                    buffers shared once by CUDA IPC) instead of a thread of the training process. Streamed shards only.
                    SC_PROC_RING (3) slots, SC_PROC_MARGIN (2.0) x the first batch's bytes per slot.
  SC_INLINE=1       no builder thread: each update's batch is built in the main loop just before its step (same batches).
Loss-spike study (3 Nov 2026, test47 RESULTS47 'validation spikes'; defaults reproduce trainsc.py):
  SC_CLIP=c         global gradient-norm clip value (default 5.0, as trainsc.py).
  SC_CLIP_ADAPT=k   instead clip at k x the median pre-clip gradient norm of the last SC_CLIP_WIN (256) updates (device-side;
                    the window restarts empty after a resume). The threshold is logged in telemetry as clip_thr.
  SC_SNAP_EVERY=N   every N updates, an exact resume snapshot arms/<TAG>.snap_<step>.pt (model and Adam state before the next
                    update, every rank's generator and shard-stream state before its next draw, validation at save).
                    Needs SC_PROCBUILD=1 (exact stream states).
  SC_RESUME_FROM=f  when the run has no resume file of its own, start from snapshot / resume file f (same contract), e.g. to
                    replay the updates after a snapshot under other settings (TF32, clip) with SC_STOP_AT.
  SC_CHECK_SYNC=N   every N updates, float64 checksums of all parameters and Adam second moments are compared across ranks
                    (log line SYNC; replicas must agree bitwise).
None of these enter the resume contract, so a snapshot can be replayed under any of them.
Weight average and loss log (4 Nov 2026):
  SC_EMA=d          exponential moving average of the parameters (decay d, warm-up min(d, (1+n)/(10+n))), kept on rank 0,
                    validated next to the raw weights at every log (val_ema), carried through resume files and snapshots;
                    best (after 50 %) and final EMA weights saved as arms/<TAG>_ema.pt (same format, contract + ema=d).
  SC_LOSSLOG=1      rank 0's per-update batch NLL (aux term excluded) and pre-clip gradient norm, buffered on the device
                    and written every 200 updates to results/losslog_<TAG>.txt ('step nll grad_norm'): dip statistics
                    without the full telemetry.
Imports fastsc and the shared sources from SC_T (default ../test46_scaling_speed).

Original trainsc.py docstring follows.
Scaling-test trainer for the M0f model (test46_scaling_speed, 2 Nov 2026). One training on all GPUs of a node:
    torchrun --nproc_per_node=4 trainsc.py TAG SEED UPDATES BATCH LR [WIDTH] [DEPTH]
DEPTH d = d GRU layers and d slot-encoder layers (build_model; 1 = the original M0f). BATCH is the GLOBAL batch (rows per update, split evenly over ranks; each rank's rows are half enriched, half plain, as
train33). Model and likelihood are M0f's (cfg33 'M0f': PRE-T partners, nn2X clusters, fixed C2F heads, spline-flow azimuth).

Recipe (train33 'scratch', with the warm-up length and the warm start made explicit):
  Adam (SC_FUSED=1: fused), LR schedule = linear warm-up over SC_WARMUP updates (default 1000) x cosine to 0 at UPDATES;
  complete-component warm-up aux loss lambda 0.3 -> 0 linearly over the first 30 % of updates; clip 5 (global norm);
  validation NLL every SC_EVERY updates (default UPDATES/40) on SC_VALN val rows, in plain FP32 whatever the training
  precision (SC_VAL_FP32=1, default); the best validation state after 50 % is kept. SC_WARM_START=1 (WIDTH 1 only): v3 warm start with warm-started tensors at LR/3 (the M0f recipe); default 0 =
  every tensor fresh (all scaling points comparable).
Mechanics (fastsc.py; speed study SPEED46.md): length-chunked batches (SC_CHUNK=1, edges SC_EDGES), prefetch thread,
  torch.compile of the nll (SC_COMPILE=1, compile_fix_c2f settings), TF32 (SC_TF32=1), bf16 autocast (SC_BF16=1, off by
  default), one flat gradient all-reduce per update across ranks.
Data: SC_SHARDS = a directory of ragged AR shards (build_ar.py; streamed, i.i.d. rows, each rank a rotating pool of SC_POOL
shards resident on its GPU); SC_NSHARDS = use only the first N shards (data-size axis). Without SC_SHARDS: the test29
tables (half enriched, half plain); SC_NPLAIN / SC_NENR = their first N rows.
Wall-time schedule (SC_TIME_S > 0, for equal-time comparisons): progress p = training time since update SC_CLOCK_AFTER
(default 30; compilation excluded) / SC_TIME_S, shared across ranks (rank max); the cosine LR, the aux warm-up, validation
(every 1/40 of p) and the end of training follow p (rank 0's clock, broadcast) instead of the update count; UPDATES is then only an upper bound.
Optimiser variants (default off): SC_MUP=1 width-aware Adam LR (each weight matrix x fan_in(width 1)/fan_in(width); see
mup_mults), SC_BETA2 Adam beta2 (default 0.999), SC_WD > 0: AdamW decoupled weight decay on weight matrices
(embeddings, biases, norms not decayed); SC_WD_INDEP=1 makes the decay independent of a group's LR multiplier;
SC_MUP_ROUTER_BASE=1 keeps the channel router (ptr, ptr0) at the base LR under SC_MUP.
Router prior (default off; scratch starts only): SC_ROUTER_PRIOR=s sets the plain-channel bias (ptr0's last bias) so that
the validation prior non-plain share at initialisation is s (one FP32 pass on rank 0, bisection on the bias, broadcast);
SC_ROUTER_HOLD=h freezes the router (ptr, ptr0: no gradient, no Adam state) for the first fraction h of training, so the
prior holds while the pair / cluster heads learn, then releases it (fresh Adam state). The final model has the usual form.
Diagnostics: SC_STOP_AT=N ends training after update N (the LR / aux schedules still run over UPDATES); SC_AUX_LAMBDA sets
the initial aux warm-up weight (recipe 0.3; 0 = no aux term).
Telemetry (SC_TELEMETRY=1, for diagnosis; rank 0 writes results/telemetry_<TAG>.jsonl): every update the batch NLL and aux
loss separately, the pre-clip gradient norm, per top-level module gradient / update / parameter norms, and the three worst
events of the batch; every SC_TEL_VAL updates (default 250) a decomposed FP32 validation (plain-head log-densities, channel
usage prior / posterior, cluster share).
Exact resume: at the wall budget SC_BUDGET_S the trainer saves model, optimiser, step, log, best state and every rank's batch
generator state (before its next draw) and exits 3; rerun the same command. Outputs: arms/<TAG>.pt (best + final state),
results/train_<TAG>.json."""
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.environ.get('SC_T', os.path.join(os.path.dirname(HERE), 'test46_scaling_speed')))
sys.path.insert(1, os.environ.get('SC_T52', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test52_trainer_speed'))
import torch
import torch.distributed as dist

import fastsc as FS                      # noqa: E402  (puts test33_speed and compile_fix_c2f on sys.path)
import compilefix                        # noqa: E402
import t29                               # noqa: E402
import cfg33 as C                        # noqa: E402
import sched32 as S                      # noqa: E402
import geofast33 as GF                   # noqa: E402
import pret31                            # noqa: E402
import pret32                            # noqa: E402
import train33 as T33                    # noqa: E402
sys.path.insert(0, os.environ.get('SC_T59', '${NUTMEG_WORK_DIR:-/tmp/nutmeg}/runs/test59_recursive_subsystems/source'))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # Test 61 source first
import cfg62                             # noqa: E402
cfg62.install(C)
import cfg63                             # noqa: E402  (Test 63: M0fRgEWTO63)
cfg63.install(C)

E = os.environ.get
CONFIG = E('SC_CONFIG', 'M0f')              # Test 49: SC_CONFIG=M0fR = M0f + running-recoil input (cfg33 / pret49r); Test 50: M0fRgE / M0fRgW (pret50)


class FlatGrad:
    """SC_FLATGRAD: every parameter's .grad is a view into one flat buffer allocated once (zero() re-attaches the views
    and clears the buffer), so backward accumulates into it and the all-reduce runs in place. Records the same
    (|g_rank|^2, |g_global|^2) pair as fastsc.GradSync for the gradient-noise-scale estimate."""

    def __init__(self, params, world):
        self.params, self.world = list(params), world
        self.flat = torch.zeros(sum(p.numel() for p in self.params), device=self.params[0].device)
        self.views, o = [], 0
        for p in self.params:
            self.views.append(self.flat[o:o + p.numel()].view_as(p)); o += p.numel()
        self.noise = None

    def zero(self):
        self.flat.zero_()
        for p, v in zip(self.params, self.views):
            p.grad = v

    def __call__(self):
        if self.world == 1:
            return
        sl = self.flat.double().pow(2).sum()
        dist.all_reduce(self.flat)
        self.noise = torch.stack((sl, self.flat.double().pow(2).sum()))


class InlinePrefetch:
    """SC_INLINE: no builder thread; get() builds the next update's batch in the main thread (same producer calls in the
    same order as fastsc.Prefetch, so the same batches; generator state recorded before each draw)."""

    def __init__(self, prod, step0):
        self.p, self.s, self.states = prod, step0, {}

    def get(self):
        self.s += 1
        st = self.p.gen.get_state()
        self.states[self.s] = st
        self.states.pop(self.s - 4, None)
        with torch.no_grad():
            return self.s, st, self.p.produce()

    def close(self):
        pass


def cache_absent():
    """SC_ABSENT_CACHE: absent() = (-loc[0]/scale[0], -loc[1]/scale[1]) of two constant buffers, read once per model and
    kept as a plain attribute (the compiled likelihood then sees two Python constants: no host sync, no graph break).
    Call absent() once eagerly before the first compiled call; drop _sc48_absent_val after any load_state_dict."""
    for mod_ in ('pret30', 'pret31', 'pret32'):
        try:
            M_ = __import__(mod_)
        except ImportError:
            continue
        for cls in vars(M_).values():
            if isinstance(cls, type) and 'absent' in vars(cls) and not getattr(cls, '_sc48_absent', False):
                orig = vars(cls)['absent']

                def absent(self, _orig=orig):
                    c = getattr(self, '_sc48_absent_val', None)
                    if c is None:
                        c = _orig(self)
                        object.__setattr__(self, '_sc48_absent_val', c)
                    return c
                cls.absent = absent
                cls._sc48_absent = True


def width_opts(w, head_w=None):
    """Test 64: trunk options {gru, width} at width w, head options {hidden, xi_hidden, pair_hidden, q_hidden} at head_w
    (default w). A part at width 1 keeps the model defaults (as the original width_opts(1) = {})."""
    hw = w if head_w is None else head_w
    o = {}
    if w != 1:
        o.update(gru=int(128 * w), width=int(64 * w))
    if hw != 1:
        o.update(hidden=int(512 * hw), xi_hidden=int(512 * hw), pair_hidden=int(256 * hw), q_hidden=int(384 * hw))
    if w != 1 and hw == w:                    # the original key order (bitwise the same options dict)
        o = dict(gru=int(128 * w), hidden=int(512 * w), xi_hidden=int(512 * w), pair_hidden=int(256 * w), q_hidden=int(384 * w),
                 width=int(64 * w))
    return o


def build_model(m, width=1, depth=1, seed=1, warm=False, head_width=None):
    """M0f at a width multiplier and a depth d (d GRU layers and d slot-encoder layers). Depth 1 is the original model.
    The deeper GRU replaces the 1-layer one after construction (fresh initialisation; the shared model source is
    untouched). Returns (model, warm-loaded tensor names)."""
    import torch.nn as nn
    o = dict(width_opts(width, head_width))
    if depth != 1:
        o['encoder_layers'] = int(depth)
    mdl, loaded = C.build(m, CONFIG, seed=seed, warm=warm, opts=o)
    if depth != 1:
        assert not warm, 'the v3 warm start exists only at depth 1'
        g = mdl.gru
        n_rec = 0
        if getattr(mdl, 'rec', False):
            import rec49
            n_rec = int(getattr(mdl, 'n_gru_extra', rec49.D_REC))      # Test 50: recoil + e50 / w50 columns
        torch.manual_seed(seed + 7919)
        base = nn.GRU(g.input_size - n_rec, g.hidden_size, num_layers=int(depth), batch_first=True)
        if n_rec:
            # Test 49 (fix 4 Nov 12:20 CET, OPTAUDIT49 finding 1): the recoil model's deep GRU = the base model's deep GRU
            # (same seed, same draws) + zero recoil input columns, and the global RNG continues as for the base model.
            # Before this fix the recoil columns were random and the whole GRU initialisation differed from the base.
            st = torch.get_rng_state()
            wide = nn.GRU(g.input_size, g.hidden_size, num_layers=int(depth), batch_first=True)
            torch.set_rng_state(st)
            with torch.no_grad():
                for name, p in wide.named_parameters():
                    q = getattr(base, name)
                    if name == 'weight_ih_l0':
                        p.zero_(); p[:, :q.shape[1]] = q
                    else:
                        p.copy_(q)
            base = wide
        mdl.gru = base
    return mdl, loaded


def mup_mults(mdl, m, depth, seed):
    """SC_MUP=1: width-aware Adam learning rates (muP-style; the initialisation is unchanged). Each weight matrix's LR is
    multiplied by fan_in(width 1) / fan_in(this width): hidden and output matrices get ~1/width, while input layers (fixed
    fan-in), embeddings, biases and norms keep the base LR -- so an LR tuned at width 1 carries over to wider models.
    At width 1 every multiplier is 1."""
    import torch.nn as nn
    ref, _ = build_model(m, 1, depth, seed=seed, head_width=1)      # Test 64: the width-1 reference of the same split
    rs = {n: p.shape for n, p in ref.named_parameters()}
    emb = {n + '.weight' for n, mod in mdl.named_modules() if isinstance(mod, nn.Embedding)}
    return {n: (1.0 if (p.dim() < 2 or n in emb) else min(1.0, rs[n][1] / p.shape[1])) for n, p in mdl.named_parameters()}


def optimizer_groups(mdl, m, depth, seed, lr, loaded, *, mup=False, mup_router_base=False, wd=0.0, wd_indep=False):
    """Adam(W) parameter groups. Default: the train33 groups (warm-started tensors at LR/3, the rest at LR).
    mup: width-aware LR multipliers (mup_mults); mup_router_base keeps the channel router (ptr, ptr0) at the base LR.
    wd > 0: decoupled weight decay on weight matrices only (embeddings, biases, norms not decayed); wd_indep makes the
    decay per update lr_group x wd_group = lr x wd, independent of the group's LR multiplier."""
    if mup:
        assert not loaded, 'SC_MUP is for scratch runs'
        mult = mup_mults(mdl, m, depth, seed)
        if mup_router_base:
            mult = {n_: (1.0 if n_.split('.')[0] in ('ptr', 'ptr0') else k_) for n_, k_ in mult.items()}
        by = {}
        for n_, p_ in mdl.named_parameters():
            by.setdefault(round(mult[n_], 6), []).append(p_)
        groups = [dict(params=ps, lr=lr * k, base=lr * k, name=f'mup{k:.4f}') for k, ps in sorted(by.items())]
    else:
        groups = S.param_groups(mdl, loaded, lr, freeze=False)
    if wd <= 0:
        return groups
    emb = {id(mod.weight) for mod in mdl.modules() if isinstance(mod, torch.nn.Embedding)}
    split = []
    for g_ in groups:
        dec = [p_ for p_ in g_['params'] if p_.dim() >= 2 and id(p_) not in emb]
        nod = [p_ for p_ in g_['params'] if not (p_.dim() >= 2 and id(p_) not in emb)]
        scale = (lr / g_['base']) if (wd_indep and g_['base'] > 0) else 1.0
        for ps, w_, sfx in ((dec, wd * scale, ''), (nod, 0.0, '_nodecay')):
            if ps:
                split.append(dict(g_, params=ps, weight_decay=w_, name=g_.get('name', 'g') + sfx))
    return split


def aux_weight(step, U, aux_lambda, floor=0.0, end=0, frm=0, p=None):
    """Complete-component aux weight. Original: aux_lambda * max(0, 1 - p / 0.3), p = step / U (or the timed progress).
    Test 64b: end > 0 re-times the ramp from step frm (linear from lambda(frm) to 0 at step end); floor > 0: max(lambda, floor)."""
    if p is None:
        p = step / U
    lam = aux_lambda * max(0.0, 1.0 - p / 0.3)
    if end and step >= frm:
        l0 = aux_lambda * max(0.0, 1.0 - (frm / U) / 0.3)
        lam = l0 * max(0.0, (end - step) / max(end - frm, 1))
    if floor > 0:
        lam = max(lam, floor)
    return lam


def lr_factor(step, U, warm):
    return min(1.0, step / max(warm, 1)) * 0.5 * (1 + math.cos(math.pi * min(1.0, step / U)))


def main():
    tag, seed, U, B, lr = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), float(sys.argv[5])
    width = float(sys.argv[6]) if len(sys.argv) > 6 else 1.0
    width = int(width) if width == int(width) else width
    depth = int(sys.argv[7]) if len(sys.argv) > 7 else 1
    if E('SC_TRUNK_W'):                       # Test 64: trunk width (overrides WIDTH) and head width
        width = float(E('SC_TRUNK_W')); width = int(width) if width == int(width) else width
    head_width = float(E('SC_HEAD_W', str(width)))
    head_width = int(head_width) if head_width == int(head_width) else head_width
    ddp = 'RANK' in os.environ
    if ddp:
        dist.init_process_group('nccl')
        rank, world, lrank = dist.get_rank(), dist.get_world_size(), int(os.environ['LOCAL_RANK'])
    else:
        rank, world, lrank = 0, 1, 0
    torch.cuda.set_device(lrank)
    dev = torch.device('cuda', lrank)
    assert B % (2 * world) == 0, 'global batch must split into equal enriched / plain halves per rank'
    Bl = B // world
    comp, tf32, bf16, fused, chunk = (E(k, d) == '1' for k, d in (('SC_COMPILE', '1'), ('SC_TF32', '1'), ('SC_BF16', '0'),
                                                                     ('SC_FUSED', '1'), ('SC_CHUNK', '1')))
    warm_start = E('SC_WARM_START', '0') == '1'
    assert not (warm_start and width != 1), 'the v3 warm start exists only at width 1'
    warmup = int(E('SC_WARMUP', '1000'))
    budget = float(E('SC_BUDGET_S', 'inf'))
    every = int(E('SC_EVERY', '0')) or max(U // 40, 50)
    out_dir = E('SC_OUT', HERE)
    os.makedirs(os.path.join(out_dir, 'arms'), exist_ok=True); os.makedirs(os.path.join(out_dir, 'results'), exist_ok=True)
    say = (lambda *a: print(tag, *a, flush=True)) if rank == 0 else (lambda *a: None)
    if comp:
        FS.configure_compile()
    t0 = time.time()
    m, table = t29.build_m(dev)
    order = C.order_of(CONFIG); rule = C.rule_of(CONFIG); switch = C.switch_of(CONFIG)
    shards = E('SC_SHARDS')                      # big ragged table directory (streaming); else the test29 tables
    if shards:
        import glob as _glob
        spaths = sorted(_glob.glob(os.path.join(shards, 'ar_*.pt')))
        if E('SC_NSHARDS'):
            spaths = spaths[:int(E('SC_NSHARDS'))]
        enr = pla = None
    else:
        enr = T33.load('train_enr.pt', dev, order=order)
        e31 = T33.load('train_enr31.pt', dev, root=T33.T31_DATA, order=order)
        enr = {k: torch.cat((enr[k], e31[k])) for k in enr}
        del e31
        pla = T33.load('train_plain.pt', dev, order=order)
        if E('SC_NENR'):
            enr = {k: v[:int(E('SC_NENR'))] for k, v in enr.items()}
        if E('SC_NPLAIN'):
            pla = {k: v[:int(E('SC_NPLAIN'))] for k, v in pla.items()}
    val = T33.load('val.pt', dev, order=order)
    head62 = E('SC_HEAD62', '0') == '1'
    if C.CONFIGS.get(CONFIG, {}).get('cmp61') or C.CONFIGS.get(CONFIG, {}).get('cmp62'):   # Test 61 / 62: validation rows' parse
        import bld61
        tops_, subs_, ov_ = bld61.side_groups(bld61.side_path('val.pt', 'val'), len(val['p']))
        val['g61_top'] = torch.from_numpy(tops_).to(dev); val['g61_sub'] = torch.from_numpy(subs_).to(dev)
        if C.CONFIGS.get(CONFIG, {}).get('o63'):     # Test 63: validation rows in the flattened object order, once at load
            import bld63                             # (val_chunks builds its batches with enc_inputs_mb, not fastsc.finish)
            val, st63_ = bld63.reorder_rows(val)
    t_load = time.time() - t0
    GF.install([pret31, pret32])
    if C.CONFIGS[CONFIG].get('rec'):
        import rec49
        rec49.install_geometry(GF)
    if C.CONFIGS[CONFIG].get('w50'):          # Test 50 W arm: geometry carries 'wl50'
        import en50
        en50.install_geometry(GF)
    tr52_on = E('SC_TR52', '0') == '1'
    nodes52_on = E('SC_NODES52', '0') == '1'
    if nodes52_on:                            # SPEED52: argmin rule nodes (the validation chunks; the builder process does its own)
        import nodes52
        nodes52.install()
    if C.CONFIGS[CONFIG].get('cmp62'):        # Test 62: class-first path programs + geometry (validation chunks)
        import bld62
        bld62.STRUCT_ONLY = head62
        bld62.install_geometry(GF)
        if C.CONFIGS[CONFIG].get('o63'):      # Test 63: reorder in fastsc.finish + the chooser's object steps
            import bld63
            bld63.install(FS, GF)
    elif C.CONFIGS[CONFIG].get('cmp61'):
        import bld61
        bld61.install_geometry(GF)
    if C.CONFIGS[CONFIG].get('tr'):           # Test 51 two-reference arm: geometry carries the TR entries
        if tr52_on:                           # SPEED52: same entries, vectorised over splits
            import tr52
            tr52.install_geometry(GF)
        else:
            import tr51
            tr51.install_geometry(GF)
    pret52_on = E('SC_PRET52', '0') == '1'
    if pret52_on:                             # SPEED52: TR block without boolean-mask indexing (same values)
        import pret52
        pret52.install(C)
    idx52_on = E('SC_IDX52', '0') == '1'
    if idx52_on:                              # SPEED52: masks as builder-side indices (installed after every other wrapper)
        import geoidx52
        import pret52
        geoidx52.install_geometry(GF)
        pret52.install_idx(C)
    cfg62.install(C)                          # Test 59: outermost model_class wrapper (pret52.install / install_idx wrap first)
    cfg63.install(C)                          # Test 63: outermost (o63 configs -> pret63.PRET)
    mdl, loaded = build_model(m, width, depth, seed=seed, warm=warm_start, head_width=head_width)
    import acc64
    acc64.install(FS)                         # Test 64: SC_ACCUM (inline producers; the builder process installs its own)
    mdl = mdl.to(dev).train()
    if C.CONFIGS[CONFIG].get('cmp62'):
        import pret62
        assert isinstance(mdl, pret62.PRET), type(mdl)
        cfg62.attach_species(mdl, dev)
    assert not head62 or C.CONFIGS[CONFIG].get('cmp62'), 'SC_HEAD62 needs a class-first config'
    init_from = E('SC_INIT_FROM', '')
    init_info = None
    if init_from:                             # Test 59 fine-tune start (overwritten by a resume file if one exists)
        ck_ = torch.load(init_from, map_location='cpu', weights_only=False)
        sd_ = ck_[E('SC_INIT_KEY', 'state')]
        if head62:                            # Stage 2a: the trunk without its Test 61 structure heads (fresh heads, SEED)
            old_ = ('gsig59', 'gtrunk59', 'gopen59', 'pat59', 'ptr61', 'grem61')
            drop_ = sorted({k.split('.')[0] for k in sd_ if k.split('.')[0] in old_})
            sd_ = {k: v for k, v in sd_.items() if k.split('.')[0] not in old_}
            miss, unexp = mdl.load_state_dict(sd_, strict=False)
            assert not unexp and {k.split('.')[0] for k in miss} == set(pret62.STRUCT62), (unexp, miss)
        else:
            miss, unexp = mdl.load_state_dict(sd_, strict=False)
            new59 = ('role59', 'xin59', 'xs_head', 'gsig59', 'gtrunk59', 'gopen59', 'pat59', 'ptr61', 'grem61', 'gcls62', 'cemb62', 'ptr62', 'gin62',
                     'rtr62', 'xcls62', 'ch63')             # Test 62 2b: Change 2 router offsets, excess-head class embedding; Test 63: chooser
            assert not unexp and all(k.split('.')[0] in new59 for k in miss), (unexp, miss)
            if hasattr(mdl, 'warm_from_t51'):
                mdl.warm_from_t51()
        init_info = dict(init_from=init_from, key=E('SC_INIT_KEY', 'state'), step=ck_.get('step'), new_keys=len(miss),
                         dropped_heads=drop_ if head62 else None)
        del ck_
    if hasattr(mdl, 'wpost59'):               # amendment 59-prime: posterior-weighted warm-up (SC_WPOST59=1)
        mdl.wpost59 = E('SC_WPOST59', '0') == '1'
    c2f52_on = E('SC_C2F52', '0') == '1'
    if c2f52_on:                              # SPEED52: C2F heads with the context projected once per entry
        import c2f52
        n_c2f52 = c2f52.to_fast(mdl)
    if ddp:                                  # identical start on every rank (same seed already; made explicit)
        for p in list(mdl.parameters()) + list(mdl.buffers()):
            dist.broadcast(p.data, 0)
    if head62:                                # Stage 2a: freeze everything but the class-first structure heads; eval mode
        import types
        for n_, p_ in mdl.named_parameters():
            p_.requires_grad_(n_.split('.')[0] in pret62.STRUCT62)
        mdl.train = types.MethodType(lambda self_, mode=True: torch.nn.Module.train(self_, False), mdl)
        mdl.eval()
    mup = E('SC_MUP', '0') == '1'
    beta2 = float(E('SC_BETA2', '0.999'))
    mup_router_base = E('SC_MUP_ROUTER_BASE', '0') == '1'
    wd = float(E('SC_WD', '0'))
    wd_indep = E('SC_WD_INDEP', '0') == '1'
    new_lr, em_lr = float(E('SC_NEW_LR', '0')), float(E('SC_EM_LR', '0'))
    if head62:
        assert not mup and wd <= 0, 'SC_HEAD62: one plain Adam group'
        groups = [dict(params=[p_ for p_ in mdl.parameters() if p_.requires_grad], lr=em_lr or lr, base=em_lr or lr, name='head62')]
    else:
        groups = optimizer_groups(mdl, m, depth, seed, lr, loaded if warm_start else [], mup=mup, mup_router_base=mup_router_base,
                                  wd=wd, wd_indep=wd_indep)
    if hasattr(mdl, 'em_params') and not head62:             # Test 59: EM-only gate group; new NLL modules at their own LR
        em_ids = {id(p_) for p_ in mdl.em_params()}
        new_ids = {id(p_) for p_ in mdl.new59_params()}     # Test 62: role59 / xin59 / xs_head + rtr62 / xcls62 (pret62.NEW62)
        g2 = []
        for gr in groups:
            po_ = [p_ for p_ in gr['params'] if id(p_) not in em_ids and id(p_) not in new_ids]
            pn_ = [p_ for p_ in gr['params'] if id(p_) in new_ids]
            if po_:
                g2.append(dict(gr, params=po_))
            if pn_:
                k_ = (new_lr / lr) if new_lr > 0 else 1.0
                g2.append(dict(gr, params=pn_, lr=gr['lr'] * k_, base=gr['base'] * k_, name=str(gr.get('name', 'g')) + '_new59'))
        if list(mdl.em_params()):                              # Test 63 O1: no EM / structure-head group (the chooser is new59)
            g2.append(dict(params=list(mdl.em_params()), lr=em_lr or lr, base=em_lr or lr, name='em59'))
        groups = g2
    opt = (torch.optim.AdamW if wd > 0 else torch.optim.Adam)(groups, fused=fused, betas=(0.9, beta2))
    params = [p_ for p_ in mdl.parameters() if p_.requires_grad] if head62 else list(mdl.parameters())
    flatgrad = E('SC_FLATGRAD', '0') == '1'
    nosync = E('SC_NOSYNC', '0') == '1'
    sync_every = int(E('SC_SYNC_EVERY', '50'))
    absent_cache = E('SC_ABSENT_CACHE', '0') == '1'
    procbuild = E('SC_PROCBUILD', '0') == '1'
    inline = E('SC_INLINE', '0') == '1'
    clip = float(E('SC_CLIP', '5.0'))
    clip_adapt = float(E('SC_CLIP_ADAPT', '0'))
    clip_win = int(E('SC_CLIP_WIN', '256'))
    snap_every = int(E('SC_SNAP_EVERY', '0'))
    snap_at = {int(x) for x in E('SC_SNAP_AT', '').replace(':', ',').split(',') if x.strip()}   # Test 64
    check_sync = int(E('SC_CHECK_SYNC', '0'))
    ema_decay = float(E('SC_EMA', '0'))
    losslog = E('SC_LOSSLOG', '0') == '1'
    resume_from = E('SC_RESUME_FROM', '')
    assert not snap_every or procbuild, 'SC_SNAP_EVERY needs SC_PROCBUILD=1 (exact shard-stream states)'
    assert not procbuild or E('SC_SHARDS'), 'SC_PROCBUILD needs streamed shards (SC_SHARDS)'
    assert not (nosync and float(E('SC_TIME_S', '0')) > 0), 'SC_NOSYNC is for update-count schedules'
    sync_grads = FlatGrad(params, world) if flatgrad else FS.GradSync(params, world)
    if absent_cache:
        cache_absent()
    torch.backends.cuda.matmul.allow_tf32 = tf32
    torch.backends.cudnn.allow_tf32 = tf32
    nll = mdl.nll
    if bf16:
        f0 = mdl.nll

        def nll_bf16(*a, **k):
            with torch.autocast('cuda', dtype=torch.bfloat16):
                return f0(*a, **k)
        mdl.nll = nll_bf16
    val_fp32 = E('SC_VAL_FP32', '1') == '1'
    vnll = lambda enc, geo: type(mdl).nll(mdl, enc, geo)      # validation is eager (no compile of eval-mode graphs on rank 0)
    if comp and not head62:
        if hasattr(mdl, '_nll51'):            # Test 59: compile the T51 part only; the composite DP runs eagerly
            for dt_ in (torch.float32, torch.float64):  # fill geofast33's constant cache first (else the eager composite part
                pret31.fourier(torch.zeros(1, device=dev, dtype=dt_))   # inserts a key the compiled graph guards on: one recompile)
            mdl._nll51c = torch.compile(mdl._nll51, dynamic=True)
        else:
            compilefix.apply(mdl, 'nll')
    nll = mdl.nll
    # ---------------------------------------------------------------------------------------------- validation (rank 0)
    nv = int(E('SC_VALN', '8192'))
    gv = torch.Generator().manual_seed(7)
    vidx = torch.randperm(len(val['p']), generator=gv)[:nv].to(dev)
    vprod = FS.Producer(m, table, val, val, rule, switch, 2, None, chunked=True)

    @torch.no_grad()
    def val_chunks():
        n = vprod.n_pla[vidx]
        o = torch.argsort(n, stable=True)
        cat = {k: v[vidx] for k, v in val.items() if torch.is_tensor(v)}
        b = torch.bucketize(n[o], vprod.edges_t)
        counts = torch.bincount(b, minlength=len(vprod.edges)).tolist()
        out, s = [], 0
        for k, c in enumerate(counts):
            if c == 0:
                continue
            for s2 in range(s, s + c, 2048):
                idx = o[s2:min(s + c, s2 + 2048)]
                rows = {kk: v[idx] for kk, v in cat.items()}
                bt, enc, Mb = FS.enc_inputs_mb(m, table, rows, min(vprod.edges[k], rows['slot_mask'].shape[1]))
                out.append((enc, GF.geometry(bt, Mb, rule, switch=switch)))
            s += c
        return out
    VCH = val_chunks() if rank == 0 else None

    # ---------------------------------------------------------------------------------------------- router prior / hold
    router_prior = E('SC_ROUTER_PRIOR', '')
    router_hold = float(E('SC_ROUTER_HOLD', '0'))
    router_params = [p_ for n_, p_ in mdl.named_parameters() if n_.split('.')[0] in ('ptr', 'ptr0')]
    if router_prior and not os.path.exists(os.path.join(out_dir, 'arms', f'{tag}.resume.pt')):
        target = float(router_prior)
        pbias = mdl.ptr0[-1].bias
        bnew = torch.zeros(1, dtype=torch.float64, device=dev)
        if rank == 0:
            with torch.no_grad():
                mdl.eval()
                torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
                l0s, lnps = [], []
                for enc, geo in VCH:
                    a, o = vnll(enc, geo)
                    ok = geo['row_ok'] & torch.isfinite(a)
                    act = geo['act'] & geo['split_ok'] & ok[:, None]
                    L = o['Lg']
                    msk = act & torch.isfinite(L[..., 1:]).any(-1)
                    l0s.append(L[..., 0][msk]); lnps.append(torch.logsumexp(L[..., 1:], -1)[msk])
                mdl.train()
                torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
                b0 = float(pbias.double().item())
                l0, lnp = torch.cat(l0s).double() - b0, torch.cat(lnps).double()      # plain logit without its bias
                share = lambda b: float(torch.sigmoid(lnp - (l0 + b)).mean())           # prior non-plain share at bias b
                lo, hi = -30.0, 30.0                                                     # share falls as the bias rises
                for _ in range(60):
                    mid = 0.5 * (lo + hi)
                    lo, hi = (mid, hi) if share(mid) > target else (lo, mid)
                bnew[0] = 0.5 * (lo + hi)
                say('ROUTER_PRIOR', json.dumps(dict(target=target, bias_before=b0, share_before=share(b0), bias=float(bnew[0]),
                                                    share=share(float(bnew[0])), splits=int(l0.numel()))))
        if ddp:
            dist.broadcast(bnew, 0)
        with torch.no_grad():
            pbias.fill_(float(bnew[0]))

    @torch.no_grad()
    def validate():
        if rank != 0:
            return None
        mdl.eval()
        eps_, mdl.__dict__['_val59'] = getattr(mdl, 'cmp_eps', 0.0), True
        if hasattr(mdl, 'cmp_eps'):
            mdl.cmp_eps = 0.0
        tot, okr = [], []
        parts = torch.zeros(3, dtype=torch.float64, device=dev)
        if val_fp32:                         # validation always in plain FP32 (comparable across precision settings)
            torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        for enc, geo in VCH:
            if head62:                       # Stage 2a: structure cross-entropy per event
                a, inf_ = mdl.struct_nll(enc, geo)
                parts += torch.stack((inf_['ce_cls'], inf_['ce_inner'], inf_['ce_ptr'])).double()
            else:
                a, _ = vnll(enc, geo)
            tot.append(a.double()); okr.append(geo['row_ok'] & torch.isfinite(a))
        torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
        mdl.train()
        mdl.__dict__['_val59'] = False
        if hasattr(mdl, 'cmp_eps'):
            mdl.cmp_eps = eps_
        t_, ok = torch.cat(tot), torch.cat(okr)
        if head62:
            nr_ = max(len(t_), 1)
            return dict(nll=float(t_[ok].mean()), rows=int(ok.sum()), bad=int((~ok).sum()), ce_cls=float(parts[0]) / nr_,
                        ce_inner=float(parts[1]) / nr_, ce_ptr=float(parts[2]) / nr_)
        return dict(nll=float(t_[ok].mean()), rows=int(ok.sum()), bad=int((~ok).sum()))

    # ---------------------------------------------------------------------------------------------- telemetry (opt-in)
    tel = E('SC_TELEMETRY', '0') == '1'
    aux_lambda = float(E('SC_AUX_LAMBDA', '0.3'))         # complete-component warm-up weight at the start (recipe 0.3)
    aux_floor, aux_end, aux_from = float(E('SC_AUX_FLOOR', '0')), int(E('SC_AUX_END', '0')), int(E('SC_AUX_FROM', '0'))   # Test 64b
    stop_at = int(E('SC_STOP_AT', '0'))                    # diagnostics: end after this update (schedule still over UPDATES)
    tel_every = int(E('SC_TEL_VAL', '250'))
    if tel:
        groups_tel = {}
        for n_, p_ in mdl.named_parameters():
            groups_tel.setdefault(n_.split('.')[0], []).append(p_)
        gnames = sorted(groups_tel)
        tel_f = open(os.path.join(out_dir, 'results', f'telemetry_{tag}.jsonl'), 'a') if rank == 0 else None

    @torch.no_grad()
    def tel_validate():
        """Validation NLL decomposed: plain-channel head log-densities and channel usage (prior / posterior), rank 0."""
        mdl.eval()
        torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
        acc_ = {}
        for enc, geo in VCH:
            a, o = vnll(enc, geo)
            ok = geo['row_ok'] & torch.isfinite(a)
            act = geo['act'] & geo['split_ok'] & ok[:, None]
            add = lambda k, v, n: acc_.__setitem__(k, (acc_.get(k, (0.0, 0))[0] + float(v), acc_.get(k, (0.0, 0))[1] + int(n)))
            add('nll', a[ok].double().sum(), ok.sum())
            for k in ('lxi', 'lc', 'lphi'):
                v = o[k]; m = act & torch.isfinite(v)
                add(k, v[m].double().sum(), m.sum())
            if 'Lg' in o:
                L, G = o['Lg'], o['Gg']
                m = act & torch.isfinite(L[..., 1:]).any(-1)
                pri, post = torch.softmax(L, -1), torch.softmax(L + G, -1)
                add('prior_nonplain', (1 - pri[..., 0])[m].double().sum(), m.sum())
                add('post_nonplain', (1 - post[..., 0])[m].double().sum(), m.sum())
                Mx = geo['act'].shape[1]
                if L.shape[-1] > 1 + Mx:
                    add('prior_cluster', pri[..., 1 + Mx:].sum(-1)[m].double().sum(), m.sum())
                    add('post_cluster', post[..., 1 + Mx:].sum(-1)[m].double().sum(), m.sum())
        torch.backends.cuda.matmul.allow_tf32 = tf32; torch.backends.cudnn.allow_tf32 = tf32
        mdl.train()
        return {k: v / max(n, 1) for k, (v, n) in acc_.items() if n}

    # ---------------------------------------------------------------------------------------------- state / resume
    dseed = int(E('SC_DATA_SEED', str(seed)))         # Test 59: batch-stream seed (the arms share the control's)
    gen = torch.Generator(device=dev).manual_seed(1000 + dseed + 7919 * rank)

    def resume_source():
        """This run's own resume file if present, else SC_RESUME_FROM (a snapshot or another run's resume file), else None."""
        rp = os.path.join(out_dir, 'arms', f'{tag}.resume.pt')
        if os.path.exists(rp):
            return rp
        return resume_from or None
    if shards:
        pool = int(E('SC_POOL', '8'))
        src0 = resume_source()
        restore = None
        if src0:
            R0 = torch.load(src0, map_location='cpu', weights_only=False)
            restore = (R0.get('streams') or [None] * world)[rank]
            del R0
        if procbuild:                        # the builder process owns the shard pool and the producer
            prod = None
        else:
            stream = FS.ShardStream(spaths, rank, world, dev, dseed, K=pool, restore=restore)
            prod = FS.StreamProducer(m, table, stream, rule, switch, Bl, gen, chunked=chunk)
        n_rows_total = None
    else:
        prod = FS.Producer(m, table, enr, pla, rule, switch, Bl, gen, chunked=chunk)
    rpath = os.path.join(out_dir, 'arms', f'{tag}.resume.pt')
    contract = dict(config=CONFIG, seed=seed, updates=U, batch=B, lr=lr, width=width, depth=depth, world=world, warm_start=warm_start, warmup=warmup,
                    chunk=chunk, edges=FS.EDGES, n_enr=len(enr['p']) if enr is not None else 0,
                    n_plain=len(pla['p']) if pla is not None else 0, shards=(shards, len(spaths)) if shards else None)
    if mup:
        contract['mup'] = True                       # only when set, so earlier resume contracts stay equal
    if E('SC_HEAD_W') or E('SC_TRUNK_W'):           # Test 64
        contract['trunk_width'] = width; contract['head_width'] = head_width
    if int(E('SC_ACCUM', '1')) > 1:
        contract['accum'] = int(E('SC_ACCUM'))
    if beta2 != 0.999:
        contract['beta2'] = beta2
    if wd > 0:
        contract['weight_decay'] = wd
    if mup and mup_router_base:
        contract['mup_router_base'] = True
    if wd > 0 and wd_indep:
        contract['weight_decay_independent'] = True
    if router_prior:
        contract['router_prior'] = float(router_prior)     # the calibrated bias is in the log (ROUTER_PRIOR) and the saved state
    if router_hold > 0:
        contract['router_hold'] = router_hold
    t59 = {k_: E(k_) for k_ in ('SC_INIT_FROM', 'SC_INIT_KEY', 'SC_LR_CONST', 'SC_NEW_LR', 'SC_EM_LR', 'SC_EPS0', 'SC_AUXC0', 'SC_DATA_SEED', 'SC_WPOST59', 'SC_SIG61', 'SC_XSINIT61', 'SC_SRC61P', 'SC_VOC62', 'SC_HEAD62', 'SC_STOP62', 'SC_MIN62', 'SC_CH62', 'SC_XSCLS62') if E(k_)}
    if t59:
        contract['t59'] = t59
    eps0, auxc0, lr_const = float(E('SC_EPS0', '0')), float(E('SC_AUXC0', '0')), E('SC_LR_CONST', '0') == '1'
    step, log, best, best_val, t_train, nbad, resume_check = 0, [], None, float('inf'), 0.0, 0, None
    src = resume_source()
    if src:
        R = torch.load(src, map_location='cpu', weights_only=False)
        assert R['contract'] == contract, f'resume contract mismatch: {R["contract"]} vs {contract}'
        mdl.load_state_dict(R['model']); opt.load_state_dict(R['opt'])
        mdl.__dict__.pop('_sc48_absent_val', None)
        gen.set_state(R['gens'][rank])
        step, log, best_val, best, t_train, nbad = R['step'], R['log'], R['best_val'], R['best'], R['t_train'], R['nbad']
        v = validate()
        if rank == 0:
            resume_check = dict(step=step, val_at_save=R['val_at_save'], val_after_load=v['nll'], abs_diff=abs(v['nll'] - R['val_at_save']),
                                resumes=R.get('resumes', 0) + 1, source=src)
            say('RESUMED', json.dumps(resume_check))
    pnames = [n_ for n_, p_ in mdl.named_parameters() if (p_.requires_grad or not head62)]       # same order as params
    ema, ema_n, best_ema, best_ema_val = None, 0, None, float('inf')
    if ema_decay > 0 and rank == 0:                          # SC_EMA: parameter average, rank 0 only
        if src and R.get('ema') is not None:
            ema = [t_.to(dev) for t_ in R['ema']]
            ema_n, best_ema, best_ema_val = R.get('ema_n', step), R.get('best_ema'), R.get('best_ema_val', float('inf'))
        else:
            ema = [p_.detach().clone() for p_ in params]
    if absent_cache:
        with torch.no_grad():
            mdl.absent()                     # fill the cache eagerly, before the first compiled call
    nonfinite = torch.zeros((), device=dev)  # SC_NOSYNC: sticky device flag (any non-finite gradient so far)
    if procbuild:
        import procbuild64 as PB
        pf = PB.ProcPrefetch(spaths=spaths, rank=rank, world=world, device=lrank, seed=dseed, pool=pool, restore=restore,
                             gen_state=gen.get_state(), batch=Bl, chunked=chunk, step0=step, U=U, path=sys.path,
                             ring=int(E('SC_PROC_RING', '3')), margin=float(E('SC_PROC_MARGIN', '2.0')))
    elif inline:
        pf = InlinePrefetch(prod, step)
    else:
        pf = FS.Prefetch(prod, step, U)
    states = {}
    acc = dict(loss=torch.zeros((), dtype=torch.float64, device=dev), rows=torch.zeros((), dtype=torch.int64, device=dev),
               bad=torch.zeros((), dtype=torch.int64, device=dev), noise=torch.zeros(2, dtype=torch.float64, device=dev),
               nn=torch.zeros((), dtype=torch.int64, device=dev))
    spike_opts = dict(aux64b=dict(floor=aux_floor, end=aux_end, frm=aux_from), clip=clip, clip_adapt=clip_adapt, clip_win=clip_win, snap_every=snap_every, check_sync=check_sync,
                      resume_from=resume_from, procbuild=procbuild, flatgrad=flatgrad, nosync=nosync, absent_cache=absent_cache,
                      ema=ema_decay, losslog=losslog, tr52=tr52_on, nodes52=nodes52_on, pret52=pret52_on, idx52=idx52_on, model_class=type(mdl).__module__ + '.' + type(mdl).__name__, c2f52=(n_c2f52 if c2f52_on else 0))
    say('START', json.dumps(dict(contract, init=init_info, groups=[(g_.get('name'), g_['lr'], len(g_['params'])) for g_ in opt.param_groups], compile=comp, tf32=tf32, bf16=bf16, fused=fused, every=every, load_s=t_load,
                                 params=sum(p.numel() for p in params), gpu=torch.cuda.get_device_name(dev), torch=torch.__version__,
                                 **spike_opts)))
    clip_ring = torch.zeros(clip_win, device=dev)
    clip_k, clip_thr = 0, None
    torch.cuda.synchronize(); ts = time.time(); t_start = time.time()
    cur_state = None
    TT = float(E('SC_TIME_S', '0'))               # >0: wall-time schedule (LR cosine, aux, validation, end) over TT seconds
    timed = TT > 0
    clock_after = int(E('SC_CLOCK_AFTER', '30'))  # the clock starts after this update (compile / warm-up shapes excluded)
    c0, el, p, last_k, gn, lam = None, 0.0, 0.0, 0, torch.zeros(()), 0.0

    def train_elapsed():
        return t_train + (time.time() - ts)

    def ema_state():
        """The model's state dict with every parameter replaced by its EMA (buffers as in the model)."""
        sd = {k: x.detach().cpu().clone() for k, x in mdl.state_dict().items()}
        for n_, t_ in zip(pnames, ema):
            sd[n_] = t_.detach().cpu().clone()
        return sd

    def validate_ema():
        """Validation (rank 0) with the EMA parameters swapped in, then the raw parameters restored."""
        if ema is None:
            return None
        with torch.no_grad():
            saved = [p_.detach().clone() for p_ in params]
            for p_, t_ in zip(params, ema):
                p_.copy_(t_)
        v_ = validate()
        with torch.no_grad():
            for p_, s_ in zip(params, saved):
                p_.copy_(s_)
        return v_

    ll_n = int(E('SC_LL_N', '200'))                   # Test 64: loss-log flush interval
    ll_v = torch.zeros(ll_n, dtype=torch.float64, device=dev) if losslog else None
    ll_g = torch.zeros(ll_n, dtype=torch.float32, device=dev) if losslog else None
    ll_steps = []
    ll_f = open(os.path.join(out_dir, 'results', f'losslog_{tag}.txt'), 'a') if (losslog and rank == 0) else None

    rate_f = open(os.path.join(out_dir, 'results', f'rate_{tag}.txt'), 'a') if (E('SC_RATE', '0') == '1' and rank == 0) else None

    def ll_flush():
        if ll_f is None or not ll_steps:
            return
        vv, gg = ll_v[:len(ll_steps)].tolist(), ll_g[:len(ll_steps)].tolist()
        ll_f.write(''.join(f'{s_} {a_:.5f} {b_:.3f}\n' for s_, a_, b_ in zip(ll_steps, vv, gg))); ll_f.flush()
        if rate_f is not None:
            rate_f.write(f'{ll_steps[-1]} {time.time():.3f} {torch.cuda.max_memory_allocated(dev) / 2 ** 30:.2f}\n'); rate_f.flush()
        ll_steps.clear()

    stop62 = float(E('SC_STOP62', '0')) if head62 else 0.0
    min62 = int(E('SC_MIN62', '3000'))
    vhist62 = {}
    stop_flag62 = torch.zeros((), dtype=torch.float64, device=dev)

    def do_log(step, p, lam, gn):
        nonlocal t_train, ts, nbad, best_val, best, best_ema, best_ema_val
        torch.cuda.synchronize(); t_train += time.time() - ts
        a = torch.stack((acc['loss'], acc['rows'].double(), acc['bad'].double(), acc['noise'][0], acc['noise'][1], acc['nn'].double()))
        if ddp:
            dist.all_reduce(a)
        gns = FS.noise_scale(float(a[3]) / world, float(a[4]) / world, int(a[5]) // world, B, world)
        nbad += int(a[2])
        v = validate()
        ve = validate_ema()
        if rank == 0:
            rec = dict(step=step, progress=p, clock_s=el if timed else None, rows_seen=B * step, train=float(a[0] / max(a[1], 1)), lam=lam,
                       lr=opt.param_groups[-1]['lr'], grad_norm=float(gn),
                       s_per_update=t_train / max(step - (resume_check or {}).get('step', 0), 1), rows_per_s=B * step / max(t_train, 1e-9),
                       wall=time.time() - t0, bad_rows=nbad, val=v, grad_noise=gns)
            if ve is not None:
                rec['val_ema'] = ve
            if stop62 > 0:                   # Stage 2a stopping rule (raw validation structure CE)
                vhist62[step] = v['nll']
                prev_ = vhist62.get(step - 1000)
                rec['stop62'] = dict(prev=prev_, change=None if prev_ is None else v['nll'] - prev_)
                if step >= min62 and prev_ is not None and abs(v['nll'] - prev_) < stop62:
                    stop_flag62.fill_(1.0)
            log.append(rec)
            say(json.dumps(rec))
            if p >= 0.5 and v['nll'] < best_val:
                best_val = v['nll']
                best = dict(step=step, state={k: x.detach().cpu().clone() for k, x in mdl.state_dict().items()})
            if ve is not None and p >= 0.5 and ve['nll'] < best_ema_val:
                best_ema_val = ve['nll']
                best_ema = dict(step=step, state=ema_state())
        for k in acc:
            acc[k].zero_()
        ts = time.time()

    while step < U:
        if nosync and step % sync_every == 0 and bool(nonfinite > 0):
            raise FloatingPointError(f'non-finite gradient at or before update {step} (SC_NOSYNC: every update since then was skipped)')
        if timed and c0 is not None:
            el = train_elapsed() - c0
        if nosync and step % sync_every != 0:              # SC_NOSYNC: budget check only every sync_every updates
            stop_now = False
        else:
            ctl = torch.tensor([1.0 if time.time() - t_start > budget else 0.0, el if rank == 0 else 0.0], device=dev, dtype=torch.float64)
            if ddp:
                dist.all_reduce(ctl, op=dist.ReduceOp.MAX)     # every rank uses RANK 0's clock (which excludes its validation time)
            el = float(ctl[1])
            stop_now = ctl[0].item() > 0
        if timed:
            p = min(1.0, el / TT)
            if p >= 1.0:
                break
        if stop_now:
            torch.cuda.synchronize(); t_train += time.time() - ts
            if procbuild:                    # states before update step + 1's draw, recorded by the builder process
                while step + 1 not in pf.states:
                    pf.get()
                gst, sst = pf.states[step + 1], pf.stream_states[step + 1]
                pf.close()
            else:
                pf.close()
                gst = pf_next_state(pf, step, gen)
                sst = prod.stream.state() if shards else None
            gens = [None] * world
            streams = [None] * world
            if ddp:
                dist.all_gather_object(gens, gst.cpu())
                dist.all_gather_object(streams, sst)
            else:
                gens, streams = [gst.cpu()], [sst]
            v = validate()
            if rank == 0:
                R = dict(model={k: x.detach().cpu() for k, x in mdl.state_dict().items()}, opt=opt.state_dict(), gens=gens, streams=streams,
                         step=step, log=log,
                         best_val=best_val, best=best, t_train=t_train, nbad=nbad, contract=contract, val_at_save=v['nll'],
                         resumes=(resume_check or {}).get('resumes', 0),
                         ema=[t_.detach().cpu() for t_ in ema] if ema is not None else None, ema_n=ema_n, best_ema=best_ema,
                         best_ema_val=best_ema_val)
                torch.save(R, rpath + '.tmp'); os.replace(rpath + '.tmp', rpath)
                ll_flush()
                say('CHECKPOINT_FOR_RESUME at step', step, 'val', v['nll'])
            if ddp:
                dist.barrier(); dist.destroy_process_group()
            sys.exit(3)
        s, cur_state, chunks = pf.get()
        assert s == step + 1, (s, step)
        if step > 0 and ((snap_every and step % snap_every == 0) or step in snap_at):
            # exact snapshot BEFORE update s: model / Adam after update s-1, generator and stream states before draw s
            torch.cuda.synchronize(); t_train += time.time() - ts
            gens, streams = [None] * world, [None] * world
            if ddp:
                dist.all_gather_object(gens, pf.states[s].cpu())
                dist.all_gather_object(streams, pf.stream_states[s])
            else:
                gens, streams = [pf.states[s].cpu()], [pf.stream_states[s]]
            v_ = validate()
            if rank == 0:
                Rs = dict(model={k: x.detach().cpu() for k, x in mdl.state_dict().items()}, opt=opt.state_dict(), gens=gens,
                          streams=streams, step=step, log=list(log), best_val=best_val, best=best, t_train=t_train, nbad=nbad,
                          contract=contract, val_at_save=v_['nll'], resumes=(resume_check or {}).get('resumes', 0),
                          ema=[t_.detach().cpu() for t_ in ema] if ema is not None else None, ema_n=ema_n, best_ema=best_ema,
                          best_ema_val=best_ema_val)
                sp_ = os.path.join(out_dir, 'arms', f'{tag}.snap_{step}.pt')
                torch.save(Rs, sp_ + '.tmp'); os.replace(sp_ + '.tmp', sp_)
                say('SNAPSHOT', json.dumps(dict(step=step, val=v_['nll'], path=sp_)))
            ts = time.time()
        step = s
        if not timed:
            p = step / U
        lam = aux_weight(step, U, aux_lambda, aux_floor, aux_end, aux_from, p=p) if (aux_floor or aux_end) else \
            aux_lambda * max(0.0, 1.0 - p / 0.3)
        f = min(1.0, step / max(warmup, 1)) * (1.0 if lr_const else 0.5 * (1 + math.cos(math.pi * min(1.0, p))))
        if hasattr(mdl, 'cmp_eps'):                        # Test 59 schedules: floor and complete-term weight -> 0 at 0.9 U
            mdl.cmp_eps = eps0 * max(0.0, 1.0 - p / 0.9)
            mdl.cmp_aux = auxc0 * max(0.0, 1.0 - p / 0.9)
        for gr in opt.param_groups:
            gr['lr'] = gr['base'] * f
        if flatgrad:
            sync_grads.zero()
        else:
            opt.zero_grad(set_to_none=True)
        aux = FS.aux_arg(lam, dev)
        dbg = []
        trow = []
        if ll_f is not None:
            ll_num = torch.zeros((), dtype=torch.float64, device=dev); ll_den = torch.zeros((), dtype=torch.float64, device=dev)
        for bt, enc, Mb, geo in chunks:
            if head62:                                   # Stage 2a: structure cross-entropy only
                tot, out_ = mdl.struct_nll(enc, geo)
                out_['nll59'] = tot.detach()
                out_['lp_split'] = None
            else:
                tot, out_ = nll(enc, geo, aux=aux)
            dbg.append((bt, tot.detach()))
            if ll_f is not None:                         # SC_LOSSLOG: batch NLL without the aux term (device-side)
                okl = geo['row_ok'] & torch.isfinite(tot)
                ll_num += torch.where(okl, out_['nll59'].detach() if 'nll59' in out_ else -out_['lp_split'].detach().sum(1), torch.zeros_like(tot)).double().sum()
                ll_den += okl.sum()
            if tel and rank == 0:
                okr = geo['row_ok'] & torch.isfinite(tot)
                trow.append((-out_['lp_split'].sum(1).detach(), tot.detach(), okr, bt['source_row_id'], bt['initial_p4'][:, 0, 0],
                             bt['W'], bt['slot_mask'].sum(1)))
            ok = geo['row_ok'] & torch.isfinite(tot)
            tz = torch.where(ok, tot, torch.zeros_like(tot))
            ga59 = None
            if out_.get('aux59') is not None:              # Test 59: warm-up gradient into the new composite modules only
                np59 = mdl.new59_params()
                ga59 = torch.autograd.grad(torch.where(ok, out_['aux59'], torch.zeros_like(out_['aux59'])).sum() / B, np59,
                                           retain_graph=True, allow_unused=True)
            (tz.sum() / B).backward()
            if ga59 is not None:
                with torch.no_grad():
                    for p59, g59 in zip(np59, ga59):
                        if g59 is not None:
                            p59.grad.add_(g59.to(p59.grad.dtype))
            em_ = type(mdl).em_loss(out_) if hasattr(mdl, 'em_loss') else None
            if em_ is not None:                          # Test 59: EM M-step for the gates (posteriors from the NLL grad)
                em_.backward()
            acc['loss'] += tz.detach().double().sum(); acc['rows'] += ok.sum(); acc['bad'] += (~ok).sum() + geo['_dropped']
        sync_grads()
        if sync_grads.noise is not None:
            acc['noise'] += sync_grads.noise; acc['nn'] += 1
        if flatgrad and step == (resume_check or {}).get('step', 0) + 1:
            # FlatGrad equals GradSync only if every parameter receives a gradient: report any all-zero one once
            zero_g = [n_ for n_, p_ in mdl.named_parameters() if p_.requires_grad and not bool(p_.grad.any())]
            say('FLATGRAD', json.dumps(dict(params=len(params), zero_gradient=zero_g)))
        if router_hold > 0 and p < router_hold:          # router held: Adam skips grad-None parameters (no update, no state)
            for p_ in router_params:
                p_.grad = None
        if tel:
            gsq = torch.stack([sum((p_.grad.double().pow(2).sum() for p_ in groups_tel[g_] if p_.grad is not None),
                                   torch.zeros((), dtype=torch.float64, device=dev)) for g_ in gnames]).sqrt()
            old = [p_.detach().clone() for p_ in params]
        if clip_adapt > 0:                               # clip at k x the running median of the pre-clip gradient norm
            grads_ = [p_.grad for p_ in params if p_.grad is not None]
            gn = torch.nn.utils.get_total_norm(grads_, 2.0)
            clip_ring[clip_k % clip_win] = gn.float(); clip_k += 1
            clip_thr = clip_adapt * clip_ring[:min(clip_k, clip_win)].median()
            torch._foreach_mul_(grads_, torch.clamp(clip_thr / (gn + 1e-6), max=1.0))
        else:
            gn = torch.nn.utils.clip_grad_norm_(params, clip)
        if nosync:                                       # device-side check: skip this and every later update once non-finite
            nonfinite = torch.maximum(nonfinite, (~torch.isfinite(gn)).float())
            opt.found_inf, opt.grad_scale = nonfinite, None
        elif not torch.isfinite(gn):
            # dump this rank's rows of the failing update (and which parameters went non-finite) for offline replay
            os.makedirs(os.path.join(out_dir, 'debug'), exist_ok=True)
            bad_params = [n_ for n_, p_ in mdl.named_parameters() if p_.grad is not None and not bool(torch.isfinite(p_.grad).all())]
            torch.save(dict(step=step, rank=rank, lam=lam, bad_params=bad_params, width=width,
                            model={k: v.detach().cpu() for k, v in mdl.state_dict().items()},
                            chunks=[({k: v.detach().cpu() for k, v in bt.items() if torch.is_tensor(v)}, t_.cpu()) for bt, t_ in dbg]),
                       os.path.join(out_dir, 'debug', f'nonfinite_{tag}_step{step}_rank{rank}.pt'))
            raise FloatingPointError(f'nonfinite gradient at step {step}')
        opt.step()
        if ema is not None:                              # SC_EMA (rank 0): ema <- ema + (1 - d) (params - ema)
            ema_n += 1
            dcy = min(ema_decay, (1.0 + ema_n) / (10.0 + ema_n))
            with torch.no_grad():
                torch._foreach_lerp_(ema, [p_.detach() for p_ in params], 1.0 - dcy)
        if ll_f is not None:
            ll_v[len(ll_steps)] = ll_num / ll_den.clamp_min(1); ll_g[len(ll_steps)] = gn.detach().float()
            ll_steps.append(step)
            if len(ll_steps) == ll_n:
                ll_flush()
        if check_sync and ddp and step % check_sync == 0:   # replicas must stay bitwise identical across ranks
            with torch.no_grad():
                cs = torch.stack([sum(p_.detach().double().sum() for p_ in params),
                                  sum(p_.detach().double().pow(2).sum() for p_ in params),
                                  sum(st_['exp_avg_sq'].double().sum() for st_ in opt.state.values() if 'exp_avg_sq' in st_)])
            allcs = [torch.zeros_like(cs) for _ in range(world)]
            dist.all_gather(allcs, cs)
            if rank == 0:
                A_ = torch.stack(allcs)
                d_ = (A_ - A_[0:1]).abs().max(0).values.tolist()
                say('SYNC', json.dumps(dict(step=step, max_abs_diff_param_sum=d_[0], max_abs_diff_param_sq=d_[1], max_abs_diff_adam_v=d_[2],
                                            bitwise_equal=bool((A_ == A_[0:1]).all()))))
        if tel:
            with torch.no_grad():
                pidx = {id(p_): i_ for i_, p_ in enumerate(params)}
                usq = torch.stack([sum(((p_.detach() - old[pidx[id(p_)]]).double().pow(2).sum() for p_ in groups_tel[g_]),
                                       torch.zeros((), dtype=torch.float64, device=dev)) for g_ in gnames]).sqrt()
                psq = torch.stack([sum((p_.detach().double().pow(2).sum() for p_ in groups_tel[g_]),
                                       torch.zeros((), dtype=torch.float64, device=dev)) for g_ in gnames]).sqrt()
            del old
            if rank == 0:
                nl = torch.cat([x[0] for x in trow]); tt = torch.cat([x[1] for x in trow]); okr = torch.cat([x[2] for x in trow])
                sid = torch.cat([x[3] for x in trow]); e0 = torch.cat([x[4] for x in trow]); ww = torch.cat([x[5] for x in trow])
                nn_ = torch.cat([x[6] for x in trow])
                nlo = torch.where(okr, nl, torch.full_like(nl, float('-inf')))
                top = torch.topk(nlo, 3).indices
                rec_t = dict(step=step, lr=opt.param_groups[-1]['lr'], lam=lam, gn=float(gn), nll=float(nl[okr].double().mean()),
                             aux=float((tt - nl)[okr].double().mean()), nll_p99=float(nl[okr].double().quantile(0.99)),
                             bad=int((~okr).sum()), gnorm=dict(zip(gnames, [round(x, 4) for x in gsq.tolist()])),
                             unorm=dict(zip(gnames, [round(x, 6) for x in usq.tolist()])), pnorm=dict(zip(gnames, [round(x, 3) for x in psq.tolist()])),
                             top=[dict(nll=float(nl[i_]), sid=int(sid[i_]), E0=float(e0[i_]), W=float(ww[i_]), n=int(nn_[i_])) for i_ in top.tolist()])
                if clip_thr is not None:
                    rec_t['clip_thr'] = float(clip_thr)
                if step % tel_every == 0:
                    rec_t['val'] = tel_validate()
                tel_f.write(json.dumps(rec_t) + '\n'); tel_f.flush()
            elif step % tel_every == 0:
                pass
        if timed and c0 is None and step >= clock_after:
            torch.cuda.synchronize(); c0 = train_elapsed()
            say('CLOCK_START', json.dumps(dict(step=step, compile_and_warm_s=c0)))
        if timed:
            k = int(40 * p)
            if k > last_k:
                last_k = k
                do_log(step, p, lam, gn)
        elif step % every == 0 or step == U or (stop_at and step >= stop_at):
            do_log(step, p, lam, gn)
            if stop62 > 0:
                if ddp:
                    dist.broadcast(stop_flag62, 0)
                if float(stop_flag62) > 0:
                    say('STOP62', json.dumps(dict(step=step, rule=f'|dCE| over 1000 updates < {stop62}', hist=vhist62)))
                    break
        if stop_at and step >= stop_at:
            break
    if timed:
        do_log(step, 1.0, lam, gn)                 # final validation at the end of the time budget
    pf.close()
    if rank == 0:
        if best is None:
            best = dict(step=step, state={k: x.detach().cpu().clone() for k, x in mdl.state_dict().items()})
        ck = dict(state=best['state'], final_state={k: x.detach().cpu() for k, x in mdl.state_dict().items()}, step=best['step'],
                  contract=contract, options=dict(t29.load_v3()['options'], **width_opts(width), depth=depth,
                                                  **{k: v for k, v in C.CONFIGS[CONFIG].items() if k != 'order'}))
        torch.save(ck, os.path.join(out_dir, 'arms', f'{tag}.pt.tmp')); os.replace(os.path.join(out_dir, 'arms', f'{tag}.pt.tmp'),
                                                                                   os.path.join(out_dir, 'arms', f'{tag}.pt'))
        if ema is not None:                              # the EMA weights as their own arm (<tag>_ema), same format
            if best_ema is None:
                best_ema = dict(step=step, state=ema_state())
            cke = dict(state=best_ema['state'], final_state=ema_state(), step=best_ema['step'], contract=dict(contract, ema=ema_decay),
                       options=ck['options'])
            pe = os.path.join(out_dir, 'arms', f'{tag}_ema.pt')
            torch.save(cke, pe + '.tmp'); os.replace(pe + '.tmp', pe)
        ll_flush()
        if os.path.exists(rpath):
            os.replace(rpath, rpath + '.done')
        res = dict(tag=tag, contract=contract, time_budget_s=TT if timed else None, clock_start_s=c0, updates_done=step, best_step=best['step'], best_val_nll=best_val, train_s=t_train, wall_s=time.time() - t0,
                   bad_rows=nbad, resume_check=resume_check, log=log, params=sum(p.numel() for p in params),
                   settings=dict(compile=comp, tf32=tf32, bf16=bf16, fused=fused, **spike_opts),
                   ema=ema_decay or None, best_val_ema=best_ema_val if ema is not None else None,
                   best_step_ema=best_ema['step'] if ema is not None else None)
        json.dump(res, open(os.path.join(out_dir, 'results', f'train_{tag}.json'), 'w'), indent=1)
        say('DONE', best['step'], best_val)
    if ddp:
        dist.barrier(); dist.destroy_process_group()


def pf_next_state(pf, step, gen):
    """Generator state before the draw of update step + 1 (the prefetch thread may already have drawn it)."""
    st = pf.states.get(step + 1)
    return st if st is not None else gen.get_state()


if __name__ == '__main__':
    main()
