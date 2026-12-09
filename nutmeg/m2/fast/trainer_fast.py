"""MDS, FlatGrad/DDP overlap, and trainzp_m2 runtime integration."""
from __future__ import annotations

import os
from typing import Iterable

import torch
import torch.distributed as dist

from .config import M2FastConfig


# --------------------------------------------------------------------------- 1. Fast MDS.choose (GPU-resident)
def install_fast_mds(ZMDS):
    """Keep MDS.choose eligibility filtering on GPU (eliminates 4x GPU->CPU + 4x CPU->GPU copies).

    Preserves the exact CPU Generator(seed0 * 1000003 + step) randint partner draws (100% bitwise identical).
    """
    if getattr(ZMDS.MDS, "_m2_fast_mds_installed", False):
        return
    orig_init = ZMDS.MDS.__init__

    def fast_init(self, *args, **kwargs):
        orig_init(self, *args, **kwargs)
        self._label_of_world_dev = self.label_of_world.to(self.dev)
        self._selected_label_dev = self.selected_label.to(self.dev)
        self._rep_dev = self.rep.to(self.dev)

    def fast_choose(self, bt, ok_k, ok_c, step):
        if self.L < 2:
            return None
        w = bt["zp_world"]
        dev = w.device
        if self._label_of_world_dev.device != dev:
            self._label_of_world_dev = self.label_of_world.to(dev)
            self._selected_label_dev = self.selected_label.to(dev)
            self._rep_dev = self.rep.to(dev)
        lab = self._label_of_world_dev[w]
        dial = bt["zp_dial"]
        dial0 = ~(dial.reshape(len(w), -1) != 0).any(1)
        elig = (lab >= 0) & dial0 & ok_k & ok_c & ~self._selected_label_dev[lab.clamp_min(0)]
        idx = elig.nonzero().flatten()[: self.rows]
        n = int(idx.shape[0])
        if n == 0:
            return None
        li = lab[idx]
        # Exact same deterministic CPU generator draws as stock MDS.choose
        g = torch.Generator().manual_seed(self.seed0 * 1000003 + int(step))
        off = torch.randint(1, self.L, (n,), generator=g).to(dev)
        lj = (li + off) % self.L
        return idx, li, lj, self._rep_dev[lj]

    ZMDS.MDS.__init__ = fast_init
    ZMDS.MDS.choose = fast_choose
    ZMDS.MDS._m2_fast_mds_installed = True


# --------------------------------------------------------------------------- 2. FastFlatGrad with race-free DDP overlap
class FastFlatGrad:
    """Drop-in replacement for trainzp_m2.FlatGrad with:
      - Zero-allocation FP64 squared-norm via torch.linalg.vector_norm(..., dtype=float64).square()
        (eliminates two 160 MB FP64 temporary copies per update on 20M params);
      - Contiguous partition of non-zmap K gradients [0 : k_only_end] vs shared zmap gradients
        [k_only_end : total] so K's 99.98% non-zmap all-reduce runs asynchronously during
        C forward+backward + MDS with ZERO data race on shared zp_map!
    """

    def __init__(
        self,
        params: Iterable[torch.nn.Parameter],
        world: int,
        *,
        zmap_params: Iterable[torch.nn.Parameter] = (),
        compute_noise: bool = True,
    ):
        plist = list(params)
        self.params = plist
        self.world = int(world)
        self.compute_noise = bool(compute_noise)
        zids = {id(p) for p in zmap_params}
        k_only_idx = [i for i, p in enumerate(plist) if id(p) not in zids]
        zmap_idx = [i for i, p in enumerate(plist) if id(p) in zids]

        total = sum(p.numel() for p in plist)
        self.flat = torch.zeros(total, device=plist[0].device, dtype=plist[0].dtype)
        views = [None] * len(plist)
        o = 0
        for i in k_only_idx:
            p = plist[i]
            views[i] = self.flat[o : o + p.numel()].view_as(p)
            o += p.numel()
        self.k_only_end = o
        for i in zmap_idx:
            p = plist[i]
            views[i] = self.flat[o : o + p.numel()].view_as(p)
            o += p.numel()
        self.views = views
        self.noise = None
        self._async_work = None
        self._async_mode: str | None = None
        self._sl_k = None

    def zero(self):
        self.flat.zero_()
        for p, v in zip(self.params, self.views):
            p.grad = v
        self._async_work = None
        self._async_mode = None
        self._sl_k = None

    def start_async_k_only(self):
        """Launch non-blocking all-reduce on the non-zmap K slice right after K backward."""
        if self.world == 1 or self.k_only_end == 0 or self._async_work is not None:
            return
        # Only use dist.all_reduce async when SC_IPC_REDUCE is off (standard NCCL DDP path)
        if os.environ.get("SC_IPC_REDUCE", "0") == "1":
            return
        k_slice = self.flat[: self.k_only_end]
        if self.compute_noise:
            self._sl_k = torch.linalg.vector_norm(k_slice, dtype=torch.float64).square()
        self._async_work = dist.all_reduce(k_slice, async_op=True)
        self._async_mode = "k_only"

    def start_async(self):
        """Launch non-blocking all-reduce on the entire flat gradient buffer (e.g. C right after C backward)."""
        if self.world == 1 or self.flat.numel() == 0 or self._async_work is not None:
            return
        if os.environ.get("SC_IPC_REDUCE", "0") == "1":
            return
        if self.compute_noise:
            self._sl_k = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square()
        self._async_work = dist.all_reduce(self.flat, async_op=True)
        self._async_mode = "full"

    def __call__(self):
        if self.world == 1:
            return
        if self._async_work is not None:
            mode = self._async_mode
            if mode == "k_only":
                z_slice = self.flat[self.k_only_end :]
                z_work = None
                sl_z = None
                if z_slice.numel() > 0:
                    if self.compute_noise:
                        sl_z = torch.linalg.vector_norm(z_slice, dtype=torch.float64).square()
                    z_work = dist.all_reduce(z_slice, async_op=True)
                self._async_work.wait()
                if z_work is not None:
                    z_work.wait()
                sl = (self._sl_k + sl_z) if (self.compute_noise and sl_z is not None) else self._sl_k
            else:
                self._async_work.wait()
                sl = self._sl_k
            self._async_work = None
            self._async_mode = None
            self._sl_k = None
            if self.compute_noise:
                sg = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square()
                self.noise = torch.stack((sl, sg))
            return

        sl = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square() if self.compute_noise else None
        if os.environ.get("SC_IPC_REDUCE", "0") == "1":
            import ipc88p

            ipc88p.all_reduce(self.flat, "k")
        else:
            dist.all_reduce(self.flat)
        if self.compute_noise:
            sg = torch.linalg.vector_norm(self.flat, dtype=torch.float64).square()
            self.noise = torch.stack((sl, sg))


# --------------------------------------------------------------------------- 3. Runtime installer hook for trainzp_m2.py
def configure_inductor(cfg: M2FastConfig):
    """Apply Inductor persistent cache, launcher safety, and C++ wrapper settings."""
    if cfg.inductor_fx_cache:
        os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")
        os.environ.setdefault("TORCHINDUCTOR_AUTOGRAD_CACHE", "1")
    try:
        import torch._inductor.config as iconf

        # PyTorch 2.13 static_triton_launcher raises CUDA driver invalid argument on dynamic-shape
        # Triton grids in _terms61; standard Triton launcher is equally fast and completely safe.
        if hasattr(iconf, "use_static_cuda_launcher"):
            iconf.use_static_cuda_launcher = False
        # PyTorch 2.11 Inductor coalesce_tiling_analysis hits AssertionError in get_pw_red_splits
        # on dynamic-shape causal transformer blocks with concatenated node prefixes.
        if hasattr(iconf, "triton") and hasattr(iconf.triton, "coalesce_tiling_analysis"):
            iconf.triton.coalesce_tiling_analysis = False
        # PyTorch 2.13 Inductor MixOrderReduction hits CantSplit on dynamic-shape
        # concatenated C transformer buckets when B*L >= 20,480 (e.g., mb=2048).
        if hasattr(iconf, "triton") and hasattr(iconf.triton, "mix_order_reduction"):
            iconf.triton.mix_order_reduction = False
        if os.environ.get("M2_FAST_CPP_WRAPPER", "0") == "1":
            iconf.cpp_wrapper = True
    except Exception:
        pass


def install_models_hook(cfg: M2FastConfig, mdl, tmdl, zp91c):
    """Called inside trainzp_m2 right after K, C, and zp91c are built (BEFORE torch.compile)."""
    from zp import m2 as ZM2
    from zp import mds as ZMDS

    from . import builder_fast, c_fast, k_fast

    if cfg.mds_fast_choose:
        install_fast_mds(ZMDS)
        if getattr(zp91c, "mds", None) is not None:
            m = zp91c.mds
            m._label_of_world_dev = m.label_of_world.to(m.dev)
            m._selected_label_dev = m.selected_label.to(m.dev)
            m._rep_dev = m.rep.to(m.dev)

    comp_on = os.environ.get("SC_COMPILE", "1") == "1"
    canon_on = comp_on and os.environ.get("SC_ZP_CANON", "0") == "1"

    if cfg.c_batched_sterm:
        c_fast.install_fast_sterm_and_closs(ZM2, compile_s_extra=bool(cfg.c_compile and comp_on))

    if tmdl is not None:
        if cfg.c_fast_support:
            c_fast.install_fast_open_support(tmdl)
        if (cfg.c_compile and comp_on) or cfg.c_nosync_checks or cfg.bf16_c_transformer:
            c_fast.install_fast_topo76(
                tmdl,
                compile_tr=bool(cfg.c_compile and comp_on),
                compile_nll=bool(cfg.c_compile_nll and cfg.c_compile and comp_on),
                mds_reuse_c=bool(cfg.mds_reuse_c_cache and cfg.c_compile_nll and cfg.c_compile and comp_on),
                nosync_checks=cfg.c_nosync_checks,
                use_bf16=cfg.bf16_c_transformer,
            )

    if cfg.k_fast_trunk:
        k_fast.install_fast_trunk90(
            mdl,
            compile_trunk=bool(cfg.k_compile_trunk and comp_on),
            use_bf16=cfg.bf16_k_trunk,
        )

    k_fast.install_clean_k_graphs(
        mdl,
        enable_c2f52=cfg.k_c2f52,
        clean_grid=cfg.k_clean_graphs,
        fast_terms61=cfg.k_fast_terms61,
        compile_terms61=bool(cfg.k_fast_terms61 and comp_on),
        cache_live65_chooser=cfg.k_cache_chooser_live65,
        compile_chooser=bool(cfg.k_compile_chooser and cfg.k_cache_chooser_live65 and comp_on),
        bf16_encoder=cfg.bf16_k_encoder,
        bf16_heads=cfg.bf16_k_heads,
    )

    if (cfg.single_canon_build and canon_on) or cfg.builder_workers > 1 or cfg.builder_lowprio:
        builder_fast.install_fast_builder(cfg, single_canon_override=bool(cfg.single_canon_build and canon_on))


def _replace_once(src: str, target: str, replacement: str, label: str) -> str:
    n = src.count(target)
    if n != 1:
        raise RuntimeError(f"m2_train_fast patch {label!r}: expected 1 match in trainzp_m2.py, found {n}")
    return src.replace(target, replacement, 1)


def patch_trainzp_m2_source(src: str, cfg: M2FastConfig) -> str:
    """Apply clean, verified, env-gated runtime patches to trainzp_m2.py source in memory."""
    if cfg.tier == "off" and not any(
        getattr(cfg, k)
        for k in (
            "c_fast_support",
            "c_batched_sterm",
            "c_compile",
            "c_compile_nll",
            "c_nosync_checks",
            "k_fast_trunk",
            "k_clean_graphs",
            "k_c2f52",
            "k_fast_terms61",
            "k_cache_chooser_live65",
            "k_compile_chooser",
            "single_canon_build",
            "mds_fast_choose",
            "mds_nograd_k",
            "mds_reuse_c_cache",
            "skip_unused_enc_payload",
            "throttle_struct_sig",
            "flatgrad_fast_norm",
            "ddp_overlap_k_sync",
            "bf16_k_trunk",
            "bf16_c_transformer",
            "bf16_k_encoder",
            "bf16_k_heads",
        )
    ) and cfg.builder_workers <= 1:
        return src

    # 1. Inject our hook right after C is built and before sync_grads / torch.compile!
    src = _replace_once(
        src,
        "    sync_grads = FlatGrad(params, world) if flatgrad else FS.GradSync(params, world)",
        """    from nutmeg.m2.fast.trainer_fast import FastFlatGrad as _FastFlatGrad_m2, install_models_hook as _install_m2_fast
    _install_m2_fast(_M2_FAST_CFG, mdl, tmdl, zp91c)
    if _M2_FAST_CFG.flatgrad_fast_norm or _M2_FAST_CFG.ddp_overlap_k_sync:
        _zmap_ps_m2 = list(zp91c.zmap.parameters()) if (zp91c is not None and getattr(zp91c, 'zmap', None) is not None) else []
        sync_grads = _FastFlatGrad_m2(params, world, zmap_params=_zmap_ps_m2) if flatgrad else FS.GradSync(params, world)
        if c_grads is not None:
            c_grads = _FastFlatGrad_m2(tparams, world)
    else:
        sync_grads = FlatGrad(params, world) if flatgrad else FS.GradSync(params, world)""",
        "install_models_and_flatgrad",
    )

    # 2. Skip unused enc_payload + open_identity when canon_m2 is present
    if cfg.skip_unused_enc_payload:
        src = _replace_once(
            src,
            """            if zp91c is not None:                                        # zp: payload for builder-process chunks
                enc = ZT.enc_payload(enc, bt, mdl, zp91c)
                enc = zp91c.open.open_identity(enc, bt) if zp91c.open is not None else enc   # zp: open-catalog remnant identity""",
            """            if zp91c is not None and canon_m2 is None and enc is not None:  # m2_fast: skip unused enc when canon_m2 is active
                enc = ZT.enc_payload(enc, bt, mdl, zp91c)
                enc = zp91c.open.open_identity(enc, bt) if zp91c.open is not None else enc""",
            "skip_unused_enc_payload",
        )

    # 3. Throttle per-step recursive SHA256 c62_class / struct_sig to every 50 steps (and steps 1..2)
    if cfg.throttle_struct_sig:
        src = _replace_once(
            src,
            """                if comp:                                                 # m2: c62 int / key / 0-1 classes seen (printed every 10)
                    c62s_m2.setdefault(ZM2.c62_class(geoK_), []).append(canon_upd_m2)
                    if ci_m2 == 0 and canon_upd_m2 % 10 == 0:
                        print(f"{tag} ZPC62 r{rank} {canon_upd_m2} " + json.dumps(dict(n_classes=len(c62s_m2),
                              classes=[dict(first_update=v_[0], n_updates=len(v_), cls=k_) for k_, v_ in c62s_m2.items()])), flush=True)
                if comp:                                                 # m2: a K input structure the warm-up did not compile
                    sk_m2 = ZM2.struct_sig(encK_, geoK_)[0]
                    if sk_m2 not in sigs_m2:
                        print(f"{tag} ZPSTRUCT_ALARM r{rank} {canon_upd_m2}: new K input structure {sk_m2}", flush=True)
                        sigs_m2.add(sk_m2)""",
            """                if comp and (canon_upd_m2 <= 2 or canon_upd_m2 % 50 == 0):  # m2_fast: throttled structure audit
                    c62s_m2.setdefault(ZM2.c62_class(geoK_), []).append(canon_upd_m2)
                    sk_m2 = ZM2.struct_sig(encK_, geoK_)[0]
                    if sk_m2 not in sigs_m2:
                        print(f"{tag} ZPSTRUCT_ALARM r{rank} {canon_upd_m2}: new K input structure {sk_m2}", flush=True)
                        sigs_m2.add(sk_m2)""",
            "throttle_struct_sig",
        )

    # 4. Async overlapped K FlatGrad all-reduce right after K backward (non-zmap slice, 100% race-free!)
    if cfg.ddp_overlap_k_sync:
        src = _replace_once(
            src,
            """            (tz.sum() / B).backward()
            if spike_m2 is not None:
                spike_m2.stop('k')""",
            """            (tz.sum() / B).backward()
            if spike_m2 is not None:
                spike_m2.stop('k')
            if ddp and flatgrad and ci_m2 == len(chunks) - 1 and not head62 and out_.get('aux59') is None and hasattr(sync_grads, 'start_async_k_only'):
                sync_grads.start_async_k_only()""",
            "ddp_overlap_k_sync",
        )

    # 5. MDS K no_grad + aux=0.0 option (avoids saving full 1024-row autograd graph AND skips unused aux65 pass & step-32 recompile!)
    if cfg.mds_nograd_k:
        src = _replace_once(
            src,
            """                            if E('SC_ZP_MDS_GRADMODE', 'enabled') == 'enabled':   # m2: the SAME compiled graph as training
                                with torch.enable_grad():
                                    _, o2_ = nll(encK_[:5] + (e5_,), geoK_, aux=aux)
                                o2_ = {k_: (v_.detach() if torch.is_tensor(v_) else v_) for k_, v_ in o2_.items()}
                            else:                                                # 'nograd': the 24 Nov behaviour (grad_mode variant)
                                _, o2_ = nll(encK_[:5] + (e5_,), geoK_, aux=aux)""",
            """                            if E('SC_ZP_MDS_GRADMODE', 'nograd') == 'enabled':   # m2_fast: default nograd + aux=0.0 for MDS K re-score
                                with torch.enable_grad():
                                    _, o2_ = nll(encK_[:5] + (e5_,), geoK_, aux=0.0)
                                o2_ = {k_: (v_.detach() if torch.is_tensor(v_) else v_) for k_, v_ in o2_.items()}
                            else:                                                # 'nograd' with aux=0.0 (o2_['nll59'] never uses aux)
                                _, o2_ = nll(encK_[:5] + (e5_,), geoK_, aux=0.0)""",
            "mds_nograd_k",
        )

    # 5b. MDS C tensor reuse: skip targets_from_rows, prefix_states, LB.masks, mode_masks, state_features
    if cfg.mds_reuse_c_cache:
        src = _replace_once(
            src,
            """                            rdev_ = ri_.to(dev)
                            sub_ = {k: v[rdev_] for k, v in bt.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == len(bt['zp_world'])}
                            sub_['zp_world'] = wj_.to(dev)
                            _, ti2_ = tmdl.nll_rows(ZT.c_rows(sub_))       # C's list term (tokens + mode per c_mode); no s term""",
            """                            rdev_ = ri_.to(dev)
                            if cst_m2.get('_mds_c_cache') is not None and '_m2_fast_mds_c' in tmdl.__dict__:
                                ti2_ = tmdl.__dict__['_m2_fast_mds_c'](cst_m2['_mds_c_cache'], rdev_, wj_.to(dev), bt)
                            else:
                                sub_ = {k: v[rdev_] for k, v in bt.items() if torch.is_tensor(v) and v.ndim and v.shape[0] == len(bt['zp_world'])}
                                sub_['zp_world'] = wj_.to(dev)
                                _, ti2_ = tmdl.nll_rows(ZT.c_rows(sub_))       # C's list term (tokens + mode per c_mode); no s term""",
            "mds_reuse_c_cache",
        )

    # 6. Single-tensor FlatGrad norm & scale for K and C (reusing g68_raw when SC_MCLIP=0!)
    if cfg.flatgrad_fast_norm:
        src = _replace_once(
            src,
            """        if clip_adapt > 0:                               # clip at k x the running median of the pre-clip gradient norm
            grads_ = [p_.grad for p_ in params if p_.grad is not None]
            gn = torch.nn.utils.get_total_norm(grads_, 2.0)
            clip_ring[clip_k % clip_win] = gn.float(); clip_k += 1
            clip_thr = clip_adapt * clip_ring[:min(clip_k, clip_win)].median()
            torch._foreach_mul_(grads_, torch.clamp(clip_thr / (gn + 1e-6), max=1.0))""",
            """        if clip_adapt > 0:                               # m2_fast: single-tensor flat norm & scale
            if flatgrad and not frz89 and not (router_hold > 0 and p < router_hold):
                gn = g68_raw if (g68 is not None and g68.mclip <= 0 and g68_raw is not None) else torch.linalg.vector_norm(sync_grads.flat)
                clip_ring[clip_k % clip_win] = gn.float(); clip_k += 1
                clip_thr = clip_adapt * clip_ring[:min(clip_k, clip_win)].median()
                sync_grads.flat.mul_(torch.clamp(clip_thr / (gn + 1e-6), max=1.0))
            else:
                grads_ = [p_.grad for p_ in params if p_.grad is not None]
                gn = torch.nn.utils.get_total_norm(grads_, 2.0)
                clip_ring[clip_k % clip_win] = gn.float(); clip_k += 1
                clip_thr = clip_adapt * clip_ring[:min(clip_k, clip_win)].median()
                torch._foreach_mul_(grads_, torch.clamp(clip_thr / (gn + 1e-6), max=1.0))""",
            "flatgrad_fast_norm_k",
        )
        src = _replace_once(
            src,
            """            tgn_ = torch.nn.utils.get_total_norm(tg_, 2.0)
            if g68 is not None:
                g68.push_t(tgn_)                         # Test 68: T's norm, its own row (T keeps its own clip)
            tfin_ = torch.isfinite(tgn_)
            if clip_adapt > 0:
                tring[tclip['k'] % len(tring)] = torch.where(tfin_, tgn_, torch.zeros_like(tgn_)).float(); tclip['k'] += 1
                tthr_ = clip_adapt * tring[:min(tclip['k'], len(tring))].median()
                sc_ = torch.clamp(tthr_ / (tgn_ + 1e-6), max=1.0)
            else:
                sc_ = torch.clamp(clip / (tgn_ + 1e-6), max=1.0)
            torch._foreach_mul_(tg_, torch.where(tfin_, sc_, torch.zeros_like(sc_)))""",
            """            tgn_ = torch.linalg.vector_norm(c_grads.flat) if c_grads is not None else torch.nn.utils.get_total_norm(tg_, 2.0)
            if g68 is not None:
                g68.push_t(tgn_)
            tfin_ = torch.isfinite(tgn_)
            if clip_adapt > 0:
                tring[tclip['k'] % len(tring)] = torch.where(tfin_, tgn_, torch.zeros_like(tgn_)).float(); tclip['k'] += 1
                tthr_ = clip_adapt * tring[:min(tclip['k'], len(tring))].median()
                sc_ = torch.clamp(tthr_ / (tgn_ + 1e-6), max=1.0)
            else:
                sc_ = torch.clamp(clip / (tgn_ + 1e-6), max=1.0)
            if c_grads is not None:
                c_grads.flat.mul_(torch.where(tfin_, sc_, torch.zeros_like(sc_)))
            else:
                torch._foreach_mul_(tg_, torch.where(tfin_, sc_, torch.zeros_like(sc_)))""",
            "flatgrad_fast_norm_c",
        )

    # 7. Skip val_warmup 72-chunk compilation when SC_ZP_WARMUP_VAL=0!
    # Look: in stock trainzp_m2.py, warmup on val chunks runs whenever comp is True unless skipped;
    # honor SC_ZP_WARMUP_VAL=0 explicitly when requested so benchmarks/restarts don't waste 5 min.
    val_warm_anchor = "    if comp and not head62 and E('SC_ZP_WARMUP', '1') == '1':"
    if val_warm_anchor in src:
        src = _replace_once(
            src,
            val_warm_anchor,
            "    if comp and not head62 and E('SC_ZP_WARMUP', '1') == '1' and E('SC_ZP_WARMUP_VAL', '1') == '1':",
            "honor_warmup_val_flag",
        )

    return src
