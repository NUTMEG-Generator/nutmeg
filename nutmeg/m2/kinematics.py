"""Multi-target, multi-projectile K91 stack (MultiKinematicsContext + K91 + observable-only K NLL).

Replaces the frozen nu_mu-Ar40 V12 encoder with Codex's trainable MultiKinematicsContext
generalized across all (projectile, target) reactions, installs M2_FAST_TIER=exact K91
speedups, fixes en50._LEP for all 4 neutrino flavors + e-, and provides exact observable-only
K NLL extraction (stripping unobservable last-split remnant-mass terms for MDS D_ij).
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from .channels import CHANNELS, compute_closure_rank, lepton_family_codes
from .qmax import (
    DEFAULT_QMAX,
    install_k_qmax,
    patch_k_model_qmax_heads,
    validate_qmax,
    verify_k_model_qmax,
)
from .slot_cap import (
    DEFAULT_SLOT_CAP,
    install_k_data_slot_cap,
    install_k_model_slot_cap,
    patch_fastsc_stream,
    validate_slot_cap,
)

K_BACKBONE_SPECS: dict[str, dict[str, int]] = {
    "base": dict(
        ctx_width=128,
        ctx_heads=4,
        ctx_layers=2,
        trunk_dim=256,
        trunk_layers=4,
        trunk_heads=8,
        trunk_ff_mult=4,
        z_hidden=0,
    ),
    "large": dict(
        ctx_width=256,
        ctx_heads=8,
        ctx_layers=3,
        trunk_dim=512,
        trunk_layers=6,
        trunk_heads=8,
        trunk_ff_mult=4,
        z_hidden=128,
    ),
}


class _RMSNorm(nn.Module):
    def __init__(self, d: int, gain: float = 1.0, eps: float = 1e-6, learn: bool = True):
        super().__init__()
        self.eps = float(eps)
        if learn:
            self.weight = nn.Parameter(torch.full((d,), float(gain)))
        else:
            self.register_buffer("weight", torch.full((d,), float(gain)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class FiLMBlock90(nn.Module):
    """Pre-norm causal transformer block (Block90) with per-layer zero-init z' AdaLN/FiLM."""

    def __init__(self, d: int, heads: int, ff: int):
        super().__init__()
        assert d % heads == 0
        self.h, self.dh = int(heads), d // int(heads)
        self.n1 = _RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.qn = _RMSNorm(self.dh)
        self.kn = _RMSNorm(self.dh)
        self.o = nn.Linear(d, d, bias=False)
        self.n2 = _RMSNorm(d)
        self.f1 = nn.Linear(d, ff)
        self.f2 = nn.Linear(ff, d)
        with torch.no_grad():
            self.o.weight.zero_()
            self.f2.weight.zero_()
            self.f2.bias.zero_()

    def forward(
        self,
        h: torch.Tensor,
        allow: torch.Tensor | None,
        film_blk: torch.Tensor,
        kv: tuple[torch.Tensor, torch.Tensor] | None = None,
    ):
        """h [B, T, d]; film_blk [B, 4, d] = (s1, b1, s2, b2); allow [B, 1, T, K] or None."""
        s1 = film_blk[:, 0:1, :]
        b1 = film_blk[:, 1:2, :]
        s2 = film_blk[:, 2:3, :]
        b2 = film_blk[:, 3:4, :]

        nx = self.n1(h) * (1.0 + s1) + b1
        B, T, d = nx.shape
        q, k, v = self.qkv(nx).view(B, T, 3, self.h, self.dh).unbind(2)
        q = self.qn(q).transpose(1, 2)
        k = self.kn(k).transpose(1, 2)
        v = v.transpose(1, 2)
        if kv is not None:
            k = torch.cat((kv[0], k), 2)
            v = torch.cat((kv[1], v), 2)
        if allow is None:
            a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        else:
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=allow)
        h = h + self.o(a.transpose(1, 2).reshape(B, T, d))
        ny = self.n2(h) * (1.0 + s2) + b2
        h = h + self.f2(F.gelu(self.f1(ny)))
        return h, (k, v)


class TargetedLargeTrunk90(nn.Module):
    """Drop-in replacement for CausalTrunk90 with wider/deeper trunk + per-block z' FiLM.

    Keeps the exact `hidden_size` output interface (256) expected by all ~20 K91 density
    heads while scaling internal trunk width (512), depth (6), context memory width (256),
    and injecting the 16D generator embedding z' via zero-initialized FiLM at every layer.
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        *,
        d_trunk: int = 512,
        s_cols: tuple[int, int],
        s_width: int,
        mem_width: int = 256,
        n_mem: int = 3,
        layers: int = 6,
        heads: int = 8,
        ff_mult: int = 4,
        zdim: int = 16,
        z_hidden: int = 128,
        out_gain: float = 0.35,
        learn_gain: bool = True,
    ):
        super().__init__()
        d = int(d_trunk)
        h_out = int(hidden_size)
        self.input_size = int(input_size)
        self.hidden_size = h_out
        self.d_trunk = d
        self.num_layers = int(layers)
        self.zdim = int(zdim)
        self.batch_first, self.bidirectional = True, False
        self.s_cols = (int(s_cols[0]), int(s_cols[1]))
        assert self.s_cols[1] - self.s_cols[0] == int(s_width) and self.s_cols[1] <= self.input_size
        self.n_mem = int(n_mem)

        self.in_proj = nn.Linear(self.input_size, d)
        self.s_proj = nn.Linear(int(s_width), d)
        self.mem_proj = nn.Linear(int(mem_width), d)
        self.type_emb = nn.Embedding(2 + self.n_mem, d)
        with torch.no_grad():
            self.type_emb.weight.mul_(0.02)

        self.z_mlp = nn.Sequential(
            nn.Linear(self.zdim, int(z_hidden)),
            nn.GELU(),
            nn.Linear(int(z_hidden), int(z_hidden)),
            nn.GELU(),
        )
        self.z_film = nn.Linear(int(z_hidden), self.num_layers * 4 * d)
        with torch.no_grad():
            self.z_film.weight.zero_()
            self.z_film.bias.zero_()

        self.blocks = nn.ModuleList(FiLMBlock90(d, heads, int(ff_mult) * d) for _ in range(self.num_layers))
        self.out_norm_in = _RMSNorm(d)
        self.out_proj = nn.Linear(d, h_out, bias=False)
        self.out_norm = _RMSNorm(h_out, gain=out_gain, learn=bool(learn_gain))
        # Active z' tensor [B, zdim] populated by ZScalar hook on every K.encoder call
        self.__dict__["_active_z"] = None
        self.cfg = dict(
            version="k90-targeted-large-v1",
            input_size=self.input_size,
            hidden=h_out,
            d_trunk=d,
            layers=self.num_layers,
            heads=int(heads),
            ff_mult=int(ff_mult),
            s_cols=list(self.s_cols),
            mem_width=int(mem_width),
            n_mem=self.n_mem,
            zdim=self.zdim,
            z_hidden=int(z_hidden),
            out_gain=float(out_gain),
            learn_gain=bool(learn_gain),
        )

    def _compute_film(self, B: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
        z = self.__dict__.get("_active_z")
        if z is None or z.shape[0] != B:
            z = torch.zeros(B, self.zdim, device=device, dtype=dtype)
        else:
            z = z.to(device=device, dtype=dtype)
        return self.z_film(self.z_mlp(z)).view(B, self.num_layers, 4, self.d_trunk)

    def prefix(self, x0: torch.Tensor, mem: torch.Tensor | None, mem_mask: torch.Tensor | None):
        B = x0.shape[0]
        dev = x0.device
        s = x0[:, self.s_cols[0] : self.s_cols[1]]
        toks = [self.s_proj(s)[:, None] + self.type_emb.weight[1]]
        ok = [torch.ones(B, 1, dtype=torch.bool, device=dev)]
        if mem is not None:
            K = mem.shape[1]
            assert K <= self.n_mem, (K, self.n_mem)
            toks.append(self.mem_proj(mem.to(x0.dtype)) + self.type_emb.weight[2 : 2 + K][None])
            ok.append(torch.ones(B, K, dtype=torch.bool, device=dev) if mem_mask is None else mem_mask.bool())
        return torch.cat(toks, 1), torch.cat(ok, 1)

    def slots(self, x: torch.Tensor) -> torch.Tensor:
        return self.in_proj(x) + self.type_emb.weight[0]

    def project_out(self, h: torch.Tensor) -> torch.Tensor:
        return self.out_norm(self.out_proj(self.out_norm_in(h)))

    @torch.compiler.disable
    def forward(self, x: torch.Tensor, hx=None, mem=None, mem_mask=None):
        assert x.dim() == 3, "batch_first [B, T, D_in]"
        B, T, _ = x.shape
        if hx is None:
            film = self._compute_film(B, x.dtype, x.device)
            pre, pok = self.prefix(x[:, 0], mem, mem_mask)
            P = pre.shape[1]
            h = torch.cat((pre, self.slots(x)), 1)
            L = P + T
            i = torch.arange(L, device=x.device)
            causal = (i[None, :] <= i[:, None]) & ((i[:, None] >= P) | (i[None, :] < P))
            keyok = torch.cat((pok, torch.ones(B, T, dtype=torch.bool, device=x.device)), 1)
            allow = (causal[None] & keyok[:, None, :])[:, None]
            cache = [] if T == 1 else None
            for li, blk in enumerate(self.blocks):
                h, kv = blk(h, allow, film[:, li])
                if cache is not None:
                    cache.append(kv)
            g = self.project_out(h[:, P:])
            return g, (None if cache is None else dict(kv=cache, keyok=keyok, P=P, n=T, film=film))
        assert T == 1, "cached steps take one slot"
        film = hx["film"]
        keyok = torch.cat((hx["keyok"], torch.ones(B, 1, dtype=torch.bool, device=x.device)), 1)
        allow = keyok[:, None, None, :]
        h = self.slots(x)
        new = []
        for li, (blk, kv) in enumerate(zip(self.blocks, hx["kv"])):
            h, kv2 = blk(h, allow, film[:, li], kv=kv)
            new.append(kv2)
        return self.project_out(h), dict(kv=new, keyok=keyok, P=hx["P"], n=hx["n"] + 1, film=film)


class MultiKinematicsContext(nn.Module):
    """Trainable initial-state and slot-identity encoder for K91 across all reactions."""

    def __init__(
        self,
        unified_catalog: dict,
        width: int = 128,
        heads: int = 4,
        layers: int = 2,
    ):
        super().__init__()
        vocab = int(len(unified_catalog["pdg"]))
        self.width = int(width)
        self.identity = nn.Embedding(vocab, width)
        self.roles = nn.Embedding(3, width)
        self.initial_features = nn.Linear(6, width)
        self.slot_support = nn.Linear(2, width)
        layer = nn.TransformerEncoderLayer(
            width,
            heads,
            4 * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.initial_encoder = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.device_checks = False

    def forward(self, channel: str, tables, rows: dict):
        expected = torch.tensor(CHANNELS[channel], device=rows["initial_pdg"].device, dtype=rows["initial_pdg"].dtype)
        matches = (rows["initial_pdg"] == expected[None, :]).all()
        if self.device_checks and rows["initial_pdg"].is_cuda:
            torch._assert_async(matches, f"{channel} initial_pdg does not match reaction channel")
        elif not bool(matches):
            raise ValueError(f"{channel} initial_pdg does not match reaction channel")

        p4 = rows["initial_p4"].float()
        masses = rows["initial_masses"].float()
        mask = rows["initial_mask"].bool()
        features = torch.cat(
            (
                p4[..., :1].clamp_min(1e-6).log(),
                torch.asinh(p4[..., 1:]),
                masses[..., None],
                mask.float()[..., None],
            ),
            dim=-1,
        )
        initial_classes = tables.initial_classes[None].expand(len(p4), -1)
        role_ids = torch.arange(2, device=p4.device)[None]
        initial = self.identity(initial_classes) + self.roles(role_ids) + self.initial_features(features)
        memory = self.initial_encoder(initial)

        slot_mask = rows["slot_mask"].bool()
        classes = rows["classes"].long().masked_fill(~slot_mask, 0)
        support = torch.stack(
            (
                rows["fixed_mass"].float().clamp_min(0).log1p(),
                rows["variable"].float(),
            ),
            dim=-1,
        )
        identity = (self.identity(classes) + self.roles.weight[2] + self.slot_support(support)).masked_fill(
            ~slot_mask[..., None], 0.0
        )
        return (
            identity,
            rows["modes"].long(),
            slot_mask,
            memory,
            mask,
            rows["scalars"].float(),
        )


def build_multichan_context(unified_catalog: dict, k_backbone: str = "base") -> MultiKinematicsContext:
    """Build MultiKinematicsContext matched to k_backbone ('base' or 'large')."""
    if k_backbone not in K_BACKBONE_SPECS:
        raise ValueError(f"Unknown k_backbone={k_backbone!r}; expected one of {sorted(K_BACKBONE_SPECS)}")
    spec = K_BACKBONE_SPECS[k_backbone]
    return MultiKinematicsContext(
        unified_catalog,
        width=spec["ctx_width"],
        heads=spec["ctx_heads"],
        layers=spec["ctx_layers"],
    )


def set_lepton_chart(unified_catalog: dict, channel: str, device: str | torch.device = "cpu"):
    """Set en50._LEP for the channel's exact lepton family ((11,12) vs (13,14))."""
    import en50

    proj, _ = CHANNELS[channel]
    codes = lepton_family_codes(proj)
    stock_size = int(unified_catalog["stock_size"])
    pdg = unified_catalog["pdg"][:stock_size].abs()
    dev = torch.device(device)
    en50._LEP[str(dev)] = torch.isin(pdg, torch.tensor(codes, dtype=pdg.dtype)).to(dev)


def k_geometry_multichan(
    trainer,
    unified_catalog: dict,
    channel: str,
    rows: dict,
    parse_code: int,
    *,
    parsed_proxy: dict | None = None,
):
    """Build CPU K91 geometry for one homogeneous channel microbatch."""
    import bld63
    import bld65

    mb = int(rows["slot_mask"].sum(1).max())
    set_lepton_chart(unified_catalog, channel, "cpu")
    physical = rows["classes"].long()
    proxy = unified_catalog["proxy_class"][physical].to(rows["classes"].dtype)
    proxy_rows = bld65.with_parse(dict(rows, classes=proxy), parse_code) if parsed_proxy is None else parsed_proxy
    proxy_rows, _ = bld63.reorder_rows(proxy_rows)
    geometry = trainer.GF.geometry(
        proxy_rows,
        mb,
        trainer.C.rule_of("O65B"),
        trainer.C.switch_of("O65B"),
    )
    out = dict(proxy_rows, classes=physical.gather(1, proxy_rows["o63_perm"]))
    for key in bld63.SLOT_KEYS:
        if key in out:
            out[key] = out[key][:, :mb]
    return out, geometry


def _standalone_cache_dir() -> Path:
    base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "nutmeg"
    try:
        base.mkdir(parents=True, exist_ok=True)
        return base
    except OSError:
        fb = Path(tempfile.gettempdir()) / "nutmeg_cache"
        fb.mkdir(parents=True, exist_ok=True)
        return fb


def ensure_m2_standalone_env() -> None:
    """Populate default standalone ``SC_*`` runtime environment variables and cache files when unset."""
    ref_dir = Path(__file__).resolve().parent / "reference"
    cache_dir = _standalone_cache_dir()
    lb67_cache = str(cache_dir / "nutmeg_lb67_tables_v2.pt")
    defaults = {
        "SC_SIG61": str(ref_dir / "SIG65.json"),
        "SC_VOC62": str(ref_dir / "VOC65.json"),
        "SC_TOPO76": "1",
        "SC_K90": "1",
        "SC_CHART91": "1",
        "SC_AZ91": "vm",
        "SC_PRECISION91": "9",
        "SC_EXACT_TOPOLOGY91": "1",
        "SC_OPEN_REMNANT91": "1",
        "SC_CHOOSER91": "0",
        "SC_K88_PARTS": "none",
        "SC_CONFIG": "O65B",
        "SC_LIVE65": "1",
        "SC_XSCLS62": "1",
        "SC_CH62": "0",
        "SC_NO_CLUSTER": "1",
        "SC_NO_TR": "1",
        "SC_CH_HIDDEN": "512",
        "SC_AUX_HEADS": "0",
        "SC_AUX_FLOOR": "0",
        "SC_TRUNK_W": "2",
        "SC_HEAD_W": "2",
        "SC_TOPO67": "1",
        "SC_TOPO67_D": "256",
        "SC_RMS70": "1",
        "SC_TANH70": "1",
        "SC_DMAX70": "300",
        "SC_AUX_COS70": "1",
        "SC_TRAIN_PARTNER_WIDTH91": "broad_clip_v1",
        "SC_GLOBAL_LOSS91": "1",
        "SC_REUSE_CHART91": "1",
        "SC_C_BUCKET91": "1",
        "SC_C_SERIAL_PREFIX91": "1",
        "SC_C_FLATGRAD91": "1",
        "LB67_CACHE": lb67_cache,
        "M2_TWO_LEVEL_CACHE_DIR": str(cache_dir),
    }
    for key, val in defaults.items():
        os.environ.setdefault(key, val)

    # Materialize catalog_cache.pt from vendored stock_open_catalog_v1.json if legacy path is absent
    stock_cat_json = ref_dir / "stock_open_catalog_v1.json"
    if stock_cat_json.is_file():
        import bld61
        import lb65

        cat_pt = cache_dir / "nutmeg_stock_open_catalog_v1.pt"
        if not cat_pt.is_file():
            raw = json.loads(stock_cat_json.read_text(encoding="utf-8"))
            tmp_pt = cat_pt.with_suffix(f".pt.tmp{os.getpid()}")
            torch.save(
                {
                    "pdg": torch.tensor(raw["pdg"], dtype=torch.long),
                    "reference_mass": torch.tensor(raw["reference_mass"], dtype=torch.float64),
                },
                tmp_pt,
            )
            os.replace(tmp_pt, cat_pt)
        os.environ.setdefault("SC_CATALOG61", str(cat_pt))
        for mod in (lb65, bld61):
            if not os.path.exists(getattr(mod, "CATALOG", "")):
                mod.CATALOG = str(cat_pt)
        for mod_name in ("lb67", "bld63"):
            if mod_name in sys.modules:
                mod = sys.modules[mod_name]
                if not os.path.exists(getattr(mod, "CATALOG", "")):
                    mod.CATALOG = str(cat_pt)
                if mod_name == "lb67" and not os.path.exists(getattr(mod, "CACHE", "")):
                    mod.CACHE = os.environ["LB67_CACHE"]

    # Provide t29.load_v3() options fallback when legacy stage_a_selected_v3.pt is absent (warm=False only)
    import t29

    if not Path(t29.V3).is_file():
        _v3_options = {
            "components": 64,
            "width": 64,
            "hidden": 512,
            "gru": 128,
            "encoder_layers": 1,
            "K": 64,
            "loc": (2.9557791136709564, 2.845755939552883),
            "scale": (2.493754982902718, 4.0768896749774415),
        }
        t29.load_v3 = lambda: {"options": dict(_v3_options)}


def build_multichan_k(
    label_map: nn.Module,
    seed: int,
    device: str | torch.device,
    *,
    fast_cfg=None,
    compile_k: bool = True,
    k_backbone: str = "base",
    slot_cap: int = DEFAULT_SLOT_CAP,
    qmax: float = DEFAULT_QMAX,
):
    """Build K91 + ZScalar + optional TargetedLargeTrunk90 + slot_cap (33/64/120) + qmax + M2_FAST_TIER=exact."""
    ensure_m2_standalone_env()
    import cfg62
    import cfg63
    import cfg65
    import pret52
    import stab70
    import trainzp_m2 as trainer
    from zp import install
    from zp.gfchain import install_wrappers

    try:
        from nutmeg.m2.fast import k_fast
        from nutmeg.m2.fast.config import M2FastConfig
    except ImportError:
        from nutmeg.m2.fast import k_fast
        from nutmeg.m2.fast.config import M2FastConfig

    cap = validate_slot_cap(slot_cap)
    qmax_val = validate_qmax(qmax)
    if k_backbone not in K_BACKBONE_SPECS:
        raise ValueError(f"Unknown k_backbone={k_backbone!r}; expected one of {sorted(K_BACKBONE_SPECS)}")
    spec = K_BACKBONE_SPECS[k_backbone]

    dev = torch.device(device)
    cfg = fast_cfg if fast_cfg is not None else M2FastConfig.for_tier("exact")

    pret52.install(trainer.C)
    pret52.install_idx(trainer.C)
    cfg62.install(trainer.C)
    cfg63.install(trainer.C)
    cfg65.install(trainer.C)
    install_k_qmax(qmax_val)
    install_k_data_slot_cap(cap)
    patch_fastsc_stream(trainer.FS, cap)

    # Build at cap=33 first (identical RNG stream across 33/64/120), then zero-pad step & encoder.rank to slot_cap.
    shape = SimpleNamespace(
        generator=SimpleNamespace(context_width=int(spec["ctx_width"]), capacity=DEFAULT_SLOT_CAP),
        catalog=SimpleNamespace(mode_value=torch.empty(1, 2)),
    )
    model, loaded = trainer.build_model(shape, width=2, depth=2, seed=seed, warm=False)
    if loaded or not hasattr(model, "chart91_tag"):
        raise ValueError("Expected fresh scratch K91 model")
    patch_k_model_qmax_heads(model, qmax_val)
    verify_k_model_qmax(model, qmax_val)
    cfg62.attach_species(model, dev)
    stab70.install(
        model,
        dict(rms=True, tanh=True, dmax=300.0, wd=0.1, wd_mods="role59,xin59,xs_head", aux_cos=True),
    )
    install.install_k(model, label_map, seed=71000 + int(seed))

    if k_backbone == "large":
        old_gru = model.gru
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(73000 + int(seed))
            new_gru = TargetedLargeTrunk90(
                input_size=int(old_gru.input_size),
                hidden_size=int(old_gru.hidden_size),
                d_trunk=int(spec["trunk_dim"]),
                s_cols=tuple(old_gru.s_cols),
                s_width=int(old_gru.s_cols[1] - old_gru.s_cols[0]),
                mem_width=int(spec["ctx_width"]),
                n_mem=int(old_gru.n_mem),
                layers=int(spec["trunk_layers"]),
                heads=int(spec["trunk_heads"]),
                ff_mult=int(spec["trunk_ff_mult"]),
                zdim=int(label_map.zdim),
                z_hidden=int(spec["z_hidden"]),
            )
        model.gru = new_gru
        model._k_backbone = "large"
    else:
        model._k_backbone = "base"

    model.to(dev)
    install_k_model_slot_cap(model, cap)
    install_wrappers(trainer.FS, trainer.GF, trainer.C, "O65B")

    # Apply Tier-1 exact K speedups (FastCausalTrunk90 + clean K graphs + C2F52 + compiled terms61/chooser).
    comp_on = bool(compile_k and dev.type == "cuda")
    if cfg.k_fast_trunk:
        k_fast.install_fast_trunk90(
            model,
            compile_trunk=bool(cfg.k_compile_trunk and comp_on),
            use_bf16=cfg.bf16_k_trunk,
        )
    k_fast.install_clean_k_graphs(
        model,
        enable_c2f52=cfg.k_c2f52,
        clean_grid=cfg.k_clean_graphs,
        fast_terms61=cfg.k_fast_terms61,
        compile_terms61=bool(cfg.k_fast_terms61 and comp_on),
        cache_live65_chooser=cfg.k_cache_chooser_live65,
        compile_chooser=bool(cfg.k_compile_chooser and cfg.k_cache_chooser_live65 and comp_on),
        bf16_encoder=cfg.bf16_k_encoder,
        bf16_heads=cfg.bf16_k_heads,
    )

    if comp_on and os.environ.get("M2_FAST_K_COMPILE_NLL51", "0") == "1":
        import pret31

        # Pre-warm geofast33's constant Fourier cache before compiling _nll51 (matches stock trainzp_m2.py).
        for dt_ in (torch.float32, torch.float64):
            pret31.fourier(torch.zeros(1, device=dev, dtype=dt_))
        if hasattr(model, "_nll51"):
            model.__dict__["_nll51c"] = torch.compile(model._nll51, dynamic=True)
        if getattr(model, "aux_heads", False) and getattr(model, "aux_mode", "") == "gate":
            import aux65

            aux65.ensure_gate(type(model))
            model.__dict__["_nll65gc"] = torch.compile(model._nll65g, dynamic=True)
    else:
        # Lightweight multi-channel K sub-module compiles (zero cross-channel recompile explosion):
        #  - C2FHead.log_prob_xi guarded by xi.numel() > 1 (avoids PyTorch 2.11/2.13 P=1 CPU-scalar Triton bug)
        #  - BRCEncoder (model.encoder) compiled dynamically across all 18 channels
        if comp_on and os.environ.get("M2_FAST_K_COMPILE_C2F", "0") == "1":
            from types import MethodType

            for attr in ("xi_head", "xs_head", "q_head"):
                h = getattr(model, attr, None)
                if h is not None and hasattr(h, "log_prob_xi"):
                    orig_lp = h.log_prob_xi
                    comp_lp = torch.compile(orig_lp, dynamic=True)

                    def _make_c2f_wrap(o, cp):
                        def _wrapped(self_h, g, xi, xlo, xhi):
                            if xi.numel() > 1 and xi.is_cuda and g.is_cuda and not model.__dict__.get("_val59", False):
                                lo_d = xlo.to(xi.device) if torch.is_tensor(xlo) and xlo.device != xi.device else xlo
                                hi_d = xhi.to(xi.device) if torch.is_tensor(xhi) and xhi.device != xi.device else xhi
                                return cp(g, xi, lo_d, hi_d)
                            return o(g, xi, xlo, xhi)

                        return _wrapped

                    h.log_prob_xi = MethodType(_make_c2f_wrap(orig_lp, comp_lp), h)
        if comp_on and os.environ.get("M2_FAST_K_COMPILE_ENC", "0") == "1" and hasattr(model, "encoder"):
            orig_enc = model.encoder.forward
            comp_enc = torch.compile(orig_enc, dynamic=True)

            def _enc_wrap(*a, **kw):
                if model.__dict__.get("_val59", False):
                    return orig_enc(*a, **kw)
                return comp_enc(*a, **kw)

            model.encoder.forward = _enc_wrap

    # For TargetedLargeTrunk90: eagerly extract z' from enc[5] OUTSIDE any compiled encoder graph
    # and stash it on model.gru._active_z [B, zdim] (with grad!) before invoking model.encoder.
    if k_backbone == "large" and hasattr(model, "encoder"):
        inner_enc_fwd = model.encoder.forward
        n0_scalar = int(model.encoder.scalar[0].in_features)

        @torch.compiler.disable
        def _enc_with_trunk_z(*a, **kw):
            scalars = None
            if len(a) >= 6:
                scalars = a[5]
            elif len(a) == 1 and isinstance(a[0], (tuple, list)) and len(a[0]) >= 6:
                scalars = a[0][5]
            elif "scalars" in kw:
                scalars = kw["scalars"]
            if torch.is_tensor(scalars) and scalars.shape[-1] > n0_scalar:
                model.gru.__dict__["_active_z"] = install.z_of_payload(label_map, scalars[..., n0_scalar:].float())
            else:
                model.gru.__dict__["_active_z"] = None
            return inner_enc_fwd(*a, **kw)

        model.encoder.forward = _enc_with_trunk_z

    if dev.type == "cuda":
        from .fast_inference import install_fast_m2_k_sample

        install_fast_m2_k_sample(dev)

    return model, trainer


@contextmanager
def k_compile_policy(model, eager: bool):
    """Temporarily disable compiled K graphs (e.g. for validation or tail fragments)."""
    saved = {}
    if eager:
        for name in ("_nll51c", "_nll65gc"):
            if name in model.__dict__:
                saved[name] = model.__dict__.pop(name)
        prev_val = model.__dict__.get("_val59", False)
        model.__dict__["_val59"] = True
    try:
        yield
    finally:
        if eager:
            model.__dict__.update(saved)
            model.__dict__["_val59"] = prev_val


def pack_k_encoded(encoded: tuple, rows: dict, label_map: nn.Module) -> tuple:
    """Append zp payload (zp_world, zp_dial, zp_free) onto encoded[5] for ZScalar."""
    from zp import install

    dev = encoded[5].device
    payload = install.pack(rows, label_map).to(device=dev, dtype=encoded[5].dtype)
    return encoded[:5] + (torch.cat((encoded[5], payload), dim=1),)


@torch.no_grad()
def k_remnant_mass_logp(model, out: dict, geo: dict, physical_rows: dict, nuc_table: torch.Tensor) -> torch.Tensor:
    """Compute exact detached log-density lxi_rem of the unobservable remnant-mass coordinate.

    In BRC sequential splits, the dependent endpoint slot is slot dep = n - 1 (last active
    split j = n - 2). When that dependent slot is a variable-mass continuum nuclear remnant,
    its invariant-mass coordinate density lxi[r, j] carries the unobservable nuclear-excitation
    mass model difference (11-14 nats between GENIE ground-state lines and NEUT/NuWro/GiBUU
    continua). Returning lxi_rem lets ObservableMDS compute:
        k_obs_nll = k_nll59 + lxi_rem   (since nll = -logp, adding +lxi cancels -lxi)
    leaving 100% of observable lepton + hadron kinematics intact!

    On ground-state remnants (variable=False), complete breakup (null residual), or free
    nucleon targets, returns 0.0 identically.
    """
    k_nll = out["nll59"] if "nll59" in out else -out["lp_split"].sum(1)
    B = len(k_nll)
    dev = k_nll.device
    out_lxi = torch.zeros(B, dtype=torch.float64, device=dev)

    slot_mask = physical_rows["slot_mask"].bool().to(dev)
    n_slots = slot_mask.sum(1)
    dep = (n_slots - 1).clamp_min(0)
    j_last = (n_slots - 2).clamp_min(0)
    ar = torch.arange(B, device=dev)

    cls_dep = physical_rows["classes"].long().to(dev)[ar, dep]
    var_dep = physical_rows["variable"].bool().to(dev)[ar, dep]
    nuc_dev = nuc_table.to(dev)
    is_var_rem = (n_slots >= 2) & var_dep & nuc_dev[cls_dep]
    if not bool(is_var_rem.any()):
        return out_lxi

    if "lxi" not in out:
        return out_lxi

    zpres_last = geo["zpres"][ar, j_last].bool() if "zpres" in geo else torch.ones(B, dtype=torch.bool, device=dev)
    ok_last = geo["split_ok"][ar, j_last].bool() if "split_ok" in geo else torch.ones(B, dtype=torch.bool, device=dev)
    active = is_var_rem & zpres_last & ok_last
    if not bool(active.any()):
        return out_lxi

    # Read exact lxi[r, j_last] directly from pret31.PRET.nll's output dict (avoids re-running
    # heads and eliminates any C2F vs MoL dispatch mismatch).
    lxi_last = out["lxi"][ar, j_last].detach().double()
    return torch.where(active & torch.isfinite(lxi_last), lxi_last, out_lxi)


@torch.no_grad()
def k_observable_nll(model, out: dict, geo: dict, physical_rows: dict, nuc_table: torch.Tensor) -> torch.Tensor:
    """Observable-only K NLL (strips unobservable variable-remnant mass coordinate log-density)."""
    k_nll = (out["nll59"] if "nll59" in out else -out["lp_split"].sum(1)).detach().double()
    lxi_rem = k_remnant_mass_logp(model, out, geo, physical_rows, nuc_table)
    return k_nll + lxi_rem


def _closure_rank_table(ucat_or_tables, device: torch.device) -> torch.Tensor:
    """Resolve (or compute) the closure-rank lookup tensor on ``device``."""
    if isinstance(ucat_or_tables, dict):
        if "closure_rank" in ucat_or_tables and torch.is_tensor(ucat_or_tables["closure_rank"]):
            return ucat_or_tables["closure_rank"].to(device=device, dtype=torch.long)
        rank = compute_closure_rank(ucat_or_tables["pdg"], ucat_or_tables["ref"], ucat_or_tables["nuc"])
        ucat_or_tables["closure_rank"] = rank
        return rank.to(device=device, dtype=torch.long)
    rank = getattr(ucat_or_tables, "_closure_rank", None)
    if rank is None:
        rank = compute_closure_rank(ucat_or_tables.pdg, ucat_or_tables.ref, ucat_or_tables.nuc)
        ucat_or_tables._closure_rank = rank
    return rank.to(device=device, dtype=torch.long)


def canonicalize_closure_slot(
    classes: torch.Tensor,
    slot_mask: torch.Tensor,
    ucat_or_tables,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Place the training-canonical closure particle in slot ``n - 1`` for every active row.

    Matches ``full_event_cm_targets.pack_complete_topology`` / ``canonical_order`` bit-for-bit:
    the active slot maximizing ``(is_nuclear_remnant, reference_mass, pdg)`` (ties broken by first
    occurrence) is moved to the last active slot ``n - 1``, while the relative order of the
    remaining active slots ``0 .. n - 2`` and all inactive padding slots ``>= n`` is preserved.

    This is an exact identity no-op when a nuclear remnant is already in slot ``n - 1``, and
    prevents high-cid light particles such as ``nu_mubar`` (PDG=-14, cid=272) or ``nu_e``
    (PDG=12, cid=2258) from landing in K91's fixed closure slot on free-nucleon or complete
    nuclear breakup events.
    """
    dev = classes.device
    sm = slot_mask.to(device=dev, dtype=torch.bool)
    B, M = classes.shape
    if B == 0 or M == 0:
        return classes.clone(), torch.arange(M, device=dev).unsqueeze(0).expand(B, M).clone()

    rank_tbl = _closure_rank_table(ucat_or_tables, dev)
    cls_safe = torch.where(sm, classes.long().clamp_min(0), torch.zeros_like(classes, dtype=torch.long))
    ranks = rank_tbl[cls_safe].masked_fill(~sm, -1)

    n = sm.long().sum(dim=1)
    has_active = n > 0
    last = (n - 1).clamp_min(0)
    dep = ranks.argmax(dim=1)  # first occurrence of max (is_nuc, ref_mass, pdg)

    j = torch.arange(M, device=dev, dtype=torch.long)[None, :].expand(B, M)
    dep_col = dep[:, None]
    last_col = last[:, None]
    perm = torch.where(
        (j >= dep_col) & (j < last_col),
        (j + 1).clamp_max(M - 1),
        torch.where(j == last_col, dep_col, j),
    )
    perm = torch.where(has_active[:, None], perm, j)
    out = cls_safe.gather(1, perm)
    out = torch.where(sm, out, torch.zeros_like(out))
    return out.to(classes.dtype), perm


def assert_canonical_closure_slot(
    classes: torch.Tensor,
    slot_mask: torch.Tensor,
    ucat_or_tables,
    *,
    context: str = "",
) -> None:
    """Guardrail verifying that every active row places its maximal closure-rank particle at slot n - 1."""
    dev = classes.device
    sm = slot_mask.to(device=dev, dtype=torch.bool)
    B, M = classes.shape
    if B == 0 or M == 0:
        return
    n = sm.long().sum(dim=1)
    has_active = n > 0
    if not bool(has_active.any()):
        return
    rank_tbl = _closure_rank_table(ucat_or_tables, dev)
    cls_safe = torch.where(sm, classes.long().clamp_min(0), torch.zeros_like(classes, dtype=torch.long))
    ranks = rank_tbl[cls_safe].masked_fill(~sm, -1)
    max_rank = ranks.amax(dim=1)
    ar = torch.arange(B, device=dev)
    last = (n - 1).clamp_min(0)
    last_rank = ranks[ar, last]
    bad = has_active & (last_rank < max_rank)
    if bool(bad.any()):
        bi = int(bad.nonzero()[0].item())
        pdg_tbl = ucat_or_tables["pdg"] if isinstance(ucat_or_tables, dict) else ucat_or_tables.pdg
        last_cid = int(cls_safe[bi, last[bi]].item())
        best_pos = int(ranks[bi].argmax().item())
        best_cid = int(cls_safe[bi, best_pos].item())
        prefix = f"[{context}] " if context else ""
        raise ValueError(
            f"{prefix}Non-canonical closure slot at row {bi}: "
            f"slot n-1 has cid={last_cid} (pdg={int(pdg_tbl[last_cid])}, rank={int(last_rank[bi])}) "
            f"but active slot {best_pos} has cid={best_cid} (pdg={int(pdg_tbl[best_cid])}, rank={int(max_rank[bi])}). "
            "Call canonicalize_closure_slot() before feeding sampled rosters to K91."
        )


def build_sampled_rows_multichan(
    tbl,
    ucat: dict,
    channel: str,
    before_rows: dict[str, torch.Tensor],
    top_out: dict[str, torch.Tensor],
    Mg: int | None = None,
) -> dict[str, torch.Tensor]:
    """Rebuild physical K91-input rows dict from C.sample output for any channel (nuclear or free nucleon).

    Idempotently strips trailing null residual slots on complete nuclear breakup, enforces the exact
    training-canonical closure slot ``n - 1`` via ``canonicalize_closure_slot()``, and verifies the
    invariant before returning.
    """
    proj, _ = CHANNELS[channel]
    dev = before_rows["W"].device
    Mg_eff = int(getattr(tbl, "slot_cap", DEFAULT_SLOT_CAP)) if Mg is None else int(Mg)
    cls = top_out["classes"].to(dev).long()
    n = top_out["n"].to(dev).long().clone()
    mode = top_out["mode"].to(dev).long()

    B = int(len(n))
    # Idempotently drop trailing null residual slot (cls == 0) on complete nuclear breakup
    # (works identically whether top_out came from canonicalized SharedC76Multi.sample or raw topo76.sample).
    if not tbl.free and tbl.allow_null_residual and B > 0:
        has_pos = n > 0
        last_pos = (n - 1).clamp_min(0).clamp_max(cls.shape[1] - 1)
        ar_b = torch.arange(B, device=dev)
        is_null = has_pos & (cls[ar_b, last_pos] == 0)
        n = torch.where(is_null, (n - 1).clamp_min(0), n)

    ar = torch.arange(Mg_eff, device=dev)[None]
    sm = ar < n[:, None]
    clc = torch.zeros(B, Mg_eff, dtype=torch.long, device=dev)
    w_in = min(Mg_eff, cls.shape[1])
    clc[:, :w_in] = cls[:, :w_in].clamp_min(0)
    clc = torch.where(sm, clc, torch.zeros_like(clc))

    # Enforce training-canonical closure particle in slot n - 1 (exact match to build_targets).
    clc, _ = canonicalize_closure_slot(clc, sm, ucat)
    assert_canonical_closure_slot(clc, sm, ucat, context=f"build_sampled_rows_multichan({channel})")

    remm = sm & (ar == (n - 1).clamp_min(0)[:, None])
    has_nuc_rem = (~torch.tensor(tbl.free, device=dev)) & (ucat["nuc"].to(dev)[clc])
    var = remm & has_nuc_rem & (mode == 1)[:, None]

    ref = ucat["ref"].to(dev)[clc]
    E = tbl.energy(before_rows["W"].double().to(tbl.dev)).to(dev)
    cont_fl = tbl.continuum_floor(clc.to(tbl.dev), E[:, None].to(tbl.dev)).to(dev)
    lower = torch.where(var, cont_fl, ref)

    r = {k: v for k, v in before_rows.items()}
    r["slot_mask"] = sm
    r["classes"] = clc.to(before_rows["classes"].dtype)
    r["modes"] = torch.where(var, 1, 0).to(before_rows["modes"].dtype)
    r["variable"] = var
    r["fixed_mass64"] = torch.where(sm, lower, torch.zeros_like(lower))
    r["fixed_mass"] = r["fixed_mass64"].float()
    r["mass_lower"] = r["fixed_mass64"].clone()
    r["reference"] = torch.where(sm, ref, torch.zeros_like(ref))

    pdg = ucat["pdg"].to(dev)[clc]
    lep_codes = torch.tensor(lepton_family_codes(proj), device=dev, dtype=pdg.dtype)
    fam = torch.isin(pdg.abs(), lep_codes) & sm & ~remm
    has_lep = fam.any(1)
    first_lep = torch.where(fam, ar.expand(B, -1), torch.full_like(clc, Mg_eff)).amin(1)
    r["lep_slot"] = torch.where(has_lep, first_lep, torch.zeros_like(first_lep)).to(
        before_rows["lep_slot"].dtype if "lep_slot" in before_rows else torch.long
    )
    r["lep_ok"] = has_lep
    r["p_true"] = before_rows["p"] if "p" in before_rows else torch.zeros(B, Mg_eff, 4, device=dev)
    r["p"] = torch.zeros(B, Mg_eff, 4, dtype=r["p_true"].dtype, device=dev)
    if "lead" in before_rows:
        r["lead"] = torch.zeros_like(before_rows["lead"])
    for k_drop in ("g61_top", "g61_sub"):
        if k_drop in r:
            r[k_drop] = torch.zeros_like(r[k_drop])
    return r


def draws_to_rows_multichan(original: dict, draws: dict, tables) -> dict:
    """Convert C composition draws into K91 input rows for any target (Ar40, C12, O16, p, n)."""
    n = draws["n"].clone()
    cls_in = draws["classes"].long()
    B, M = cls_in.shape
    if not getattr(tables, "free", False) and getattr(tables, "allow_null_residual", False) and B > 0:
        has_pos = n > 0
        last_pos = (n - 1).clamp_min(0).clamp_max(M - 1)
        ar_b = torch.arange(B, device=n.device)
        is_null = has_pos & (cls_in[ar_b, last_pos] == 0)
        n = torch.where(is_null, (n - 1).clamp_min(0), n)
    positions = torch.arange(M, device=n.device)[None, :]
    mask = positions < n[:, None]
    cls = cls_in.masked_fill(~mask, 0).clamp_min(0)
    cls, _ = canonicalize_closure_slot(cls, mask, tables)
    assert_canonical_closure_slot(cls, mask, tables, context="draws_to_rows_multichan")
    remm = mask & (positions == (n - 1).clamp_min(0)[:, None])
    variable = remm & tables.nuc[cls] & draws["mode"].bool()[:, None]
    ref = tables.ref[cls]
    energy = original["initial_p4"][:, 0, 0].double()
    low = tables.continuum_floor(cls, energy[:, None])
    fixed = torch.where(variable, low, ref).masked_fill(~mask, 0.0)
    return dict(
        original,
        classes=cls,
        modes=variable.long(),
        slot_mask=mask,
        variable=variable,
        fixed_mass=fixed.float(),
        fixed_mass64=fixed,
        mass_lower=fixed,
        reference=ref,
    )
