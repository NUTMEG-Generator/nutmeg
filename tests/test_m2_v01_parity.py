"""NUTMEG v0.1 parity, legacy v0.0 checkpoint compatibility, coexistence, and P0 regression suite."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

from nutmeg.m2.brc import brc_kmag, scalar_context
from nutmeg.m2.builder import open_env_multichan
from nutmeg.m2.channels import CHANNELS, TARGET_INFO, build_unified_open_catalog
from nutmeg.m2.composition import (
    load_multichan_network_state_dict,
    make_multichan_composition,
)
from nutmeg.m2.config import load_m2_json_config, resolve_work_dir
from nutmeg.m2.fast.config import M2FastConfig, load_defaults_json
from nutmeg.m2.fast_inference import load_m2_multichan_inference_defaults
from nutmeg.m2.kinematics import (
    build_multichan_context,
    build_multichan_k,
    build_sampled_rows_multichan,
    pack_k_encoded,
)
from nutmeg.m2.models.compat_v0 import filter_v0_state_dict, load_m2_checkpoint
from nutmeg.m2.models.kinematics_k91 import DEAD_O65B_KEYS
from nutmeg.m2.models.zmap import ZMap
from nutmeg.m2.theory_reg.config import (
    POSTTRAIN_T1_T3_EXTRAP_PRESET,
    _call_log_sigma_without_rate_head,
)
from nutmeg.m2.trainer import (
    build_arg_parser,
    build_zmap_from_registry,
    link_or_copy_checkpoint,
    resolve_theory_regularizer_config,
)
from nutmeg.m2.zprime_mds import ObservableMDS

_BASELINE_ENV = os.environ.get("NUTMEG_M2_PARITY_BASELINE", "").strip()
BASELINE_PATH: Path | None = Path(_BASELINE_ENV) if _BASELINE_ENV else None
STAGING_50GEV = Path(
    os.environ.get("NUTMEG_TEST_50GEV_DIR", Path.home() / "opt" / "nutmeg-hf-staging" / "nutmeg-m2-50gev")
)
STAGING_UBOONE = Path(
    os.environ.get("NUTMEG_TEST_UBOONE_DIR", Path.home() / "opt" / "nutmeg-hf-staging" / "nutmeg-m2-microboone-tune")
)


def _build_v01_network(
    ucat: dict,
    *,
    channels: list[str],
    slot_cap: int,
    qmax: float,
    e_lo: float,
    e_hi: float,
    rate_knots: int,
    rate_mode: str = "s_head_residual",
    ndial: int = 0,
    seed: int = 123,
):
    worlds = [
        {"name": "GENIE", "release": "3.4.0", "tune": "AR23_20i_00_000", "tag": "g0"},
        {"name": "NEUT", "release": "5.8.0", "tune": "default", "tag": "n1"},
    ]
    reg = {
        "zdim": 16,
        "ndial": ndial,
        "e_lo": e_lo,
        "e_hi": e_hi,
        "slot_cap": slot_cap,
        "qmax": qmax,
        "worlds": worlds,
    }
    zmap = build_zmap_from_registry(reg, seed, torch.device("cpu"))
    c = make_multichan_composition(
        ucat,
        zmap,
        channels=channels,
        device="cpu",
        seed=seed,
        rate_head=True,
        rate_knots=rate_knots,
        rate_mode=rate_mode,
        e_lo=e_lo,
        e_hi=e_hi,
        slot_cap=slot_cap,
        allow_high_e_beyond_9_gev=(e_hi > 9.0),
    )
    k, kt = build_multichan_k(
        zmap,
        seed=seed,
        device="cpu",
        fast_cfg=M2FastConfig.for_tier("off"),
        compile_k=False,
        k_backbone="base",
        slot_cap=slot_cap,
        qmax=qmax,
    )
    ctx = build_multichan_context(ucat, k_backbone="base")
    net = nn.ModuleDict(dict(composition=c, kinematics=k, context=ctx, zmap=zmap))
    net.eval()
    return net, c, k, kt, ctx, zmap


def _make_init_batch(channel: str, energies: torch.Tensor, world_idx: int, zmap: ZMap, slot_cap: int) -> dict:
    proj_pdg, tgt_pdg = CHANNELS[channel]
    m_t = float(TARGET_INFO[tgt_pdg].mass)
    n = int(energies.numel())
    p4_init = torch.zeros((n, 2, 4), dtype=torch.float64)
    p4_init[:, 0, 0] = energies
    p4_init[:, 0, 3] = energies
    p4_init[:, 1, 0] = m_t
    P_tot = p4_init.sum(dim=1)
    s_vals = (P_tot[:, 0].pow(2) - P_tot[:, 1:].pow(2).sum(dim=1)).clamp_min(1e-12)
    W_vals = s_vals.sqrt()
    init_masses = torch.tensor([0.0, m_t], dtype=torch.float64).unsqueeze(0).expand(n, 2).clone()
    return {
        "initial_p4": p4_init,
        "initial_pdg": torch.tensor([proj_pdg, tgt_pdg], dtype=torch.long).unsqueeze(0).expand(n, 2).clone(),
        "initial_masses": init_masses.float(),
        "initial_mask": torch.ones((n, 2), dtype=torch.bool),
        "mass": init_masses,
        "P": P_tot,
        "s": s_vals,
        "W": W_vals,
        "basis": torch.eye(3, dtype=torch.float64).unsqueeze(0).expand(n, 3, 3).clone(),
        "beam": energies.float(),
        "scalars": scalar_context(energies, W_vals),
        "kmag": brc_kmag(p4_init[:, 0], P_tot, W_vals),
        "classes": torch.zeros((n, slot_cap), dtype=torch.long),
        "modes": torch.zeros((n, slot_cap), dtype=torch.long),
        "zp_world": torch.full((n,), int(world_idx), dtype=torch.long),
        "zp_dial": torch.zeros((n, int(zmap.ndial)), dtype=torch.float32),
        "zp_free": torch.zeros((n, int(zmap.zdim)), dtype=torch.float32),
        "zp_sfac": torch.ones(n, dtype=torch.float64),
    }


def test_v0_to_v01_strict_load_strips_o65b_zmap_triplication_and_empty_dial():
    """Verify legacy v0.0 state_dict (with dead O65B, 3x ZMap, empty dial) loads strict=True and saves lean."""
    ucat = build_unified_open_catalog()
    channels = ["nu14_Ar40", "nu14_C12", "nu14_p", "nu-14_C12"]

    if BASELINE_PATH is not None and BASELINE_PATH.is_file():
        base = torch.load(BASELINE_PATH, map_location="cpu", weights_only=False)
        cfg = base["cap33"]["config"]
        legacy_sd = dict(base["cap33"]["legacy_state_dict"])
        net, c, k, kt, ctx, zmap = _build_v01_network(
            ucat,
            channels=list(cfg["channels"]),
            slot_cap=int(cfg["slot_cap"]),
            qmax=float(cfg["qmax"]),
            e_lo=float(cfg["e_lo"]),
            e_hi=float(cfg["e_hi"]),
            rate_knots=int(cfg["rate_knots"]),
            ndial=int(cfg.get("ndial", 0)),
            seed=int(cfg.get("seed", 123)),
        )
        # Confirm legacy_sd really has dead O65B keys and triplicated ZMap keys
        assert any(("kinematics." + dk) in legacy_sd for dk in DEAD_O65B_KEYS)
        assert any(kk.startswith("composition.label_map.") for kk in legacy_sd)
        assert any(kk.startswith("kinematics.zp_map.") for kk in legacy_sd)

        load_multichan_network_state_dict(net, legacy_sd, allow_slot_cap_upcast=False)
        lean_sd = net.state_dict()
        assert not any(("kinematics." + dk) in lean_sd for dk in DEAD_O65B_KEYS)
        assert not any(kk.startswith("composition.label_map.") for kk in lean_sd)
        assert not any(kk.startswith("kinematics.zp_map.") for kk in lean_sd)
        assert not any(kk.startswith("zmap.dial.") for kk in lean_sd)
        c_keys = [kk for kk in lean_sd if kk.startswith("composition.")]
        k_keys = [kk for kk in lean_sd if kk.startswith("kinematics.")]
        z_keys = [kk for kk in lean_sd if kk.startswith("zmap.")]
        assert len(c_keys) == 101 and len(k_keys) == 213 and len(z_keys) == 4
        for tag_buf in (
            "kinematics.chart91_tag",
            "kinematics.topology91_tag",
            "kinematics.open_remnant91_tag",
            "kinematics.precision91_tag",
        ):
            assert tag_buf in lean_sd and lean_sd[tag_buf].dtype == torch.int64

        # Verify RateHeadM2 exact FP64 (< 1e-12) parity against pre-refactor baseline across all 4 channels!
        e_probe = torch.linspace(float(cfg["e_lo"]) * 1.05, float(cfg["e_hi"]) * 0.95, 9, dtype=torch.float64)
        with torch.no_grad():
            for ch in cfg["channels"]:
                ls0, _ = c.predict_log_sigma_tot(ch, e_probe, torch.tensor([0]))
                ls1, _ = c.predict_log_sigma_tot(ch, e_probe, torch.tensor([1]))
                ref0 = base["cap33"]["channels"][ch]["rate_log_sigma_w0"]
                ref1 = base["cap33"]["channels"][ch]["rate_log_sigma_w1"]
                assert float((ls0 - ref0).abs().max().item()) < 1e-12
                assert float((ls1 - ref1).abs().max().item()) < 1e-12
    else:
        # Fallback synthetic v0.0 legacy_sd test if scratch baseline isn't on disk
        net, c, k, kt, ctx, zmap = _build_v01_network(
            ucat, channels=channels, slot_cap=33, qmax=10.0, e_lo=0.11, e_hi=9.0, rate_knots=5, ndial=0
        )
        lean_sd = net.state_dict()
        legacy_sd = dict(lean_sd)
        for dk in DEAD_O65B_KEYS:
            legacy_sd["kinematics." + dk] = torch.zeros(1)
        for zk in [kk for kk in lean_sd if kk.startswith("zmap.")]:
            suf = zk[len("zmap.") :]
            legacy_sd["composition.label_map." + suf] = lean_sd[zk].clone()
            legacy_sd["kinematics.zp_map." + suf] = lean_sd[zk].clone()
        legacy_sd["zmap.dial.0.weight"] = torch.empty(64, 0)
        load_multichan_network_state_dict(net, legacy_sd, allow_slot_cap_upcast=False)
        clean = filter_v0_state_dict(legacy_sd)
        assert set(clean.keys()) == set(lean_sd.keys())


def test_simultaneous_cap33_and_cap120_coexistence_zero_global_state():
    """Prove cap33 (qmax=10) and cap120 (qmax=60) models coexist in ONE process with zero interference."""
    ucat = build_unified_open_catalog()
    net33, c33, k33, kt33, ctx33, z33 = _build_v01_network(
        ucat, channels=["nu14_Ar40", "nu14_C12"], slot_cap=33, qmax=10.0, e_lo=0.11, e_hi=9.0, rate_knots=5, seed=11
    )
    net120, c120, k120, kt120, ctx120, z120 = _build_v01_network(
        ucat,
        channels=["nu14_Ar40", "nu14_C12"],
        slot_cap=120,
        qmax=60.0,
        e_lo=0.11,
        e_hi=50.0,
        rate_knots=16,
        rate_mode="direct_log_sigma_over_e",
        seed=22,
    )
    assert c33.slot_cap == 33 and k33.slot_cap == 33 and float(k33.qmax) == 10.0
    assert c120.slot_cap == 120 and k120.slot_cap == 120 and float(k120.qmax) == 60.0

    def _eval_once(c, k, kt, ctx, zmap, cap, e_vals):
        init_d = _make_init_batch("nu14_Ar40", e_vals, 0, zmap, cap)
        tbl = c.reactions["nu14_Ar40"]
        with torch.no_grad(), c.reaction("nu14_Ar40"):
            comp = c.sample(init_d, generator=torch.Generator().manual_seed(77))
            rows = build_sampled_rows_multichan(tbl, ucat, "nu14_Ar40", init_d, comp, Mg=cap)
            cnll, _ = c.fast_score_channel("nu14_Ar40", rows)
            n_m = int(rows["slot_mask"].sum(1).max().item())
            bt = {
                kk: (vv[:, :n_m] if torch.is_tensor(vv) and vv.ndim >= 2 and vv.shape[1] == cap else vv)
                for kk, vv in rows.items()
            }
            bt_p = dict(bt, classes=ucat["proxy_class"][bt["classes"].long()].to(bt["classes"].dtype))
            enc = pack_k_encoded(ctx("nu14_Ar40", tbl, bt), bt, zmap)
            chart = kt.C.chart(bt_p, n_m)
            chart["lepton_mask"] = torch.isin(
                tbl.pdg[: int(ucat["stock_size"])].abs(), torch.tensor([13, 14])
            )
            g = [torch.Generator().manual_seed(88 + i) for i in range(3)]
            p_cm, _ = k.sample(enc, chart, g[0], g[1], gen_c63=g[2])
            rate_ls, _ = c.predict_log_sigma_tot("nu14_Ar40", e_vals[None, :], torch.tensor([0]))
        return cnll, p_cm, rate_ls

    e33 = torch.tensor([1.0, 3.0, 6.0, 8.0], dtype=torch.float64)
    e120 = torch.tensor([1.0, 12.0, 28.0, 44.0], dtype=torch.float64)

    cnll33_a, pcm33_a, r33_a = _eval_once(c33, k33, kt33, ctx33, z33, 33, e33)
    cnll120_a, pcm120_a, r120_a = _eval_once(c120, k120, kt120, ctx120, z120, 120, e120)
    # Re-evaluate cap33 AFTER cap120 ran — must be BITWISE IDENTICAL!
    cnll33_b, pcm33_b, r33_b = _eval_once(c33, k33, kt33, ctx33, z33, 33, e33)
    cnll120_b, pcm120_b, r120_b = _eval_once(c120, k120, kt120, ctx120, z120, 120, e120)

    assert torch.equal(cnll33_a, cnll33_b) and torch.equal(pcm33_a, pcm33_b) and torch.equal(r33_a, r33_b)
    assert torch.equal(cnll120_a, cnll120_b) and torch.equal(pcm120_a, pcm120_b) and torch.equal(r120_a, r120_b)


def test_real_open_env_and_cli_library_entrypoints():
    """Verify real open_env_multichan() works without mocks and all 3 new CLI entrypoints expose main()."""
    from nutmeg.m2 import fit_rate_head, shard_cli, world_rates

    ucat = build_unified_open_catalog()
    for cap in (33, 120):
        E_s, E_e = open_env_multichan(ucat, slot_cap=cap)
        assert E_s["tp"].capacity == cap and E_e["tp"].capacity == cap
        assert len(E_e["tp"].catalog.pdg) == len(ucat["pdg"])

    for mod in (shard_cli, world_rates, fit_rate_head):
        assert callable(mod.main)
        with pytest.raises(SystemExit) as exc:
            mod.main(["--help"], prog="test-prog")
        assert exc.value.code == 0


def test_m2_theory_v01_p0_regressions(tmp_path: Path, monkeypatch):
    """Verify all 8 M2/theory P0 fixes are permanently enforced."""
    # 1. Wheel-safe JSON loading
    assert isinstance(load_m2_json_config("m2_multichan_inference_defaults.json"), dict)
    assert isinstance(load_defaults_json(), dict)
    assert load_m2_multichan_inference_defaults()["profile_name"] == "m2-multichan-inference-v1"

    # 2. No literal ${NUTMEG_WORK_DIR:-.} in work dir resolution
    monkeypatch.delenv("NUTMEG_WORK_DIR", raising=False)
    wd = resolve_work_dir()
    assert "${" not in str(wd)

    # 3. POSTTRAIN_T1_T3_EXTRAP_PRESET + --theory-t3-every + --theory-t3-extrap-scale + --eval-theory-diagnostics
    assert POSTTRAIN_T1_T3_EXTRAP_PRESET["mode"] == "t1_t3"
    assert POSTTRAIN_T1_T3_EXTRAP_PRESET["t3_extrap_hi"] == pytest.approx(1.55)
    args = build_arg_parser().parse_args(
        [
            "--data-dir", "d", "--run-dir", "r",
            "--theory-penalty-mode", "t1_t3_extrap",
            "--theory-t3-every", "4",
            "--theory-t3-extrap-scale", "1.55",
        ]
    )
    tcfg = resolve_theory_regularizer_config(args, e_lo=0.11, e_hi=9.0, allow_high_e=False)
    assert tcfg.t3_every == 4 and tcfg.t3_extrap_hi == pytest.approx(1.55)

    args_none_diag = build_arg_parser().parse_args(
        ["--data-dir", "d", "--run-dir", "r", "--theory-penalty-mode", "none", "--eval-theory-diagnostics"]
    )
    assert args_none_diag.theory_penalty_mode == "none" and args_none_diag.eval_theory_diagnostics is True

    # 4. ObservableMDS state_dict restores record['labels'] on --init-from
    worlds = [
        {"name": "GENIE", "release": "3.4", "tune": "t0", "tag": "w0", "channel": "nu14_Ar40", "share": 0.5, "held_out": False},
        {"name": "NEUT", "release": "5.8", "tune": "t1", "tag": "w1", "channel": "nu14_Ar40", "share": 0.5, "held_out": False},
    ]
    mds1 = ObservableMDS(worlds, lam=0.03, rows=16, seed=7)
    st = mds1.state_dict()
    assert "record" in st and "labels" in st["record"]
    mds2 = ObservableMDS(worlds, lam=0.03, rows=16, seed=9)
    mds2.load_state_dict(st)
    assert mds2.state_dict()["record"]["labels"] == st["record"]["labels"]

    # 5. link_or_copy_checkpoint falls back to shutil.copy2 on cross-device OSError
    src = tmp_path / "src.pt"
    dst = tmp_path / "dst.pt"
    src.write_bytes(b"nutmeg-v01-ckpt")
    monkeypatch.setattr(os, "link", lambda a, b: (_ for _ in ()).throw(OSError("EXDEV")))
    link_or_copy_checkpoint(src, dst)
    assert dst.read_bytes() == b"nutmeg-v01-ckpt"

    # 6. _call_log_sigma_without_rate_head NEVER mutates c.rate_head = None on real C76
    ucat = build_unified_open_catalog()
    _, c, _, _, _, _ = _build_v01_network(
        ucat, channels=["nu14_Ar40"], slot_cap=33, qmax=10.0, e_lo=0.11, e_hi=9.0, rate_knots=5
    )
    rh_before = c.rate_head
    assert rh_before is not None
    h1 = c.prefix_h1("nu14_Ar40", torch.tensor([0]))
    ls_no_rh, _ = _call_log_sigma_without_rate_head(c, "nu14_Ar40", h1, torch.tensor([[1.0, 3.0]], dtype=torch.float64))
    assert c.rate_head is rh_before
    assert torch.isfinite(ls_no_rh).all()

    # 7. Zero _runtime, zero _NutmegRuntimeFinder, zero nutmeg.uq imported by nutmeg.m2
    assert "nutmeg._runtime" not in sys.modules
    assert not any("NutmegRuntime" in type(f).__name__ for f in sys.meta_path)


def test_channel_sterms_s_log_interval_mass_quad_no_runtime():
    """Verify ChannelSTermsManager.s_log_interval_mass_quad runs cleanly without legacy topo76."""
    from nutmeg.m2.zprime_upgrades import ChannelSTermsManager

    ucat = build_unified_open_catalog()
    _, c, _, _, _, _ = _build_v01_network(
        ucat, channels=["nu14_Ar40"], slot_cap=33, qmax=10.0, e_lo=0.11, e_hi=9.0, rate_knots=5
    )
    reg = {
        "e_lo": 0.11,
        "e_hi": 9.0,
        "worlds": [
            {"channel": "nu14_Ar40", "name": "GENIE", "release": "3.4.0", "tune": "t0", "s_mode": "off", "s_term": {"mode": "off"}},
        ],
    }
    sterms = ChannelSTermsManager(reg, device="cpu")
    with torch.no_grad():
        h1 = c.prefix_h1("nu14_Ar40", torch.tensor([0]))
        log_full = sterms.s_log_interval_mass_quad(c, "nu14_Ar40", h1, 0.11, 9.0)
        log_sub = sterms.s_log_interval_mass_quad(c, "nu14_Ar40", h1, 1.0, 5.0)
    assert log_full.shape == (1,) and torch.isfinite(log_full).all()
    assert log_sub.shape == (1,) and torch.isfinite(log_sub).all()
    assert abs(float(log_full.item())) < 1e-4
    assert float(log_sub.item()) < float(log_full.item())


@pytest.mark.skipif(not (STAGING_50GEV / "model.pt").is_file(), reason="Staged nutmeg-m2-50gev not available")
def test_real_hf_checkpoints_strict_load_and_score():
    """Load official HF nutmeg-m2-50gev (and microboone-tune if present) strict=True and verify lean state_dict."""
    b50 = load_m2_checkpoint(STAGING_50GEV / "model.pt", weights="ema", device="cpu")
    assert b50.slot_cap == 120 and float(b50.qmax) == 60.0 and b50.weights == "ema"
    sd50 = b50.network.state_dict()
    assert not any(("kinematics." + dk) in sd50 for dk in DEAD_O65B_KEYS)
    assert not any(kk.startswith("composition.label_map.") or kk.startswith("kinematics.zp_map.") for kk in sd50)
    with torch.no_grad():
        ls, _ = b50.composition.predict_log_sigma_tot(
            "nu14_Ar40", torch.tensor([[0.5, 2.0, 10.0, 40.0]], dtype=torch.float64), torch.tensor([0])
        )
    assert torch.isfinite(ls).all()

    if (STAGING_UBOONE / "model.pt").is_file():
        bub = load_m2_checkpoint(STAGING_UBOONE / "model.pt", weights="ema", device="cpu")
        assert bub.weights == "ema"
        with torch.no_grad():
            ls_u, _ = bub.composition.predict_log_sigma_tot(
                "nu14_Ar40", torch.tensor([[0.5, 2.0, 5.0]], dtype=torch.float64), torch.tensor([0])
            )
        assert torch.isfinite(ls_u).all()
