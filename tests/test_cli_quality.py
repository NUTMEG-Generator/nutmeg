"""Comprehensive pre-release CLI quality, consistency, and UX regression suite."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import pytest

from nutmeg.cli.main import _COMMAND_REGISTRY

VENV_BIN = Path(sys.executable).parent
ALL_COMMANDS: tuple[str, ...] = tuple(cmd for cmd, _, _ in _COMMAND_REGISTRY)


def _run_cli(args: list[str], *, cwd: Path | None = None, env_overrides: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    if env_overrides:
        env.update(env_overrides)
    return subprocess.run(
        args,
        cwd=str(cwd) if cwd is not None else None,
        env=env,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_bare_nutmeg_and_module_entrypoints_match_help():
    bin_nutmeg = str(VENV_BIN / "nutmeg")
    ref = _run_cli([bin_nutmeg, "--no-banner", "--help"])
    assert ref.returncode == 0
    assert ref.stderr == ""
    assert "Available commands" in ref.stdout
    for cmd in ALL_COMMANDS:
        assert cmd in ref.stdout

    for invocation in (
        [bin_nutmeg, "--no-banner"],
        [bin_nutmeg, "--no-banner", "help"],
        [sys.executable, "-m", "nutmeg", "--no-banner"],
        [sys.executable, "-m", "nutmeg", "--no-banner", "--help"],
        [sys.executable, "-m", "nutmeg.cli.main", "--no-banner"],
        [sys.executable, "-m", "nutmeg.cli.main", "--no-banner", "--help"],
    ):
        proc = _run_cli(invocation)
        assert proc.returncode == 0, f"Failed for {invocation}: stderr={proc.stderr}"
        assert proc.stdout == ref.stdout, f"Output mismatch for {invocation}"
        assert proc.stderr == "", f"Unexpected stderr for {invocation}: {proc.stderr}"


def test_top_level_version_flags():
    bin_nutmeg = str(VENV_BIN / "nutmeg")
    for flag in ("--version", "-V"):
        proc = _run_cli([bin_nutmeg, flag])
        assert proc.returncode == 0
        assert proc.stdout.strip().startswith("NUTMEG ")
        assert proc.stderr == ""


@pytest.mark.parametrize("cmd", ALL_COMMANDS)
def test_unified_help_is_clean_and_banner_free(cmd: str):
    bin_nutmeg = str(VENV_BIN / "nutmeg")
    proc = _run_cli([bin_nutmeg, cmd, "--help"])
    assert proc.returncode == 0, f"{cmd} --help failed: {proc.stderr}"
    assert proc.stderr == "", f"Banner leaked to stderr on `{cmd} --help`: {proc.stderr!r}"
    assert f"usage: nutmeg {cmd}" in proc.stdout
    # Also ensure `nutmeg help <cmd>` matches `nutmeg <cmd> --help`
    via_help = _run_cli([bin_nutmeg, "help", cmd])
    assert via_help.returncode == 0
    assert via_help.stdout == proc.stdout
    assert via_help.stderr == ""


@pytest.mark.parametrize("cmd", ALL_COMMANDS)
def test_standalone_help_and_version_are_clean(cmd: str):
    standalone = VENV_BIN / f"nutmeg-{cmd}"
    assert standalone.is_file(), f"Missing standalone console script {standalone}"

    help_proc = _run_cli([str(standalone), "--help"])
    assert help_proc.returncode == 0, f"nutmeg-{cmd} --help failed: {help_proc.stderr}"
    assert help_proc.stderr == "", f"Banner leaked to stderr on `nutmeg-{cmd} --help`: {help_proc.stderr!r}"
    assert f"usage: nutmeg-{cmd}" in help_proc.stdout

    ver_proc = _run_cli([str(standalone), "--version"])
    assert ver_proc.returncode == 0, f"nutmeg-{cmd} --version failed: {ver_proc.stderr}"
    assert ver_proc.stdout.strip().startswith("NUTMEG ")
    assert ver_proc.stderr == ""


@pytest.mark.slow
def test_global_banner_flags_before_and_after_subcommand():
    bin_nutmeg = str(VENV_BIN / "nutmeg")

    # --no-banner accepted both before and after subcommand
    before = _run_cli([bin_nutmeg, "--no-banner", "info"])
    after = _run_cli([bin_nutmeg, "info", "--no-banner"])
    assert before.returncode == 0 and after.returncode == 0
    assert before.stderr == "" and after.stderr == ""
    assert before.stdout == after.stdout

    # --banner plain emits single-line plain banner on stderr when not --help/--json
    plain_before = _run_cli([bin_nutmeg, "--banner", "plain", "info"])
    plain_after = _run_cli([bin_nutmeg, "info", "--banner=plain"])
    assert plain_before.returncode == 0 and plain_after.returncode == 0
    assert "NUTMEG " in plain_before.stderr
    assert plain_before.stderr == plain_after.stderr

    # Invalid or missing --banner fails cleanly with exit 2
    bad = _run_cli([bin_nutmeg, "--banner", "bogus", "info"])
    assert bad.returncode == 2
    assert "invalid choice" in bad.stderr

    missing = _run_cli([bin_nutmeg, "--banner"])
    assert missing.returncode == 2
    assert "expected one argument" in missing.stderr


@pytest.mark.parametrize(
    "cmd_args",
    [
        ["info", "--json"],
        ["models", "--offline", "--json"],
        ["adapt", "list-releases", "--json"],
        ["adapt", "demo", "--json"],
    ],
)
def test_json_commands_emit_clean_stdout_and_empty_stderr(cmd_args: list[str]):
    bin_nutmeg = str(VENV_BIN / "nutmeg")
    # Run WITHOUT --no-banner to prove JSON mode suppresses the banner automatically!
    proc = _run_cli([bin_nutmeg, *cmd_args])
    assert proc.returncode == 0, f"{cmd_args} failed: {proc.stderr}"
    assert proc.stderr == "", f"Banner/noise leaked on JSON output for {cmd_args}: {proc.stderr!r}"
    parsed = json.loads(proc.stdout)
    assert isinstance(parsed, (dict, list))


def test_standalone_config_dump_and_log_handle_args_and_errors(tmp_path: Path):
    cfg = tmp_path / "sample.yaml"
    cfg.write_text("lr: 0.001\nbatch: 64\n", encoding="utf-8")

    p_cfg = _run_cli([str(VENV_BIN / "nutmeg-config-dump"), "--no-banner", "--color", "never", str(cfg)])
    assert p_cfg.returncode == 0, p_cfg.stderr
    assert "lr: 0.001" in p_cfg.stdout

    csv_path = tmp_path / "training_log.csv"
    csv_path.write_text("step,epoch,train/total_nll\n10,1,1.234\n", encoding="utf-8")
    p_log = _run_cli([str(VENV_BIN / "nutmeg-log"), "--no-banner", str(csv_path)])
    assert p_log.returncode == 0, p_log.stderr
    assert "1.234" in p_log.stdout

    # Bare `nutmeg log` without artifacts/ must fail gracefully without a Python traceback
    p_missing = _run_cli([str(VENV_BIN / "nutmeg"), "--no-banner", "log"], cwd=tmp_path)
    assert p_missing.returncode != 0
    assert "Traceback" not in p_missing.stderr
    assert "training_log.csv" in p_missing.stderr


@pytest.mark.parametrize("subcmd", ["adapt", "build-shards", "h5-explorer", "check-defaults"])
def test_bare_multi_subcommand_tools_print_help_zero(subcmd: str):
    proc = _run_cli([str(VENV_BIN / "nutmeg"), "--no-banner", subcmd])
    assert proc.returncode == 0, proc.stderr
    assert f"usage: nutmeg {subcmd}" in proc.stdout


def test_unknown_command_suggests_close_match():
    proc = _run_cli([str(VENV_BIN / "nutmeg"), "--no-banner", "smaple"])
    assert proc.returncode == 2
    assert "Did you mean: sample?" in proc.stderr


def test_sample_list_channels_and_early_validation():
    bin_nutmeg = str(VENV_BIN / "nutmeg")
    lc = _run_cli([bin_nutmeg, "--no-banner", "sample", "--list-channels"])
    assert lc.returncode == 0, lc.stderr
    assert "Supported neutrino-nucleus channels (18):" in lc.stdout
    assert "nu14_Ar40" in lc.stdout
    assert "nu-14_n" in lc.stdout

    bad_ch = _run_cli([bin_nutmeg, "--no-banner", "sample", "--model", "dummy.pt", "--channel", "nu14_Ar41"])
    assert bad_ch.returncode == 2
    assert "Did you mean: nu14_Ar40" in bad_ch.stderr
    assert "--list-channels" in bad_ch.stderr

    bad_e = _run_cli(
        [
            bin_nutmeg,
            "--no-banner",
            "sample",
            "--model",
            "dummy.pt",
            "--energy-min",
            "5.0",
            "--energy-max",
            "1.0",
        ]
    )
    assert bad_e.returncode == 2
    assert "--energy-min" in bad_e.stderr


@pytest.mark.parametrize("subcmd", ALL_COMMANDS)
def test_fast_help_latency_under_350ms_across_all_commands(subcmd: str):
    bin_nutmeg = str(VENV_BIN / "nutmeg")
    # Warm filesystem cache on first call, then assert < 0.35 s wall time
    best_dt = float("inf")
    last_proc = None
    for _ in range(2):
        t0 = time.perf_counter()
        proc = _run_cli([bin_nutmeg, "--no-banner", subcmd, "--help"])
        dt = time.perf_counter() - t0
        last_proc = proc
        best_dt = min(best_dt, dt)
        if proc.returncode == 0 and best_dt < 0.35:
            break
    assert last_proc is not None and last_proc.returncode == 0, (
        f"`nutmeg {subcmd} --help` exited {None if last_proc is None else last_proc.returncode}: "
        f"{'' if last_proc is None else last_proc.stderr}"
    )
    assert best_dt < 0.35, (
        f"`nutmeg {subcmd} --help` took {best_dt:.3f}s (expected < 0.35s without eager PyTorch/SciPy/h5py imports)"
    )


def test_standardized_cli_flag_aliases_appear_in_help():
    bin_nutmeg = str(VENV_BIN / "nutmeg")
    sample_help = _run_cli([bin_nutmeg, "--no-banner", "sample", "--help"]).stdout
    for flag in ("--model", "--checkpoint", "--events", "--n-events", "--energy-min", "--e-lo", "--batch-size", "--chunk", "--out", "--output"):
        assert flag in sample_help, f"Missing standardized alias {flag} in `nutmeg sample --help`"

    val_help = _run_cli([bin_nutmeg, "--no-banner", "validate", "--help"]).stdout
    for flag in ("--checkpoint", "--model", "--out-dir", "--outdir", "--out", "--sample-chunk", "--batch-size"):
        assert flag in val_help, f"Missing standardized alias {flag} in `nutmeg validate --help`"

    adapt_help = _run_cli([bin_nutmeg, "--no-banner", "adapt", "run", "--help"]).stdout
    for flag in ("--model", "--checkpoint", "--n-events", "--events", "--out-dir", "--outdir", "--out"):
        assert flag in adapt_help, f"Missing standardized alias {flag} in `nutmeg adapt run --help`"
