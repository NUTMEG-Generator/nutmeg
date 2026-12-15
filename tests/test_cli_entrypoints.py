"""Tests for the unified ``nutmeg`` CLI router and subcommand entrypoints."""
from __future__ import annotations

import json
import os
import subprocess
import sys

import pytest

from nutmeg.cli.hf import CATALOG_MODELS, HF_ORG, is_hf_repo_id
from nutmeg.cli.main import _COMMAND_REGISTRY
from nutmeg.cli.main import main as nutmeg_main


def test_cli_version(capsys: pytest.CaptureFixture[str]):
    rc = nutmeg_main(["--version"])
    assert rc == 0
    out = capsys.readouterr().out.strip()
    assert out.startswith("NUTMEG ")


def test_cli_help_lists_all_registered_commands(capsys: pytest.CaptureFixture[str]):
    rc = nutmeg_main(["--no-banner", "--help"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "A Neural Neutrino Event Generator" in out
    for cmd, _, _ in _COMMAND_REGISTRY:
        assert cmd in out


def test_cli_info_json(capsys: pytest.CaptureFixture[str]):
    rc = nutmeg_main(["--no-banner", "info", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["package"] == "nutmeg-generator"
    assert payload["huggingface"] == f"https://huggingface.co/{HF_ORG}"
    assert len(payload["default_channels"]) == 18
    assert payload["channels_total"] >= 18
    assert payload["recommended_device"] in {"cuda", "cpu"}


def test_cli_models_offline_json(capsys: pytest.CaptureFixture[str]):
    rc = nutmeg_main(["--no-banner", "models", "--offline", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    repo_ids = {entry["repo_id"] for entry in payload["catalog"]}
    for item in CATALOG_MODELS:
        assert item["repo_id"] in repo_ids
    by_id = {entry["repo_id"]: entry for entry in payload["catalog"]}
    base = by_id[f"{HF_ORG}/nutmeg-m2-50gev"]
    assert base["status"] == "released"
    assert base["default_checkpoint"] == "model.pt"
    assert "80k" in base["description"] or "80,000" in base["description"]
    ub = by_id[f"{HF_ORG}/nutmeg-m2-microboone-tune"]
    assert ub["energy_range"] == "0.11 - 50.0 GeV"
    assert ub["status"] == "released"
    assert ub["default_checkpoint"] == "model.pt"
    assert "model_r10_bma_full.pt" in ub["description"]
    assert "112D" in ub["description"]


def test_cli_banner_ascii_subcommand(capsys: pytest.CaptureFixture[str]):
    rc = nutmeg_main(["banner", "--style", "ascii"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "NUTMEG" in out
    assert all(ord(ch) < 128 for ch in out)


@pytest.mark.parametrize(
    "subcmd",
    [
        "convert-gst",
        "convert-nuisflat",
        "h5-contract",
        "sample",
        "adapt",
        "train",
        "validate",
        "uq",
    ],
)
def test_cli_subcommand_help_exits_cleanly(subcmd: str, capsys: pytest.CaptureFixture[str]):
    with pytest.raises(SystemExit) as exc:
        nutmeg_main(["--no-banner", subcmd, "--help"])
    assert exc.value.code == 0
    out = capsys.readouterr().out
    assert "usage:" in out.lower()


def test_hf_repo_id_detection(tmp_path):
    assert is_hf_repo_id("NUTMEG-Generator/nutmeg-m2-50gev")
    assert not is_hf_repo_id("./model.pt")
    assert not is_hf_repo_id("/abs/path/model.pt")
    assert not is_hf_repo_id("single_segment")
    local = tmp_path / "local.pt"
    local.write_bytes(b"stub")
    assert not is_hf_repo_id(str(local))


@pytest.mark.parametrize(
    ("cmd_args", "expected_substr"),
    [
        (["check-defaults", "--list-profiles"], "m2_train_fast_defaults.json"),
        (["check-defaults", "m2-train", "--tier", "exact"], "m2"),
        (["check-defaults", "m2-val", "--print-profile"], "m2-headline-validation-v1"),
        (["check-defaults", "uq", "eval", "--print-profile"], "uq"),
        (["check-defaults", "uq", "solver", "--print-profile"], "uq"),
        (["check-defaults", "uq", "--help"], "usage:"),
    ],
)
def test_cli_check_defaults_works_outside_repo_cwd(tmp_path, cmd_args: list[str], expected_substr: str):
    env = dict(os.environ)
    env.pop("PYTHONPATH", None)
    proc = subprocess.run(
        [sys.executable, "-m", "nutmeg.cli.main", "--no-banner", *cmd_args],
        cwd=str(tmp_path),
        env=env,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert proc.stdout.strip(), f"Expected non-empty stdout for {cmd_args}"
    assert expected_substr in proc.stdout.lower()
