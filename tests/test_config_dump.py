from __future__ import annotations

import yaml

from nutmeg.cli.config_dump import dump_config_yaml, load_config


def test_dump_config_yaml_resolves_inheritance_without_color(tmp_path):
    base = tmp_path / "base.yaml"
    child = tmp_path / "child.yaml"
    base.write_text(
        """
seed: 7
model:
  d_model: 128
  dropout: 0.1
training:
  batch_size: 32
""".lstrip(),
        encoding="utf-8",
    )
    child.write_text(
        """
extends: base.yaml
model:
  dropout: 0.0
""".lstrip(),
        encoding="utf-8",
    )

    dumped = dump_config_yaml(child, color=False)

    assert yaml.safe_load(dumped) == load_config(child)
    assert "extends" not in dumped
    assert "d_model: 128" in dumped
    assert "dropout: 0.0" in dumped
    assert "# legend: inherited | same as parent | overrides parent" in dumped


def test_dump_config_yaml_colors_local_same_parent_override_and_inherited_lines(tmp_path):
    base = tmp_path / "base.yaml"
    child = tmp_path / "child.yaml"
    base.write_text(
        """
seed: 7
model:
  d_model: 128
  dropout: 0.1
  layers: 4
""".lstrip(),
        encoding="utf-8",
    )
    child.write_text(
        """
extends: base.yaml
model:
  dropout: 0.0
  layers: 4
""".lstrip(),
        encoding="utf-8",
    )

    dumped = dump_config_yaml(child, color=True)

    assert "\033[2mseed: 7\033[0m" in dumped
    assert "\033[32mmodel:\033[0m" in dumped
    assert "\033[2m  d_model: 128\033[0m" in dumped
    assert "\033[32m  dropout: 0.0\033[0m" in dumped
    assert "\033[36m  layers: 4\033[0m" in dumped
    assert "# legend: \033[2minherited\033[0m | \033[36msame as parent\033[0m | \033[32moverrides parent\033[0m" in dumped


