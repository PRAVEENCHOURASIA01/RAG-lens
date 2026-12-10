import json

import pytest

from rag_lens.cli import main


def test_config_command_prints_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["config"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["retrieval"]["rrf_k"] == 60


def test_hardware_command_reports_python_version(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["hardware"]) == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["python_version"]
