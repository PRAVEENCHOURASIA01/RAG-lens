from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_lens.config import ChunkingSettings, RetrievalSettings, Settings, load_settings

REPOSITORY_ROOT = Path(__file__).resolve().parent.parent


def test_defaults_work_without_any_model_download() -> None:
    settings = Settings()
    assert settings.generation.provider == "extractive"
    assert settings.rerank.enabled is False


def test_overlap_must_be_smaller_than_chunk_size() -> None:
    with pytest.raises(ValidationError, match="overlap_tokens"):
        ChunkingSettings(chunk_size_tokens=100, overlap_tokens=100)


def test_top_k_cannot_exceed_candidates() -> None:
    with pytest.raises(ValidationError, match="top_k"):
        RetrievalSettings(candidates_per_retriever=5, top_k=6)


def test_unknown_keys_are_rejected(tmp_path: Path) -> None:
    config_file = tmp_path / "bad.toml"
    config_file.write_text("[chunking]\nchunk_sise_tokens = 100\n")
    with pytest.raises(ValidationError, match="chunk_sise_tokens"):
        load_settings(config_file)


def test_unknown_strategy_is_rejected() -> None:
    with pytest.raises(ValidationError):
        ChunkingSettings.model_validate({"strategy": "magic"})


@pytest.mark.parametrize("config_name", ["default.toml", "ollama.toml"])
def test_shipped_configs_are_valid(config_name: str) -> None:
    settings = load_settings(REPOSITORY_ROOT / "configs" / config_name)
    assert settings.generation.ollama_model == "gemma4:12b"


def test_settings_are_immutable() -> None:
    settings = Settings()
    field_name = "seed"
    with pytest.raises(ValidationError):
        setattr(settings, field_name, 1)
