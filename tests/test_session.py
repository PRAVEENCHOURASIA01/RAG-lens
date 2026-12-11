import pytest

from rag_lens.config import Settings
from rag_lens.evaluation.experiments import apply_overrides
from rag_lens.evaluation.session import ModelCache


class Loaded:
    def __init__(self, label: str) -> None:
        self.label = label


@pytest.mark.parametrize(
    ("overrides", "needed"),
    [
        ({"retrieval": {"retriever": "bm25"}}, False),
        ({"retrieval": {"retriever": "dense"}}, True),
        ({"retrieval": {"retriever": "bm25", "hyde": True}}, True),
        ({"retrieval": {"retriever": "bm25"}, "chunking": {"strategy": "semantic"}}, True),
        ({"retrieval": {"retriever": "bm25"}, "chunking": {"tokenizer": "embedding-model"}}, True),
    ],
)
def test_embedding_model_is_loaded_only_when_needed(
    overrides: dict[str, dict[str, object]], needed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    loads: list[str] = []

    def fake_load(settings: Settings) -> Loaded:
        loads.append(settings.embedding.model_name)
        return Loaded(settings.embedding.model_name)

    monkeypatch.setattr("rag_lens.evaluation.session.load_embedding_model", fake_load)
    cache = ModelCache()
    settings = apply_overrides(Settings(), overrides)
    first = cache.embedding(settings)
    second = cache.embedding(settings)
    assert (first is not None) is needed
    assert first is second
    assert len(loads) == int(needed)
