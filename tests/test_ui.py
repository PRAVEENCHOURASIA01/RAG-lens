import json
import math
import re
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from fakes import TopicEmbedder
from helpers import make_document
from rag_lens.chunking.factory import build_chunker
from rag_lens.chunking.models import Chunk
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.config import Settings
from rag_lens.embeddings.base import Matrix
from rag_lens.generation.answerer import ExtractiveAnswerer
from rag_lens.generation.extractive import ExtractiveGenerator
from rag_lens.ingest.models import Document
from rag_lens.rag import RagPipeline
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.ui.app import STATIC, ChunkView, boundary_counts, create_app
from rag_lens.ui.projection import fit_pca, nearest
from rag_lens.ui.runs import list_single_runs, list_suite_runs, parse_markdown_table
from rag_lens.ui.scenarios import Scenario, ScenarioSet, load_scenarios
from rag_lens.ui.workbench import check_overrides, merge_overrides
from test_rag_pipeline import TEXT, pipeline

DOC_ID = "notes/cats.md"


class FakeBench:
    def __init__(self) -> None:
        self.base = Settings.model_validate(
            {"retrieval": {"top_k": 2, "candidates_per_retriever": 3}}
        )
        self.asked: list[Settings] = []

    def documents(self) -> list[Document]:
        return [make_document(TEXT, DOC_ID)]

    def chunk_document(self, settings: Settings, doc_id: str) -> tuple[Document, list[Chunk]]:
        if doc_id != DOC_ID:
            raise KeyError(doc_id)
        document = self.documents()[0]
        chunker = build_chunker(settings.chunking, tokenizer=RegexTokenizer())
        return document, chunker.chunk(document)

    def rag(self, settings: Settings) -> RagPipeline:
        self.asked.append(settings)
        return pipeline(settings, ExtractiveAnswerer(ExtractiveGenerator(Analyzer())))

    def _chunks(self) -> list[Chunk]:
        chunker = build_chunker(
            Settings().chunking.model_copy(update={"chunk_size_tokens": 8, "overlap_tokens": 0}),
            tokenizer=RegexTokenizer(),
        )
        return chunker.chunk(self.documents()[0])

    def embedded_chunks(self, settings: Settings) -> tuple[list[Chunk], Matrix]:
        chunks = self._chunks()
        return chunks, TopicEmbedder().embed([c.text for c in chunks])

    def embed_query(self, settings: Settings, question: str) -> Matrix:
        vectors: Matrix = TopicEmbedder().embed([question])
        return vectors[0:1].reshape(-1)


SCENARIOS = ScenarioSet.model_validate(
    {
        "scenarios": [
            {
                "id": "no-bm25",
                "title": "Turn off keyword search",
                "question": "What does the cat eat?",
                "defence": "BM25",
                "look_at": "the final chunks",
                "evidence": "test",
                "safe": {"retrieval": {"retriever": "hybrid"}},
                "broken": {"retrieval": {"retriever": "dense"}},
            }
        ]
    }
)


def write_runs(root: Path) -> None:
    suite = root / "retrievers-20260101-000000"
    (suite / "dense").mkdir(parents=True)
    (suite / "suite.toml").write_text(
        'name = "retrievers"\nquestion = "Which retriever?"\nmode = "retrieval"\n'
        '[[variants]]\nname = "dense"\n[[variants]]\nname = "bm25"\n',
        encoding="utf-8",
    )
    (suite / "comparison.md").write_text(
        "# retrievers\n\n| Variant | Hit@5 |\n| --- | ---: |\n| dense | 0.5 |\n| bm25 | 0.75 |\n",
        encoding="utf-8",
    )
    (suite / "dense" / "metadata.json").write_text(
        json.dumps({"git_commit": "abc1234", "hardware": {"processor": "Test CPU"}}),
        encoding="utf-8",
    )
    single = root / "answers-20260101-000000"
    single.mkdir()
    (single / "summary.json").write_text(json.dumps({"questions": 3}), encoding="utf-8")
    (single / "metadata.json").write_text(
        json.dumps({"command": "rag-lens eval", "git_dirty": True}), encoding="utf-8"
    )


@pytest.fixture
def client(tmp_path: Path) -> TestClient:
    write_runs(tmp_path)
    return TestClient(create_app(FakeBench(), tmp_path, SCENARIOS))


def test_pca_by_hand_on_points_along_a_line() -> None:
    points = np.array([[0, 0], [1, 2], [2, 4], [3, 6]], dtype=np.float32)
    pca = fit_pca(points)
    assert pca.explained_ratio[0] == pytest.approx(1.0)
    assert pca.components[0] == pytest.approx([1 / math.sqrt(5), 2 / math.sqrt(5)])
    projected = pca.project(points)
    assert projected[:, 0] == pytest.approx(
        [-1.5 * math.sqrt(5), -0.5 * math.sqrt(5), 0.5 * math.sqrt(5), 1.5 * math.sqrt(5)]
    )
    assert projected[:, 1] == pytest.approx([0, 0, 0, 0], abs=1e-9)


def test_pca_needs_two_vectors() -> None:
    with pytest.raises(ValueError, match="at least two"):
        fit_pca(np.zeros((1, 3), dtype=np.float32))


def test_nearest_by_cosine_ignores_length_but_euclidean_does_not() -> None:
    vectors = np.array([[10.0, 0.0], [0.9, 0.1], [0.0, 1.0]])
    query = np.array([1.0, 0.0])
    assert nearest(vectors, query, 2, "cosine") == [0, 1]
    assert nearest(vectors, query, 2, "euclidean") == [1, 2]


def test_only_gaps_with_text_count_as_gaps() -> None:
    def view(index: int, start: int, end: int) -> ChunkView:
        return ChunkView(
            chunk_id=str(index), index=index, start=start, end=end, token_count=1, heading_path=[]
        )

    text = "alpha beta gamma delta"
    assert boundary_counts(text, [view(0, 0, 5), view(1, 6, 10)]) == (0, 0)
    assert boundary_counts(text, [view(0, 0, 5), view(1, 11, 16)]) == (1, 0)
    assert boundary_counts(text, [view(0, 0, 8), view(1, 6, 10)]) == (0, 1)


def test_parse_markdown_table_skips_the_separator() -> None:
    header, rows = parse_markdown_table("intro\n| A | B |\n| --- | ---: |\n| x | 1 |\n")
    assert header == ["A", "B"]
    assert rows == [["x", "1"]]
    assert parse_markdown_table("no table") == ([], [])


def test_runs_are_read_from_disk(tmp_path: Path) -> None:
    write_runs(tmp_path)
    [suite] = list_suite_runs(tmp_path)
    assert (suite.name, suite.question, suite.git_commit) == (
        "retrievers",
        "Which retriever?",
        "abc1234",
    )
    assert suite.rows == [["dense", "0.5"], ["bm25", "0.75"]]
    [single] = list_single_runs(tmp_path)
    assert (single.command, single.git_dirty, single.summary) == (
        "rag-lens eval",
        True,
        {"questions": 3},
    )


def test_overrides_outside_the_whitelist_are_rejected() -> None:
    check_overrides({"retrieval": {"retriever": "bm25"}, "generation": {"provider": "ollama"}})
    with pytest.raises(ValueError, match="ollama_url"):
        check_overrides({"generation": {"ollama_url": "http://elsewhere:11434"}})
    with pytest.raises(ValueError, match="corpus"):
        check_overrides({"corpus": {"root": "/etc"}})


def test_merge_overrides_lets_later_layers_win_per_key() -> None:
    merged = merge_overrides(
        {"generation": {"provider": "ollama", "context_order": "rank"}},
        {"generation": {"context_order": "edges"}, "rerank": {"enabled": True}},
    )
    assert merged == {
        "generation": {"provider": "ollama", "context_order": "edges"},
        "rerank": {"enabled": True},
    }


def test_shipped_scenarios_validate() -> None:
    scenarios = load_scenarios(Path("configs/break-it.toml"))
    assert len(scenarios.scenarios) >= 5


def test_scenarios_must_change_something_and_stay_in_the_whitelist() -> None:
    base = SCENARIOS.scenarios[0].model_dump()
    with pytest.raises(ValueError, match="identical"):
        Scenario.model_validate(base | {"broken": base["safe"]})
    with pytest.raises(ValueError, match="cannot be changed"):
        Scenario.model_validate(base | {"broken": {"corpus": {"root": "/"}}})


def test_static_pages_load_nothing_from_other_hosts() -> None:
    for path in STATIC.iterdir():
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"https?://", text), path.name


def test_home_redirects_to_the_trace_page(client: TestClient) -> None:
    response = client.get("/", follow_redirects=False)
    assert response.status_code == 307
    assert response.headers["location"] == "/static/index.html"
    page = client.get("/static/index.html")
    assert "Query trace" in page.text
    assert page.headers["cache-control"] == "no-cache"


def test_requests_for_other_hosts_are_refused(client: TestClient) -> None:
    response = client.get("/api/settings", headers={"host": "attacker.example"})
    assert response.status_code == 400


def test_ask_returns_the_full_trace_and_the_settings_used(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={
            "question": "What does the cat eat?",
            "overrides": {"retrieval": {"retriever": "bm25"}},
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["settings"]["retrieval"]["retriever"] == "bm25"
    assert [stage["name"] for stage in body["trace"]["retrieval"]["stages"]] == ["bm25"]
    assert "fish" in body["trace"]["generation"]["text"]
    assert body["trace"]["citations"]["invalid_labels"] == []


def test_ask_rejects_settings_the_browser_may_not_change(client: TestClient) -> None:
    response = client.post(
        "/api/ask",
        json={"question": "x", "overrides": {"generation": {"ollama_url": "http://elsewhere"}}},
    )
    assert response.status_code == 422
    assert "cannot be changed" in response.json()["detail"]


def test_document_chunks_accept_ids_with_slashes(client: TestClient) -> None:
    response = client.post(
        f"/api/documents/{DOC_ID}/chunks",
        json={
            "overrides": {
                "chunking": {"strategy": "fixed", "chunk_size_tokens": 8, "overlap_tokens": 2}
            }
        },
    )
    assert response.status_code == 200
    body = response.json()
    assert body["strategy"] == "fixed"
    assert body["text"] == TEXT
    assert len(body["chunks"]) > 1
    assert body["overlaps"] == len(body["chunks"]) - 1
    assert body["gaps"] == 0
    assert client.post("/api/documents/missing.md/chunks", json={}).status_code == 404


def test_map_projects_chunks_and_compares_neighbours(client: TestClient) -> None:
    body = client.post("/api/map", json={"question": "Where is the cat?"}).json()
    assert body["dimensions"] == 2
    assert len(body["points"]) == len(FakeBench()._chunks())
    query = body["query"]
    assert query["shared"] == len(set(query["neighbours_full"]) & set(query["neighbours_2d"]))
    assert body["points"][0]["group"] == "notes"


def test_experiments_and_runs_endpoints(client: TestClient) -> None:
    [suite] = client.get("/api/experiments").json()
    assert suite["header"] == ["Variant", "Hit@5"]
    [single] = client.get("/api/runs").json()
    assert single["summary"] == {"questions": 3}


def test_break_runs_the_question_with_and_without_the_defence(client: TestClient) -> None:
    assert client.get("/api/break").json()["scenarios"][0]["id"] == "no-bm25"
    body = client.post("/api/break/no-bm25", json={}).json()
    assert body["safe"]["settings"]["retrieval"]["retriever"] == "hybrid"
    assert body["broken"]["settings"]["retrieval"]["retriever"] == "dense"
    assert [s["name"] for s in body["broken"]["trace"]["retrieval"]["stages"]] == ["dense"]
    assert client.post("/api/break/unknown", json={}).status_code == 404
