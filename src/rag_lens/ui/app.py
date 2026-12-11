from itertools import pairwise
from pathlib import Path
from typing import Any

import numpy as np
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.trustedhost import TrustedHostMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic import Field

from rag_lens.config import Settings
from rag_lens.embeddings.sentence_transformer import ModelNotAvailableError
from rag_lens.generation.ollama import OllamaUnavailableError
from rag_lens.rag import AnswerTrace
from rag_lens.retrieval.rerank import RerankerNotAvailableError
from rag_lens.schema import StrictModel
from rag_lens.ui.projection import Pca, fit_pca, nearest
from rag_lens.ui.runs import SingleRun, SuiteRun, list_single_runs, list_suite_runs
from rag_lens.ui.scenarios import ScenarioSet
from rag_lens.ui.workbench import EDITABLE, Bench, Overrides, merge_overrides, resolve_settings

STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = ["127.0.0.1", "localhost", "testserver"]
MAP_NEIGHBOURS = 10
PREVIEW_CHARACTERS = 160


class AskRequest(StrictModel):
    question: str = Field(min_length=1, max_length=2000)
    overrides: Overrides = Field(default_factory=dict)


class AskResponse(StrictModel):
    settings: dict[str, Any]
    trace: AnswerTrace


class DocumentSummary(StrictModel):
    doc_id: str
    title: str
    format: str
    characters: int
    sections: int


class ChunkView(StrictModel):
    chunk_id: str
    index: int
    start: int
    end: int
    token_count: int
    heading_path: list[str]


class DocumentChunks(StrictModel):
    doc_id: str
    title: str
    text: str
    strategy: str
    chunks: list[ChunkView]
    gaps: int
    overlaps: int


class MapPoint(StrictModel):
    chunk_id: str
    doc_id: str
    group: str
    x: float
    y: float
    heading: str
    preview: str


class MapQuery(StrictModel):
    question: str
    x: float
    y: float
    neighbours_full: list[str]
    neighbours_2d: list[str]
    shared: int


class EmbeddingMap(StrictModel):
    dimensions: int
    explained_ratio: list[float]
    points: list[MapPoint]
    query: MapQuery | None


class MapRequest(StrictModel):
    question: str | None = Field(default=None, max_length=2000)
    overrides: Overrides = Field(default_factory=dict)


class BreakRequest(StrictModel):
    overrides: Overrides = Field(default_factory=dict)


class BreakResponse(StrictModel):
    scenario: str
    safe: AskResponse
    broken: AskResponse


def settings_view(settings: Settings) -> dict[str, Any]:
    """Only the sections the UI can change, so the page shows what a run actually used."""
    data = settings.model_dump(mode="json")
    return {
        section: {key: data[section][key] for key in sorted(keys)}
        for section, keys in EDITABLE.items()
    }


def boundary_counts(text: str, chunks: list[ChunkView]) -> tuple[int, int]:
    """Gaps between consecutive chunks that hold real text, and pairs that overlap.

    Whitespace between two windows is not a gap: no retrievable text is lost there.
    """
    gaps = overlaps = 0
    for previous, current in pairwise(chunks):
        if current.start > previous.end and text[previous.end : current.start].strip():
            gaps += 1
        elif current.start < previous.end:
            overlaps += 1
    return gaps, overlaps


def create_app(bench: Bench, runs_dir: Path, scenarios: ScenarioSet) -> FastAPI:
    """The explainer: a JSON API over the real pipeline plus static pages that draw it."""
    app = FastAPI(title="RAG Lens", docs_url=None, redoc_url=None, openapi_url=None)
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=LOCAL_HOSTS)

    @app.middleware("http")
    async def revalidate_static(request: Request, call_next: Any) -> Any:
        response = await call_next(request)
        if request.url.path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    projections: dict[str, tuple[Pca, np.ndarray]] = {}

    @app.exception_handler(ValueError)
    async def invalid(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.exception_handler(OllamaUnavailableError)
    @app.exception_handler(ModelNotAvailableError)
    @app.exception_handler(RerankerNotAvailableError)
    async def unavailable(_: Request, error: RuntimeError) -> JSONResponse:
        return JSONResponse(status_code=503, content={"detail": str(error)})

    def run(question: str, overrides: Overrides) -> AskResponse:
        settings = resolve_settings(bench.base, overrides)
        trace = bench.rag(settings).answer(question)
        return AskResponse(settings=settings_view(settings), trace=trace)

    @app.get("/")
    async def home() -> RedirectResponse:
        return RedirectResponse("/static/index.html")

    @app.get("/api/settings")
    async def defaults() -> dict[str, Any]:
        return settings_view(bench.base)

    @app.post("/api/ask")
    async def ask(request: AskRequest) -> AskResponse:
        return run(request.question, request.overrides)

    @app.get("/api/documents")
    async def documents() -> list[DocumentSummary]:
        return [
            DocumentSummary(
                doc_id=d.doc_id,
                title=d.title,
                format=str(d.format),
                characters=len(d.text),
                sections=len(d.sections),
            )
            for d in bench.documents()
        ]

    @app.post("/api/documents/{doc_id:path}/chunks")
    async def document_chunks(doc_id: str, request: BreakRequest) -> DocumentChunks:
        settings = resolve_settings(bench.base, request.overrides)
        try:
            document, chunks = bench.chunk_document(settings, doc_id)
        except KeyError:
            raise HTTPException(status_code=404, detail=f"unknown document {doc_id}") from None
        views = [
            ChunkView(
                chunk_id=c.chunk_id,
                index=c.index,
                start=c.start,
                end=c.end,
                token_count=c.token_count,
                heading_path=list(c.heading_path),
            )
            for c in chunks
        ]
        gaps, overlaps = boundary_counts(document.text, views)
        return DocumentChunks(
            doc_id=document.doc_id,
            title=document.title,
            text=document.text,
            strategy=settings.chunking.strategy,
            chunks=views,
            gaps=gaps,
            overlaps=overlaps,
        )

    @app.post("/api/map")
    async def embedding_map(request: MapRequest) -> EmbeddingMap:
        settings = resolve_settings(bench.base, request.overrides)
        chunks, vectors = bench.embedded_chunks(settings)
        key = settings.chunking.model_dump_json() + settings.embedding.model_dump_json()
        if key not in projections:
            pca = fit_pca(vectors)
            projections[key] = (pca, pca.project(vectors))
        pca, points = projections[key]
        query = None
        if request.question:
            vector = bench.embed_query(settings, request.question)
            spot = pca.project(vector[None, :])[0]
            full = nearest(
                np.asarray(vectors, np.float64),
                np.asarray(vector, np.float64),
                MAP_NEIGHBOURS,
                "cosine",
            )
            flat = nearest(points, spot, MAP_NEIGHBOURS, "euclidean")
            query = MapQuery(
                question=request.question,
                x=float(spot[0]),
                y=float(spot[1]),
                neighbours_full=[chunks[i].chunk_id for i in full],
                neighbours_2d=[chunks[i].chunk_id for i in flat],
                shared=len(set(full) & set(flat)),
            )
        return EmbeddingMap(
            dimensions=int(vectors.shape[1]),
            explained_ratio=list(pca.explained_ratio),
            points=[
                MapPoint(
                    chunk_id=c.chunk_id,
                    doc_id=c.doc_id,
                    group=c.doc_id.split("/")[0],
                    x=float(points[i, 0]),
                    y=float(points[i, 1]),
                    heading=" > ".join(c.heading_path),
                    preview=" ".join(c.text.split())[:PREVIEW_CHARACTERS],
                )
                for i, c in enumerate(chunks)
            ],
            query=query,
        )

    @app.get("/api/experiments")
    async def experiments() -> list[SuiteRun]:
        return list_suite_runs(runs_dir)

    @app.get("/api/runs")
    async def runs() -> list[SingleRun]:
        return list_single_runs(runs_dir)

    @app.get("/api/break")
    async def break_list() -> ScenarioSet:
        return scenarios

    @app.post("/api/break/{scenario_id}")
    async def break_run(scenario_id: str, request: BreakRequest) -> BreakResponse:
        scenario = scenarios.get(scenario_id)
        if scenario is None:
            raise HTTPException(status_code=404, detail=f"unknown scenario {scenario_id}")
        return BreakResponse(
            scenario=scenario.id,
            safe=run(scenario.question, merge_overrides(request.overrides, scenario.safe)),
            broken=run(scenario.question, merge_overrides(request.overrides, scenario.broken)),
        )

    app.mount("/static", StaticFiles(directory=STATIC, html=True), name="static")
    return app
