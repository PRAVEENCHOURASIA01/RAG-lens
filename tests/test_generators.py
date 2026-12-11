import json
from collections.abc import Sequence

import httpx
import pytest

from helpers import make_document
from rag_lens.chunking.fixed import FixedSizeChunker
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.citations.mapping import map_citations
from rag_lens.config import GenerationSettings
from rag_lens.context.builder import BuiltContext, build_context
from rag_lens.generation.base import REFUSAL, GenerationResult, Prompt
from rag_lens.generation.extractive import ExtractiveGenerator, cite_each_sentence
from rag_lens.generation.ollama import OllamaGenerator, OllamaUnavailableError
from rag_lens.query.transform import QueryTransformer, parse_variants
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.retrieval.models import ScoredChunk


def context(text: str) -> BuiltContext:
    chunks = FixedSizeChunker(size=200, overlap=0, tokenizer=RegexTokenizer()).chunk(
        make_document(text)
    )
    results = [ScoredChunk(chunk=c, score=1.0, rank=i) for i, c in enumerate(chunks, start=1)]
    return build_context(results, RegexTokenizer(), budget=500)


def test_extractive_copies_the_best_sentences_and_cites_each() -> None:
    built = context("# Blocked files\n\nThe server blocks env files. Bananas are yellow.")
    result = ExtractiveGenerator(Analyzer(), max_sentences=2).answer(
        "Which files are blocked?", built
    )
    assert result.text == "The server blocks env files. [C1]"


def test_extractive_refuses_below_the_coverage_threshold() -> None:
    built = context("Bananas are yellow.")
    result = ExtractiveGenerator(Analyzer(), min_coverage=0.5).answer(
        "Which files are blocked?", built
    )
    assert result.text == REFUSAL


def ollama_with(handler: httpx.MockTransport) -> OllamaGenerator:
    return OllamaGenerator(GenerationSettings(), seed=7, client=httpx.Client(transport=handler))


def test_ollama_request_fixes_sampling_and_disables_thinking() -> None:
    sent: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        body = {"message": {"content": " Answer [C1]. "}, "prompt_eval_count": 10, "eval_count": 3}
        return httpx.Response(200, json=body)

    result = ollama_with(httpx.MockTransport(handle)).generate(Prompt(system="s", user="u"))
    assert result.text == "Answer [C1]."
    assert (result.prompt_tokens, result.completion_tokens) == (10, 3)
    payload = sent[0]
    assert payload["think"] is False
    assert payload["stream"] is False
    assert payload["options"] == {
        "temperature": 0.0,
        "seed": 7,
        "num_ctx": 8192,
        "num_predict": 512,
    }
    assert payload["messages"] == [
        {"role": "system", "content": "s"},
        {"role": "user", "content": "u"},
    ]


def test_ollama_errors_explain_what_to_do() -> None:
    missing = ollama_with(httpx.MockTransport(lambda request: httpx.Response(404)))
    with pytest.raises(OllamaUnavailableError, match="ollama pull"):
        missing.generate(Prompt(system="s", user="u"))

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    with pytest.raises(OllamaUnavailableError, match="ollama serve"):
        ollama_with(httpx.MockTransport(refuse)).generate(Prompt(system="s", user="u"))


def test_ollama_url_must_be_http() -> None:
    with pytest.raises(ValueError, match="http"):
        OllamaGenerator(GenerationSettings(ollama_url="file:///etc/passwd"), seed=1)


def test_parse_variants_cleans_lists_and_drops_the_original() -> None:
    text = "1. blocked files\n- Which files are blocked?\n* secret paths\n\n2) blocked files\nextra"
    assert parse_variants(text, "Which files are blocked?", count=2) == [
        "blocked files",
        "secret paths",
    ]


class ScriptedGenerator:
    name = "scripted"

    def __init__(self, replies: Sequence[str]) -> None:
        self.replies = list(replies)
        self.prompts: list[Prompt] = []

    def generate(self, prompt: Prompt) -> GenerationResult:
        self.prompts.append(prompt)
        return GenerationResult(text=self.replies.pop(0), model=self.name, milliseconds=1.0)


def test_transformer_runs_multi_query_then_hyde() -> None:
    generator = ScriptedGenerator(["a\nb\nc\nd", "A passage."])
    transforms = QueryTransformer(generator).transform("q", multi_query=True, hyde=True, count=3)
    assert transforms.variants == ["a", "b", "c"]
    assert transforms.hyde_passage == "A passage."
    assert transforms.milliseconds == 2.0
    assert "3 different search queries" in generator.prompts[0].user


def test_transformer_hyde_only_returns_no_variants() -> None:
    transforms = QueryTransformer(ScriptedGenerator(["A passage."])).transform(
        "q", multi_query=False, hyde=True, count=3
    )
    assert transforms.variants == []
    assert transforms.hyde_passage == "A passage."


def test_a_list_marker_is_cited_with_its_sentence_not_alone() -> None:
    cited = cite_each_sentence("1. The server reads the body. It stops at the length.", "C2")
    assert cited == "1. The server reads the body. [C2] It stops at the length. [C2]"
    [first, second] = map_citations(
        cited,
        BuiltContext(chunks=[], dropped=[], token_count=0, budget=1, order="rank"),
        Analyzer(),
    ).citations
    assert first.claim == "The server reads the body."
    assert second.claim == "It stops at the length."
