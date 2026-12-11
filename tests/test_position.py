from fakes import TopicEmbedder
from helpers import make_document
from rag_lens.chunking.fixed import FixedSizeChunker
from rag_lens.chunking.tokens import RegexTokenizer
from rag_lens.evaluation.dataset import GoldenDataset, ResolvedQuestion, resolve_dataset
from rag_lens.evaluation.position import (
    PositionCase,
    PositionResult,
    arrange,
    gold_chunk,
    hard_distractors,
    run_positions,
    summarize_positions,
)
from rag_lens.generation.answerer import LlmAnswerer
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.retrieval.bm25 import BM25Index
from rag_lens.retrieval.dense import DenseRetriever
from rag_lens.retrieval.pipeline import RetrievalPipeline
from rag_lens.retrieval.vector import NumpyIndex
from test_generators import ScriptedGenerator
from test_rag_pipeline import settings

SENTENCES = {
    "a.md": "The cat sleeps on the mat.",
    "b.md": "Dogs bark at night.",
    "c.md": "The cat chases a mouse.",
    "d.md": "The cat eats fish every day.",
}
DATASET = GoldenDataset.model_validate(
    {
        "version": 1,
        "questions": [
            {
                "id": "fish",
                "question": "What does the cat eat?",
                "kind": "factual",
                "answer": "Fish.",
                "key_facts": [["fish"]],
                "evidence": [{"doc_id": "d.md", "quote": "The cat eats fish every day."}],
            }
        ],
    }
)


def resolved() -> ResolvedQuestion:
    [question] = resolve_dataset(DATASET, [make_document(t, d) for d, t in SENTENCES.items()])
    return question


def retrieval() -> RetrievalPipeline:
    chunker = FixedSizeChunker(size=20, overlap=0, tokenizer=RegexTokenizer())
    chunks = [c for d, t in SENTENCES.items() for c in chunker.chunk(make_document(t, d))]
    embedder = TopicEmbedder()
    vectors = embedder.embed([c.text for c in chunks])
    return RetrievalPipeline(
        settings().retrieval,
        chunks,
        DenseRetriever(chunks, vectors, NumpyIndex(vectors), embedder),
        BM25Index([c.text for c in chunks], Analyzer()),
    )


def case() -> PositionCase:
    question = resolved()
    pipeline = retrieval()
    gold = gold_chunk(question, pipeline.chunks)
    assert gold is not None
    distractors = hard_distractors(question, gold, pipeline, 2, 0.5)
    return PositionCase(question=question, gold=gold, distractors=distractors)


def test_distractors_hold_no_evidence_and_skip_the_gold_chunk() -> None:
    built = case()
    assert built.gold.doc_id == "d.md"
    assert len(built.distractors) == 2
    assert all(chunk.doc_id != "d.md" for chunk in built.distractors)


def test_gold_chunk_must_hold_the_whole_quote() -> None:
    chunker = FixedSizeChunker(size=3, overlap=0, tokenizer=RegexTokenizer())
    tiny = chunker.chunk(make_document(SENTENCES["d.md"], "d.md"))
    assert gold_chunk(resolved(), tiny) is None


def test_arrange_moves_only_the_gold_chunk() -> None:
    built = case()
    for position in (1, 2, 3):
        context = arrange(built, position, RegexTokenizer())
        assert [item.label for item in context.chunks] == ["C1", "C2", "C3"]
        assert context.chunks[position - 1].chunk == built.gold
        others = [item.chunk for item in context.chunks if item.chunk != built.gold]
        assert others == built.distractors


def test_run_and_summarize_positions_by_hand() -> None:
    generator = ScriptedGenerator(["Fish [C2, C1].", "I don't know."])
    results = run_positions([case()], [1, 3], LlmAnswerer(generator), RegexTokenizer())
    assert [(r.position, r.correct, r.refused, r.cited_gold) for r in results] == [
        (1, True, False, True),
        (3, False, True, False),
    ]
    extra = PositionResult(
        id="other",
        position=1,
        size=3,
        answer="x",
        refused=False,
        correct=False,
        cited_gold=False,
        prompt_tokens=990,
        milliseconds=4.0,
    )
    summary = summarize_positions([*results, extra], context_window=1000)
    by_position = summary["by_position"]
    assert isinstance(by_position, dict)
    assert by_position["1"] == {
        "cases": 2,
        "accuracy": 0.5,
        "refusal": 0.0,
        "cited_gold": 0.5,
        "median_ms": 2.5,
    }
    assert summary["questions_whose_correctness_depends_on_position"] == 1
    assert summary["prompts_near_window"] == 1


def test_gold_chunk_prefers_the_primary_quote_over_an_alternative() -> None:
    dataset = GoldenDataset.model_validate(
        {
            "version": 1,
            "questions": [
                {
                    "id": "fish",
                    "question": "What does the cat eat?",
                    "kind": "factual",
                    "answer": "Fish.",
                    "key_facts": [["fish"]],
                    "evidence": [
                        {
                            "doc_id": "d.md",
                            "quote": "The cat eats fish every day.",
                            "also": [{"doc_id": "a.md", "quote": "The cat sleeps on the mat."}],
                        }
                    ],
                }
            ],
        }
    )
    [question] = resolve_dataset(dataset, [make_document(t, d) for d, t in SENTENCES.items()])
    gold = gold_chunk(question, retrieval().chunks)
    assert gold is not None
    assert gold.doc_id == "d.md"
