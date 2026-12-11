import json
from pathlib import Path

from helpers import make_document
from rag_lens.evaluation.dataset import GoldenDataset, ResolvedQuestion, resolve_dataset
from rag_lens.evaluation.judge import LlmJudge
from rag_lens.evaluation.runner import Evaluator, is_correct, summarize, write_run
from rag_lens.generation.answerer import ExtractiveAnswerer
from rag_lens.generation.extractive import ExtractiveGenerator
from rag_lens.retrieval.analyzer import Analyzer
from test_generators import ScriptedGenerator
from test_rag_pipeline import TEXT, pipeline, settings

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
                "evidence": [{"doc_id": "doc.md", "quote": "The cat eats fish every day."}],
            },
            {
                "id": "hamlet",
                "question": "Who wrote Hamlet?",
                "kind": "unanswerable",
                "answer": "Not in the corpus.",
            },
        ],
    }
)


def resolved() -> list[ResolvedQuestion]:
    return resolve_dataset(DATASET, [make_document(TEXT)])


def evaluator(judge: LlmJudge | None = None, retrieval_only: bool = False) -> Evaluator:
    config = settings()
    rag = pipeline(config, ExtractiveAnswerer(ExtractiveGenerator(Analyzer())))
    return Evaluator(config, rag, rag.retrieval.chunks, judge, retrieval_only)


def test_correctness_rules() -> None:
    fish, hamlet = resolved()
    assert is_correct(fish, "Fish [C1].", [True], [])
    assert not is_correct(fish, "Fish.", [True], ["discontinued"])
    assert not is_correct(fish, "Mice.", [False], [])
    assert is_correct(hamlet, "I don't know.", [], [])
    assert not is_correct(hamlet, "Shakespeare.", [], [])


def test_evaluator_scores_answers_and_retrieval() -> None:
    fish, hamlet = evaluator().run(resolved())
    assert fish.correct
    assert fish.fact_matches == [True]
    assert fish.retrieval is not None
    assert fish.retrieval.relevant == [False, True]
    assert fish.retrieval.relevant_in_corpus == 1
    assert fish.retrieval.reciprocal_rank == 0.5
    assert fish.retrieval.hit == {1: 0.0}
    assert fish.context_evidence_recall == 1.0
    assert fish.citations is not None
    assert fish.citations.valid_rate == 1.0
    assert hamlet.retrieval is None
    assert hamlet.refused
    assert hamlet.correct


def test_summary_and_run_files(tmp_path: Path) -> None:
    results = evaluator().run(resolved())
    summary = summarize(results, [1])
    answers = summary["answers"]
    assert isinstance(answers, dict)
    assert answers["accuracy"] == 1.0
    assert answers["refusal_on_unanswerable"] == 1.0
    assert answers["false_refusal_on_answerable"] == 0.0
    assert summary["retrieval"] == {
        "questions": 1,
        "hit@1": 0.0,
        "recall@1": 0.0,
        "precision@1": 0.0,
        "ndcg@1": 0.0,
        "mrr": 0.5,
        "no_relevant_chunk_in_corpus": 0,
    }
    write_run(tmp_path / "run", settings(), {"command": "test"}, results, summary)
    lines = (tmp_path / "run" / "results.jsonl").read_text().splitlines()
    assert [json.loads(line)["id"] for line in lines] == ["fish", "hamlet"]
    assert json.loads((tmp_path / "run" / "summary.json").read_text()) == summary


def test_retrieval_only_skips_generation() -> None:
    fish, hamlet = evaluator(retrieval_only=True).run(resolved())
    assert fish.answer is None
    assert fish.correct is None
    assert fish.retrieval is not None
    assert set(fish.timings_ms) == {"retrieval"}
    summary = summarize([fish, hamlet], [1])
    assert "answers" not in summary


def test_judge_verdicts_are_kept_and_labelled() -> None:
    replies = ['{"faithful": "yes", "correct": "yes"}', "not json"]
    results = evaluator(LlmJudge(ScriptedGenerator(replies))).run(resolved())
    assert results[0].judge is not None
    assert results[0].judge.verdict is not None
    assert results[1].judge is not None
    assert results[1].judge.verdict is None
    judge = summarize(results, [1])["llm_judge"]
    assert isinstance(judge, dict)
    assert judge["unparseable"] == 1
    assert judge["faithful_yes"] == 1.0
    assert "not ground truth" in str(judge["label"])
