import time

from rag_lens.chunking.segments import BlockKind, split_blocks, split_sentences, split_units
from rag_lens.chunking.spans import Span
from rag_lens.context.builder import BuiltContext
from rag_lens.generation.base import REFUSAL, GenerationResult
from rag_lens.retrieval.analyzer import Analyzer
from rag_lens.schema import StrictModel


class SentenceCandidate(StrictModel):
    label: str
    text: str
    coverage: float
    retrieval_rank: int


def candidate_sentences(
    question_terms: set[str], context: BuiltContext, analyzer: Analyzer
) -> list[SentenceCandidate]:
    """Every sentence of every context chunk, with the share of question terms it contains."""
    candidates: list[SentenceCandidate] = []
    for item in context.chunks:
        text = item.chunk.text
        for block in split_blocks(text, Span(0, len(text))):
            if block.kind is BlockKind.HEADING:
                continue
            for start, end in split_units(text, block):
                sentence = " ".join(text[start:end].split())
                terms = set(analyzer.analyze(sentence))
                coverage = (
                    len(terms & question_terms) / len(question_terms) if question_terms else 0.0
                )
                if coverage > 0:
                    candidates.append(
                        SentenceCandidate(
                            label=item.label,
                            text=sentence,
                            coverage=coverage,
                            retrieval_rank=item.retrieval_rank,
                        )
                    )
    return sorted(candidates, key=lambda c: (-c.coverage, c.retrieval_rank, c.label))


MIN_SENTENCE_LETTERS = 3


def cite_each_sentence(text: str, label: str) -> str:
    """Put the citation after every sentence of a copied passage, not only after the last.

    A fragment with almost no letters, such as the list marker in "1. The server ...", is
    joined to the sentence after it, so the citation never belongs to a bare "1.".
    """
    sentences: list[str] = []
    pending = ""
    for start, end in split_sentences(text, Span(0, len(text))):
        sentence = f"{pending} {text[start:end].strip()}".strip()
        if sum(character.isalpha() for character in sentence) < MIN_SENTENCE_LETTERS:
            pending = sentence
            continue
        sentences.append(f"{sentence} [{label}]")
        pending = ""
    if pending:
        sentences.append(f"{pending} [{label}]")
    return " ".join(sentences)


class ExtractiveGenerator:
    """Answers by copying the context sentences that share the most terms with the question.

    No language model is involved, so it cannot hallucinate wording, but it also cannot combine,
    rephrase or reason. It refuses when no sentence contains at least ``min_coverage`` of the
    question's terms.
    """

    name = "extractive"

    def __init__(
        self, analyzer: Analyzer, max_sentences: int = 3, min_coverage: float = 0.5
    ) -> None:
        self.analyzer = analyzer
        self.max_sentences = max_sentences
        self.min_coverage = min_coverage

    def answer(self, question: str, context: BuiltContext) -> GenerationResult:
        started = time.perf_counter()
        question_terms = set(self.analyzer.analyze(question))
        candidates = candidate_sentences(question_terms, context, self.analyzer)
        best = [c for c in candidates if c.coverage >= self.min_coverage][: self.max_sentences]
        text = " ".join(cite_each_sentence(c.text, c.label) for c in best) if best else REFUSAL
        return GenerationResult(
            text=text, model=self.name, milliseconds=(time.perf_counter() - started) * 1000
        )
