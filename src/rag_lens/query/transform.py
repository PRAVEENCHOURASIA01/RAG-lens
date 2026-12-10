import re

from pydantic import Field

from rag_lens.generation.base import GenerationResult, Generator, Prompt
from rag_lens.schema import StrictModel

LIST_MARKER = re.compile(r"^\s*(?:[-*+]|\d+[.)])\s*")

MULTI_QUERY_SYSTEM = (
    "You rewrite search queries for a document search engine. "
    "Reply with the queries only, one per line, without numbering or explanations."
)
HYDE_SYSTEM = (
    "You write a short passage that would plausibly answer a question, in the style of "
    "technical documentation. It is used only to search for real documents, so write the passage "
    "directly, without disclaimers."
)


class QueryTransforms(StrictModel):
    """What the language model produced to help retrieval, and what it cost."""

    variants: list[str] = Field(default_factory=list)
    hyde_passage: str | None = None
    milliseconds: float = 0.0


def parse_variants(text: str, original: str, count: int) -> list[str]:
    """One query per line, list markers removed, duplicates and the original dropped."""
    seen = {original.strip().lower()}
    variants: list[str] = []
    for line in text.splitlines():
        query = LIST_MARKER.sub("", line).strip().strip('"')
        if query and query.lower() not in seen:
            seen.add(query.lower())
            variants.append(query)
    return variants[:count]


class QueryTransformer:
    """Multi-query rewriting and HyDE. Both add a language-model call before retrieval."""

    def __init__(self, generator: Generator) -> None:
        self.generator = generator

    def multi_query(self, question: str, count: int) -> tuple[list[str], GenerationResult]:
        prompt = Prompt(
            system=MULTI_QUERY_SYSTEM,
            user=(
                f"Write {count} different search queries that could find documents answering "
                f"this question. Use different words and synonyms.\n\nQuestion: {question}"
            ),
        )
        result = self.generator.generate(prompt)
        return parse_variants(result.text, question, count), result

    def hyde(self, question: str) -> tuple[str, GenerationResult]:
        prompt = Prompt(
            system=HYDE_SYSTEM,
            user=f"Write a passage of three or four sentences answering: {question}",
        )
        result = self.generator.generate(prompt)
        return result.text.strip(), result

    def transform(
        self, question: str, multi_query: bool, hyde: bool, count: int
    ) -> QueryTransforms:
        variants: list[str] = []
        passage: str | None = None
        milliseconds = 0.0
        if multi_query:
            variants, result = self.multi_query(question, count)
            milliseconds += result.milliseconds
        if hyde:
            passage, result = self.hyde(question)
            milliseconds += result.milliseconds
        return QueryTransforms(variants=variants, hyde_passage=passage, milliseconds=milliseconds)
