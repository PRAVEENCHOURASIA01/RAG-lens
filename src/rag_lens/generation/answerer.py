from typing import Protocol

from rag_lens.context.builder import BuiltContext
from rag_lens.generation.base import GenerationResult, Generator, Prompt
from rag_lens.generation.extractive import ExtractiveGenerator
from rag_lens.generation.prompt import build_prompt


class Answerer(Protocol):
    """Turns a question and its built context into an answer, and reports the prompt if any."""

    @property
    def name(self) -> str: ...

    def answer(
        self, question: str, context: BuiltContext
    ) -> tuple[GenerationResult, Prompt | None]: ...


class LlmAnswerer:
    """Builds the prompt and asks a language model."""

    def __init__(self, generator: Generator) -> None:
        self.generator = generator

    @property
    def name(self) -> str:
        return self.generator.name

    def answer(
        self, question: str, context: BuiltContext
    ) -> tuple[GenerationResult, Prompt | None]:
        prompt = build_prompt(question, context)
        return self.generator.generate(prompt), prompt


class ExtractiveAnswerer:
    """Copies supporting sentences; no prompt and no model."""

    def __init__(self, extractive: ExtractiveGenerator) -> None:
        self.extractive = extractive

    @property
    def name(self) -> str:
        return self.extractive.name

    def answer(
        self, question: str, context: BuiltContext
    ) -> tuple[GenerationResult, Prompt | None]:
        return self.extractive.answer(question, context), None
