from typing import Protocol

from rag_lens.schema import StrictModel

REFUSAL = "I don't know."


class Prompt(StrictModel):
    """The exact messages sent to a model."""

    system: str
    user: str


class GenerationResult(StrictModel):
    text: str
    model: str
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    milliseconds: float


class Generator(Protocol):
    """Produces text from a prompt."""

    @property
    def name(self) -> str: ...

    def generate(self, prompt: Prompt) -> GenerationResult: ...


def is_refusal(answer: str) -> bool:
    """True when the answer is the agreed refusal sentence (case and quotes normalized)."""
    normalized = answer.strip().replace("\u2019", "'").lower().rstrip(".")
    return normalized == REFUSAL.lower().rstrip(".")
