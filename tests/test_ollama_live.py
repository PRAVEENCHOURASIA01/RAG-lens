import httpx
import pytest

from rag_lens.config import GenerationSettings
from rag_lens.generation.base import Prompt
from rag_lens.generation.ollama import OllamaGenerator
from rag_lens.generation.prompt import SYSTEM_PROMPT

pytestmark = pytest.mark.ollama


@pytest.fixture(scope="module")
def generator() -> OllamaGenerator:
    settings = GenerationSettings()
    try:
        tags = httpx.get(settings.ollama_url + "/api/tags", timeout=2).json()
    except httpx.HTTPError:
        pytest.skip("Ollama is not running")
    if settings.ollama_model not in {model["name"] for model in tags.get("models", [])}:
        pytest.skip(f"{settings.ollama_model} is not pulled")
    return OllamaGenerator(settings, seed=13)


def test_local_model_cites_and_refuses(generator: OllamaGenerator) -> None:
    context = '<context>\n<chunk id="C1">The server blocks .env files.</chunk>\n</context>'
    answered = generator.generate(
        Prompt(system=SYSTEM_PROMPT, user=f"{context}\n\nQuestion: Which files are blocked?")
    )
    refused = generator.generate(
        Prompt(system=SYSTEM_PROMPT, user=f"{context}\n\nQuestion: Who wrote Hamlet?")
    )
    assert "[C1]" in answered.text
    assert refused.text.strip().startswith("I don")
