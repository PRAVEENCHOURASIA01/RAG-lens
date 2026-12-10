import time
from urllib.parse import urlparse

import httpx

from rag_lens.config import GenerationSettings
from rag_lens.generation.base import GenerationResult, Prompt


class OllamaUnavailableError(RuntimeError):
    """Raised when the Ollama server cannot be reached or the model is missing."""


class OllamaGenerator:
    """A local model served by Ollama's ``/api/chat`` endpoint, sampled repeatably."""

    def __init__(self, settings: GenerationSettings, seed: int, client: httpx.Client | None = None):
        if urlparse(settings.ollama_url).scheme not in {"http", "https"}:
            raise ValueError("ollama_url must be an http or https URL")
        self.settings = settings
        self.seed = seed
        self.client = client or httpx.Client(timeout=settings.timeout_seconds)

    @property
    def name(self) -> str:
        return f"ollama/{self.settings.ollama_model}"

    def payload(self, prompt: Prompt) -> dict[str, object]:
        return {
            "model": self.settings.ollama_model,
            "stream": False,
            "think": self.settings.think,
            "options": {
                "temperature": self.settings.temperature,
                "seed": self.seed,
                "num_ctx": self.settings.context_window,
                "num_predict": self.settings.max_answer_tokens,
            },
            "messages": [
                {"role": "system", "content": prompt.system},
                {"role": "user", "content": prompt.user},
            ],
        }

    def generate(self, prompt: Prompt) -> GenerationResult:
        started = time.perf_counter()
        url = self.settings.ollama_url.rstrip("/") + "/api/chat"
        try:
            response = self.client.post(url, json=self.payload(prompt))
        except httpx.HTTPError as error:
            raise OllamaUnavailableError(
                f"Cannot reach Ollama at {self.settings.ollama_url}. Is `ollama serve` running?"
            ) from error
        if response.status_code == 404:
            raise OllamaUnavailableError(
                f"Model {self.settings.ollama_model} not found. Run: ollama pull "
                f"{self.settings.ollama_model}"
            )
        response.raise_for_status()
        body = response.json()
        return GenerationResult(
            text=str(body["message"]["content"]).strip(),
            model=self.name,
            prompt_tokens=body.get("prompt_eval_count"),
            completion_tokens=body.get("eval_count"),
            milliseconds=(time.perf_counter() - started) * 1000,
        )
