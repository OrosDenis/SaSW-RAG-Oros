from __future__ import annotations

from typing import Any, Iterable

import requests


class OllamaError(RuntimeError):
    pass


class OllamaClient:

    def __init__(self, base_url: str = "http://localhost:11434"):
        self.base_url = base_url.rstrip("/")

    def list_models(self) -> list[str]:
        try:
            response = requests.get(f"{self.base_url}/api/tags", timeout=8)
            response.raise_for_status()
            payload = response.json()
        except requests.RequestException as exc:
            raise OllamaError(
                f"Cannot reach Ollama at {self.base_url}. Start Ollama and try again. Details: {exc}"
            ) from exc
        models = payload.get("models", [])
        if not isinstance(models, list):
            raise OllamaError("Ollama returned an unexpected model-list response from /api/tags.")
        names = {
            str(item.get("name", "")).strip()
            for item in models
            if isinstance(item, dict) and str(item.get("name", "")).strip()
        }
        return sorted(names, key=str.casefold)

    def embed(self, texts: Iterable[str], model: str) -> list[list[float]]:
        values = list(texts)
        if not values:
            return []
        try:
            response = requests.post(
                f"{self.base_url}/api/embed",
                json={"model": model, "input": values},
                timeout=180,
            )
            response.raise_for_status()
            payload = response.json()
            vectors = payload.get("embeddings")
            if not isinstance(vectors, list) or len(vectors) != len(values):
                raise OllamaError(
                    "Ollama returned an unexpected embedding response. Check that the embedding model is installed."
                )
            return vectors
        except requests.RequestException as exc:
            detail = getattr(exc.response, "text", "") if getattr(exc, "response", None) else str(exc)
            raise OllamaError(f"Embedding request failed for '{model}': {detail}") from exc

    def chat(self, model: str, messages: list[dict[str, str]]) -> str:
        try:
            response = requests.post(
                f"{self.base_url}/api/chat",
                json={
                    "model": model,
                    "messages": messages,
                    "stream": False,
                    "options": {"temperature": 0.2, "num_ctx": 8192},
                },
                timeout=300,
            )
            response.raise_for_status()
            payload: dict[str, Any] = response.json()
            return str(payload.get("message", {}).get("content", "")).strip()
        except requests.RequestException as exc:
            detail = getattr(exc.response, "text", "") if getattr(exc, "response", None) else str(exc)
            raise OllamaError(f"Chat request failed for '{model}': {detail}") from exc
