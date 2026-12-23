"""Step 6 - Generation with a local open-source LLM served by Ollama."""
from __future__ import annotations

import json
from typing import Iterator

import requests


class OllamaLLM:
    def __init__(self, model: str, base_url: str = "http://localhost:11434", temperature: float = 0.1, timeout: int = 300):
        self.model = model
        self.base_url = base_url.rstrip("/")
        self.temperature = temperature
        self.timeout = timeout

    def _payload(self, messages: list[dict], stream: bool) -> dict:
        return {"model": self.model, "messages": messages, "stream": stream,
                "options": {"temperature": self.temperature}}

    def chat(self, messages: list[dict]) -> str:
        r = requests.post(f"{self.base_url}/api/chat", json=self._payload(messages, False), timeout=self.timeout)
        r.raise_for_status()
        return r.json()["message"]["content"]

    def stream(self, messages: list[dict]) -> Iterator[str]:
        with requests.post(f"{self.base_url}/api/chat", json=self._payload(messages, True),
                           stream=True, timeout=self.timeout) as r:
            r.raise_for_status()
            for line in r.iter_lines():
                if not line:
                    continue
                data = json.loads(line)
                if data.get("done"):
                    break
                yield data.get("message", {}).get("content", "")
