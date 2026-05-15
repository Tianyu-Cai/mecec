from __future__ import annotations

import requests


class OllamaClient:
    def __init__(self, host: str, model: str, timeout: int):
        self.host = host.rstrip("/")
        self.model = model
        self.timeout = timeout
        self.session = requests.Session()

    def chat(self, messages: list[dict], num_ctx: int, num_predict: int, temperature: float, top_p: float) -> str | None:
        payload = {
            "model": self.model,
            "messages": messages,
            "think": False,
            "stream": False,
            "keep_alive": "30m",
            "options": {
                "num_ctx": num_ctx,
                "num_predict": num_predict,
                "temperature": temperature,
                "top_p": top_p,
                "repeat_penalty": 1.05,
            },
        }

        url = f"{self.host}/api/chat"
        response = self.session.post(url, json=payload, timeout=self.timeout)
        response.raise_for_status()
        result = response.json()
        message = result.get("message") or {}
        content = str(message.get("content", "")).strip()
        return content or None
