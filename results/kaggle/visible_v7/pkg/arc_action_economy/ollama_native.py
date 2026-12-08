"""Ollama native-API transport with think:false support.

The OpenAI-compatible endpoint (/v1) ignores `think`, so thinking-capable
models (gemma4, qwen3.8) burn their token budget on reasoning. The native
/api/chat honors think=false. This shim exposes the same client surface the
agents use (client.chat.completions.create(...)) and translates:
  - OpenAI content arrays -> plain text + images[] (bare base64)
  - max_tokens/temperature -> options {num_predict, temperature}
  - response -> object with .choices[0].message.content and .usage
"""

from __future__ import annotations

from dataclasses import dataclass

import requests


@dataclass
class _Usage:
    prompt_tokens: int
    completion_tokens: int


@dataclass
class _Message:
    content: str


@dataclass
class _Choice:
    message: _Message


@dataclass
class _Response:
    choices: list[_Choice]
    usage: _Usage


class _Completions:
    def __init__(self, base_url: str, think: bool, keep_alive: str = "30m"):
        self.base_url = base_url
        self.think = think
        self.keep_alive = keep_alive

    def create(self, model: str, messages: list[dict], max_tokens: int = 1024,
               temperature: float = 0.2, **_ignored) -> _Response:
        native_msgs = []
        for m in messages:
            content = m["content"]
            if isinstance(content, str):
                native_msgs.append({"role": m["role"], "content": content})
                continue
            texts, images = [], []
            for part in content:
                if part.get("type") == "text":
                    texts.append(part["text"])
                elif part.get("type") == "image_url":
                    url = part["image_url"]["url"]
                    images.append(url.split("base64,", 1)[1] if "base64," in url else url)
            msg = {"role": m["role"], "content": "\n".join(texts)}
            if images:
                msg["images"] = images
            native_msgs.append(msg)

        resp = requests.post(
            f"{self.base_url}/api/chat",
            json={
                "model": model,
                "messages": native_msgs,
                "stream": False,
                "think": self.think,
                # Long runs otherwise let the model expire mid-sweep; each
                # reload of a ~18 GB model costs ~60-90 s and masquerades as
                # slow inference (mis-diagnosed once — see findings F5).
                "keep_alive": self.keep_alive,
                "options": {"num_predict": max_tokens, "temperature": temperature},
            },
            timeout=600,
        )
        resp.raise_for_status()
        d = resp.json()
        return _Response(
            choices=[_Choice(_Message(d["message"].get("content", "")))],
            usage=_Usage(d.get("prompt_eval_count", 0), d.get("eval_count", 0)),
        )


class _Chat:
    def __init__(self, base_url: str, think: bool, keep_alive: str):
        self.completions = _Completions(base_url, think, keep_alive)


class OllamaNativeClient:
    """Drop-in replacement for the OpenAI client, using ollama's native API."""

    def __init__(self, base_url: str = "http://127.0.0.1:11434", think: bool = False,
                 keep_alive: str = "30m"):
        self.chat = _Chat(base_url, think, keep_alive)
