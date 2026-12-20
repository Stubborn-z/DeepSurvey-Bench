"""Provider adapters for JSON responses. Secrets stay out of checkpoints."""
import asyncio
import json
import os
import random
import re
from urllib.parse import quote

import httpx

KEYS = {"openai": "OPENAI_API_KEY", "google": "GEMINI_API_KEY", "anthropic": "ANTHROPIC_API_KEY"}


def name(spec):
    return f"{spec['provider']}/{spec['model']}"


def request(spec, prompt, limit):
    provider, model = spec["provider"], spec["model"]
    temp = spec.get("temperature", 0)
    if provider not in KEYS:
        raise ValueError(f"Unknown provider {provider}")
    key = os.getenv(spec.get("key_env") or KEYS[provider])
    if not key:
        raise ValueError(f"Missing API key for {provider}")
    if provider == "openai":
        url = spec.get("base_url", "https://api.openai.com/v1").rstrip("/") + "/chat/completions"
        headers = {"Authorization": "Bearer " + key}
        body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                    temperature=temp, max_completion_tokens=limit,
                    response_format={"type": "json_object"})
    elif provider == "google":
        url = "https://generativelanguage.googleapis.com/v1beta/models/" + quote(model, safe="") + ":generateContent"
        headers = {"x-goog-api-key": key}
        body = {"contents": [{"parts": [{"text": prompt}]}],
                "generationConfig": {"temperature": temp, "maxOutputTokens": limit,
                                     "responseMimeType": "application/json"}}
    elif provider == "anthropic":
        url = "https://api.anthropic.com/v1/messages"
        headers = {"x-api-key": key, "anthropic-version": "2023-06-01"}
        body = dict(model=model, messages=[{"role": "user", "content": prompt}],
                    temperature=temp, max_tokens=limit)
    if spec.get("omit_temperature", False):
        body.get("generationConfig", body).pop("temperature", None)
    return url, headers, body


def parse(provider, data):
    if provider == "openai":
        choice = data["choices"][0]
        if choice.get("finish_reason") == "length":
            raise ValueError("Output limit reached")
        text = choice["message"]["content"]
    elif provider == "google":
        candidate = data["candidates"][0]
        if candidate.get("finishReason") == "MAX_TOKENS":
            raise ValueError("Output limit reached")
        text = "".join(p.get("text", "") for p in candidate["content"]["parts"] if not p.get("thought"))
    else:
        if data.get("stop_reason") == "max_tokens":
            raise ValueError("Output limit reached")
        text = "".join(p["text"] for p in data["content"] if p["type"] == "text")
    return json.loads(re.sub(r"^```(?:json)?\s*|\s*```$", "", text.strip(), flags=re.I))


class Client:
    def __init__(self, runtime, transport=None):
        self.runtime = runtime
        n = runtime.get("max_concurrency", 5)
        if n < 1 or runtime.get("max_retries", 3) < 0:
            raise ValueError("Invalid concurrency or retry count")
        self.gate = asyncio.Semaphore(n)
        self.http = httpx.AsyncClient(timeout=runtime.get("timeout", 180), transport=transport)

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        await self.http.aclose()

    async def ask(self, spec, prompt, check, limit=None):
        url, headers, body = request(spec, prompt, limit or self.runtime.get("max_output_tokens", 4096))
        retries = self.runtime.get("max_retries", 3)
        for attempt in range(retries + 1):
            try:
                async with self.gate:
                    resp = await self.http.post(url, headers=headers, json=body)
                resp.raise_for_status()
                answer = parse(spec["provider"], resp.json())
                check(answer)
                return answer
            except httpx.HTTPStatusError as exc:
                status = exc.response.status_code
                if status not in (408, 429) and status < 500:
                    raise RuntimeError(f"{name(spec)} HTTP {status}. Check model ID, access and input length.") from exc
                failure = f"HTTP {status}"
            except (httpx.TransportError, ValueError, KeyError, TypeError, IndexError, AttributeError) as exc:
                failure = f"transport or invalid JSON response ({type(exc).__name__})"
            if attempt == retries:
                raise RuntimeError(f"{name(spec)}: {failure} after {attempt+1} attempts")
            await asyncio.sleep(min(30, 2 ** attempt) + random.random())
