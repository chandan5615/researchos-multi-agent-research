"""Provider-neutral JSON calls for the planner and claim verifier."""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.request
from typing import Any

PROVIDERS = ("openai", "anthropic", "gemini", "openrouter", "ollama-local", "ollama-cloud")
PROVIDER_LABELS = {
    "openai": "OpenAI",
    "anthropic": "Anthropic",
    "gemini": "Google Gemini",
    "openrouter": "OpenRouter",
    "ollama-local": "Ollama (local)",
    "ollama-cloud": "Ollama Cloud",
}
PROVIDER_DEFAULTS = {
    "openai": ("OPENAI_API_KEY", "OPENAI_MODEL", "gpt-6-luna"),
    "anthropic": ("ANTHROPIC_API_KEY", "ANTHROPIC_MODEL", "claude-haiku-4-5-20251001"),
    "gemini": ("GEMINI_API_KEY", "GEMINI_MODEL", "gemini-3.8-flash"),
    "openrouter": ("OPENROUTER_API_KEY", "OPENROUTER_MODEL", "openai/gpt-6-luna"),
    "ollama-local": ("", "OLLAMA_LOCAL_MODEL", "gemma4"),
    "ollama-cloud": ("OLLAMA_API_KEY", "OLLAMA_CLOUD_MODEL", "gemma4:31b"),
}
OLLAMA_LOCAL_DEFAULT_URL = "http://127.0.0.1:11434"


class ModelError(RuntimeError):
    pass


def environment_key(provider: str) -> str | None:
    if provider not in PROVIDERS:
        return None
    if provider == "ollama-local":
        return None
    names = [PROVIDER_DEFAULTS[provider][0]]
    if provider == "gemini":
        names.append("GOOGLE_API_KEY")
    return next((os.environ[name].strip() for name in names if os.environ.get(name, "").strip()), None)


def ollama_local_url() -> str:
    return os.environ.get("OLLAMA_HOST", OLLAMA_LOCAL_DEFAULT_URL).strip().rstrip("/") or OLLAMA_LOCAL_DEFAULT_URL


def model_default(provider: str) -> str:
    if provider not in PROVIDER_DEFAULTS:
        return ""
    env_name, default = PROVIDER_DEFAULTS[provider][1], PROVIDER_DEFAULTS[provider][2]
    return os.environ.get(env_name, "").strip() or default


def _post_json(url: str, headers: dict[str, str], body: dict[str, Any]) -> dict[str, Any]:
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode("utf-8"),
        headers={**headers, "Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=50) as response:
            payload = json.loads(response.read())
    except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
        raise ModelError("The selected AI provider did not return a usable response. Check its API key, model, and network connection.") from None
    if not isinstance(payload, dict):
        raise ModelError("The selected AI provider returned an invalid response.")
    return payload


def _message(provider: str, config: dict[str, str], system: str, prompt: str) -> str:
    key = config.get("api_key") or environment_key(provider)
    model = config.get("model") or model_default(provider)
    if not key and provider != "ollama-local":
        raise ModelError("Add an API key for the selected AI provider or set its environment variable.")
    if provider in {"ollama-local", "ollama-cloud"}:
        base_url = config.get("base_url") if provider == "ollama-local" else "https://ollama.com"
        base_url = str(base_url or ollama_local_url()).rstrip("/")
        headers = {"Authorization": f"Bearer {key}"} if provider == "ollama-cloud" else {}
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
            "stream": False,
        }
        if provider == "ollama-local":
            body["format"] = "json"
        payload = _post_json(f"{base_url}/api/chat", headers, body)
        return str((payload.get("message") or {}).get("content", ""))
    if provider == "openai":
        payload = _post_json(
            "https://api.openai.com/v1/responses",
            {"Authorization": f"Bearer {key}"},
            {"model": model, "instructions": system, "input": prompt, "max_output_tokens": 2200, "store": False, "text": {"format": {"type": "json_object"}}},
        )
        return str(payload.get("output_text", ""))
    if provider == "anthropic":
        payload = _post_json(
            "https://api.anthropic.com/v1/messages",
            {"x-api-key": key, "anthropic-version": "2023-06-01"},
            {"model": model, "system": system, "messages": [{"role": "user", "content": prompt}], "max_tokens": 2200},
        )
        return "\n".join(block.get("text", "") for block in payload.get("content", []) if block.get("type") == "text")
    if provider == "gemini":
        payload = _post_json(
            "https://generativelanguage.googleapis.com/v1beta/interactions",
            {"x-goog-api-key": key},
            {"model": model, "system_instruction": system, "input": prompt, "store": False, "generation_config": {"max_output_tokens": 2200}},
        )
        if isinstance(payload.get("output_text"), str):
            return payload["output_text"]
        return "\n".join(
            part.get("text", "")
            for step in payload.get("steps", []) if step.get("type") == "model_output"
            for part in step.get("content", []) if part.get("type") == "text"
        )
    if provider == "openrouter":
        payload = _post_json(
            "https://openrouter.ai/api/v1/chat/completions",
            {"Authorization": f"Bearer {key}"},
            {"model": model, "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}], "max_completion_tokens": 2200, "response_format": {"type": "json_object"}},
        )
        choices = payload.get("choices") or []
        return str((choices[0].get("message") or {}).get("content", "")) if choices else ""
    raise ModelError("Choose a supported AI provider.")


def complete_json(provider: str, config: dict[str, str], system: str, prompt: str) -> dict[str, Any]:
    """Return one JSON object or fail without inventing a provider response."""
    if provider not in PROVIDERS:
        raise ModelError("Choose a supported AI provider.")
    raw = _message(provider, config, system, prompt).strip()
    if raw.startswith("```"):
        raw = raw.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start < 0 or end < start:
        raise ModelError("The AI provider returned no JSON result.")
    try:
        result = json.loads(raw[start:end + 1])
    except json.JSONDecodeError as exc:
        raise ModelError("The AI provider returned malformed JSON.") from exc
    if not isinstance(result, dict):
        raise ModelError("The AI provider returned an unexpected result format.")
    return result
