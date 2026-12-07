"""Free-tier LLM clients (Gemini, Groq) that return parsed JSON objects."""
from __future__ import annotations

import json
import logging
import re
import time
from typing import Protocol, Sequence

import requests
from google import genai
from google.genai import types

from .config import LlmConfig, Secrets

log = logging.getLogger(__name__)

GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
GROQ_URL = "https://api.groq.com/openai/v1/chat/completions"
RETRY_STATUSES = frozenset({429, 500, 502, 503, 504})  # overload / rate limit / transient server errors
RETRY_DELAYS = (5, 15)       # seconds to wait before the 2nd and 3rd attempts
MAX_RETRY_AFTER = 60         # cap on a server-requested Retry-After
_sleep = time.sleep          # patched in tests


class LlmError(RuntimeError):
    """Raised when no provider returned usable JSON."""

    def __init__(self, message: str, *, status_code: int | None = None) -> None:
        super().__init__(message)
        self.status_code = status_code


class JsonLlm(Protocol):
    """Anything that turns a prompt into a JSON object."""

    name: str

    def complete_json(self, prompt: str) -> dict:
        """Return the model's reply parsed as a JSON object."""


def parse_json_object(text: str) -> dict:
    """Parse a JSON object from model output, tolerating ```json fences."""
    cleaned = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", text.strip())
    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise LlmError(f"model did not return valid JSON: {exc.msg}") from None
    if not isinstance(data, dict):
        raise LlmError("model returned JSON but not an object")
    return data


def _retry_wait(resp, default: int) -> int:
    """Seconds to wait: the server's Retry-After when given (capped), otherwise the default."""
    try:
        headers = getattr(resp, "headers", None)
        if headers is None:
            headers = getattr(getattr(resp, "response", None), "headers", {})
        return min(int(headers.get("Retry-After", default)), MAX_RETRY_AFTER)
    except (AttributeError, TypeError, ValueError):
        return default


def _gemini_error_status(exc: Exception) -> int | None:
    status = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    try:
        return int(status) if status is not None else None
    except (TypeError, ValueError):
        return None


def _gemini_error_fields(exc: Exception) -> dict:
    """Return useful error details without exposing request or response headers."""
    fields = {
        key: value
        for key in ("message", "details", "errors", "status", "code")
        if (value := getattr(exc, key, None)) is not None
    }
    response = getattr(exc, "response", None)
    if response is not None:
        for key in ("status_code", "status", "text", "data"):
            value = getattr(response, key, None)
            if value is not None:
                fields[f"response.{key}"] = value
    return fields


def _is_network_error(exc: Exception) -> bool:
    return (
        isinstance(exc, (requests.RequestException, TimeoutError, ConnectionError))
        or type(exc).__module__.startswith("httpx")
    )


def _post(session: requests.Session, url: str, provider: str, **kwargs) -> dict:
    """POST and return JSON, retrying overloads and network blips.

    Errors never include headers (where keys live).
    """
    attempts = len(RETRY_DELAYS) + 1
    for attempt in range(1, attempts + 1):
        resp = None
        try:
            resp = session.post(url, timeout=120, **kwargs)
            error = None if resp.status_code == 200 else f"{provider} HTTP {resp.status_code}: {resp.text[:300]}"
        except requests.RequestException as exc:
            error = f"{provider}: network error ({type(exc).__name__})"
        if error is None:
            return resp.json()
        retryable = resp is None or resp.status_code in RETRY_STATUSES
        if not retryable or attempt == attempts:
            raise LlmError(error if attempt == 1 else f"{error} (after {attempt} attempts)")
        wait = _retry_wait(resp, RETRY_DELAYS[attempt - 1])
        log.info("%s; retrying in %ss (attempt %d/%d)", error.split(":")[0], wait, attempt + 1, attempts)
        _sleep(wait)
    raise AssertionError("unreachable")


class GeminiClient:
    """Google Gemini via AI Studio API key (free tier)."""

    def __init__(
        self,
        api_key: str,
        model: str,
        temperature: float,
        session: requests.Session | None = None,
        *,
        sdk_client=None,
    ) -> None:
        if sdk_client is None:
            if not api_key:
                raise LlmError("GEMINI_API_KEY is not set")
            sdk_client = genai.Client(api_key=api_key)
        self._model = model
        self._temperature = temperature
        self._client = sdk_client
        self.name = f"gemini:{model}"

    def complete_json(self, prompt: str) -> dict:
        """Call the GenAI SDK in JSON mode with transient-error backoff."""
        return self._complete_json(prompt)

    def complete_structured_json(self, prompt: str, response_schema) -> dict:
        """Prefer provider-enforced schema, falling back to validated JSON mode on HTTP 400."""
        try:
            return self._complete_json(prompt, response_schema=response_schema)
        except LlmError as exc:
            if exc.status_code != 400:
                raise
            log.warning(
                "%s rejected the structured response schema (HTTP 400); retrying in JSON mode",
                self.name,
            )
            return self._complete_json(prompt)

    def _complete_json(self, prompt: str, response_schema=None) -> dict:
        for attempt in range(1, len(RETRY_DELAYS) + 2):
            try:
                config = {
                    "response_mime_type": "application/json",
                    "temperature": self._temperature,
                }
                if response_schema is not None:
                    config["response_schema"] = response_schema
                response = self._client.models.generate_content(
                    model=self._model,
                    contents=prompt,
                    config=types.GenerateContentConfig(**config),
                )
                text = response.text
                if not isinstance(text, str) or not text.strip():
                    raise LlmError(f"{self.name}: model returned no text")
                return parse_json_object(text)
            except LlmError:
                raise
            except Exception as exc:
                status = _gemini_error_status(exc)
                if status == 400:
                    log.error(
                        "%s received HTTP 400: %s; response_fields=%s",
                        self.name,
                        str(exc),
                        _gemini_error_fields(exc),
                    )
                retryable = status in RETRY_STATUSES or _is_network_error(exc)
                if not retryable or attempt == len(RETRY_DELAYS) + 1:
                    error = f"HTTP {status}" if status is not None else type(exc).__name__
                    suffix = f" (after {attempt} attempts)" if attempt > 1 else ""
                    raise LlmError(
                        f"{self.name}: request failed ({error}){suffix}",
                        status_code=status,
                    ) from None
                wait = _retry_wait(exc, RETRY_DELAYS[attempt - 1])
                log.info(
                    "%s request failed; retrying in %ss (attempt %d/%d)",
                    self.name,
                    wait,
                    attempt + 1,
                    len(RETRY_DELAYS) + 1,
                )
                _sleep(wait)
        raise AssertionError("unreachable")


class GroqClient:
    """Groq OpenAI-compatible chat completions (free tier)."""

    name = "groq"

    def __init__(self, api_key: str, model: str, temperature: float, session: requests.Session) -> None:
        self._key, self._model, self._temperature, self._session = api_key, model, temperature, session

    def complete_json(self, prompt: str) -> dict:
        """Call chat completions in JSON-object mode."""
        data = _post(
            self._session, GROQ_URL, self.name,
            headers={"Authorization": f"Bearer {self._key}"},
            json={
                "model": self._model,
                "temperature": self._temperature,
                "response_format": {"type": "json_object"},
                "messages": [{"role": "user", "content": prompt}],
            },
        )
        try:
            text = data["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError):
            raise LlmError(f"groq: unexpected response shape {str(data)[:200]}") from None
        return parse_json_object(text)


class FallbackLlm:
    """Tries each provider in order and returns the first good answer."""

    def __init__(self, clients: Sequence[JsonLlm]) -> None:
        self.clients = list(clients)
        self.name = "+".join(c.name for c in self.clients) or "none"
        self.last_used: str | None = None  # client that produced the most recent answer

    def complete_json(self, prompt: str) -> dict:
        """First successful provider wins; raises LlmError if all fail."""
        errors = []
        for client in self.clients:
            try:
                result = client.complete_json(prompt)
                self.last_used = client.name
                return result
            except LlmError as exc:
                log.warning("%s failed: %s", client.name, exc)
                errors.append(str(exc))
        raise LlmError(("all LLM providers failed: " + " | ".join(errors)) if errors else "no LLM configured")

    def complete_structured_json(self, prompt: str, response_schema) -> dict:
        """Prefer provider-enforced structured output while retaining fallback order."""
        errors = []
        for client in self.clients:
            try:
                structured_call = getattr(client, "complete_structured_json", None)
                result = (
                    structured_call(prompt, response_schema)
                    if structured_call is not None
                    else client.complete_json(prompt)
                )
                self.last_used = client.name
                return result
            except LlmError as exc:
                log.warning("%s failed: %s", client.name, exc)
                errors.append(str(exc))
        raise LlmError(
            ("all structured LLM providers failed: " + " | ".join(errors))
            if errors else "no LLM configured"
        )


def build_gemini_llm(
    api_key: str,
    models: Sequence[str],
    temperature: float = 0.4,
    *,
    sdk_client=None,
) -> FallbackLlm:
    """Create a Gemini-only JSON client chain sharing one google-genai client."""
    model_names = list(dict.fromkeys(model for model in models if model))
    if not model_names:
        raise LlmError("no Gemini model configured")
    if sdk_client is None:
        if not api_key:
            raise LlmError("GEMINI_API_KEY is not set")
        sdk_client = genai.Client(api_key=api_key)
    return FallbackLlm([
        GeminiClient(
            api_key,
            model,
            temperature,
            sdk_client=sdk_client,
        )
        for model in model_names
    ])


def build_llm(config: LlmConfig, secrets: Secrets, session: requests.Session) -> FallbackLlm | None:
    """Create the provider chain from config + available keys; None if no key is set."""
    def gemini() -> list[JsonLlm]:
        models = (config.gemini_model, *config.gemini_fallback_models)
        return build_gemini_llm(
            secrets.gemini_api_key, models, config.temperature
        ).clients

    def groq() -> list[JsonLlm]:
        return [GroqClient(secrets.groq_api_key, config.groq_model, config.temperature, session)]

    available = {
        "gemini": gemini if secrets.gemini_api_key else list,
        "groq": groq if secrets.groq_api_key else list,
    }
    clients = [c for provider in config.providers for c in available[provider]()]
    return FallbackLlm(clients) if clients else None
