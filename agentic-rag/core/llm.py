"""
core/llm.py  -  Owner: M3

One LLM client for the whole team, plus JSON validation.

Usage inside an agent:

    reply = self.llm.complete(system="You are a router...", user=question)

    decision = self.llm.complete_json(
        system="Return JSON: {\"route\": \"general|knowledge|clarify\", \"summary\": \"...\"}",
        user=question,
        schema=RouteDecision,            # any class from core.contracts
    )                                    # -> a validated RouteDecision object

Setup: copy .env.example to .env and fill in LLM_BASE_URL, LLM_API_KEY,
LLM_MODEL. Works with any OpenAI-compatible API (OpenAI, Groq, Google
Gemini's OpenAI endpoint, Ollama, LM Studio). No framework is used: this is
a raw HTTP client, as the project rules require.

For tests and for working without an API key, set LLM_PROVIDER=fake or pass
FakeLLM(...) to your agent.
"""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from typing import Callable, Optional, Type, TypeVar

import config
from core.contracts import from_dict

T = TypeVar("T")


class LLMError(Exception):
    """The LLM call failed (network, auth, rate limit, bad response)."""


class LLMJSONError(LLMError):
    """The LLM answered, but not with valid JSON for the expected contract."""


# ---------------------------------------------------------------------------
# JSON validation (use this for ANY LLM-produced JSON)
# ---------------------------------------------------------------------------

_FENCE = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_json(text: str):
    """Pull the first JSON object/array out of an LLM reply.
    Handles ```json fences and extra text before/after."""
    if not text or not text.strip():
        raise LLMJSONError("Empty reply, expected JSON.")
    candidates = [m.group(1) for m in _FENCE.finditer(text)] + [text]
    for candidate in candidates:
        candidate = candidate.strip()
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            pass
        # fall back to the outermost {...} or [...]
        for open_ch, close_ch in (("{", "}"), ("[", "]")):
            start, end = candidate.find(open_ch), candidate.rfind(close_ch)
            if start != -1 and end > start:
                try:
                    return json.loads(candidate[start:end + 1])
                except json.JSONDecodeError:
                    continue
    raise LLMJSONError(f"Could not find valid JSON in reply: {text[:200]!r}")


def validate_llm_json(text: str, schema: Type[T]) -> T:
    """Parse an LLM reply into a contract object, or raise LLMJSONError."""
    data = extract_json(text)
    try:
        return from_dict(schema, data)
    except (TypeError, ValueError, KeyError, AttributeError) as exc:
        raise LLMJSONError(f"Reply does not match {schema.__name__}: {exc}") from exc


# ---------------------------------------------------------------------------
# Clients
# ---------------------------------------------------------------------------

class LLMClient:
    """Base class. Both real and fake clients count calls and tokens."""

    model: str = "unknown"

    def __init__(self) -> None:
        self.calls = 0
        self.tokens_used = 0

    def _chat(self, messages: list[dict], temperature: float, max_tokens: int, json_mode: bool) -> str:
        raise NotImplementedError

    def complete(self, user: str, system: Optional[str] = None,
                 history: Optional[list[dict]] = None,
                 temperature: Optional[float] = None,
                 max_tokens: Optional[int] = None,
                 json_mode: bool = False) -> str:
        """Send one prompt, get the text reply.
        history: optional earlier turns as [{"role": "user"|"assistant", "content": "..."}]."""
        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.extend(history or [])
        messages.append({"role": "user", "content": user})
        self.calls += 1
        return self._chat(
            messages,
            config.LLM_TEMPERATURE if temperature is None else temperature,
            max_tokens or config.LLM_MAX_TOKENS,
            json_mode,
        )

    def complete_json(self, user: str, schema: Type[T], system: Optional[str] = None,
                      retries: int = 1, **kwargs) -> T:
        """Ask for JSON and validate it against a contract class.
        On invalid JSON it asks once more, telling the model what was wrong."""
        system = (system or "") + "\nRespond with ONE valid JSON object only. No extra text."
        reply = self.complete(user, system=system.strip(), json_mode=True, **kwargs)
        for attempt in range(retries + 1):
            try:
                return validate_llm_json(reply, schema)
            except LLMJSONError as exc:
                if attempt == retries:
                    raise
                reply = self.complete(
                    f"{user}\n\nYour previous reply was invalid ({exc}). "
                    f"Return only the corrected JSON object.",
                    system=system.strip(), json_mode=True, **kwargs,
                )
        raise LLMJSONError("unreachable")


class OpenAICompatibleLLM(LLMClient):
    """Raw HTTP client for any /chat/completions endpoint."""

    def __init__(self, base_url: str = config.LLM_BASE_URL, api_key: str = config.LLM_API_KEY,
                 model: str = config.LLM_MODEL, timeout: int = config.LLM_TIMEOUT_SECONDS,
                 max_retries: int = config.LLM_MAX_RETRIES) -> None:
        super().__init__()
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.api_key = api_key
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries

    def _chat(self, messages, temperature, max_tokens, json_mode):
        body = {"model": self.model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        last_error = None
        for attempt in range(self.max_retries + 1):
            request = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                             headers=headers, method="POST")
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    data = json.loads(response.read().decode())
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode(errors="replace")[:300]
                # Some servers reject response_format: retry once without it.
                if exc.code == 400 and json_mode and "response_format" in body:
                    body.pop("response_format")
                    continue
                last_error = LLMError(f"HTTP {exc.code}: {detail}")
                if exc.code not in (429, 500, 502, 503, 504):
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                last_error = LLMError(f"Network error: {exc}")
            time.sleep(2 ** attempt)        # 1s, 2s, 4s ...
        else:
            raise last_error or LLMError("LLM request failed")

        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected response format: {str(data)[:300]}") from exc
        self.tokens_used += int((data.get("usage") or {}).get("total_tokens") or 0)
        return text


class FakeLLM(LLMClient):
    """For tests and offline work. Give it a list of replies (used in order,
    the last one repeats) or a function(messages) -> reply.

        llm = FakeLLM(['{"route": "knowledge", "summary": "rules question"}'])
    """

    model = "fake"

    def __init__(self, replies: Optional[list[str]] = None,
                 responder: Optional[Callable[[list[dict]], str]] = None) -> None:
        super().__init__()
        self.replies = list(replies or ["{}"])
        self.responder = responder
        self.prompts: list[list[dict]] = []      # inspect what agents sent

    def _chat(self, messages, temperature, max_tokens, json_mode):
        self.prompts.append(messages)
        reply = self.responder(messages) if self.responder else (
            self.replies.pop(0) if len(self.replies) > 1 else self.replies[0])
        self.tokens_used += sum(len(m["content"].split()) for m in messages) + len(reply.split())
        return reply


# ---------------------------------------------------------------------------
# Shared instance
# ---------------------------------------------------------------------------

_shared: Optional[LLMClient] = None


def get_llm() -> LLMClient:
    """The one client the app uses (created on first use)."""
    global _shared
    if _shared is None:
        _shared = FakeLLM() if config.LLM_PROVIDER == "fake" else OpenAICompatibleLLM()
    return _shared


def set_llm(client: LLMClient) -> None:
    """Swap the shared client (e.g. a FakeLLM in tests)."""
    global _shared
    _shared = client
