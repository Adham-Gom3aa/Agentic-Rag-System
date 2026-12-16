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
import os
import re
import threading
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

    def _chat(self, messages, temperature, max_tokens, json_mode):
        body = {"model": self.model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        effort = os.getenv("LLM_REASONING_EFFORT", "minimal").strip()
        if effort:
            body["reasoning_effort"] = effort
        if json_mode:
            body["response_format"] = {"type": "json_object"}
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"

        started = time.perf_counter()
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
                print(f"[llm] attempt {attempt} HTTP {exc.code} after "
                      f"{time.perf_counter() - started:.1f}s")
                # Some servers reject response_format: retry once without it.
                if exc.code == 400 and "reasoning_effort" in body:
                    print(f"[llm] server rejected reasoning_effort, retrying without it: {detail[:150]}")
                    body.pop("reasoning_effort")
                    continue
                if exc.code == 400 and json_mode and "response_format" in body:
                    body.pop("response_format")
                    continue
                if exc.code in (429, 500, 502, 503, 504):
                    print(f"[llm] HTTP {exc.code}, retrying (attempt {attempt})")
                last_error = LLMError(f"HTTP {exc.code}: {detail}")
                if exc.code not in (429, 500, 502, 503, 504):
                    raise last_error from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                print(f"[llm] attempt {attempt} network error after "
                      f"{time.perf_counter() - started:.1f}s: {exc}")
                last_error = LLMError(f"Network error: {exc}")
            time.sleep(2 ** attempt)        # 1s, 2s, 4s ...
        else:
            raise last_error or LLMError("LLM request failed")

        try:
            text = data["choices"][0]["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"Unexpected response format: {str(data)[:300]}") from exc
        usage = data.get("usage") or {}
        self.tokens_used += int(usage.get("total_tokens") or 0)
        print(f"[llm] {time.perf_counter() - started:.1f}s | model={self.model} | "
              f"prompt_tokens={usage.get('prompt_tokens')} | "
              f"completion_tokens={usage.get('completion_tokens')}")
        return text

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
        started = time.perf_counter()
        prompt_chars = sum(len(m["content"]) for m in messages)
        reply = self._chat(
            messages,
            config.LLM_TEMPERATURE if temperature is None else temperature,
            max_tokens or config.LLM_MAX_TOKENS,
            json_mode,
        )
        print(f"[llm] {time.perf_counter() - started:.1f}s | prompt_chars={prompt_chars} | "
              f"reply_chars={len(reply)} | system={(system or '')[:40]!r}")
        return reply
    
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
                print(f"[llm] invalid JSON for {schema.__name__}, attempt {attempt}: {exc}")
                if attempt == retries:
                    raise
                reply = self.complete(
                    f"{user}\n\nYour previous reply was invalid ({exc}). "
                    f"Return only the corrected JSON object.",
                    system=system.strip(), json_mode=True, **kwargs,
                )
        raise LLMJSONError("unreachable")


def _load_api_keys() -> list:
    """LLM_API_KEYS=key1,key2,key3 (falls back to the single LLM_API_KEY)."""
    raw = os.getenv("LLM_API_KEYS") or getattr(config, "LLM_API_KEYS", "") or ""
    if isinstance(raw, (list, tuple)):
        raw = ",".join(raw)
    keys = [k.strip() for k in raw.split(",") if k.strip()]
    if not keys and config.LLM_API_KEY:
        keys = [config.LLM_API_KEY]
    return keys


class _HTTPFailure(LLMError):
    """One request failed. code 0 means a network error or timeout."""

    def __init__(self, code: int, detail: str) -> None:
        super().__init__(f"HTTP {code}: {detail}" if code else detail)
        self.code = code


class OpenAICompatibleLLM(LLMClient):
    """Raw HTTP client for any /chat/completions endpoint, with several API keys."""

    def __init__(self, base_url: str = config.LLM_BASE_URL, api_key: str = config.LLM_API_KEY,
                 model: str = config.LLM_MODEL, timeout: int = config.LLM_TIMEOUT_SECONDS,
                 max_retries: int = config.LLM_MAX_RETRIES, api_keys=None) -> None:
        super().__init__()
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.keys = list(api_keys) if api_keys else (_load_api_keys() or [api_key or ""])
        self.model = model
        self.timeout = timeout
        self.max_retries = max_retries
        self.hedge = os.getenv("LLM_HEDGE", "0").strip() == "1" and len(self.keys) > 1
        self._next = 0
        self._lock = threading.Lock()
        self._cooldown = {}            # key -> time until which it is skipped
        print(f"[llm] {len(self.keys)} API key(s), racing={'on' if self.hedge else 'off'}")

    # ---- key handling ---------------------------------------------------
    def _ordered_keys(self) -> list:
        """Round-robin start; keys that are cooling down go last."""
        with self._lock:
            start = self._next
            self._next = (self._next + 1) % len(self.keys)
        ordered = self.keys[start:] + self.keys[:start]
        now = time.time()
        ready = [k for k in ordered if self._cooldown.get(k, 0) <= now]
        cooling = [k for k in ordered if self._cooldown.get(k, 0) > now]
        return ready + cooling

    def _send(self, key: str, body: dict) -> dict:
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(),
                                         headers=headers, method="POST")
        try:
            with urllib.request.urlopen(request, timeout=self.timeout) as response:
                return json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            raise _HTTPFailure(exc.code, exc.read().decode(errors="replace")[:300]) from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            raise _HTTPFailure(0, f"Network error: {exc}") from exc

    def _send_raced(self, keys: list, body: dict) -> dict:
        """Send the same request with two keys at once; the first good answer wins."""
        from concurrent.futures import ThreadPoolExecutor, as_completed
        pool = ThreadPoolExecutor(max_workers=2)
        futures = [pool.submit(self._send, key, dict(body)) for key in keys[:2]]
        error = None
        try:
            for future in as_completed(futures):
                try:
                    return future.result()
                except LLMError as exc:
                    error = exc
            raise error
        finally:
            pool.shutdown(wait=False)

    def _post_with_failover(self, keys: list, body: dict) -> dict:
        last_error = None
        for round_number in range(self.max_retries + 1):
            for index, key in enumerate(keys):
                while True:        # lets us retry the same key after fixing the request
                    try:
                        if self.hedge and round_number == 0 and index == 0:
                            return self._send_raced(keys, body)
                        return self._send(key, body)
                    except _HTTPFailure as exc:
                        if exc.code == 400 and "reasoning_effort" in body:
                            print(f"[llm] server rejected reasoning_effort, retrying without it: {exc}")
                            body.pop("reasoning_effort")
                            continue
                        if exc.code == 400 and "response_format" in body:
                            body.pop("response_format")
                            continue
                        last_error = exc
                        if exc.code in (401, 403):
                            print(f"[llm] key #{self.keys.index(key) + 1} rejected (HTTP {exc.code}), "
                                  f"skipping it for an hour")
                            self._cooldown[key] = time.time() + 3600
                        elif exc.code == 429:
                            print(f"[llm] key #{self.keys.index(key) + 1} rate limited, "
                                  f"switching key for 30s")
                            self._cooldown[key] = time.time() + 30
                        elif exc.code in (0, 500, 502, 503, 504):
                            print(f"[llm] key #{self.keys.index(key) + 1} failed ({exc}), trying next key")
                        else:
                            raise          # other 4xx: the request itself is wrong
                        break              # go to the next key
            time.sleep(2 ** round_number)  # all keys failed: wait 1s, 2s, 4s ...
        raise last_error or LLMError("LLM request failed")

    # ---- the one method the rest of the app uses ------------------------
    def _chat(self, messages, temperature, max_tokens, json_mode):
        body = {"model": self.model, "messages": messages,
                "temperature": temperature, "max_tokens": max_tokens}
        effort = os.getenv("LLM_REASONING_EFFORT", "minimal").strip()
        if effort:
            body["reasoning_effort"] = effort
        if json_mode:
            body["response_format"] = {"type": "json_object"}

        data = self._post_with_failover(self._ordered_keys(), body)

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
