#!/usr/bin/env python3
"""
Reusable, disk-cached multi-provider LLM client (gemini | openai | groq | anthropic).

Configuration is loaded from the project's .env file via python-dotenv.
Provider SDKs are imported lazily only when a real API call is executed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
import hashlib
import json
import logging
import os
from pathlib import Path
import random
import re
import sqlite3
import threading
import time
from typing import Any, Optional

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

CACHE_DB = PROJECT_ROOT / "cache" / "llm_cache.db"
SUPPORTED_PROVIDERS = ("gemini", "openai", "groq", "anthropic")
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_ATTEMPTS = 6
BACKOFF_BASE_S = 2.0
BACKOFF_CAP_S = 60.0
DEFAULT_MIN_INTERVAL_S = 4.5
RATE_LIMIT_BACKOFF_BASE_S = 15.0
RATE_LIMIT_BACKOFF_CAP_S = 65.0

logger = logging.getLogger("llm_client")
if not logger.handlers and not logging.getLogger().handlers:
    _handler = logging.StreamHandler()
    _handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s"))
    logger.addHandler(_handler)
    logger.setLevel(logging.INFO)

_CACHE_LOCK = threading.Lock()
_RATE_LOCK = threading.Lock()
_LAST_CALL_TS: Optional[float] = None
_MODELS_NO_SAMPLING: set[tuple[str, str]] = set()


class NonRetryableAPIError(RuntimeError):
    """Raised immediately for non-retryable 4xx provider errors."""

    def __init__(self, message: str, status_code: Optional[int] = None):
        super().__init__(message)
        self.status_code = status_code


def _resolve_config(model: str | None) -> tuple[str, str, Optional[str], bool]:
    """Resolve provider, model, optional thinking level, and cache toggle from env."""
    provider = (os.getenv("LLM_PROVIDER") or "gemini").strip().lower()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported LLM_PROVIDER={provider!r}. Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
        )

    resolved_model = (model if model is not None else os.getenv("LLM_MODEL", "")).strip()
    if not resolved_model:
        raise ValueError(
            "LLM_MODEL is not set. Set LLM_MODEL in .env (exact model name for your provider)."
        )

    thinking_raw = (os.getenv("LLM_THINKING_LEVEL") or "").strip()
    thinking_level = thinking_raw.upper() if thinking_raw else None

    cache_env = (os.getenv("LLM_CACHE") or "on").strip().lower()
    cache_enabled = cache_env != "off"
    return provider, resolved_model, thinking_level, cache_enabled


def _is_placeholder_key(val: str) -> bool:
    low = val.strip().lower()
    if not low:
        return True
    if low in {"your_gemini_api_key_here", "your_api_key_here", "changeme", "replace_me", "none", "null"}:
        return True
    return (low.startswith("your_") and low.endswith("_here")) or (low.startswith("<") and low.endswith(">"))


def _get_api_key(provider: str) -> str:
    """Return the required API key for provider without ever logging or printing it."""
    if provider == "gemini":
        gem_key = (os.getenv("GEMINI_API_KEY") or "").strip()
        goog_key = (os.getenv("GOOGLE_API_KEY") or "").strip()
        key = gem_key if not _is_placeholder_key(gem_key) else goog_key
        if _is_placeholder_key(key):
            raise RuntimeError(
                "Missing GEMINI_API_KEY. Copy .env.example to .env and add your own key from Google AI Studio."
            )
        return key
    env_var = {
        "openai": "OPENAI_API_KEY",
        "groq": "GROQ_API_KEY",
        "anthropic": "ANTHROPIC_API_KEY",
    }[provider]
    key = (os.getenv(env_var) or "").strip()
    if _is_placeholder_key(key):
        raise RuntimeError(f"Missing {env_var} in environment/.env.")
    return key


def _make_cache_key(
    provider: str,
    model: str,
    system_prompt: str,
    prompt: str,
    json_mode: bool,
    thinking_level: Optional[str],
) -> str:
    payload = [
        provider,
        model,
        system_prompt,
        prompt,
        bool(json_mode),
        thinking_level,
    ]
    serialized = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def _connect_cache(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), timeout=30.0)
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS llm_cache (
            key TEXT PRIMARY KEY,
            provider TEXT NOT NULL,
            model TEXT NOT NULL,
            response TEXT NOT NULL,
            created_at TEXT NOT NULL,
            prompt_tokens INTEGER,
            completion_tokens INTEGER
        )
        """
    )
    return conn


def _cache_get(db_path: Path, key: str) -> Optional[tuple[str, Optional[int], Optional[int]]]:
    with _CACHE_LOCK:
        conn = _connect_cache(db_path)
        try:
            row = conn.execute(
                "SELECT response, prompt_tokens, completion_tokens FROM llm_cache WHERE key = ?",
                (key,),
            ).fetchone()
            if row is None:
                return None
            return row[0], row[1], row[2]
        finally:
            conn.close()


def _cache_put(
    db_path: Path,
    key: str,
    provider: str,
    model: str,
    response: str,
    usage: dict[str, Any],
) -> None:
    if not isinstance(response, str) or not response.strip():
        return
    created_at = datetime.now(timezone.utc).isoformat()
    prompt_tokens = usage.get("prompt_tokens")
    completion_tokens = usage.get("completion_tokens")
    with _CACHE_LOCK:
        conn = _connect_cache(db_path)
        try:
            conn.execute(
                """
                INSERT OR REPLACE INTO llm_cache
                    (key, provider, model, response, created_at, prompt_tokens, completion_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (key, provider, model, response, created_at, prompt_tokens, completion_tokens),
            )
            conn.commit()
        finally:
            conn.close()


def _build_request_params(
    provider: str,
    model: str,
    system_prompt: str,
    prompt: str,
    json_mode: bool,
    thinking_level: Optional[str] = None,
    omit_sampling: bool = False,
) -> dict[str, Any]:
    """Build provider-specific request kwargs without performing any network call."""
    # Note: temperature=0 is not fully deterministic across hardware/batches;
    # reproducibility comes from the disk cache.
    skip_sampling = omit_sampling or ((provider, model) in _MODELS_NO_SAMPLING)

    if provider == "gemini":
        config: dict[str, Any] = {}
        if system_prompt:
            config["system_instruction"] = system_prompt
        if json_mode:
            config["response_mime_type"] = "application/json"
        if not model.lower().startswith("gemini-3.5") and not skip_sampling:
            config["temperature"] = 0
        if thinking_level:
            config["thinking_config"] = {"thinking_level": thinking_level}
        return {"model": model, "contents": prompt, "config": config}

    if provider in ("openai", "groq"):
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})
        params: dict[str, Any] = {"model": model, "messages": messages}
        if not skip_sampling:
            params["temperature"] = 0
        if json_mode:
            params["response_format"] = {"type": "json_object"}
        return params

    if provider == "anthropic":
        sys_text = system_prompt
        if json_mode:
            json_note = "Return ONLY a valid JSON object. Do not include markdown fences or extra commentary."
            sys_text = f"{sys_text}\n\n{json_note}".strip() if sys_text else json_note
        params = {
            "model": model,
            "max_tokens": 4096,
            "messages": [{"role": "user", "content": prompt}],
        }
        if sys_text:
            params["system"] = sys_text
        if not skip_sampling:
            params["temperature"] = 0
        return params

    raise ValueError(f"Unsupported provider: {provider}")


def _call_gemini(
    model: str,
    system_prompt: str,
    prompt: str,
    json_mode: bool,
    thinking_level: Optional[str],
) -> tuple[str, dict[str, Any]]:
    from google import genai
    from google.genai import types

    api_key = _get_api_key("gemini")
    req = _build_request_params(
        "gemini", model, system_prompt, prompt, json_mode, thinking_level=thinking_level
    )
    cfg_dict = dict(req["config"])
    if "thinking_config" in cfg_dict:
        tl = cfg_dict["thinking_config"]["thinking_level"]
        allowed = {m.name for m in types.ThinkingLevel if m.name != "THINKING_LEVEL_UNSPECIFIED"}
        if tl not in allowed:
            raise ValueError(
                f"Invalid LLM_THINKING_LEVEL={tl!r}. Allowed values: {', '.join(sorted(allowed))}."
            )
        cfg_dict["thinking_config"] = types.ThinkingConfig(thinking_level=tl)

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=req["model"],
        contents=req["contents"],
        config=types.GenerateContentConfig(**cfg_dict) if cfg_dict else None,
    )
    text = getattr(resp, "text", None) or ""
    um = getattr(resp, "usage_metadata", None)
    usage = {
        "prompt_tokens": getattr(um, "prompt_token_count", None) if um else None,
        "completion_tokens": getattr(um, "candidates_token_count", None) if um else None,
    }
    return text, usage


def _call_openai_compat(
    provider: str,
    model: str,
    system_prompt: str,
    prompt: str,
    json_mode: bool,
) -> tuple[str, dict[str, Any]]:
    from openai import OpenAI

    api_key = _get_api_key(provider)
    req = _build_request_params(provider, model, system_prompt, prompt, json_mode)
    client_kwargs: dict[str, Any] = {"api_key": api_key}
    if provider == "groq":
        client_kwargs["base_url"] = GROQ_BASE_URL
    client = OpenAI(**client_kwargs)
    resp = client.chat.completions.create(**req)
    text = (resp.choices[0].message.content or "") if resp.choices else ""
    u = getattr(resp, "usage", None)
    usage = {
        "prompt_tokens": getattr(u, "prompt_tokens", None) if u else None,
        "completion_tokens": getattr(u, "completion_tokens", None) if u else None,
    }
    return text, usage


def _call_anthropic(
    model: str,
    system_prompt: str,
    prompt: str,
    json_mode: bool,
) -> tuple[str, dict[str, Any]]:
    from anthropic import Anthropic

    api_key = _get_api_key("anthropic")
    req = _build_request_params("anthropic", model, system_prompt, prompt, json_mode)
    client = Anthropic(api_key=api_key)
    resp = client.messages.create(**req)
    parts = [getattr(block, "text", "") for block in getattr(resp, "content", []) if getattr(block, "type", "") == "text"]
    text = "".join(parts)
    u = getattr(resp, "usage", None)
    usage = {
        "prompt_tokens": getattr(u, "input_tokens", None) if u else None,
        "completion_tokens": getattr(u, "output_tokens", None) if u else None,
    }
    return text, usage


def _call_provider(
    provider: str,
    model: str,
    system_prompt: str,
    prompt: str,
    json_mode: bool,
) -> tuple[str, dict[str, Any]]:
    """Dispatch a single LLM request to the configured provider SDK."""
    if provider == "gemini":
        thinking_raw = (os.getenv("LLM_THINKING_LEVEL") or "").strip()
        thinking_level = thinking_raw.upper() if thinking_raw else None
        return _call_gemini(model, system_prompt, prompt, json_mode, thinking_level)
    if provider in ("openai", "groq"):
        return _call_openai_compat(provider, model, system_prompt, prompt, json_mode)
    if provider == "anthropic":
        return _call_anthropic(model, system_prompt, prompt, json_mode)
    raise ValueError(f"Unsupported provider: {provider}")


def _extract_status_code(exc: BaseException) -> Optional[int]:
    for attr in ("status_code", "code"):
        val = getattr(exc, attr, None)
        if isinstance(val, int):
            return val
    resp = getattr(exc, "response", None)
    if resp is not None:
        val = getattr(resp, "status_code", None)
        if isinstance(val, int):
            return val
    return None


def _extract_retry_after(exc: BaseException) -> Optional[float]:
    headers = getattr(exc, "headers", None)
    if headers is None:
        resp = getattr(exc, "response", None)
        headers = getattr(resp, "headers", None) if resp is not None else None
    if not headers:
        return None
    raw = None
    for k, v in headers.items():
        if str(k).lower() == "retry-after":
            raw = str(v).strip()
            break
    if not raw:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        try:
            dt = parsedate_to_datetime(raw)
            if dt.tzinfo is None:
                dt = dt.replace(tzinfo=timezone.utc)
            return max(0.0, (dt - datetime.now(timezone.utc)).total_seconds())
        except Exception:
            return None


_RETRY_DELAY_RE = re.compile(
    r"(?:retry(?:\s+in|\s+after|delay['\"]?\s*:\s*['\"]?))\s*([0-9]+(?:\.[0-9]+)?)\s*(?:s|sec|secs|seconds)?",
    re.IGNORECASE,
)


def _extract_retry_delay_from_message(exc: BaseException) -> Optional[float]:
    m = _RETRY_DELAY_RE.search(str(exc))
    if not m:
        return None
    try:
        return max(0.0, float(m.group(1)))
    except ValueError:
        return None


def _is_rate_limit_error(exc: BaseException, status_code: Optional[int]) -> bool:
    if status_code == 429:
        return True
    msg = str(exc).lower()
    return any(tok in msg for tok in ("resource_exhausted", "too many requests", "rate limit", "429"))


def _is_unsupported_sampling_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    has_param = any(p in msg for p in ("temperature", "top_p", "top_k", "sampling"))
    has_reason = any(
        r in msg for r in ("unsupported", "not supported", "does not support", "unknown", "extra_forbidden", "invalid")
    )
    return has_param and has_reason


def _is_retryable_exception(exc: BaseException, status_code: Optional[int]) -> bool:
    if _is_rate_limit_error(exc, status_code):
        return True
    if status_code is not None:
        return 500 <= status_code < 600
    name = type(exc).__name__.lower()
    if any(k in name for k in ("timeout", "connection", "ratelimit", "serviceunavailable", "internalserver")):
        return True
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    msg = str(exc).lower()
    return any(k in msg for k in ("timed out", "timeout", "connection reset", "temporarily unavailable"))


def _get_min_interval_s() -> float:
    raw = os.getenv("LLM_MIN_INTERVAL_S")
    if raw is None or not raw.strip():
        return DEFAULT_MIN_INTERVAL_S
    try:
        return max(0.0, float(raw))
    except ValueError:
        return DEFAULT_MIN_INTERVAL_S


def _enforce_rate_limit() -> None:
    global _LAST_CALL_TS
    min_interval = _get_min_interval_s()
    with _RATE_LOCK:
        now = time.monotonic()
        if min_interval > 0 and _LAST_CALL_TS is not None:
            remaining = min_interval - (now - _LAST_CALL_TS)
            if remaining > 0:
                time.sleep(remaining)
                now = now + remaining
        _LAST_CALL_TS = now


def _invoke_with_retries(
    provider: str,
    model: str,
    system_prompt: str,
    prompt: str,
    json_mode: bool,
) -> tuple[str, dict[str, Any]]:
    sampling_retried = False
    attempt = 0
    while attempt < MAX_ATTEMPTS:
        _enforce_rate_limit()
        try:
            return _call_provider(provider, model, system_prompt, prompt, json_mode)
        except Exception as exc:
            status = _extract_status_code(exc)

            if not sampling_retried and _is_unsupported_sampling_error(exc) and (status is None or 400 <= status < 500):
                sampling_retried = True
                _MODELS_NO_SAMPLING.add((provider, model))
                logger.warning(
                    "Sampling parameter rejected by %s/%s; retrying once without sampling parameters.",
                    provider,
                    model,
                )
                continue

            if status is not None and 400 <= status < 500 and status != 429:
                raise NonRetryableAPIError(
                    f"{provider}/{model} API error (HTTP {status}): {exc}",
                    status_code=status,
                ) from exc

            if not _is_retryable_exception(exc, status) or attempt == MAX_ATTEMPTS - 1:
                raise

            if _is_rate_limit_error(exc, status):
                header_delay = _extract_retry_after(exc)
                msg_delay = _extract_retry_delay_from_message(exc)
                hinted = [d for d in (header_delay, msg_delay) if d is not None]
                if hinted:
                    delay = min(max(hinted), RATE_LIMIT_BACKOFF_CAP_S)
                else:
                    delay = min(RATE_LIMIT_BACKOFF_BASE_S * (2 ** attempt), 60.0)
                logger.warning(
                    "Rate limited (429/RESOURCE_EXHAUSTED) from %s/%s (attempt=%d/%d); waiting %.2fs before retry.",
                    provider,
                    model,
                    attempt + 1,
                    MAX_ATTEMPTS,
                    delay,
                )
            else:
                retry_after = _extract_retry_after(exc)
                if retry_after is not None:
                    delay = min(retry_after, BACKOFF_CAP_S)
                else:
                    delay = min(BACKOFF_BASE_S * (2 ** attempt) + random.uniform(0.0, 1.0), BACKOFF_CAP_S)
                logger.warning(
                    "Transient error from %s/%s (status=%s, attempt=%d/%d); retrying in %.2fs.",
                    provider,
                    model,
                    status,
                    attempt + 1,
                    MAX_ATTEMPTS,
                    delay,
                )
            time.sleep(delay)
            attempt += 1

    raise RuntimeError("Exhausted LLM retry attempts.")


def _generate_with_meta(
    prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    json_mode: bool = False,
    use_cache: bool = True,
) -> tuple[str, bool]:
    provider, resolved_model, thinking_level, cache_env_enabled = _resolve_config(model)
    cache_active = bool(use_cache and cache_env_enabled)
    key = _make_cache_key(provider, resolved_model, system_prompt, prompt, json_mode, thinking_level)
    key_prefix = key[:12]

    t0 = time.perf_counter()
    if cache_active:
        cached = _cache_get(CACHE_DB, key)
        if cached is not None:
            resp_text, p_tok, c_tok = cached
            latency = time.perf_counter() - t0
            logger.info(
                "CACHE HIT provider=%s model=%s key=%s prompt_chars=%d latency=%.3fs tokens=%s/%s",
                provider,
                resolved_model,
                key_prefix,
                len(prompt),
                latency,
                p_tok,
                c_tok,
            )
            return resp_text, True

    resp_text, usage = _invoke_with_retries(provider, resolved_model, system_prompt, prompt, json_mode)
    latency = time.perf_counter() - t0
    p_tok = usage.get("prompt_tokens") if isinstance(usage, dict) else None
    c_tok = usage.get("completion_tokens") if isinstance(usage, dict) else None

    logger.info(
        "API CALL provider=%s model=%s key=%s prompt_chars=%d latency=%.3fs tokens=%s/%s",
        provider,
        resolved_model,
        key_prefix,
        len(prompt),
        latency,
        p_tok,
        c_tok,
    )

    if cache_active and isinstance(resp_text, str) and resp_text.strip():
        _cache_put(CACHE_DB, key, provider, resolved_model, resp_text, usage if isinstance(usage, dict) else {})

    return resp_text, False


def generate(
    prompt: str,
    system_prompt: str = "",
    model: str | None = None,
    json_mode: bool = False,
    use_cache: bool = True,
) -> str:
    """Generate text from the configured LLM provider with SQLite disk caching and retries."""
    text, _ = _generate_with_meta(
        prompt=prompt,
        system_prompt=system_prompt,
        model=model,
        json_mode=json_mode,
        use_cache=use_cache,
    )
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description="Disk-cached multi-provider LLM client.")
    ap.add_argument("--ping", action="store_true", help="Send a minimal connectivity check prompt.")
    args = ap.parse_args()
    if args.ping:
        text, cache_hit = _generate_with_meta("Reply with the single word OK.")
        print(f"Response: {text.strip()}")
        print(f"Cache hit: {cache_hit}")
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
