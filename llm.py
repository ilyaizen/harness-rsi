"""OpenAI-compatible chat client for the harness. Standard library only.

Credentials resolve in this order:
  1. env HARNESS_BASE_URL / HARNESS_API_KEY / HARNESS_MODEL
  2. Hermes' local Nous provider auth (~/.hermes/auth.json)

Pricing is pulled lazily from <base>/models (pricing.prompt / pricing.completion /
pricing.input_cache_read, USD per token) and cached on disk for a day. An unknown
model gets cost None instead of a guessed number.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path

DEFAULT_MODEL = "deepseek/deepseek-v4.1-flash-1214"
CACHE_DIR = Path.home() / ".cache" / "harness-rsi"
CACHE_TTL_S = 86400


class LLMError(RuntimeError):
    pass


def _hermes_nous() -> tuple[str | None, str | None]:
    p = Path.home() / ".hermes" / "auth.json"
    try:
        n = json.loads(p.read_text(encoding="utf-8"))["providers"]["nous"]
        return n["inference_base_url"], n["access_token"]
    except Exception:
        return None, None


def resolve(base_url: str | None = None, api_key: str | None = None, model: str | None = None) -> tuple[str, str, str]:
    base = (base_url or os.environ.get("HARNESS_BASE_URL") or "").rstrip("/")
    key = api_key or os.environ.get("HARNESS_API_KEY") or ""
    if not base or not key:
        hb, hk = _hermes_nous()
        base = base or (hb or "").rstrip("/")
        key = key or (hk or "")
    mdl = model or os.environ.get("HARNESS_MODEL") or DEFAULT_MODEL
    if not base or not key:
        raise LLMError("No credentials: set HARNESS_BASE_URL/HARNESS_API_KEY or log in to Hermes (nous provider).")
    return base, key, mdl


def _request(req: urllib.request.Request, timeout: float, attempts: int = 3) -> dict:
    last: Exception | None = None
    for i in range(attempts):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", "replace")[:400]
            except Exception:
                pass
            last = LLMError(f"HTTP {e.code}: {body}")
            if e.code in (429, 500, 502, 503, 504) and i < attempts - 1:
                time.sleep(2 ** i)
                continue
            raise last
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = LLMError(f"network: {e}")
            if i < attempts - 1:
                time.sleep(2 ** i)
                continue
            raise last
    raise last or LLMError("unknown")


def _pricing(base: str, key: str, model: str) -> dict | None:
    """Per-token USD prices for `model`, from <base>/models, cached for a day."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    tag = hashlib.sha1(base.encode()).hexdigest()[:10]
    cache = CACHE_DIR / f"models-{tag}.json"
    try:
        if cache.exists() and time.time() - cache.stat().st_mtime < CACHE_TTL_S:
            models = json.loads(cache.read_text(encoding="utf-8"))
        else:
            req = urllib.request.Request(base + "/models", headers={"Authorization": f"Bearer {key}"})
            models = _request(req, timeout=30, attempts=2).get("data", [])
            cache.write_text(json.dumps(models), encoding="utf-8")
    except Exception:
        return None
    for m in models:
        if m.get("id") == model:
            p = m.get("pricing") or {}
            try:
                return {
                    "prompt": float(p.get("prompt", 0) or 0),
                    "completion": float(p.get("completion", 0) or 0),
                    "cache_read": float(p.get("input_cache_read", p.get("prompt", 0)) or 0),
                }
            except (TypeError, ValueError):
                return None
    return None


def cost_usd(base: str, key: str, model: str, usage: dict) -> float | None:
    p = _pricing(base, key, model)
    if p is None:
        return None
    prompt = usage.get("prompt", 0)
    cached = min(usage.get("cached", 0), prompt)
    completion = usage.get("completion", 0)
    return (prompt - cached) * p["prompt"] + cached * p["cache_read"] + completion * p["completion"]


def chat(messages: list[dict], tools: list[dict] | None, model: str | None = None,
         base_url: str | None = None, api_key: str | None = None,
         max_tokens: int = 8192, timeout: float = 180) -> dict:
    """One chat-completion call. Returns {'message', 'usage', 'finish_reason', 'cost_usd', 'model'}."""
    base, key, mdl = resolve(base_url, api_key, model)
    temp = float(os.environ.get("HARNESS_TEMPERATURE", "0"))
    body: dict = {"model": mdl, "messages": messages, "max_tokens": max_tokens, "temperature": temp}
    if tools:
        body["tools"] = tools
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(body).encode("utf-8"),
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
    )
    data = _request(req, timeout=timeout)
    choices = data.get("choices") or []
    if not choices:
        raise LLMError(f"no choices in response: {str(data)[:300]}")
    u = data.get("usage") or {}
    pd = u.get("prompt_tokens_details") or {}
    usage = {
        "prompt": int(u.get("prompt_tokens", 0) or 0),
        "completion": int(u.get("completion_tokens", 0) or 0),
        "cached": int(pd.get("cached_tokens", u.get("prompt_cache_hit_tokens", 0)) or 0),
    }
    return {
        "message": choices[0].get("message") or {},
        "finish_reason": choices[0].get("finish_reason"),
        "usage": usage,
        "cost_usd": cost_usd(base, key, mdl, usage),
        "model": mdl,
    }
