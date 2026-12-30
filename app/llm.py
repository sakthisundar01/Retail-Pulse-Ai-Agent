"""Provider-agnostic LLM client + the number validator.

Providers (env LLM_PROVIDER): anthropic | openai | hf | none
  - openai also works for any OpenAI-compatible endpoint via LLM_BASE_URL
    (Azure OpenAI proxy, Ollama, vLLM, LM Studio ...).
  - none: no network call; callers fall back to deterministic template text.

The validator is the core guard-rail: every number in the model's answer must exist in
the evidence pack (allowing for rounding), otherwise we regenerate once with feedback.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import dataclass, field
from typing import Callable, Iterable

import httpx

from .config import Settings, get_settings


class LLMError(RuntimeError):
    pass


# ─────────────────────────────── client ───────────────────────────────
def complete(system: str, user: str, *, max_tokens: int = 900, temperature: float = 0.2,
             settings: Settings | None = None) -> str:
    s = settings or get_settings()
    if not s.llm_configured:
        raise LLMError("LLM not configured (set LLM_PROVIDER and LLM_API_KEY)")
    try:
        if s.llm_provider == "anthropic":
            return _anthropic(s, system, user, max_tokens, temperature)
        base = s.llm_base_url or ("https://router.huggingface.co/v1" if s.llm_provider == "hf"
                                  else "https://api.openai.com/v1")
        key = (s.hf_token or s.llm_api_key) if s.llm_provider == "hf" else s.llm_api_key
        return _openai_compatible(base, key, s.model, system, user, max_tokens, temperature, s.llm_timeout_s)
    except httpx.HTTPError as e:
        raise LLMError(f"{s.llm_provider} request failed: {e}") from e


def _anthropic(s: Settings, system, user, max_tokens, temperature) -> str:
    r = httpx.post(
        (s.llm_base_url or "https://api.anthropic.com") + "/v1/messages",
        headers={"x-api-key": s.llm_api_key, "anthropic-version": "2023-06-01",
                 "content-type": "application/json"},
        json={"model": s.model, "max_tokens": max_tokens, "temperature": temperature,
              "system": system, "messages": [{"role": "user", "content": user}]},
        timeout=s.llm_timeout_s,
    )
    if r.status_code >= 400:
        raise LLMError(f"anthropic {r.status_code}: {r.text[:300]}")
    return "".join(b.get("text", "") for b in r.json().get("content", []) if b.get("type") == "text").strip()


def _openai_compatible(base, key, model, system, user, max_tokens, temperature, timeout) -> str:
    body = {"model": model, "max_tokens": max_tokens, "temperature": temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}]}
    headers = {"Authorization": f"Bearer {key}", "content-type": "application/json"}
    r = httpx.post(base.rstrip("/") + "/chat/completions", headers=headers, json=body, timeout=timeout)
    if r.status_code == 400 and ("temperature" in r.text or "max_tokens" in r.text):
        # some newer/reasoning models reject these parameters; retry with the minimal body
        body.pop("temperature", None)
        body["max_completion_tokens"] = body.pop("max_tokens")
        r = httpx.post(base.rstrip("/") + "/chat/completions", headers=headers, json=body, timeout=timeout)
    if r.status_code >= 400:
        raise LLMError(f"chat/completions {r.status_code}: {r.text[:300]}")
    return (r.json()["choices"][0]["message"].get("content") or "").strip()


# ─────────────────────────────── number validator ───────────────────────────────
# a number, optionally signed, with thousands separators, optional currency/scale/unit
_NUM = re.compile(
    r"(?<![\w.])(?P<cur>[€$£])?\s?(?P<sign>[+\-−–])?\s?(?P<cur2>[€$£])?"
    r"(?P<num>\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"
    r"\s?(?P<scale>bn|billion|m\b|M\b|mn|million|k\b|K\b|thousand)?"
)
_SCALE = {"k": 1e3, "K": 1e3, "thousand": 1e3, "m": 1e6, "M": 1e6, "mn": 1e6, "million": 1e6,
          "bn": 1e9, "billion": 1e9}
ALWAYS_ALLOWED = set(range(0, 11))     # small counts ('3 weeks', '6-week', 'top 1')


@dataclass
class Found:
    text: str
    value: float
    decimals: int
    scale: float = 1.0


def extract_numbers(text: str) -> list[Found]:
    out = []
    for m in _NUM.finditer(text):
        raw = m.group("num")
        # skip things like 'W14' / 'Q3' (letter immediately before the digits is handled by the
        # lookbehind); also skip list markers such as '1.' at line start
        val = float(raw.replace(",", ""))
        dec = len(raw.split(".")[1]) if "." in raw else 0
        sc = _SCALE.get(m.group("scale") or "", 1.0)
        out.append(Found(text=m.group(0).strip(), value=val, decimals=dec, scale=sc))
    return out


def _walk(obj) -> Iterable[float]:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            yield float(obj)
    elif isinstance(obj, str):
        for f in extract_numbers(obj.replace("W", " ")):   # 'W1-W32' -> 1, 32
            yield f.value * f.scale
    elif isinstance(obj, dict):
        for v in obj.values():
            yield from _walk(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            yield from _walk(v)


def allowed_numbers(evidence) -> set[float]:
    vals = set()
    for v in _walk(evidence):
        vals.add(abs(v))
        iv = int(v)
        if v == iv and 190001 <= iv <= 210052:          # year_week -> also allow year and week
            vals.update({iv // 100, iv % 100})
    return vals


def _matches(f: Found, allowed: set[float]) -> bool:
    n = abs(f.value)
    if f.decimals == 0 and n == int(n) and int(n) in ALWAYS_ALLOWED and f.scale == 1:
        return True
    tol = 0.5 * 10 ** (-f.decimals) + 1e-9
    for a in allowed:
        if abs(a - n) <= tol:
            return True
        if f.scale != 1 and abs(a - n * f.scale) <= tol * f.scale:   # '€24.3m' vs 24312345
            return True
    return False


def validate_numbers(text: str, evidence) -> list[str]:
    """Return the numbers in `text` that cannot be traced to `evidence` (empty list = valid)."""
    allowed = allowed_numbers(evidence)
    return [f.text for f in extract_numbers(text) if not _matches(f, allowed)]


# ─────────────────────────────── generate with guard-rail ───────────────────────────────
@dataclass
class Narrative:
    text: str
    source: str                 # 'llm' | 'template'
    provider: str
    model: str | None
    attempts: int
    unverified: list[str] = field(default_factory=list)
    error: str | None = None

    @property
    def verified(self) -> bool:
        return not self.unverified


def narrate(system: str, evidence: dict, task: str, fallback: Callable[[dict], str],
            settings: Settings | None = None, max_tokens: int = 900) -> Narrative:
    """One LLM call over the evidence; validate numbers; regenerate once with feedback.
    With no LLM configured (or on error) return the deterministic fallback text."""
    s = settings or get_settings()
    if not s.llm_configured:
        return Narrative(fallback(evidence), "template", s.llm_provider, None, 0,
                         validate_numbers(fallback(evidence), evidence))
    user = f"{task}\n\nEVIDENCE PACK (JSON):\n{json.dumps(evidence, indent=1, ensure_ascii=False)}"
    try:
        text = complete(system, user, settings=s, max_tokens=max_tokens)
        bad = validate_numbers(text, evidence)
        attempts = 1
        if bad:
            retry = (user + "\n\nYour previous answer used numbers that are NOT in the evidence pack: "
                     f"{', '.join(bad)}. Rewrite it using only numbers that appear in the evidence pack.")
            text = complete(system, retry, settings=s, max_tokens=max_tokens)
            bad = validate_numbers(text, evidence)
            attempts = 2
        return Narrative(text, "llm", s.llm_provider, s.model, attempts, bad)
    except LLMError as e:
        fb = fallback(evidence)
        return Narrative(fb, "template", s.llm_provider, s.model, 0, validate_numbers(fb, evidence), str(e))


def parse_bullets(text: str) -> list[str]:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    bullets = [re.sub(r"^([-*•]|\d+[.)])\s+", "", ln) for ln in lines if re.match(r"^([-*•]|\d+[.)])\s+", ln)]
    return bullets or lines
