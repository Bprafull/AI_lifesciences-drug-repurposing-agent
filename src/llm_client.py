import json
import logging
import os
import re
import time
from typing import Any, TypeVar

from dotenv import load_dotenv
from openai import APIError, BadRequestError, OpenAI, RateLimitError
from pydantic import BaseModel, ValidationError

load_dotenv()

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


class LLMCallError(RuntimeError):
    """Raised when a structured LLM call exhausts retries. Subclasses RuntimeError
    so existing `except RuntimeError` callers keep working."""


class OpenRouterClient:
    """Rate-paced OpenRouter wrapper with Pydantic schema validation and :free fallback."""

    def __init__(self, min_interval_sec: float = 3.2):
        api_key = os.getenv("OPENROUTER_API_KEY", "").strip()
        if not api_key:
            raise ValueError("Missing OPENROUTER_API_KEY in .env")

        self.client = OpenAI(
            api_key=api_key,
            base_url=os.getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"),
            timeout=35.0,
            max_retries=0,
            default_headers={
                "HTTP-Referer": "https://github.com/lifesciences-drug-repurposing-agent",
                "X-Title": "Lifesciences Drug Repurposing Agent",
            },
        )
        self.generator_model = os.getenv("GENERATOR_MODEL", "google/gemma-4-26b-a4b-it:free")
        self.judge_model = os.getenv("JUDGE_MODEL", "openrouter/free")
        self.fallback_model = os.getenv("FALLBACK_MODEL", "openrouter/free")
        self.min_interval_sec = min_interval_sec
        self._last_call_ts = 0.0

    def _pace(self) -> None:
        """Keeps requests safely below OpenRouter's 20 RPM free-tier ceiling."""
        elapsed = time.time() - self._last_call_ts
        if elapsed < self.min_interval_sec:
            time.sleep(self.min_interval_sec - elapsed)
        self._last_call_ts = time.time()

    @staticmethod
    def _extract_json(raw: str) -> dict[str, Any]:
        cleaned = raw.strip()
        fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
        if fenced:
            cleaned = fenced.group(1)
        else:
            brace_match = re.search(r"(\{.*\})", cleaned, re.DOTALL)
            if brace_match:
                cleaned = brace_match.group(1)
        return json.loads(cleaned)

    def complete_structured(
        self,
        system_prompt: str,
        user_prompt: str,
        schema: type[T],
        model: str | None = None,
        temperature: float = 0.1,
        max_retries: int = 5,
    ) -> T:
        target_model = model or self.generator_model
        schema_hint = json.dumps(schema.model_json_schema(), indent=2)
        full_system = (
            f"{system_prompt}\n\n"
            f"Respond ONLY with valid JSON matching this JSON Schema "
            f"(be concise; if returning a list of candidates, emit at most the 8 strongest items):\n{schema_hint}"
        )

        last_err: Exception | None = None
        use_fallback = False
        active_max_tokens = 1200
        use_strict_extras = True
        for attempt in range(max_retries):
            self._pace()
            active_model = (
                self.fallback_model
                if (use_fallback or attempt >= 2)
                else target_model
            )
            try:
                kwargs: dict[str, Any] = {
                    "model": active_model,
                    "temperature": temperature,
                    "max_tokens": active_max_tokens,
                    "messages": [
                        {"role": "system", "content": full_system},
                        {"role": "user", "content": user_prompt},
                    ],
                }
                if use_strict_extras:
                    kwargs["response_format"] = {"type": "json_object"}
                    kwargs["extra_body"] = {"reasoning": {"enabled": False}}
                resp = self.client.chat.completions.create(**kwargs)
                if resp.choices[0].finish_reason == "length":
                    active_max_tokens = 2400
                msg = resp.choices[0].message
                content = (msg.content or "").strip()
                if not content:
                    content = (getattr(msg, "reasoning", None) or "").strip()
                if not content:
                    raise ValueError(f"Empty response from {active_model}")
                parsed = self._extract_json(content)
                return schema.model_validate(parsed)
            except BadRequestError as exc:
                last_err = exc
                use_strict_extras = False
                use_fallback = True
                time.sleep(0.5)
            except RateLimitError as exc:
                last_err = exc
                use_fallback = True
                time.sleep(2.0 * (attempt + 1))
            except json.JSONDecodeError as exc:
                last_err = exc
                active_max_tokens = 2400
                if attempt >= 1:
                    use_fallback = True
                time.sleep(1.5 * (attempt + 1))
            except (APIError, ValidationError, ValueError) as exc:
                # Retryable: transient API errors, schema-validation failures, empty responses.
                logger.warning(
                    "LLM call attempt %d/%d failed on %s: %s: %s",
                    attempt + 1, max_retries, active_model, type(exc).__name__, exc,
                )
                last_err = exc
                if attempt >= 1:
                    use_fallback = True
                time.sleep(1.5 * (attempt + 1))
            # Any other exception (programming errors, KeyboardInterrupt, etc.) propagates unchanged.

        logger.error("Structured LLM call failed after %d attempts: %r", max_retries, last_err)
        raise LLMCallError(
            f"Structured LLM call failed after {max_retries} attempts: {last_err}"
        ) from last_err
