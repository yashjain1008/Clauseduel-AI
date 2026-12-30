"""
Production Resilience & FinOps Layer:
  1. 3-State Async Circuit Breaker (CLOSED -> OPEN -> HALF_OPEN)
  2. Structured Gemini Invocation Helper with:
       - Bounded Concurrency (`asyncio.Semaphore`)
       - Per-Call Hard Timeout (`asyncio.wait_for`)
       - Jittered Exponential Retries (`tenacity`)
       - Real Token Capture via `with_structured_output(..., include_raw=True)`
  3. FinOps Token Usage & Tier-Offload Aggregator (measures Worker vs. Reasoning token share)

AI Engineering Concept — Circuit Breaker Pattern:
Without a Circuit Breaker, if Gemini experiences a 503 outage or you hit a hard quota
limit, every incoming user request will still wait 25s x 3 retries = 75s, exhausting
all worker connections ("cascading failure"). After `failure_threshold` consecutive
upstream failures, our breaker opens and fails fast in <1ms until `recovery_seconds`
pass, then lets a single probe request test recovery in `HALF_OPEN`.
"""

# asyncio: Provides `Lock`, `Semaphore`, and `wait_for` for async concurrency control
import asyncio
# logging: Emits structured retry and circuit-breaker state transition telemetry
import logging
# time.monotonic: Safe monotonic clock for measuring circuit breaker cooldown windows
import time
# typing: Generic type variables & annotations for reusable structured LLM calls
from typing import Any, Literal, TypeVar

# langchain_core.messages: Provider-agnostic SystemMessage and HumanMessage classes
from langchain_core.messages import HumanMessage, SystemMessage
# langchain_google_genai.ChatGoogleGenerativeAI: Official v4+ Gemini chat client
from langchain_google_genai import ChatGoogleGenerativeAI
# pydantic.BaseModel: Upper bound for our generic structured schema return type
from pydantic import BaseModel
# tenacity: Async retry iterator with exponential backoff and random jitter
from tenacity import AsyncRetrying, retry_if_exception, stop_after_attempt, wait_random_exponential

# app.config: Runtime timeouts, retries, model names, and circuit thresholds
from app.config import Settings
# app.schemas: TokenUsageRecord and FinOpsSummary data models
from app.schemas import FinOpsSummary, ModelTier, TokenUsageRecord

logger = logging.getLogger(__name__)
TModel = TypeVar("TModel", bound=BaseModel)
CircuitState = Literal["CLOSED", "OPEN", "HALF_OPEN"]


class CircuitOpenError(RuntimeError):
    """Raised immediately (<1ms) when the upstream Gemini Circuit Breaker is OPEN."""


class AsyncCircuitBreaker:
    """Thread/Task-safe 3-state Circuit Breaker with single-probe HALF_OPEN protection."""

    def __init__(self, failure_threshold: int, recovery_seconds: float) -> None:
        self._failure_threshold = failure_threshold
        self._recovery_seconds = recovery_seconds
        self._state: CircuitState = "CLOSED"
        self._consecutive_failures = 0
        self._opened_at = 0.0
        # Prevents a thundering herd of concurrent requests entering HALF_OPEN simultaneously
        self._half_open_probe_in_flight = False
        self._lock = asyncio.Lock()

    async def snapshot(self) -> dict[str, Any]:
        """Returns current breaker telemetry for the `/api/v1/circuit` health endpoint."""
        async with self._lock:
            remaining = 0.0
            if self._state == "OPEN":
                remaining = max(0.0, self._recovery_seconds - (time.monotonic() - self._opened_at))
            return {
                "state": self._state,
                "consecutive_failures": self._consecutive_failures,
                "failure_threshold": self._failure_threshold,
                "cooldown_remaining_seconds": round(remaining, 1),
            }

    async def before_call(self) -> None:
        """Checks whether a call is allowed to hit upstream Gemini."""
        async with self._lock:
            if self._state == "CLOSED":
                return

            if self._state == "OPEN":
                elapsed = time.monotonic() - self._opened_at
                if elapsed >= self._recovery_seconds:
                    # Cooldown finished: transition to HALF_OPEN for a single probe
                    self._state = "HALF_OPEN"
                    self._half_open_probe_in_flight = True
                    logger.info("Circuit breaker transitioning OPEN -> HALF_OPEN (probe allowed).")
                    return
                raise CircuitOpenError(
                    f"Upstream Gemini circuit is OPEN. Retry in {int(self._recovery_seconds - elapsed) + 1}s."
                )

            # State is HALF_OPEN: allow only ONE probe at a time
            if self._half_open_probe_in_flight:
                raise CircuitOpenError(
                    "Upstream Gemini circuit is HALF_OPEN with a recovery probe already in flight."
                )
            self._half_open_probe_in_flight = True

    async def record_success(self) -> None:
        """Resets the breaker to CLOSED on any successful upstream response."""
        async with self._lock:
            if self._state != "CLOSED":
                logger.info("Circuit breaker recovered -> CLOSED.")
            self._state = "CLOSED"
            self._consecutive_failures = 0
            self._half_open_probe_in_flight = False

    async def record_failure(self) -> None:
        """Increments failure streak and trips to OPEN once threshold is breached."""
        async with self._lock:
            self._consecutive_failures += 1
            self._half_open_probe_in_flight = False

            if self._state == "HALF_OPEN" or self._consecutive_failures >= self._failure_threshold:
                self._state = "OPEN"
                self._opened_at = time.monotonic()
                logger.error(
                    "Circuit breaker tripped to OPEN.",
                    extra={"meta": {"consecutive_failures": self._consecutive_failures}},
                )


def summarize_finops(
    records: list[TokenUsageRecord],
    worker_model: str,
    reasoning_model: str,
) -> FinOpsSummary:
    """
    Aggregates provider-reported token consumption across all dynamic Send workers
    and reflection loops, reporting what percentage of tokens were offloaded to the
    worker tier (no hardcoded pricing tables to maintain).
    """
    w_in = sum(r.input_tokens for r in records if r.tier == "worker")
    w_out = sum(r.output_tokens for r in records if r.tier == "worker")
    r_in = sum(r.input_tokens for r in records if r.tier == "reasoning")
    r_out = sum(r.output_tokens for r in records if r.tier == "reasoning")

    worker_tokens = w_in + w_out
    total_tokens = worker_tokens + r_in + r_out
    worker_token_share_pct = (
        round((worker_tokens / total_tokens) * 100.0, 1) if total_tokens > 0 else 0.0
    )

    return FinOpsSummary(
        total_llm_calls=len(records),
        worker_tier_model=worker_model,
        reasoning_tier_model=reasoning_model,
        worker_input_tokens=w_in,
        worker_output_tokens=w_out,
        reasoning_input_tokens=r_in,
        reasoning_output_tokens=r_out,
        total_tokens=total_tokens,
        worker_token_share_pct=worker_token_share_pct,
    )


def _is_retryable_upstream_error(exc: BaseException) -> bool:
    """Fails fast on auth/schema bugs or OPEN circuit; retries transient network/429/503 errors."""
    if isinstance(exc, (CircuitOpenError, TypeError, KeyError)):
        return False
    msg = str(exc).lower()
    permanent = ("api_key_invalid", "permission_denied", "invalid_argument", "401", "403")
    return not any(marker in msg for marker in permanent)


def create_gemini_client(model_name: str, temperature: float, settings: Settings) -> ChatGoogleGenerativeAI:
    """
    Instantiates a Gemini chat model client for either Worker or Reasoning tier.
    `max_retries=0` hands retry orchestration to our explicit `tenacity` + CircuitBreaker layer.
    """
    return ChatGoogleGenerativeAI(
        model=model_name,
        api_key=settings.gemini_api_key.get_secret_value(),
        temperature=temperature,
        max_tokens=settings.llm_max_output_tokens,
        timeout=settings.llm_timeout_seconds,
        max_retries=0,
    )


def _extract_tokens(raw_msg: Any) -> tuple[int, int]:
    """Safely extracts `(input_tokens, output_tokens)` from LangChain's `AIMessage.usage_metadata`."""
    if raw_msg is None:
        return 0, 0
    meta = getattr(raw_msg, "usage_metadata", None)
    if isinstance(meta, dict):
        return int(meta.get("input_tokens", 0) or 0), int(meta.get("output_tokens", 0) or 0)
    return 0, 0


async def invoke_structured_with_telemetry(
    *,
    llm: Any,
    schema: type[TModel],
    system_prompt: str,
    human_content: str,
    semaphore: asyncio.Semaphore,
    circuit_breaker: AsyncCircuitBreaker,
    settings: Settings,
    node_name: str,
    model_name: str,
    tier: ModelTier,
) -> tuple[TModel, TokenUsageRecord]:
    """
    Executes a single structured Gemini call with:
      - Circuit Breaker protection
      - Bounded concurrency (`semaphore`)
      - Hard per-call timeout
      - Jittered exponential backoff retries
      - Real token usage extraction via `include_raw=True`
    """
    # `include_raw=True` returns {"raw": AIMessage, "parsed": Schema|None, "parsing_error": Exc|None}
    # so we get BOTH strict JSON Schema validation AND real token counts!
    structured_runnable = llm.with_structured_output(schema, include_raw=True)
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=human_content),
    ]

    async for attempt in AsyncRetrying(
        stop=stop_after_attempt(settings.llm_max_retries + 1),
        wait=wait_random_exponential(multiplier=0.5, max=4.0),
        retry=retry_if_exception(_is_retryable_upstream_error),
        reraise=True,
    ):
        with attempt:
            await circuit_breaker.before_call()
            try:
                async with semaphore:
                    result = await asyncio.wait_for(
                        structured_runnable.ainvoke(messages),
                        timeout=settings.llm_timeout_seconds,
                    )
            except Exception as exc:
                # Only count upstream/network/timeout errors toward opening the circuit
                if _is_retryable_upstream_error(exc):
                    await circuit_breaker.record_failure()
                raise

            # Support both `include_raw=True` dicts and direct Pydantic models (e.g. lightweight stubs)
            raw_msg = None
            if isinstance(result, dict) and "parsed" in result:
                raw_msg = result.get("raw")
                if result.get("parsing_error") is not None:
                    raise RuntimeError(
                        f"Structured schema parsing error in {node_name}: {result['parsing_error']}"
                    )
                parsed = result.get("parsed")
            else:
                parsed = result

            if parsed is None:
                raise RuntimeError(f"Empty structured output returned in {node_name}")

            validated = parsed if isinstance(parsed, schema) else schema.model_validate(parsed)
            await circuit_breaker.record_success()

            in_tok, out_tok = _extract_tokens(raw_msg)
            usage = TokenUsageRecord(
                node_name=node_name,
                model_name=model_name,
                tier=tier,
                input_tokens=in_tok,
                output_tokens=out_tok,
            )
            return validated, usage

    raise RuntimeError(f"Unexpected retry exit in {node_name}")