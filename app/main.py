"""
FastAPI Production Server for ClauseDuel AI.

Intermediate Backend & AI Engineering Concepts Demonstrated Here:
  1. Pure ASGI Middleware (SSE-Safe!):
     Unlike Starlette's `BaseHTTPMiddleware` (which can buffer streaming responses or
     cause subtle task-group quirks with SSE), a pure ASGI middleware injects `X-Request-ID`
     and OWASP security headers directly on `http.response.start` with ZERO buffering overhead.
  2. Live LangGraph Node-Stage Streaming (`POST /api/v1/analyze/stream`):
     Uses `graph.astream(..., stream_mode="updates")` to push real-time Server-Sent Events
     as each dynamic `Send` worker finishes and as the Adversarial Critic triggers revisions!
  3. Dual Endpoints + Operational Probes:
     - `POST /api/v1/analyze`        : Standard JSON REST endpoint for backend integrations
     - `POST /api/v1/analyze/stream` : Live SSE streaming endpoint for interactive UIs
     - `GET /healthz`, `/readyz`, `/api/v1/circuit` : Liveness, Readiness, & Circuit telemetry
"""

# asyncio: Provides shared `Semaphore` for bounded concurrency
import asyncio
# contextlib.asynccontextmanager: Modern FastAPI lifespan startup/shutdown lifecycle hook
from contextlib import asynccontextmanager
# json: Encodes Server-Sent Event (SSE) data frames cleanly
import json
# logging: Emits structured JSON access and operational logs
import logging
# pathlib.Path: OS-independent path lookup for `static/index.html`
from pathlib import Path
# time.perf_counter: High-precision monotonic timer for millisecond latency reporting
import time
# typing.AsyncIterator: Type annotation for our async SSE event generator
from typing import Any, AsyncIterator
# uuid: Generates fallback correlation IDs when clients don't send `X-Request-ID`
import uuid

# fastapi: Core web framework, HTTP status codes, and Request primitives
from fastapi import FastAPI, HTTPException, Request, status
# fastapi.middleware.cors.CORSMiddleware: Restricts cross-origin browser requests safely
from fastapi.middleware.cors import CORSMiddleware
# fastapi.responses: Serves JSON errors, static HTML UI, and live SSE StreamingResponse
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

# app.cache: Multi-tier SHA-256 TTL cache
from app.cache import ContractAnalysisCache, build_cache_key
# app.config: Validated 12-factor application settings
from app.config import get_settings
# app.graph: Compiled LangGraph Dynamic Send + Reflection workflow
from app.graph import build_clauseduel_graph
# app.logging_utils: JSON log formatter and async ContextVar correlation ID
from app.logging_utils import configure_logging, request_id_ctx
# app.resilience: Circuit breaker, Gemini dual-tier client factory, and FinOps aggregator
from app.resilience import (
    AsyncCircuitBreaker,
    CircuitOpenError,
    create_gemini_client,
    summarize_finops,
)
# app.schemas: Strongly typed API request & response contracts
from app.schemas import AnalysisMetadata, ContractAnalysisRequest, ContractAnalysisResponse
# app.security: Bounded token-bucket rate limiter
from app.security import TokenBucketRateLimiter

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


class PureASGISecurityAndTracingMiddleware:
    """
    Zero-buffering Pure ASGI Middleware.
    Safely wraps both standard JSON routes and long-lived SSE StreamingResponses.
    """

    def __init__(self, app: Any) -> None:
        self.app = app

    async def __call__(self, scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        # Extract optional safe `X-Request-ID` header from incoming request
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        raw_id = headers.get(b"x-request-id", b"").decode("latin-1").strip()
        req_id = raw_id[:64] if raw_id and raw_id.replace("-", "").isalnum() else str(uuid.uuid4())

        path = scope.get("path", "")
        method = scope.get("method", "GET")
        token = request_id_ctx.set(req_id)
        start = time.perf_counter()

        async def send_with_headers(message: dict[str, Any]) -> None:
            if message["type"] == "http.response.start":
                raw_headers = list(message.get("headers", []))
                extra_headers = [
                    (b"x-request-id", req_id.encode("latin-1")),
                    (b"x-content-type-options", b"nosniff"),
                    (b"x-frame-options", b"DENY"),
                    (b"referrer-policy", b"no-referrer"),
                ]
                if path.startswith("/api/"):
                    extra_headers.append(
                        (b"content-security-policy", b"default-src 'none'; frame-ancestors 'none'")
                    )
                elif path == "/":
                    extra_headers.append(
                        (
                            b"content-security-policy",
                            b"default-src 'self'; script-src 'self' 'unsafe-inline'; "
                            b"style-src 'self' 'unsafe-inline'; img-src 'self' data:; frame-ancestors 'none'",
                        )
                    )
                message["headers"] = raw_headers + extra_headers
            await send(message)

        try:
            await self.app(scope, receive, send_with_headers)
        finally:
            duration_ms = int((time.perf_counter() - start) * 1000)
            logger.info(
                "HTTP request finished",
                extra={"meta": {"method": method, "path": path, "duration_ms": duration_ms}},
            )
            request_id_ctx.reset(token)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes singletons & compiles the LangGraph pipeline ONCE at server startup."""
    settings = get_settings()
    configure_logging(settings.log_level)

    app.state.settings = settings
    app.state.cache = ContractAnalysisCache(
        max_size=settings.cache_max_size,
        ttl_seconds=settings.cache_ttl_seconds,
    )
    app.state.rate_limiter = TokenBucketRateLimiter(
        max_requests=settings.rate_limit_requests,
        window_seconds=settings.rate_limit_window_seconds,
    )
    app.state.llm_semaphore = asyncio.Semaphore(settings.max_concurrent_llm_calls)
    app.state.circuit_breaker = AsyncCircuitBreaker(
        failure_threshold=settings.circuit_failure_threshold,
        recovery_seconds=settings.circuit_recovery_seconds,
    )

    if settings.is_gemini_configured:
        worker_llm = create_gemini_client(
            settings.gemini_worker_model, settings.worker_temperature, settings
        )
        reasoning_llm = create_gemini_client(
            settings.gemini_reasoning_model, settings.reasoning_temperature, settings
        )
        app.state.clauseduel_graph = build_clauseduel_graph(
            worker_llm=worker_llm,
            reasoning_llm=reasoning_llm,
            semaphore=app.state.llm_semaphore,
            circuit_breaker=app.state.circuit_breaker,
            settings=settings,
        )
        logger.info(
            "ClauseDuel AI booted with dual-tier LangGraph pipeline.",
            extra={
                "meta": {
                    "worker_model": settings.gemini_worker_model,
                    "reasoning_model": settings.gemini_reasoning_model,
                    "max_revisions": settings.max_revisions,
                }
            },
        )
    else:
        app.state.clauseduel_graph = None
        logger.warning("GEMINI_API_KEY not configured. Set it in .env and restart.")

    yield
    logger.info("ClauseDuel AI shutting down cleanly.")


app = FastAPI(
    title="ClauseDuel AI API",
    description=(
        "Intermediate GenAI Contract Redliner & Negotiation Engine built with FastAPI, "
        "LangGraph Dynamic Send API, Bounded Reflection Cycles, and Dual-Tier Google Gemini."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(PureASGISecurityAndTracingMiddleware)
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_settings().cors_origins_list,
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type", "X-Request-ID"],
)


@app.exception_handler(Exception)
async def safe_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """Prevents raw stack traces or credentials from leaking in 500 error bodies."""
    req_id = request_id_ctx.get()
    logger.error("Unhandled exception", exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"error": "Internal server error. Please retry later.", "request_id": req_id},
    )


def _client_ip(request: Request) -> str:
    return request.client.host if (request.client and request.client.host) else "unknown"


def _build_response_from_state(
    *,
    final_state: dict[str, Any],
    req_id: str,
    settings: Any,
    latency_ms: int,
    cached: bool,
) -> ContractAnalysisResponse:
    """Converts final LangGraph state into our strongly-typed HTTP response contract."""
    extracted = final_state.get("extracted_clauses", [])
    audited = final_state.get("audited_clauses", [])
    worker_errors = final_state.get("worker_errors", [])
    degraded = len(worker_errors) > 0

    # If clauses were extracted but EVERY single parallel Send worker failed, fail loudly with 502
    if extracted and not audited:
        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail="All dynamic clause auditor workers failed upstream. Check Gemini quota/key and retry.",
        )

    score = final_state["score_result"]
    draft = final_state["current_draft"]
    usage_records = final_state.get("usage_records", [])
    finops = summarize_finops(
        usage_records,
        worker_model=settings.gemini_worker_model,
        reasoning_model=settings.gemini_reasoning_model,
    )

    return ContractAnalysisResponse(
        request_id=req_id,
        verdict=score.verdict,
        risk_score=score.risk_score,
        leverage_score=score.leverage_score,
        executive_summary=draft.executive_summary,
        email_subject=draft.email_subject,
        negotiation_email=draft.negotiation_email,
        walk_away_triggers=draft.walk_away_triggers,
        audited_clauses=score.sorted_clauses,
        fair_terms_noted=final_state.get("fair_terms_noted", []),
        draft_history=final_state.get("draft_history", []),
        critic_reviews=final_state.get("critic_reviews", []),
        security_notices=final_state.get("security_notices", []),
        metadata=AnalysisMetadata(
            cached=cached,
            degraded=degraded,
            worker_errors=worker_errors,
            clauses_extracted=len(extracted),
            clauses_audited=len(score.sorted_clauses),
            reflection_cycles=final_state.get("revision_count", 1),
            latency_ms=latency_ms,
            pii_redacted_count=final_state.get("pii_redacted_count", 0),
            finops=finops,
        ),
    )


async def _enforce_guards(request: Request) -> None:
    """Shared per-IP rate-limit and service-readiness check for both REST & SSE routes."""
    allowed, retry_after = await request.app.state.rate_limiter.allow_request(_client_ip(request))
    if not allowed:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail=f"Rate limit exceeded. Retry in {retry_after} second(s).",
            headers={"Retry-After": str(retry_after)},
        )
    if request.app.state.clauseduel_graph is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Service not ready: set GEMINI_API_KEY in .env and restart.",
        )


def _initial_graph_input(payload: ContractAnalysisRequest) -> dict[str, Any]:
    return {
        "request": payload,
        "audited_clauses": [],
        "worker_errors": [],
        "usage_records": [],
        "draft_history": [],
        "critic_reviews": [],
    }


def _sse_frame(event_name: str, data: dict[str, Any]) -> str:
    """Formats a valid Server-Sent Events (SSE) wire frame."""
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# =============================================================================
# ROUTES
# =============================================================================


@app.get("/", include_in_schema=False)
async def serve_workbench() -> FileResponse:
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="UI file static/index.html not found.")
    return FileResponse(index_path)


@app.get("/healthz", tags=["Operations"])
async def liveness_probe() -> dict[str, str]:
    return {"status": "alive"}


@app.get("/readyz", tags=["Operations"])
async def readiness_probe(request: Request) -> JSONResponse:
    if request.app.state.clauseduel_graph is None:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"status": "not_ready", "reason": "GEMINI_API_KEY not configured"},
        )
    s = request.app.state.settings
    return JSONResponse(
        status_code=status.HTTP_200_OK,
        content={
            "status": "ready",
            "worker_model": s.gemini_worker_model,
            "reasoning_model": s.gemini_reasoning_model,
        },
    )


@app.get("/api/v1/circuit", tags=["Operations"])
async def circuit_status(request: Request) -> dict[str, Any]:
    """Exposes real-time Circuit Breaker telemetry for observability dashboards."""
    return await request.app.state.circuit_breaker.snapshot()


@app.post(
    "/api/v1/analyze",
    response_model=ContractAnalysisResponse,
    tags=["Contracts"],
    summary="Run full Dynamic Map-Reduce + Reflection contract audit (JSON)",
)
async def analyze_contract_sync(
    payload: ContractAnalysisRequest,
    request: Request,
) -> ContractAnalysisResponse:
    await _enforce_guards(request)
    start = time.perf_counter()
    req_id = request_id_ctx.get()
    settings = request.app.state.settings

    cache_key = build_cache_key(payload, settings.gemini_worker_model, settings.gemini_reasoning_model)
    cached = await request.app.state.cache.get(cache_key)
    if cached is not None:
        cached.request_id = req_id
        cached.metadata.cached = True
        cached.metadata.latency_ms = int((time.perf_counter() - start) * 1000)
        return cached

    try:
        final_state = await request.app.state.clauseduel_graph.ainvoke(
            _initial_graph_input(payload),
            config={"max_concurrency": settings.max_concurrent_llm_calls},
        )
    except CircuitOpenError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc))

    response = _build_response_from_state(
        final_state=final_state,
        req_id=req_id,
        settings=settings,
        latency_ms=int((time.perf_counter() - start) * 1000),
        cached=False,
    )

    if not response.metadata.degraded:
        await request.app.state.cache.set(cache_key, response)
    return response


@app.post(
    "/api/v1/analyze/stream",
    tags=["Contracts"],
    summary="Stream live LangGraph Send workers & Critic reflection updates (SSE)",
)
async def analyze_contract_stream(
    payload: ContractAnalysisRequest,
    request: Request,
) -> StreamingResponse:
    await _enforce_guards(request)
    start = time.perf_counter()
    req_id = request_id_ctx.get()
    settings = request.app.state.settings
    cache_key = build_cache_key(payload, settings.gemini_worker_model, settings.gemini_reasoning_model)

    async def event_generator() -> AsyncIterator[str]:
        # Fast path: Cache hit emits immediate progress + complete frame
        cached = await request.app.state.cache.get(cache_key)
        if cached is not None:
            cached.request_id = req_id
            cached.metadata.cached = True
            cached.metadata.latency_ms = int((time.perf_counter() - start) * 1000)
            yield _sse_frame("stage", {"stage": "cache_hit", "detail": "Served instant SHA-256 cached audit."})
            yield _sse_frame("complete", cached.model_dump())
            return

        # Accumulate state incrementally as LangGraph yields per-node updates
        accumulated: dict[str, Any] = _initial_graph_input(payload)
        list_reducer_keys = {
            "audited_clauses",
            "worker_errors",
            "usage_records",
            "draft_history",
            "critic_reviews",
        }

        try:
            async for update in request.app.state.clauseduel_graph.astream(
                _initial_graph_input(payload),
                stream_mode="updates",
                config={"max_concurrency": settings.max_concurrent_llm_calls},
            ):
                if await request.is_disconnected():
                    logger.info("SSE client disconnected mid-stream.")
                    return

                for node_name, delta in update.items():
                    if not isinstance(delta, dict):
                        continue

                    # Mirror LangGraph's reducer semantics locally to assemble final state
                    for key, val in delta.items():
                        if key in list_reducer_keys and isinstance(val, list):
                            accumulated[key] = accumulated.get(key, []) + val
                        else:
                            accumulated[key] = val

                    # Emit human-friendly real-time stage telemetry to the browser
                    if node_name == "preprocess":
                        yield _sse_frame(
                            "stage",
                            {
                                "stage": "preprocess",
                                "detail": f"PII scrubbed ({delta.get('pii_redacted_count', 0)} items) & XML sandbox armed.",
                            },
                        )
                    elif node_name == "extract_clauses":
                        n = len(delta.get("extracted_clauses", []))
                        yield _sse_frame(
                            "stage",
                            {
                                "stage": "extract_clauses",
                                "detail": f"Extracted {n} risky clause(s) via {settings.gemini_worker_model}; spawning {n} parallel Send workers...",
                            },
                        )
                    elif node_name == "audit_clause_worker":
                        audited_batch = delta.get("audited_clauses", [])
                        if audited_batch:
                            c = audited_batch[0]
                            yield _sse_frame(
                                "stage",
                                {
                                    "stage": "audit_clause_worker",
                                    "detail": (
                                        f"Worker finished {c.clause_id} ({c.severity}) — "
                                        f"{c.clause_title} [grounded={c.quote_grounded}]"
                                    ),
                                },
                            )
                        elif delta.get("worker_errors"):
                            yield _sse_frame(
                                "stage",
                                {
                                    "stage": "worker_warning",
                                    "detail": f"Worker degraded gracefully: {delta['worker_errors'][0]}",
                                },
                            )
                    elif node_name == "reduce_and_draft":
                        rev = delta.get("revision_count", 1)
                        yield _sse_frame(
                            "stage",
                            {
                                "stage": "reduce_and_draft",
                                "detail": f"Reasoning model ({settings.gemini_reasoning_model}) drafted Negotiation Counter-Proposal v{rev}.",
                            },
                        )
                    elif node_name == "adversarial_critic":
                        review = delta.get("latest_critic")
                        if review:
                            verdict_word = "APPROVED" if review.approved else "REJECTED -> Looping for revision"
                            yield _sse_frame(
                                "stage",
                                {
                                    "stage": "adversarial_critic",
                                    "detail": f"Adversarial Critic scored Draft v{review.revision_number} at {review.quality_score}/100 ({verdict_word}).",
                                },
                            )

            response = _build_response_from_state(
                final_state=accumulated,
                req_id=req_id,
                settings=settings,
                latency_ms=int((time.perf_counter() - start) * 1000),
                cached=False,
            )
            if not response.metadata.degraded:
                await request.app.state.cache.set(cache_key, response)

            yield _sse_frame("complete", response.model_dump())
        except CircuitOpenError as exc:
            yield _sse_frame("error", {"detail": str(exc), "status": 503})
        except HTTPException as exc:
            yield _sse_frame("error", {"detail": exc.detail, "status": exc.status_code})
        except Exception as exc:
            logger.error("SSE pipeline error", exc_info=True)
            yield _sse_frame(
                "error",
                {"detail": f"Analysis failed: {type(exc).__name__}. Please retry.", "status": 500},
            )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )