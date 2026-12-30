# ClauseDuel AI

An AI contract risk reviewer and negotiation assistant built with **FastAPI**, **LangGraph** (dynamic `Send` map-reduce + bounded critic reflection), and **dual-tier Google Gemini**.

Paste a contract (freelance MSA, apartment lease, employment offer/NDA, SaaS agreement, or general contract) to extract risky clauses, verify every quote deterministically against the source text, inspect word-level redline diffs, and get a self-reviewed counter-proposal email streamed live over Server-Sent Events (SSE).

> **Disclaimer:** ClauseDuel AI provides informational AI-generated contract risk analysis only — **not legal advice**. Always consult a qualified attorney before signing binding agreements.

---

## Key Features

- **Pre-LLM Privacy & Security Layer (`app/security.py`)**: Scrubs emails, phone numbers, SSNs, and bank/routing/IBAN numbers before outbound Gemini calls; detects prompt-injection phrasing; escapes XML delimiters inside `<untrusted_contract>`.
- **Dynamic Parallel Map-Reduce (`app/graph.py`)**: Uses LangGraph's `Send` API to fan out one parallel `audit_clause_worker` per extracted clause (with a clean 0-clause bypass path for fair contracts) and merges results via reducers.
- **Deterministic Grounding & Word-Level Diffs (`app/grounding.py`)**: Pure Python verifies every quoted clause against the contract (exact substring match + sliding-window `SequenceMatcher` fallback), builds safe word-level diff ops (no LLM-generated HTML), and calculates auditable `risk_score`, `leverage_score`, and `verdict` values.
- **Bounded Evaluator-Optimizer Reflection (`app/graph.py`)**: An Adversarial Critic grades every drafted negotiation email on coverage, tone calibration, grounding, and actionability — rejecting weak drafts and looping back for revision up to `MAX_REVISIONS`.
- **Dual-Tier Model Routing & Token Telemetry (`app/config.py`, `app/resilience.py`)**: Routes bulk extraction and parallel clause audits to a lighter worker model (`GEMINI_WORKER_MODEL`) and reserves a stronger reasoning model (`GEMINI_REASONING_MODEL`) for drafting and critique. Reports provider-reported token counts and `worker_token_share_pct` with no hardcoded pricing tables to maintain.
- **Production Resilience (`app/resilience.py`, `app/cache.py`, `app/main.py`)**:
  - 3-state `AsyncCircuitBreaker` (`CLOSED` → `OPEN` → `HALF_OPEN` → `CLOSED`)
  - Bounded concurrency (`asyncio.Semaphore`), hard timeouts, and jittered exponential retries (`tenacity`)
  - Per-IP token-bucket rate limiter
  - SHA-256 content-hash TTL cache keyed across all request parameters and both model tiers
  - Zero-buffering pure ASGI middleware for `X-Request-ID` tracing and OWASP security headers (strict CSP)
  - Structured JSON logging with async `ContextVar` correlation IDs (`app/logging_utils.py`)
- **Lightweight Web UI (`static/index.html`)**: Zero-dependency, responsive HTML/CSS/JS workbench served directly by FastAPI with live 5-step progress streaming, severity filters, redline diffs, email export, draft review trail, client-side validation, and `textContent`-only XSS protection.

---

## Architecture & Request Flow

```text
Client (Web UI or API)
  │  POST /api/v1/analyze  (JSON)  or  POST /api/v1/analyze/stream  (SSE)
  ▼
PureASGISecurityAndTracingMiddleware  (X-Request-ID, CSP/OWASP headers, latency logs)
  ▼
Rate Limiter (429) & Readiness Check (503)
  ▼
SHA-256 TTL Cache  ──hit──▶ Instant cached response
  │ miss
  ▼
LangGraph Pipeline:
  START
    └─▶ preprocess             (PII redaction, injection detection, XML sandbox)
          └─▶ extract_clauses  (Worker LLM: 0..N risky clauses + fair terms)
                ├─[0 clauses]─▶ reduce_and_draft
                └─[1..N clauses via Send()]─▶ audit_clause_worker (× N parallel)
                                                └─ quote grounding + word diff
                                                ▼
                                              reduce_and_draft   (Deterministic score + Reasoning LLM draft)
                                                ▲      │
                                                │      ▼
                                                │  adversarial_critic (Reasoning LLM + length guard)
                                                │      │
                                                └─[rejected & rev < MAX_REVISIONS]
                                                       │ [approved or cap reached]
                                                       ▼
                                                      END
  ▼
Assemble response + FinOps token telemetry + cache (if non-degraded)
```

---

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, Uvicorn, Pydantic v2, pydantic-settings
- **AI Orchestration:** LangGraph (`>=1.3.0`), LangChain Core (`>=1.0.0`), `langchain-google-genai` (`>=4.6.0`)
- **Reliability & Caching:** `tenacity`, `cachetools`
- **Frontend:** Vanilla HTML/CSS/JS (no build step, no external CDN dependencies)
- **Testing:** `pytest`, `httpx` (FastAPI `TestClient`)

---

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── cache.py           # SHA-256 content-hash bounded TTL cache
│   ├── config.py          # Pydantic Settings & dual-tier model config
│   ├── graph.py           # LangGraph Send map-reduce & critic reflection graph
│   ├── grounding.py       # Quote verification, word-level diffs & deterministic scoring
│   ├── logging_utils.py   # Structured JSON logs with ContextVar request IDs
│   ├── main.py            # FastAPI app, ASGI middleware, REST/SSE & probe routes
│   ├── resilience.py      # AsyncCircuitBreaker, retry wrapper & token telemetry
│   ├── schemas.py         # Pydantic request, structured LLM output & response schemas
│   └── security.py        # PII redaction, XML escaping & token-bucket rate limiter
├── static/
│   └── index.html         # Lightweight responsive web workbench
├── tests/
│   └── test_app.py        # Offline unit & mocked-LLM integration test suite
├── .env.example           # Environment variable template
├── .gitignore
├── LICENSE                # MIT License
├── README.md
└── requirements.txt
```

---

## Prerequisites

- **Python 3.11+** (tested with Python 3.13)
- A **Google Gemini API key** from [Google AI Studio](https://aistudio.google.com/apikey) *(not required to run the offline test suite)*

---

## Quick Start

### 1. Clone the repository

```bash
git clone https://github.com/yashjain1008/Clauseduel-AI.git
cd Clauseduel-AI
```

### 2. Create a virtual environment & install dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 3. Configure environment variables

Copy `.env.example` to `.env` and set your Gemini API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_WORKER_MODEL=gemini-3.5-flash-lite
GEMINI_REASONING_MODEL=gemini-3.8-flash
```

> Make sure you can access the configured model IDs with your API key, or override them in `.env` with any Gemini models enabled on your account.

### 4. Run the server

```bash
uvicorn app.main:app --reload
```

Open in your browser:
- **Web Workbench:** `http://127.0.0.1:8000`
- **Interactive API Docs (Swagger):** `http://127.0.0.1:8000/docs`

### 5. Run the offline test suite ($0 API cost)

The tests use deterministic mocked LLMs, so no API key or internet access is required:

```bash
python -m pytest -v
```

---

## Configuration Reference

All settings are loaded from environment variables or `.env` (validated in `app/config.py`):

| Variable | Default (`config.py`) | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | `""` | **Required** for live analysis. Stored via `SecretStr`. |
| `GEMINI_WORKER_MODEL` | `gemini-3.5-flash-lite` | Fast model for clause extraction & parallel audits. |
| `GEMINI_REASONING_MODEL` | `gemini-3.8-flash` | Stronger model for synthesis, drafting & critic review. |
| `WORKER_TEMPERATURE` | `0.1` | Sampling temperature for worker tier (`0.0`–`1.0`). |
| `REASONING_TEMPERATURE` | `0.2` | Sampling temperature for reasoning tier (`0.0`–`1.0`). |
| `LLM_MAX_OUTPUT_TOKENS` | `2048` | Max output tokens per LLM call (`512`–`8192`). |
| `MAX_CLAUSES_PER_RUN` | `6` | Cap on parallel `Send` workers per contract (`1`–`10`). |
| `MAX_REVISIONS` | `2` | Max draft/critic reflection cycles (`1`–`4`). |
| `LLM_TIMEOUT_SECONDS` | `25.0` | Hard per-call timeout in seconds (`.env.example` uses `65`). |
| `LLM_MAX_RETRIES` | `2` | Retries per transient failure (`0`–`5`). |
| `MAX_CONCURRENT_LLM_CALLS` | `8` | Shared `asyncio.Semaphore` limit across workers. |
| `CIRCUIT_FAILURE_THRESHOLD` | `4` | Consecutive failures before opening circuit breaker. |
| `CIRCUIT_RECOVERY_SECONDS` | `30.0` | Cooldown before allowing a `HALF_OPEN` recovery probe. |
| `ALLOWED_ORIGINS` | `http://127.0.0.1:8000,http://localhost:8000` | Comma-separated CORS allowlist. |
| `CACHE_MAX_SIZE` | `256` | Max entries in in-memory TTL cache. |
| `CACHE_TTL_SECONDS` | `900` | Cache entry TTL in seconds. |
| `RATE_LIMIT_REQUESTS` | `12` | Max requests per IP per window. |
| `RATE_LIMIT_WINDOW_SECONDS` | `60` | Token-bucket refill window in seconds. |
| `APP_ENV` | `development` | `development`, `staging`, or `production`. |
| `LOG_LEVEL` | `INFO` | `DEBUG`, `INFO`, `WARNING`, or `ERROR`. |

---

## API Reference

| Method & Path | Description |
| :--- | :--- |
| `GET /` | Serves the lightweight web UI (`static/index.html`). |
| `POST /api/v1/analyze` | Runs the full analysis pipeline and returns JSON (`ContractAnalysisResponse`). |
| `POST /api/v1/analyze/stream` | Streams Server-Sent Events (`stage`, `complete`, `error`). |
| `GET /healthz` | Liveness probe (`{"status": "alive"}`). |
| `GET /readyz` | Readiness probe (`200` when API key is configured, `503` otherwise). |
| `GET /api/v1/circuit` | Real-time circuit breaker state and cooldown telemetry. |

### Example Request (`POST /api/v1/analyze`)

```bash
curl -X POST http://127.0.0.1:8000/api/v1/analyze \
  -H "Content-Type: application/json" \
  -d '{
    "contract_title": "Consulting Agreement",
    "contract_type": "FREELANCE_MSA",
    "user_role": "Freelance Engineer",
    "negotiation_stance": "FIRM",
    "contract_text": "Section 1: Client pays undisputed invoices within 90 days. Section 2: Contractor bears unlimited liability for all indirect damages arising from services."
  }'
```

**Request field constraints:**
- `contract_text` *(required)*: `80`–`25,000` characters, at least `40%` alphabetic characters.
- `contract_type`: `FREELANCE_MSA` | `APARTMENT_LEASE` | `EMPLOYMENT_OFFER_NDA` | `SAAS_VENDOR_AGREEMENT` | `GENERAL_CONTRACT`
- `negotiation_stance`: `COLLABORATIVE` | `FIRM` | `HARDLINE`
- `contract_title` *(optional, 2–160 chars)*: defaults to `"Untitled Agreement"`
- `user_role` *(optional, 2–120 chars)*: defaults to `"Individual Signer / Freelancer / Tenant"`
- `jurisdiction` *(optional, 2–120 chars)*: defaults to `"General Commercial Practice (Non-Jurisdictional)"`

> Unknown JSON fields are rejected (`extra="forbid"`). Omit optional fields instead of sending empty strings `""`.

### Deterministic Verdict Tiers

| Verdict | Trigger Rule (`app/grounding.py`) |
| :--- | :--- |
| `LOW_RISK_READY_TO_SIGN` | `risk_score < 28` and no `CRITICAL` clauses |
| `NEGOTIATE_BEFORE_SIGNING` | `risk_score` `28`–`64` and no `CRITICAL` clauses |
| `HIGH_RISK_MAJOR_REDLINES` | At least 1 `CRITICAL` clause **or** `risk_score ≥ 65` |
| `WALK_AWAY_DANGEROUS_TERMS` | 2+ deal-breakers, **or** 2+ `CRITICAL` clauses with ≥ 1 deal-breaker (`risk_score` floored at `85`) |

---

## Testing & Verification

The offline suite in `tests/test_app.py` verifies:
1. Pre-LLM PII redaction & XML prompt-injection sandboxing
2. Quote grounding (exact + hallucinated quote detection) & word-level diffing
3. 3-state `AsyncCircuitBreaker` transitions (`CLOSED` → `OPEN` → `HALF_OPEN` → `CLOSED`)
4. SHA-256 cache key differentiation across stances and model tiers
5. End-to-end dynamic `Send` map-reduce + critic reflection cycle (Draft v1 rejected → Draft v2 approved) & token offload telemetry
6. Zero-clause clean contract bypass path
7. Live SSE streaming endpoint (`stage` events → `complete`)

---

## Reclaiming Disk Space

When not actively working on the project, you can safely delete local generated folders (just like `node_modules` in Node.js):

```bash
rm -rf .venv .pytest_cache app/__pycache__ tests/__pycache__
```

Restore anytime with `python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt`.

---

## License

This project is licensed under the [MIT License](LICENSE).
