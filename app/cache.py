"""
Bounded SHA-256 Content-Hash TTL Cache for Multi-Tier Workflows.

AI Engineering Concept — Cache Key Completeness:
A subtle production bug is caching only on `contract_text` while forgetting user
parameters (`negotiation_stance`, `user_role`) or active model IDs. If the user
switches from `COLLABORATIVE` to `HARDLINE`, or you upgrade `gemini_reasoning_model`,
the cache MUST miss! Including every parameter + both model tiers + `CACHE_SCHEMA_VERSION`
eliminates stale or cross-stance cache poisoning.
"""

# asyncio: Provides `asyncio.Lock` for safe concurrent cache reads/writes
import asyncio
# hashlib: Produces deterministic SHA-256 hex fingerprints
import hashlib
# json: Canonical sorted JSON serialization before hashing
import json
# re: Collapses whitespace so minor formatting differences hit the same cache entry
import re

# cachetools.TTLCache: Bounded LRU + Time-To-Live store preventing unbounded RAM growth
from cachetools import TTLCache

# app.schemas: Request and Response Pydantic models
from app.schemas import ContractAnalysisRequest, ContractAnalysisResponse

CACHE_SCHEMA_VERSION = "v1"
_WS_RE = re.compile(r"\s+")


def _norm(text: str) -> str:
    return _WS_RE.sub(" ", text.strip().lower())


def build_cache_key(
    request: ContractAnalysisRequest,
    worker_model: str,
    reasoning_model: str,
) -> str:
    """Computes a collision-resistant SHA-256 cache key across all semantic inputs & models."""
    canonical = {
        "schema_version": CACHE_SCHEMA_VERSION,
        "worker_model": worker_model,
        "reasoning_model": reasoning_model,
        "contract_title": _norm(request.contract_title),
        "contract_type": request.contract_type,
        "user_role": _norm(request.user_role),
        "negotiation_stance": request.negotiation_stance,
        "jurisdiction": _norm(request.jurisdiction),
        "contract_text": _norm(request.contract_text),
    }
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()


class ContractAnalysisCache:
    """Async-safe bounded TTL cache with deep-copy isolation on reads and writes."""

    def __init__(self, max_size: int, ttl_seconds: int) -> None:
        self._store: TTLCache[str, ContractAnalysisResponse] = TTLCache(
            maxsize=max_size, ttl=ttl_seconds
        )
        self._lock = asyncio.Lock()

    async def get(self, key: str) -> ContractAnalysisResponse | None:
        async with self._lock:
            item = self._store.get(key)
            return item.model_copy(deep=True) if item is not None else None

    async def set(self, key: str, value: ContractAnalysisResponse) -> None:
        async with self._lock:
            self._store[key] = value.model_copy(deep=True)