"""
Centralized 12-Factor Configuration with Dual Model Tiering & Secret Protection.

AI Engineering Concepts:
  1. Fail-Fast Typed Config: All operational knobs (model tiers, max reflection cycles,
     circuit-breaker thresholds, rate limits) live in one validated Pydantic model.
  2. Heterogeneous Model Tiering: Splitting `gemini_worker_model` (cheap/fast) from
     `gemini_reasoning_model` (high intelligence) lets you tune cost vs. accuracy via
     environment variables without changing a single line of Python.
  3. Secret Hygiene: `SecretStr` masks API keys whenever objects are logged or inspected.
"""

# functools.lru_cache: Memoizes `get_settings()` so `.env` is parsed once per process (Singleton)
from functools import lru_cache
# typing.Literal: Restricts string fields to a fixed closed set of valid enum values
from typing import Literal

# pydantic.Field: Declares numeric bounds, defaults, and metadata on configuration fields
# pydantic.SecretStr: Wraps credentials so str()/repr() output '**********' instead of raw keys
from pydantic import Field, SecretStr
# pydantic_settings.BaseSettings: Loads and type-coerces env vars & `.env` files automatically
# pydantic_settings.SettingsConfigDict: Configures `.env` path, encoding, and unknown-key behavior
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime settings for ClauseDuel AI."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # --- Application Identity ---
    app_name: str = "ClauseDuel AI"
    app_version: str = "1.0.0"
    app_env: Literal["development", "staging", "production"] = "development"
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"

    # --- Gemini Dual-Tier LLM Configuration ---
    gemini_api_key: SecretStr = Field(default=SecretStr(""))
    # Worker Tier: Handles clause extraction & N concurrent dynamic `Send` clause audits
    gemini_worker_model: str = Field(default="gemini-3.5-flash-lite", min_length=3, max_length=100)
    # Reasoning Tier: Handles executive synthesis, redline drafting & adversarial critique
    gemini_reasoning_model: str = Field(default="gemini-3.8-flash", min_length=3, max_length=100)

    # Low temperature (0.15) keeps legal/contract redlining precise and grounded
    worker_temperature: float = Field(default=0.1, ge=0.0, le=1.0)
    reasoning_temperature: float = Field(default=0.2, ge=0.0, le=1.0)
    llm_max_output_tokens: int = Field(default=2048, ge=512, le=8192)

    # --- Bounded Agentic Execution Guardrails ---
    # Caps how many dynamic `Send` workers one contract can spawn (cost & latency ceiling)
    max_clauses_per_run: int = Field(default=6, ge=1, le=10)
    # Caps Evaluator-Optimizer reflection cycles so the critic can NEVER cause an infinite loop
    max_revisions: int = Field(default=2, ge=1, le=4)

    # --- Resilience: Timeouts, Retries, Concurrency & Circuit Breaker ---
    llm_timeout_seconds: float = Field(default=25.0, ge=5.0, le=120.0)
    llm_max_retries: int = Field(default=2, ge=0, le=5)
    max_concurrent_llm_calls: int = Field(default=8, ge=1, le=50)
    circuit_failure_threshold: int = Field(default=4, ge=1, le=20)
    circuit_recovery_seconds: float = Field(default=30.0, ge=5.0, le=300.0)

    # --- Security, CORS, Cache & Rate Limiting ---
    allowed_origins: str = "http://127.0.0.1:8000,http://localhost:8000"
    cache_max_size: int = Field(default=256, ge=1, le=10000)
    cache_ttl_seconds: int = Field(default=900, ge=10, le=86400)
    rate_limit_requests: int = Field(default=12, ge=1, le=1000)
    rate_limit_window_seconds: int = Field(default=60, ge=1, le=3600)

    @property
    def cors_origins_list(self) -> list[str]:
        """Splits comma-separated origins into a clean list for FastAPI CORS middleware."""
        return [o.strip() for o in self.allowed_origins.split(",") if o.strip()]

    @property
    def is_gemini_configured(self) -> bool:
        """Returns True only when GEMINI_API_KEY is populated with a non-placeholder value."""
        raw = self.gemini_api_key.get_secret_value().strip()
        return bool(raw) and not raw.lower().startswith("your_")


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Returns the cached singleton Settings instance."""
    return Settings()