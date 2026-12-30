"""
Strongly-Typed Pydantic v2 Contracts for:
  1. Incoming HTTP API Requests (with validation & anti-abuse guards)
  2. Gemini Structured Output Schemas (enforced via native json_schema constrained decoding)
  3. Deterministic Grounding, Word-Level Redline Diff, Reflection History & FinOps Models

AI Engineering Concept — Schema-Driven Multi-Agent Contracts:
Every handoff between LangGraph nodes (Extractor -> Send Workers -> Reducer -> Critic)
uses explicit Pydantic models. Gemini reads every `Field(description=...)` string as
part of its JSON Schema prompt, making field descriptions an active part of prompt engineering.
"""

# re: Regular expressions to strip unsafe control characters from user input
import re
# typing.Literal: Closed enum string sets enforced by both Pydantic and Gemini JSON Schema
from typing import Literal

# pydantic.BaseModel: Runtime-validated data model base class
# pydantic.ConfigDict: Controls strict validation behavior (e.g., forbidding unknown JSON keys)
# pydantic.Field: Declares constraints, defaults, and schema descriptions read by Gemini
# pydantic.field_validator: Runs custom field sanitization & quality checks
from pydantic import BaseModel, ConfigDict, Field, field_validator

ContractType = Literal[
    "FREELANCE_MSA",
    "APARTMENT_LEASE",
    "EMPLOYMENT_OFFER_NDA",
    "SAAS_VENDOR_AGREEMENT",
    "GENERAL_CONTRACT",
]
NegotiationStance = Literal["COLLABORATIVE", "FIRM", "HARDLINE"]
ClauseSeverity = Literal["LOW", "MEDIUM", "HIGH", "CRITICAL"]
OverallVerdict = Literal[
    "LOW_RISK_READY_TO_SIGN",
    "NEGOTIATE_BEFORE_SIGNING",
    "HIGH_RISK_MAJOR_REDLINES",
    "WALK_AWAY_DANGEROUS_TERMS",
]
DiffOp = Literal["equal", "delete", "insert"]
ModelTier = Literal["worker", "reasoning"]

# Strips non-printable ASCII control bytes while keeping normal newlines/tabs
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


def _clean_text(value: str) -> str:
    return _CONTROL_CHARS_RE.sub("", value).strip()


# =============================================================================
# 1. INCOMING API REQUEST CONTRACT
# =============================================================================


class ContractAnalysisRequest(BaseModel):
    """Payload submitted to audit and redline a contract."""

    # Reject unknown fields immediately (prevents silent typos & parameter pollution)
    model_config = ConfigDict(extra="forbid")

    contract_title: str = Field(
        default="Untitled Agreement",
        min_length=2,
        max_length=160,
        description="Human-readable name of the contract.",
    )
    contract_type: ContractType = Field(
        default="FREELANCE_MSA",
        description="Category of contract to calibrate market-standard benchmarks.",
    )
    user_role: str = Field(
        default="Individual Signer / Freelancer / Tenant",
        min_length=2,
        max_length=120,
        description="Which side of the contract you represent (e.g., 'Tenant', 'Freelance Engineer', 'Startup Buyer').",
    )
    negotiation_stance: NegotiationStance = Field(
        default="FIRM",
        description="Tone target for the drafted counter-proposal email.",
    )
    jurisdiction: str = Field(
        default="General Commercial Practice (Non-Jurisdictional)",
        min_length=2,
        max_length=120,
        description="Optional country/state context (informational only; not legal advice).",
    )
    contract_text: str = Field(
        ...,
        min_length=80,
        max_length=25000,
        description="Full contract or selected clauses to audit (80 to 25,000 characters).",
    )

    @field_validator("contract_title", "user_role", "jurisdiction", "contract_text")
    @classmethod
    def sanitize_text_fields(cls, value: str) -> str:
        return _clean_text(value)

    @field_validator("contract_text")
    @classmethod
    def validate_readable_contract(cls, value: str) -> str:
        """Prevents punctuation spam or empty boilerplate from burning Gemini quota."""
        alpha_count = sum(1 for ch in value if ch.isalpha())
        if len(value) < 80 or (alpha_count / max(len(value), 1)) < 0.40:
            raise ValueError(
                "contract_text must contain at least 80 characters of meaningful readable contract language."
            )
        return value


# =============================================================================
# 2. GEMINI STRUCTURED OUTPUT SCHEMAS (Used across Dynamic Send & Reflection)
# =============================================================================


class ExtractedClause(BaseModel):
    """A single potentially risky or negotiable clause discovered by the Extractor node."""

    clause_id: str = Field(
        ...,
        min_length=2,
        max_length=32,
        description="Short stable identifier like 'C1', 'C2', or 'Section 4.2'.",
    )
    clause_title: str = Field(
        ...,
        min_length=3,
        max_length=120,
        description="Concise title naming the clause topic (e.g., 'Unlimited Indemnification', 'IP Ownership Grab').",
    )
    original_quote: str = Field(
        ...,
        min_length=15,
        max_length=1200,
        description="EXACT verbatim substring copied from the contract text. Do NOT paraphrase.",
    )
    initial_concern: str = Field(
        ...,
        min_length=10,
        max_length=280,
        description="1-sentence reason why this clause requires deeper forensic redlining.",
    )


class ClauseExtractionOutput(BaseModel):
    """Output of the Orchestrator/Extractor node before dynamic Send fan-out."""

    extracted_clauses: list[ExtractedClause] = Field(
        default_factory=list,
        max_length=8,
        description=(
            "Up to 8 distinct risky, one-sided, or ambiguous clauses ranked by risk. "
            "Return an empty list ONLY if the contract is genuinely balanced and fair."
        ),
    )
    fair_terms_noted: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Up to 5 balanced, signer-friendly terms already present in the contract.",
    )


class ClauseAuditLLMOutput(BaseModel):
    """Output of each dynamically spawned `audit_clause_worker` (Worker Tier)."""

    severity: ClauseSeverity = Field(
        ...,
        description=(
            "LOW = minor polish; MEDIUM = worth pushing back; "
            "HIGH = materially one-sided financial/IP/exit risk; "
            "CRITICAL = deal-breaker trap (unlimited liability, retroactive IP theft, unilateral fee hikes, non-compete trap)."
        ),
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Confidence from 0.0 to 1.0 grounded in the verbatim clause text.",
    )
    risk_explanation: str = Field(
        ...,
        min_length=15,
        max_length=450,
        description="Plain-English explanation of the worst-case real-world scenario for the user.",
    )
    market_standard: str = Field(
        ...,
        min_length=10,
        max_length=300,
        description="What fair, standard commercial practice normally looks like for this clause.",
    )
    proposed_redline: str = Field(
        ...,
        min_length=15,
        max_length=1200,
        description=(
            "Drop-in replacement wording for the original clause that protects the user while "
            "remaining reasonable enough for the counterparty to accept."
        ),
    )
    fallback_position: str = Field(
        ...,
        min_length=10,
        max_length=280,
        description="Pragmatic compromise position if the counterparty rejects the primary redline.",
    )
    is_deal_breaker: bool = Field(
        default=False,
        description="True ONLY if signing this clause unchanged creates severe uncapped/unacceptable exposure.",
    )


class NegotiationDraftLLMOutput(BaseModel):
    """Output of the `reduce_and_draft` node (Reasoning Tier)."""

    executive_summary: str = Field(
        ...,
        min_length=25,
        max_length=550,
        description="2-3 sentence executive brief grounded strictly in the audited clauses and deterministic verdict.",
    )
    email_subject: str = Field(
        ...,
        min_length=5,
        max_length=160,
        description="Polite, clear email subject line for sending the redline counter-proposal.",
    )
    negotiation_email: str = Field(
        ...,
        min_length=80,
        max_length=3500,
        description=(
            "Ready-to-send negotiation email matching the requested stance, addressing all CRITICAL "
            "and HIGH clauses with concrete replacement terms, without sounding legally hostile."
        ),
    )
    walk_away_triggers: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Concrete conditions under which the signer should politely decline to sign.",
    )


class CriticEvaluationLLMOutput(BaseModel):
    """Output of the `adversarial_critic` Evaluator node (Reasoning Tier)."""

    approved: bool = Field(
        ...,
        description="True ONLY if the draft passes all rubric checks (coverage, stance tone, accuracy, clarity).",
    )
    quality_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Overall draft quality score from 0 to 100.",
    )
    strengths: list[str] = Field(
        default_factory=list,
        max_length=4,
        description="What the draft does well.",
    )
    issues_found: list[str] = Field(
        default_factory=list,
        max_length=5,
        description="Specific gaps, missed HIGH/CRITICAL clauses, tone mismatches, or invented concessions.",
    )
    revision_instructions: str = Field(
        default="",
        max_length=600,
        description="Actionable rewrite directives if approved=False; empty string if approved=True.",
    )


# =============================================================================
# 3. ENRICHED OUTPUT, DIFF, REFLECTION & FINOPS MODELS
# =============================================================================


class DiffSegment(BaseModel):
    """Single word-level redline diff token produced deterministically by Python `difflib`."""

    op: DiffOp
    text: str


class AuditedClause(BaseModel):
    """Complete audited clause combining Gemini redline analysis + Python grounding & diff checks."""

    clause_id: str
    clause_title: str
    original_quote: str
    severity: ClauseSeverity
    confidence: float = Field(..., ge=0.0, le=1.0)
    risk_explanation: str
    market_standard: str
    proposed_redline: str
    fallback_position: str
    is_deal_breaker: bool
    # Deterministic Grounding Guardrail fields:
    quote_grounded: bool = Field(
        description="True if original_quote verified against submitted contract text."
    )
    grounding_similarity: float = Field(..., ge=0.0, le=1.0)
    word_diff: list[DiffSegment] = Field(default_factory=list)


class DraftRevisionRecord(BaseModel):
    """Snapshot of one negotiation draft iteration for transparent reflection auditability."""

    revision_number: int
    email_subject: str
    negotiation_email: str
    executive_summary: str
    walk_away_triggers: list[str]


class CriticReviewRecord(BaseModel):
    """Snapshot of one Adversarial Critic evaluation round."""

    revision_number: int
    approved: bool
    quality_score: int
    issues_found: list[str]
    revision_instructions: str
    deterministic_override: bool = False


class TokenUsageRecord(BaseModel):
    """Single LLM call usage record captured via `include_raw=True`."""

    node_name: str
    model_name: str
    tier: ModelTier
    input_tokens: int = 0
    output_tokens: int = 0


class FinOpsSummary(BaseModel):
    """Aggregated provider-reported token telemetry showing heterogeneous tiering offload."""

    total_llm_calls: int
    worker_tier_model: str
    reasoning_tier_model: str
    worker_input_tokens: int
    worker_output_tokens: int
    reasoning_input_tokens: int
    reasoning_output_tokens: int
    total_tokens: int
    worker_token_share_pct: float = Field(
        default=0.0,
        ge=0.0,
        le=100.0,
        description="Percentage of total tokens handled by the lighter worker tier instead of the reasoning tier.",
    )


class AnalysisMetadata(BaseModel):
    """Operational telemetry returned with every response."""

    cached: bool
    degraded: bool
    worker_errors: list[str] = Field(default_factory=list)
    clauses_extracted: int
    clauses_audited: int
    reflection_cycles: int
    latency_ms: int
    pii_redacted_count: int
    finops: FinOpsSummary


class ContractAnalysisResponse(BaseModel):
    """Final contract redline report, reflection audit trail, and negotiation kit."""

    request_id: str
    disclaimer: str = (
        "Informational AI contract risk analysis only — NOT formal legal advice. "
        "Consult a licensed attorney for binding legal counsel."
    )
    verdict: OverallVerdict
    risk_score: int = Field(..., ge=0, le=100)
    leverage_score: int = Field(
        ...,
        ge=0,
        le=100,
        description="Estimated negotiation feasibility score (higher = easier to request standard edits).",
    )
    executive_summary: str
    email_subject: str
    negotiation_email: str
    walk_away_triggers: list[str]
    audited_clauses: list[AuditedClause]
    fair_terms_noted: list[str]
    draft_history: list[DraftRevisionRecord]
    critic_reviews: list[CriticReviewRecord]
    security_notices: list[str]
    metadata: AnalysisMetadata