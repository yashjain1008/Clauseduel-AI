"""
Deterministic Grounding Verifier, Word-Level Redline Diff Generator & Scoring Engine.

AI Engineering Concepts:
  1. Programmatic Grounding Verification: LLMs sometimes subtly paraphrase or invent
     contract quotes. Before trusting any redline, pure Python verifies whether
     `original_quote` actually appears in the submitted contract (exact normalized
     substring OR high-overlap SequenceMatcher window).
  2. Deterministic Redline Diffs: Never ask an LLM to output HTML `<del>`/`<ins>` tags
     (it wastes tokens and creates XSS risks). Instead, Gemini outputs clean replacement
     prose and Python's `difflib.SequenceMatcher` computes exact word-level diff ops!
  3. Neuro-Symbolic Scoring: Pure Python calculates `risk_score`, `leverage_score`,
     and `verdict` from structured clause severities so math is 100% deterministic.
"""

# dataclasses.dataclass: Lightweight immutable return container for deterministic scores
from dataclasses import dataclass
# difflib.SequenceMatcher: Standard-library longest-common-subsequence algorithm for word diffs & grounding
from difflib import SequenceMatcher
# re: Normalizes whitespace/punctuation for robust substring grounding checks
import re

# app.schemas: Strongly typed clause, diff, severity, and verdict contracts
from app.schemas import AuditedClause, ClauseSeverity, DiffSegment, OverallVerdict

_WS_RE = re.compile(r"\s+")
_WORD_TOKEN_RE = re.compile(r"\S+")

_SEVERITY_WEIGHTS: dict[ClauseSeverity, float] = {
    "LOW": 6.0,
    "MEDIUM": 14.0,
    "HIGH": 25.0,
    "CRITICAL": 38.0,
}

_SEVERITY_RANK: dict[ClauseSeverity, int] = {
    "CRITICAL": 4,
    "HIGH": 3,
    "MEDIUM": 2,
    "LOW": 1,
}


def _normalize_for_match(text: str) -> str:
    """Lowercases and normalizes whitespace & curly quotes for fair quote comparison."""
    text = text.replace("\u2018", "'").replace("\u2019", "'").replace("\u201c", '"').replace("\u201d", '"')
    return _WS_RE.sub(" ", text.strip().lower())


def verify_quote_grounding(quote: str, source_contract: str) -> tuple[bool, float]:
    """
    Checks whether `quote` actually exists inside `source_contract`.
    Returns `(is_grounded, similarity_score)` where similarity is in [0.0, 1.0].

    Algorithm:
      1. Fast path: Exact normalized substring check -> (True, 1.0).
      2. Fuzzy path: Token-window alignment using `SequenceMatcher` to handle minor
         line-wrap or punctuation differences -> grounded if similarity >= 0.78.
    """
    norm_quote = _normalize_for_match(quote)
    norm_source = _normalize_for_match(source_contract)

    if not norm_quote or not norm_source:
        return False, 0.0

    # Fast exact substring match (covers ~95% of well-grounded quotes in O(n))
    if norm_quote in norm_source:
        return True, 1.0

    # Sliding-window fuzzy fallback bounded to keep CPU O(n) even on 25k-char contracts
    quote_words = norm_quote.split()
    source_words = norm_source.split()
    q_len = len(quote_words)

    if q_len == 0 or len(source_words) == 0:
        return False, 0.0

    if len(source_words) <= q_len:
        sim = SequenceMatcher(None, quote_words, source_words).ratio()
        return sim >= 0.78, round(sim, 3)

    best_sim = 0.0
    step = max(1, q_len // 4)
    window_size = min(len(source_words), int(q_len * 1.25) + 2)

    for start in range(0, max(1, len(source_words) - q_len + 1), step):
        window = source_words[start : start + window_size]
        # Quick set-overlap prefilter skips unrelated windows before running SequenceMatcher
        overlap = len(set(quote_words) & set(window)) / max(1, len(set(quote_words)))
        if overlap < 0.45:
            continue
        sim = SequenceMatcher(None, quote_words, window).ratio()
        if sim > best_sim:
            best_sim = sim
        if best_sim >= 0.95:
            break

    return best_sim >= 0.78, round(best_sim, 3)


def compute_word_level_diff(original: str, proposed: str) -> list[DiffSegment]:
    """
    Computes a clean, word-level diff between `original` and `proposed` redline wording.
    Rendered safely in the browser using `textContent` (zero raw HTML injection).
    """
    orig_tokens = _WORD_TOKEN_RE.findall(original)
    prop_tokens = _WORD_TOKEN_RE.findall(proposed)

    matcher = SequenceMatcher(None, orig_tokens, prop_tokens)
    segments: list[DiffSegment] = []

    for tag, i1, i2, j1, j2 in matcher.get_opcodes():
        if tag == "equal":
            segments.append(DiffSegment(op="equal", text=" ".join(orig_tokens[i1:i2])))
        elif tag == "delete":
            segments.append(DiffSegment(op="delete", text=" ".join(orig_tokens[i1:i2])))
        elif tag == "insert":
            segments.append(DiffSegment(op="insert", text=" ".join(prop_tokens[j1:j2])))
        elif tag == "replace":
            segments.append(DiffSegment(op="delete", text=" ".join(orig_tokens[i1:i2])))
            segments.append(DiffSegment(op="insert", text=" ".join(prop_tokens[j1:j2])))

    return segments


@dataclass(frozen=True)
class ContractScoreResult:
    """Auditable deterministic contract risk and leverage metrics."""

    risk_score: int
    leverage_score: int
    verdict: OverallVerdict
    sorted_clauses: list[AuditedClause]


def compute_contract_score(
    *,
    audited_clauses: list[AuditedClause],
    fair_terms_count: int,
    prompt_injection_detected: bool,
) -> ContractScoreResult:
    """
    Deterministically sorts dynamically-returned clauses and computes risk & verdict.
    Sorting is mandatory because parallel LangGraph `Send` workers complete in arbitrary order!
    """
    sorted_clauses = sorted(
        audited_clauses,
        key=lambda c: (-_SEVERITY_RANK[c.severity], -c.confidence, c.clause_id),
    )

    if not sorted_clauses:
        base_risk = 25 if prompt_injection_detected else 8
        return ContractScoreResult(
            risk_score=base_risk,
            leverage_score=90,
            verdict="LOW_RISK_READY_TO_SIGN" if base_risk < 25 else "NEGOTIATE_BEFORE_SIGNING",
            sorted_clauses=[],
        )

    raw_risk = 0.0
    critical_count = 0
    deal_breaker_count = 0
    ungrounded_count = 0

    for clause in sorted_clauses:
        # Slightly discount weight if quote grounding failed so hallucinations can't dominate score
        grounding_factor = 1.0 if clause.quote_grounded else 0.65
        if not clause.quote_grounded:
            ungrounded_count += 1

        weight = _SEVERITY_WEIGHTS[clause.severity] * max(0.4, clause.confidence) * grounding_factor
        raw_risk += weight

        if clause.severity == "CRITICAL":
            critical_count += 1
        if clause.is_deal_breaker:
            deal_breaker_count += 1

    if prompt_injection_detected:
        raw_risk += 12.0

    # Fair terms give a modest offset ONLY when no critical deal-breaker exists
    fair_credit = 0.0 if deal_breaker_count > 0 else min(10.0, fair_terms_count * 2.5)
    risk_score = max(0, min(100, int(round(raw_risk - fair_credit))))

    # Hard safety floors for true deal-breakers
    if deal_breaker_count >= 2 or (critical_count >= 2 and deal_breaker_count >= 1):
        risk_score = max(risk_score, 85)
        verdict: OverallVerdict = "WALK_AWAY_DANGEROUS_TERMS"
    elif critical_count >= 1 or risk_score >= 65:
        risk_score = max(risk_score, 65)
        verdict = "HIGH_RISK_MAJOR_REDLINES"
    elif risk_score >= 28:
        verdict = "NEGOTIATE_BEFORE_SIGNING"
    else:
        verdict = "LOW_RISK_READY_TO_SIGN"

    # Leverage score estimates how negotiable the contract is (fewer extreme traps = higher leverage)
    leverage_penalty = (deal_breaker_count * 16) + (critical_count * 10) + (ungrounded_count * 5)
    leverage_score = max(15, min(95, 85 - leverage_penalty + min(10, fair_terms_count * 3)))

    return ContractScoreResult(
        risk_score=risk_score,
        leverage_score=leverage_score,
        verdict=verdict,
        sorted_clauses=sorted_clauses,
    )