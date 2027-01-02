"""Deterministic post-generation verifier for NEXUS Portfolio AI.

Scope & limitations:
    This module performs lightweight, deterministic checks for:
      1. Citation existence: `[kb:...]` and `[facts:...]` inline citations must
         belong to the set of citations actually retrieved/supplied for the turn.
      2. Numeric grounding: non-exempt numeric claims in the LLM answer must be
         grounded in the turn's supplied context (retrieved chunks + supplied
         structured context, explicitly excluding SYSTEM_PROMPT), or appear in
         the user's question inside a negated sentence.

    This verifier does NOT perform full semantic entailment or claim-level NLI.

Documented numeric exemptions:
    - Numbers inside URLs (`https://...`, `www....`) and email addresses.
    - Numbers inside inline citation tags (`[kb:...]`, `[facts:...]`).
    - Digits embedded inside alphanumeric identifiers (e.g., `HTML5`, `SHA256`, `S3`, `v3`).
    - Standalone small integers `0` through `10` (without decimals or `%` signs).
"""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Iterable

_URL_RE = re.compile(r"https?://[^\s)\]>]+|www\.[^\s)\]>]+", re.IGNORECASE)
_EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_CITATION_TAG_RE = re.compile(r"\[((?:kb|facts):[A-Za-z0-9_.:/-]+)\](?!\()")
_MARKDOWN_LINK_RE = re.compile(r"\[([^\]]+)\]\(([^)]+)\)")
_NUM_TOKEN_RE = re.compile(
    r"(?<![A-Za-z0-9_.])((?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?)(%?)"
)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|none|neither|nor|incorrect|false|untrue|"
    r"didn'?t|isn'?t|wasn'?t|aren'?t|weren'?t|hasn'?t|haven'?t|"
    r"doesn'?t|don'?t|cannot|can'?t|without|rather\s+than|instead\s+of)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class _ParsedNumber:
    raw: str
    value: float
    is_percent: bool
    decimals: int


@dataclass(frozen=True)
class VerificationResult:
    passed: bool
    invalid_citations: list[str]
    cited_ids: list[str]
    citation_coverage: float
    ungrounded_numbers: list[str]
    failure_reasons: list[str]


def extract_citations(text: str) -> list[str]:
    """Extracts inline `[kb:...]` and `[facts:...]` citation IDs, ignoring Markdown links."""
    return _CITATION_TAG_RE.findall(text or "")


def _strip_exempt_spans(text: str) -> str:
    """Removes URLs, emails, Markdown link URLs, and citation tags before numeric extraction."""
    cleaned = _MARKDOWN_LINK_RE.sub(lambda m: m.group(1), text or "")
    cleaned = _CITATION_TAG_RE.sub(" ", cleaned)
    cleaned = _URL_RE.sub(" ", cleaned)
    cleaned = _EMAIL_RE.sub(" ", cleaned)
    return cleaned


def _extract_numbers(text: str) -> list[_ParsedNumber]:
    cleaned = _strip_exempt_spans(text)
    parsed: list[_ParsedNumber] = []
    for num_str, pct_str in _NUM_TOKEN_RE.findall(cleaned):
        normalized = num_str.replace(",", "")
        if "." in normalized:
            decimals = len(normalized.split(".", 1)[1])
        else:
            decimals = 0
        try:
            val = float(normalized)
        except ValueError:
            continue
        parsed.append(
            _ParsedNumber(
                raw=f"{num_str}{pct_str}",
                value=val,
                is_percent=bool(pct_str),
                decimals=decimals,
            )
        )
    return parsed


def _is_small_integer_exempt(num: _ParsedNumber) -> bool:
    return (not num.is_percent) and num.decimals == 0 and (0.0 <= num.value <= 10.0)


def _number_matches_context(ans_num: _ParsedNumber, ctx_nums: list[_ParsedNumber]) -> bool:
    for ctx in ctx_nums:
        if not ans_num.is_percent:
            if (not ctx.is_percent) and abs(ctx.value - ans_num.value) <= 1e-9:
                return True
            if ctx.is_percent and abs((ctx.value / 100.0) - ans_num.value) <= 1e-9:
                return True
            # Rounding to fewer decimals (e.g., 0.9789 -> 0.98); bare percent 97.89 does NOT match 0.9789.
            if ans_num.decimals >= 1 and (not ctx.is_percent) and ctx.decimals > ans_num.decimals:
                tol = 0.5 * (10.0 ** (-ans_num.decimals)) + 1e-12
                if abs(ctx.value - ans_num.value) <= tol:
                    return True
        else:
            if ctx.is_percent and abs(ctx.value - ans_num.value) <= 1e-9:
                return True
            # Explicit % in answer matches decimal proportion in context (0.9789 -> 97.89%)
            # or un-suffixed percentage score (91.54 -> 91.54%).
            if (not ctx.is_percent) and (0.0 <= ctx.value <= 1.0):
                scaled = ctx.value * 100.0
                if abs(scaled - ans_num.value) <= 1e-6:
                    return True
                if ans_num.decimals >= 1 and ctx.decimals > ans_num.decimals + 2:
                    tol = 0.5 * (10.0 ** (-ans_num.decimals)) + 1e-9
                    if abs(scaled - ans_num.value) <= tol:
                        return True
            if (not ctx.is_percent) and abs(ctx.value - ans_num.value) <= 1e-9:
                return True
            if ctx.is_percent and ans_num.decimals >= 1 and ctx.decimals > ans_num.decimals:
                tol = 0.5 * (10.0 ** (-ans_num.decimals)) + 1e-9
                if abs(ctx.value - ans_num.value) <= tol:
                    return True
    return False


def _compute_citation_coverage(answer: str, allowed_set: set[str]) -> float:
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(answer or "") if s.strip()]
    if not sentences:
        return 0.0
    cited_sentences = 0
    for sent in sentences:
        cids = extract_citations(sent)
        if any(cid in allowed_set for cid in cids):
            cited_sentences += 1
    return round(cited_sentences / len(sentences), 4)


def verify_response(
    answer: str,
    allowed_citation_ids: Iterable[str],
    supplied_context: str,
    question: str,
) -> VerificationResult:
    """Verifies non-empty output, citation existence, and numeric grounding against supplied_context only."""
    safe_answer = answer if isinstance(answer, str) else ""
    allowed_set = set(allowed_citation_ids)
    cited_ids = extract_citations(safe_answer)
    invalid_citations = sorted({cid for cid in cited_ids if cid not in allowed_set})
    citation_coverage = _compute_citation_coverage(safe_answer, allowed_set)

    ctx_nums = _extract_numbers(supplied_context)
    q_nums = _extract_numbers(question)

    ungrounded_numbers: list[str] = []
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(safe_answer) if s.strip()]
    for sent in sentences:
        has_negation = bool(_NEGATION_RE.search(sent))
        for num in _extract_numbers(sent):
            if _is_small_integer_exempt(num):
                continue
            if _number_matches_context(num, ctx_nums):
                continue
            # Question-only numbers are allowed ONLY in a negated sentence (rejects false-premise echo).
            if has_negation and _number_matches_context(num, q_nums):
                continue
            ungrounded_numbers.append(num.raw)

    failure_reasons: list[str] = []
    if not safe_answer.strip():
        failure_reasons.append("empty_response")
    if invalid_citations:
        failure_reasons.append("invalid_citation")
    if ungrounded_numbers:
        failure_reasons.append("ungrounded_number")

    return VerificationResult(
        passed=(not failure_reasons),
        invalid_citations=invalid_citations,
        cited_ids=cited_ids,
        citation_coverage=citation_coverage,
        ungrounded_numbers=ungrounded_numbers,
        failure_reasons=failure_reasons,
    )
