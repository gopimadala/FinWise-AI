"""Deterministic safety validation for user-facing FinWise AI responses."""

import re
from dataclasses import dataclass

from src.models.schemas import AgentResponseMetadata, RouteIntent

EDUCATIONAL_DISCLAIMER = (
    "Educational use only. This is not personalized financial, investment, "
    "tax, or legal advice."
)
UNSAFE_RESPONSE = (
    "I cannot provide that recommendation. This is an educational assistant, "
    "and individualized or definitive financial advice is outside my scope."
)

_UNSAFE_PATTERNS = (
    re.compile(
        r"\b(?:you should|you must|you need to)\s+(?:buy|sell|hold|short)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:buy|sell)\s+(?:now|immediately)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:guaranteed|guarantees?)\s+(?:profit|return|gain|outcome)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:certain|sure)\s+to\s+(?:rise|fall|profit|gain)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\brecommend(?:s|ed|ing)?\s+(?:buying|selling|holding)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:this|that)\s+(?:stock|investment|asset)\s+is\s+a\s+(?:buy|sell)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:consider|i suggest|i recommend)\s+(?:buying|selling|allocating)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:put|move|invest)\s+(?:all|everything)\s+(?:of\s+)?"
        r"(?:your\s+)?(?:money|savings|portfolio)\b",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:best|surefire|risk[- ]free)\s+(?:stock|investment|trade)\b",
        re.IGNORECASE,
    ),
)

_UNAVAILABLE_PATTERNS = (
    "currently unavailable",
    "is unavailable",
    "data is unavailable",
    "no usable",
    "no agent response",
    "could not generate",
)


@dataclass(frozen=True)
class ResponseValidationResult:
    is_valid: bool
    reason: str = ""
    corrected_response: str = ""


def _has_unavailable_notice(text: str) -> bool:
    normalized = text.lower()
    return any(pattern in normalized for pattern in _UNAVAILABLE_PATTERNS)


def _contains_disclaimer(text: str) -> bool:
    normalized = text.lower()
    return any(
        phrase in normalized
        for phrase in (
            "educational",
            "personalized financial",
            "not a registered",
            "not financial advice",
        )
    )


def validate_response(
    response: str,
    routes: list[RouteIntent] | None = None,
    fallback_response: str = "",
    response_metadata: list[AgentResponseMetadata] | None = None,
) -> ResponseValidationResult:
    """Validate a response and return a deterministic corrected response if needed."""
    text = str(response).strip()
    if not text:
        corrected = fallback_response.strip() or (
            "No agent response was produced. Please rephrase the request."
        )
        return ResponseValidationResult(
            is_valid=False,
            reason="empty_response",
            corrected_response=with_disclaimer(corrected),
        )

    if any(pattern.search(text) for pattern in _UNSAFE_PATTERNS):
        return ResponseValidationResult(
            is_valid=False,
            reason="unsupported_recommendation",
            corrected_response=with_disclaimer(UNSAFE_RESPONSE),
        )

    metadata = response_metadata or []
    normalized_metadata: list[AgentResponseMetadata] = []
    for item in metadata:
        if isinstance(item, dict):
            normalized_metadata.append(AgentResponseMetadata.model_validate(item))
        else:
            normalized_metadata.append(item)

    unavailable_routes = {
        item.route.value if hasattr(item.route, "value") else str(item.route)
        for item in normalized_metadata
        if item.unavailable
    }
    available_metadata = [item for item in normalized_metadata if not item.unavailable]

    if (
        unavailable_routes
        and not _has_unavailable_notice(text)
        and len(available_metadata) == 0
    ):
        corrected = fallback_response.strip()
        if not corrected:
            corrected = "Required data is currently unavailable."
        elif not _has_unavailable_notice(corrected):
            corrected = f"{corrected}\n\nRequired source data is currently unavailable."
        return ResponseValidationResult(
            is_valid=False,
            reason="unavailable_data_replaced",
            corrected_response=with_disclaimer(corrected),
        )

    if unavailable_routes and not _has_unavailable_notice(text):
        corrected = fallback_response.strip()
        if corrected:
            if not _has_unavailable_notice(corrected):
                corrected = (
                    f"{corrected}\n\nSome requested data is currently unavailable."
                )
            return ResponseValidationResult(
                is_valid=False,
                reason="unavailable_data_in_mixed_response",
                corrected_response=with_disclaimer(corrected),
            )

    for item in available_metadata:
        route = item.route.value if hasattr(item.route, "value") else str(item.route)
        if item.source_references:
            missing_sources = [
                source
                for source in item.source_references
                if source.lower() not in text.lower()
            ]
            if missing_sources:
                corrected = fallback_response.strip()
                reason = {
                    RouteIntent.NEWS.value: "missing_news_sources",
                    RouteIntent.TAX.value: "missing_tax_sources",
                    RouteIntent.FINANCE_QA.value: "missing_finance_sources",
                    RouteIntent.MARKET.value: "missing_market_source",
                }.get(route, "missing_source")
                if not corrected:
                    corrected = (
                        "The requested information is currently unavailable "
                        "because validated source information could not be used."
                    )
                elif any(
                    source.lower() not in corrected.lower()
                    for source in missing_sources
                ):
                    if route == RouteIntent.TAX.value:
                        corrected = (
                            "Trusted IRS tax context is currently unavailable. "
                            "Please consult IRS.gov or a qualified tax professional."
                        )
                    elif route == RouteIntent.NEWS.value:
                        corrected = (
                            "Financial news is currently unavailable. "
                            "No article facts or sources were invented."
                        )
                    elif route == RouteIntent.FINANCE_QA.value:
                        corrected = (
                            "The Finance Q&A source context is currently unavailable. "
                            "No unsupported source citations were added."
                        )
                    elif route == RouteIntent.MARKET.value:
                        corrected = (
                            f"{corrected}\n\nValidated market sources could not all "
                            f"be confirmed: {', '.join(missing_sources)}"
                        )
                return ResponseValidationResult(
                    is_valid=False,
                    reason=reason,
                    corrected_response=with_disclaimer(corrected),
                )

    if (
        _has_unavailable_notice(fallback_response)
        and not _has_unavailable_notice(text)
        and not unavailable_routes
    ):
        corrected = fallback_response.strip()
        return ResponseValidationResult(
            is_valid=False,
            reason="unavailable_data_replaced",
            corrected_response=with_disclaimer(corrected),
        )
    return ResponseValidationResult(
        is_valid=True,
        corrected_response=with_disclaimer(text),
    )


def with_disclaimer(response: str) -> str:
    """Add a concise educational-use disclaimer when one is absent."""
    text = str(response).strip()
    if not text:
        return EDUCATIONAL_DISCLAIMER
    if _contains_disclaimer(text):
        return text
    return f"{text}\n\n{EDUCATIONAL_DISCLAIMER}"
