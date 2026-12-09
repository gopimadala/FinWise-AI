from src.agents.response_validation import validate_response
from src.models.schemas import AgentResponseMetadata, RouteIntent


def test_validation_replaces_definitive_trade_recommendation():
    result = validate_response("You should buy this stock now.")

    assert result.is_valid is False
    assert result.reason == "unsupported_recommendation"
    assert "educational" in result.corrected_response.lower()
    assert "buy" not in result.corrected_response.lower()


def test_validation_replaces_indirect_trade_recommendation():
    result = validate_response("I suggest allocating everything to this investment.")

    assert result.is_valid is False
    assert result.reason == "unsupported_recommendation"


def test_validation_rejects_guaranteed_returns():
    result = validate_response("This investment has a guaranteed return.")

    assert result.is_valid is False
    assert result.reason == "unsupported_recommendation"


def test_validation_appends_educational_disclaimer():
    result = validate_response("Compound interest adds returns to principal.")

    assert result.is_valid is True
    assert "Educational use only" in result.corrected_response


def test_validation_requires_news_sources_for_available_news():
    result = validate_response(
        "The market rose after a major announcement.",
        routes=[RouteIntent.NEWS],
        fallback_response="Recent financial news.\n\nSources:\n- Example",
        response_metadata=[
            AgentResponseMetadata(
                route=RouteIntent.NEWS,
                source_references=["- Example"],
            )
        ],
    )

    assert result.is_valid is False
    assert result.reason == "missing_news_sources"
    assert "Sources:" in result.corrected_response


def test_validation_accepts_news_unavailable_response():
    result = validate_response(
        "Financial news is currently unavailable.",
        routes=[RouteIntent.NEWS],
        fallback_response="Financial news is currently unavailable.",
        response_metadata=[
            AgentResponseMetadata(route=RouteIntent.NEWS, unavailable=True)
        ],
    )

    assert result.is_valid is True


def test_validation_requires_tax_sources_for_available_tax_context():
    result = validate_response(
        "Roth IRA contributions are subject to annual limits.\n\nSources:\n- IRS",
        routes=[RouteIntent.TAX],
        fallback_response="Sources:\n- IRS Publication",
        response_metadata=[
            AgentResponseMetadata(
                route=RouteIntent.TAX,
                source_references=["- IRS"],
            )
        ],
    )

    assert result.is_valid is True


def test_validation_replaces_tax_answer_missing_sources():
    result = validate_response(
        "Roth IRA contributions are subject to annual limits.",
        routes=[RouteIntent.TAX],
        fallback_response="General answer.",
        response_metadata=[
            AgentResponseMetadata(
                route=RouteIntent.TAX,
                source_references=["- IRS Publication"],
            )
        ],
    )

    assert result.is_valid is False
    assert result.reason == "missing_tax_sources"
    assert "IRS" in result.corrected_response


def test_validation_replaces_unavailable_data_with_fallback():
    result = validate_response(
        "AAPL rose to 300.",
        routes=[RouteIntent.MARKET],
        fallback_response="Market data is currently unavailable.",
        response_metadata=[
            AgentResponseMetadata(route=RouteIntent.MARKET, unavailable=True)
        ],
    )

    assert result.is_valid is False
    assert result.reason == "unavailable_data_replaced"
    assert "unavailable" in result.corrected_response.lower()


def test_validation_replaces_missing_market_source():
    result = validate_response(
        "AAPL closed higher today.",
        routes=[RouteIntent.MARKET],
        fallback_response="AAPL closed at 210.25\nSource: Alpha Vantage",
        response_metadata=[
            AgentResponseMetadata(
                route=RouteIntent.MARKET,
                source_references=["Alpha Vantage", "2026-12-03"],
            )
        ],
    )

    assert result.is_valid is False
    assert result.reason == "missing_market_source"
    assert "Source: Alpha Vantage" in result.corrected_response


def test_validation_handles_empty_response():
    result = validate_response(
        " ",
        fallback_response="Please rephrase the question.",
    )

    assert result.is_valid is False
    assert result.reason == "empty_response"
    assert "Please rephrase" in result.corrected_response


def test_validation_requires_finance_rag_source_reference():
    result = validate_response(
        "Inflation reduces purchasing power.",
        routes=[RouteIntent.FINANCE_QA],
        fallback_response="Inflation reduces purchasing power.",
        response_metadata=[
            AgentResponseMetadata(
                route=RouteIntent.FINANCE_QA,
                source_references=["Inflation Basics | inflation.txt"],
            )
        ],
    )

    assert result.is_valid is False
    assert result.reason == "missing_finance_sources"


def test_validation_accepts_finance_rag_with_valid_source_reference():
    result = validate_response(
        "Inflation reduces purchasing power.\n\nSources: Inflation Basics | inflation.txt",
        routes=[RouteIntent.FINANCE_QA],
        fallback_response="Inflation reduces purchasing power.",
        response_metadata=[
            AgentResponseMetadata(
                route=RouteIntent.FINANCE_QA,
                source_references=["Inflation Basics | inflation.txt"],
            )
        ],
    )

    assert result.is_valid is True


def test_validation_preserves_available_route_in_mixed_fallback():
    result = validate_response(
        "The requested market summary.",
        routes=[RouteIntent.MARKET, RouteIntent.NEWS],
        fallback_response=(
            "AAPL market performance.\nFinancial news is currently unavailable."
        ),
        response_metadata=[
            AgentResponseMetadata(
                route=RouteIntent.MARKET,
                source_references=[],
            ),
            AgentResponseMetadata(route=RouteIntent.NEWS, unavailable=True),
        ],
    )

    assert result.is_valid is False
    assert result.reason == "unavailable_data_in_mixed_response"
    assert "AAPL market performance" in result.corrected_response
