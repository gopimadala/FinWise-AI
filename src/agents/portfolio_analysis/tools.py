"""Tools for portfolio allocation and diversification analysis."""

import re
import math
from collections import defaultdict

from src.models.schemas import (
    PortfolioAllocation,
    PortfolioAnalysis,
    PortfolioHolding,
    PortfolioInput,
)


def normalize_portfolio_ticker(ticker: str) -> str:
    """Normalize a portfolio ticker or symbol."""
    normalized = re.sub(r"[^A-Z0-9.^-]", "", ticker.upper())
    return normalized


def _parse_text_holdings(text: str) -> dict[str, float]:
    holdings: dict[str, float] = defaultdict(float)

    for line in re.split(r"[;\n]", text):
        line = line.strip()
        if not line:
            continue

        parts = [part.strip() for part in line.split(",", 1)]
        if len(parts) == 2:
            ticker = normalize_portfolio_ticker(parts[0])
            try:
                value = float(parts[1].replace("%", "").strip())
            except ValueError:
                raise ValueError(f"Invalid holding value in row: {line}")
            if not ticker:
                raise ValueError(f"Invalid ticker in row: {line}")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"Holding value must be positive and finite: {line}")
            holdings[ticker] += value
            continue

        matches = re.findall(
            r"\b([A-Z][A-Z0-9]{0,4}(?:\.[A-Z])?)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)%?",
            line.upper(),
        )
        for ticker_text, value_text in matches:
            ticker = normalize_portfolio_ticker(ticker_text)
            value = float(value_text)
            if not ticker or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Invalid holding in row: {line}")
            holdings[ticker] += value

        if not matches:
            matches = re.findall(
                r"\b([A-Z][A-Z0-9]{0,4}(?:\.[A-Z])?)\s+([0-9]+(?:\.[0-9]+)?)%?",
                line.upper(),
            )
            for ticker_text, value_text in matches:
                ticker = normalize_portfolio_ticker(ticker_text)
                value = float(value_text)
                if not ticker or not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid holding in row: {line}")
                holdings[ticker] += value

        if not matches:
            raise ValueError(f"Invalid portfolio holding row: {line}")

    return dict(holdings)


def parse_portfolio_holdings(
    holdings: PortfolioInput | dict | list | str,
) -> PortfolioInput:
    """Parse structured or text portfolio holdings into a validated input."""
    if isinstance(holdings, PortfolioInput):
        parsed = holdings
    elif isinstance(holdings, dict):
        if "holdings" in holdings:
            parsed = PortfolioInput.model_validate(holdings)
        else:
            parsed = PortfolioInput(
                holdings=[
                    PortfolioHolding(ticker=str(ticker), value=float(value))
                    for ticker, value in holdings.items()
                ]
            )
    elif isinstance(holdings, list):
        normalized_holdings: list[dict] = []
        for item in holdings:
            if isinstance(item, PortfolioHolding):
                normalized_holdings.append(item.model_dump())
            elif isinstance(item, dict):
                normalized_holdings.append(item)
            elif isinstance(item, (tuple, list)) and len(item) == 2:
                normalized_holdings.append(
                    {"ticker": str(item[0]), "value": item[1]}
                )
            elif isinstance(item, str):
                values = _parse_text_holdings(item)
                normalized_holdings.extend(
                    {"ticker": ticker, "value": value}
                    for ticker, value in values.items()
                )
        parsed = PortfolioInput.model_validate({"holdings": normalized_holdings})
    elif isinstance(holdings, str):
        values = _parse_text_holdings(holdings)
        parsed = PortfolioInput(
            holdings=[
                PortfolioHolding(ticker=ticker, value=value)
                for ticker, value in values.items()
            ]
        )
    else:
        raise ValueError("Portfolio holdings must be structured or text-based.")
    if not parsed.holdings:
        raise ValueError("At least one portfolio holding is required.")
    return parsed


def calculate_portfolio_allocation(
    portfolio: PortfolioInput | dict | list | str,
) -> PortfolioAnalysis:
    """Calculate allocation, concentration, and diversification metrics."""
    parsed = parse_portfolio_holdings(portfolio)
    combined: dict[str, float] = defaultdict(float)
    for holding in parsed.holdings:
        combined[holding.ticker] += holding.value

    total_value = sum(combined.values())
    if not math.isfinite(total_value) or total_value <= 0:
        raise ValueError("Portfolio total value must be finite and positive.")
    allocations = [
        PortfolioAllocation(
            ticker=ticker,
            value=value,
            weight=value / total_value,
        )
        for ticker, value in combined.items()
    ]
    allocations.sort(key=lambda allocation: allocation.weight, reverse=True)

    weights = [allocation.weight for allocation in allocations]
    hhi = sum(weight * weight for weight in weights)
    effective_number = 1 / hhi if hhi > 0 else 0.0
    largest_weight = weights[0] if weights else 0.0
    top_three_weight = sum(weights[:3])

    if hhi >= 0.25 or largest_weight >= 0.50:
        concentration_level = "High concentration"
        diversification_assessment = (
            "The listed holdings are concentrated in a small number of positions "
            "or a large top holding."
        )
    elif hhi >= 0.15 or largest_weight >= 0.35:
        concentration_level = "Moderate concentration"
        diversification_assessment = (
            "The listed holdings show moderate concentration; diversification may "
            "depend on assets, sectors, geographies, and currencies not visible here."
        )
    else:
        concentration_level = "Lower concentration"
        diversification_assessment = (
            "The listed holding weights are relatively spread out, although sector "
            "and asset-class diversification cannot be inferred from tickers alone."
        )

    return PortfolioAnalysis(
        total_value=total_value,
        allocations=allocations,
        largest_holding=allocations[0].ticker,
        largest_weight=largest_weight,
        top_three_weight=top_three_weight,
        herfindahl_hirschman_index=hhi,
        effective_number_of_holdings=effective_number,
        concentration_level=concentration_level,
        diversification_assessment=diversification_assessment,
    )


def analyze_concentration(
    portfolio: PortfolioInput | dict | list | str,
) -> dict:
    """Return concentration fields from a portfolio analysis."""
    analysis = calculate_portfolio_allocation(portfolio)
    return {
        "largest_holding": analysis.largest_holding,
        "largest_weight": analysis.largest_weight,
        "top_three_weight": analysis.top_three_weight,
        "herfindahl_hirschman_index": analysis.herfindahl_hirschman_index,
        "effective_number_of_holdings": analysis.effective_number_of_holdings,
        "concentration_level": analysis.concentration_level,
        "diversification_assessment": analysis.diversification_assessment,
    }


def analyze_portfolio(
    portfolio: PortfolioInput | dict | list | str,
) -> PortfolioAnalysis:
    """Analyze a portfolio supplied in structured or text form."""
    return calculate_portfolio_allocation(portfolio)


calculate_allocation = calculate_portfolio_allocation
analyze_diversification = analyze_concentration
