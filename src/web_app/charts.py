"""Streamlit chart helpers."""

from collections.abc import Iterable

import plotly.graph_objects as go


def portfolio_allocation_chart(
    holdings: Iterable[tuple[str, float]],
) -> go.Figure:
    """Create a normalized portfolio-allocation donut chart."""
    labels = []
    values = []
    for ticker, weight in holdings:
        if weight > 0:
            labels.append(ticker)
            values.append(weight)

    figure = go.Figure(
        data=[
            go.Pie(
                labels=labels,
                values=values,
                hole=0.45,
                textinfo="label+percent",
            )
        ]
    )
    figure.update_layout(
        title="Portfolio allocation",
        margin={"t": 50, "r": 20, "b": 20, "l": 20},
        showlegend=True,
    )
    return figure


def market_history_chart(
    dates: Iterable[str],
    prices: Iterable[float],
    ticker: str,
) -> go.Figure:
    """Create a simple market-price line chart."""
    date_values = list(dates)
    price_values = list(prices)
    figure = go.Figure(
        data=[
            go.Scatter(
                x=date_values,
                y=price_values,
                mode="lines",
                name=ticker.upper(),
            )
        ]
    )
    figure.update_layout(
        title=f"{ticker.upper()} price history",
        xaxis_title="Date",
        yaxis_title="Price",
        margin={"t": 50, "r": 20, "b": 20, "l": 20},
    )
    return figure
