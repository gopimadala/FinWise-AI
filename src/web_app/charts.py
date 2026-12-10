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


def goal_projection_chart(
    years: Iterable[float],
    projected_values: Iterable[float],
    target_amount: float | None = None,
    goal_name: str = "Projected savings",
) -> go.Figure:
    """Create an illustrative savings-balance chart with a target line."""
    year_values = list(years)
    balance_values = list(projected_values)
    traces: list[go.Scatter] = [
        go.Scatter(
            x=year_values,
            y=balance_values,
            mode="lines+markers",
            name=f"{goal_name} balance",
            line={"color": "#20a66a", "width": 3},
            hovertemplate="Year %{x:.1f}<br>Balance $%{y:,.0f}<extra></extra>",
        )
    ]
    if target_amount is not None:
        traces.append(
            go.Scatter(
                x=year_values,
                y=[target_amount] * len(year_values),
                mode="lines",
                name="Target amount",
                line={"color": "#2f80ed", "width": 2, "dash": "dash"},
                hovertemplate="Target $%{y:,.0f}<extra></extra>",
            )
        )

    figure = go.Figure(data=traces)
    figure.update_layout(
        title=f"{goal_name} projection",
        xaxis_title="Year",
        yaxis_title="Projected savings balance",
        yaxis={"tickformat": "$,.0f"},
        margin={"t": 50, "r": 20, "b": 20, "l": 20},
        hovermode="x unified",
    )
    return figure
