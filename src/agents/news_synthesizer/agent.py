"""Financial news summarization agent."""

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from src.agents.news_synthesizer.tools import (
    get_financial_news,
    is_valid_article_url,
)
from src.core.llm import LLMConfigurationError, get_chat_model
from src.core.prompts import NEWS_SYNTHESIZER_SYSTEM_PROMPT
from src.data.news_data.news_data_service import NewsDataService
from src.models.schemas import AgentResponseMetadata, RouteIntent
from src.workflow.state import FinWiseState

logger = logging.getLogger(__name__)


def _extract_response_content(result: object) -> str:
    content = getattr(result, "content", result)
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        text_parts: list[str] = []
        for item in content:
            if isinstance(item, dict):
                text = item.get("text")
                if isinstance(text, str):
                    text_parts.append(text)
            elif isinstance(item, str):
                text_parts.append(item)
        return "".join(text_parts).strip()
    return str(content).strip() if content is not None else ""


def _deduplicate_articles(articles: list[dict[str, str]]) -> list[dict[str, str]]:
    unique: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for article in articles:
        url = str(article.get("url", "")).strip()
        title = str(article.get("title", "")).strip()
        if not title or not url or not is_valid_article_url(url):
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        unique.append(article)
    return unique


def _format_news_context(news: dict) -> tuple[str, list[str], str]:
    articles = _deduplicate_articles(news.get("articles", []))
    if not articles:
        return "", [], "No usable news articles were retrieved."

    context_rows: list[str] = []
    citations: list[str] = []
    for article in articles:
        title = article.get("title", "Untitled article")
        publisher = article.get("publisher", "Unknown publisher")
        published_at = article.get("published_at", "").strip()
        url = article.get("url", "")
        summary = article.get("summary", "").strip()
        timestamp_text = published_at or "Publication timestamp unavailable"

        context_rows.append(
            f"Title: {title}\n"
            f"Publisher: {publisher}\n"
            f"Published: {timestamp_text}\n"
            f"URL: {url}\n"
            f"Summary: {summary or 'Summary unavailable'}"
        )
        citations.append(f"- {title} ({publisher}, {timestamp_text}): {url}")

    return (
        "\n\n".join(context_rows),
        citations,
        (
            f"Provider: {news.get('source', 'Unknown source')}\n"
            f"Freshness: {news.get('freshness', 'provider news feed')}"
        ),
    )


def _format_deterministic_summary(
    articles: list[dict[str, str]],
    citations: list[str],
    source_context: str,
) -> str:
    rows: list[str] = []
    for article in articles[:10]:
        title = article.get("title", "Untitled article")
        published_at = article.get("published_at", "").strip()
        publisher = article.get("publisher", "Unknown publisher")
        timestamp_text = published_at or "timestamp unavailable"
        summary = article.get("summary", "").strip()
        rows.append(
            f"- {title} - {publisher}, {timestamp_text}"
            + (f". {summary}" if summary else "")
        )

    response = "Recent financial news:\n" + "\n".join(rows)
    if source_context:
        response += f"\n\n{source_context}"
    if citations:
        response += "\n\nSources:\n" + "\n".join(citations)
    response += (
        "\n\nThis is a factual news summary for educational purposes, not a "
        "prediction or a personalized investment recommendation."
    )
    return response


def news_synthesizer_agent(
    state: FinWiseState,
    chat_model: BaseChatModel | None = None,
    news_service: NewsDataService | None = None,
) -> dict:
    """Retrieve and summarize sourced financial news."""
    query = state.get("query", "").strip()
    if not query:
        return {
            "responses": [
                "Please provide a financial topic or ticker for a news summary."
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.NEWS, unavailable=True)
            ],
        }

    try:
        news = get_financial_news(query, limit=10, service=news_service)
    except Exception:
        logger.exception("Financial news retrieval failed.")
        news = {"error": "Financial news retrieval is currently unavailable."}

    if "error" in news:
        return {
            "responses": [
                (
                    "Financial news is currently unavailable: "
                    f"{news['error']} No article facts or sources were invented."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.NEWS, unavailable=True)
            ],
        }

    news_context, citations, source_context = _format_news_context(news)
    articles = _deduplicate_articles(news.get("articles", []))
    if not articles:
        return {
            "responses": [
                (
                    "Financial news was retrieved, but no usable articles with valid "
                    "titles, HTTPS URLs, or source data were available. "
                    "No article facts or sources were invented."
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(route=RouteIntent.NEWS, unavailable=True)
            ],
        }

    if chat_model is None:
        try:
            chat_model = get_chat_model()
        except LLMConfigurationError as exc:
            logger.info("News Synthesizer LLM unavailable: %s", exc)
            return {
                "responses": [
                    _format_deterministic_summary(
                        articles,
                        citations,
                        source_context,
                    )
                ],
                "response_metadata": [
                    AgentResponseMetadata(
                        route=RouteIntent.NEWS,
                        source_references=citations,
                    )
                ],
            }

    conversation_messages = list(state.get("messages", []))
    if not conversation_messages:
        conversation_messages = [HumanMessage(content=query)]

    prompt_messages = [
        SystemMessage(content=NEWS_SYNTHESIZER_SYSTEM_PROMPT),
        *conversation_messages,
        HumanMessage(
            content=(
                f"News request: {query}\n\n"
                f"{source_context}\n\n"
                f"Retrieved articles:\n{news_context}\n\n"
                "Summarize the important developments. Distinguish reported facts "
                "from interpretation and state potential market relevance cautiously. "
                "Include every source title, publication timestamp, and URL used."
            )
        ),
    ]

    try:
        result = chat_model.invoke(prompt_messages)
    except Exception:
        logger.exception("News Synthesizer model invocation failed.")
        return {
            "responses": [
                _format_deterministic_summary(
                    articles,
                    citations,
                    source_context,
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(
                    route=RouteIntent.NEWS,
                    source_references=citations,
                )
            ],
        }

    answer = _extract_response_content(result)
    if not answer:
        logger.warning("News Synthesizer model returned an empty response.")
        return {
            "responses": [
                _format_deterministic_summary(
                    articles,
                    citations,
                    source_context,
                )
            ],
            "response_metadata": [
                AgentResponseMetadata(
                    route=RouteIntent.NEWS,
                    source_references=citations,
                )
            ],
        }

    if citations:
        answer = f"{answer}\n\nSources:\n" + "\n".join(citations)
    return {
        "responses": [answer],
        "response_metadata": [
            AgentResponseMetadata(
                route=RouteIntent.NEWS,
                source_references=citations,
            )
        ],
    }
