# FinWise AI

FinWise AI is a Python-based, multi-agent personal finance education assistant.
It combines LangGraph workflow orchestration, OpenAI LLMs, deterministic financial
calculations, allowlisted IRS resource retrieval, external market-data providers,
SQLite conversation checkpoints, and a Streamlit interface.

The project is an educational prototype. It does not execute trades and does not
provide personalized financial, investment, tax, or legal advice.

## Key Features

- LangGraph intent classification and routing to one or more specialist agents.
- An interactive Streamlit chat experience with a persistent session ID.
- Processed and validated portfolio holdings with allocation, concentration, HHI,
  effective-holding-count, and diversification observations.
- Alpha Vantage market quotes and historical data with yfinance fallback.
- Sourced Alpha Vantage financial news with yfinance ticker-news fallback.
- Allowlisted IRS resource retrieval for general United States federal tax education.
- Deterministic fallbacks when OpenAI credentials or provider responses are unavailable.
- SQLite checkpointing for conversation state in the CLI and Streamlit application.
- Pytest coverage for configuration, routing, agents, providers, UI helpers, and workflow state.

## Implementation

| Capability
|---|---|
| LangGraph orchestration and multi-route dispatch
| Finance Q&A Agent
| Portfolio Analysis Agent
| Market Analysis Agent
| Tax Education Agent
| Goal Planning Agent
| News Synthesizer Agent
| ChromaDB/OpenAI embeddings RAG pipeline
| Financial news retrieval
| Goal-planning calculators
| LangSmith observability configuration

The Goal Planning route is implemented with deterministic compound-growth and
monthly-savings calculations. The News Synthesizer route retrieves sourced,
timestamped articles and summarizes only the supplied article data.
The RAG modules under `src/rag/` are scaffolding and are not connected to agent
responses.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.14 |
| Agent orchestration | LangGraph |
| LLM integration | LangChain and OpenAI |
| Web interface | Streamlit |
| Charts | Plotly |
| Market data | Alpha Vantage and yfinance |
| Conversation checkpoints | SQLite through `langgraph-checkpoint-sqlite` |
| Configuration | python-dotenv and environment variables |
| Validation | Pydantic |
| Testing | pytest |
| Environment and dependencies | uv |
| Code quality | Ruff and pre-commit |

## System Architecture

```mermaid
flowchart TD
    U([User request]) --> I[CLI or Streamlit]
    I --> W[LangGraph workflow]
    W --> O[Orchestrator]
    O --> C{Intent classification}
    C -->|LLM| L[Structured routing decision]
    C -->|No API key or failure| H[Heuristic routing fallback]
    L --> D[LangGraph Send dispatch]
    H --> D
    D --> F[Finance Q&A]
    D --> P[Portfolio analysis]
    D --> M[Market analysis]
    D --> G[Goal planning]
    D --> N[Financial news]
    D --> T[Tax education]
    P --> CP[Portfolio calculations]
    M --> MD[Alpha Vantage / yfinance]
    T --> IRS[Allowlisted IRS resources]
    F --> S[Response synthesizer]
    P --> S
    M --> S
    G --> S
    N --> S
    T --> S
    S --> R([Final response])
```

Requests can route to multiple specialist nodes. Agent responses are collected and
then combined by the synthesizer. Unknown or ambiguous requests go directly to a
clarification response.

See [the workflow graph document](docs/workflow_graph.md) for the concrete LangGraph
node and checkpoint flow.

## Specialist Agents

### Finance Q&A Agent

Explains general financial concepts and terminology through an OpenAI chat model.
It has a safety-oriented system prompt that forbids personalized advice and
unsupported guarantees. RAG document retrieval is not yet connected.

### Portfolio Analysis Agent

Accepts holdings as `TICKER,VALUE` lines or through Pydantic workflow state.
The tools merge duplicate tickers and calculate:

- Total value and allocation weights
- Largest holding and top-three concentration
- Herfindahl-Hirschman Index
- Effective number of holdings
- A concentration level and educational diversification assessment

Calculations run deterministically and remain available if the LLM is not configured.

### Market Analysis Agent

Extracts a ticker, retrieves a quote and up to 30 recent historical closes, and asks
the LLM to explain the supplied values. Results include provider source, timestamp,
and freshness metadata.

Alpha Vantage is the primary provider. yfinance is used as fallback. Successful quote
and history responses are cached for 30 minutes by default. Provider failures are
reported explicitly instead of generating invented prices.

### Tax Education Agent

Retrieves visible text only from allowlisted IRS pages. Relevant resources are selected
from a fixed catalog, fetched over HTTPS, and cited in the final answer. The agent
uses cautious educational prompts and does not determine eligibility or provide
personalized filing advice.

### Goal Planning Agent

Accepts goal target, current savings, time horizon, and an optional assumed annual
return. It calculates required month-end savings and illustrates results at 0%, 4%,
and 8% annual returns, with any supplied return included in the scenarios.

Calculations run deterministically even if OpenAI is unavailable. Responses identify
hypothetical assumptions and do not guarantee projected values or provide
personalized investment recommendations.

### News Synthesizer Agent

Retrieves ticker or topic news through Alpha Vantage, with yfinance as a ticker-news
fallback. Responses include article titles, publishers, publication timestamps, and
HTTPS source URLs. If provider data is missing or unavailable, the agent explicitly
reports that limitation instead of inventing headlines or dates.

Summaries distinguish reported article facts from cautious observations about potential
market relevance. They do not provide personalized trading recommendations.

## Conversation State

The workflow stores typed state for the query, routed intents, specialist responses,
errors, conversation messages, final output, and optional portfolio input.

Each invocation uses a LangGraph `thread_id`:

- A caller-supplied session ID keeps one SQLite-backed conversation in a thread.
- The CLI creates a random session ID if one is not entered.
- Streamlit creates a random session ID for each new browser session and resets it
  with **Clear conversation**.
- The default SQLite database is `~/.finwise-ai/checkpoints.sqlite3`.

Set `FINWISE_CHECKPOINT_DB` to use another database path.

## Installation

The project requires Python 3.14 and uv.

```powershell
uv sync
Copy-Item .env.example .env
```

Use the environment values below as needed:

```text
OPENAI_API_KEY=
OPENAI_MODEL=gpt-4o-mini
OPENAI_TEMPERATURE=0.2

FINWISE_CHECKPOINT_DB=

ALPHA_VANTAGE_API_KEY=
MARKET_CACHE_TTL_SECONDS=1800
MARKET_REQUEST_RETRIES=2

NEWS_CACHE_TTL_SECONDS=900
NEWS_REQUEST_RETRIES=2

LANGCHAIN_TRACING_V2=
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=FinWise-AI
```

OpenAI configuration enables structured routing, agent explanations, and synthesis.
Without `OPENAI_API_KEY`, deterministic routing and portfolio calculations remain
available. Finance Q&A, Market Analysis, and Tax Education report configuration or
provider availability instead of fabricating an answer.

## Running the Application

### Streamlit interface

```powershell
uv run streamlit run src/web_app/streamlit_app.py
```

The interface contains:

- A conversational chat tab.
- A portfolio holdings tab with a Plotly allocation chart.
- A market ticker tab that routes to the market workflow.

### Command-line interface

```powershell
uv run python -m src.workflow.main
```

Enter a session ID at startup or leave it blank to generate one. Use `quit` or `exit`
to stop the CLI.

### Programmatic entry point

```python
from src.workflow.main import run_query

response = run_query("Explain compound interest", session_id="example-session")
print(response)
```

Use `run_query_with_metadata()` when the caller also needs the routed agent names.

### Verify OpenAI connectivity

```powershell
uv run python -m src.core.llm
```

This live check requires `OPENAI_API_KEY` and may incur provider usage.

## Project Structure

```text
src/
├── agents/
│   ├── finance_qa/
│   ├── portfolio_analysis/
│   ├── market_analysis/
│   ├── goal_planning/
│   ├── news_synthesizer/
│   ├── tax_education/
│   ├── orchestrator.py
│   └── synthesizer.py
├── core/
├── data/
│   └── market_data/
├── models/
├── rag/
├── utils/
├── web_app/
└── workflow/
tests/
docs/
├── README_MAINTENANCE.md
└── workflow_graph.md
```

## Testing and Quality Checks

Run the complete test suite:

```powershell
uv run pytest
```

The current suite has 123 passing tests. It includes unit and integration coverage
for routing, workflow state, financial calculations, agent fallbacks, market providers,
tax resources, configuration, the CLI entry point, and Streamlit helpers.

Run the repository's quality checks:

```powershell
uv lock --check
uv pip check
uv run python -m compileall -q src tests
uv run pytest -q
uvx pre-commit run --all-files
```

The pre-commit configuration includes Ruff linting and formatting, basic file checks,
JSON/YAML validation, private-key detection, pytest, and Gitleaks. Gitleaks must be
available on `PATH` for its hook to run successfully.

## Engineering Decisions

- LangGraph owns routing and state; the Streamlit and CLI interfaces invoke the same
  workflow entry point.
- Agent implementations are separated from orchestration and user-interface code.
- Portfolio analysis uses Pydantic validation and deterministic calculations.
- Market data is normalized across providers and never presented as guaranteed real time.
- Alpha Vantage is the primary market provider, with yfinance fallback.
- Financial news is normalized across providers and remains sourced and timestamped.
- IRS resources are restricted by URL allowlist and retrieved over HTTPS.
- API keys remain environment-based and are never committed to source control.
- SQLite checkpoints provide conversation continuity without a separate database service.

For the broader plan and implementation tracker, see [PROJECT_PLAN.md](PROJECT_PLAN.md),
[PROJECT_TRACKER.md](PROJECT_TRACKER.md), and
[TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md).

## Known Limitations

- ChromaDB, document ingestion, embeddings, retrieval, and source-grounded RAG for
  Finance Q&A are not implemented.
- Portfolio inputs do not infer sectors, asset classes, geographies, or currency exposure.
- yfinance availability depends on the host environment and provider dependencies.
- Alpha Vantage and yfinance data can be delayed or unavailable.
- IRS text is retrieved live and may fail on restricted networks or when IRS pages change.
- Conversation checkpoints are persistent in SQLite, but model/provider availability
  remains external and network-dependent.

## Financial Disclaimer

FinWise AI is for educational purposes only. It is not a registered investment advisor,
broker, tax preparer, accountant, or legal service. It does not execute transactions,
guarantee returns, determine suitability, or replace qualified professional advice.
Historical market data and calculated examples must not be treated as predictions.
