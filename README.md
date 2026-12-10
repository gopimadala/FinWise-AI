# FinWise AI

FinWise AI is a Python-based, multi-agent personal finance education assistant.
It combines LangGraph workflow orchestration, OpenAI LLMs, deterministic financial
calculations, allowlisted IRS resource retrieval, external market-data providers,
trusted local-document retrieval through ChromaDB, SQLite conversation checkpoints,
and a Streamlit interface.

The project is an educational prototype. It does not execute trades and does not
provide personalized financial, investment, tax, or legal advice.

## Key Features

- LangGraph intent classification and routing to one or more specialist agents.
- An interactive Streamlit chat experience with a persistent session ID.
- Trusted local Markdown/text document retrieval through ChromaDB and OpenAI embeddings.
- Processed and validated portfolio holdings with allocation, concentration, HHI,
  effective-holding-count, and diversification observations.
- Alpha Vantage market quotes and historical data with yfinance fallback.
- Sourced Alpha Vantage financial news with yfinance ticker-news fallback.
- Allowlisted IRS resource retrieval for general United States federal tax education.
- Deterministic fallbacks when OpenAI credentials or provider responses are unavailable.
- Deterministic supervisor validation for unsafe recommendations, unavailable data,
  structured source attribution, and educational-use disclaimers.
- SQLite checkpointing for conversation state in the CLI and Streamlit application.
- Pytest coverage for configuration, routing, agents, providers, UI helpers, and workflow state.

## Implementation

| Capability | Implementation |
|---|---|
| LangGraph orchestration | Multi-route dispatch |
| Finance Q&A Agent | RAG-powered education |
| Portfolio Analysis Agent | Deterministic allocation and concentration metrics |
| Market Analysis Agent | Sourced quote and historical-data explanation |
| Tax Education Agent | Allowlisted IRS resource education |
| Goal Planning Agent | Deterministic savings and growth scenarios |
| News Synthesizer Agent | Sourced, timestamped news summaries |
| ChromaDB/OpenAI embeddings | RAG pipeline |
| Goal-planning calculators | Compound growth and monthly-savings calculations |
| LangSmith observability | Optional environment configuration |

The Goal Planning route is implemented with deterministic compound-growth and
monthly-savings calculations. The News Synthesizer route retrieves sourced,
timestamped articles and summarizes only the supplied article data.
The Finance Q&A route retrieves trusted local documents from ChromaDB before
generating an answer and includes source metadata in the prompt. Retrieval failures
fall back safely and do not invent citations.

## Technology Stack

| Area | Technology |
|---|---|
| Language | Python 3.14 |
| Agent orchestration | LangGraph |
| LLM integration | LangChain and OpenAI |
| Retrieval | ChromaDB and OpenAI embeddings |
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
    F --> RAG[Trusted document loader and chunker]
    RAG --> VS[Persistent Chroma collection]
    VS --> RET[Top-k document retrieval]
    RET --> F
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
unsupported guarantees. For Finance Q&A queries, it retrieves relevant chunks from
the persistent Chroma knowledge base and asks the model to cite their titles and paths.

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

The Streamlit Goals tab provides an interactive savings projection with example
defaults, goal-name and target inputs, current-savings and horizon controls,
expected-return input, dashboard metrics, and a Plotly balance chart with a target
reference line.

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

RAG_DOCUMENTS_PATH=
RAG_VECTOR_STORE_PATH=
RAG_COLLECTION_NAME=finwise-financial-knowledge
RAG_CHUNK_SIZE=800
RAG_CHUNK_OVERLAP=150
RAG_TOP_K=4
RAG_EMBEDDING_MODEL=text-embedding-3-small

LANGCHAIN_TRACING_V2=
LANGCHAIN_API_KEY=
LANGCHAIN_PROJECT=FinWise-AI
```

OpenAI configuration enables structured routing, agent explanations, and synthesis.
Without `OPENAI_API_KEY`, deterministic routing and portfolio calculations remain
available. Finance Q&A, Market Analysis, and Tax Education report configuration or
provider availability instead of fabricating an answer.

RAG settings control the local document directory, persistent vector-store directory,
collection name, chunk size and overlap, embedding model, and top-k retrieval count.
The repository contains an initial trusted text corpus; generated Chroma data is
created locally and is not committed. Re-ingestion adds or updates chunks and removes
stale chunks for documents that changed or were deleted.

## Running the Application

### Streamlit interface

```powershell
uv run streamlit run src/web_app/streamlit_app.py
```

The interface contains:

- A conversational chat tab.
- A portfolio tab that shows allocation, largest-holding, top-three concentration,
  effective-holding metrics, and structured Pydantic workflow state.
- A market ticker tab that routes to the market workflow and displays the latest
  normalized quote and historical price chart with provider and timestamp context.
- A goals tab for illustrative savings scenarios and monthly-contribution charts.

### Using the application

Open the Streamlit interface and start with a question in the **Chat** tab. The
LangGraph orchestrator identifies one or more relevant specialist agents and combines
their responses with an educational-use disclaimer. Use the dedicated **Portfolio**,
**Market**, and **Goals** tabs for structured inputs and charts.

Example prompts:

| Agent(s) called | Sample prompt |
|---|---|
| Finance Q&A | "Explain compound interest and how it differs from simple interest." |
| Portfolio Analysis | "Analyze this portfolio: AAPL,5000; MSFT,3000; BND,2000" |
| Market Analysis | "Explain the recent market performance of AAPL." |
| Goal Planning | "Plan a goal with TARGET=100000; YEARS=10; CURRENT=5000; RETURN=5" |
| News Synthesizer | "Summarize the latest financial news for AAPL." |
| Tax Education | "Explain how an IRA is generally taxed." |
| Market Analysis and Tax Education | "Compare AAPL market performance and tax deductions." |
| News Synthesizer and Market Analysis | "Summarize AAPL news and explain how the reported information relates to market performance." |
| Portfolio Analysis and Tax Education | "Analyze this portfolio: AAPL,5000; MSFT,3000; BND,2000. Explain the tax considerations of rebalancing." |

For portfolio prompts, use `TICKER,VALUE` lines or enter holdings in the Portfolio tab.
For goal prompts, use `TARGET`, `YEARS`, `CURRENT`, and optional `RETURN` values.
When a live data source or API credential is unavailable, FinWise AI reports the
limitation instead of inventing results.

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
│   ├── financial_knowledge/
│   ├── market_data/
│   ├── news_data/
│   └── vector_store/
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

The current suite includes unit, integration, and end-to-end demo coverage for routing,
workflow state, financial calculations, RAG loading and retrieval, agent fallbacks,
market providers, tax resources, configuration, the CLI entry point, multi-turn SQLite
conversation checkpoints, and Streamlit helpers.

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
- User-facing responses pass a deterministic safety validator before synthesis returns
  them. Specialist source references are carried through typed workflow metadata,
  allowing fallbacks for unsafe advice, unavailable data, and missing required sources.
- Portfolio analysis uses Pydantic validation and deterministic calculations.
- Market data is normalized across providers and never presented as guaranteed real time.
- Alpha Vantage is the primary market provider, with yfinance fallback.
- Financial news is normalized across providers and remains sourced and timestamped.
- IRS resources are restricted by URL allowlist and retrieved over HTTPS.
- API keys remain environment-based and are never committed to source control.
- SQLite checkpoints provide conversation continuity without a separate database service.

## Known Limitations

- OpenAI embeddings and live RAG retrieval require `OPENAI_API_KEY`; no live embedding
  provider or retrieved citations are fabricated when the knowledge base is unavailable.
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
