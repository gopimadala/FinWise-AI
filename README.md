# FinWise AI

FinWise AI is an educational multi-agent personal finance assistant prototype. It is
not a registered financial advisor, tax professional, or investment service.

## Requirements

- Python 3.14
- [uv](https://docs.astral.sh/uv/)

## Setup

```powershell
uv sync
Copy-Item .env.example .env
```

Add your OpenAI credentials to `.env` to enable LLM-based intent classification and
response synthesis:

```text
OPENAI_API_KEY=your-key-here
OPENAI_MODEL=gpt-4o-mini
OPENAI_TEMPERATURE=0.2
```

Without an API key, the orchestrator uses keyword-based intent classification. The
Finance Q&A and Tax Education requests return a configuration or
service-availability response until an API key is configured. The other specialist
agent nodes currently return placeholder responses and do not provide financial analysis.

The Tax Education agent retrieves general tax information only from an allowlisted
set of official IRS pages. It provides educational context and source citations, does
not retrieve arbitrary web URLs, and avoids personalized filing or legal advice.

The Market Analysis agent uses Alpha Vantage as its primary market-data provider and
yfinance as a fallback. Set `ALPHA_VANTAGE_API_KEY` to enable Alpha Vantage; if it is
not configured or a provider request fails, the agent tries yfinance. The provider
service caches successful quote and history responses for 30 minutes by default.
Configure cache lifetime and retry count with `MARKET_CACHE_TTL_SECONDS` and
`MARKET_REQUEST_RETRIES`.

Market responses include the provider source and available timestamp or date. Alpha
Vantage quote values may be delayed or end-of-day data, while yfinance fallback data
is labeled as provider or delayed market data. If both providers fail, the agent reports
that market data is unavailable rather than inventing prices.

## Run the application

Start the command-line interface:

```powershell
uv run python -m src.workflow.main
```

The CLI is interactive: enter queries in sequence, or type `quit` or `exit` to stop.

Start the Streamlit interface:

```powershell
uv run streamlit run src/web_app/streamlit_app.py
```

The interface provides a conversational chat session, portfolio holdings input with
allocation visualization, and a market ticker request panel. The Streamlit session
uses the same LangGraph workflow and SQLite checkpointer as the CLI, so conversation
history is retained while the application process is running.

The workflow entry point provides session-aware invocation: it creates an in-memory
checkpoint and uses a LangGraph thread ID, so messages from successive calls in the
same session can be retained. `run_query(query, session_id=None)` accepts an optional
session ID; without one, it uses the CLI session. Checkpoint memory is process-local
and is reset when the application restarts.

The workflow entry point accepts a query, builds the LangGraph workflow, and invokes
it. The flow is:

```text
User query
  -> Orchestrator classifies intent
  -> LangGraph Send dispatches to one or more specialist agents
  -> Agent results flow to the synthesizer
  -> Synthesized response is shown to the user
```

The workflow graph and state are defined in `src/workflow/graph.py` and
`src/workflow/state.py`. The orchestrator is in `src/agents/orchestrator.py`, and
response synthesis is in `src/agents/synthesizer.py`. The Finance Q&A specialist is
implemented in `src/agents/finance_qa/agent.py`, with its system prompt in
`src/core/prompts.py`. It provides general financial education responses while
avoiding personalized investment recommendations and unsupported guarantees. The
remaining specialist nodes are planned for later milestones.

## Tests

Run the test suite:

```powershell
uv run pytest
```

## Quality checks

Before submitting a change, verify the environment and run the repository checks:

```powershell
uv sync --locked
uv lock --check
uv pip check
uv run python -m compileall -q src tests
uv run pytest -q
uvx pre-commit run --all-files
```

The pre-commit configuration runs:

- Ruff linting with automatic fixes.
- Ruff formatting.
- Trailing-whitespace and end-of-file checks.
- YAML and JSON syntax checks.
- Private-key detection.
- The pytest unit and integration test suite.
- Gitleaks secret detection for staged changes.

Install Gitleaks separately if it is not already available on `PATH`; the Gitleaks
pre-commit hook will exit with an error if the `gitleaks` command cannot be found.
You can run the checks against staged changes with `uvx pre-commit run`.

## Verify OpenAI connectivity

After setting `OPENAI_API_KEY`, verify the configured OpenAI connection:

```powershell
uv run python -m src.core.llm
```
