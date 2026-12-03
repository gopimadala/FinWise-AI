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
specialist agent nodes currently return placeholder responses and do not provide
financial analysis.

## Run the application

Start the command-line interface:

```powershell
uv run python -m src.workflow.main
```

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
response synthesis is in `src/agents/synthesizer.py`. The six specialist nodes are
currently placeholders; their domain-specific implementations are planned for later
milestones.

## Tests

Run the test suite:

```powershell
uv run pytest
```

## Verify OpenAI connectivity

After setting `OPENAI_API_KEY`, verify the configured OpenAI connection:

```powershell
uv run python -m src.core.llm
```
