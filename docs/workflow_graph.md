# FinWise AI Workflow Graph

```mermaid
flowchart TD
    U([User query]) --> M["src/workflow/main.py<br/>run_query()"]
    M --> C["SqliteSaver checkpoint<br/>configurable thread_id"]
    C --> S((START))
    S --> O["Orchestrator<br/>classify intent"]

    O -->|"Unknown or ambiguous"| Y["Synthesizer"]
    O -.->|"Send: finance_qa"| F["Finance Q&A agent"]
    O -.->|"Send: portfolio"| P["Portfolio analysis agent"]
    O -.->|"Send: market"| MA["Market analysis agent"]
    O -.->|"Send: goal planning"| G["Goal planning agent"]
    O -.->|"Send: news"| N["News synthesizer agent"]
    O -.->|"Send: tax"| T["Tax education agent"]

    F --> L["Trusted .txt/.md documents"]
    L --> CH["Chunking and stable chunk IDs"]
    CH --> EMB["OpenAI embeddings"]
    EMB --> VS["Persistent ChromaDB collection"]
    VS --> RET["Top-k retrieval"]
    RET --> F

    F --> Y
    P --> Y
    MA --> Y
    G --> Y
    N --> Y
    T --> Y

    Y --> E((END))
    E --> R([Final response to user])
```

The orchestrator can dispatch to one or more specialist nodes using LangGraph
`Send`. Unknown or ambiguous requests go directly to the synthesizer, which returns
a clarification response. Agent responses are gathered and synthesized before the
workflow ends.

The Finance Q&A node retrieves trusted local documents, generates OpenAI embeddings,
stores chunks in a persistent ChromaDB collection, and adds retrieved source context
to the model prompt. Missing credentials or retrieval failures produce explicit
fallback behavior rather than invented citations. Re-ingestion synchronizes the
collection: existing chunk IDs are retained, new chunks are added, and stale or
modified document chunks are removed.

The Portfolio Analysis, Market Analysis, Goal Planning, News Synthesizer, and Tax
Education nodes contain implemented domain-specific logic. Market Analysis uses
normalized quote and historical data from Alpha Vantage with yfinance fallback.
Tax Education uses a fixed allowlist of IRS resources.

The CLI and Streamlit entry points assign a LangGraph `thread_id` and open an
`SqliteSaver` backed by `FINWISE_CHECKPOINT_DB` or
`~/.finwise-ai/checkpoints.sqlite3`. `src/workflow/graph.py` compiles the workflow
with this checkpointer, allowing successive queries that use the same thread to retain
conversation state across invocations.
