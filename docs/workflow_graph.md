# FinWise AI Workflow Graph

```mermaid
flowchart TD
    U([User query]) --> M["src/workflow/main.py<br/>run_query()"]
    M --> C["MemorySaver checkpoint<br/>configurable thread_id"]
    C --> S((START))
    S --> O["Orchestrator<br/>classify intent"]

    O -->|"Unknown or ambiguous"| Y["Synthesizer"]
    O -.->|"Send: finance_qa"| F["Finance Q&A agent"]
    O -.->|"Send: portfolio"| P["Portfolio analysis agent"]
    O -.->|"Send: market"| MA["Market analysis agent"]
    O -.->|"Send: goal planning"| G["Goal planning agent"]
    O -.->|"Send: news"| N["News synthesizer agent"]
    O -.->|"Send: tax"| T["Tax education agent"]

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

The Finance Q&A, Tax Education, and Market Analysis nodes contain implemented
domain-specific agent logic. The Market Analysis node uses normalized quote and
historical data from Alpha Vantage with yfinance fallback. The remaining specialist
nodes currently return placeholder responses.

The CLI entry point creates a process-local `MemorySaver` checkpoint and assigns a
LangGraph `thread_id` for session invocation. `src/workflow/graph.py` compiles the
workflow with this checkpointer, allowing successive queries that use the same thread
to retain shared conversation state. Checkpointed memory lasts only for the running
application process.
