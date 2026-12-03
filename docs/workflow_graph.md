# FinWise AI Workflow Graph

```mermaid
flowchart TD
    U([User query]) --> M["src/workflow/main.py<br/>run_query()"]
    M --> S((START))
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

The specialist nodes currently return placeholder responses; domain-specific agent
logic has not yet been implemented.
