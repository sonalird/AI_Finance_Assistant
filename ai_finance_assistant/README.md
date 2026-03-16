#Required keys
NEWSAPI_KEY= your_news_api_key
NYTIMES_KEY= your_nytimes_api_key
ALPHAVANTAGE_KEY= your_alphavantage_api_key
FMP_KEY= your_fmp_api_key
OPENAI_API_KEY= your_api_key

🏗️ Architecture Overview
AI Finance Assistant is a modular, multi-agent financial advisory system built with Python, Streamlit, and LangGraph. The architecture is designed for extensibility, safety, and real-time interaction.

Main Components : 1. Web App (src/web_app/app.py)
User-facing Streamlit interface for conversational queries, portfolio uploads, and market analysis.

    2. Workflow Orchestrator (orchestrator.py)
    Manages agent routing, state transitions, and session management using LangGraph’s StateGraph.

        Router Node: Uses LLMRouter to select the appropriate agent for each query.
        Agent Nodes: Specialized agents for Finance Q&A, Portfolio Analysis, Market Analysis, Goal Planning, News Synthesis, and Tax Education.
        Response Node: Returns results to the user.

    3. Agents (src/agents/)
    Each agent encapsulates domain-specific logic and LLM interaction:

    FinanceQnAAgent
    PortfolioAnalysisAgent
    MarketAnalysisAgent
    GoalPlanningAgent
    NewsSynthesizerAgent
    TaxEducationAgent
    Each agent implements guardrails for safety and compliance.

    4. LLM Router (src/core/llm_router.py)
    Uses an LLM to analyze user intent and route queries to the correct agent, with built-in guardrails for safety.

    5. Session & Data Management (src/utils/)

    redis_session.py: Persists user sessions and conversation history.
    chromadb_loader.py: Handles data ingestion for semantic search.

Data Flow 1. User submits a query via the web app. 2. Workflow orchestrator receives the query and context. 3. LLM Router analyzes intent and selects the agent. 4. Selected agent processes the query, applies guardrails, and generates a response. 5. Response is returned to the user and stored in session history.

Safety & Guardrails
All agents and the router enforce strict guardrails to block unrelated, harmful, or unsafe queries.
Only finance-related queries are processed; others are gracefully rejected.

Tech Stack:
Python, Streamlit, LangGraph, OpenAI API, Redis, ChromaDB

## Setup Instructions

### Prerequisites

- macOS with Homebrew
- Python 3.11+ (recommended)
- OpenAI API key
- Redis (optional, for session storage)
- ChromaDB (optional, for embeddings)

### 1) Clone the repository

```bash
git clone https://github.com/your-org/AI_Finance_Assistant.git
cd AI_Finance_Assistant/ai_finance_assistant
```

### 2) Create and activate a virtual environment (macOS)

```bash
python3 -m venv .venv
source .venv/bin/activate
python --version
```

### 3) Install dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

If you use optional components:

```bash
pip install chromadb redis plotly yfinance langchain langgraph langchain-openai
```

### 4) Configure environment variables

Create a `.env` file in `ai_finance_assistant`:

````env
# filepath: [.env](http://_vscodecontentref_/0)
OPENAI_API_KEY=your_openai_api_key_here
# Optional: Redis
REDIS_URL=redis://localhost:6379/0
# Optional: ChromaDB
CHROMADB_DIR=.chromadb
# Model defaults
DEFAULT_LLM_MODEL=gpt-4o-mini
STREAMLIT_SERVER_PORT=8501

Ensure your shell sees the variables:

export OPENAI_API_KEY=your_openai_api_key_here

5) Validate model names
Use valid OpenAI model names (examples):

gpt-3.5-turbo
gpt-4o-mini
gpt-4-turbo
If you see “model not found”, change the model string to one you have access to.

6) Optional: Install and start Redis (macOS)
brew install redis
brew services start redis
redis-cli ping  # should return PONG

7) Optional: Initialize ChromaDB
mkdir -p .chromadb

8) Run the Streamlit app
From the ai_finance_assistant directory:

streamlit run ai_finance_assistant/src/web_app/app.py

Open the URL shown (default http://localhost:8501).

9) Project structure
src/web_app/app.py – Streamlit UI and tabs
src/workflow/orchestrator.py – LangGraph workflow and routing
src/core/llm_router.py – LLM-based router with guardrails
src/agents/* – Specialized agents (Q&A, Portfolio, Market, Goal Planning, etc.)
src/utils/* – Session and data utilities

###  API Documentation

### Modules Overview
- `src/web_app/app.py`: Streamlit UI entry point.
- `src/workflow/orchestrator.py`: LangGraph workflow and routing.
- `src/core/llm_router.py`: LLM router with guardrails.
- `src/agents/`: Domain agents (Q&A, Portfolio, Market, Goal Planning, News, Tax).
- `src/utils/`: Sessions, data loaders, helpers.

---

### Workflow Orchestrator
- File: `src/workflow/orchestrator.py`

Classes:
- `FinanceWorkflow`
  - `run(query: str, context: dict, session_id: Optional[str]) -> dict`
    - Executes the end-to-end workflow.
    - Params:
      - `query`: user input text.
      - `context`: optional context (e.g., symbols, portfolio state).
      - `session_id`: optional session key for persistence.
    - Returns: state dict with `result` and `agent`.
- `WorkflowRouter`
  - Holds agent instances and `llm_router`.

Nodes:
- `router_node(state: dict, router: WorkflowRouter) -> dict`
  - Routes to an agent via `LLMRouter`.
  - Sets `state["agent"]` and, if blocked, `state["result"]`.
- `agent_node(state: dict, agent) -> dict`
  - Executes agent `.act()` if no `state["result"]` preset.
  - Loads/saves session when `session_id` present.
- `response_node(state: dict) -> dict`
  - Returns final state.

State keys used:
- `query: str`
- `context: dict`
- `result: Optional[str]`
- `agent: str`

---

### LLM Router
- File: `src/core/llm_router.py`

Class:
- `LLMRouter(api_key: str)`
  - `route(user_query: str) -> str`
    - Returns a valid agent name:
      - `"Finance Q&A" | "Portfolio Analysis" | "Market Analysis" | "Goal Planning" | "News Synthesizer" | "Tax Education"`
    - Guardrails: if blocked or invalid, returns `"Finance Q&A"`.
  - `guardrails(user_query: str) -> tuple[bool, Optional[str]]`
    - Blocks unrelated or harmful queries.
    - Returns:
      - `(True, None)` when allowed.
      - `(False, <message>)` when blocked.

---

### Agents

Common pattern:
- All agents implement:
  - `guardrails(query: str) -> tuple[bool, Optional[str]]`
  - `act(query: str, context: Optional[dict]) -> str`

#### FinanceQnAAgent
- File: `src/agents/finance_qa_agent.py`
- `act(query, context=None) -> str`
  - General finance education and Q&A.
- Guardrails block sensitive data requests and harmful content.

#### PortfolioAnalysisAgent
- File: `src/agents/portfolio_analysis_agent.py`
- `act(query, context=None) -> str`
  - Analyzes uploaded portfolio CSV and asset allocation.

#### MarketAnalysisAgent
- File: `src/agents/market_analysis_agent.py`
- `guardrails(query) -> tuple[bool, Optional[str]]`
  - Blocks unrelated/harmful queries; enforces minimum query length.
- `identify_symbol(query: str) -> Optional[str>`
  - Extracts a ticker from the query.
- `get_comprehensive_data(symbol: str) -> dict`
  - Fetches price, PE, historical data via yfinance.
- `act(query, context=None, llm=None) -> str`
  - Summarizes market insights for a symbol.
- `stream_stock_data(query, streamlit_container=None, llm=None) -> None`
  - Streams real-time info and charts in Streamlit tabs.

#### GoalPlanningAgent
- File: `src/agents/goal_planning_agent.py`
- `act(query, context=None) -> str`
  - Creates actionable financial goal plans.
- Guardrails block unrelated/harmful queries; enforce minimum detail.

#### NewsSynthesizerAgent
- File: `src/agents/news_synthesizer_agent.py`
- `act(query, context=None) -> str`
  - Summarizes finance-related news.

#### TaxEducationAgent
- File: `src/agents/tax_education_agent.py`
- `act(query, context=None) -> str`
  - Explains tax concepts and implications.

---

### Utilities
- `src/utils/redis_session.py`
  - `load_session(session_id: str) -> dict`
  - `save_session(session_id: str, state: dict) -> None`
- `src/utils/chromadb_loader.py`
  - Data ingestion for embeddings and semantic search.

---

### Error Handling and Guardrails
- Router never returns messages as agent names; it sets `state["result"]` and returns a valid agent.
- `agent_node` returns `state["result"]` directly if present.
- Agents return friendly messages for blocked queries.
- OpenAI model errors:
  - Use valid models: `gpt-3.5-turbo`, `gpt-4o-mini`, `gpt-4-turbo`.

---

### Example Usage

Programmatic run:
```python
from src.workflow.orchestrator import FinanceWorkflow, WorkflowRouter

router = WorkflowRouter()
wf = FinanceWorkflow(router)
result_state = wf.run(query="What is an ETF?", context={}, session_id="user-123")
print(result_state["agent"], result_state["result"])
```

Streamlit:
```bash
streamlit run ai_finance_assistant/src/web_app/app.py
```

## Enhanced Workflow Diagram

```mermaid
graph TD
    User([User Query])
    Router{{Router Node / LLM}}
    FQA([Finance Q&A Agent])
    PA([Portfolio Analysis Agent])
    MA([Market Analysis Agent])
    GP([Goal Planning Agent])
    NS([News Synthesizer Agent])
    TE([Tax Education Agent])
    Resp([Final Response])

    User -->|"Submit Query"| Router
    Router -- "Finance Q&A" --> FQA
    Router -- "Portfolio Analysis" --> PA
    Router -- "Market Analysis" --> MA
    Router -- "Goal Planning" --> GP
    Router -- "News Synthesizer" --> NS
    Router -- "Tax Education" --> TE
    FQA -- "Result" --> Resp
    PA -- "Result" --> Resp
    MA -- "Result" --> Resp
    GP -- "Result" --> Resp
    NS -- "Result" --> Resp
    TE -- "Result" --> Resp
```

- The Router Node uses the LLM to select the appropriate agent.
- Each agent processes the query and returns a response.
- The workflow is managed and visualized using LangGraph.
````
<!-- ...existing code... -->

## Technical Design

This document summarizes key design choices, protocols, retrieval strategy, and performance practices for AI Finance Assistant.

### 1) System Architecture Decisions
- Multi-agent with LangGraph
  - Rationale: explicit routing, pluggable agents, clear stateful transitions.
  - Components:
    - Web UI: Streamlit (`src/web_app/app.py`).
    - Orchestrator: LangGraph graph and nodes (`src/workflow/orchestrator.py`).
    - LLM Router: Intent classification + safety (`src/core/llm_router.py`).
    - Domain Agents: Finance Q&A, Portfolio, Market, Goal, News, Tax (`src/agents/`).
    - Persistence (optional): Redis sessions (`src/utils/redis_session.py`).
    - Retrieval (optional): ChromaDB (`src/utils/chromadb_loader.py`).
- Guardrails at multiple layers
  - Router and each agent implement `guardrails(query) -> (allowed: bool, message: Optional[str])`.
  - Router never returns messages as agent names; it always returns a valid agent and sets `state["result"]` when blocked.
- Fault tolerance and defaults
  - Router fallback agent: “Finance Q&A”.
  - LLM errors and invalid agent names fall back to “Finance Q&A”.
- Model provider abstraction
  - Use `langchain_openai.ChatOpenAI` where possible; single point to change model and API key.
- Observability
  - Standard logging across orchestrator and agents.
  - Clear error surfaces to UI without crashing the graph.

### 2) Agent Communication Protocols
- State contract (minimum keys)
  - query: str
  - context: dict
  - result: Optional[str]
  - agent: str
- Router node behavior
  - Input: state with `query`.
  - Steps:
    1) Run `LLMRouter.guardrails(query)`.
    2) If blocked, set `state["result"]` to guardrail message.
    3) Compute `agent_name = LLMRouter.route(query)`.
    4) Set `state["agent"] = agent_name`.
    5) Return `{ "state": state, "agent": agent_name }` for conditional edge.
- Conditional routing
  - `graph.add_conditional_edges("router", lambda s: s.get("agent","Finance Q&A"), {...})`.
  - Keys must be among the known agents to avoid KeyError.
- Agent node behavior
  - Input: state. If `state["result"]` already set, return it directly.
  - Otherwise call `agent.act(query, context)` and set `state["result"]`.
- Guardrails protocol
  - Signature: `(bool, Optional[str])`.
  - On False, message must be user-friendly and safe.
- Error handling
  - Router returns a valid agent name on any failure.
  - Agents return strings (no exceptions leaked to LangGraph).
  - Orchestrator catches session errors and logs them.

### 3) RAG Implementation Details
- Storage: ChromaDB (optional)
  - Collection per domain or dataset; stored under `CHROMADB_DIR` (see .env).
  - Metadata: source path, title, created_at/version.
- Ingestion (`src/utils/chromadb_loader.py`)
  - Chunking: recommended 512–1000 tokens with 20–100 token overlap (tune per corpus).
  - Embeddings: choose a fast, affordable model (e.g., text-embedding-3-small) and keep consistent across ingest/query.
  - Deduplication by content hash; upsert semantics.
  - Idempotent re-ingest with versioning metadata.
- Retrieval
  - Top-K: start with 4–8 docs; adjust per prompt length constraints.
  - Filters: optional metadata filters (date range, source, tags).
  - Reranking (optional): apply lightweight cosine rerank or an LLM reranker when quality matters more than latency.
- Prompt construction
  - Context window: truncate to model limit; include citations (source/title).
  - Template:
    - System: role, domain scope, compliance.
    - Context: joined retrieved chunks with metadata.
    - User: original query.
  - Safety: even with RAG, apply guardrails before retrieval.
- Freshness and invalidation
  - Rebuild or append collections on content changes.
  - Maintain ingestion manifest for reproducibility.

### 4) Performance Considerations
- Latency and throughput
  - Reuse LLM client instances; avoid recreating per call.
  - Prefer smaller models by default (e.g., gpt-4o-mini) and allow overrides per agent.
  - Batch external API calls (e.g., yfinance) and cache results.
- Caching
  - Streamlit: `st.cache_data` for immutable data (prices, fundamentals).
  - In-memory/LRU for short-lived symbol lookups.
  - Optional Redis for session state and expensive results.
- Rate limits and retries
  - Exponential backoff for LLM calls and data APIs.
  - Circuit breaking on repeated failures (return cached/partial data).
- Cost control
  - Limit `max_tokens`; use retrieval truncation.
  - Switch to cheaper models for exploratory queries.
- Concurrency
  - Streamlit is single-request per user; avoid long blocking calls—use incremental UI updates.
  - For heavy workloads, offload to background tasks (celery/async) if needed.
- Observability
  - Structured logs (include session_id, agent, latency).
  - Optional metrics: request count, p95 latency, error rate, token usage.
- Testing
  - Unit tests for guardrails, routing, and RAG pipelines.
  - Golden-answer tests for deterministic prompts.

### Configuration Checklist
- .env
  - OPENAI_API_KEY
  - DEFAULT_LLM_MODEL (e.g., gpt-4o-mini or gpt-3.5-turbo)
  - REDIS_URL (optional)
  - CHROMADB_DIR (optional)
- Models
  - Ensure valid model names; handle “model not found” by fallback and logging.
- Router
  - Validate router outputs are among known agent keys.
- Agents
  - Ensure `guardrails()` returns `(bool, Optional[str])` everywhere.

<!-- ...existing code... --
