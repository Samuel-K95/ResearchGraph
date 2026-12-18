# ResearchGraph

A **local, agentic research product** built with **Python**, **LangGraph**, **FastAPI**, **Postgres**, and **Next.js**.

It triages simple questions, then for research asks runs a bounded multi-role agent loop: gather evidence (corpus + web), critique retrieval quality, verify/corroborate claims, and return a grounded Markdown answer — with conflicts left visible instead of invented.

No paid APIs. Rule-based path works without a GPU. Optional **Ollama** planner/decide for local LLM routing.

## Quick start (Docker)

```bash
docker compose up --build
```

Open [http://localhost:3000](http://localhost:3000).

| Service | URL |
|---------|-----|
| Web UI | http://localhost:3000 |
| API health | http://localhost:8000/api/health |
| Postgres | localhost:5432 |
| Ollama | localhost:11434 |

First boot may pull `qwen2.5:3b` (slow on CPU). **Fast (rules)** runs work immediately.

Copy `.env.example` to `.env` only if you need overrides.

## What it does

1. **Triage** — greetings, help, and short definitions answer directly (`mode=simple`, zero tools).
2. **Research** — open-domain questions use web search; solar/wind (and related) can also hit a fixed **energy corpus**.
3. **Roles** — Orchestrator, Researcher, Critic, Verifier share one state object (see [ARCHITECTURE.md](ARCHITECTURE.md)).
4. **Tools** — `search`, `verify`, `web_search`, `fetch_page`, `critic`, `corroborate` with statuses `ok | empty | error`.
5. **Budgets** — `MAX_STEPS=28`, `MAX_RETRIES=2`; empty optional tools advance; successful tools always advance (LLM decide cannot discard `ok`).
6. **Answer** — Markdown narrative with established vs unconfirmed sources; named claims (e.g. a product you mentioned) checked against retrieval.

## Architecture

Full roles, shared state, and stopping policies: **[ARCHITECTURE.md](ARCHITECTURE.md)**.

```mermaid
flowchart TD
  START --> triage
  triage -->|simple_or_clarify| synthesize
  triage -->|research| planner
  planner --> executor
  executor --> decide
  decide -->|advance| advance
  decide -->|retry| retry
  decide -->|replan| replan
  decide -->|unresolved| unresolved
  decide -->|step_limit| synthesize
  retry --> executor
  replan --> executor
  advance -->|more| executor
  advance -->|done| synthesize
  unresolved -->|more| executor
  unresolved -->|done| synthesize
  synthesize --> END
```

| Role | Job |
|------|-----|
| Orchestrator | Triage, plan, decide, retry/replan, enforce budgets |
| Researcher | Corpus search, web search, page fetch |
| Critic | Flag weak / duplicate / off-topic hits |
| Verifier | Corpus metric conflicts + multi-source corroboration |

## Demo: failure → retry → recover

```bash
# from repo root, with PYTHONPATH set
set PYTHONPATH=%CD%
python demos/failure_recover.py
```

Injects a transient search error, shows orchestrator **retry**, then recovers corpus evidence.

## Dev path (without Docker)

Python 3.10+ (3.11 recommended):

```bash
python -m venv .venv
.\.venv\Scripts\activate
pip install -r requirements.txt
set PYTHONPATH=%CD%
pytest -q
python demos/failure_recover.py
python main.py "Compare solar and wind power for a small town" --trace --json
python eval/run_eval.py
```

API only:

```bash
set DATABASE_URL=sqlite:///./research.db
uvicorn api.app.main:app --reload --port 8000
```

Web only:

```bash
cd web
npm install
npm run dev
```

## Evaluation

`eval/run_eval.py` compares the agent to a fixed workflow under fault injection. Headline result: under a one-time search failure, the fixed path can lose a topic while the agent **retries and recovers**.

On the solar/wind demo, status is often `partial` because the corpus **deliberately** contradicts on wind `capacity_factor` (24 vs 35) — that conflict is reported in `unresolved`, not averaged away.

## Design decisions

- **State machine over a free-running LLM loop** — reproducible, testable, bounded cost.
- **Triage before agents** — not every ask should burn tools.
- **Specialized roles when jobs differ** — gather vs critique vs verify on shared `evidence`.
- **Typed tool statuses** — routers choose advance / retry / replan / unresolved.
- **Hard budgets and decide safety rails** — prevent loops and discarding successful tool results.
- **Honesty in answers** — established vs unconfirmed; named claims marked not found when missing.
- **Rule planner by default** — optional Ollama with JSON validation and rule fallback.

## Known limitations

- Topic extraction is heuristic; odd phrasing can still confuse open-domain focus.
- Energy corpus is small and fixed (deterministic demos, intentional wind conflict).
- Web quality depends on DuckDuckGo availability and snippet noise.
- Ollama planning quality depends on the local model; not required for demos or CI.
- Single-user local product: no auth, no multi-tenant hosting.

## License

MIT
