# ResearchGraph

Autonomous research agent built with **Python** and **LangGraph**. It decomposes a research question, runs deterministic tools over a fixed corpus, retries and replans on failure, surfaces contradictions, and returns a structured report.

This repository ships as a **local Docker product**: FastAPI + Postgres + Next.js UI + optional Ollama planner. No paid APIs. No GPU required for the default rule-based path.

## Quick start (Docker)

```bash
docker compose up --build
```

Open [http://localhost:3000](http://localhost:3000).

| Service | URL |
|---------|-----|
| Web UI | http://localhost:3000 |
| API | http://localhost:8000/api/health |
| Postgres | localhost:5432 |
| Ollama | localhost:11434 |

First boot pulls `qwen2.5:3b` once (can take several minutes). Rule-based runs work immediately even while the model is downloading.

Copy `.env.example` to `.env` only if you need to override defaults.

## Architecture

```mermaid
flowchart LR
  subgraph compose [docker_compose]
    web[Next.js_web]
    api[FastAPI_api]
    db[(Postgres)]
    ollama[Ollama]
  end
  user[Browser] --> web
  web -->|REST_plus_SSE| api
  api --> db
  api --> ollama
  api --> agent[research_agent]
  agent --> tools[search_retrieve_verify]
```

Agent graph:

```mermaid
flowchart TD
  START --> planner
  planner -->|tasks| executor
  planner -->|no_tasks| synthesize
  executor -->|ok| advance
  executor -->|error_retry| retry
  executor -->|empty_alias| replan
  executor -->|give_up| unresolved
  executor -->|step_limit| synthesize
  retry --> executor
  replan --> executor
  advance -->|more| executor
  advance -->|done| synthesize
  unresolved -->|more| executor
  unresolved -->|done| synthesize
  synthesize --> END
```

## State schema

Shared `AgentState`: `question`, `tasks`, `current`, `results`, `evidence`, `history`, `unresolved`, `retries`, `steps`, `last_status`, `status`, `report`.

Bounds: `MAX_RETRIES = 2`, `MAX_STEPS = 20`.

## Dev path (without Docker)

Python 3.10+ (3.11 recommended):

```bash
python -m venv .venv
# Windows
.\.venv\Scripts\activate
pip install -r requirements.txt
set PYTHONPATH=%CD%
pytest -q
python run_demo.py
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

## Evaluation (measured)

From `eval/results.json` (fault injection, agent vs fixed workflow):

| scenario | agent topics | fixed topics | contradiction | steps | terminated | agent status |
|---|---|---|---|---|---|---|
| no_fault | solar, wind | solar, wind | True | 4 | True | partial |
| transient_error | solar, wind | wind | True | 5 | True | partial |
| persistent_error | - | - | True | 8 | True | partial |
| empty_first_result | solar, wind | wind | True | 5 | True | partial |
| contradictory_evidence | solar, wind | solar, wind | True | 4 | True | partial |
| unknown_topic | - | - | False | 3 | True | partial |

**Headline:** under a one-time search failure, the fixed workflow loses `solar` while the agent retries and recovers both `solar` and `wind`.

Status is often `partial` on the solar/wind demo because the corpus **deliberately** contradicts on wind `capacity_factor` (24 vs 35); that conflict is reported in `unresolved`, not silently resolved.

## Design decisions

- **State machine instead of a free-running LLM loop:** reproducible, testable, bounded cost.
- **One agent:** roles are not divergent enough to justify multi-agent overhead yet.
- **Tools return `ok | empty | error`:** routers can choose retry vs replan vs unresolved.
- **Bounded retries and a step cap:** the run always terminates.
- **Contradictions are reported, not resolved:** uncertainty stays visible.
- **Rule-based planner by default;** optional Ollama planner validates JSON and falls back to rules.

## Known limitations

- Rule-based topic detection is brittle on unseen phrasing.
- Corpus is small and fixed (six documents) for determinism.
- Ollama planning quality depends on the local model and is not used in CI.
- Single-user local product: no auth, no multi-tenant hosting.

## License

MIT
